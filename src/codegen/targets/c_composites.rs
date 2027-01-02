//! Composite operation emitters, C/C++ header generator, shared-library compiler, and Loop-IR
//! C99 backend.

use super::c::{
    c_idx, checked_mul_i32, checked_tensor_len, ensure_positive_i32_extent, write_omp_parallel_for,
};
use crate::codegen::config::{ArchProfileSpec, target_catalog};
use crate::codegen::targets::loop_emit::{
    C99LoopEmitOptions, LoopDialect, emit_c_family_loop_stmt_with_options,
    emit_half_conversion_helpers, estimate_loop_module_output_capacity, stmts_use_dense_const_fill,
    stmts_use_heap_alloc, target_type_name,
};
use crate::codegen::{
    CodegenTarget, FusedAttentionParams, FusedGatedMlpParams, LoopDType, QMatmulParams,
    STACK_ARENA_MAX_ELEMS, SimdIsa, TargetConfig, create_secure_temp_dir, format_c_f32,
    fused_attention_params, fused_gated_mlp_params, generate_code_with_config, lower_to_loop_ir,
    norm_params, parse_fused_loop_chain_steps, qmatmul_params, resolve_fused_loop_args,
    run_command_with_timeout, sanitize_ident, value_ident,
};
use crate::ir::{Attribute, LoopModule, Module, Payload, Translator, ValueId};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_fused_attention(
    module: &Module,
    op: &crate::ir::Operation,
    q_id: ValueId,
    k_id: ValueId,
    v_id: ValueId,
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    heap_temps: &[String],
    heap_arena: bool,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_attention";
    let FusedAttentionParams {
        seq_q,
        d_k,
        seq_kv,
        d_v,
        scale,
        k_idx,
    } = fused_attention_params(module, op, q_id, v_id, None);
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let q_ext = checked_mul_i32(op_name, "q extent (seq_q * d_k)", seq_q, d_k)?;
    let k_ext = checked_mul_i32(op_name, "k extent (seq_kv * d_k)", seq_kv, d_k)?;
    let v_ext = checked_mul_i32(op_name, "v extent (seq_kv * d_v)", seq_kv, d_v)?;
    let out_ext = checked_mul_i32(op_name, "output extent (seq_q * d_v)", seq_q, d_v)?;
    let score_ext = checked_mul_i32(op_name, "score extent (seq_q * seq_kv)", seq_q, seq_kv)?;
    let q_len = checked_tensor_len(module, q_id, op_name, "q length")?;
    let k_len = checked_tensor_len(module, k_id, op_name, "k length")?;
    let v_len = checked_tensor_len(module, v_id, op_name, "v length")?;
    if q_len < q_ext {
        bail!("{op_name}: q length {q_len} < required {q_ext}");
    }
    if k_len < k_ext {
        bail!("{op_name}: k length {k_len} < required {k_ext}");
    }
    if v_len < v_ext {
        bail!("{op_name}: v length {v_len} < required {v_ext}");
    }
    if out_ext > res_len {
        bail!("{op_name}: loop extent {out_ext} ({seq_q}x{d_v}) > result length {res_len}");
    }
    let mask_info = if let Some(&mask_id) = op.operands.get(3) {
        let m_len = checked_tensor_len(module, mask_id, op_name, "mask length")?;
        let m_ident = value_ident(module, mask_id, names, counter);
        Some((m_ident, m_len))
    } else {
        None
    };
    let q = value_ident(module, q_id, names, counter);
    let k = value_ident(module, k_id, names, counter);
    let v = value_ident(module, v_id, names, counter);
    let sc_s = format_c_f32(scale);
    let kv_tile = 64usize.min(seq_kv).max(1);
    ensure_positive_i32_extent(op_name, "kv tile", kv_tile)?;
    writeln!(
        out,
        "    /* [attention:flash_online_softmax(O(1)_workspace, d_v={d_v}, kv_tile={kv_tile})] */"
    )?;
    if d_v == 0 {
        return Ok(());
    }
    let use_heap = d_v > STACK_ARENA_MAX_ELEMS;
    let use_omp = config.uses_openmp_parallel();
    let heap_outside = use_heap && !use_omp;
    let heap_per_thread = use_heap && use_omp;
    let ind = if heap_outside { "        " } else { "    " };
    if heap_outside {
        writeln!(out, "    {{")?;
        writeln!(
            out,
            "{ind}float* o_acc = (float*)calloc({d_v}, sizeof(float));"
        )?;
        if heap_temps.is_empty() && !heap_arena {
            writeln!(out, "{ind}if (!o_acc) return -1;")?;
        } else {
            writeln!(out, "{ind}if (!o_acc) {{")?;
            for prev in heap_temps.iter().rev() {
                writeln!(out, "{ind}    free({prev});")?;
            }
            if heap_arena {
                writeln!(out, "{ind}    if (cf_arena_owned) free(arena);")?;
            }
            writeln!(out, "{ind}    return -1;")?;
            writeln!(out, "{ind}}}")?;
        }
    }
    if use_omp {
        write_omp_parallel_for(out, config, false)?;
    }
    writeln!(out, "{ind}for (int r = 0; r < {seq_q}; ++r) {{")?;
    let body_ind = if heap_per_thread {
        writeln!(
            out,
            "{ind}    float* o_acc = (float*)calloc({d_v}, sizeof(float));"
        )?;
        writeln!(out, "{ind}    if (o_acc) {{")?;
        "            "
    } else if heap_outside {
        if seq_q > 1 {
            writeln!(
                out,
                "{ind}    if (r > 0) {{ for (int d = 0; d < {d_v}; ++d) o_acc[d] = 0.0f; }}"
            )?;
        }
        "            "
    } else {
        writeln!(out, "{ind}    float o_acc[{d_v}] = {{0}};")?;
        "        "
    };
    writeln!(out, "{body_ind}float m_prev = -1e30f;")?;
    writeln!(out, "{body_ind}float l_prev = 0.0f;")?;
    writeln!(out, "{body_ind}float s_tile[{kv_tile}];")?;
    writeln!(
        out,
        "{body_ind}for (int c0 = 0; c0 < {seq_kv}; c0 += {kv_tile}) {{"
    )?;
    writeln!(
        out,
        "{body_ind}    int c_end = ({seq_kv} - c0 < {kv_tile}) ? {seq_kv} : (c0 + {kv_tile});"
    )?;
    writeln!(out, "{body_ind}    float m_tile = -1e30f;")?;
    writeln!(out, "{body_ind}    for (int c = c0; c < c_end; ++c) {{")?;
    writeln!(out, "{body_ind}        float acc = 0.0f;")?;
    writeln!(
        out,
        "{body_ind}        for (int kd = 0; kd < {d_k}; ++kd) \
         acc += {q}[r * {d_k} + kd] * {k}[{k_idx}];"
    )?;
    if let Some((m_ident, m_len)) = mask_info {
        let m_idx = if m_len >= score_ext {
            format!("r * {seq_kv} + c")
        } else {
            format!("(r * {seq_kv} + c) % {m_len}")
        };
        writeln!(
            out,
            "{body_ind}        float s = acc * {sc_s} + {m_ident}[{m_idx}];"
        )?;
    } else {
        writeln!(out, "{body_ind}        float s = acc * {sc_s};")?;
    }
    writeln!(out, "{body_ind}        s_tile[c - c0] = s;")?;
    writeln!(out, "{body_ind}        m_tile = fmaxf(m_tile, s);")?;
    writeln!(out, "{body_ind}    }}")?;
    writeln!(out, "{body_ind}    float m_new = fmaxf(m_prev, m_tile);")?;
    writeln!(out, "{body_ind}    if (c0 > 0) {{")?;
    writeln!(out, "{body_ind}        float alpha = expf(m_prev - m_new);")?;
    writeln!(out, "{body_ind}        l_prev *= alpha;")?;
    writeln!(
        out,
        "{body_ind}        for (int d = 0; d < {d_v}; ++d) o_acc[d] *= alpha;"
    )?;
    writeln!(out, "{body_ind}    }}")?;
    writeln!(out, "{body_ind}    for (int c = c0; c < c_end; ++c) {{")?;
    writeln!(
        out,
        "{body_ind}        float w = expf(s_tile[c - c0] - m_new);"
    )?;
    writeln!(out, "{body_ind}        l_prev += w;")?;
    writeln!(
        out,
        "{body_ind}        for (int d = 0; d < {d_v}; ++d) \
         o_acc[d] += w * {v}[c * {d_v} + d];"
    )?;
    writeln!(out, "{body_ind}    }}")?;
    writeln!(out, "{body_ind}    m_prev = m_new;")?;
    writeln!(out, "{body_ind}}}")?;
    writeln!(
        out,
        "{body_ind}for (int d = 0; d < {d_v}; ++d) {res_name}[r * {d_v} + d] = o_acc[d] / l_prev;"
    )?;
    if heap_per_thread {
        writeln!(out, "{body_ind}free(o_acc);")?;
        writeln!(out, "{ind}    }}")?;
    }
    writeln!(out, "{ind}}}")?;
    if heap_outside {
        writeln!(out, "{ind}free(o_acc);")?;
        writeln!(out, "    }}")?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_fused_loop_chain(
    module: &Module,
    inputs: &[ValueId],
    res_name: &str,
    res_len: usize,
    steps_str: &str,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_loop_chain";
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    for &v in inputs {
        let _ = checked_tensor_len(module, v, op_name, "operand length")?;
    }
    let ext_exprs: Vec<String> = inputs
        .iter()
        .map(|&v| {
            let n = value_ident(module, v, names, counter);
            c_idx(module, v, res_len, &n, "i")
        })
        .collect();
    let steps = parse_fused_loop_chain_steps(steps_str, true);
    writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
    for step in &steps {
        let idx = step.index;
        let args = resolve_fused_loop_args(&step.args, &ext_exprs, "0.0f");
        let a0 = args.first().map(String::as_str).unwrap_or("0.0f");
        let a1 = args.get(1).map(String::as_str).unwrap_or("0.0f");
        let expr = match step.op_name {
            "add" => format!("({a0}) + ({a1})"),
            "subtract" => format!("({a0}) - ({a1})"),
            "multiply" => format!("({a0}) * ({a1})"),
            "divide" => format!("({a0}) / ({a1})"),
            "maximum" => format!("fmaxf({a0}, {a1})"),
            "minimum" => format!("fminf({a0}, {a1})"),
            "exponential" => format!("expf({a0})"),
            "tanh" => format!("tanhf({a0})"),
            "rsqrt" => format!("1.0f / sqrtf({a0})"),
            _ => a0.to_string(),
        };
        writeln!(out, "        float s{idx} = {expr};")?;
    }
    let last_idx = steps.last().map(|s| s.index).unwrap_or(0);
    writeln!(out, "        {res_name}[i] = s{last_idx};")?;
    writeln!(out, "    }}")?;
    Ok(())
}

fn qmatmul_epilogue_expr(epilogue: &str, z_info: Option<&str>) -> String {
    match epilogue {
        "bias_relu" | "relu" => {
            let floor_e = z_info.unwrap_or("0.0f");
            format!("fmaxf(qval, {floor_e})")
        }
        "bias_tanh" | "tanh" => "tanhf(qval)".to_string(),
        "bias_silu" | "silu" => "(qval / (1.0f + expf(-qval)))".to_string(),
        "bias_gelu" | "gelu" => "(0.5f * qval * (1.0f + tanhf(0.79788456f * \
             (qval + 0.044715f * qval * qval * qval))))"
            .to_string(),
        "bias_scale" => {
            if let Some(z_e) = z_info {
                format!("(qval * {z_e})")
            } else {
                "qval".to_string()
            }
        }
        _ => "qval".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_qmatmul(
    module: &Module,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_qmatmul";
    let packed_rhs = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let QMatmulParams {
        m,
        k,
        n,
        scale,
        zp,
        b_idx,
        epilogue,
    } = qmatmul_params(module, op, inputs[0], inputs[1], false);
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let a_ext = checked_mul_i32(op_name, "lhs extent (m * k)", m, k)?;
    let w_ext = checked_mul_i32(op_name, "rhs extent (k * n)", k, n)?;
    let out_ext = checked_mul_i32(op_name, "output extent (m * n)", m, n)?;
    let a_len = checked_tensor_len(module, inputs[0], op_name, "lhs length")?;
    let w_len = checked_tensor_len(module, inputs[1], op_name, "rhs length")?;
    if a_len < a_ext {
        bail!("{op_name}: lhs length {a_len} < required {a_ext}");
    }
    if w_len < w_ext {
        bail!("{op_name}: rhs length {w_len} < required {w_ext}");
    }
    if out_ext > res_len {
        bail!("{op_name}: loop extent {out_ext} ({m}x{n}) > result length {res_len}");
    }
    let z_info = if let Some(&z_id) = inputs.get(3) {
        let z_len = checked_tensor_len(module, z_id, op_name, "epilogue operand length")?;
        let z_name = value_ident(module, z_id, names, counter);
        let z_idx = if z_len <= n {
            format!("n % {z_len}")
        } else {
            format!("(m * {n} + n) % {z_len}")
        };
        Some(format!("{z_name}[{z_idx}]"))
    } else {
        None
    };
    let bias_info = if let Some(&bias_id) = inputs.get(2) {
        let bias_len = checked_tensor_len(module, bias_id, op_name, "bias length")?;
        if bias_len > n && bias_len < out_ext {
            bail!("{op_name}: bias length {bias_len} < required {out_ext}");
        }
        let bias = value_ident(module, bias_id, names, counter);
        let bias_idx = if bias_len <= n {
            format!("n % {bias_len}")
        } else {
            format!("m * {n} + n")
        };
        Some((bias, bias_idx))
    } else {
        None
    };
    let a = value_ident(module, inputs[0], names, counter);
    let w_q = value_ident(module, inputs[1], names, counter);
    let sc_s = format_c_f32(scale);
    let ep_expr = qmatmul_epilogue_expr(epilogue, z_info.as_deref());
    writeln!(
        out,
        "    /* [qmatmul:on-the-fly dequant(scale={scale:.6}, zp={zp})] */"
    )?;
    if config.is_tiled() {
        let (tm, tn, tk) = (config.tile_m, config.tile_n, config.tile_k);
        ensure_positive_i32_extent(op_name, "tile_m", tm)?;
        ensure_positive_i32_extent(op_name, "tile_n", tn)?;
        ensure_positive_i32_extent(op_name, "tile_k", tk)?;
        write_omp_parallel_for(out, config, true)?;
        writeln!(out, "    for (int m0 = 0; m0 < {m}; m0 += {tm}) {{")?;
        writeln!(out, "        for (int n0 = 0; n0 < {n}; n0 += {tn}) {{")?;
        writeln!(
            out,
            "            int m_end = ({m} - m0 < {tm}) ? {m} : (m0 + {tm});"
        )?;
        writeln!(
            out,
            "            int n_end = ({n} - n0 < {tn}) ? {n} : (n0 + {tn});"
        )?;
        writeln!(out, "            for (int m = m0; m < m_end; ++m) {{")?;
        writeln!(
            out,
            "                for (int n = n0; n < n_end; ++n) {res_name}[m * {n} + n] = 0.0f;"
        )?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for (int k0 = 0; k0 < {k}; k0 += {tk}) {{")?;
        writeln!(
            out,
            "                int k_end = ({k} - k0 < {tk}) ? {k} : (k0 + {tk});"
        )?;
        if packed_rhs {
            writeln!(out, "                for (int m = m0; m < m_end; ++m) {{")?;
            writeln!(
                out,
                "                    for (int n = n0; n < n_end; ++n) {{"
            )?;
            writeln!(
                out,
                "                        float acc = {res_name}[m * {n} + n];"
            )?;
            writeln!(
                out,
                "                        for (int k = k0; k < k_end; ++k) {{"
            )?;
            writeln!(
                out,
                "                            float w_val = \
                 ((float)((int){w_q}[{b_idx}] - {zp})) * {sc_s};"
            )?;
            writeln!(
                out,
                "                            acc += {a}[m * {k} + k] * w_val;"
            )?;
            writeln!(out, "                        }}")?;
            writeln!(
                out,
                "                        {res_name}[m * {n} + n] = acc;"
            )?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        } else {
            writeln!(out, "                for (int m = m0; m < m_end; ++m) {{")?;
            writeln!(
                out,
                "                    for (int k = k0; k < k_end; ++k) {{"
            )?;
            writeln!(out, "                        float a_s = {a}[m * {k} + k];")?;
            writeln!(
                out,
                "                        for (int n = n0; n < n_end; ++n) {{"
            )?;
            writeln!(
                out,
                "                            float w_val = \
                 ((float)((int){w_q}[{b_idx}] - {zp})) * {sc_s};"
            )?;
            writeln!(
                out,
                "                            {res_name}[m * {n} + n] += a_s * w_val;"
            )?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        }
        writeln!(out, "            }}")?;
        if let Some((bias, bias_idx)) = bias_info {
            writeln!(out, "            for (int m = m0; m < m_end; ++m) {{")?;
            writeln!(out, "                for (int n = n0; n < n_end; ++n) {{")?;
            writeln!(
                out,
                "                    float qval = {res_name}[m * {n} + n] + {bias}[{bias_idx}];"
            )?;
            writeln!(
                out,
                "                    {res_name}[m * {n} + n] = {ep_expr};"
            )?;
            writeln!(out, "                }}")?;
            writeln!(out, "            }}")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if packed_rhs {
        write_omp_parallel_for(out, config, true)?;
        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
        writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
        writeln!(out, "            float acc = 0.0f;")?;
        writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
        writeln!(
            out,
            "                float w_val = ((float)((int){w_q}[{b_idx}] - {zp})) * {sc_s};"
        )?;
        writeln!(out, "                acc += {a}[m * {k} + k] * w_val;")?;
        writeln!(out, "            }}")?;
        if let Some((bias, bias_idx)) = bias_info {
            writeln!(out, "            float qval = acc + {bias}[{bias_idx}];")?;
            writeln!(out, "            {res_name}[m * {n} + n] = {ep_expr};")?;
        } else {
            writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else {
        write_omp_parallel_for(out, config, false)?;
        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
        writeln!(
            out,
            "        for (int n = 0; n < {n}; ++n) {res_name}[m * {n} + n] = 0.0f;"
        )?;
        writeln!(out, "        for (int k = 0; k < {k}; ++k) {{")?;
        writeln!(out, "            float a_s = {a}[m * {k} + k];")?;
        writeln!(out, "            for (int n = 0; n < {n}; ++n) {{")?;
        writeln!(
            out,
            "                float w_val = ((float)((int){w_q}[{b_idx}] - {zp})) * {sc_s};"
        )?;
        writeln!(
            out,
            "                {res_name}[m * {n} + n] += a_s * w_val;"
        )?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        if let Some((bias, bias_idx)) = bias_info {
            writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
            writeln!(
                out,
                "            float qval = {res_name}[m * {n} + n] + {bias}[{bias_idx}];"
            )?;
            writeln!(out, "            {res_name}[m * {n} + n] = {ep_expr};")?;
            writeln!(out, "        }}")?;
        }
        writeln!(out, "    }}")?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_residual_rmsnorm(
    module: &Module,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_residual_rmsnorm";
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let (rows, cols, eps) = norm_params(module, op, inputs[0], res_len);
    let ext = checked_mul_i32(op_name, "rows * cols", rows, cols)?;
    if ext > res_len {
        bail!("{op_name}: loop extent {ext} ({rows}x{cols}) > result length {res_len}");
    }
    let x_len = checked_tensor_len(module, inputs[0], op_name, "input length")?;
    let res_in_len = checked_tensor_len(module, inputs[1], op_name, "residual length")?;
    if x_len < ext || res_in_len < ext {
        bail!("{op_name}: operand lengths ({x_len}, {res_in_len}) < required {ext}");
    }
    let w_info = if let Some(&w_id) = inputs.get(2) {
        let w_len = checked_tensor_len(module, w_id, op_name, "weight length")?;
        let w_idx = if w_len <= cols {
            if w_len < cols {
                bail!("{op_name}: weight length {w_len} < cols {cols}");
            }
            "c".to_string()
        } else {
            if w_len < ext {
                bail!("{op_name}: weight length {w_len} < required {ext}");
            }
            format!("r * {cols} + c")
        };
        let w = value_ident(module, w_id, names, counter);
        Some((w, w_idx))
    } else {
        None
    };
    let x = value_ident(module, inputs[0], names, counter);
    let res_in = value_ident(module, inputs[1], names, counter);
    write_omp_parallel_for(out, config, false)?;
    writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
    writeln!(out, "        float sq = 0.0f;")?;
    writeln!(out, "        for (int c = 0; c < {cols}; ++c) {{")?;
    writeln!(
        out,
        "            float h = {x}[r * {cols} + c] + {res_in}[r * {cols} + c];"
    )?;
    writeln!(out, "            sq += h * h;")?;
    writeln!(out, "        }}")?;
    let eps_s = format_c_f32(eps);
    writeln!(
        out,
        "        float inv = 1.0f / sqrtf(sq / {cols}.0f + {eps_s});"
    )?;
    if let Some((w, w_idx)) = w_info {
        writeln!(
            out,
            "        for (int c = 0; c < {cols}; ++c) \
             {res_name}[r * {cols} + c] = \
             ({x}[r * {cols} + c] + {res_in}[r * {cols} + c]) * inv * {w}[{w_idx}];"
        )?;
    } else {
        writeln!(
            out,
            "        for (int c = 0; c < {cols}; ++c) \
             {res_name}[r * {cols} + c] = ({x}[r * {cols} + c] + {res_in}[r * {cols} + c]) * inv;"
        )?;
    }
    writeln!(out, "    }}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_layernorm(
    module: &Module,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_layernorm";
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let (rows, cols, eps) = norm_params(module, op, inputs[0], res_len);
    let ext = checked_mul_i32(op_name, "rows * cols", rows, cols)?;
    if ext > res_len {
        bail!("{op_name}: loop extent {ext} ({rows}x{cols}) > result length {res_len}");
    }
    let x_len = checked_tensor_len(module, inputs[0], op_name, "input length")?;
    if x_len < ext {
        bail!("{op_name}: input length {x_len} < required {ext}");
    }
    let x = value_ident(module, inputs[0], names, counter);
    let mut expr = format!("({x}[r * {cols} + c] - mean) * inv");
    if let Some(&g_id) = inputs.get(1) {
        let g_len = checked_tensor_len(module, g_id, op_name, "gamma length")?;
        let g_idx = if g_len <= cols {
            if g_len < cols {
                bail!("{op_name}: gamma length {g_len} < cols {cols}");
            }
            "c".to_string()
        } else {
            if g_len < ext {
                bail!("{op_name}: gamma length {g_len} < required {ext}");
            }
            format!("r * {cols} + c")
        };
        let g = value_ident(module, g_id, names, counter);
        expr = format!("{expr} * {g}[{g_idx}]");
    }
    if let Some(&b_id) = inputs.get(2) {
        let b_len = checked_tensor_len(module, b_id, op_name, "beta length")?;
        let b_idx = if b_len <= cols {
            if b_len < cols {
                bail!("{op_name}: beta length {b_len} < cols {cols}");
            }
            "c".to_string()
        } else {
            if b_len < ext {
                bail!("{op_name}: beta length {b_len} < required {ext}");
            }
            format!("r * {cols} + c")
        };
        let b = value_ident(module, b_id, names, counter);
        expr = format!("{expr} + {b}[{b_idx}]");
    }
    write_omp_parallel_for(out, config, false)?;
    writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
    writeln!(out, "        float sum = 0.0f;")?;
    writeln!(
        out,
        "        for (int c = 0; c < {cols}; ++c) sum += {x}[r * {cols} + c];"
    )?;
    writeln!(out, "        float mean = sum / {cols}.0f;")?;
    writeln!(out, "        float var_s = 0.0f;")?;
    writeln!(
        out,
        "        for (int c = 0; c < {cols}; ++c) \
         {{ float d = {x}[r * {cols} + c] - mean; var_s += d * d; }}"
    )?;
    let eps_s = format_c_f32(eps);
    writeln!(
        out,
        "        float inv = 1.0f / sqrtf(var_s / {cols}.0f + {eps_s});"
    )?;
    writeln!(
        out,
        "        for (int c = 0; c < {cols}; ++c) {res_name}[r * {cols} + c] = {expr};"
    )?;
    writeln!(out, "    }}")?;
    Ok(())
}

fn write_c_gated_mlp_activation(out: &mut String, ind: &str, act: &str) -> Result<()> {
    if act == "geglu" {
        writeln!(
            out,
            "{ind}float g_act = 0.5f * gate * \
             (1.0f + tanhf(0.79788456f * (gate + 0.044715f * gate * gate * gate)));"
        )?;
    } else {
        writeln!(out, "{ind}float g_act = gate / (1.0f + expf(-gate));")?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_gated_mlp(
    module: &Module,
    op: &crate::ir::Operation,
    x_id: ValueId,
    w_id: ValueId,
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let op_name = "castforge.fused_gated_mlp";
    let packed_rhs = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let FusedGatedMlpParams {
        m,
        k,
        n,
        activation: act,
        w_gate_idx: wg_idx,
        w_up_idx: wu_idx,
    } = fused_gated_mlp_params(module, op, x_id, w_id, false);
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let wide_n = checked_mul_i32(op_name, "weight output cols (2 * n)", n, 2)?;
    let x_ext = checked_mul_i32(op_name, "lhs extent (m * k)", m, k)?;
    let w_ext = checked_mul_i32(op_name, "weight extent (k * 2n)", k, wide_n)?;
    let out_ext = checked_mul_i32(op_name, "output extent (m * n)", m, n)?;
    let x_len = checked_tensor_len(module, x_id, op_name, "input length")?;
    let w_len = checked_tensor_len(module, w_id, op_name, "weight length")?;
    if x_len < x_ext {
        bail!("{op_name}: input length {x_len} < required {x_ext}");
    }
    if w_len < w_ext {
        bail!("{op_name}: weight length {w_len} < required {w_ext}");
    }
    if out_ext > res_len {
        bail!("{op_name}: loop extent {out_ext} ({m}x{n}) > result length {res_len}");
    }
    let a = value_ident(module, x_id, names, counter);
    let w = value_ident(module, w_id, names, counter);
    if config.is_tiled() {
        let mut tm = config.tile_m;
        let mut tn = config.tile_n;
        let tk = config.tile_k;
        ensure_positive_i32_extent(op_name, "tile_m", tm)?;
        ensure_positive_i32_extent(op_name, "tile_n", tn)?;
        ensure_positive_i32_extent(op_name, "tile_k", tk)?;
        let tm_cap = tm.min(m).max(1);
        let tn_cap = tn.min(n).max(1);
        let fits_stack = tm_cap
            .checked_mul(tn_cap)
            .and_then(|v| v.checked_mul(2))
            .is_some_and(|v| v <= STACK_ARENA_MAX_ELEMS);
        if !fits_stack {
            tn = tn_cap.clamp(1, 256);
            tm = tm_cap.min((STACK_ARENA_MAX_ELEMS / 2) / tn).max(1);
        }
        let tm_eff = tm.min(m).max(1);
        let tn_eff = tn.min(n).max(1);
        let tile_elems = checked_mul_i32(op_name, "tile buffer (tm * tn)", tm_eff, tn_eff)?;
        write_omp_parallel_for(out, config, true)?;
        writeln!(out, "    for (int m0 = 0; m0 < {m}; m0 += {tm}) {{")?;
        writeln!(out, "        for (int n0 = 0; n0 < {n}; n0 += {tn}) {{")?;
        writeln!(
            out,
            "            int m_end = ({m} - m0 < {tm}) ? {m} : (m0 + {tm});"
        )?;
        writeln!(
            out,
            "            int n_end = ({n} - n0 < {tn}) ? {n} : (n0 + {tn});"
        )?;
        writeln!(out, "            float gate_tile[{tile_elems}];")?;
        writeln!(out, "            float up_tile[{tile_elems}];")?;
        writeln!(out, "            for (int m = m0; m < m_end; ++m) {{")?;
        writeln!(out, "                for (int n = n0; n < n_end; ++n) {{")?;
        writeln!(
            out,
            "                    int tidx = (m - m0) * {tn_eff} + (n - n0);"
        )?;
        writeln!(out, "                    gate_tile[tidx] = 0.0f;")?;
        writeln!(out, "                    up_tile[tidx] = 0.0f;")?;
        writeln!(out, "                }}")?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for (int k0 = 0; k0 < {k}; k0 += {tk}) {{")?;
        writeln!(
            out,
            "                int k_end = ({k} - k0 < {tk}) ? {k} : (k0 + {tk});"
        )?;
        if packed_rhs {
            writeln!(out, "                for (int m = m0; m < m_end; ++m) {{")?;
            writeln!(
                out,
                "                    for (int n = n0; n < n_end; ++n) {{"
            )?;
            writeln!(
                out,
                "                        int tidx = (m - m0) * {tn_eff} + (n - n0);"
            )?;
            writeln!(out, "                        float gate = gate_tile[tidx];")?;
            writeln!(out, "                        float up = up_tile[tidx];")?;
            writeln!(
                out,
                "                        for (int k = k0; k < k_end; ++k) {{"
            )?;
            writeln!(
                out,
                "                            float xv = {a}[m * {k} + k];"
            )?;
            writeln!(
                out,
                "                            gate += xv * {w}[{wg_idx}];"
            )?;
            writeln!(out, "                            up += xv * {w}[{wu_idx}];")?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                        gate_tile[tidx] = gate;")?;
            writeln!(out, "                        up_tile[tidx] = up;")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        } else {
            writeln!(out, "                for (int m = m0; m < m_end; ++m) {{")?;
            writeln!(
                out,
                "                    int row_off = (m - m0) * {tn_eff};"
            )?;
            writeln!(
                out,
                "                    for (int k = k0; k < k_end; ++k) {{"
            )?;
            writeln!(out, "                        float xv = {a}[m * {k} + k];")?;
            writeln!(
                out,
                "                        for (int n = n0; n < n_end; ++n) {{"
            )?;
            writeln!(
                out,
                "                            gate_tile[row_off + (n - n0)] += xv * {w}[{wg_idx}];"
            )?;
            writeln!(
                out,
                "                            up_tile[row_off + (n - n0)] += xv * {w}[{wu_idx}];"
            )?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        }
        writeln!(out, "            }}")?;
        writeln!(out, "            for (int m = m0; m < m_end; ++m) {{")?;
        writeln!(out, "                for (int n = n0; n < n_end; ++n) {{")?;
        writeln!(
            out,
            "                    int tidx = (m - m0) * {tn_eff} + (n - n0);"
        )?;
        writeln!(out, "                    float gate = gate_tile[tidx];")?;
        writeln!(out, "                    float up = up_tile[tidx];")?;
        write_c_gated_mlp_activation(out, "                    ", act)?;
        writeln!(
            out,
            "                    {res_name}[m * {n} + n] = g_act * up;"
        )?;
        writeln!(out, "                }}")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if packed_rhs {
        write_omp_parallel_for(out, config, true)?;
        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
        writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
        writeln!(out, "            float gate = 0.0f;")?;
        writeln!(out, "            float up = 0.0f;")?;
        writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
        writeln!(out, "                float xv = {a}[m * {k} + k];")?;
        writeln!(out, "                gate += xv * {w}[{wg_idx}];")?;
        writeln!(out, "                up += xv * {w}[{wu_idx}];")?;
        writeln!(out, "            }}")?;
        write_c_gated_mlp_activation(out, "            ", act)?;
        writeln!(out, "            {res_name}[m * {n} + n] = g_act * up;")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else {
        let n_strip = 64usize.min(n).max(1);
        ensure_positive_i32_extent(op_name, "n strip", n_strip)?;
        write_omp_parallel_for(out, config, true)?;
        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
        writeln!(
            out,
            "        for (int n0 = 0; n0 < {n}; n0 += {n_strip}) {{"
        )?;
        writeln!(
            out,
            "            int n_end = ({n} - n0 < {n_strip}) ? {n} : (n0 + {n_strip});"
        )?;
        writeln!(out, "            float gate_buf[{n_strip}];")?;
        writeln!(out, "            float up_buf[{n_strip}];")?;
        writeln!(out, "            for (int n = n0; n < n_end; ++n) {{")?;
        writeln!(out, "                gate_buf[n - n0] = 0.0f;")?;
        writeln!(out, "                up_buf[n - n0] = 0.0f;")?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
        writeln!(out, "                float xv = {a}[m * {k} + k];")?;
        writeln!(out, "                for (int n = n0; n < n_end; ++n) {{")?;
        writeln!(
            out,
            "                    gate_buf[n - n0] += xv * {w}[{wg_idx}];"
        )?;
        writeln!(
            out,
            "                    up_buf[n - n0] += xv * {w}[{wu_idx}];"
        )?;
        writeln!(out, "                }}")?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for (int n = n0; n < n_end; ++n) {{")?;
        writeln!(out, "                float gate = gate_buf[n - n0];")?;
        writeln!(out, "                float up = up_buf[n - n0];")?;
        write_c_gated_mlp_activation(out, "                ", act)?;
        writeln!(out, "                {res_name}[m * {n} + n] = g_act * up;")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    }
    Ok(())
}

/// Generates a C/C++ FFI header (`.h`) matching the C99 symbols emitted by `codegen-c`
/// using default [`TargetConfig`] settings.
pub fn emit_c_header(module: &Module) -> Result<String> {
    emit_c_header_with_config(module, &TargetConfig::default())
}

/// Generates a C/C++ FFI header (`.h`) matching the C99 symbols and workspace sizes emitted
/// by `codegen-c` under `config`.
pub fn emit_c_header_with_config(module: &Module, config: &TargetConfig) -> Result<String> {
    crate::codegen::ensure_static_tensor_shapes(module, "C header")?;
    let loop_mod = lower_to_loop_ir(module, config);
    let guard = format!(
        "CASTFORGE_{}_H",
        sanitize_ident(&loop_mod.name).to_uppercase()
    );
    let mut out = String::new();
    writeln!(out, "/* Auto-generated C/C++ FFI Header by CastForge */")?;
    writeln!(out, "#ifndef {guard}")?;
    writeln!(out, "#define {guard}\n")?;
    writeln!(out, "#include <stddef.h>")?;
    if loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_int_or_half_types() || !k.is_private)
    {
        writeln!(out, "#include <stdint.h>")?;
    }
    if loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::Bool))
    {
        writeln!(out, "#include <stdbool.h>")?;
    }
    writeln!(out)?;
    writeln!(out, "#ifdef __cplusplus")?;
    writeln!(out, "extern \"C\" {{")?;
    writeln!(out, "#endif\n")?;

    for kernel in &loop_mod.kernels {
        let mut args: Vec<String> = kernel
            .params
            .iter()
            .map(|(n, len)| {
                let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::C99);
                format!("const {ty} {n}[{len}]")
            })
            .collect();
        for (out_name, out_len) in &kernel.outputs {
            let out_ty = target_type_name(kernel.buffer_dtype(out_name), LoopDialect::C99);
            args.push(format!("{out_ty} {out_name}[{out_len}]"));
        }
        writeln!(out, "void {}({});", kernel.name, args.join(", "))?;
        if !kernel.is_private {
            let arena_elems = module
                .functions()
                .into_iter()
                .find(|&fid| {
                    sanitize_ident(
                        module.ops[fid]
                            .attributes
                            .get("sym_name")
                            .and_then(|a| a.as_str())
                            .unwrap_or("forward"),
                    ) == kernel.name
                })
                .and_then(|fid| super::c::required_function_arena_f32_len(module, fid, config).ok())
                .unwrap_or_else(|| {
                    if kernel.arena_len > 0 && !kernel.arena_offsets.is_empty() {
                        kernel.arena_len
                    } else {
                        0
                    }
                });
            let ws_const = format!("{}_WORKSPACE_F32_ELEMS", kernel.name.to_ascii_uppercase());
            writeln!(out, "#define {ws_const} ((size_t){arena_elems}ULL)")?;
            let mut ws_args = args;
            ws_args.push("float* arena".to_string());
            ws_args.push("size_t arena_elems".to_string());
            writeln!(
                out,
                "int32_t {}_with_workspace({});",
                kernel.name,
                ws_args.join(", ")
            )?;
        }
    }

    writeln!(out, "\n#ifdef __cplusplus")?;
    writeln!(out, "}}")?;
    writeln!(out, "#endif\n")?;
    writeln!(out, "#endif /* {guard} */")?;
    Ok(out)
}

/// Output binary format emitted by the native C compilation driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeEmitFormat {
    /// Dynamically linked shared library (`.so` / `.dylib`), compiled with `-shared -fPIC`.
    #[default]
    Shared,
    /// Relocatable object file (`.o`), compiled with `-c -fPIC` without linking.
    Object,
    /// Static archive (`.a`), compiled with `-c -fPIC` and archived with `ar rcs`.
    Static,
}

impl NativeEmitFormat {
    /// Strictly parses an emit-format name (`"shared"`, `"object"`, or `"static"`).
    pub fn try_parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "shared" | "so" | "dylib" | "shared-lib" | "cdylib" => Ok(Self::Shared),
            "object" | "obj" | "o" => Ok(Self::Object),
            "static" | "archive" | "a" | "staticlib" => Ok(Self::Static),
            other => {
                let suggestions =
                    crate::suggest::closest_matches(other, ["shared", "object", "static"], 3);
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                bail!(
                    "Unknown native emit format `{other}` \
                     (expected: shared, object, or static).{hint}"
                );
            }
        }
    }

    /// Returns the canonical lowercase emit-format name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Object => "object",
            Self::Static => "static",
        }
    }
}

/// Cross-compilation and artifact emission options for the native C compiler driver.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NativeCompileOptions {
    /// Optional architecture profile name (e.g. `"x86_64-avx2"`, `"aarch64-neon"`).
    pub arch: Option<String>,
    /// Optional LLVM/GCC target triple (e.g. `"aarch64-linux-gnu"`).
    pub target_triple: Option<String>,
    /// Optional target CPU name (e.g. `"skylake"`, `"cortex-a76"`).
    pub target_cpu: Option<String>,
    /// Optional comma-separated target features (e.g. `"+avx2,+fma"`, `"-avx512f"`).
    pub target_features: Option<String>,
    /// Optional C compiler executable override (defaults to `"cc"`).
    pub cc: Option<String>,
    /// Optional archiver executable override for `--emit-format static`.
    pub ar: Option<String>,
    /// Optional target sysroot directory passed to the compiler as `--sysroot=<path>`.
    pub sysroot: Option<String>,
    /// Optional linker name or executable path for shared libraries (names use `-fuse-ld=<name>`;
    /// paths use `--ld-path=<path>` on Clang or a temporary `-B` directory on GCC).
    pub linker: Option<String>,
    /// Extra pass-through compiler flags placed before the generated C source file.
    pub cflags: Vec<String>,
    /// Extra pass-through linker flags placed after the generated C source file (shared libs).
    pub ldflags: Vec<String>,
    /// Output binary format (`shared`, `object`, or `static`).
    pub emit_format: NativeEmitFormat,
    /// Optional persistent disk cache directory (falls back to `CASTFORGE_CACHE_DIR` or platform
    /// default cache directory).
    pub cache_dir: Option<std::path::PathBuf>,
    /// Disable persistent disk caching for this compilation (ignores `cache_dir`,
    /// `CASTFORGE_CACHE_DIR`, and platform defaults).
    pub no_cache: bool,
}

/// Resolved compiler and archiver invocation plan produced by [`plan_native_compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeCompilePlan {
    pub cc: String,
    pub cc_args: Vec<String>,
    pub link_libs: Vec<String>,
    pub ar: Option<String>,
    pub emit_format: NativeEmitFormat,
    pub target_triple: Option<String>,
    pub sysroot_path: Option<String>,
    pub linker_path: Option<String>,
    pub gcc_linker_path: Option<String>,
}

fn normalize_arch_name(arch: &str) -> &str {
    match arch {
        "amd64" => "x86_64",
        "arm64" => "aarch64",
        "i386" | "i686" => "x86",
        other => other,
    }
}

fn arch_from_triple(triple: &str) -> Option<&str> {
    triple
        .split('-')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_arch_name)
}

fn arch_from_simd_isa(isa: SimdIsa) -> Option<&'static str> {
    match isa {
        SimdIsa::Avx2 | SimdIsa::Avx512 => Some("x86_64"),
        SimdIsa::Neon | SimdIsa::Sve => Some("aarch64"),
        SimdIsa::Rvv => Some("riscv64"),
        SimdIsa::WasmSimd128 => Some("wasm32"),
        SimdIsa::Scalar => None,
    }
}

fn arch_from_profile(profile: &ArchProfileSpec) -> Option<&str> {
    profile
        .default_target_triple
        .as_deref()
        .and_then(arch_from_triple)
        .or_else(|| {
            SimdIsa::try_parse(&profile.simd_isa)
                .ok()
                .and_then(arch_from_simd_isa)
        })
}

fn portable_flags_for_simd_isa(isa: SimdIsa) -> &'static [&'static str] {
    match isa {
        SimdIsa::Avx2 => &["-mavx2", "-mfma"],
        SimdIsa::Avx512 => &["-mavx512f", "-mfma"],
        SimdIsa::Neon => &["-march=armv8-a+simd"],
        SimdIsa::Sve => &["-march=armv8.2-a+sve"],
        SimdIsa::Rvv => &["-march=rv64gcv"],
        SimdIsa::WasmSimd128 => &["-msimd128"],
        SimdIsa::Scalar => &[],
    }
}

fn default_triple_for_arch(arch: &str) -> Option<&'static str> {
    match arch {
        "x86_64" => Some("x86_64-unknown-linux-gnu"),
        "aarch64" => Some("aarch64-unknown-linux-gnu"),
        "riscv64" => Some("riscv64-unknown-linux-gnu"),
        "wasm32" => Some("wasm32-unknown-unknown"),
        _ => None,
    }
}

fn suggested_cross_cc(arch: &str) -> &'static str {
    match arch {
        "aarch64" => "aarch64-linux-gnu-gcc",
        "riscv64" => "riscv64-linux-gnu-gcc",
        "x86_64" => "x86_64-linux-gnu-gcc",
        "wasm32" => "clang",
        _ => "<target>-gcc",
    }
}

fn is_clang_driver(cc: &str) -> bool {
    let base = Path::new(cc)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(cc)
        .to_ascii_lowercase();
    let stem = base.strip_suffix(".exe").unwrap_or(&base);
    stem == "clang"
        || stem.starts_with("clang-")
        || stem.starts_with("clang++")
        || stem.ends_with("-clang")
        || stem.contains("-clang-")
        || stem == "emcc"
}

fn is_default_host_cc(cc: &str, explicit_cc: Option<&str>) -> bool {
    explicit_cc.is_none() || cc == "cc"
}

fn resolve_archiver(options: &NativeCompileOptions, cc: &str) -> String {
    if let Some(ar) = options
        .ar
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return ar.to_string();
    }
    let cc_path = Path::new(cc);
    if let Some(file_name) = cc_path.file_name().and_then(|s| s.to_str()) {
        let lower = file_name.to_ascii_lowercase();
        let trimmed = lower.strip_suffix(".exe").unwrap_or(&lower);
        let prefix = trimmed
            .rfind("-gcc")
            .or_else(|| trimmed.rfind("-clang"))
            .or_else(|| trimmed.rfind("-cc"))
            .map(|idx| &file_name[..idx]);
        if let Some(p) = prefix
            && p.contains('-')
        {
            let ar_name = format!("{p}-ar");
            if let Some(parent) = cc_path.parent().filter(|d| !d.as_os_str().is_empty()) {
                return parent.join(ar_name).to_string_lossy().into_owned();
            }
            return ar_name;
        }
    }
    "ar".to_string()
}

fn map_aarch64_feature(feat: &str) -> &str {
    match feat {
        "neon" => "simd",
        other => other,
    }
}

fn translate_target_features(
    features: &str,
    target_arch: Option<&str>,
) -> (Vec<String>, Vec<String>) {
    let mut march_mods = Vec::new();
    let mut extra_flags = Vec::new();
    let is_aarch64 = target_arch == Some("aarch64");
    for raw in features.split([',', ';']) {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if tok.starts_with("-m") {
            extra_flags.push(tok.to_string());
        } else if is_aarch64 {
            if let Some(feat) = tok.strip_prefix('+') {
                if !feat.is_empty() {
                    march_mods.push(format!("+{}", map_aarch64_feature(feat)));
                }
            } else if let Some(feat) = tok.strip_prefix('-') {
                if !feat.is_empty() {
                    march_mods.push(format!("+no{}", map_aarch64_feature(feat)));
                }
            } else {
                march_mods.push(format!("+{}", map_aarch64_feature(tok)));
            }
        } else if let Some(feat) = tok.strip_prefix('+') {
            if !feat.is_empty() {
                extra_flags.push(format!("-m{feat}"));
            }
        } else if let Some(feat) = tok.strip_prefix('-') {
            if !feat.is_empty() {
                extra_flags.push(format!("-mno-{feat}"));
            }
        } else {
            extra_flags.push(format!("-m{tok}"));
        }
    }
    (march_mods, extra_flags)
}

fn cc_matches_target_triple(cc: &str, triple: &str) -> bool {
    let stem = Path::new(cc)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(cc)
        .to_ascii_lowercase();
    let triple_lower = triple.to_ascii_lowercase();
    if stem.starts_with(&format!("{triple_lower}-")) {
        return true;
    }
    if let Some(arch) = arch_from_triple(&triple_lower) {
        return stem.starts_with(&format!("{arch}-"));
    }
    false
}

fn is_known_cpu_arch_prefix(arch: &str) -> bool {
    matches!(
        arch,
        "x86_64"
            | "amd64"
            | "x86"
            | "i386"
            | "i686"
            | "aarch64"
            | "arm64"
            | "arm"
            | "armv7"
            | "riscv64"
            | "riscv32"
            | "wasm32"
            | "wasm64"
            | "powerpc64"
            | "powerpc64le"
            | "s390x"
            | "mips"
            | "mips64"
            | "loongarch64"
    )
}

fn target_triple_from_cc(cc: &str, host_arch: &str) -> Option<String> {
    let file_name = Path::new(cc).file_name()?.to_str()?;
    let lower = file_name.to_ascii_lowercase();
    let trimmed = lower.strip_suffix(".exe").unwrap_or(&lower);
    let prefix_len = trimmed
        .rfind("-gcc")
        .or_else(|| trimmed.rfind("-clang"))
        .or_else(|| trimmed.rfind("-cc"))?;
    let prefix = &file_name[..prefix_len];
    if !prefix.contains('-') {
        return None;
    }
    let raw_arch = prefix.split('-').next()?.to_ascii_lowercase();
    if !is_known_cpu_arch_prefix(&raw_arch) {
        return None;
    }
    let cc_arch = normalize_arch_name(&raw_arch);
    (cc_arch != host_arch).then(|| prefix.to_string())
}

fn push_unique(flags: &mut Vec<String>, flag: String) {
    if !flags.contains(&flag) {
        flags.push(flag);
    }
}

/// Builds the compiler and archiver invocation plan for [`compile_native_artifact`].
pub(crate) fn plan_native_compile(
    config: &TargetConfig,
    options: &NativeCompileOptions,
    host_arch: &str,
) -> Result<NativeCompilePlan> {
    let explicit_cc = options
        .cc
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let cc = explicit_cc.unwrap_or("cc").to_string();
    let explicit_triple = options
        .target_triple
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_cpu = options
        .target_cpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_features = options
        .target_features
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_arch = options
        .arch
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_sysroot = match options.sysroot.as_deref() {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("Flag `--sysroot` must not be empty or whitespace-only");
            }
            Some(trimmed)
        }
        None => None,
    };

    let profile = explicit_arch.and_then(|a| target_catalog().find_arch_profile(a));
    if let Some(p) = profile
        && !p.device_class.is_cpu()
    {
        let target_hint = match p.recommended_target.as_deref() {
            Some(target) => format!("`-t {target}`"),
            None => "a GPU codegen target (such as `-t cuda`, `-t hip`, `-t msl`, or `-t wgsl`)"
                .to_string(),
        };
        let cpu_profiles: Vec<&str> = target_catalog()
            .arch_profile
            .iter()
            .filter(|spec| spec.device_class.is_cpu())
            .map(|spec| spec.arch.as_str())
            .collect();
        let requested_label = explicit_arch.unwrap_or(p.arch.as_str());
        let profile_label = if requested_label.eq_ignore_ascii_case(&p.arch) {
            format!("`{}`", p.arch)
        } else {
            format!("`{requested_label}` (profile `{}`)", p.arch)
        };
        bail!(
            "Architecture profile {profile_label} is a GPU profile and cannot be compiled into a \
             native CPU library (`-t lib`). Use {target_hint} for GPU kernel codegen, or choose a \
             CPU `--arch` profile ({}).",
            cpu_profiles.join(", ")
        );
    }

    let triple_arch = explicit_triple.and_then(arch_from_triple);
    let profile_arch = profile.and_then(arch_from_profile);
    let simd_arch = arch_from_simd_isa(config.simd_isa);

    let mut arch_sources: Vec<(String, &str)> = Vec::with_capacity(3);
    if let (Some(triple), Some(arch)) = (explicit_triple, triple_arch) {
        arch_sources.push((format!("--target-triple {triple}"), arch));
    }
    if let (Some(arch_arg), Some(arch)) = (explicit_arch, profile_arch) {
        arch_sources.push((format!("--arch {arch_arg}"), arch));
    }
    if let Some(arch) = simd_arch {
        arch_sources.push((format!("--simd-isa {}", config.simd_isa.as_str()), arch));
    }
    if let Some((first_opt, first_arch)) = arch_sources.first()
        && let Some((other_opt, other_arch)) = arch_sources
            .iter()
            .skip(1)
            .find(|(_, arch)| *arch != *first_arch)
    {
        bail!(
            "Conflicting target architectures: `{first_opt}` resolves to `{first_arch}`, but \
             `{other_opt}` resolves to `{other_arch}`. Align `--arch`, `--target-triple`, and \
             `--simd-isa` to the same CPU architecture (or pass `--simd-isa scalar`)."
        );
    }

    let requested_arch = arch_sources.first().map(|(_, arch)| *arch);
    let host = normalize_arch_name(host_arch);

    if is_default_host_cc(&cc, explicit_cc)
        && explicit_triple.is_none()
        && let Some(target_arch) = requested_arch
        && target_arch != host
    {
        let requested_label = explicit_arch
            .or_else(|| profile.map(|p| p.arch.as_str()))
            .unwrap_or(target_arch);
        let suggested_cc = suggested_cross_cc(target_arch);
        let suggested_triple = profile
            .and_then(|p| p.default_target_triple.as_deref())
            .or_else(|| default_triple_for_arch(target_arch))
            .unwrap_or("<target-triple>");
        bail!(
            "Target architecture `{requested_label}` ({target_arch}) does not match host \
             architecture `{host}`, and no cross-compiler or target triple was configured. \
             Pass `--cc {suggested_cc}` or `--cc clang --target-triple {suggested_triple}`."
        );
    }

    if let Some(triple) = explicit_triple
        && !is_clang_driver(&cc)
        && !cc_matches_target_triple(&cc, triple)
        && requested_arch != Some(host)
    {
        let suggested_cc = requested_arch.map_or("<target>-gcc", suggested_cross_cc);
        bail!(
            "`--target-triple {triple}` is not supported directly by non-Clang compiler driver \
             `{cc}`. Pass `--cc clang --target-triple {triple}` or a target-prefixed \
             cross-compiler such as `--cc {suggested_cc}`."
        );
    }

    let mut cc_args = vec!["-O3".to_string()];

    let inferred_cross_triple = if requested_arch.is_some_and(|a| a != host) {
        profile
            .and_then(|p| p.default_target_triple.as_deref())
            .or_else(|| requested_arch.and_then(default_triple_for_arch))
            .map(str::to_string)
    } else {
        None
    };
    let target_triple = explicit_triple
        .map(str::to_string)
        .or_else(|| target_triple_from_cc(&cc, host))
        .or(inferred_cross_triple);

    if is_clang_driver(&cc)
        && let Some(triple) = target_triple.as_deref()
    {
        push_unique(&mut cc_args, format!("--target={triple}"));
    }

    if let Some(sysroot) = explicit_sysroot {
        push_unique(&mut cc_args, format!("--sysroot={sysroot}"));
    }

    let has_explicit_target = explicit_arch.is_some()
        || explicit_triple.is_some()
        || explicit_cpu.is_some()
        || explicit_features.is_some()
        || config.simd_isa != SimdIsa::Scalar;

    if !has_explicit_target && is_default_host_cc(&cc, explicit_cc) {
        push_unique(&mut cc_args, "-march=native".to_string());
    } else {
        if let Some(cpu) = explicit_cpu {
            let effective_arch = requested_arch.unwrap_or(host);
            let cpu_flag = if matches!(effective_arch, "x86_64" | "x86") {
                format!("-march={cpu}")
            } else {
                format!("-mcpu={cpu}")
            };
            push_unique(&mut cc_args, cpu_flag);
        }

        let profile_default_simd = profile.and_then(|p| SimdIsa::try_parse(&p.simd_isa).ok());
        let profile_flags: Vec<&str> = if let Some(p) = profile
            && !p.cc_flags.is_empty()
            && profile_default_simd == Some(config.simd_isa)
        {
            p.cc_flags.iter().map(String::as_str).collect()
        } else {
            portable_flags_for_simd_isa(config.simd_isa).to_vec()
        };
        for flag in profile_flags {
            if explicit_cpu.is_some() && (flag.starts_with("-march=") || flag.starts_with("-mcpu="))
            {
                continue;
            }
            push_unique(&mut cc_args, flag.to_string());
        }

        if let Some(feats) = explicit_features {
            let effective_arch = requested_arch.unwrap_or(host);
            let (march_mods, extra_flags) = translate_target_features(feats, Some(effective_arch));
            if !march_mods.is_empty() {
                let target_idx = cc_args
                    .iter()
                    .position(|a| a.starts_with("-march=") || a.starts_with("-mcpu="));
                if let Some(idx) = target_idx {
                    let base = &mut cc_args[idx];
                    let existing: Vec<String> =
                        base.split('+').skip(1).map(|s| format!("+{s}")).collect();
                    for m in march_mods {
                        if !existing.contains(&m) {
                            base.push_str(&m);
                        }
                    }
                } else {
                    let mut arch_flag = String::from("-march=armv8-a");
                    for m in march_mods {
                        arch_flag.push_str(&m);
                    }
                    push_unique(&mut cc_args, arch_flag);
                }
            }
            for flag in extra_flags {
                push_unique(&mut cc_args, flag);
            }
        }
    }

    let mut linker_path: Option<String> = None;
    let mut gcc_linker_path: Option<String> = None;
    let (link_libs, ar) = match options.emit_format {
        NativeEmitFormat::Shared => {
            if options.ar.is_some() {
                bail!(
                    "Flag `--ar` applies only to `--emit-format static` \
                     (got `--emit-format shared`)"
                );
            }
            push_unique(&mut cc_args, "-shared".to_string());
            push_unique(&mut cc_args, "-fPIC".to_string());
            if let Some(raw_linker) = options.linker.as_deref() {
                let linker = raw_linker.trim();
                if linker.is_empty() {
                    bail!("Flag `--linker` must not be empty or whitespace-only");
                }
                let is_path = linker.contains('/') || linker.contains('\\');
                if !is_path {
                    push_unique(&mut cc_args, format!("-fuse-ld={linker}"));
                } else if is_clang_driver(&cc) {
                    linker_path = Some(linker.to_string());
                    push_unique(&mut cc_args, format!("--ld-path={linker}"));
                } else {
                    linker_path = Some(linker.to_string());
                    gcc_linker_path = Some(linker.to_string());
                }
            }
            let mut libs = Vec::new();
            for flag in &options.ldflags {
                if !flag.trim().is_empty() {
                    libs.push(flag.clone());
                }
            }
            libs.push("-lm".to_string());
            (libs, None)
        }
        NativeEmitFormat::Object => {
            if options.ar.is_some() {
                bail!(
                    "Flag `--ar` applies only to `--emit-format static` \
                     (got `--emit-format object`)"
                );
            }
            if options.linker.is_some() {
                bail!(
                    "Flag `--linker` applies only to `--emit-format shared` \
                     (got `--emit-format object`)"
                );
            }
            if !options.ldflags.is_empty() {
                bail!(
                    "Flag `--ldflag` applies only to `--emit-format shared` \
                     (got `--emit-format object`)"
                );
            }
            push_unique(&mut cc_args, "-c".to_string());
            push_unique(&mut cc_args, "-fPIC".to_string());
            (Vec::new(), None)
        }
        NativeEmitFormat::Static => {
            if options.linker.is_some() {
                bail!(
                    "Flag `--linker` applies only to `--emit-format shared` \
                     (got `--emit-format static`)"
                );
            }
            if !options.ldflags.is_empty() {
                bail!(
                    "Flag `--ldflag` applies only to `--emit-format shared` \
                     (got `--emit-format static`)"
                );
            }
            push_unique(&mut cc_args, "-c".to_string());
            push_unique(&mut cc_args, "-fPIC".to_string());
            (Vec::new(), Some(resolve_archiver(options, &cc)))
        }
    };

    for flag in &options.cflags {
        if !flag.trim().is_empty() {
            cc_args.push(flag.clone());
        }
    }

    Ok(NativeCompilePlan {
        cc,
        cc_args,
        link_libs,
        ar,
        emit_format: options.emit_format,
        target_triple,
        sysroot_path: explicit_sysroot.map(str::to_string),
        linker_path,
        gcc_linker_path,
    })
}

/// Compiled native artifact bytes together with effective OpenMP linkage status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledNativeOutput {
    /// Compiled shared library (`.so`), object (`.o`), or static archive (`.a`) bytes.
    pub bytes: Vec<u8>,
    /// Whether the compiled artifact was effectively built and linked with `-fopenmp`.
    pub openmp_enabled: bool,
}

pub(crate) fn format_openmp_explicit_error(
    cc_desc: &str,
    status: std::process::ExitStatus,
    stderr: &str,
) -> String {
    let detail = stderr.trim();
    let detail_str = if detail.is_empty() {
        "<no compiler stderr>"
    } else {
        detail
    };
    format!(
        "Explicit OpenMP compilation failed (`{cc_desc} -fopenmp` exited with {status}):\n\
         {detail_str}\n\
         Recovery: install OpenMP compiler/runtime support (e.g. `libgomp` or `libomp`), \
         or disable multi-threading with `intra_op_num_threads = 1` (`--threads 1` or \
         `--parallel=false`)."
    )
}

pub(crate) fn format_openmp_fallback_warning(
    cc_desc: &str,
    status: std::process::ExitStatus,
    stderr: &str,
) -> String {
    let detail = stderr.trim();
    let first_line = detail.lines().next().unwrap_or("<no compiler stderr>");
    format!(
        "[castforge:warning] Default OpenMP compilation failed (`{cc_desc} -fopenmp` exited \
         with {status}: {first_line}); falling back to single-threaded compilation without \
         `-fopenmp`. Install OpenMP support (e.g. `libgomp` or `libomp`) to enable \
         multi-threading, or pass `intra_op_num_threads = 1` (`--threads 1` / \
         `--parallel=false`) to silence this warning."
    )
}

fn native_artifact_cache_key(
    module: &Module,
    config: &TargetConfig,
    plan: &NativeCompilePlan,
    openmp_enabled: bool,
    cc_version: &str,
) -> String {
    let session_abi_version = crate::codegen::ARTIFACT_SESSION_ABI_VERSION.to_string();
    let cc_args = plan.cc_args.join("\0");
    let link_libs = plan.link_libs.join("\0");
    let ar = plan.ar.as_deref().unwrap_or("");
    let mut extra_fields = vec![
        ("session_abi_version", session_abi_version.as_str()),
        ("emit_format", plan.emit_format.as_str()),
        ("cc", &plan.cc),
        ("cc_version", cc_version),
        ("cc_args", &cc_args),
        ("link_libs", &link_libs),
        ("ar", ar),
    ];
    if let Some(gcc_linker_path) = plan.gcc_linker_path.as_deref() {
        extra_fields.push(("gcc_linker_path", gcc_linker_path));
    }
    crate::codegen::compute_artifact_cache_key_with_openmp(
        "native-c",
        module,
        config,
        openmp_enabled,
        &extra_fields,
    )
}

fn native_artifact_ext(emit_format: NativeEmitFormat) -> &'static str {
    match emit_format {
        NativeEmitFormat::Shared => "so",
        NativeEmitFormat::Object => "o",
        NativeEmitFormat::Static => "a",
    }
}

fn validate_native_compile_plan(plan: &NativeCompilePlan) -> Result<()> {
    if let Some(sysroot) = plan.sysroot_path.as_deref() {
        let meta = match fs::metadata(sysroot) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                bail!(
                    "Sysroot directory `--sysroot {sysroot}` does not exist. \
                     Pass an existing target sysroot directory."
                );
            }
            Err(err) => {
                bail!("Failed to inspect `--sysroot {sysroot}`: {err}");
            }
        };
        if !meta.is_dir() {
            bail!(
                "Sysroot path `--sysroot {sysroot}` is not a directory. \
                 Pass an existing target sysroot directory."
            );
        }
    }

    if let Some(linker) = plan.linker_path.as_deref() {
        #[cfg(not(unix))]
        if let Some(gcc_linker) = plan.gcc_linker_path.as_deref() {
            bail!(
                "Path-based `--linker {gcc_linker}` is not supported for non-Clang compiler `{}` \
                 on non-Unix platforms. Pass a linker name (e.g. `--linker lld`) or use \
                 `--cc clang`.",
                plan.cc
            );
        }
        let meta = match fs::metadata(linker) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                bail!(
                    "Linker path `--linker {linker}` does not exist. \
                     Pass an existing linker executable path or a linker name \
                     (e.g. `lld`, `mold`, `gold`, or `bfd`)."
                );
            }
            Err(err) => {
                bail!("Failed to inspect `--linker {linker}`: {err}");
            }
        };
        if !meta.is_file() {
            let kind_desc = if meta.is_dir() {
                "a directory"
            } else {
                "not a regular file"
            };
            bail!(
                "Linker path `--linker {linker}` is {kind_desc}, expected an executable file. \
                 Pass a linker executable path or a linker name (e.g. `lld`, `mold`, `gold`, or \
                 `bfd`)."
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o111 == 0 {
                bail!(
                    "Linker path `--linker {linker}` is not executable. \
                     Mark the binary executable (`chmod +x`) or pass a different linker path or \
                     name."
                );
            }
        }
    }

    Ok(())
}

fn stage_gcc_linker_flag(
    tmp_dir: &Path,
    cc: &str,
    gcc_linker_path: Option<&str>,
) -> Result<Option<std::ffi::OsString>> {
    let Some(linker_str) = gcc_linker_path else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        let _ = cc;
        let linker_path = Path::new(linker_str);
        let resolved = if linker_path.is_absolute() {
            linker_path.to_path_buf()
        } else {
            std::env::current_dir()
                .context("Failed to resolve current working directory for `--linker` path")?
                .join(linker_path)
        };
        let linker_bin = tmp_dir.join("linker_bin");
        fs::create_dir(&linker_bin).with_context(|| {
            format!(
                "Failed to create temporary linker staging directory `{}`",
                linker_bin.display()
            )
        })?;
        let staged_ld = linker_bin.join("ld");
        std::os::unix::fs::symlink(&resolved, &staged_ld).with_context(|| {
            format!(
                "Failed to symlink staged linker `{}` -> `{}`",
                staged_ld.display(),
                resolved.display()
            )
        })?;
        let mut flag = std::ffi::OsString::from("-B");
        flag.push(&linker_bin);
        Ok(Some(flag))
    }
    #[cfg(not(unix))]
    {
        let _ = tmp_dir;
        bail!(
            "Path-based `--linker {linker_str}` is not supported for non-Clang compiler `{cc}` \
             on non-Unix platforms. Pass a linker name (e.g. `--linker lld`) or use `--cc clang`."
        );
    }
}

fn compile_native_artifact_uncached(
    module: &Module,
    config: &TargetConfig,
    plan: &NativeCompilePlan,
) -> Result<CompiledNativeOutput> {
    let c_src = generate_code_with_config(module, CodegenTarget::C, config)?;
    let tmp_dir = create_secure_temp_dir("castforge_shlib")?;
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _tmp_guard = TempDirGuard(tmp_dir.clone());
    let src_path = tmp_dir.join("kernel.c");
    fs::write(&src_path, &c_src)?;

    let gcc_linker_b_flag =
        stage_gcc_linker_flag(&tmp_dir, &plan.cc, plan.gcc_linker_path.as_deref())?;

    let cc_out_path = match plan.emit_format {
        NativeEmitFormat::Shared => tmp_dir.join("libcastforge_kernel.so"),
        NativeEmitFormat::Object | NativeEmitFormat::Static => tmp_dir.join("castforge_kernel.o"),
    };

    let run_cc = |use_omp: bool| -> Result<std::process::Output> {
        let mut cmd = Command::new(&plan.cc);
        if let Some(ref b_flag) = gcc_linker_b_flag {
            cmd.arg(b_flag);
        }
        cmd.args(&plan.cc_args);
        if use_omp {
            cmd.arg("-fopenmp");
        }
        cmd.arg(&src_path);
        cmd.args(&plan.link_libs);
        cmd.arg("-o").arg(&cc_out_path);
        let label = format!("{} ({})", plan.cc, plan.emit_format.as_str());
        run_command_with_timeout(&mut cmd, Duration::from_secs(30), &label)
    };
    let use_omp = config.uses_openmp_parallel();
    let mut effective_openmp = use_omp;
    let mut out = run_cc(use_omp)?;
    if !out.status.success() && use_omp {
        let omp_stderr = String::from_utf8_lossy(&out.stderr);
        let cc_desc = format!("{} {}", plan.cc, plan.cc_args.join(" "));
        if config.requires_openmp_parallel() {
            bail!(
                "{}",
                format_openmp_explicit_error(&cc_desc, out.status, &omp_stderr)
            );
        }
        eprintln!(
            "{}",
            format_openmp_fallback_warning(&cc_desc, out.status, &omp_stderr)
        );
        effective_openmp = false;
        out = run_cc(false)?;
    }
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "`{} {}` exited with non-zero status {}: {stderr}",
            plan.cc,
            plan.cc_args.join(" "),
            out.status
        );
    }

    let final_path = if let Some(ar_bin) = &plan.ar {
        let archive_path = tmp_dir.join("libcastforge_kernel.a");
        let mut ar_cmd = Command::new(ar_bin);
        ar_cmd.arg("rcs").arg(&archive_path).arg(&cc_out_path);
        let ar_out =
            run_command_with_timeout(&mut ar_cmd, Duration::from_secs(30), "ar static lib")?;
        if !ar_out.status.success() {
            let stderr = String::from_utf8_lossy(&ar_out.stderr);
            bail!(
                "`{ar_bin} rcs` exited with non-zero status {}: {stderr}",
                ar_out.status
            );
        }
        archive_path
    } else {
        cc_out_path
    };

    let bytes = fs::read(&final_path).context("Failed to read compiled native artifact")?;
    Ok(CompiledNativeOutput {
        bytes,
        openmp_enabled: effective_openmp,
    })
}

/// Compiles `module` into a native shared library (`.so`), relocatable object (`.o`), or static
/// archive (`.a`) together with its effective OpenMP linkage status.
///
/// When `options.cache_dir` or `CASTFORGE_CACHE_DIR` is configured, checks and populates the
/// content-addressed disk artifact cache keyed by effective OpenMP state so single-threaded
/// fallback binaries never poison multi-threaded cache entries.
pub fn compile_native_artifact_detailed(
    module: &Module,
    config: &TargetConfig,
    options: &NativeCompileOptions,
) -> Result<CompiledNativeOutput> {
    let plan = plan_native_compile(config, options, std::env::consts::ARCH)?;
    validate_native_compile_plan(&plan)?;
    let resolved_cache = if options.no_cache {
        None
    } else {
        crate::codegen::resolve_cache_dir_detailed(options.cache_dir.as_deref())
    };
    if let Some(resolved) = resolved_cache {
        let cache = crate::codegen::DiskArtifactCache::new(resolved.path);
        let cc_version = cache.resolve_compiler_version(&plan.cc);
        let requested_omp = config.uses_openmp_parallel();
        let lookup_key =
            native_artifact_cache_key(module, config, &plan, requested_omp, &cc_version);
        let ext = native_artifact_ext(plan.emit_format);
        let candidate_path = cache.artifact_path(&lookup_key, ext);
        let existed_before =
            fs::symlink_metadata(&candidate_path).is_ok_and(|m| m.file_type().is_file());
        match cache.get_bytes(&lookup_key, ext) {
            Ok(Some(bytes)) => {
                return Ok(CompiledNativeOutput {
                    bytes,
                    openmp_enabled: requested_omp,
                });
            }
            Ok(None) => {}
            Err(err) => {
                if resolved.explicit {
                    return Err(err);
                }
                crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
                return compile_native_artifact_uncached(module, config, &plan);
            }
        }
        if existed_before {
            eprintln!(
                "warning: cached native artifact `{}` failed integrity verification; \
                 evicted entry and recompiling from source",
                candidate_path.display()
            );
        }
        let compiled = compile_native_artifact_uncached(module, config, &plan)?;
        let store_key = if compiled.openmp_enabled == requested_omp {
            lookup_key
        } else {
            native_artifact_cache_key(module, config, &plan, compiled.openmp_enabled, &cc_version)
        };
        let executable = plan.emit_format == NativeEmitFormat::Shared;
        match cache.put_atomic(&store_key, ext, &compiled.bytes, executable) {
            Ok(_) => {
                cache.record_compiler_version(&plan.cc, &cc_version);
            }
            Err(err) => {
                if resolved.explicit {
                    return Err(err);
                }
                crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
            }
        }
        return Ok(compiled);
    }
    compile_native_artifact_uncached(module, config, &plan)
}

/// Compiles `module` into a native shared library (`.so`), relocatable object (`.o`), or static
/// archive (`.a`) byte vector using `config` and cross-compilation `options`.
///
/// When `options.cache_dir` or `CASTFORGE_CACHE_DIR` is configured, checks and populates the
/// content-addressed disk artifact cache so warm hits skip C99 codegen and `cc` invocation.
pub fn compile_native_artifact(
    module: &Module,
    config: &TargetConfig,
    options: &NativeCompileOptions,
) -> Result<Vec<u8>> {
    Ok(compile_native_artifact_detailed(module, config, options)?.bytes)
}

/// Compiles `module` into a native shared library (`.so`) byte vector.
pub fn compile_shared_lib(module: &Module, config: &TargetConfig) -> Result<Vec<u8>> {
    compile_native_artifact(module, config, &NativeCompileOptions::default())
}

/// Cache origin metadata for a cached shared library hit so callers can evict and recompile
/// once if `dlopen` fails on a corrupt-but-hash-matched entry.
#[derive(Debug, Clone)]
pub(crate) struct CachedSharedLibOrigin {
    pub(crate) cache_root: std::path::PathBuf,
    pub(crate) key: String,
}

/// Compiles `module` into a native shared library (`.so`), using the persistent disk cache when
/// `cache_dir` (or `CASTFORGE_CACHE_DIR`) is configured and always returning verified in-memory
/// bytes so callers stage into a private temporary directory before loading.
pub fn compile_shared_lib_cached(
    module: &Module,
    config: &TargetConfig,
    cache_dir: Option<&Path>,
) -> Result<crate::codegen::CompiledArtifact> {
    let (artifact, _) = compile_shared_lib_cached_inner(module, config, cache_dir, false, false)?;
    Ok(artifact)
}

/// Compiles `module` into verified in-memory `.so` bytes together with optional disk-cache origin
/// metadata when served from cache, enabling single-retry eviction on `dlopen` failure.
pub(crate) fn compile_shared_lib_cached_for_session(
    module: &Module,
    config: &TargetConfig,
    cache_dir: Option<&Path>,
    no_cache: bool,
) -> Result<(
    crate::codegen::CompiledArtifact,
    Option<CachedSharedLibOrigin>,
)> {
    compile_shared_lib_cached_inner(module, config, cache_dir, no_cache, false)
}

/// Recompiles `module` cleanly from source, bypassing any existing cached `.so` lookup and
/// atomically repopulating the disk cache when configured.
pub(crate) fn recompile_shared_lib_cached(
    module: &Module,
    config: &TargetConfig,
    cache_dir: Option<&Path>,
    no_cache: bool,
) -> Result<crate::codegen::CompiledArtifact> {
    let (artifact, _) = compile_shared_lib_cached_inner(module, config, cache_dir, no_cache, true)?;
    Ok(artifact)
}

fn compile_shared_lib_cached_inner(
    module: &Module,
    config: &TargetConfig,
    cache_dir: Option<&Path>,
    no_cache: bool,
    skip_cache_read: bool,
) -> Result<(
    crate::codegen::CompiledArtifact,
    Option<CachedSharedLibOrigin>,
)> {
    let options = NativeCompileOptions {
        cache_dir: cache_dir.map(Path::to_path_buf),
        no_cache,
        ..NativeCompileOptions::default()
    };
    let plan = plan_native_compile(config, &options, std::env::consts::ARCH)?;
    let resolved_cache = if no_cache {
        None
    } else {
        crate::codegen::resolve_cache_dir_detailed(cache_dir)
    };
    if let Some(resolved) = resolved_cache {
        let cache = crate::codegen::DiskArtifactCache::new(resolved.path);
        let cc_version = cache.resolve_compiler_version(&plan.cc);
        let requested_omp = config.uses_openmp_parallel();
        let lookup_key =
            native_artifact_cache_key(module, config, &plan, requested_omp, &cc_version);
        if !skip_cache_read {
            let candidate_path = cache.artifact_path(&lookup_key, "so");
            let existed_before =
                fs::symlink_metadata(&candidate_path).is_ok_and(|m| m.file_type().is_file());
            match cache.get_bytes(&lookup_key, "so") {
                Ok(Some(bytes)) => {
                    return Ok((
                        crate::codegen::CompiledArtifact::InMemory {
                            bytes,
                            openmp_enabled: requested_omp,
                        },
                        Some(CachedSharedLibOrigin {
                            cache_root: cache.root().to_path_buf(),
                            key: lookup_key,
                        }),
                    ));
                }
                Ok(None) => {}
                Err(err) => {
                    if resolved.explicit {
                        return Err(err);
                    }
                    crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
                    let compiled = compile_native_artifact_uncached(module, config, &plan)?;
                    return Ok((
                        crate::codegen::CompiledArtifact::InMemory {
                            bytes: compiled.bytes,
                            openmp_enabled: compiled.openmp_enabled,
                        },
                        None,
                    ));
                }
            }
            if existed_before {
                eprintln!(
                    "warning: cached shared library `{}` failed integrity verification; \
                     evicted entry and recompiling from source",
                    candidate_path.display()
                );
            }
        }
        let compiled = compile_native_artifact_uncached(module, config, &plan)?;
        let store_key = if compiled.openmp_enabled == requested_omp {
            lookup_key
        } else {
            native_artifact_cache_key(module, config, &plan, compiled.openmp_enabled, &cc_version)
        };
        match cache.put_atomic(&store_key, "so", &compiled.bytes, true) {
            Ok(_) => {
                cache.record_compiler_version(&plan.cc, &cc_version);
            }
            Err(err) => {
                if resolved.explicit {
                    return Err(err);
                }
                crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
            }
        }
        return Ok((
            crate::codegen::CompiledArtifact::InMemory {
                bytes: compiled.bytes,
                openmp_enabled: compiled.openmp_enabled,
            },
            None,
        ));
    }
    let compiled = compile_native_artifact_uncached(module, config, &plan)?;
    Ok((
        crate::codegen::CompiledArtifact::InMemory {
            bytes: compiled.bytes,
            openmp_enabled: compiled.openmp_enabled,
        },
        None,
    ))
}

/// Emits portable C99 source code from a lowered [`LoopModule`].
pub fn emit_c_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_c_from_loop_ir_with_config(loop_mod, &TargetConfig::default())
}

/// Emits portable C99 source code from a lowered [`LoopModule`] parameterized by [`TargetConfig`].
pub fn emit_c_from_loop_ir_with_config(
    loop_mod: &LoopModule,
    config: &TargetConfig,
) -> Result<String> {
    let need_f16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::F16));
    let need_bf16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::BF16));
    let need_bool = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::Bool));
    let need_memcpy = loop_mod
        .kernels
        .iter()
        .any(|k| stmts_use_dense_const_fill(&k.body));
    let c99_opts = C99LoopEmitOptions {
        enable_openmp: config.uses_openmp_parallel(),
    };
    let mut out = String::with_capacity(estimate_loop_module_output_capacity(loop_mod));
    writeln!(out, "/* Auto-generated by CastForge C99 LoopIR Backend */")?;
    writeln!(out, "#include <math.h>")?;
    writeln!(out, "#include <stddef.h>")?;
    writeln!(out, "#include <stdint.h>")?;
    if need_bool {
        writeln!(out, "#include <stdbool.h>")?;
    }
    writeln!(out, "#include <stdint.h>")?;
    if need_f16 || need_bf16 || need_memcpy {
        writeln!(out, "#include <string.h>")?;
    }
    if loop_mod
        .kernels
        .iter()
        .any(|k| k.arena_len > STACK_ARENA_MAX_ELEMS || stmts_use_heap_alloc(&k.body))
    {
        writeln!(out, "#include <stdlib.h>")?;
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
    writeln!(out)?;
    emit_half_conversion_helpers(&mut out, LoopDialect::C99, need_f16, need_bf16)?;
    super::loop_emit::emit_round_ties_even_helpers(&mut out, LoopDialect::C99, loop_mod)?;
    let ordered: Vec<_> = loop_mod
        .kernels
        .iter()
        .filter(|k| k.is_private)
        .chain(loop_mod.kernels.iter().filter(|k| !k.is_private))
        .collect();
    for kernel in ordered {
        let mut sig: Vec<String> = Vec::with_capacity(kernel.params.len() + kernel.outputs.len());
        let mut param_names: Vec<String> =
            Vec::with_capacity(kernel.params.len() + kernel.outputs.len());
        for (n, _) in &kernel.params {
            let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::C99);
            sig.push(format!("const {ty}* restrict {n}"));
            param_names.push(n.clone());
        }
        for (out_name, _) in &kernel.outputs {
            let out_ty = target_type_name(kernel.buffer_dtype(out_name), LoopDialect::C99);
            sig.push(format!("{out_ty}* restrict {out_name}"));
            param_names.push(out_name.clone());
        }
        let out_names: Vec<&str> = kernel.outputs.iter().map(|(n, _)| n.as_str()).collect();
        let prefix = if kernel.is_private { "static " } else { "" };
        let mut impl_sig = sig.clone();
        impl_sig.push("int32_t cf_requested_threads".to_string());
        impl_sig.push("float* cf_ext_arena".to_string());
        impl_sig.push("size_t cf_ext_arena_elems".to_string());
        let mut heap_allocs = Vec::new();
        let use_arena = kernel.arena_len > 0 && !kernel.arena_offsets.is_empty();
        let arena_elems = if use_arena { kernel.arena_len } else { 0 };
        let heap_arena = use_arena && kernel.arena_len > STACK_ARENA_MAX_ELEMS;
        let stack_arena = use_arena && !heap_arena;
        if stack_arena {
            let mut kernel_sig = sig.clone();
            kernel_sig.push("int32_t cf_requested_threads".to_string());
            kernel_sig.push("float* cf_arena_ptr".to_string());
            writeln!(
                out,
                "static int32_t {}__cf_kernel({}) {{",
                kernel.name,
                kernel_sig.join(", ")
            )?;
            writeln!(
                out,
                "    const int cf_num_threads = cf_resolve_num_threads(cf_requested_threads);"
            )?;
            writeln!(out, "    (void)cf_num_threads;")?;
            writeln!(out, "    (void)cf_arena_ptr;")?;
        } else {
            writeln!(
                out,
                "static int32_t {}__cf_impl({}) {{",
                kernel.name,
                impl_sig.join(", ")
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
            writeln!(out, "    float* cf_arena_ptr = NULL;")?;
            writeln!(out, "    if (cf_ext_arena != NULL) {{")?;
            writeln!(
                out,
                "        if (cf_ext_arena_elems < (size_t){}ULL) return -2;",
                kernel.arena_len
            )?;
            writeln!(out, "        cf_arena_ptr = cf_ext_arena;")?;
            writeln!(out, "    }} else {{")?;
            writeln!(
                out,
                "        cf_arena_ptr = (float*)calloc({}u, sizeof(float));",
                kernel.arena_len
            )?;
            writeln!(out, "        if (!cf_arena_ptr) return -1;")?;
            writeln!(out, "        cf_arena_owned = 1;")?;
            writeln!(out, "    }}")?;
        }
        for stmt in &kernel.body {
            if use_arena
                && let crate::codegen::LoopStmt::Alloc { name, .. } = stmt
                && !kernel.is_output_buffer(name)
                && let Some(&off) = kernel.arena_offsets.get(name)
            {
                writeln!(out, "    float* {name} = cf_arena_ptr + {off};")?;
                continue;
            }
            emit_c_family_loop_stmt_with_options(
                &mut out,
                stmt,
                &out_names,
                LoopDialect::C99,
                "0",
                1,
                false,
                false,
                &kernel.buffer_dtypes,
                Some(&mut heap_allocs),
                config.dense_const_fast_threshold,
                c99_opts,
            )?;
        }
        for name in heap_allocs {
            writeln!(out, "    free({name});")?;
        }
        if heap_arena {
            writeln!(out, "    if (cf_arena_owned) free(cf_arena_ptr);")?;
        }
        writeln!(out, "    return 0;")?;
        writeln!(out, "}}\n")?;

        if stack_arena {
            let mut fallback_params = sig.clone();
            fallback_params.push("int32_t cf_requested_threads".to_string());
            let mut fallback_call = param_names.clone();
            fallback_call.push("cf_requested_threads".to_string());
            fallback_call.push("cf_arena".to_string());
            writeln!(out, "#if defined(__GNUC__) || defined(__clang__)")?;
            writeln!(out, "__attribute__((noinline))")?;
            writeln!(out, "#endif")?;
            writeln!(
                out,
                "static int32_t {}__cf_stack_fallback({}) {{",
                kernel.name,
                fallback_params.join(", ")
            )?;
            writeln!(out, "    float cf_arena[{}];", kernel.arena_len)?;
            writeln!(
                out,
                "    return {}__cf_kernel({});",
                kernel.name,
                fallback_call.join(", ")
            )?;
            writeln!(out, "}}\n")?;

            let mut ext_call = param_names.clone();
            ext_call.push("cf_requested_threads".to_string());
            ext_call.push("cf_ext_arena".to_string());
            let mut fallback_invoke = param_names.clone();
            fallback_invoke.push("cf_requested_threads".to_string());
            writeln!(
                out,
                "static int32_t {}__cf_impl({}) {{",
                kernel.name,
                impl_sig.join(", ")
            )?;
            writeln!(out, "    if (cf_ext_arena != NULL) {{")?;
            writeln!(
                out,
                "        if (cf_ext_arena_elems < (size_t){}ULL) return -2;",
                kernel.arena_len
            )?;
            writeln!(
                out,
                "        return {}__cf_kernel({});",
                kernel.name,
                ext_call.join(", ")
            )?;
            writeln!(out, "    }}")?;
            writeln!(
                out,
                "    return {}__cf_stack_fallback({});",
                kernel.name,
                fallback_invoke.join(", ")
            )?;
            writeln!(out, "}}\n")?;
        }

        let mut legacy_call = param_names.clone();
        legacy_call.push("0".to_string());
        legacy_call.push("NULL".to_string());
        legacy_call.push("0".to_string());
        writeln!(out, "{prefix}void {}({}) {{", kernel.name, sig.join(", "))?;
        writeln!(
            out,
            "    (void){}__cf_impl({});",
            kernel.name,
            legacy_call.join(", ")
        )?;
        writeln!(out, "}}\n")?;

        if !kernel.is_private {
            let ws_const = format!("{}_WORKSPACE_F32_ELEMS", kernel.name.to_ascii_uppercase());
            writeln!(out, "#define {ws_const} ((size_t){arena_elems}ULL)\n")?;
            let mut ws_sig = sig;
            ws_sig.push("float* arena".to_string());
            ws_sig.push("size_t arena_elems".to_string());
            let mut ws_call = param_names;
            ws_call.push("0".to_string());
            ws_call.push("arena".to_string());
            ws_call.push("arena_elems".to_string());
            writeln!(
                out,
                "int32_t {}_with_workspace({}) {{",
                kernel.name,
                ws_sig.join(", ")
            )?;
            writeln!(
                out,
                "    return {}__cf_impl({});",
                kernel.name,
                ws_call.join(", ")
            )?;
            writeln!(out, "}}\n")?;

            let mut call_args = Vec::with_capacity(kernel.params.len() + kernel.outputs.len() + 3);
            for (idx, (n, _)) in kernel.params.iter().enumerate() {
                let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::C99);
                call_args.push(format!("(const {ty}*)inputs[{idx}]"));
            }
            for (idx, (n, _)) in kernel.outputs.iter().enumerate() {
                let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::C99);
                call_args.push(format!("({ty}*)outputs[{idx}]"));
            }
            call_args.push("intra_op_num_threads".to_string());
            call_args.push("arena".to_string());
            call_args.push("arena_elems".to_string());
            writeln!(
                out,
                "int32_t {}__cf_session_entry(\
                 const void* const* inputs, void* const* outputs, \
                 int32_t intra_op_num_threads, float* arena, size_t arena_elems) {{",
                kernel.name
            )?;
            writeln!(out, "    (void)inputs;")?;
            writeln!(out, "    (void)outputs;")?;
            writeln!(
                out,
                "    return {}__cf_impl({});",
                kernel.name,
                call_args.join(", ")
            )?;
            writeln!(out, "}}\n")?;
        }
    }
    Ok(out)
}

/// C/C++ Header Translator (`Ir(Module) -> Text(C Header)`).
#[derive(Default)]
pub struct CHeaderTranslator;

impl Translator for CHeaderTranslator {
    fn name(&self) -> &str {
        "codegen-header"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        Ok(Payload::Text(emit_c_header(&module)?))
    }
}

/// Native Binary Artifact Translator (`Ir(Module) -> Bytes(.so / .o / .a)`).
#[derive(Default)]
pub struct SharedLibTranslator {
    pub config: TargetConfig,
    pub options: NativeCompileOptions,
}

impl Translator for SharedLibTranslator {
    fn name(&self) -> &str {
        "compile-lib"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "bytes"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        Ok(Payload::Bytes(compile_native_artifact(
            &module,
            &self.config,
            &self.options,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::config::ArchDeviceClass;

    #[test]
    fn test_native_emit_format_parse() {
        assert_eq!(
            NativeEmitFormat::try_parse("shared").expect("shared"),
            NativeEmitFormat::Shared
        );
        assert_eq!(
            NativeEmitFormat::try_parse("object").expect("object"),
            NativeEmitFormat::Object
        );
        assert_eq!(
            NativeEmitFormat::try_parse("static").expect("static"),
            NativeEmitFormat::Static
        );
        assert_eq!(
            NativeEmitFormat::try_parse("o").expect("o alias"),
            NativeEmitFormat::Object
        );
        assert_eq!(
            NativeEmitFormat::try_parse("archive").expect("archive alias"),
            NativeEmitFormat::Static
        );
        assert!(NativeEmitFormat::try_parse("invalid_fmt").is_err());
    }

    #[test]
    fn test_arch_profile_catalog_compiler_metadata() {
        let catalog = target_catalog();
        for profile_name in [
            "x86_64-avx2",
            "x86_64-avx512",
            "aarch64-neon",
            "aarch64-sve",
            "riscv64-rvv",
            "wasm32-simd128",
        ] {
            let spec = catalog
                .find_arch_profile(profile_name)
                .unwrap_or_else(|| panic!("missing profile {profile_name}"));
            assert!(
                spec.default_target_triple.is_some(),
                "{profile_name} must define default_target_triple"
            );
            assert!(
                !spec.cc_flags.is_empty(),
                "{profile_name} must define portable cc_flags"
            );
        }
    }

    #[test]
    fn test_plan_host_default_uses_march_native() {
        let cfg = TargetConfig::default();
        let opts = NativeCompileOptions::default();
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("host default plan");
        assert_eq!(plan.cc, "cc");
        assert!(plan.cc_args.contains(&"-O3".to_string()));
        assert!(plan.cc_args.contains(&"-march=native".to_string()));
        assert!(plan.cc_args.contains(&"-shared".to_string()));
        assert!(plan.cc_args.contains(&"-fPIC".to_string()));
        assert_eq!(plan.link_libs, vec!["-lm".to_string()]);
        assert!(plan.ar.is_none());
    }

    #[test]
    fn test_plan_portable_avx2_omits_march_native() {
        let cfg = TargetConfig::for_arch("x86_64-avx2");
        let opts = NativeCompileOptions {
            arch: Some("x86_64-avx2".to_string()),
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("portable avx2 plan");
        assert_eq!(plan.cc, "cc");
        assert!(plan.cc_args.contains(&"-mavx2".to_string()));
        assert!(plan.cc_args.contains(&"-mfma".to_string()));
        assert!(!plan.cc_args.contains(&"-march=native".to_string()));
        assert!(plan.cc_args.contains(&"-shared".to_string()));
        assert!(plan.cc_args.contains(&"-fPIC".to_string()));
    }

    #[test]
    fn test_plan_simd_isa_without_arch_uses_portable_flags() {
        let cfg = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
        let opts = NativeCompileOptions::default();
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("simd isa plan");
        assert!(plan.cc_args.contains(&"-mavx2".to_string()));
        assert!(plan.cc_args.contains(&"-mfma".to_string()));
        assert!(!plan.cc_args.contains(&"-march=native".to_string()));
    }

    #[test]
    fn test_plan_clang_cross_compile_triple_cpu_features_object() {
        let cfg = TargetConfig::for_arch("aarch64-neon");
        let opts = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            target_cpu: Some("cortex-a76".to_string()),
            target_features: Some("+neon,-fp16".to_string()),
            cc: Some("clang".to_string()),
            ar: None,
            emit_format: NativeEmitFormat::Object,
            cache_dir: None,
            no_cache: false,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("clang aarch64 plan");
        assert_eq!(plan.cc, "clang");
        assert!(
            plan.cc_args
                .contains(&"--target=aarch64-linux-gnu".to_string())
        );
        assert!(
            plan.cc_args
                .contains(&"-mcpu=cortex-a76+simd+nofp16".to_string()),
            "got {:?}",
            plan.cc_args
        );
        assert!(!plan.cc_args.contains(&"-march=armv8-a+simd".to_string()));
        assert!(!plan.cc_args.contains(&"-mneon".to_string()));
        assert!(!plan.cc_args.contains(&"-mno-fp16".to_string()));
        assert!(plan.cc_args.contains(&"-c".to_string()));
        assert!(plan.cc_args.contains(&"-fPIC".to_string()));
        assert!(!plan.cc_args.contains(&"-shared".to_string()));
        assert!(plan.link_libs.is_empty());
        assert!(plan.ar.is_none());
    }

    #[test]
    fn test_plan_gcc_cross_compile_and_prefix_matched_archiver() {
        let cfg = TargetConfig::for_arch("riscv64-rvv");
        let opts = NativeCompileOptions {
            arch: Some("riscv64-rvv".to_string()),
            cc: Some("/usr/bin/riscv64-linux-gnu-gcc".to_string()),
            emit_format: NativeEmitFormat::Static,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("gcc riscv64 plan");
        assert_eq!(plan.cc, "/usr/bin/riscv64-linux-gnu-gcc");
        assert!(!plan.cc_args.iter().any(|a| a.starts_with("--target=")));
        assert!(plan.cc_args.contains(&"-march=rv64gcv".to_string()));
        assert!(plan.cc_args.contains(&"-c".to_string()));
        assert!(plan.cc_args.contains(&"-fPIC".to_string()));
        assert!(plan.link_libs.is_empty());
        assert_eq!(plan.ar.as_deref(), Some("/usr/bin/riscv64-linux-gnu-ar"));
    }

    #[test]
    fn test_plan_x86_target_cpu_uses_march_and_deduplicates_features() {
        let cfg = TargetConfig::for_arch("x86_64-avx2");
        let opts = NativeCompileOptions {
            arch: Some("x86_64-avx2".to_string()),
            target_cpu: Some("skylake".to_string()),
            target_features: Some("+avx2,+bmi2,-avx512f".to_string()),
            ar: Some("llvm-ar".to_string()),
            emit_format: NativeEmitFormat::Static,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("x86 skylake plan");
        assert!(plan.cc_args.contains(&"-march=skylake".to_string()));
        assert_eq!(
            plan.cc_args.iter().filter(|a| *a == "-mavx2").count(),
            1,
            "duplicate -mavx2 should be deduplicated"
        );
        assert!(plan.cc_args.contains(&"-mfma".to_string()));
        assert!(plan.cc_args.contains(&"-mbmi2".to_string()));
        assert!(plan.cc_args.contains(&"-mno-avx512f".to_string()));
        assert_eq!(plan.ar.as_deref(), Some("llvm-ar"));
    }

    #[test]
    fn test_plan_rejects_cross_arch_with_default_host_cc() {
        let cfg_arm = TargetConfig::for_arch("aarch64-neon");
        let opts_arm = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            ..NativeCompileOptions::default()
        };
        let err = plan_native_compile(&cfg_arm, &opts_arm, "x86_64")
            .expect_err("aarch64 on x86_64 without --cc or --target-triple must fail");
        let msg = err.to_string();
        assert!(msg.contains("--cc"), "expected --cc hint in `{msg}`");
        assert!(
            msg.contains("--target-triple"),
            "expected --target-triple hint in `{msg}`"
        );

        let cfg_rv = TargetConfig::for_arch("riscv64-rvv");
        let opts_rv = NativeCompileOptions {
            arch: Some("riscv64-rvv".to_string()),
            ..NativeCompileOptions::default()
        };
        assert!(plan_native_compile(&cfg_rv, &opts_rv, "x86_64").is_err());

        let cfg_x86 = TargetConfig::for_arch("x86_64-avx2");
        let opts_x86 = NativeCompileOptions {
            arch: Some("x86_64-avx2".to_string()),
            ..NativeCompileOptions::default()
        };
        assert!(plan_native_compile(&cfg_x86, &opts_x86, "aarch64").is_err());
    }

    #[test]
    fn test_plan_wasm32_clang_infers_default_triple() {
        let cfg = TargetConfig::for_arch("wasm32-simd128");
        let opts = NativeCompileOptions {
            arch: Some("wasm32-simd128".to_string()),
            cc: Some("clang-18".to_string()),
            emit_format: NativeEmitFormat::Object,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("wasm32 clang plan");
        assert!(
            plan.cc_args
                .contains(&"--target=wasm32-unknown-unknown".to_string())
        );
        assert!(plan.cc_args.contains(&"-msimd128".to_string()));
        assert!(plan.cc_args.contains(&"-c".to_string()));
        assert!(plan.ar.is_none());
    }

    #[test]
    fn test_compile_native_artifact_shared_object_and_static() {
        let src = concat!(
            "module @add_test {\n",
            "  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::parser::parse_mlir(src).expect("parse mlir");
        let cfg = TargetConfig::default();

        let obj_bytes = compile_native_artifact(
            &module,
            &cfg,
            &NativeCompileOptions {
                emit_format: NativeEmitFormat::Object,
                ..NativeCompileOptions::default()
            },
        )
        .expect("compile object");
        assert!(obj_bytes.len() > 64, "object file should be non-empty");
        #[cfg(target_os = "linux")]
        assert_eq!(&obj_bytes[..4], b"\x7fELF");

        let static_bytes = compile_native_artifact(
            &module,
            &cfg,
            &NativeCompileOptions {
                emit_format: NativeEmitFormat::Static,
                ..NativeCompileOptions::default()
            },
        )
        .expect("compile static archive");
        assert!(
            static_bytes.starts_with(b"!<arch>\n"),
            "static library should start with ar magic header"
        );

        let shared_bytes = compile_native_artifact(
            &module,
            &cfg,
            &NativeCompileOptions {
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
        )
        .expect("compile shared lib");
        assert!(shared_bytes.len() > 64, "shared lib should be non-empty");
        #[cfg(target_os = "linux")]
        assert_eq!(&shared_bytes[..4], b"\x7fELF");

        let cross_arch = if std::env::consts::ARCH == "aarch64" {
            "x86_64-avx2"
        } else {
            "aarch64-neon"
        };
        let cross_err = compile_native_artifact(
            &module,
            &TargetConfig::for_arch(cross_arch),
            &NativeCompileOptions {
                arch: Some(cross_arch.to_string()),
                ..NativeCompileOptions::default()
            },
        )
        .expect_err("cross-arch without --cc or --target-triple must fail");
        assert!(cross_err.to_string().contains("--cc"));
    }

    #[test]
    fn test_plan_aarch64_features_and_non_clang_triple_guard() {
        let cfg = TargetConfig::for_arch("aarch64-neon");
        let opts_clang = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            target_features: Some("+neon,-fp16".to_string()),
            cc: Some("clang".to_string()),
            ..NativeCompileOptions::default()
        };
        let plan_clang = plan_native_compile(&cfg, &opts_clang, "x86_64").expect("clang aarch64");
        assert!(
            plan_clang
                .cc_args
                .contains(&"--target=aarch64-linux-gnu".to_string())
        );
        assert!(
            plan_clang
                .cc_args
                .contains(&"-march=armv8-a+simd+nofp16".to_string()),
            "expected merged AArch64 -march flag, got {:?}",
            plan_clang.cc_args
        );
        assert!(!plan_clang.cc_args.iter().any(|a| a == "-mneon"));
        assert!(!plan_clang.cc_args.iter().any(|a| a == "-mno-fp16"));

        let opts_plain_gcc = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            cc: Some("gcc".to_string()),
            ..NativeCompileOptions::default()
        };
        let err = plan_native_compile(&cfg, &opts_plain_gcc, "x86_64")
            .expect_err("plain gcc must reject cross --target-triple");
        assert!(
            err.to_string().contains("--cc clang"),
            "unexpected error: {err}"
        );

        let opts_cross_gcc = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            cc: Some("aarch64-linux-gnu-gcc".to_string()),
            ..NativeCompileOptions::default()
        };
        let plan_gcc =
            plan_native_compile(&cfg, &opts_cross_gcc, "x86_64").expect("cross gcc aarch64");
        assert!(!plan_gcc.cc_args.iter().any(|a| a.starts_with("--target=")));
    }

    #[test]
    fn test_plan_native_compile_rejects_ar_for_non_static_formats() {
        let cfg = TargetConfig::default();
        for fmt in [NativeEmitFormat::Shared, NativeEmitFormat::Object] {
            let opts = NativeCompileOptions {
                ar: Some("llvm-ar".to_string()),
                emit_format: fmt,
                ..NativeCompileOptions::default()
            };
            let err = plan_native_compile(&cfg, &opts, "x86_64")
                .expect_err("--ar must be rejected for shared and object formats");
            let msg = err.to_string();
            assert!(
                msg.contains("--ar") && msg.contains("--emit-format static"),
                "unexpected error for {fmt:?}: {msg}"
            );
        }

        let static_opts = NativeCompileOptions {
            ar: Some("llvm-ar".to_string()),
            emit_format: NativeEmitFormat::Static,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &static_opts, "x86_64")
            .expect("--ar should be accepted for static format");
        assert_eq!(plan.ar.as_deref(), Some("llvm-ar"));
    }

    #[test]
    fn test_arch_profile_catalog_device_class_metadata() {
        let catalog = target_catalog();
        for cpu_name in [
            "x86_64-avx2",
            "x86_64-avx512",
            "aarch64-neon",
            "aarch64-sve",
            "apple-m-series",
            "riscv64-rvv",
            "wasm32-simd128",
        ] {
            let spec = catalog
                .find_arch_profile(cpu_name)
                .unwrap_or_else(|| panic!("missing CPU profile {cpu_name}"));
            assert_eq!(spec.device_class, ArchDeviceClass::Cpu);
            assert!(spec.device_class.is_cpu());
            assert!(!spec.device_class.is_gpu());
            assert_eq!(spec.device_class.as_str(), "cpu");
        }
        for (gpu_name, expected_target) in [
            ("cuda-sm80", "cuda"),
            ("nvidia-hopper", "cuda"),
            ("nvidia-blackwell", "cuda"),
            ("rocm-gfx90a", "hip"),
        ] {
            let spec = catalog
                .find_arch_profile(gpu_name)
                .unwrap_or_else(|| panic!("missing GPU profile {gpu_name}"));
            assert_eq!(spec.device_class, ArchDeviceClass::Gpu);
            assert!(spec.device_class.is_gpu());
            assert!(!spec.device_class.is_cpu());
            assert_eq!(spec.device_class.as_str(), "gpu");
            assert_eq!(spec.recommended_target.as_deref(), Some(expected_target));
        }
    }

    #[test]
    fn test_plan_rejects_gpu_profiles_with_target_recommendation() {
        for (profile_name, expected_target) in [
            ("cuda-sm80", "-t cuda"),
            ("nvidia-hopper", "-t cuda"),
            ("nvidia-blackwell", "-t cuda"),
            ("rocm-gfx90a", "-t hip"),
            ("h100", "-t cuda"),
        ] {
            let cfg = TargetConfig::for_arch(profile_name);
            let opts = NativeCompileOptions {
                arch: Some(profile_name.to_string()),
                ..NativeCompileOptions::default()
            };
            let err = plan_native_compile(&cfg, &opts, "x86_64")
                .expect_err("GPU profile must be rejected for native CPU library build");
            let msg = err.to_string();
            assert!(
                msg.contains(profile_name),
                "expected profile `{profile_name}` in `{msg}`"
            );
            assert!(
                msg.contains("GPU profile"),
                "expected GPU profile explanation in `{msg}`"
            );
            assert!(
                msg.contains(expected_target),
                "expected `{expected_target}` recommendation in `{msg}`"
            );
            assert!(
                msg.contains("x86_64-avx2"),
                "expected CPU profile suggestions in `{msg}`"
            );
        }
    }

    #[test]
    fn test_plan_rejects_conflicting_arch_triple_and_simd_isa() {
        // 1. --arch x86_64-avx2 --cc clang --target-triple aarch64-linux-gnu
        let cfg_x86 = TargetConfig::for_arch("x86_64-avx2");
        let opts_conflict = NativeCompileOptions {
            arch: Some("x86_64-avx2".to_string()),
            cc: Some("clang".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            ..NativeCompileOptions::default()
        };
        let err = plan_native_compile(&cfg_x86, &opts_conflict, "x86_64")
            .expect_err("conflicting --arch and --target-triple must fail");
        let msg = err.to_string();
        assert!(msg.contains("x86_64"), "expected x86_64 in `{msg}`");
        assert!(msg.contains("aarch64"), "expected aarch64 in `{msg}`");
        assert!(
            msg.contains("--target-triple aarch64-linux-gnu") && msg.contains("--arch x86_64-avx2"),
            "expected both conflicting flags in `{msg}`"
        );

        // 2. --arch aarch64-neon --simd-isa avx2
        let cfg_arm_avx2 = TargetConfig::for_arch("aarch64-neon").with_simd_isa(SimdIsa::Avx2);
        let opts_arm = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            cc: Some("clang".to_string()),
            ..NativeCompileOptions::default()
        };
        let err_arm = plan_native_compile(&cfg_arm_avx2, &opts_arm, "x86_64")
            .expect_err("conflicting --arch aarch64-neon and --simd-isa avx2 must fail");
        let msg_arm = err_arm.to_string();
        assert!(
            msg_arm.contains("aarch64") && msg_arm.contains("x86_64"),
            "expected both architectures in `{msg_arm}`"
        );
        assert!(
            msg_arm.contains("--arch aarch64-neon") && msg_arm.contains("--simd-isa avx2"),
            "expected both conflicting flags in `{msg_arm}`"
        );

        // 3. --target-triple aarch64-linux-gnu --simd-isa avx2
        let cfg_avx2 = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
        let opts_triple = NativeCompileOptions {
            target_triple: Some("aarch64-linux-gnu".to_string()),
            cc: Some("clang".to_string()),
            ..NativeCompileOptions::default()
        };
        let err_triple = plan_native_compile(&cfg_avx2, &opts_triple, "x86_64")
            .expect_err("conflicting --target-triple and --simd-isa avx2 must fail");
        let msg_triple = err_triple.to_string();
        assert!(
            msg_triple.contains("aarch64") && msg_triple.contains("x86_64"),
            "expected both architectures in `{msg_triple}`"
        );
        assert!(
            msg_triple.contains("--target-triple aarch64-linux-gnu")
                && msg_triple.contains("--simd-isa avx2"),
            "expected both conflicting flags in `{msg_triple}`"
        );
    }

    #[test]
    fn test_plan_compatible_simd_isa_override_replaces_profile_cc_flags() {
        // --arch x86_64-avx2 --simd-isa scalar omits -mavx2 and -mfma
        let cfg_scalar = TargetConfig::for_arch("x86_64-avx2").with_simd_isa(SimdIsa::Scalar);
        let opts_x86 = NativeCompileOptions {
            arch: Some("x86_64-avx2".to_string()),
            ..NativeCompileOptions::default()
        };
        let plan_scalar =
            plan_native_compile(&cfg_scalar, &opts_x86, "x86_64").expect("scalar override plan");
        assert!(
            !plan_scalar.cc_args.contains(&"-mavx2".to_string()),
            "scalar override must omit -mavx2: {:?}",
            plan_scalar.cc_args
        );
        assert!(
            !plan_scalar.cc_args.contains(&"-mfma".to_string()),
            "scalar override must omit -mfma: {:?}",
            plan_scalar.cc_args
        );
        assert!(
            !plan_scalar.cc_args.contains(&"-march=native".to_string()),
            "explicit --arch must still omit -march=native: {:?}",
            plan_scalar.cc_args
        );

        // --arch x86_64-avx2 --simd-isa avx512 uses portable AVX-512 flags
        let cfg_avx512 = TargetConfig::for_arch("x86_64-avx2").with_simd_isa(SimdIsa::Avx512);
        let plan_avx512 =
            plan_native_compile(&cfg_avx512, &opts_x86, "x86_64").expect("avx512 override plan");
        assert!(plan_avx512.cc_args.contains(&"-mavx512f".to_string()));
        assert!(plan_avx512.cc_args.contains(&"-mfma".to_string()));
        assert!(!plan_avx512.cc_args.contains(&"-mavx2".to_string()));

        // --arch aarch64-neon --simd-isa scalar --cc clang --target-triple aarch64-linux-gnu
        let cfg_arm_scalar = TargetConfig::for_arch("aarch64-neon").with_simd_isa(SimdIsa::Scalar);
        let opts_arm_clang = NativeCompileOptions {
            arch: Some("aarch64-neon".to_string()),
            target_triple: Some("aarch64-linux-gnu".to_string()),
            cc: Some("clang".to_string()),
            ..NativeCompileOptions::default()
        };
        let plan_arm_scalar = plan_native_compile(&cfg_arm_scalar, &opts_arm_clang, "x86_64")
            .expect("aarch64 scalar override plan");
        assert!(
            plan_arm_scalar
                .cc_args
                .contains(&"--target=aarch64-linux-gnu".to_string())
        );
        assert!(
            !plan_arm_scalar
                .cc_args
                .contains(&"-march=armv8-a+simd".to_string()),
            "scalar override must omit profile NEON flag: {:?}",
            plan_arm_scalar.cc_args
        );
    }

    #[test]
    fn test_plan_native_compile_resolves_target_triple() {
        let host_plan = plan_native_compile(
            &TargetConfig::default(),
            &NativeCompileOptions::default(),
            "x86_64",
        )
        .expect("host default plan");
        assert_eq!(host_plan.target_triple, None);

        let clang_aarch64 = plan_native_compile(
            &TargetConfig::for_arch("aarch64-neon"),
            &NativeCompileOptions {
                arch: Some("aarch64-neon".to_string()),
                cc: Some("clang".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("clang aarch64 plan");
        assert_eq!(
            clang_aarch64.target_triple.as_deref(),
            Some("aarch64-unknown-linux-gnu")
        );
        assert!(
            clang_aarch64
                .cc_args
                .contains(&"--target=aarch64-unknown-linux-gnu".to_string())
        );

        let gcc_prefixed = plan_native_compile(
            &TargetConfig::default(),
            &NativeCompileOptions {
                cc: Some("/usr/bin/aarch64-linux-gnu-gcc".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("prefixed cross gcc plan");
        assert_eq!(
            gcc_prefixed.target_triple.as_deref(),
            Some("aarch64-linux-gnu")
        );

        let explicit = plan_native_compile(
            &TargetConfig::for_arch("aarch64-neon"),
            &NativeCompileOptions {
                arch: Some("aarch64-neon".to_string()),
                target_triple: Some("aarch64-apple-darwin".to_string()),
                cc: Some("clang".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("explicit triple plan");
        assert_eq!(
            explicit.target_triple.as_deref(),
            Some("aarch64-apple-darwin")
        );

        let wrapper = plan_native_compile(
            &TargetConfig::default(),
            &NativeCompileOptions {
                cc: Some("/tmp/my-wrapper-clang".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("hyphenated wrapper plan");
        assert_eq!(wrapper.target_triple, None);

        let musl_cross = plan_native_compile(
            &TargetConfig::for_arch("aarch64-neon"),
            &NativeCompileOptions {
                arch: Some("aarch64-neon".to_string()),
                cc: Some("aarch64-alpine-linux-musl-gcc".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("musl cross gcc plan");
        assert_eq!(
            musl_cross.target_triple.as_deref(),
            Some("aarch64-alpine-linux-musl")
        );
    }

    #[test]
    fn test_native_artifact_cache_key_changes_with_compiler_version() {
        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig::default();
        let plan = plan_native_compile(&cfg, &NativeCompileOptions::default(), "x86_64")
            .expect("native compile plan");
        let k1 = native_artifact_cache_key(&module, &cfg, &plan, false, "gcc 12.2.0");
        let k2 = native_artifact_cache_key(&module, &cfg, &plan, false, "gcc 13.1.0");
        let k1_again = native_artifact_cache_key(&module, &cfg, &plan, false, "gcc 12.2.0");
        assert_eq!(k1, k1_again);
        assert_ne!(k1, k2, "compiler version change must invalidate cache key");
    }

    #[test]
    fn test_plan_native_compile_sysroot_linker_and_passthrough_flags() {
        let cfg = TargetConfig::default();
        let opts = NativeCompileOptions {
            cc: Some("clang".to_string()),
            target_triple: Some("aarch64-unknown-linux-gnu".to_string()),
            sysroot: Some(" /opt/arm64-sysroot ".to_string()),
            linker: Some(" lld ".to_string()),
            cflags: vec![
                "--gcc-toolchain=/opt/gcc-arm".to_string(),
                "   ".to_string(),
                "-DFOO=\" bar \"".to_string(),
                "-isystem".to_string(),
                "/opt/inc1".to_string(),
                "-isystem".to_string(),
                "/opt/inc2".to_string(),
            ],
            ldflags: vec![
                "-Wl,-rpath,$ORIGIN".to_string(),
                "".to_string(),
                "-L/opt/libs".to_string(),
            ],
            emit_format: NativeEmitFormat::Shared,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("cross shared plan");
        assert!(
            plan.cc_args
                .contains(&"--sysroot=/opt/arm64-sysroot".to_string())
        );
        assert!(plan.cc_args.contains(&"-fuse-ld=lld".to_string()));
        assert!(
            plan.cc_args
                .contains(&"--gcc-toolchain=/opt/gcc-arm".to_string())
        );
        assert!(plan.cc_args.contains(&"-DFOO=\" bar \"".to_string()));
        // Clang path linkers must emit --ld-path= instead of deprecated -fuse-ld=.
        let clang_path_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cc: Some("clang".to_string()),
                linker: Some("/usr/bin/ld.lld".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("clang path linker plan");
        assert!(
            clang_path_plan
                .cc_args
                .contains(&"--ld-path=/usr/bin/ld.lld".to_string())
        );
        assert!(
            !clang_path_plan
                .cc_args
                .iter()
                .any(|a| a.starts_with("-fuse-ld="))
        );
        // Repeated cflags (e.g. -isystem) must be preserved in order without deduplication
        let isystem_count = plan
            .cc_args
            .iter()
            .filter(|a| a.as_str() == "-isystem")
            .count();
        assert_eq!(
            isystem_count, 2,
            "expected both -isystem flags: {:?}",
            plan.cc_args
        );
        assert!(
            !plan.cc_args.iter().any(|a| a.trim().is_empty()),
            "whitespace-only cflags must be filtered: {:?}",
            plan.cc_args
        );
        assert_eq!(
            plan.link_libs,
            vec![
                "-Wl,-rpath,$ORIGIN".to_string(),
                "-L/opt/libs".to_string(),
                "-lm".to_string(),
            ]
        );

        // Object and static formats accept sysroot and cflags, and omit -fuse-ld / link_libs
        for fmt in [NativeEmitFormat::Object, NativeEmitFormat::Static] {
            let ok_opts = NativeCompileOptions {
                cc: Some("clang".to_string()),
                sysroot: Some("/opt/arm64-sysroot".to_string()),
                cflags: vec!["-fno-omit-frame-pointer".to_string()],
                emit_format: fmt,
                ..NativeCompileOptions::default()
            };
            let ok_plan = plan_native_compile(&cfg, &ok_opts, "x86_64")
                .expect("sysroot and cflags accepted for object/static");
            assert!(
                ok_plan
                    .cc_args
                    .contains(&"--sysroot=/opt/arm64-sysroot".to_string())
            );
            assert!(
                ok_plan
                    .cc_args
                    .contains(&"-fno-omit-frame-pointer".to_string())
            );
            assert!(!ok_plan.cc_args.iter().any(|a| a.starts_with("-fuse-ld=")));
            assert!(ok_plan.link_libs.is_empty());

            // Reject linker for object and static
            let bad_linker = NativeCompileOptions {
                linker: Some("lld".to_string()),
                emit_format: fmt,
                ..NativeCompileOptions::default()
            };
            let err_linker = plan_native_compile(&cfg, &bad_linker, "x86_64")
                .expect_err("--linker must be rejected for non-shared emit format");
            assert!(
                err_linker.to_string().contains("--linker")
                    && err_linker.to_string().contains("--emit-format shared"),
                "unexpected linker error: {err_linker}"
            );

            // Reject ldflags for object and static
            let bad_ldflags = NativeCompileOptions {
                ldflags: vec!["-L/opt/libs".to_string()],
                emit_format: fmt,
                ..NativeCompileOptions::default()
            };
            let err_ldflags = plan_native_compile(&cfg, &bad_ldflags, "x86_64")
                .expect_err("--ldflag must be rejected for non-shared emit format");
            assert!(
                err_ldflags.to_string().contains("--ldflag")
                    && err_ldflags.to_string().contains("--emit-format shared"),
                "unexpected ldflag error: {err_ldflags}"
            );
        }

        // Reject empty or whitespace-only sysroot and linker
        for bad in ["", "   "] {
            let err_sysroot = plan_native_compile(
                &cfg,
                &NativeCompileOptions {
                    sysroot: Some(bad.to_string()),
                    ..NativeCompileOptions::default()
                },
                "x86_64",
            )
            .expect_err("empty sysroot must fail");
            assert!(err_sysroot.to_string().contains("--sysroot"));

            let err_linker = plan_native_compile(
                &cfg,
                &NativeCompileOptions {
                    linker: Some(bad.to_string()),
                    ..NativeCompileOptions::default()
                },
                "x86_64",
            )
            .expect_err("empty linker must fail");
            assert!(err_linker.to_string().contains("--linker"));
        }
    }

    #[test]
    fn test_native_artifact_cache_key_partitions_on_cross_flags() {
        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig::default();

        let base_plan = plan_native_compile(&cfg, &NativeCompileOptions::default(), "x86_64")
            .expect("base plan");
        let base_key = native_artifact_cache_key(&module, &cfg, &base_plan, false, "clang 18.0");

        // Whitespace-only cflags/ldflags produce the exact same default cache key
        let ws_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cflags: vec!["  ".to_string()],
                ldflags: vec!["".to_string()],
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("whitespace-only plan");
        let ws_key = native_artifact_cache_key(&module, &cfg, &ws_plan, false, "clang 18.0");
        assert_eq!(
            base_key, ws_key,
            "empty/whitespace flags must preserve default cache key"
        );

        let sysroot_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                sysroot: Some("/opt/sysroot-a".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("sysroot plan");
        let sysroot_key =
            native_artifact_cache_key(&module, &cfg, &sysroot_plan, false, "clang 18.0");
        assert_ne!(base_key, sysroot_key, "sysroot must partition cache key");

        let linker_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                linker: Some("lld".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("linker plan");
        let linker_key =
            native_artifact_cache_key(&module, &cfg, &linker_plan, false, "clang 18.0");
        assert_ne!(base_key, linker_key, "linker must partition cache key");

        let cflag_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cflags: vec!["-fno-omit-frame-pointer".to_string()],
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("cflag plan");
        let cflag_key = native_artifact_cache_key(&module, &cfg, &cflag_plan, false, "clang 18.0");
        assert_ne!(base_key, cflag_key, "cflag must partition cache key");

        let ldflag_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                ldflags: vec!["-Wl,-rpath,$ORIGIN".to_string()],
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("ldflag plan");
        let ldflag_key =
            native_artifact_cache_key(&module, &cfg, &ldflag_plan, false, "clang 18.0");
        assert_ne!(base_key, ldflag_key, "ldflag must partition cache key");
    }

    #[cfg(unix)]
    #[test]
    fn test_compile_native_artifact_uncached_places_cflags_before_and_ldflags_after_source() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig {
            parallel: false,
            ..TargetConfig::default()
        };

        let tmp = create_secure_temp_dir("castforge_cc_order").expect("temp dir");
        let args_log = tmp.join("argv.txt");
        let fake_cc = tmp.join("fake-clang");
        let script = format!(
            "#!/bin/sh\nout=\"\"\nfor arg in \"$@\"; do\n\
             printf '%s\\n' \"$arg\" >> \"{}\"\n\
             if [ \"$prev\" = \"-o\" ]; then out=\"$arg\"; fi\n\
             prev=\"$arg\"\ndone\nprintf 'FAKEELF' > \"$out\"\n",
            args_log.display()
        );
        fs::write(&fake_cc, script).expect("write fake cc");
        let mut perms = fs::metadata(&fake_cc).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_cc, perms).expect("chmod +x");

        let opts = NativeCompileOptions {
            cc: Some(fake_cc.to_string_lossy().into_owned()),
            sysroot: Some("/opt/arm64-sysroot".to_string()),
            linker: Some("lld".to_string()),
            cflags: vec!["--gcc-toolchain=/opt/gcc-arm".to_string()],
            ldflags: vec!["-Wl,-rpath,$ORIGIN".to_string(), "-L/opt/libs".to_string()],
            emit_format: NativeEmitFormat::Shared,
            ..NativeCompileOptions::default()
        };
        let plan = plan_native_compile(&cfg, &opts, "x86_64").expect("plan");
        let compiled =
            compile_native_artifact_uncached(&module, &cfg, &plan).expect("fake compile");
        assert_eq!(compiled.bytes, b"FAKEELF");

        let recorded = fs::read_to_string(&args_log).expect("read recorded argv");
        let argv: Vec<&str> = recorded.lines().collect();
        let src_idx = argv
            .iter()
            .position(|a| a.ends_with("kernel.c"))
            .expect("kernel.c in argv");
        let sysroot_idx = argv
            .iter()
            .position(|a| *a == "--sysroot=/opt/arm64-sysroot")
            .expect("--sysroot in argv");
        let linker_idx = argv
            .iter()
            .position(|a| *a == "-fuse-ld=lld")
            .expect("-fuse-ld in argv");
        let cflag_idx = argv
            .iter()
            .position(|a| *a == "--gcc-toolchain=/opt/gcc-arm")
            .expect("cflag in argv");
        let rpath_idx = argv
            .iter()
            .position(|a| *a == "-Wl,-rpath,$ORIGIN")
            .expect("rpath ldflag in argv");
        let libdir_idx = argv
            .iter()
            .position(|a| *a == "-L/opt/libs")
            .expect("libdir ldflag in argv");

        assert!(
            sysroot_idx < src_idx,
            "sysroot must precede kernel.c: {argv:?}"
        );
        assert!(
            linker_idx < src_idx,
            "linker must precede kernel.c: {argv:?}"
        );
        assert!(cflag_idx < src_idx, "cflag must precede kernel.c: {argv:?}");
        assert!(rpath_idx > src_idx, "ldflag must follow kernel.c: {argv:?}");
        assert!(
            libdir_idx > src_idx,
            "ldflag must follow kernel.c: {argv:?}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_native_artifact_cache_key_is_thread_agnostic_when_openmp_enabled() {
        let src = r#"
module {
  func.func @gemm(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    func.return %c : tensor<8x8xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg_default = TargetConfig::default().with_parallel(true);
        let cfg_t2 = TargetConfig::default().with_intra_op_num_threads(2);
        let cfg_t4 = TargetConfig::default().with_intra_op_num_threads(4);
        let plan = plan_native_compile(&cfg_default, &NativeCompileOptions::default(), "x86_64")
            .expect("native compile plan");

        let k_none = native_artifact_cache_key(&module, &cfg_default, &plan, true, "gcc 13.3.0");
        let k_t2 = native_artifact_cache_key(&module, &cfg_t2, &plan, true, "gcc 13.3.0");
        let k_t4 = native_artifact_cache_key(&module, &cfg_t4, &plan, true, "gcc 13.3.0");
        let k_fallback =
            native_artifact_cache_key(&module, &cfg_default, &plan, false, "gcc 13.3.0");

        assert_eq!(k_none, k_t2);
        assert_eq!(k_none, k_t4);
        assert_ne!(
            k_none, k_fallback,
            "openmp_enabled=false fallback key must remain distinct from openmp_enabled=true"
        );
    }

    #[test]
    fn test_native_artifact_cache_key_uses_artifact_session_abi_version() {
        let src = r#"
module {
  func.func @add4(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig::default().with_parallel(true);
        let plan = plan_native_compile(&cfg, &NativeCompileOptions::default(), "x86_64")
            .expect("native compile plan");
        let cc_version = "gcc 13.3.0";
        let cc_args = plan.cc_args.join("\0");
        let link_libs = plan.link_libs.join("\0");
        let ar = plan.ar.as_deref().unwrap_or("");

        let actual = native_artifact_cache_key(&module, &cfg, &plan, true, cc_version);
        let current_abi = crate::codegen::ARTIFACT_SESSION_ABI_VERSION.to_string();
        let expected_current = crate::codegen::compute_artifact_cache_key_with_openmp(
            "native-c",
            &module,
            &cfg,
            true,
            &[
                ("session_abi_version", current_abi.as_str()),
                ("emit_format", plan.emit_format.as_str()),
                ("cc", &plan.cc),
                ("cc_version", cc_version),
                ("cc_args", &cc_args),
                ("link_libs", &link_libs),
                ("ar", ar),
            ],
        );
        let legacy_v2 = crate::codegen::compute_artifact_cache_key_with_openmp(
            "native-c",
            &module,
            &cfg,
            true,
            &[
                ("session_abi_version", "2"),
                ("emit_format", plan.emit_format.as_str()),
                ("cc", &plan.cc),
                ("cc_version", cc_version),
                ("cc_args", &cc_args),
                ("link_libs", &link_libs),
                ("ar", ar),
            ],
        );

        assert_eq!(actual, expected_current);
        assert_ne!(
            actual, legacy_v2,
            "native artifact cache key must differ from legacy session ABI v2 key"
        );
    }

    #[test]
    fn test_plan_native_compile_gcc_linker_path_and_sysroot_fields() {
        let cfg = TargetConfig::default();

        // Default host cc (GCC) with path linker records gcc_linker_path and omits -fuse-ld=
        let gcc_path_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                sysroot: Some(" /opt/sysroot ".to_string()),
                linker: Some(" /usr/bin/ld ".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("gcc path linker plan");
        assert_eq!(gcc_path_plan.sysroot_path.as_deref(), Some("/opt/sysroot"));
        assert_eq!(gcc_path_plan.linker_path.as_deref(), Some("/usr/bin/ld"));
        assert_eq!(
            gcc_path_plan.gcc_linker_path.as_deref(),
            Some("/usr/bin/ld")
        );
        assert!(
            gcc_path_plan
                .cc_args
                .contains(&"--sysroot=/opt/sysroot".to_string())
        );
        assert!(
            !gcc_path_plan
                .cc_args
                .iter()
                .any(|a| a.starts_with("-fuse-ld=") || a.starts_with("--ld-path=")),
            "GCC path linker must not emit -fuse-ld= or --ld-path=: {:?}",
            gcc_path_plan.cc_args
        );

        // Prefixed cross-GCC with path linker also uses gcc_linker_path
        let cross_gcc_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cc: Some("aarch64-linux-gnu-gcc".to_string()),
                linker: Some("/opt/cross/bin/aarch64-linux-gnu-ld".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("cross gcc path linker plan");
        assert_eq!(
            cross_gcc_plan.gcc_linker_path.as_deref(),
            Some("/opt/cross/bin/aarch64-linux-gnu-ld")
        );
        assert!(
            !cross_gcc_plan
                .cc_args
                .iter()
                .any(|a| a.starts_with("-fuse-ld=") || a.starts_with("--ld-path="))
        );

        // Bare linker name on GCC emits -fuse-ld=<name> and leaves gcc_linker_path None
        let gcc_name_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cc: Some("gcc".to_string()),
                linker: Some("mold".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("gcc name linker plan");
        assert_eq!(gcc_name_plan.linker_path, None);
        assert_eq!(gcc_name_plan.gcc_linker_path, None);
        assert!(gcc_name_plan.cc_args.contains(&"-fuse-ld=mold".to_string()));

        // Clang with path linker emits --ld-path=, records linker_path, leaves gcc_linker_path None
        let clang_path_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cc: Some("clang".to_string()),
                linker: Some("/usr/bin/ld.lld".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("clang path linker plan");
        assert_eq!(
            clang_path_plan.linker_path.as_deref(),
            Some("/usr/bin/ld.lld")
        );
        assert_eq!(clang_path_plan.gcc_linker_path, None);
        assert!(
            clang_path_plan
                .cc_args
                .contains(&"--ld-path=/usr/bin/ld.lld".to_string())
        );

        // Clang missing path linker fails upfront in validate_native_compile_plan
        let clang_missing_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                cc: Some("clang".to_string()),
                linker: Some("/nonexistent/ld.lld".to_string()),
                emit_format: NativeEmitFormat::Shared,
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("clang missing linker plan");
        let clang_err = validate_native_compile_plan(&clang_missing_plan)
            .expect_err("missing clang linker path must fail upfront")
            .to_string();
        assert!(
            clang_err.contains("does not exist") && clang_err.contains("/nonexistent/ld.lld"),
            "unexpected clang linker validation error: {clang_err}"
        );
    }

    #[test]
    fn test_native_artifact_cache_key_partitions_on_gcc_linker_path() {
        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig::default();

        let base_plan = plan_native_compile(&cfg, &NativeCompileOptions::default(), "x86_64")
            .expect("base plan");
        let ld_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                linker: Some("/usr/bin/ld".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("ld plan");
        let ld_plan_again = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                linker: Some("/usr/bin/ld".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("ld plan again");
        let bfd_plan = plan_native_compile(
            &cfg,
            &NativeCompileOptions {
                linker: Some("/usr/bin/ld.bfd".to_string()),
                ..NativeCompileOptions::default()
            },
            "x86_64",
        )
        .expect("bfd plan");

        let k_base = native_artifact_cache_key(&module, &cfg, &base_plan, false, "gcc 13.3.0");
        let k_ld = native_artifact_cache_key(&module, &cfg, &ld_plan, false, "gcc 13.3.0");
        let k_ld_again =
            native_artifact_cache_key(&module, &cfg, &ld_plan_again, false, "gcc 13.3.0");
        let k_bfd = native_artifact_cache_key(&module, &cfg, &bfd_plan, false, "gcc 13.3.0");

        assert_eq!(k_ld, k_ld_again, "same GCC linker path must stabilize key");
        assert_ne!(k_base, k_ld, "GCC linker path must partition from default");
        assert_ne!(
            k_ld, k_bfd,
            "different GCC linker paths must produce distinct cache keys"
        );
    }

    #[test]
    fn test_compile_native_artifact_detailed_validates_sysroot_and_gcc_linker_upfront() {
        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig {
            parallel: false,
            ..TargetConfig::default()
        };
        let tmp = create_secure_temp_dir("castforge_validate_paths").expect("temp dir");
        let cache_dir = tmp.join("cache");
        let regular_file = tmp.join("not_a_dir");
        fs::write(&regular_file, b"hello").expect("write regular file");
        let missing_sysroot = tmp.join("missing_sysroot");
        let missing_linker = tmp.join("missing_ld");

        // 1. Missing --sysroot fails before compiler invocation or disk cache lookup
        let err_missing_sysroot = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some("/nonexistent/cc-should-not-run".to_string()),
                sysroot: Some(missing_sysroot.to_string_lossy().into_owned()),
                cache_dir: Some(cache_dir),
                ..NativeCompileOptions::default()
            },
        )
        .expect_err("missing sysroot must fail upfront");
        let msg = err_missing_sysroot.to_string();
        assert!(
            msg.contains("--sysroot") && msg.contains("does not exist"),
            "unexpected missing sysroot error: {msg}"
        );

        // 2. Regular file passed to --sysroot fails upfront
        let err_file_sysroot = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some("/nonexistent/cc-should-not-run".to_string()),
                sysroot: Some(regular_file.to_string_lossy().into_owned()),
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect_err("file sysroot must fail upfront");
        let msg = err_file_sysroot.to_string();
        assert!(
            msg.contains("--sysroot") && msg.contains("not a directory"),
            "unexpected file sysroot error: {msg}"
        );

        // 3. Missing GCC --linker path fails upfront
        let err_missing_linker = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some("/nonexistent/gcc-should-not-run".to_string()),
                linker: Some(missing_linker.to_string_lossy().into_owned()),
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect_err("missing gcc linker path must fail upfront");
        let msg = err_missing_linker.to_string();
        assert!(
            msg.contains("--linker") && msg.contains("does not exist"),
            "unexpected missing linker error: {msg}"
        );

        // 4. Directory passed as GCC --linker path fails upfront
        let err_dir_linker = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some("/nonexistent/gcc-should-not-run".to_string()),
                linker: Some(tmp.to_string_lossy().into_owned()),
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect_err("directory gcc linker path must fail upfront");
        let msg = err_dir_linker.to_string();
        assert!(
            msg.contains("--linker") && msg.contains("directory"),
            "unexpected directory linker error: {msg}"
        );

        // 5. Non-executable file passed as GCC --linker path fails upfront on Unix
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = tmp.join("non_exec_ld");
            fs::write(&non_exec, b"#!/bin/sh\nexit 0\n").expect("write non-exec file");
            let mut perms = fs::metadata(&non_exec).expect("metadata").permissions();
            perms.set_mode(0o644);
            fs::set_permissions(&non_exec, perms).expect("chmod 0644");

            let err_non_exec = compile_native_artifact_detailed(
                &module,
                &cfg,
                &NativeCompileOptions {
                    cc: Some("/nonexistent/gcc-should-not-run".to_string()),
                    linker: Some(non_exec.to_string_lossy().into_owned()),
                    no_cache: true,
                    ..NativeCompileOptions::default()
                },
            )
            .expect_err("non-executable gcc linker path must fail upfront");
            let msg = err_non_exec.to_string();
            assert!(
                msg.contains("--linker") && msg.contains("not executable"),
                "unexpected non-exec linker error: {msg}"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn test_compile_native_artifact_stages_gcc_linker_via_b_dir() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig {
            parallel: false,
            ..TargetConfig::default()
        };

        let tmp = create_secure_temp_dir("castforge_gcc_b_stage").expect("temp dir");
        let args_log = tmp.join("argv.txt");
        let link_log = tmp.join("ld_target.txt");
        let fake_ld = tmp.join("custom-ld");
        fs::write(&fake_ld, b"#!/bin/sh\nexit 0\n").expect("write fake ld");
        let mut ld_perms = fs::metadata(&fake_ld).expect("ld meta").permissions();
        ld_perms.set_mode(0o755);
        fs::set_permissions(&fake_ld, ld_perms).expect("chmod +x fake ld");

        let fake_gcc = tmp.join("fake-gcc");
        let script = format!(
            "#!/bin/sh\n\
             out=\"\"\n\
             bdir=\"\"\n\
             prev=\"\"\n\
             : > \"{args}\"\n\
             for arg in \"$@\"; do\n\
               printf '%s\\n' \"$arg\" >> \"{args}\"\n\
               case \"$arg\" in -B*) bdir=\"${{arg#-B}}\" ;; esac\n\
               if [ \"$prev\" = \"-o\" ]; then out=\"$arg\"; fi\n\
               prev=\"$arg\"\n\
             done\n\
             if [ -L \"$bdir/ld\" ]; then\n\
               readlink \"$bdir/ld\" > \"{link}\"\n\
             fi\n\
             printf 'FAKEELF' > \"$out\"\n",
            args = args_log.display(),
            link = link_log.display()
        );
        fs::write(&fake_gcc, script).expect("write fake gcc");
        let mut gcc_perms = fs::metadata(&fake_gcc).expect("gcc meta").permissions();
        gcc_perms.set_mode(0o755);
        fs::set_permissions(&fake_gcc, gcc_perms).expect("chmod +x fake gcc");

        // Absolute linker path
        let compiled = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some(fake_gcc.to_string_lossy().into_owned()),
                linker: Some(fake_ld.to_string_lossy().into_owned()),
                emit_format: NativeEmitFormat::Shared,
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect("fake gcc compile with absolute linker path");
        assert_eq!(compiled.bytes, b"FAKEELF");

        let recorded = fs::read_to_string(&args_log).expect("read argv");
        let argv: Vec<&str> = recorded.lines().collect();
        let src_idx = argv
            .iter()
            .position(|a| a.ends_with("kernel.c"))
            .expect("kernel.c in argv");
        let b_idx = argv
            .iter()
            .position(|a| a.starts_with("-B"))
            .expect("-B flag in argv");
        assert!(b_idx < src_idx, "-B flag must precede kernel.c: {argv:?}");
        assert!(
            !argv.iter().any(|a| a.starts_with("-fuse-ld=")),
            "GCC path linker must not emit -fuse-ld=: {argv:?}"
        );
        let staged_dir = argv[b_idx].trim_start_matches("-B");
        assert!(
            !Path::new(staged_dir).exists(),
            "TempDirGuard must clean up staged linker directory `{staged_dir}`"
        );
        let ld_target = fs::read_to_string(&link_log).expect("read symlink target");
        assert_eq!(ld_target.trim(), fake_ld.to_string_lossy());

        // Relative linker path derived without mutating process CWD
        let cwd = std::env::current_dir().expect("cwd");
        let depth = cwd
            .components()
            .filter(|c| matches!(c, std::path::Component::Normal(_)))
            .count();
        let mut rel_ld = std::path::PathBuf::new();
        for _ in 0..depth {
            rel_ld.push("..");
        }
        rel_ld.push(fake_ld.strip_prefix("/").expect("absolute fake_ld"));
        assert!(!rel_ld.is_absolute());

        let compiled_rel = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some(fake_gcc.to_string_lossy().into_owned()),
                linker: Some(rel_ld.to_string_lossy().into_owned()),
                emit_format: NativeEmitFormat::Shared,
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect("fake gcc compile with relative linker path");
        assert_eq!(compiled_rel.bytes, b"FAKEELF");
        let rel_target = fs::read_to_string(&link_log).expect("read relative symlink target");
        let rel_target_path = Path::new(rel_target.trim());
        assert!(
            rel_target_path.is_absolute(),
            "staged symlink target for relative --linker must be absolute: {}",
            rel_target_path.display()
        );
        assert_eq!(
            fs::canonicalize(rel_target_path).expect("canonical target"),
            fs::canonicalize(&fake_ld).expect("canonical fake_ld")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_compile_native_artifact_detailed_host_gcc_with_linker_path() {
        let ld_path = Path::new("/usr/bin/ld");
        if !ld_path.is_file() {
            return;
        }
        let src = r#"
module {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(src).expect("parse module");
        let cfg = TargetConfig {
            parallel: false,
            ..TargetConfig::default()
        };
        let compiled = compile_native_artifact_detailed(
            &module,
            &cfg,
            &NativeCompileOptions {
                cc: Some("cc".to_string()),
                linker: Some("/usr/bin/ld".to_string()),
                emit_format: NativeEmitFormat::Shared,
                no_cache: true,
                ..NativeCompileOptions::default()
            },
        )
        .expect("host cc should compile shared library with --linker /usr/bin/ld");
        assert!(
            compiled.bytes.starts_with(b"\x7fELF"),
            "expected valid ELF shared library bytes"
        );
    }
}
