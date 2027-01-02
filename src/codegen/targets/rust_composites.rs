//! Composite operation emitters and Loop-IR codegen for the Rust backend.

use super::rust::{r_bcast_idx, r_idx};
use crate::codegen::targets::loop_emit::{
    LoopDialect, emit_half_conversion_helpers, emit_rust_loop_stmt_with_threshold,
    estimate_loop_module_output_capacity, target_type_name, target_zero_lit,
};
use crate::codegen::{
    DEFAULT_DENSE_CONST_FAST_THRESHOLD, FusedAttentionParams, FusedGatedMlpParams, LoopDType,
    LoopModule, MemoryPlan, QMatmulParams, STACK_ARENA_MAX_ELEMS, TargetConfig, format_rust_f32,
    fused_attention_params, fused_gated_mlp_params, norm_params, parse_fused_loop_chain_steps,
    qmatmul_params, resolve_fused_loop_args, tensor_len, write_rust_f32, write_rust_f32_bits_array,
};
use crate::ir::{Attribute, Module, ValueId};
use anyhow::Result;
use std::collections::HashMap;
use std::fmt::Write;

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_fused_attention(
    module: &Module,
    plan: &MemoryPlan,
    op: &crate::ir::Operation,
    q_id: ValueId,
    k_id: ValueId,
    v_id: ValueId,
    res_val: ValueId,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let FusedAttentionParams {
        seq_q,
        d_k,
        seq_kv,
        d_v,
        scale,
        k_idx: k_idx_str,
    } = fused_attention_params(module, op, q_id, v_id, None);
    let q_idx = r_idx(
        module,
        plan,
        q_id,
        &format!("r * {d_k} + kd"),
        names,
        counter,
    );
    let k_idx = r_idx(module, plan, k_id, &k_idx_str, names, counter);
    let v_idx = r_idx(
        module,
        plan,
        v_id,
        &format!("c * {d_v} + d"),
        names,
        counter,
    );
    let dst = r_idx(
        module,
        plan,
        res_val,
        &format!("r * {d_v} + d"),
        names,
        counter,
    );
    let mask_expr = op.operands.get(3).map(|&mask_id| {
        let m_len = tensor_len(module, mask_id).max(1);
        let m_idx_s = if m_len >= seq_q * seq_kv {
            format!("r * {seq_kv} + c")
        } else {
            format!("(r * {seq_kv} + c) % {m_len}")
        };
        r_idx(module, plan, mask_id, &m_idx_s, names, counter)
    });
    let sc_s = format_rust_f32(scale);
    let kv_tile = 64usize.min(seq_kv).max(1);
    writeln!(
        out,
        "    // [attention:flash_online_softmax(O(1)_workspace, d_v={d_v}, kv_tile={kv_tile})]"
    )?;
    if d_v == 0 {
        return Ok(());
    }
    let use_stack_o = d_v <= STACK_ARENA_MAX_ELEMS;
    writeln!(out, "    for r in 0..{seq_q} {{")?;
    if use_stack_o {
        writeln!(out, "        let mut o_acc = [0.0_f32; {d_v}];")?;
    } else {
        writeln!(out, "        for d in 0..{d_v} {{ {dst} = 0.0_f32; }}")?;
    }
    writeln!(out, "        let mut m_prev = f32::NEG_INFINITY;")?;
    writeln!(out, "        let mut l_prev = 0.0_f32;")?;
    writeln!(out, "        let mut s_tile = [0.0_f32; {kv_tile}];")?;
    writeln!(out, "        for c0 in (0..{seq_kv}).step_by({kv_tile}) {{")?;
    writeln!(
        out,
        "            let c_end = (c0 + {kv_tile}).min({seq_kv});"
    )?;
    writeln!(out, "            let mut m_tile = f32::NEG_INFINITY;")?;
    writeln!(out, "            for c in c0..c_end {{")?;
    writeln!(out, "                let mut acc = 0.0_f32;")?;
    writeln!(
        out,
        "                for kd in 0..{d_k} {{ acc += {q_idx} * {k_idx}; }}"
    )?;
    if let Some(m_e) = mask_expr {
        writeln!(out, "                let s = acc * {sc_s} + ({m_e});")?;
    } else {
        writeln!(out, "                let s = acc * {sc_s};")?;
    }
    writeln!(out, "                s_tile[c - c0] = s;")?;
    writeln!(out, "                m_tile = m_tile.max(s);")?;
    writeln!(out, "            }}")?;
    writeln!(out, "            let m_new = m_prev.max(m_tile);")?;
    writeln!(out, "            if c0 > 0 {{")?;
    writeln!(out, "                let alpha = (m_prev - m_new).exp();")?;
    writeln!(out, "                l_prev *= alpha;")?;
    if use_stack_o {
        writeln!(
            out,
            "                for d in 0..{d_v} {{ o_acc[d] *= alpha; }}"
        )?;
    } else {
        writeln!(
            out,
            "                for d in 0..{d_v} {{ {dst} *= alpha; }}"
        )?;
    }
    writeln!(out, "            }}")?;
    writeln!(out, "            for c in c0..c_end {{")?;
    writeln!(
        out,
        "                let w = (s_tile[c - c0] - m_new).exp();"
    )?;
    writeln!(out, "                l_prev += w;")?;
    if use_stack_o {
        writeln!(
            out,
            "                for d in 0..{d_v} {{ o_acc[d] += w * {v_idx}; }}"
        )?;
    } else {
        writeln!(
            out,
            "                for d in 0..{d_v} {{ {dst} += w * {v_idx}; }}"
        )?;
    }
    writeln!(out, "            }}")?;
    writeln!(out, "            m_prev = m_new;")?;
    writeln!(out, "        }}")?;
    if use_stack_o {
        writeln!(
            out,
            "        for d in 0..{d_v} {{ {dst} = o_acc[d] / l_prev; }}"
        )?;
    } else {
        writeln!(out, "        for d in 0..{d_v} {{ {dst} /= l_prev; }}")?;
    }
    writeln!(out, "    }}")?;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_fused_loop_chain(
    module: &Module,
    plan: &MemoryPlan,
    inputs: &[ValueId],
    res_val: ValueId,
    res_len: usize,
    steps_str: &str,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let ext_exprs: Vec<String> = inputs
        .iter()
        .map(|&v| r_bcast_idx(module, plan, v, "i", res_len, names, counter))
        .collect();
    let dst = r_idx(module, plan, res_val, "i", names, counter);
    let steps = parse_fused_loop_chain_steps(steps_str, true);
    writeln!(out, "    for i in 0..{res_len} {{")?;
    for step in &steps {
        let idx = step.index;
        let args = resolve_fused_loop_args(&step.args, &ext_exprs, "0.0_f32");
        let a0 = args.first().map(String::as_str).unwrap_or("0.0_f32");
        let a1 = args.get(1).map(String::as_str).unwrap_or("0.0_f32");
        let expr = match step.op_name {
            "add" => format!("({a0}) + ({a1})"),
            "subtract" => format!("({a0}) - ({a1})"),
            "multiply" => format!("({a0}) * ({a1})"),
            "divide" => format!("({a0}) / ({a1})"),
            "maximum" => format!("({a0}).max({a1})"),
            "minimum" => format!("({a0}).min({a1})"),
            "exponential" => format!("({a0}).exp()"),
            "tanh" => format!("({a0}).tanh()"),
            "rsqrt" => format!("1.0_f32 / ({a0}).sqrt()"),
            _ => a0.to_string(),
        };
        writeln!(out, "        let s{idx} = {expr};")?;
    }
    let last_idx = steps.last().map(|s| s.index).unwrap_or(0);
    writeln!(out, "        {dst} = s{last_idx};")?;
    writeln!(out, "    }}")?;
    Ok(())
}

fn rust_qmatmul_epilogue_expr(epilogue: &str, z_expr: Option<&str>) -> String {
    match epilogue {
        "bias_relu" | "relu" => {
            let floor_e = z_expr.unwrap_or("0.0_f32");
            format!("qval.max({floor_e})")
        }
        "bias_tanh" | "tanh" => "qval.tanh()".to_string(),
        "bias_silu" | "silu" => "(qval / (1.0_f32 + (-qval).exp()))".to_string(),
        "bias_gelu" | "gelu" => "(0.5_f32 * qval * (1.0_f32 + (0.79788456_f32 * \
             (qval + 0.044715_f32 * qval * qval * qval)).tanh()))"
            .to_string(),
        "bias_scale" => {
            if let Some(z_e) = z_expr {
                format!("(qval * ({z_e}))")
            } else {
                "qval".to_string()
            }
        }
        _ => "qval".to_string(),
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_qmatmul(
    module: &Module,
    plan: &MemoryPlan,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_val: ValueId,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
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
    let a = r_idx(
        module,
        plan,
        inputs[0],
        &format!("m * {k} + k"),
        names,
        counter,
    );
    let w_q = r_idx(module, plan, inputs[1], &b_idx, names, counter);
    let dst = r_idx(
        module,
        plan,
        res_val,
        &format!("m * {n} + n"),
        names,
        counter,
    );
    let sc_s = format_rust_f32(scale);
    let z_expr = inputs.get(3).map(|&z_id| {
        let z_len = tensor_len(module, z_id).max(1);
        let z_idx_s = if z_len <= n {
            format!("n % {z_len}")
        } else {
            format!("(m * {n} + n) % {z_len}")
        };
        r_idx(module, plan, z_id, &z_idx_s, names, counter)
    });
    let bias_expr = inputs.get(2).map(|&bias_id| {
        let bias_len = tensor_len(module, bias_id).max(1);
        let bias_idx_s = if bias_len <= n {
            format!("n % {bias_len}")
        } else {
            format!("m * {n} + n")
        };
        r_idx(module, plan, bias_id, &bias_idx_s, names, counter)
    });
    let out_expr = rust_qmatmul_epilogue_expr(epilogue, z_expr.as_deref());
    writeln!(
        out,
        "    // [qmatmul:on-the-fly dequant(scale={scale:?}, zp={zp})]"
    )?;
    if config.is_tiled() {
        let (tm, tn, tk) = (
            config.tile_m.max(1),
            config.tile_n.max(1),
            config.tile_k.max(1),
        );
        writeln!(out, "    for m0 in (0..{m}).step_by({tm}) {{")?;
        writeln!(out, "        for n0 in (0..{n}).step_by({tn}) {{")?;
        writeln!(out, "            let m_end = (m0 + {tm}).min({m});")?;
        writeln!(out, "            let n_end = (n0 + {tn}).min({n});")?;
        writeln!(out, "            for m in m0..m_end {{")?;
        writeln!(
            out,
            "                for n in n0..n_end {{ {dst} = 0.0_f32; }}"
        )?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for k0 in (0..{k}).step_by({tk}) {{")?;
        writeln!(out, "                let k_end = (k0 + {tk}).min({k});")?;
        if packed_rhs {
            writeln!(out, "                for m in m0..m_end {{")?;
            writeln!(out, "                    for n in n0..n_end {{")?;
            writeln!(out, "                        let mut acc = {dst};")?;
            writeln!(out, "                        for k in k0..k_end {{")?;
            writeln!(
                out,
                "                            let w_val = \
                 (({w_q} as i32 - {zp}) as f32) * {sc_s};"
            )?;
            writeln!(out, "                            acc += {a} * w_val;")?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                        {dst} = acc;")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        } else {
            writeln!(out, "                for m in m0..m_end {{")?;
            writeln!(out, "                    for k in k0..k_end {{")?;
            writeln!(out, "                        let a_s = {a};")?;
            writeln!(out, "                        for n in n0..n_end {{")?;
            writeln!(
                out,
                "                            let w_val = \
                 (({w_q} as i32 - {zp}) as f32) * {sc_s};"
            )?;
            writeln!(out, "                            {dst} += a_s * w_val;")?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        }
        writeln!(out, "            }}")?;
        if let Some(bias) = bias_expr {
            writeln!(out, "            for m in m0..m_end {{")?;
            writeln!(out, "                for n in n0..n_end {{")?;
            writeln!(out, "                    let qval = {dst} + {bias};")?;
            writeln!(out, "                    {dst} = {out_expr};")?;
            writeln!(out, "                }}")?;
            writeln!(out, "            }}")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if packed_rhs {
        writeln!(out, "    for m in 0..{m} {{")?;
        writeln!(out, "        for n in 0..{n} {{")?;
        writeln!(out, "            let mut acc = 0.0_f32;")?;
        writeln!(out, "            for k in 0..{k} {{")?;
        writeln!(
            out,
            "                let w_val = (({w_q} as i32 - {zp}) as f32) * {sc_s};"
        )?;
        writeln!(out, "                acc += {a} * w_val;")?;
        writeln!(out, "            }}")?;
        if let Some(bias) = bias_expr {
            writeln!(out, "            let qval = acc + {bias};")?;
            writeln!(out, "            {dst} = {out_expr};")?;
        } else {
            writeln!(out, "            {dst} = acc;")?;
        }
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else {
        writeln!(out, "    for m in 0..{m} {{")?;
        writeln!(out, "        for n in 0..{n} {{ {dst} = 0.0_f32; }}")?;
        writeln!(out, "        for k in 0..{k} {{")?;
        writeln!(out, "            let a_s = {a};")?;
        writeln!(out, "            for n in 0..{n} {{")?;
        writeln!(
            out,
            "                let w_val = (({w_q} as i32 - {zp}) as f32) * {sc_s};"
        )?;
        writeln!(out, "                {dst} += a_s * w_val;")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        if let Some(bias) = bias_expr {
            writeln!(out, "        for n in 0..{n} {{")?;
            writeln!(out, "            let qval = {dst} + {bias};")?;
            writeln!(out, "            {dst} = {out_expr};")?;
            writeln!(out, "        }}")?;
        }
        writeln!(out, "    }}")?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_residual_rmsnorm(
    module: &Module,
    plan: &MemoryPlan,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_val: ValueId,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
    let idx_s = format!("r * {cols} + c");
    let x = r_idx(module, plan, inputs[0], &idx_s, names, counter);
    let res_in = r_idx(module, plan, inputs[1], &idx_s, names, counter);
    let dst = r_idx(module, plan, res_val, &idx_s, names, counter);
    writeln!(out, "    for r in 0..{rows} {{")?;
    writeln!(out, "        let mut sq = 0.0_f32;")?;
    writeln!(out, "        for c in 0..{cols} {{")?;
    writeln!(out, "            let h = ({x}) + ({res_in});")?;
    writeln!(out, "            sq += h * h;")?;
    writeln!(out, "        }}")?;
    let eps_s = format_rust_f32(eps);
    writeln!(
        out,
        "        let inv = 1.0_f32 / (sq / {cols}.0_f32 + {eps_s}).sqrt();"
    )?;
    writeln!(out, "        for c in 0..{cols} {{")?;
    writeln!(out, "            let h = ({x}) + ({res_in});")?;
    if let Some(&w_id) = inputs.get(2) {
        let w_len = tensor_len(module, w_id).max(1);
        let w_idx_s = if w_len <= cols {
            format!("c % {w_len}")
        } else {
            idx_s.clone()
        };
        let w = r_idx(module, plan, w_id, &w_idx_s, names, counter);
        writeln!(out, "            {dst} = h * inv * ({w});")?;
    } else {
        writeln!(out, "            {dst} = h * inv;")?;
    }
    writeln!(out, "        }}")?;
    writeln!(out, "    }}")?;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_layernorm(
    module: &Module,
    plan: &MemoryPlan,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_val: ValueId,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
    let idx_s = format!("r * {cols} + c");
    let x = r_idx(module, plan, inputs[0], &idx_s, names, counter);
    let dst = r_idx(module, plan, res_val, &idx_s, names, counter);
    writeln!(out, "    for r in 0..{rows} {{")?;
    writeln!(out, "        let mut sum = 0.0_f32;")?;
    writeln!(out, "        for c in 0..{cols} {{ sum += {x}; }}")?;
    writeln!(out, "        let mean = sum / {cols}.0_f32;")?;
    writeln!(out, "        let mut var_s = 0.0_f32;")?;
    writeln!(
        out,
        "        for c in 0..{cols} {{ let d = ({x}) - mean; var_s += d * d; }}"
    )?;
    let eps_s = format_rust_f32(eps);
    writeln!(
        out,
        "        let inv = 1.0_f32 / (var_s / {cols}.0_f32 + {eps_s}).sqrt();"
    )?;
    writeln!(out, "        for c in 0..{cols} {{")?;
    let mut expr = format!("(({x}) - mean) * inv");
    if let Some(&g_id) = inputs.get(1) {
        let g_len = tensor_len(module, g_id).max(1);
        let g_idx_s = if g_len <= cols {
            format!("c % {g_len}")
        } else {
            idx_s.clone()
        };
        let g = r_idx(module, plan, g_id, &g_idx_s, names, counter);
        expr = format!("{expr} * ({g})");
    }
    if let Some(&b_id) = inputs.get(2) {
        let b_len = tensor_len(module, b_id).max(1);
        let b_idx_s = if b_len <= cols {
            format!("c % {b_len}")
        } else {
            idx_s.clone()
        };
        let b = r_idx(module, plan, b_id, &b_idx_s, names, counter);
        expr = format!("{expr} + ({b})");
    }
    writeln!(out, "            {dst} = {expr};")?;
    writeln!(out, "        }}")?;
    writeln!(out, "    }}")?;
    Ok(())
}

fn write_rust_gated_mlp_activation(out: &mut String, ind: &str, act: &str) -> Result<()> {
    if act == "geglu" {
        writeln!(
            out,
            "{ind}let g_act = 0.5_f32 * gate * \
             (1.0_f32 + (0.79788456_f32 * \
             (gate + 0.044715_f32 * gate * gate * gate)).tanh());"
        )?;
    } else {
        writeln!(out, "{ind}let g_act = gate / (1.0_f32 + (-gate).exp());")?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(super) fn emit_rust_gated_mlp(
    module: &Module,
    plan: &MemoryPlan,
    op: &crate::ir::Operation,
    x_id: ValueId,
    w_id: ValueId,
    res_val: ValueId,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    config: &TargetConfig,
    out: &mut String,
) -> Result<()> {
    let packed_rhs = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let FusedGatedMlpParams {
        m,
        k,
        n,
        activation: act,
        w_gate_idx,
        w_up_idx,
    } = fused_gated_mlp_params(module, op, x_id, w_id, false);
    let _ = res_len;
    let a = r_idx(module, plan, x_id, &format!("m * {k} + k"), names, counter);
    let wg = r_idx(module, plan, w_id, &w_gate_idx, names, counter);
    let wu = r_idx(module, plan, w_id, &w_up_idx, names, counter);
    let dst = r_idx(
        module,
        plan,
        res_val,
        &format!("m * {n} + n"),
        names,
        counter,
    );
    if config.is_tiled() {
        let mut tm = config.tile_m.max(1);
        let mut tn = config.tile_n.max(1);
        let tk = config.tile_k.max(1);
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
        let tile_elems = tm_eff * tn_eff;
        writeln!(out, "    for m0 in (0..{m}).step_by({tm}) {{")?;
        writeln!(out, "        for n0 in (0..{n}).step_by({tn}) {{")?;
        writeln!(out, "            let m_end = (m0 + {tm}).min({m});")?;
        writeln!(out, "            let n_end = (n0 + {tn}).min({n});")?;
        writeln!(
            out,
            "            let mut gate_tile = [0.0_f32; {tile_elems}];"
        )?;
        writeln!(
            out,
            "            let mut up_tile = [0.0_f32; {tile_elems}];"
        )?;
        writeln!(out, "            for k0 in (0..{k}).step_by({tk}) {{")?;
        writeln!(out, "                let k_end = (k0 + {tk}).min({k});")?;
        if packed_rhs {
            writeln!(out, "                for m in m0..m_end {{")?;
            writeln!(out, "                    for n in n0..n_end {{")?;
            writeln!(
                out,
                "                        let tidx = (m - m0) * {tn_eff} + (n - n0);"
            )?;
            writeln!(
                out,
                "                        let mut gate = gate_tile[tidx];"
            )?;
            writeln!(out, "                        let mut up = up_tile[tidx];")?;
            writeln!(out, "                        for k in k0..k_end {{")?;
            writeln!(out, "                            let xv = {a};")?;
            writeln!(out, "                            gate += xv * {wg};")?;
            writeln!(out, "                            up += xv * {wu};")?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                        gate_tile[tidx] = gate;")?;
            writeln!(out, "                        up_tile[tidx] = up;")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        } else {
            writeln!(out, "                for m in m0..m_end {{")?;
            writeln!(
                out,
                "                    let row_off = (m - m0) * {tn_eff};"
            )?;
            writeln!(out, "                    for k in k0..k_end {{")?;
            writeln!(out, "                        let xv = {a};")?;
            writeln!(out, "                        for n in n0..n_end {{")?;
            writeln!(
                out,
                "                            gate_tile[row_off + (n - n0)] += xv * {wg};"
            )?;
            writeln!(
                out,
                "                            up_tile[row_off + (n - n0)] += xv * {wu};"
            )?;
            writeln!(out, "                        }}")?;
            writeln!(out, "                    }}")?;
            writeln!(out, "                }}")?;
        }
        writeln!(out, "            }}")?;
        writeln!(out, "            for m in m0..m_end {{")?;
        writeln!(out, "                for n in n0..n_end {{")?;
        writeln!(
            out,
            "                    let tidx = (m - m0) * {tn_eff} + (n - n0);"
        )?;
        writeln!(out, "                    let gate = gate_tile[tidx];")?;
        writeln!(out, "                    let up = up_tile[tidx];")?;
        write_rust_gated_mlp_activation(out, "                    ", act)?;
        writeln!(out, "                    {dst} = g_act * up;")?;
        writeln!(out, "                }}")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else if packed_rhs {
        writeln!(out, "    for m in 0..{m} {{")?;
        writeln!(out, "        for n in 0..{n} {{")?;
        writeln!(out, "            let mut gate = 0.0_f32;")?;
        writeln!(out, "            let mut up = 0.0_f32;")?;
        writeln!(out, "            for k in 0..{k} {{")?;
        writeln!(out, "                let xv = {a};")?;
        writeln!(out, "                gate += xv * {wg};")?;
        writeln!(out, "                up += xv * {wu};")?;
        writeln!(out, "            }}")?;
        write_rust_gated_mlp_activation(out, "            ", act)?;
        writeln!(out, "            {dst} = g_act * up;")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    } else {
        let n_strip = 64usize.min(n).max(1);
        writeln!(out, "    for m in 0..{m} {{")?;
        writeln!(out, "        for n0 in (0..{n}).step_by({n_strip}) {{")?;
        writeln!(out, "            let n_end = (n0 + {n_strip}).min({n});")?;
        writeln!(out, "            let mut gate_buf = [0.0_f32; {n_strip}];")?;
        writeln!(out, "            let mut up_buf = [0.0_f32; {n_strip}];")?;
        writeln!(out, "            for k in 0..{k} {{")?;
        writeln!(out, "                let xv = {a};")?;
        writeln!(out, "                for n in n0..n_end {{")?;
        writeln!(out, "                    gate_buf[n - n0] += xv * {wg};")?;
        writeln!(out, "                    up_buf[n - n0] += xv * {wu};")?;
        writeln!(out, "                }}")?;
        writeln!(out, "            }}")?;
        writeln!(out, "            for n in n0..n_end {{")?;
        writeln!(out, "                let gate = gate_buf[n - n0];")?;
        writeln!(out, "                let up = up_buf[n - n0];")?;
        write_rust_gated_mlp_activation(out, "                ", act)?;
        writeln!(out, "                {dst} = g_act * up;")?;
        writeln!(out, "            }}")?;
        writeln!(out, "        }}")?;
        writeln!(out, "    }}")?;
    }
    Ok(())
}

/// Emits standalone Rust source code from a lowered [`LoopModule`].
pub fn emit_rust_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    emit_rust_from_loop_ir_with_threshold(loop_mod, DEFAULT_DENSE_CONST_FAST_THRESHOLD)
}

/// Emits standalone Rust source code from a lowered [`LoopModule`] with a custom dense-constant
/// fast emission threshold.
pub(crate) fn emit_rust_from_loop_ir_with_threshold(
    loop_mod: &LoopModule,
    dense_const_fast_threshold: usize,
) -> Result<String> {
    let mut out = String::with_capacity(estimate_loop_module_output_capacity(loop_mod));
    writeln!(
        out,
        "// Auto-generated by CastForge Loop-IR Codegen (Target: Rust)"
    )?;
    writeln!(
        out,
        "#![allow(\n\
         \x20   clippy::excessive_precision,\n\
         \x20   unused_variables,\n\
         \x20   clippy::identity_op,\n\
         \x20   dead_code,\n\
         \x20   unused_mut,\n\
         \x20   unused_assignments\n\
         )]\n"
    )?;
    let need_f16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::F16));
    let need_bf16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::BF16));
    emit_half_conversion_helpers(&mut out, LoopDialect::Rust, need_f16, need_bf16)?;
    let ordered: Vec<_> = loop_mod
        .kernels
        .iter()
        .filter(|k| k.is_private)
        .chain(loop_mod.kernels.iter().filter(|k| !k.is_private))
        .collect();
    for kernel in ordered {
        let params: Vec<String> = kernel
            .params
            .iter()
            .map(|(n, len)| {
                let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::Rust);
                format!("{n}: &[{ty}; {len}]")
            })
            .collect();
        let param_names: Vec<String> = kernel.params.iter().map(|(n, _)| n.clone()).collect();
        let out_names: Vec<&str> = kernel.outputs.iter().map(|(n, _)| n.as_str()).collect();
        let ret_ty = if kernel.outputs.len() == 1 {
            let (out_name, out_len) = &kernel.outputs[0];
            let out_ty = target_type_name(kernel.buffer_dtype(out_name), LoopDialect::Rust);
            format!("[{out_ty}; {out_len}]")
        } else {
            let parts: Vec<String> = kernel
                .outputs
                .iter()
                .map(|(out_name, out_len)| {
                    let out_ty = target_type_name(kernel.buffer_dtype(out_name), LoopDialect::Rust);
                    format!("[{out_ty}; {out_len}]")
                })
                .collect();
            format!("({})", parts.join(", "))
        };
        let vis = if kernel.is_private { "" } else { "pub " };
        let use_arena = kernel.arena_len > 0 && !kernel.arena_offsets.is_empty();
        let arena_elems = if use_arena { kernel.arena_len } else { 0 };
        let ws_const = format!("{}_WORKSPACE_F32_ELEMS", kernel.name.to_ascii_uppercase());
        writeln!(out, "{vis}const {ws_const}: usize = {arena_elems};\n")?;
        let mut ws_params = params.clone();
        ws_params.push("workspace: &mut [f32]".to_string());
        writeln!(
            out,
            "{vis}fn {}_with_workspace({}) -> {ret_ty} {{",
            kernel.name,
            ws_params.join(", ")
        )?;
        for (out_name, out_len) in &kernel.outputs {
            let out_dt = kernel.buffer_dtype(out_name);
            let out_zero = target_zero_lit(out_dt, LoopDialect::Rust);
            writeln!(out, "    let mut {out_name} = [{out_zero}; {out_len}];")?;
        }
        if use_arena {
            writeln!(
                out,
                "    assert!(\n        workspace.len() >= {arena_elems},\n        \
                 \"{}_with_workspace requires at least {arena_elems} f32 workspace elements, \
                 got {{}}\",\n        workspace.len()\n    );",
                kernel.name
            )?;
            writeln!(out, "    let cf_arena = &mut workspace[..{arena_elems}];")?;
        } else {
            writeln!(out, "    let _ = workspace;")?;
        }
        for stmt in &kernel.body {
            if let crate::codegen::LoopStmt::TiledGemm(g) = stmt {
                let offs = use_arena.then_some(&kernel.arena_offsets);
                super::loop_gemm::emit_rust_tiled_gemm(
                    &mut out,
                    g,
                    1,
                    &kernel.buffer_dtypes,
                    offs,
                )?;
                continue;
            }
            if use_arena
                && let crate::codegen::LoopStmt::Alloc { name, .. } = stmt
                && kernel.arena_offsets.contains_key(name)
            {
                continue;
            }
            if use_arena
                && let crate::codegen::LoopStmt::ConstFill { dst, values } = stmt
                && let Some(&off) = kernel.arena_offsets.get(dst)
            {
                match values {
                    castforge_ir::ConstFillValues::Splat { value, len } => {
                        writeln!(out, "    for cf_i in 0..{len} {{")?;
                        write!(out, "        cf_arena[{off} + cf_i] = ")?;
                        write_rust_f32(&mut out, *value)?;
                        writeln!(out, ";")?;
                        writeln!(out, "    }}")?;
                    }
                    castforge_ir::ConstFillValues::Dense(vals) if !vals.is_empty() => {
                        let len = vals.len();
                        let end = off + len;
                        writeln!(out, "    {{")?;
                        if len >= dense_const_fast_threshold {
                            write!(out, "        static _CF_BITS: [u32; {len}] = [")?;
                            write_rust_f32_bits_array(&mut out, vals);
                            writeln!(out, "];")?;
                            writeln!(out, "        for cf_i in 0..{len} {{")?;
                            writeln!(
                                out,
                                "            cf_arena[{off} + cf_i] = \
                                 f32::from_bits(_CF_BITS[cf_i]);"
                            )?;
                            writeln!(out, "        }}")?;
                        } else {
                            write!(out, "        static _CF_DATA: [f32; {len}] = [")?;
                            for (i, &v) in vals.iter().enumerate() {
                                if i > 0 {
                                    out.push_str(", ");
                                }
                                write_rust_f32(&mut out, v)?;
                            }
                            writeln!(out, "];")?;
                            writeln!(
                                out,
                                "        cf_arena[{off}..{end}].copy_from_slice(&_CF_DATA);"
                            )?;
                        }
                        writeln!(out, "    }}")?;
                    }
                    _ => {}
                }
                continue;
            }
            let effective = if use_arena {
                rewrite_loop_stmt_arena(stmt, &kernel.arena_offsets)
            } else {
                stmt.clone()
            };
            emit_rust_loop_stmt_with_threshold(
                &effective,
                &out_names,
                1,
                &kernel.buffer_dtypes,
                dense_const_fast_threshold,
                &mut out,
            )?;
        }
        if kernel.outputs.len() == 1 {
            writeln!(out, "    {}", kernel.outputs[0].0)?;
        } else {
            writeln!(out, "    ({})", out_names.join(", "))?;
        }
        writeln!(out, "}}\n")?;
        writeln!(
            out,
            "{vis}fn {}({}) -> {ret_ty} {{",
            kernel.name,
            params.join(", ")
        )?;
        let mut call_args = param_names;
        if use_arena && arena_elems > STACK_ARENA_MAX_ELEMS {
            writeln!(out, "    let mut cf_arena = vec![0.0_f32; {arena_elems}];")?;
            call_args.push("&mut cf_arena".to_string());
        } else if use_arena {
            writeln!(out, "    let mut cf_arena = [0.0_f32; {arena_elems}];")?;
            call_args.push("&mut cf_arena".to_string());
        } else {
            call_args.push("&mut []".to_string());
        }
        writeln!(
            out,
            "    {}_with_workspace({})",
            kernel.name,
            call_args.join(", ")
        )?;
        writeln!(out, "}}\n")?;
    }
    Ok(out)
}

fn rewrite_index_arena(
    idx: &crate::codegen::IndexExpr,
    offsets: &indexmap::IndexMap<String, usize>,
) -> crate::codegen::IndexExpr {
    use crate::codegen::IndexExpr;
    match idx {
        IndexExpr::Const(v) => IndexExpr::Const(*v),
        IndexExpr::Var(s) => IndexExpr::Var(s.clone()),
        IndexExpr::LoadToInt { buf, index } => {
            let inner = rewrite_index_arena(index, offsets);
            if let Some(&off) = offsets.get(buf) {
                IndexExpr::LoadToInt {
                    buf: "cf_arena".to_string(),
                    index: Box::new(IndexExpr::u(off) + inner),
                }
            } else {
                IndexExpr::LoadToInt {
                    buf: buf.clone(),
                    index: Box::new(inner),
                }
            }
        }
        IndexExpr::Add(a, b) => IndexExpr::Add(
            Box::new(rewrite_index_arena(a, offsets)),
            Box::new(rewrite_index_arena(b, offsets)),
        ),
        IndexExpr::Sub(a, b) => IndexExpr::Sub(
            Box::new(rewrite_index_arena(a, offsets)),
            Box::new(rewrite_index_arena(b, offsets)),
        ),
        IndexExpr::Mul(a, b) => IndexExpr::Mul(
            Box::new(rewrite_index_arena(a, offsets)),
            Box::new(rewrite_index_arena(b, offsets)),
        ),
        IndexExpr::Div(a, b) => IndexExpr::Div(
            Box::new(rewrite_index_arena(a, offsets)),
            Box::new(rewrite_index_arena(b, offsets)),
        ),
        IndexExpr::Rem(a, b) => IndexExpr::Rem(
            Box::new(rewrite_index_arena(a, offsets)),
            Box::new(rewrite_index_arena(b, offsets)),
        ),
        IndexExpr::Clamp { val, lo, hi } => IndexExpr::Clamp {
            val: Box::new(rewrite_index_arena(val, offsets)),
            lo: *lo,
            hi: *hi,
        },
    }
}

fn rewrite_expr_arena(
    expr: &crate::codegen::LoopExpr,
    offsets: &indexmap::IndexMap<String, usize>,
) -> crate::codegen::LoopExpr {
    use crate::codegen::{IndexExpr, LoopExpr};
    match expr {
        LoopExpr::Load { buf, index } => {
            let inner = rewrite_index_arena(index, offsets);
            if let Some(&off) = offsets.get(buf) {
                LoopExpr::Load {
                    buf: "cf_arena".to_string(),
                    index: IndexExpr::u(off) + inner,
                }
            } else {
                LoopExpr::Load {
                    buf: buf.clone(),
                    index: inner,
                }
            }
        }
        LoopExpr::Unary { op, arg } => LoopExpr::Unary {
            op: *op,
            arg: Box::new(rewrite_expr_arena(arg, offsets)),
        },
        LoopExpr::Binary { op, lhs, rhs } => LoopExpr::Binary {
            op: *op,
            lhs: Box::new(rewrite_expr_arena(lhs, offsets)),
            rhs: Box::new(rewrite_expr_arena(rhs, offsets)),
        },
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => LoopExpr::Select {
            cond: Box::new(rewrite_expr_arena(cond, offsets)),
            on_true: Box::new(rewrite_expr_arena(on_true, offsets)),
            on_false: Box::new(rewrite_expr_arena(on_false, offsets)),
        },
        LoopExpr::DequantI8 {
            val,
            scale,
            zero_point,
        } => LoopExpr::DequantI8 {
            val: Box::new(rewrite_expr_arena(val, offsets)),
            scale: *scale,
            zero_point: *zero_point,
        },
        other => other.clone(),
    }
}

fn rewrite_cond_arena(
    cond: &crate::codegen::LoopCond,
    offsets: &indexmap::IndexMap<String, usize>,
) -> crate::codegen::LoopCond {
    use crate::codegen::LoopCond;
    match cond {
        LoopCond::InBounds { expr, lo, hi } => LoopCond::InBounds {
            expr: rewrite_index_arena(expr, offsets),
            lo: *lo,
            hi: *hi,
        },
        LoopCond::And(a, b) => LoopCond::And(
            Box::new(rewrite_cond_arena(a, offsets)),
            Box::new(rewrite_cond_arena(b, offsets)),
        ),
        LoopCond::NonZero(e) => LoopCond::NonZero(rewrite_expr_arena(e, offsets)),
    }
}

fn rewrite_loop_stmt_arena(
    stmt: &crate::codegen::LoopStmt,
    offsets: &indexmap::IndexMap<String, usize>,
) -> crate::codegen::LoopStmt {
    use crate::codegen::{IndexExpr, LoopStmt};
    match stmt {
        LoopStmt::LetScalar { name, init } => LoopStmt::LetScalar {
            name: name.clone(),
            init: rewrite_expr_arena(init, offsets),
        },
        LoopStmt::SetScalar { name, expr } => LoopStmt::SetScalar {
            name: name.clone(),
            expr: rewrite_expr_arena(expr, offsets),
        },
        LoopStmt::For {
            var,
            lower,
            upper,
            step,
            parallel,
            vectorized,
            unroll,
            body,
        } => LoopStmt::For {
            var: var.clone(),
            lower: *lower,
            upper: *upper,
            step: *step,
            parallel: *parallel,
            vectorized: *vectorized,
            unroll: *unroll,
            body: body
                .iter()
                .map(|s| rewrite_loop_stmt_arena(s, offsets))
                .collect(),
        },
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => LoopStmt::If {
            cond: rewrite_cond_arena(cond, offsets),
            then_body: then_body
                .iter()
                .map(|s| rewrite_loop_stmt_arena(s, offsets))
                .collect(),
            else_body: else_body
                .iter()
                .map(|s| rewrite_loop_stmt_arena(s, offsets))
                .collect(),
        },
        LoopStmt::Assign { dst, index, expr } => {
            let new_idx = rewrite_index_arena(index, offsets);
            let new_expr = rewrite_expr_arena(expr, offsets);
            if let Some(&off) = offsets.get(dst) {
                LoopStmt::Assign {
                    dst: "cf_arena".to_string(),
                    index: IndexExpr::u(off) + new_idx,
                    expr: new_expr,
                }
            } else {
                LoopStmt::Assign {
                    dst: dst.clone(),
                    index: new_idx,
                    expr: new_expr,
                }
            }
        }
        other => other.clone(),
    }
}
