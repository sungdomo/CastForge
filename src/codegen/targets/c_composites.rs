//! Composite operation emitters, C/C++ header generator, shared-library compiler, and Loop-IR
//! C99 backend.

use super::c::c_idx;
use crate::codegen::targets::loop_emit::{
    LoopDialect, emit_c_family_loop_stmt, emit_half_conversion_helpers, stmts_use_heap_alloc,
    target_type_name,
};
use crate::codegen::{
    CodegenTarget, LoopDType, TargetConfig, create_secure_temp_dir, format_c_f32,
    generate_code_with_config, lower_to_loop_ir, matmul_dims_ex, run_command_with_timeout,
    sanitize_ident, tensor_len, tensor_shape_dims, value_ident,
};
use crate::ir::{LoopModule, Module, Payload, Translator, ValueId};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fmt::Write;
use std::fs;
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
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let q = value_ident(module, q_id, names, counter);
    let k = value_ident(module, k_id, names, counter);
    let v = value_ident(module, v_id, names, counter);
    let q_dims = module.values[q_id]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, 1]);
    let v_dims = module.values[v_id]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, 1]);
    let seq_q = *q_dims.first().unwrap_or(&1);
    let d_k = *q_dims.get(1).unwrap_or(&1);
    let seq_kv = *v_dims.first().unwrap_or(&1);
    let d_v = *v_dims.get(1).unwrap_or(&1);
    let scale = match op.attributes.get("scale") {
        Some(crate::ir::Attribute::Float(f)) => *f as f32,
        _ => 1.0_f32,
    };
    let k_transposed = op
        .attributes
        .get("k_transposed")
        .is_some_and(|a| matches!(a, crate::ir::Attribute::Bool(true)));
    let k_idx = if k_transposed {
        format!("c * {d_k} + kd")
    } else {
        format!("kd * {seq_kv} + c")
    };
    let mask_info = op.operands.get(3).map(|&mask_id| {
        let m_ident = value_ident(module, mask_id, names, counter);
        let m_len = tensor_len(module, mask_id).max(1);
        (m_ident, m_len)
    });
    let sc_s = format_c_f32(scale);
    writeln!(
        out,
        "    /* [attention:flash_online_softmax(O(1)_workspace, d_v={d_v})] */"
    )?;
    writeln!(out, "    for (int r = 0; r < {seq_q}; ++r) {{")?;
    writeln!(out, "        float o_acc[{d_v}] = {{0}};")?;
    writeln!(out, "        float m_prev = -1e30f;")?;
    writeln!(out, "        float l_prev = 0.0f;")?;
    writeln!(out, "        for (int c = 0; c < {seq_kv}; ++c) {{")?;
    writeln!(out, "            float acc = 0.0f;")?;
    writeln!(
        out,
        "            for (int kd = 0; kd < {d_k}; ++kd) acc += {q}[r * {d_k} + kd] * {k}[{k_idx}];"
    )?;
    if let Some((m_ident, m_len)) = mask_info {
        let m_idx = if m_len >= seq_q * seq_kv {
            format!("r * {seq_kv} + c")
        } else {
            format!("(r * {seq_kv} + c) % {m_len}")
        };
        writeln!(
            out,
            "            float s = acc * {sc_s} + {m_ident}[{m_idx}];"
        )?;
    } else {
        writeln!(out, "            float s = acc * {sc_s};")?;
    }
    writeln!(out, "            float m_new = fmaxf(m_prev, s);")?;
    writeln!(out, "            float alpha = expf(m_prev - m_new);")?;
    writeln!(out, "            float beta = expf(s - m_new);")?;
    writeln!(out, "            l_prev = l_prev * alpha + beta;")?;
    writeln!(
        out,
        "            for (int d = 0; d < {d_v}; ++d) \
         o_acc[d] = o_acc[d] * alpha + beta * {v}[c * {d_v} + d];"
    )?;
    writeln!(out, "            m_prev = m_new;")?;
    writeln!(out, "        }}")?;
    writeln!(
        out,
        "        for (int d = 0; d < {d_v}; ++d) {res_name}[r * {d_v} + d] = o_acc[d] / l_prev;"
    )?;
    writeln!(out, "    }}")?;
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
    let ext_exprs: Vec<String> = inputs
        .iter()
        .map(|&v| {
            let n = value_ident(module, v, names, counter);
            c_idx(module, v, res_len, &n, "i")
        })
        .collect();
    let specs: Vec<&str> = steps_str.split(';').filter(|s| !s.is_empty()).collect();
    writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
    for (idx, spec) in specs.iter().enumerate() {
        let Some((op_name, rest)) = spec.split_once('(') else {
            continue;
        };
        let args: Vec<String> = rest
            .trim_end_matches(')')
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|tok| {
                let tok = tok.trim();
                if let Some(step_idx) = tok
                    .strip_prefix('s')
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&k| k < idx)
                {
                    format!("s{step_idx}")
                } else {
                    tok.parse::<usize>()
                        .ok()
                        .and_then(|k| ext_exprs.get(k).cloned())
                        .unwrap_or_else(|| "0.0f".to_string())
                }
            })
            .collect();
        let a0 = args.first().map(String::as_str).unwrap_or("0.0f");
        let a1 = args.get(1).map(String::as_str).unwrap_or("0.0f");
        let expr = match op_name.trim() {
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
    let last_idx = specs.len().saturating_sub(1);
    writeln!(out, "        {res_name}[i] = s{last_idx};")?;
    writeln!(out, "    }}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_qmatmul(
    module: &Module,
    op: &crate::ir::Operation,
    inputs: &[ValueId],
    res_name: &str,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let packed = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, crate::ir::Attribute::Bool(true)));
    let scale = match op.attributes.get("scale") {
        Some(crate::ir::Attribute::Float(f)) => *f as f32,
        _ => 1.0_f32,
    };
    let zp = match op.attributes.get("zero_point") {
        Some(crate::ir::Attribute::Int(z)) => *z as i32,
        _ => 0,
    };
    let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], packed);
    let a = value_ident(module, inputs[0], names, counter);
    let w_q = value_ident(module, inputs[1], names, counter);
    let b_idx = if packed {
        format!("n * {k} + k")
    } else {
        format!("k * {n} + n")
    };
    let sc_s = format_c_f32(scale);
    let epilogue = op
        .attributes
        .get("epilogue")
        .and_then(|a| a.as_str())
        .unwrap_or("bias");
    let z_info = inputs.get(3).map(|&z_id| {
        let z_name = value_ident(module, z_id, names, counter);
        let z_len = tensor_len(module, z_id).max(1);
        let z_idx = if z_len <= n {
            format!("n % {z_len}")
        } else {
            format!("(m * {n} + n) % {z_len}")
        };
        format!("{z_name}[{z_idx}]")
    });
    writeln!(
        out,
        "    /* [qmatmul:on-the-fly dequant(scale={scale:.6}, zp={zp})] */"
    )?;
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
    if let Some(&bias_id) = inputs.get(2) {
        let bias = value_ident(module, bias_id, names, counter);
        let bias_len = tensor_len(module, bias_id).max(1);
        let bias_idx = if bias_len <= n {
            format!("n % {bias_len}")
        } else {
            format!("m * {n} + n")
        };
        writeln!(out, "            float qval = acc + {bias}[{bias_idx}];")?;
        let out_expr = match epilogue {
            "bias_relu" | "relu" => {
                let floor_e = z_info.as_deref().unwrap_or("0.0f");
                format!("fmaxf(qval, {floor_e})")
            }
            "bias_tanh" | "tanh" => "tanhf(qval)".to_string(),
            "bias_silu" | "silu" => "(qval / (1.0f + expf(-qval)))".to_string(),
            "bias_gelu" | "gelu" => "(0.5f * qval * (1.0f + tanhf(0.79788456f * \
                 (qval + 0.044715f * qval * qval * qval))))"
                .to_string(),
            "bias_scale" => {
                if let Some(z_e) = z_info.as_deref() {
                    format!("(qval * {z_e})")
                } else {
                    "qval".to_string()
                }
            }
            _ => "qval".to_string(),
        };
        writeln!(out, "            {res_name}[m * {n} + n] = {out_expr};")?;
    } else {
        writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
    }
    writeln!(out, "        }}")?;
    writeln!(out, "    }}")?;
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
    out: &mut String,
) -> Result<()> {
    let x = value_ident(module, inputs[0], names, counter);
    let res_in = value_ident(module, inputs[1], names, counter);
    let dims = module.values[inputs[0]]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, res_len]);
    let cols = *dims.last().unwrap_or(&res_len).max(&1);
    let rows = (res_len / cols).max(1);
    let eps = match op.attributes.get("eps") {
        Some(crate::ir::Attribute::Float(f)) => *f as f32,
        _ => 1e-5_f32,
    };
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
    if let Some(&w_id) = inputs.get(2) {
        let w = value_ident(module, w_id, names, counter);
        let w_idx = if tensor_len(module, w_id) <= cols {
            "c".to_string()
        } else {
            format!("r * {cols} + c")
        };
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
    out: &mut String,
) -> Result<()> {
    let x = value_ident(module, inputs[0], names, counter);
    let dims = module.values[inputs[0]]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, res_len]);
    let cols = *dims.last().unwrap_or(&res_len).max(&1);
    let rows = (res_len / cols).max(1);
    let eps = match op.attributes.get("eps") {
        Some(crate::ir::Attribute::Float(f)) => *f as f32,
        _ => 1e-5_f32,
    };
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
    let mut expr = format!("({x}[r * {cols} + c] - mean) * inv");
    if let Some(&g_id) = inputs.get(1) {
        let g = value_ident(module, g_id, names, counter);
        let g_idx = if tensor_len(module, g_id) <= cols {
            "c".to_string()
        } else {
            format!("r * {cols} + c")
        };
        expr = format!("{expr} * {g}[{g_idx}]");
    }
    if let Some(&b_id) = inputs.get(2) {
        let b = value_ident(module, b_id, names, counter);
        let b_idx = if tensor_len(module, b_id) <= cols {
            "c".to_string()
        } else {
            format!("r * {cols} + c")
        };
        expr = format!("{expr} + {b}[{b_idx}]");
    }
    writeln!(
        out,
        "        for (int c = 0; c < {cols}; ++c) {res_name}[r * {cols} + c] = {expr};"
    )?;
    writeln!(out, "    }}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_c_gated_mlp(
    module: &Module,
    op: &crate::ir::Operation,
    x_id: ValueId,
    w_id: ValueId,
    res_name: &str,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let packed = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, crate::ir::Attribute::Bool(true)));
    let act = op
        .attributes
        .get("activation")
        .and_then(|a| a.as_str())
        .unwrap_or("swiglu");
    let (m, k, wide_n) = matmul_dims_ex(module, x_id, w_id, packed);
    let n = (wide_n / 2).max(1);
    let a = value_ident(module, x_id, names, counter);
    let w = value_ident(module, w_id, names, counter);
    let wg_idx = if packed {
        format!("n * {k} + k")
    } else {
        format!("k * {wide_n} + n")
    };
    let wu_idx = if packed {
        format!("(n + {n}) * {k} + k")
    } else {
        format!("k * {wide_n} + n + {n}")
    };
    writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
    writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
    writeln!(out, "            float gate = 0.0f;")?;
    writeln!(out, "            float up = 0.0f;")?;
    writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
    writeln!(out, "                float xv = {a}[m * {k} + k];")?;
    writeln!(out, "                gate += xv * {w}[{wg_idx}];")?;
    writeln!(out, "                up += xv * {w}[{wu_idx}];")?;
    writeln!(out, "            }}")?;
    if act == "geglu" {
        writeln!(
            out,
            "            float g_act = 0.5f * gate * \
             (1.0f + tanhf(0.79788456f * (gate + 0.044715f * gate * gate * gate)));"
        )?;
    } else {
        writeln!(
            out,
            "            float g_act = gate / (1.0f + expf(-gate));"
        )?;
    }
    writeln!(out, "            {res_name}[m * {n} + n] = g_act * up;")?;
    writeln!(out, "        }}")?;
    writeln!(out, "    }}")?;
    Ok(())
}

/// Generates a C/C++ FFI header (`.h`) matching the C99 symbols emitted by `codegen-c`.
pub fn emit_c_header(module: &Module) -> Result<String> {
    let loop_mod = lower_to_loop_ir(module, &TargetConfig::default());
    let guard = format!(
        "CASTFORGE_{}_H",
        sanitize_ident(&loop_mod.name).to_uppercase()
    );
    let mut out = String::new();
    writeln!(out, "/* Auto-generated C/C++ FFI Header by CastForge */")?;
    writeln!(out, "#ifndef {guard}")?;
    writeln!(out, "#define {guard}\n")?;
    writeln!(out, "#include <stddef.h>")?;
    if loop_mod.kernels.iter().any(|k| k.uses_int_or_half_types()) {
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
        let out_ty = target_type_name(kernel.buffer_dtype(&kernel.output.0), LoopDialect::C99);
        args.push(format!("{out_ty} {}[{}]", kernel.output.0, kernel.output.1));
        writeln!(out, "void {}({});", kernel.name, args.join(", "))?;
    }

    writeln!(out, "\n#ifdef __cplusplus")?;
    writeln!(out, "}}")?;
    writeln!(out, "#endif\n")?;
    writeln!(out, "#endif /* {guard} */")?;
    Ok(out)
}

/// Compiles `module` into a native shared library (`.so` / `.dylib`) byte vector.
pub fn compile_shared_lib(module: &Module, config: &TargetConfig) -> Result<Vec<u8>> {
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
    #[cfg(target_os = "macos")]
    let (lib_name, shared_flag) = ("libcastforge_kernel.dylib", "-dynamiclib");
    #[cfg(not(target_os = "macos"))]
    let (lib_name, shared_flag) = ("libcastforge_kernel.so", "-shared");
    let lib_path = tmp_dir.join(lib_name);
    fs::write(&src_path, &c_src)?;

    let run_cc = |use_omp: bool| -> Result<std::process::Output> {
        let mut cmd = Command::new("cc");
        cmd.arg("-O3")
            .arg("-march=native")
            .arg(shared_flag)
            .arg("-fPIC");
        if use_omp {
            cmd.arg("-fopenmp");
        }
        cmd.arg(&src_path).arg("-lm").arg("-o").arg(&lib_path);
        run_command_with_timeout(&mut cmd, Duration::from_secs(30), "cc shared lib")
    };
    let mut out = run_cc(config.parallel)?;
    if !out.status.success() && config.parallel {
        out = run_cc(false)?;
    }
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "`cc {shared_flag}` exited with non-zero status {}: {stderr}",
            out.status
        );
    }
    let bytes = fs::read(&lib_path).context("Failed to read compiled shared library")?;
    Ok(bytes)
}

/// Emits portable C99 source code from a lowered [`LoopModule`].
pub fn emit_c_from_loop_ir(loop_mod: &LoopModule) -> Result<String> {
    let need_f16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::F16));
    let need_bf16 = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::BF16));
    let need_stdint = loop_mod.kernels.iter().any(|k| k.uses_int_or_half_types());
    let need_bool = loop_mod
        .kernels
        .iter()
        .any(|k| k.uses_dtype(LoopDType::Bool));
    let mut out = String::new();
    writeln!(out, "/* Auto-generated by CastForge C99 LoopIR Backend */")?;
    writeln!(out, "#include <math.h>")?;
    if need_bool {
        writeln!(out, "#include <stdbool.h>")?;
    }
    if need_stdint {
        writeln!(out, "#include <stdint.h>")?;
    }
    if need_f16 || need_bf16 {
        writeln!(out, "#include <string.h>")?;
    }
    if loop_mod
        .kernels
        .iter()
        .any(|k| k.arena_len > 65_536 || stmts_use_heap_alloc(&k.body))
    {
        writeln!(out, "#include <stdlib.h>")?;
    }
    writeln!(out)?;
    emit_half_conversion_helpers(&mut out, LoopDialect::C99, need_f16, need_bf16)?;
    let ordered: Vec<_> = loop_mod
        .kernels
        .iter()
        .filter(|k| k.is_private)
        .chain(loop_mod.kernels.iter().filter(|k| !k.is_private))
        .collect();
    for kernel in ordered {
        let mut sig: Vec<String> = kernel
            .params
            .iter()
            .map(|(n, len)| {
                let ty = target_type_name(kernel.buffer_dtype(n), LoopDialect::C99);
                format!("const {ty} {n}[{len}]")
            })
            .collect();
        let out_ty = target_type_name(kernel.buffer_dtype(&kernel.output.0), LoopDialect::C99);
        sig.push(format!("{out_ty} {}[{}]", kernel.output.0, kernel.output.1));
        let prefix = if kernel.is_private { "static " } else { "" };
        writeln!(out, "{prefix}void {}({}) {{", kernel.name, sig.join(", "))?;
        let mut heap_allocs = Vec::new();
        let use_arena = kernel.arena_len > 0 && !kernel.arena_offsets.is_empty();
        if use_arena {
            if kernel.arena_len > 65_536 {
                writeln!(
                    out,
                    "    float* cf_arena = (float*)calloc({}u, sizeof(float));",
                    kernel.arena_len
                )?;
                writeln!(out, "    if (!cf_arena) return;")?;
                heap_allocs.push("cf_arena".to_string());
            } else {
                writeln!(out, "    float cf_arena[{}] = {{0}};", kernel.arena_len)?;
            }
        }
        for stmt in &kernel.body {
            if use_arena
                && let crate::codegen::LoopStmt::Alloc { name, .. } = stmt
                && name != &kernel.output.0
                && let Some(&off) = kernel.arena_offsets.get(name)
            {
                writeln!(out, "    float* {name} = cf_arena + {off};")?;
                continue;
            }
            emit_c_family_loop_stmt(
                &mut out,
                stmt,
                &kernel.output.0,
                LoopDialect::C99,
                "0",
                1,
                false,
                false,
                &kernel.buffer_dtypes,
                Some(&mut heap_allocs),
            )?;
        }
        for name in heap_allocs {
            writeln!(out, "    free({name});")?;
        }
        writeln!(out, "}}\n")?;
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

/// Native Shared Library Translator (`Ir(Module) -> Bytes(.so/.dylib)`).
#[derive(Default)]
pub struct SharedLibTranslator {
    pub config: TargetConfig,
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
        Ok(Payload::Bytes(compile_shared_lib(&module, &self.config)?))
    }
}
