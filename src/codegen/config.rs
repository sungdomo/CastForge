//! Code generation target configuration ([`CodegenTarget`], [`SimdIsa`], [`TargetConfig`]).

use super::*;
use crate::ir::{Attribute, Dim, Module, Operation, TensorType, ValueId};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodegenTarget {
    Rust,
    C,
    Wgsl,
    Cuda,
    Msl,
    Hip,
    OpenCl,
}

impl CodegenTarget {
    /// Strictly parses a target identifier string (`"rust"`, `"c"`, `"wgsl"`, `"cuda"`, `"msl"`,
    /// `"hip"`, `"opencl"`), returning an error on unrecognized target names.
    pub fn try_parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Ok(Self::Rust),
            "c" | "c99" => Ok(Self::C),
            "wgsl" | "webgpu" => Ok(Self::Wgsl),
            "cuda" | "cu" | "nvptx" => Ok(Self::Cuda),
            "msl" | "metal" => Ok(Self::Msl),
            "hip" | "rocm" => Ok(Self::Hip),
            "opencl" | "cl" => Ok(Self::OpenCl),
            other => anyhow::bail!(
                "Unknown codegen target `{other}` \
                 (expected: rust, c, wgsl, cuda, msl, hip, opencl)"
            ),
        }
    }

    /// Parses a target identifier string, falling back to `CodegenTarget::Rust` on unknown names.
    /// Prefer [`CodegenTarget::try_parse`] when strict validation is required.
    pub fn parse(s: &str) -> Self {
        Self::try_parse(s).unwrap_or(Self::Rust)
    }

    /// Returns the canonical lowercase target name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::C => "c",
            Self::Wgsl => "wgsl",
            Self::Cuda => "cuda",
            Self::Msl => "msl",
            Self::Hip => "hip",
            Self::OpenCl => "opencl",
        }
    }
}

/// Generate executable source code from a CastForge `Module` for the requested `CodegenTarget`.
pub fn generate_code(module: &Module, target: CodegenTarget) -> Result<String> {
    generate_code_with_config(module, target, &TargetConfig::default())
}

/// Generate executable source code parameterized by `TargetConfig` via [`BackendRegistry`].
pub fn generate_code_with_config(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
) -> Result<String> {
    let reg = BackendRegistry::with_builtin_backends();
    reg.generate(target.as_str(), module, config)
}

/// A-to-B Backend Codegen Translator (`Ir(Module) -> Text(Rust|C99|WGSL|CUDA|MSL|HIP|OpenCL)`).
pub struct CodegenTranslator {
    pub target: CodegenTarget,
    pub config: TargetConfig,
}

impl CodegenTranslator {
    /// Creates a [`CodegenTranslator`] for `target` with default [`TargetConfig`].
    pub fn new(target: CodegenTarget) -> Self {
        Self {
            target,
            config: TargetConfig::default(),
        }
    }

    /// Creates a [`CodegenTranslator`] for `target` and `config`.
    pub fn with_config(target: CodegenTarget, config: TargetConfig) -> Self {
        Self { target, config }
    }
}

impl crate::ir::Translator for CodegenTranslator {
    fn name(&self) -> &str {
        match self.target {
            CodegenTarget::Rust => "codegen-rust",
            CodegenTarget::C => "codegen-c",
            CodegenTarget::Wgsl => "codegen-wgsl",
            CodegenTarget::Cuda => "codegen-cuda",
            CodegenTarget::Msl => "codegen-msl",
            CodegenTarget::Hip => "codegen-hip",
            CodegenTarget::OpenCl => "codegen-opencl",
        }
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> Result<crate::ir::Payload> {
        let module = input.into_ir()?;
        let code = generate_code_with_config(&module, self.target, &self.config)?;
        Ok(crate::ir::Payload::Text(code))
    }
}

/// A-to-B Roofline Cost Report Translator (`Ir(Module) -> Text(JSON)`).
#[derive(Default)]
pub struct RooflineReportTranslator {
    pub roofline: HardwareRoofline,
}

impl crate::ir::Translator for RooflineReportTranslator {
    fn name(&self) -> &str {
        "roofline-report"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> Result<crate::ir::Payload> {
        let module = input.into_ir()?;
        let report = analyze_module_cost_with_roofline(&module, &self.roofline);
        let json = serde_json::to_string_pretty(&report)?;
        Ok(crate::ir::Payload::Text(json))
    }
}

/// A-to-B Static Memory Plan Translator (`Ir(Module) -> Text(JSON)`).
#[derive(Default)]
pub struct MemoryPlanTranslator;

impl crate::ir::Translator for MemoryPlanTranslator {
    fn name(&self) -> &str {
        "memory-plan"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> Result<crate::ir::Payload> {
        let module = input.into_ir()?;
        let plan = build_memory_plan(&module);
        let json = serde_json::to_string_pretty(&plan)?;
        Ok(crate::ir::Payload::Text(json))
    }
}

pub(crate) const STACK_ARENA_MAX_ELEMS: usize = 65_536;
pub(crate) const MAX_INLINE_CONST_ELEMS: usize = 65_536;

pub(crate) fn splat_f32_attr(attr: &Attribute) -> Option<f32> {
    match attr {
        Attribute::DenseElements { raw_literal, .. } => {
            let trimmed = raw_literal.trim();
            if !trimmed.contains('[') {
                trimmed.parse::<f32>().ok()
            } else {
                None
            }
        }
        Attribute::Float(f) => Some(*f as f32),
        Attribute::Int(i) => Some(*i as f32),
        _ => None,
    }
}

pub(crate) fn is_codegen_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "arena"
            | "out_buf"
            | "output_0"
            | "idx"
            | "gid"
            | "i"
            | "j"
            | "k"
            | "m"
            | "n"
            | "o"
            | "r"
            | "c"
            | "b"
            | "s"
            | "w"
            | "d"
            | "e"
            | "h"
            | "q"
            | "v"
            | "y"
            | "g"
            | "batch"
            | "row"
            | "col"
            | "acc"
            | "acc0"
            | "acc_parts"
            | "total"
            | "m0"
            | "n0"
            | "k0"
            | "k_start"
            | "k_end"
            | "k_base"
            | "m_min"
            | "m_max"
            | "kd"
            | "qi"
            | "kj"
            | "o_acc"
            | "m_prev"
            | "m_new"
            | "l_prev"
            | "lse"
            | "alpha"
            | "beta"
            | "max_v"
            | "mean"
            | "var_s"
            | "sum"
            | "sq"
            | "inv"
            | "val"
            | "act"
            | "gate"
            | "g_act"
            | "gelu_g"
            | "up"
            | "gv"
            | "xv"
            | "qval"
            | "rot"
            | "a_val"
            | "w_val"
            | "out"
            | "oy"
            | "ox"
            | "co"
            | "ky"
            | "kx"
            | "iy"
            | "ix"
            | "ci"
            | "ih"
            | "iw"
            | "valid"
            | "for"
            | "while"
            | "if"
            | "else"
            | "return"
            | "let"
            | "mut"
            | "fn"
            | "var"
            | "const"
            | "int"
            | "float"
            | "double"
            | "void"
            | "struct"
            | "enum"
            | "match"
            | "loop"
            | "break"
            | "continue"
            | "in"
            | "type"
            | "pub"
            | "use"
            | "mod"
            | "crate"
            | "self"
            | "super"
            | "true"
            | "false"
            | "switch"
            | "case"
            | "default"
            | "do"
            | "goto"
            | "sizeof"
            | "static"
            | "extern"
            | "inline"
            | "restrict"
            | "volatile"
            | "register"
            | "auto"
            | "signed"
            | "unsigned"
            | "short"
            | "long"
            | "char"
            | "bool"
    )
}

pub(crate) fn sanitize_ident(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "v_anon".to_string()
    } else if cleaned.chars().next().is_some_and(|c| c.is_ascii_digit())
        || is_codegen_reserved_word(&cleaned)
    {
        format!("v_{cleaned}")
    } else {
        cleaned
    }
}

/// Formats an `f32` literal safely for C99 output (preserving small magnitudes, `NAN`, and
/// `INFINITY`).
pub fn format_c_f32(v: f32) -> String {
    if v.is_nan() {
        "NAN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "(-INFINITY)".to_string()
        } else {
            "INFINITY".to_string()
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            "(-0.0f)".to_string()
        } else {
            "0.0f".to_string()
        }
    } else {
        format!("{v:?}f")
    }
}

/// Formats an `f32` literal safely for Rust output (`f32::NAN`, `f32::INFINITY`,
/// `f32::NEG_INFINITY`, or `{v:?}_f32`).
pub fn format_rust_f32(v: f32) -> String {
    if v.is_nan() {
        "f32::NAN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "f32::NEG_INFINITY".to_string()
        } else {
            "f32::INFINITY".to_string()
        }
    } else {
        format!("{v:?}_f32")
    }
}

/// Formats an `f32` literal safely for WGSL output.
pub fn format_wgsl_f32(v: f32) -> String {
    if v.is_nan() {
        "0.0".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "-3.4028235e38".to_string()
        } else {
            "3.4028235e38".to_string()
        }
    } else {
        format!("{v:?}")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopExprTarget {
    Rust,
    Wgsl,
}

fn is_c_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_matching_delim(s: &str, open_idx: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate().skip(open_idx) {
        if b == open_ch {
            depth += 1;
        } else if b == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut p_depth = 0usize;
    let mut b_depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => p_depth += 1,
            ')' => p_depth = p_depth.saturating_sub(1),
            '[' => b_depth += 1,
            ']' => b_depth = b_depth.saturating_sub(1),
            ',' if p_depth == 0 && b_depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim());
    parts
}

fn split_top_level_ternary(s: &str) -> Option<(&str, &str, &str)> {
    let mut p_depth = 0usize;
    let mut b_depth = 0usize;
    let mut q_idx = None;
    let mut q_nest = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => p_depth += 1,
            ')' => p_depth = p_depth.saturating_sub(1),
            '[' => b_depth += 1,
            ']' => b_depth = b_depth.saturating_sub(1),
            '?' if p_depth == 0 && b_depth == 0 => {
                if q_idx.is_none() {
                    q_idx = Some(i);
                } else {
                    q_nest += 1;
                }
            }
            ':' if p_depth == 0 && b_depth == 0 && q_idx.is_some() => {
                if q_nest == 0 {
                    let qi = q_idx?;
                    return Some((s[..qi].trim(), s[qi + 1..i].trim(), s[i + 1..].trim()));
                }
                q_nest = q_nest.saturating_sub(1);
            }
            _ => {}
        }
    }
    None
}

fn take_cast_operand(s: &str) -> Option<(&str, usize)> {
    let trimmed_start = s.len() - s.trim_start().len();
    let rest = &s[trimmed_start..];
    if rest.starts_with('(') {
        let close = find_matching_delim(rest, 0, b'(', b')')?;
        return Some((&rest[1..close], trimmed_start + close + 1));
    }
    let bytes = rest.as_bytes();
    let mut end = 0usize;
    while end < bytes.len() && is_c_ident_byte(bytes[end]) {
        end += 1;
    }
    if end == 0 {
        return None;
    }
    if end < bytes.len()
        && bytes[end] == b'['
        && let Some(b_close) = find_matching_delim(rest, end, b'[', b']')
    {
        end = b_close + 1;
    }
    Some((&rest[..end], trimmed_start + end))
}

fn translate_c_call(fn_name: &str, args_str: &str, target: LoopExprTarget) -> Option<String> {
    let args = split_top_level_args(args_str);
    let tr = |idx: usize| {
        args.get(idx)
            .map(|a| translate_c_loop_expr(a, false, target))
            .unwrap_or_default()
    };
    let s = match (target, fn_name) {
        (LoopExprTarget::Rust, "expf") => format!("({}).exp()", tr(0)),
        (LoopExprTarget::Rust, "tanhf") => format!("({}).tanh()", tr(0)),
        (LoopExprTarget::Rust, "sqrtf") => format!("({}).sqrt()", tr(0)),
        (LoopExprTarget::Rust, "fabsf") => format!("({}).abs()", tr(0)),
        (LoopExprTarget::Rust, "logf") => format!("({}).ln()", tr(0)),
        (LoopExprTarget::Rust, "rsqrtf") => format!("(1.0_f32 / ({}).sqrt())", tr(0)),
        (LoopExprTarget::Rust, "fmaxf") => format!("({}).max({})", tr(0), tr(1)),
        (LoopExprTarget::Rust, "fminf") => format!("({}).min({})", tr(0), tr(1)),
        (LoopExprTarget::Rust, "isnan") => format!("({}).is_nan()", tr(0)),
        (LoopExprTarget::Wgsl, "expf") => format!("exp({})", tr(0)),
        (LoopExprTarget::Wgsl, "tanhf") => format!("tanh({})", tr(0)),
        (LoopExprTarget::Wgsl, "sqrtf") => format!("sqrt({})", tr(0)),
        (LoopExprTarget::Wgsl, "fabsf") => format!("abs({})", tr(0)),
        (LoopExprTarget::Wgsl, "logf") => format!("log({})", tr(0)),
        (LoopExprTarget::Wgsl, "rsqrtf") => format!("(1.0 / sqrt({}))", tr(0)),
        (LoopExprTarget::Wgsl, "fmaxf") => format!("max({}, {})", tr(0), tr(1)),
        (LoopExprTarget::Wgsl, "fminf") => format!("min({}, {})", tr(0), tr(1)),
        (LoopExprTarget::Wgsl, "isnan") => {
            let a = tr(0);
            format!("({a} != {a})")
        }
        _ => return None,
    };
    Some(s)
}

/// Translates C99 scalar/indexing expressions produced by `lower_to_loop_ir` into Rust or WGSL.
pub(crate) fn translate_c_loop_expr(expr: &str, is_index: bool, target: LoopExprTarget) -> String {
    if let Some((cond, t_br, f_br)) = split_top_level_ternary(expr) {
        let c = translate_c_loop_expr(cond, false, target);
        let t = translate_c_loop_expr(t_br, is_index, target);
        let f = translate_c_loop_expr(f_br, is_index, target);
        return match target {
            LoopExprTarget::Rust => format!("if {c} {{ {t} }} else {{ {f} }}"),
            LoopExprTarget::Wgsl => format!("select({f}, {t}, {c})"),
        };
    }

    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // Handle C-style casts: `(float)` and `(int)`
        if bytes[i] == b'(' {
            if let Some(rest) = expr[i..].strip_prefix("(float)")
                && let Some((inner, consumed)) = take_cast_operand(rest)
            {
                let x = translate_c_loop_expr(inner, false, target);
                match target {
                    LoopExprTarget::Rust => out.push_str(&format!("(({x}) as f32)")),
                    LoopExprTarget::Wgsl => out.push_str(&format!("f32({x})")),
                }
                i += "(float)".len() + consumed;
                continue;
            }
            if let Some(rest) = expr[i..].strip_prefix("(int)")
                && let Some((inner, consumed)) = take_cast_operand(rest)
            {
                let x = translate_c_loop_expr(inner, false, target);
                match (target, is_index) {
                    (LoopExprTarget::Rust, true) => out.push_str(&format!("(({x}) as usize)")),
                    (LoopExprTarget::Rust, false) => out.push_str(&format!("(({x}) as i32)")),
                    (LoopExprTarget::Wgsl, true) => out.push_str(&format!("u32({x})")),
                    (LoopExprTarget::Wgsl, false) => out.push_str(&format!("i32({x})")),
                }
                i += "(int)".len() + consumed;
                continue;
            }
            if let Some(close) = find_matching_delim(expr, i, b'(', b')')
                && split_top_level_ternary(&expr[i + 1..close]).is_some()
            {
                let inner = translate_c_loop_expr(&expr[i + 1..close], is_index, target);
                out.push('(');
                out.push_str(&inner);
                out.push(')');
                i = close + 1;
                continue;
            }
        }

        // Index subscripts use `is_index = true`.
        if bytes[i] == b'['
            && let Some(close) = find_matching_delim(expr, i, b'[', b']')
        {
            let inner = translate_c_loop_expr(&expr[i + 1..close], true, target);
            out.push('[');
            out.push_str(&inner);
            out.push(']');
            i = close + 1;
            continue;
        }

        // C float literals ending in `f` (e.g. `0.0f`, `1e-5f`) at token boundaries.
        let prev_is_ident = i > 0 && is_c_ident_byte(bytes[i - 1]);
        if !prev_is_ident && bytes[i].is_ascii_digit() {
            let start = i;
            let mut j = i;
            let mut saw_float_marker = false;
            while j < bytes.len() {
                if bytes[j].is_ascii_digit() {
                    j += 1;
                } else if bytes[j] == b'.' {
                    saw_float_marker = true;
                    j += 1;
                } else if (bytes[j] == b'e' || bytes[j] == b'E') && saw_float_marker {
                    j += 1;
                    if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                        j += 1;
                    }
                } else if (bytes[j] == b'e' || bytes[j] == b'E')
                    && j + 1 < bytes.len()
                    && (bytes[j + 1].is_ascii_digit()
                        || bytes[j + 1] == b'+'
                        || bytes[j + 1] == b'-')
                {
                    saw_float_marker = true;
                    j += 1;
                    if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                        j += 1;
                    }
                } else {
                    break;
                }
            }
            if saw_float_marker
                && j < bytes.len()
                && bytes[j] == b'f'
                && !bytes.get(j + 1).is_some_and(|&b| is_c_ident_byte(b))
            {
                let lit = &expr[start..j];
                out.push_str(lit);
                if target == LoopExprTarget::Rust {
                    out.push_str("_f32");
                }
                i = j + 1;
                continue;
            }
        }

        // C math function calls on identifier boundaries.
        if !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let start = i;
            let mut end = i;
            while end < bytes.len() && is_c_ident_byte(bytes[end]) {
                end += 1;
            }
            let ident = &expr[start..end];
            if bytes.get(end) == Some(&b'(')
                && let Some(close) = find_matching_delim(expr, end, b'(', b')')
                && let Some(translated) = translate_c_call(ident, &expr[end + 1..close], target)
            {
                out.push_str(&translated);
                i = close + 1;
                continue;
            }
            out.push_str(ident);
            i = end;
            continue;
        }

        let ch = expr[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub(crate) fn sanitize_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-' | '/' | '+') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "op".to_string()
    } else {
        cleaned
    }
}

pub(crate) fn sanitize_comment(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(256)
        .collect::<String>()
        .trim()
        .to_string()
}

pub(crate) fn create_secure_temp_dir(prefix: &str) -> Result<std::path::PathBuf> {
    use anyhow::Context;
    use std::io::Read;
    use std::os::unix::fs::DirBuilderExt;

    let base = std::env::temp_dir();
    for _ in 0..16 {
        let mut rand_bytes = [0u8; 16];
        let mut urandom = std::fs::File::open("/dev/urandom")
            .context("Failed to open /dev/urandom for secure temp directory")?;
        urandom
            .read_exact(&mut rand_bytes)
            .context("Failed to read random bytes for secure temp directory")?;
        let mut hex = String::with_capacity(32);
        for b in rand_bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        let dir = base.join(format!("{prefix}_{hex}"));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Failed to create secure temp dir {}", dir.display())
                });
            }
        }
    }
    anyhow::bail!("Exhausted retries creating unique secure temp directory")
}

pub(crate) fn run_command_with_timeout(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
    label: &str,
) -> Result<std::process::Output> {
    use anyhow::Context;
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn `{label}`"))?;
    let mut stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("Missing stdout pipe for `{label}`"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow::anyhow!("Missing stderr pipe for `{label}`"))?;

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child
            .try_wait()
            .with_context(|| format!("Failed waiting on `{label}`"))?
        {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_handle.join();
            let _ = err_handle.join();
            anyhow::bail!("{label} timed out after {}s", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

pub(crate) fn value_ident(
    module: &Module,
    val_id: ValueId,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> String {
    if let Some(existing) = names.get(&val_id) {
        return existing.clone();
    }
    let base = if let Some(ssa) = &module.values[val_id].ssa_name {
        sanitize_ident(ssa)
    } else {
        *counter += 1;
        format!("v_{counter}")
    };
    let mut ident = base.clone();
    while names.values().any(|existing| existing == &ident) {
        *counter += 1;
        ident = format!("{base}_{counter}");
    }
    names.insert(val_id, ident.clone());
    ident
}

pub(crate) fn tensor_len(module: &Module, val_id: ValueId) -> usize {
    module.values[val_id]
        .ty
        .as_tensor()
        .and_then(|t| t.num_elements())
        .unwrap_or(1)
        .max(1) as usize
}

pub(crate) fn tensor_shape_dims(t: &TensorType) -> Vec<usize> {
    t.shape
        .iter()
        .map(|d| match d {
            Dim::Static(n) if *n > 0 => *n as usize,
            _ => 1,
        })
        .collect()
}

pub(crate) fn compute_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * dims[d + 1].max(1);
    }
    strides
}

pub(crate) fn conv2d_params(op: &Operation) -> (usize, usize, isize, isize, usize, usize, usize) {
    let (sh, sw) = if let Some(arr) = op
        .attributes
        .get("window_strides")
        .and_then(|a| a.as_int_slice())
    {
        let h = arr.first().copied().unwrap_or(1).max(1) as usize;
        let w = arr.get(1).copied().unwrap_or(h as i64).max(1) as usize;
        (h, w)
    } else {
        let h = match op.attributes.get("stride_h") {
            Some(Attribute::Int(v)) => (*v).max(1) as usize,
            _ => 1,
        };
        let w = match op.attributes.get("stride_w") {
            Some(Attribute::Int(v)) => (*v).max(1) as usize,
            _ => h,
        };
        (h, w)
    };
    let (ph, pw) = if let Some(arr) = op.attributes.get("padding").and_then(|a| a.as_int_slice()) {
        if arr.len() >= 4 {
            (arr[0].max(0) as isize, arr[2].max(0) as isize)
        } else if arr.len() >= 2 {
            (arr[0].max(0) as isize, arr[1].max(0) as isize)
        } else if let Some(&v) = arr.first() {
            let p = v.max(0) as isize;
            (p, p)
        } else {
            (0, 0)
        }
    } else {
        let h = match op.attributes.get("pad_h") {
            Some(Attribute::Int(v)) => (*v).max(0) as isize,
            _ => 0,
        };
        let w = match op.attributes.get("pad_w") {
            Some(Attribute::Int(v)) => (*v).max(0) as isize,
            _ => h,
        };
        (h, w)
    };
    let (dh, dw) = if let Some(arr) = op
        .attributes
        .get("rhs_dilation")
        .and_then(|a| a.as_int_slice())
    {
        let h = arr.first().copied().unwrap_or(1).max(1) as usize;
        let w = arr.get(1).copied().unwrap_or(h as i64).max(1) as usize;
        (h, w)
    } else {
        let h = match op.attributes.get("dilation_h") {
            Some(Attribute::Int(v)) => (*v).max(1) as usize,
            _ => 1,
        };
        let w = match op.attributes.get("dilation_w") {
            Some(Attribute::Int(v)) => (*v).max(1) as usize,
            _ => h,
        };
        (h, w)
    };
    let groups = match op.attributes.get("feature_group_count") {
        Some(Attribute::Int(v)) => (*v).max(1) as usize,
        _ => 1,
    };
    (sh, sw, ph, pw, dh, dw, groups)
}

pub(crate) fn scatter_update_kind(module: &Module, op: &Operation) -> &'static str {
    let classify = |s: &str| -> Option<&'static str> {
        let lower = s.to_ascii_lowercase();
        if lower.contains("add") {
            Some("add")
        } else if lower.contains("maximum") || lower.contains("max") {
            Some("max")
        } else if lower.contains("minimum") || lower.contains("min") {
            Some("min")
        } else if lower.contains("multiply") || lower.contains("mul") {
            Some("mul")
        } else {
            None
        }
    };
    if let Some(s) = op
        .attributes
        .get("update_computation")
        .and_then(|a| a.as_str())
        && let Some(kind) = classify(s)
    {
        return kind;
    }
    for &reg_id in &op.regions {
        for &blk_id in &module.regions[reg_id].blocks {
            for &sub_id in &module.blocks[blk_id].ops {
                if let Some(kind) = classify(&module.ops[sub_id].name.name) {
                    return kind;
                }
            }
        }
    }
    "assign"
}

pub(crate) fn matmul_dims_ex(
    module: &Module,
    lhs: ValueId,
    rhs: ValueId,
    packed: bool,
) -> (usize, usize, usize) {
    let lhs_dims = module.values[lhs]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, 1]);
    let rhs_dims = module.values[rhs]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, 1]);
    let m = *lhs_dims.first().unwrap_or(&1);
    let k = *lhs_dims.get(1).unwrap_or(&1);
    let n = if packed {
        *rhs_dims.first().unwrap_or(&1)
    } else {
        *rhs_dims.get(1).unwrap_or(&1)
    };
    (m, k, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;

    #[test]
    fn test_codegen_liveness_dead_values_loop_ir_and_targets() {
        // 1. Dead/orphaned values after DCE should not inflate build_memory_plan
        let src = concat!(
            "module @dead_val_test {\n",
            "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %dead_c = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n",
            "    %dead_op = stablehlo.exponential %dead_c : tensor<4xf32>\n",
            "    %y = stablehlo.tanh %x : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = parse_mlir(src).expect("parse mlir");
        let fn_op = module.functions()[0];
        let reg_id = module.ops[fn_op].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        module.blocks[blk_id].ops.drain(0..2);
        let plan = build_memory_plan(&module);
        assert_eq!(plan.total_constant_bytes, 0);
        assert_eq!(plan.naive_activation_bytes, 32);

        // 2. OptimizeLoopIrPass fuses consecutive elementwise idx loops across Alloc stmts
        let chain_src = concat!(
            "module @loop_fuse_test {\n",
            "  func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %a = stablehlo.exponential %x : tensor<8xf32>\n",
            "    %b = stablehlo.tanh %a : tensor<8xf32>\n",
            "    %c = stablehlo.cosine %b : tensor<8xf32>\n",
            "    func.return %c : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let chain_mod = parse_mlir(chain_src).expect("parse chain_src");
        let mut loop_mod = lower_to_loop_ir(&chain_mod, &TargetConfig::default());
        let mut opt = OptimizeLoopIrPass::default();
        assert!(opt.run(&mut loop_mod) > 0);
        let for_count = loop_mod.kernels[0]
            .body
            .iter()
            .filter(|s| matches!(s, LoopStmt::For { .. }))
            .count();
        assert_eq!(for_count, 1);

        // 3. Reduce with reducer_op = "stablehlo.maximum" across eval, Rust, C99, WGSL
        let red_src = concat!(
            "module @reduce_max_test {\n",
            "  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2xf32> {\n",
            "    %init = stablehlo.constant dense<-100.0> : tensor<f32>\n",
            "    %r = stablehlo.reduce %x, %init\n",
            "      {dimensions = [1], reducer = \"stablehlo.maximum\"}\n",
            "      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>\n",
            "    func.return %r : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let red_mod = parse_mlir(red_src).expect("parse red_src");
        let out = evaluate_module(&red_mod, &[vec![1.0, 5.0, -3.0, 2.0]]).expect("eval red_mod");
        assert_eq!(out, vec![vec![5.0, 2.0]]);
        let r_code = emit_rust_module(&red_mod).expect("emit rust");
        assert!(r_code.contains("acc = acc.max("));
        let c_code = emit_c_module(&red_mod).expect("emit c");
        assert!(c_code.contains("fmaxf(acc,"));
        let w_code = emit_wgsl_module(&red_mod).expect("emit wgsl");
        assert!(w_code.contains("max(acc,"));

        // 4. WGSL fused_log_softmax and register-tiled GEMM tail cleanup
        let lsm_src = concat!(
            "module @wgsl_lsm {\n",
            "  func.func @forward(%x: tensor<2x3xf32>, %w: tensor<3x3xf32>) -> tensor<2x3xf32> {\n",
            "    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]\n",
            "      : (tensor<2x3xf32>, tensor<3x3xf32>) -> tensor<2x3xf32>\n",
            "    %y = stablehlo.composite %mm {name = \"castforge.fused_log_softmax\"}\n",
            "      : (tensor<2x3xf32>) -> tensor<2x3xf32>\n",
            "    func.return %y : tensor<2x3xf32>\n",
            "  }\n",
            "}\n",
        );
        let lsm_mod = parse_mlir(lsm_src).expect("parse lsm_src");
        let wgsl_lsm = emit_wgsl_module(&lsm_mod).expect("emit wgsl lsm");
        assert!(wgsl_lsm.contains("let lse: f32 = max_v + log(sum_exp);"));
        let reg_cfg = TargetConfig::default().with_register_tile(2, 2);
        let rust_tiled = emit_rust_module_with_config(&lsm_mod, &reg_cfg).expect("emit rust tiled");
        assert!(rust_tiled.contains("for n in 2..3"));
        let c_tiled = emit_c_module_with_config(&lsm_mod, &reg_cfg).expect("emit c tiled");
        assert!(c_tiled.contains("for (int n = 2; n < 3; ++n)"));

        // 5. Loop-IR to Rust and WGSL targets
        let loop_rust = emit_rust_from_loop_ir(&loop_mod).expect("emit loop rust");
        assert!(loop_rust.contains("pub fn forward("));
        let loop_wgsl = emit_wgsl_from_loop_ir(&loop_mod).expect("emit loop wgsl");
        assert!(loop_wgsl.contains("@compute @workgroup_size(64)"));

        // 6. WGSL composite math (Layernorm, Residual RMSNorm, FlashAttention)
        let comp_src = concat!(
            "module @wgsl_comp {\n",
            "  func.func @forward(%x: tensor<2x4xf32>, %r: tensor<2x4xf32>, %g: tensor<4xf32>, ",
            "%b: tensor<4xf32>) -> tensor<2x4xf32> {\n",
            "    %h = stablehlo.composite %x, %r, %g ",
            "{name = \"castforge.fused_residual_rmsnorm\"} ",
            ": (tensor<2x4xf32>, tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>\n",
            "    %ln = stablehlo.composite %h, %g, %b ",
            "{name = \"castforge.fused_layernorm\"} ",
            ": (tensor<2x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<2x4xf32>\n",
            "    %att = stablehlo.composite %ln, %ln, %ln ",
            "{name = \"castforge.fused_attention\", scale = 0.5 : f32, k_transposed = true} ",
            ": (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "    func.return %att : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let comp_mod = parse_mlir(comp_src).expect("parse comp_src");
        let wgsl_comp = emit_wgsl_module(&comp_mod).expect("emit wgsl comp");
        assert!(wgsl_comp.contains("+ input_1[r * 4u + c]"));
        assert!(wgsl_comp.contains("let mean = sum / f32(4u);"));
        assert!(wgsl_comp.contains("o_acc[d] / l_prev"));
    }

    #[test]
    fn test_phase2_memory_plan_nd_codegen_autodiff_and_quant_bounds() {
        use crate::passes::Pass;
        use crate::passes::distributed::AutodiffPass;
        use crate::passes::quantize::symmetric_int_quant_bounds;

        // 1. Sub-32-bit intermediate tensors allocate full f32 arena slots
        let cmp_src = concat!(
            "module @cmp_arena {\n",
            "  func.func @forward(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %pred = stablehlo.compare %x, %y {comparison_direction = \"GT\"} ",
            ": (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>\n",
            "    %out = stablehlo.select %pred, %x, %y ",
            ": (tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>\n",
            "    func.return %out : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let cmp_mod = parse_mlir(cmp_src).expect("parse cmp_src");
        let cmp_plan = build_memory_plan(&cmp_mod);
        assert!(cmp_plan.arena_f32_len() >= 8);

        // 2. 3D Transpose, multi-axis BroadcastInDim, and batched DotGeneral
        let nd_src = concat!(
            "module @nd_ops {\n",
            "  func.func @forward(%x: tensor<2x2x3xf32>, ",
            "%b: tensor<2x3xf32>) -> tensor<2x2x2xf32> {\n",
            "    %b3 = stablehlo.broadcast_in_dim %b {broadcast_dimensions = [0, 2]} ",
            ": (tensor<2x3xf32>) -> tensor<2x2x3xf32>\n",
            "    %s = stablehlo.add %x, %b3 : tensor<2x2x3xf32>\n",
            "    %t = stablehlo.transpose %s, dims = [0, 2, 1] ",
            ": (tensor<2x2x3xf32>) -> tensor<2x3x2xf32>\n",
            "    %mm = stablehlo.dot_general %s, %t, ",
            "batching_dims = [0] x [0], contracting_dims = [2] x [1] ",
            ": (tensor<2x2x3xf32>, tensor<2x3x2xf32>) -> tensor<2x2x2xf32>\n",
            "    func.return %mm : tensor<2x2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let nd_mod = parse_mlir(nd_src).expect("parse nd_src");
        let x_val: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let b_val: Vec<f32> = vec![1.0, 2.0, 3.0, 0.5, 1.5, 2.5];
        let eval_out = evaluate_module(&nd_mod, &[x_val, b_val]).expect("eval nd_mod");
        assert_eq!(eval_out[0].len(), 8);
        let rust_nd = emit_rust_module(&nd_mod).expect("emit rust nd");
        assert!(rust_nd.contains("for batch in 0..2"));
        let c_nd = emit_c_module(&nd_mod).expect("emit c nd");
        assert!(c_nd.contains("for (int batch = 0; batch < 2; ++batch)"));

        // 3. Autodiff inserts stablehlo.reduce for broadcast operands
        let ad_src = concat!(
            "module @ad_bcast {\n",
            "  func.func @forward(%x: tensor<2x4xf32>, ",
            "%bias: tensor<4xf32>) -> tensor<2x4xf32> {\n",
            "    %b = stablehlo.broadcast_in_dim %bias {broadcast_dimensions = [1]} ",
            ": (tensor<4xf32>) -> tensor<2x4xf32>\n",
            "    %y = stablehlo.add %x, %b : tensor<2x4xf32>\n",
            "    func.return %y : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut ad_mod = parse_mlir(ad_src).expect("parse ad_src");
        let res = AutodiffPass::default()
            .run(&mut ad_mod)
            .expect("run autodiff");
        assert!(res.changed);
        let printed_ad = crate::ir::print_mlir(&ad_mod);
        assert!(printed_ad.contains("stablehlo.reduce"));

        // 4. Symmetric integer quantization bounds
        assert_eq!(symmetric_int_quant_bounds(4), (4, -8.0, 7.0));
        assert_eq!(symmetric_int_quant_bounds(8), (8, -128.0, 127.0));

        // 5. Reserved keyword escaping and colliding SSA identifier deduplication
        assert_eq!(sanitize_ident("for"), "v_for");
        assert_eq!(sanitize_ident("arena"), "v_arena");
        let kw_src = concat!(
            "module @kw_ident {\n",
            "  func.func @forward(%for: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %a.1 = stablehlo.negate %for : tensor<4xf32>\n",
            "    %a_1 = stablehlo.exponential %a.1 : tensor<4xf32>\n",
            "    func.return %a_1 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let kw_mod = parse_mlir(kw_src).expect("parse kw_src");
        let kw_c = emit_c_module(&kw_mod).expect("emit kw_c");
        assert!(kw_c.contains("v_for"));
        assert!(kw_c.contains("a_1_"));
    }
}
