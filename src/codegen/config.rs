//! Code generation target configuration ([`CodegenTarget`], [`SimdIsa`], [`TargetConfig`]).

use super::*;
use crate::ir::{Attribute, Dim, Module, Operation, TensorType, ValueId};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::LazyLock;

/// Hardware device class for a declarative [`ArchProfileSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArchDeviceClass {
    /// CPU architecture supporting native C99 library compilation (`-t lib`).
    Cpu,
    /// GPU accelerator architecture targeting GPU kernel codegen (`-t cuda`, `-t hip`, etc.).
    Gpu,
}

impl ArchDeviceClass {
    /// Returns the canonical lowercase device class name (`"cpu"` or `"gpu"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }

    /// Returns `true` when the profile represents a CPU target.
    pub fn is_cpu(self) -> bool {
        self == Self::Cpu
    }

    /// Returns `true` when the profile represents a GPU target.
    pub fn is_gpu(self) -> bool {
        self == Self::Gpu
    }
}

/// Declarative hardware architecture profile entry from `config/targets.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchProfileSpec {
    pub arch: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub device_class: ArchDeviceClass,
    #[serde(default)]
    pub recommended_target: Option<String>,
    pub peak_gflops: f64,
    pub peak_bandwidth_gbps: f64,
    pub simd_isa: String,
    pub simd_lanes: usize,
    pub default_tile: usize,
    pub reg_tile: usize,
    pub unroll_factor: usize,
    #[serde(default)]
    pub default_target_triple: Option<String>,
    #[serde(default)]
    pub cc_flags: Vec<String>,
}

/// Codegen backend entry parsed from `config/targets.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetBackendInfo {
    pub target: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub output_kind: String,
    pub description: String,
}

/// Translator stage entry parsed from `config/targets.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslatorStageInfo {
    pub stage: String,
    pub signature: String,
    pub description: String,
}

/// Top-level catalog of targets, hardware profiles, and translator stages parsed from
/// `config/targets.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetCatalog {
    #[serde(default)]
    pub target: Vec<TargetBackendInfo>,
    #[serde(default)]
    pub arch_profile: Vec<ArchProfileSpec>,
    #[serde(default)]
    pub translator: Vec<TranslatorStageInfo>,
}

impl TargetCatalog {
    /// Looks up a hardware architecture profile by canonical name or alias (case-insensitive).
    pub fn find_arch_profile(&self, arch: &str) -> Option<&ArchProfileSpec> {
        let lower = arch.trim().to_ascii_lowercase();
        self.arch_profile.iter().find(|p| {
            p.arch.eq_ignore_ascii_case(&lower)
                || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(&lower))
        })
    }
}

/// Returns the compile-time embedded [`TargetCatalog`] parsed from `config/targets.toml`.
pub fn target_catalog() -> &'static TargetCatalog {
    static CATALOG: LazyLock<TargetCatalog> = LazyLock::new(|| {
        toml::from_str(include_str!("../../config/targets.toml"))
            .expect("config/targets.toml must be valid TOML matching TargetCatalog")
    });
    &CATALOG
}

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
            other => {
                let suggestions = crate::suggest::closest_matches(
                    other,
                    ["rust", "c", "wgsl", "cuda", "msl", "hip", "opencl"],
                    3,
                );
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                anyhow::bail!(
                    "Unknown codegen target `{other}` \
                     (expected: rust, c, wgsl, cuda, msl, hip, opencl).{hint}"
                );
            }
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

/// Generates executable source code for multiple `CodegenTarget`s, running
/// [`try_lower_to_loop_ir`] at most once and reusing the lowered [`LoopModule`] across GPU
/// targets (`Cuda`, `Hip`, `Msl`, `OpenCl`, and `Wgsl`).
pub fn generate_code_multi_with_config(
    module: &Module,
    targets: &[CodegenTarget],
    config: &TargetConfig,
) -> Result<Vec<(CodegenTarget, String)>> {
    let reg = BackendRegistry::with_builtin_backends();
    let names: Vec<&str> = targets.iter().map(CodegenTarget::as_str).collect();
    let emitted = reg.generate_multi(&names, module, config)?;
    Ok(targets
        .iter()
        .copied()
        .zip(emitted.into_iter().map(|(_, code)| code))
        .collect())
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
            crate::ir::parse_splat_f32_literal(raw_literal)
        }
        Attribute::Float(f) => Some(*f as f32),
        Attribute::Int(i) => Some(*i as f32),
        _ => None,
    }
}

pub(crate) fn module_has_native_non_f32_signature(module: &Module) -> bool {
    let is_native_non_f32 = |val: ValueId| {
        module.values[val].ty.as_tensor().is_some_and(|t| {
            !matches!(
                t.dtype,
                crate::ir::DType::F32 | crate::ir::DType::QuantUniform { .. }
            )
        })
    };
    for fn_id in module.functions() {
        let Some(&reg_id) = module.ops[fn_id].regions.first() else {
            continue;
        };
        let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        let blk = &module.blocks[blk_id];
        if blk.arguments.iter().copied().any(is_native_non_f32) {
            return true;
        }
        for &op_id in &blk.ops {
            let op = &module.ops[op_id];
            if op.operands.iter().copied().any(is_native_non_f32)
                || op.results.iter().copied().any(is_native_non_f32)
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn is_codegen_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "arena"
            | "arena_elems"
            | "workspace"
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
            | "gen"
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

#[inline]
pub(crate) fn write_finite_decimal<W: Write + ?Sized, F: zmij::Float>(
    out: &mut W,
    v: F,
) -> std::fmt::Result {
    let mut buf = zmij::Buffer::new();
    let s = buf.format_finite(v);
    out.write_str(s)?;
    if !s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        out.write_str(".0")?;
    }
    Ok(())
}

/// Writes an `f32` literal safely for C99 output (preserving small magnitudes, `-0.0`, `NAN`,
/// and `INFINITY`) directly into `out` without intermediate heap allocations.
#[inline]
pub fn write_c_f32<W: Write + ?Sized>(out: &mut W, v: f32) -> std::fmt::Result {
    if v.is_nan() {
        out.write_str("NAN")
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            out.write_str("(-INFINITY)")
        } else {
            out.write_str("INFINITY")
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            out.write_str("(-0.0f)")
        } else {
            out.write_str("0.0f")
        }
    } else {
        write_finite_decimal(out, v)?;
        out.write_str("f")
    }
}

/// Formats an `f32` literal safely for C99 output (preserving small magnitudes, `NAN`, and
/// `INFINITY`).
pub fn format_c_f32(v: f32) -> String {
    let mut out = String::with_capacity(16);
    let _ = write_c_f32(&mut out, v);
    out
}

/// Writes an `f32` literal safely for Rust output (`f32::NAN`, `f32::INFINITY`,
/// `f32::NEG_INFINITY`, or `<decimal>_f32`) directly into `out` without intermediate heap
/// allocations.
#[inline]
pub fn write_rust_f32<W: Write + ?Sized>(out: &mut W, v: f32) -> std::fmt::Result {
    if v.is_nan() {
        out.write_str("f32::NAN")
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            out.write_str("f32::NEG_INFINITY")
        } else {
            out.write_str("f32::INFINITY")
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            out.write_str("-0.0_f32")
        } else {
            out.write_str("0.0_f32")
        }
    } else {
        write_finite_decimal(out, v)?;
        out.write_str("_f32")
    }
}

/// Formats an `f32` literal safely for Rust output (`f32::NAN`, `f32::INFINITY`,
/// `f32::NEG_INFINITY`, or `<decimal>_f32`).
pub fn format_rust_f32(v: f32) -> String {
    let mut out = String::with_capacity(20);
    let _ = write_rust_f32(&mut out, v);
    out
}

/// Writes an `f32` literal safely for WGSL output directly into `out` without intermediate heap
/// allocations.
#[inline]
pub fn write_wgsl_f32<W: Write + ?Sized>(out: &mut W, v: f32) -> std::fmt::Result {
    if v.is_nan() {
        out.write_str("0.0")
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            out.write_str("-3.4028235e38")
        } else {
            out.write_str("3.4028235e38")
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            out.write_str("-0.0")
        } else {
            out.write_str("0.0")
        }
    } else {
        write_finite_decimal(out, v)
    }
}

/// Formats an `f32` literal safely for WGSL output.
pub fn format_wgsl_f32(v: f32) -> String {
    let mut out = String::with_capacity(16);
    let _ = write_wgsl_f32(&mut out, v);
    out
}

const HEX_PAIRS_U16: [u16; 256] = {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = u16::from_ne_bytes([DIGITS[i >> 4], DIGITS[i & 0x0f]]);
        i += 1;
    }
    table
};

/// Precomputed `p<exp>f` suffixes for IEEE-754 biased exponents `1..=254` (`exp = exp_bits - 127`).
const EXP_SUFFIX: [([u8; 8], u8); 256] = {
    let mut table = [([0u8; 8], 0u8); 256];
    let mut i = 1usize;
    while i < 255 {
        let exp = (i as i32) - 127;
        let mut buf = [0u8; 8];
        let mut pos = 0usize;
        buf[pos] = b'p';
        pos += 1;
        let mag = if exp < 0 {
            buf[pos] = b'-';
            pos += 1;
            (-exp) as u32
        } else {
            exp as u32
        };
        if mag >= 100 {
            buf[pos] = b'0' + (mag / 100) as u8;
            buf[pos + 1] = b'0' + ((mag / 10) % 10) as u8;
            buf[pos + 2] = b'0' + (mag % 10) as u8;
            pos += 3;
        } else if mag >= 10 {
            buf[pos] = b'0' + (mag / 10) as u8;
            buf[pos + 1] = b'0' + (mag % 10) as u8;
            pos += 2;
        } else {
            buf[pos] = b'0' + mag as u8;
            pos += 1;
        }
        buf[pos] = b'f';
        pos += 1;
        table[i] = (buf, pos as u8);
        i += 1;
    }
    table
};

#[inline]
unsafe fn write_hex_f32_ptr(mut dst: *mut u8, v: f32, wgsl_semantics: bool) -> *mut u8 {
    let bits = v.to_bits();
    let sign = (bits >> 31) as usize;
    let exp_bits = ((bits >> 23) & 0xff) as usize;
    let mant = bits & 0x007f_ffff;

    if exp_bits != 0 && exp_bits != 0xff {
        // SAFETY: Caller reserves at least 26 bytes of spare capacity at `dst`, and every
        // byte written below is valid ASCII.
        unsafe {
            *dst = b'-';
            dst = dst.add(sign);
            *dst = b'0';
            *dst.add(1) = b'x';
            *dst.add(2) = b'1';
            dst = dst.add(3);
            if mant != 0 {
                *dst = b'.';
                let frac = mant << 1;
                std::ptr::write_unaligned(
                    dst.add(1).cast::<u16>(),
                    HEX_PAIRS_U16[((frac >> 16) & 0xff) as usize],
                );
                std::ptr::write_unaligned(
                    dst.add(3).cast::<u16>(),
                    HEX_PAIRS_U16[((frac >> 8) & 0xff) as usize],
                );
                std::ptr::write_unaligned(
                    dst.add(5).cast::<u16>(),
                    HEX_PAIRS_U16[(frac & 0xff) as usize],
                );
                dst = dst.add(7 - (frac.trailing_zeros() as usize >> 2));
            }
            let (exp_bytes, exp_len) = EXP_SUFFIX[exp_bits];
            std::ptr::copy_nonoverlapping(exp_bytes.as_ptr(), dst, 8);
            return dst.add(exp_len as usize);
        }
    }

    let mut slot = [0u8; 24];
    let n = write_hex_f32_special_into_slot(&mut slot, sign, exp_bits, mant, wgsl_semantics);
    // SAFETY: Caller reserves at least 26 bytes at `dst`, and `n <= 24`.
    unsafe {
        std::ptr::copy_nonoverlapping(slot.as_ptr(), dst, n);
        dst.add(n)
    }
}

#[cold]
#[inline(never)]
fn write_hex_f32_special_into_slot(
    slot: &mut [u8; 24],
    sign: usize,
    exp_bits: usize,
    mant: u32,
    wgsl_semantics: bool,
) -> usize {
    if exp_bits == 0 {
        if mant == 0 {
            let lit: &[u8] = match (wgsl_semantics, sign != 0) {
                (true, true) => b"-0.0",
                (true, false) => b"0.0",
                (false, true) => b"(-0.0f)",
                (false, false) => b"0.0f",
            };
            slot[..lit.len()].copy_from_slice(lit);
            lit.len()
        } else {
            slot[0] = b'-';
            let mut p = sign;
            slot[p] = b'0';
            slot[p + 1] = b'x';
            slot[p + 2] = b'0';
            slot[p + 3] = b'.';
            let frac = mant << 1;
            let p0 = HEX_PAIRS_U16[((frac >> 16) & 0xff) as usize].to_ne_bytes();
            let p1 = HEX_PAIRS_U16[((frac >> 8) & 0xff) as usize].to_ne_bytes();
            let p2 = HEX_PAIRS_U16[(frac & 0xff) as usize].to_ne_bytes();
            slot[p + 4] = p0[0];
            slot[p + 5] = p0[1];
            slot[p + 6] = p1[0];
            slot[p + 7] = p1[1];
            slot[p + 8] = p2[0];
            slot[p + 9] = p2[1];
            p += 10 - (frac.trailing_zeros() as usize >> 2);
            slot[p..p + 6].copy_from_slice(b"p-126f");
            p + 6
        }
    } else if mant != 0 {
        let lit: &[u8] = if wgsl_semantics { b"0.0" } else { b"NAN" };
        slot[..lit.len()].copy_from_slice(lit);
        lit.len()
    } else {
        let lit: &[u8] = match (wgsl_semantics, sign != 0) {
            (true, true) => b"-3.4028235e38",
            (true, false) => b"3.4028235e38",
            (false, true) => b"(-INFINITY)",
            (false, false) => b"INFINITY",
        };
        slot[..lit.len()].copy_from_slice(lit);
        lit.len()
    }
}

fn write_hex_f32_array_inner(out: &mut String, vals: &[f32], wgsl_semantics: bool) {
    let Some((&first, rest)) = vals.split_first() else {
        return;
    };
    // Maximum bytes per element: 1 byte separator `,` + 17 bytes literal (`-0x0.fffffep-126f`),
    // plus 10 bytes slack for the unconditional 8-byte exponent store.
    let needed = vals.len().saturating_mul(18).saturating_add(10);
    // SAFETY: Every byte written into `vec` is valid ASCII (`0-9`, `a-f`, `x`, `p`, `.`, `-`,
    // `,`, `(`, `)`, `N`, `A`, `I`, `F`, `T`, `Y`, `e`), preserving UTF-8 invariants.
    unsafe {
        let vec = out.as_mut_vec();
        vec.reserve(needed);
        let start = vec.len();
        let base = vec.as_mut_ptr().add(start);
        let mut dst = write_hex_f32_ptr(base, first, wgsl_semantics);
        for &v in rest {
            *dst = b',';
            dst = write_hex_f32_ptr(dst.add(1), v, wgsl_semantics);
        }
        let written = dst.offset_from(base) as usize;
        vec.set_len(start + written);
    }
}

/// Writes a comma-separated dense `f32` array as bit-exact C99 hexadecimal float literals
/// (`0x1.<hex>p<exp>f`), matching [`write_c_f32`] semantics for `0.0`, `-0.0`, `NAN`, and
/// `INFINITY`.
pub fn write_c_f32_hex_array(out: &mut String, vals: &[f32]) {
    write_hex_f32_array_inner(out, vals, false);
}

/// Writes a comma-separated dense `f32` array as bit-exact WGSL hexadecimal float literals
/// (`0x1.<hex>p<exp>f`), matching [`write_wgsl_f32`] semantics for `0.0`, `-0.0`, `NAN`, and
/// `INFINITY`.
pub fn write_wgsl_f32_hex_array(out: &mut String, vals: &[f32]) {
    write_hex_f32_array_inner(out, vals, true);
}

/// Writes a comma-separated dense `f32` array as bit-exact `0xXXXXXXXX` `u32` hex literals for
/// safe `f32::from_bits` Rust initialization.
pub fn write_rust_f32_bits_array(out: &mut String, vals: &[f32]) {
    let Some((&first, rest)) = vals.split_first() else {
        return;
    };
    let exact_bytes = 10usize.saturating_add(rest.len().saturating_mul(11));
    // SAFETY: Every byte written into `vec` is ASCII (`0-9`, `a-f`, `x`, `,`), and `reserve`
    // guarantees at least `exact_bytes` of spare capacity.
    unsafe {
        let vec = out.as_mut_vec();
        vec.reserve(exact_bytes);
        let start = vec.len();
        let mut dst = vec.as_mut_ptr().add(start);
        let fb = first.to_bits();
        *dst = b'0';
        *dst.add(1) = b'x';
        std::ptr::write_unaligned(dst.add(2).cast::<u16>(), HEX_PAIRS_U16[(fb >> 24) as usize]);
        std::ptr::write_unaligned(
            dst.add(4).cast::<u16>(),
            HEX_PAIRS_U16[((fb >> 16) & 0xff) as usize],
        );
        std::ptr::write_unaligned(
            dst.add(6).cast::<u16>(),
            HEX_PAIRS_U16[((fb >> 8) & 0xff) as usize],
        );
        std::ptr::write_unaligned(
            dst.add(8).cast::<u16>(),
            HEX_PAIRS_U16[(fb & 0xff) as usize],
        );
        dst = dst.add(10);

        for &v in rest {
            let bits = v.to_bits();
            *dst = b',';
            *dst.add(1) = b'0';
            *dst.add(2) = b'x';
            std::ptr::write_unaligned(
                dst.add(3).cast::<u16>(),
                HEX_PAIRS_U16[(bits >> 24) as usize],
            );
            std::ptr::write_unaligned(
                dst.add(5).cast::<u16>(),
                HEX_PAIRS_U16[((bits >> 16) & 0xff) as usize],
            );
            std::ptr::write_unaligned(
                dst.add(7).cast::<u16>(),
                HEX_PAIRS_U16[((bits >> 8) & 0xff) as usize],
            );
            std::ptr::write_unaligned(
                dst.add(9).cast::<u16>(),
                HEX_PAIRS_U16[(bits & 0xff) as usize],
            );
            dst = dst.add(11);
        }
        vec.set_len(start + exact_bytes);
    }
}

pub(crate) fn estimate_module_output_capacity(module: &Module) -> usize {
    const MAX_OUTPUT_CAPACITY_ESTIMATE: usize = 256 * 1024 * 1024;
    let mut inline_const_elems = 0usize;
    for op in module.ops.values() {
        if op.name.dialect != "stablehlo" || op.name.name != "constant" {
            continue;
        }
        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let len = tensor_len(module, res_val);
        if len > MAX_INLINE_CONST_ELEMS {
            continue;
        }
        if let Some(attr) = op.attributes.get("value") {
            if splat_f32_attr(attr).is_some() {
                continue;
            }
            if let Attribute::TensorRef { key, .. } = attr
                && matches!(
                    module.tensor_store.get(key).map(|e| &e.backing),
                    Some(crate::ir::TensorBacking::SplatF32(_))
                )
            {
                continue;
            }
        }
        inline_const_elems = inline_const_elems.saturating_add(len);
    }
    inline_const_elems
        .saturating_mul(18)
        .saturating_add(module.ops.len().saturating_mul(256))
        .saturating_add(4096)
        .min(MAX_OUTPUT_CAPACITY_ESTIMATE)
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

fn check_value_static_shape(module: &Module, val_id: ValueId, backend: &str) -> Result<()> {
    let Some(ty) = module.values[val_id].ty.as_tensor() else {
        return Ok(());
    };
    let val_label = module.values[val_id]
        .ssa_name
        .as_deref()
        .unwrap_or("<unnamed>");
    if ty
        .shape
        .iter()
        .any(|d| matches!(d, Dim::Dynamic | Dim::Symbolic(_)))
    {
        anyhow::bail!(
            "{backend} codegen requires static tensor shapes, but value `{val_label}` has \
             non-static shape `{ty}`; run `specialize-shapes` first to bind dynamic or symbolic \
             dimensions"
        );
    }
    if ty.num_elements().is_none() {
        anyhow::bail!(
            "{backend} codegen: value `{val_label}` has invalid or overflowing static shape `{ty}`"
        );
    }
    Ok(())
}

fn check_region_static_shapes(
    module: &Module,
    reg_id: crate::ir::RegionId,
    backend: &str,
) -> Result<()> {
    for &blk_id in &module.regions[reg_id].blocks {
        let block = &module.blocks[blk_id];
        for &arg_id in &block.arguments {
            check_value_static_shape(module, arg_id, backend)?;
        }
        for &op_id in &block.ops {
            let op = &module.ops[op_id];
            for &operand_id in &op.operands {
                check_value_static_shape(module, operand_id, backend)?;
            }
            for &result_id in &op.results {
                check_value_static_shape(module, result_id, backend)?;
            }
            for &child_reg in &op.regions {
                check_region_static_shapes(module, child_reg, backend)?;
            }
        }
    }
    Ok(())
}

/// Verifies that every tensor value in all functions of `module` has concrete static dimensions.
///
/// Static-buffer codegen backends (C99, Rust, WGSL, Loop IR / GPU, C header) allocate buffers
/// using static element counts and must reject `Dim::Dynamic` / `Dim::Symbolic` unless the user
/// specializes shapes first via `specialize-shapes`.
pub(crate) fn ensure_static_tensor_shapes(module: &Module, backend: &str) -> Result<()> {
    for fn_op_id in module.functions() {
        let fn_op = &module.ops[fn_op_id];
        for &reg_id in &fn_op.regions {
            check_region_static_shapes(module, reg_id, backend)?;
        }
    }
    Ok(())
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
        assert!(w_code.contains("max("));
        assert!(w_code.contains("@compute @workgroup_size("));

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
        assert!(wgsl_lsm.contains("@compute @workgroup_size("));
        assert!(wgsl_lsm.contains("log("));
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
        assert!(wgsl_comp.contains("@compute @workgroup_size("));
        assert!(wgsl_comp.contains("1.0 / sqrt("));
        assert!(!wgsl_comp.contains("attn_scores"));
        assert!(wgsl_comp.contains("attn_stile"));
        assert!(wgsl_comp.contains("(kj * 4u) + dv"));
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
        assert_eq!(sanitize_ident("gen"), "v_gen");
        assert_eq!(sanitize_ident("arena"), "v_arena");
        assert_eq!(sanitize_ident("arena_elems"), "v_arena_elems");
        assert_eq!(sanitize_ident("workspace"), "v_workspace");
        let kw_src = concat!(
            "module @kw_ident {\n",
            "  func.func @forward(%for: tensor<4xf32>, %gen: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %a.1 = stablehlo.negate %for : tensor<4xf32>\n",
            "    %a_1 = stablehlo.add %a.1, %gen : tensor<4xf32>\n",
            "    func.return %a_1 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let kw_mod = parse_mlir(kw_src).expect("parse kw_src");
        let kw_c = emit_c_module(&kw_mod).expect("emit kw_c");
        assert!(kw_c.contains("v_for"));
        assert!(kw_c.contains("v_gen"));
        assert!(kw_c.contains("a_1_"));
        let kw_rust = emit_rust_module(&kw_mod).expect("emit kw_rust");
        assert!(kw_rust.contains("v_for"));
        assert!(kw_rust.contains("v_gen"));
    }
}
