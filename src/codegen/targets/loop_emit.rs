//! Shared Multi-Target LoopIR Statement & Expression Emitter (`loop_emit`).
//!
//! Renders typed [`IndexExpr`], [`LoopExpr`], [`LoopCond`], and [`LoopStmt`] nodes across C99,
//! CUDA, HIP, MSL, OpenCL, Rust, and WebGPU WGSL without intermediate C-string regex translation,
//! supporting native multi-dtype storage and compute (`f32`, `f64`, `f16`, `bf16`, `i8..i64`,
//! `u8..u64`, and `bool`).

use crate::codegen::targets::wgsl::WgslStorageType;
use crate::codegen::{
    DEFAULT_DENSE_CONST_FAST_THRESHOLD, STACK_ARENA_MAX_ELEMS, sanitize_comment, write_c_f32,
    write_c_f32_hex_array, write_rust_f32, write_rust_f32_bits_array, write_wgsl_f32,
    write_wgsl_f32_hex_array,
};
use crate::ir::tensor_store::{f32_to_bf16_bits, f32_to_f16_bits};
use crate::ir::{
    BinaryLoopOp, ConstFillValues, IndexExpr, LoopCond, LoopDType, LoopExpr, LoopModule, LoopStmt,
    UnaryLoopOp,
};
use anyhow::Result;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Target dialect for rendering typed LoopIR nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopDialect {
    C99,
    Cuda,
    Hip,
    Msl,
    OpenCl,
    Rust,
    Wgsl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComputeMode {
    F32,
    F64,
    Int(LoopDType),
}

/// Returns the target scalar element type name for `dt` in `dialect`.
pub fn target_type_name(dt: LoopDType, dialect: LoopDialect) -> &'static str {
    match dialect {
        LoopDialect::C99 | LoopDialect::Cuda | LoopDialect::Hip => match dt {
            LoopDType::F32 => "float",
            LoopDType::F64 => "double",
            LoopDType::F16 | LoopDType::BF16 => "uint16_t",
            LoopDType::I8 => "int8_t",
            LoopDType::I16 => "int16_t",
            LoopDType::I32 => "int32_t",
            LoopDType::I64 => "int64_t",
            LoopDType::U8 => "uint8_t",
            LoopDType::U16 => "uint16_t",
            LoopDType::U32 => "uint32_t",
            LoopDType::U64 => "uint64_t",
            LoopDType::Bool => "bool",
        },
        LoopDialect::Rust => match dt {
            LoopDType::F32 => "f32",
            LoopDType::F64 => "f64",
            LoopDType::F16 | LoopDType::BF16 => "u16",
            LoopDType::I8 => "i8",
            LoopDType::I16 => "i16",
            LoopDType::I32 => "i32",
            LoopDType::I64 => "i64",
            LoopDType::U8 => "u8",
            LoopDType::U16 => "u16",
            LoopDType::U32 => "u32",
            LoopDType::U64 => "u64",
            LoopDType::Bool => "bool",
        },
        LoopDialect::Msl => match dt {
            LoopDType::F32 | LoopDType::F64 => "float",
            LoopDType::F16 => "half",
            LoopDType::BF16 | LoopDType::U16 => "ushort",
            LoopDType::I8 => "char",
            LoopDType::I16 => "short",
            LoopDType::I32 => "int",
            LoopDType::I64 => "long",
            LoopDType::U8 => "uchar",
            LoopDType::U32 => "uint",
            LoopDType::U64 => "ulong",
            LoopDType::Bool => "bool",
        },
        LoopDialect::OpenCl => match dt {
            LoopDType::F32 => "float",
            LoopDType::F64 => "double",
            LoopDType::F16 | LoopDType::BF16 | LoopDType::U16 => "ushort",
            LoopDType::I8 => "char",
            LoopDType::I16 => "short",
            LoopDType::I32 => "int",
            LoopDType::I64 => "long",
            LoopDType::U8 | LoopDType::Bool => "uchar",
            LoopDType::U32 => "uint",
            LoopDType::U64 => "ulong",
        },
        LoopDialect::Wgsl => match dt {
            LoopDType::F32 | LoopDType::F64 | LoopDType::F16 | LoopDType::BF16 => "f32",
            LoopDType::I8 | LoopDType::I16 | LoopDType::I32 | LoopDType::I64 => "i32",
            LoopDType::U8 | LoopDType::U16 | LoopDType::U32 | LoopDType::U64 | LoopDType::Bool => {
                "u32"
            }
        },
    }
}

/// Returns a zero-initialization literal for `dt` in `dialect`.
pub fn target_zero_lit(dt: LoopDType, dialect: LoopDialect) -> &'static str {
    match dialect {
        LoopDialect::Rust => match dt {
            LoopDType::F32 => "0.0_f32",
            LoopDType::F64 => "0.0_f64",
            LoopDType::F16 | LoopDType::BF16 | LoopDType::U16 => "0_u16",
            LoopDType::I8 => "0_i8",
            LoopDType::I16 => "0_i16",
            LoopDType::I32 => "0_i32",
            LoopDType::I64 => "0_i64",
            LoopDType::U8 => "0_u8",
            LoopDType::U32 => "0_u32",
            LoopDType::U64 => "0_u64",
            LoopDType::Bool => "false",
        },
        LoopDialect::Wgsl => {
            if dt.is_float() {
                "0.0"
            } else if dt.is_signed_int() {
                "0i"
            } else {
                "0u"
            }
        }
        _ => "0",
    }
}

/// Emits strict-aliasing-safe IEEE `f16`/`bf16` conversion helpers when required by the kernel.
pub fn emit_half_conversion_helpers(
    out: &mut String,
    dialect: LoopDialect,
    need_f16: bool,
    need_bf16: bool,
) -> Result<()> {
    if !need_f16 && !need_bf16 {
        return Ok(());
    }
    match dialect {
        LoopDialect::Rust => {
            if need_f16 {
                writeln!(
                    out,
                    "fn cf_f16_to_f32(h: u16) -> f32 {{\n\
                     \x20   let sign = ((h >> 15) as u32) << 31;\n\
                     \x20   let exp = ((h >> 10) & 0x1f) as u32;\n\
                     \x20   let mant = (h & 0x03ff) as u32;\n\
                     \x20   let f32_bits = if exp == 0 {{\n\
                     \x20       if mant == 0 {{\n\
                     \x20           sign\n\
                     \x20       }} else {{\n\
                     \x20           let mut m = mant;\n\
                     \x20           let mut e = 127 - 14;\n\
                     \x20           while (m & 0x0400) == 0 {{\n\
                     \x20               m <<= 1;\n\
                     \x20               e -= 1;\n\
                     \x20           }}\n\
                     \x20           sign | (e << 23) | ((m & 0x03ff) << 13)\n\
                     \x20       }}\n\
                     \x20   }} else if exp == 0x1f {{\n\
                     \x20       sign | 0x7f80_0000 | (mant << 13)\n\
                     \x20   }} else {{\n\
                     \x20       sign | ((exp + 127 - 15) << 23) | (mant << 13)\n\
                     \x20   }};\n\
                     \x20   f32::from_bits(f32_bits)\n\
                     }}\n\
                     fn cf_f32_to_f16(val: f32) -> u16 {{\n\
                     \x20   let bits = val.to_bits();\n\
                     \x20   let sign = ((bits >> 16) & 0x8000) as u16;\n\
                     \x20   let exp = ((bits >> 23) & 0xff) as i32;\n\
                     \x20   let mant = bits & 0x007f_ffff;\n\
                     \x20   if exp == 255 {{\n\
                     \x20       return sign | 0x7c00 | if mant != 0 {{ 0x0200 }} else {{ 0 }};\n\
                     \x20   }}\n\
                     \x20   let new_exp = exp - 127 + 15;\n\
                     \x20   if new_exp >= 31 {{\n\
                     \x20       sign | 0x7c00\n\
                     \x20   }} else if new_exp <= 0 {{\n\
                     \x20       sign\n\
                     \x20   }} else {{\n\
                     \x20       sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)\n\
                     \x20   }}\n\
                     }}\n"
                )?;
            }
            if need_bf16 {
                writeln!(
                    out,
                    "fn cf_bf16_to_f32(b: u16) -> f32 {{ f32::from_bits((b as u32) << 16) }}\n\
                     fn cf_f32_to_bf16(val: f32) -> u16 {{ (val.to_bits() >> 16) as u16 }}\n"
                )?;
            }
        }
        LoopDialect::C99 | LoopDialect::Cuda | LoopDialect::Hip => {
            let qual = if matches!(dialect, LoopDialect::C99) {
                "static inline"
            } else {
                "__device__ static inline"
            };
            if need_f16 {
                writeln!(
                    out,
                    "{qual} float cf_f16_to_f32(uint16_t h) {{\n\
                     \x20   uint32_t sign = ((uint32_t)(h >> 15)) << 31;\n\
                     \x20   uint32_t exp = (uint32_t)((h >> 10) & 0x1fu);\n\
                     \x20   uint32_t mant = (uint32_t)(h & 0x03ffu);\n\
                     \x20   uint32_t f32_bits;\n\
                     \x20   if (exp == 0u) {{\n\
                     \x20       if (mant == 0u) {{\n\
                     \x20           f32_bits = sign;\n\
                     \x20       }} else {{\n\
                     \x20           uint32_t m = mant;\n\
                     \x20           uint32_t e = 127u - 14u;\n\
                     \x20           while ((m & 0x0400u) == 0u) {{ m <<= 1; e -= 1u; }}\n\
                     \x20           m &= 0x03ffu;\n\
                     \x20           f32_bits = sign | (e << 23) | (m << 13);\n\
                     \x20       }}\n\
                     \x20   }} else if (exp == 0x1fu) {{\n\
                     \x20       f32_bits = sign | 0x7f800000u | (mant << 13);\n\
                     \x20   }} else {{\n\
                     \x20       f32_bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);\n\
                     \x20   }}\n\
                     \x20   float out = 0.0f;\n\
                     \x20   memcpy(&out, &f32_bits, sizeof(out));\n\
                     \x20   return out;\n\
                     }}\n\
                     {qual} uint16_t cf_f32_to_f16(float x) {{\n\
                     \x20   uint32_t bits = 0u;\n\
                     \x20   memcpy(&bits, &x, sizeof(bits));\n\
                     \x20   uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);\n\
                     \x20   int32_t exp = (int32_t)((bits >> 23) & 0xffu);\n\
                     \x20   uint32_t mant = bits & 0x007fffffu;\n\
                     \x20   if (exp == 255) {{\n\
                     \x20       return (uint16_t)(sign | 0x7c00u | (mant != 0u ? 0x0200u : 0u));\n\
                     \x20   }}\n\
                     \x20   int32_t new_exp = exp - 127 + 15;\n\
                     \x20   if (new_exp >= 31) {{ return (uint16_t)(sign | 0x7c00u); }}\n\
                     \x20   if (new_exp <= 0) {{ return sign; }}\n\
                     \x20   return (uint16_t)(sign | (((uint16_t)new_exp) << 10) | \
                     ((uint16_t)(mant >> 13)));\n\
                     }}\n"
                )?;
            }
            if need_bf16 {
                writeln!(
                    out,
                    "{qual} float cf_bf16_to_f32(uint16_t b) {{\n\
                     \x20   uint32_t f32_bits = ((uint32_t)b) << 16;\n\
                     \x20   float out = 0.0f;\n\
                     \x20   memcpy(&out, &f32_bits, sizeof(out));\n\
                     \x20   return out;\n\
                     }}\n\
                     {qual} uint16_t cf_f32_to_bf16(float x) {{\n\
                     \x20   uint32_t bits = 0u;\n\
                     \x20   memcpy(&bits, &x, sizeof(bits));\n\
                     \x20   return (uint16_t)(bits >> 16);\n\
                     }}\n"
                )?;
            }
        }
        LoopDialect::Msl | LoopDialect::OpenCl => {
            let qual = if matches!(dialect, LoopDialect::Msl) {
                "inline"
            } else {
                "static inline"
            };
            let cast_f = if matches!(dialect, LoopDialect::Msl) {
                "as_type<float>"
            } else {
                "as_float"
            };
            let cast_u = if matches!(dialect, LoopDialect::Msl) {
                "as_type<uint>"
            } else {
                "as_uint"
            };
            if need_f16 && matches!(dialect, LoopDialect::OpenCl) {
                writeln!(
                    out,
                    "{qual} float cf_f16_to_f32(ushort h) {{\n\
                     \x20   uint sign = ((uint)(h >> 15)) << 31;\n\
                     \x20   uint exp = (uint)((h >> 10) & 0x1fu);\n\
                     \x20   uint mant = (uint)(h & 0x03ffu);\n\
                     \x20   uint f32_bits = (exp == 0u)\n\
                     \x20       ? (mant == 0u ? sign : (sign | (113u << 23) | (mant << 13)))\n\
                     \x20       : (exp == 0x1fu ? (sign | 0x7f800000u | (mant << 13))\n\
                     \x20           : (sign | ((exp + 112u) << 23) | (mant << 13)));\n\
                     \x20   return {cast_f}(f32_bits);\n\
                     }}\n\
                     {qual} ushort cf_f32_to_f16(float x) {{\n\
                     \x20   uint bits = {cast_u}(x);\n\
                     \x20   ushort sign = (ushort)((bits >> 16) & 0x8000u);\n\
                     \x20   int exp = (int)((bits >> 23) & 0xffu);\n\
                     \x20   uint mant = bits & 0x007fffffu;\n\
                     \x20   if (exp == 255) return (ushort)(sign | 0x7c00u);\n\
                     \x20   int ne = exp - 127 + 15;\n\
                     \x20   if (ne >= 31) return (ushort)(sign | 0x7c00u);\n\
                     \x20   if (ne <= 0) return sign;\n\
                     \x20   return (ushort)(sign | ((ushort)ne << 10) | ((ushort)(mant >> 13)));\n\
                     }}\n"
                )?;
            }
            if need_bf16 {
                writeln!(
                    out,
                    "{qual} float cf_bf16_to_f32(ushort b) {{ \
                     return {cast_f}(((uint)b) << 16); }}\n\
                     {qual} ushort cf_f32_to_bf16(float x) {{ \
                     return (ushort)({cast_u}(x) >> 16); }}\n"
                )?;
            }
        }
        LoopDialect::Wgsl => {}
    }
    Ok(())
}

fn expr_uses_round_nearest_even(expr: &LoopExpr) -> bool {
    match expr {
        LoopExpr::Unary { op, arg } => {
            *op == UnaryLoopOp::RoundNearestEven || expr_uses_round_nearest_even(arg)
        }
        LoopExpr::IsNan(arg) | LoopExpr::DequantI8 { val: arg, .. } => {
            expr_uses_round_nearest_even(arg)
        }
        LoopExpr::Binary { lhs, rhs, .. } | LoopExpr::Compare { lhs, rhs, .. } => {
            expr_uses_round_nearest_even(lhs) || expr_uses_round_nearest_even(rhs)
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => {
            expr_uses_round_nearest_even(cond)
                || expr_uses_round_nearest_even(on_true)
                || expr_uses_round_nearest_even(on_false)
        }
        LoopExpr::ConstF32(_)
        | LoopExpr::Var(_)
        | LoopExpr::IndexAsF32(_)
        | LoopExpr::Load { .. } => false,
    }
}

fn cond_uses_round_nearest_even(cond: &LoopCond) -> bool {
    match cond {
        LoopCond::InBounds { .. } => false,
        LoopCond::And(a, b) => cond_uses_round_nearest_even(a) || cond_uses_round_nearest_even(b),
        LoopCond::NonZero(e) => expr_uses_round_nearest_even(e),
    }
}

fn stmts_use_round_nearest_even(stmts: &[LoopStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LoopStmt::LetScalar { init: expr, .. }
        | LoopStmt::SetScalar { expr, .. }
        | LoopStmt::Assign { expr, .. } => expr_uses_round_nearest_even(expr),
        LoopStmt::For { body, .. } => stmts_use_round_nearest_even(body),
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            cond_uses_round_nearest_even(cond)
                || stmts_use_round_nearest_even(then_body)
                || stmts_use_round_nearest_even(else_body)
        }
        LoopStmt::TiledGemm(g) => g.lhs_prologue == Some(UnaryLoopOp::RoundNearestEven),
        LoopStmt::Comment(_)
        | LoopStmt::Alloc { .. }
        | LoopStmt::ConstFill { .. }
        | LoopStmt::Call { .. } => false,
    })
}

/// Emits the deterministic `cf_round_ties_even_f32` helper (independent of host `fegetround()`
/// state) for C-family dialects. When `wrap_ternary` is `true`, wraps the nested ternary onto a
/// continuation line.
pub(super) fn emit_round_ties_even_f32_helper(
    out: &mut String,
    dialect: LoopDialect,
    wrap_ternary: bool,
) -> Result<()> {
    let qual = match dialect {
        LoopDialect::C99 | LoopDialect::OpenCl => "static inline",
        LoopDialect::Cuda | LoopDialect::Hip => "__device__ static inline",
        LoopDialect::Msl => "inline",
        LoopDialect::Rust | LoopDialect::Wgsl => return Ok(()),
    };
    let (abs_f, floor_f, cs_f) = match dialect {
        LoopDialect::Msl | LoopDialect::OpenCl => ("fabs", "floor", "copysign"),
        _ => ("fabsf", "floorf", "copysignf"),
    };
    let ternary_sep = if wrap_ternary { "\n        " } else { " " };
    writeln!(
        out,
        "{qual} float cf_round_ties_even_f32(float x) {{\n\
         \x20   if (!(x == x) || {abs_f}(x) >= 8388608.0f) return x;\n\
         \x20   float a = {abs_f}(x);\n\
         \x20   if (a < 0.5f) return {cs_f}(0.0f, x);\n\
         \x20   float f = {floor_f}(a);\n\
         \x20   float d = a - f;\n\
         \x20   float r = (d > 0.5f) ? (f + 1.0f) : (d < 0.5f) ? f{ternary_sep}\
         : (({floor_f}(f * 0.5f) == f * 0.5f) ? f : (f + 1.0f));\n\
         \x20   return {cs_f}(r, x);\n\
         }}"
    )?;
    Ok(())
}

/// Emits deterministic round-to-nearest-even helpers (independent of host `fegetround()` state)
/// for C-family dialects whenever `loop_mod` contains [`UnaryLoopOp::RoundNearestEven`].
pub(crate) fn emit_round_ties_even_helpers(
    out: &mut String,
    dialect: LoopDialect,
    loop_mod: &LoopModule,
) -> Result<()> {
    if matches!(dialect, LoopDialect::Rust | LoopDialect::Wgsl) {
        return Ok(());
    }
    let needed = loop_mod
        .kernels
        .iter()
        .any(|k| stmts_use_round_nearest_even(&k.body));
    if !needed {
        return Ok(());
    }
    emit_round_ties_even_f32_helper(out, dialect, true)?;
    let qual = match dialect {
        LoopDialect::C99 | LoopDialect::OpenCl => "static inline",
        LoopDialect::Cuda | LoopDialect::Hip => "__device__ static inline",
        LoopDialect::Msl | LoopDialect::Rust | LoopDialect::Wgsl => return Ok(()),
    };
    writeln!(
        out,
        "{qual} double cf_round_ties_even_f64(double x) {{\n\
         \x20   if (!(x == x) || fabs(x) >= 4503599627370496.0) return x;\n\
         \x20   double a = fabs(x);\n\
         \x20   if (a < 0.5) return copysign(0.0, x);\n\
         \x20   double f = floor(a);\n\
         \x20   double d = a - f;\n\
         \x20   double r = (d > 0.5) ? (f + 1.0) : (d < 0.5) ? f\n\
         \x20       : ((floor(f * 0.5) == f * 0.5) ? f : (f + 1.0));\n\
         \x20   return copysign(r, x);\n\
         }}"
    )?;
    Ok(())
}

const INDENT_SPACES: &str = "                                                                ";

pub(super) fn write_indent(out: &mut String, indent: usize) {
    let mut remaining = indent.saturating_mul(4);
    while remaining > 0 {
        let chunk = remaining.min(INDENT_SPACES.len());
        out.push_str(&INDENT_SPACES[..chunk]);
        remaining -= chunk;
    }
}

fn write_f32_lit(out: &mut String, v: f32, dialect: LoopDialect) -> Result<()> {
    match dialect {
        LoopDialect::Rust => write_rust_f32(out, v)?,
        LoopDialect::Wgsl => write_wgsl_f32(out, v)?,
        _ => write_c_f32(out, v)?,
    }
    Ok(())
}

fn write_f64_lit(out: &mut String, v: f64, dialect: LoopDialect) -> Result<()> {
    if !v.is_finite() {
        let s = match dialect {
            LoopDialect::Rust => {
                if v.is_nan() {
                    "f64::NAN"
                } else if v.is_sign_positive() {
                    "f64::INFINITY"
                } else {
                    "f64::NEG_INFINITY"
                }
            }
            _ => {
                if v.is_nan() {
                    "NAN"
                } else if v.is_sign_positive() {
                    "INFINITY"
                } else {
                    "-INFINITY"
                }
            }
        };
        out.push_str(s);
        return Ok(());
    }
    if v == 0.0 {
        if v.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push_str("0.0");
        }
    } else {
        crate::codegen::config::write_finite_decimal(out, v)?;
    }
    if matches!(dialect, LoopDialect::Rust) {
        out.push_str("_f64");
    }
    Ok(())
}

fn write_int_lit(out: &mut String, v: i64, dt: LoopDType, dialect: LoopDialect) -> Result<()> {
    if dt == LoopDType::Bool {
        let s = match dialect {
            LoopDialect::Wgsl => {
                if v != 0 {
                    "1u"
                } else {
                    "0u"
                }
            }
            _ => {
                if v != 0 {
                    "true"
                } else {
                    "false"
                }
            }
        };
        out.push_str(s);
        return Ok(());
    }
    let ty = target_type_name(dt, dialect);
    match dialect {
        LoopDialect::Rust => {
            if dt.is_unsigned_int() {
                write!(out, "{}_{ty}", v.max(0))?;
            } else {
                write!(out, "{v}_{ty}")?;
            }
        }
        LoopDialect::Wgsl => {
            if dt.is_unsigned_int() {
                write!(out, "{}u", v.max(0))?;
            } else {
                write!(out, "i32({v})")?;
            }
        }
        _ => {
            if dt == LoopDType::I64 {
                if v == i64::MIN {
                    out.push_str("(-9223372036854775807LL - 1LL)");
                } else {
                    write!(out, "{v}LL")?;
                }
            } else if dt == LoopDType::U64 {
                write!(out, "{}ULL", v.max(0))?;
            } else {
                write!(out, "(({ty}){v})")?;
            }
        }
    }
    Ok(())
}

fn index_needs_signed(expr: &IndexExpr) -> bool {
    match expr {
        IndexExpr::Const(v) => *v < 0,
        IndexExpr::Var(_) => false,
        IndexExpr::LoadToInt { .. } | IndexExpr::Sub(..) | IndexExpr::Clamp { .. } => true,
        IndexExpr::Add(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Rem(a, b) => index_needs_signed(a) || index_needs_signed(b),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WgslConstRef {
    pub(crate) word_offset: usize,
    pub(crate) storage_type: WgslStorageType,
}

#[derive(Clone, Copy)]
pub(crate) struct WgslBufferRemap<'a> {
    pub(crate) arena: Option<(&'a str, &'a HashMap<&'a str, usize>)>,
    pub(crate) consts: Option<(&'a str, &'a HashMap<&'a str, WgslConstRef>)>,
}

pub(super) fn write_wgsl_buf_access(
    out: &mut String,
    buf: &str,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
    write_idx: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    if let Some(remap) = arena_offsets {
        if let Some((arena_name, map)) = remap.arena
            && let Some(&off) = map.get(buf)
        {
            if off == 0 {
                out.push_str(arena_name);
                out.push('[');
                write_idx(out)?;
                out.push(']');
            } else {
                write!(out, "{arena_name}[{off}u + (")?;
                write_idx(out)?;
                out.push_str(")]");
            }
            return Ok(());
        }
        if let Some((consts_name, map)) = remap.consts
            && let Some(cref) = map.get(buf)
        {
            let bitcast_prefix = match cref.storage_type {
                WgslStorageType::F32 => Some("bitcast<f32>("),
                WgslStorageType::I32 => Some("bitcast<i32>("),
                WgslStorageType::U32 => None,
            };
            if let Some(prefix) = bitcast_prefix {
                out.push_str(prefix);
            }
            if cref.word_offset == 0 {
                out.push_str(consts_name);
                out.push('[');
                write_idx(out)?;
                out.push(']');
            } else {
                write!(out, "{consts_name}[{}u + (", cref.word_offset)?;
                write_idx(out)?;
                out.push_str(")]");
            }
            if bitcast_prefix.is_some() {
                out.push(')');
            }
            return Ok(());
        }
    }
    out.push_str(buf);
    out.push('[');
    write_idx(out)?;
    out.push(']');
    Ok(())
}

fn write_signed_index_typed(
    out: &mut String,
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    match expr {
        IndexExpr::Const(v) => match dialect {
            LoopDialect::Rust => write!(out, "{v}_isize")?,
            LoopDialect::Wgsl => write!(out, "i32({v})")?,
            _ => write!(out, "{v}")?,
        },
        IndexExpr::Var(v) => match dialect {
            LoopDialect::Rust => write!(out, "({v} as isize)")?,
            LoopDialect::Wgsl => write!(out, "i32({v})")?,
            _ => write!(out, "((int){v})")?,
        },
        IndexExpr::LoadToInt { buf, index } => {
            let src_dt = buf_dtypes.get(buf).copied().unwrap_or(LoopDType::F32);
            match (src_dt, dialect) {
                (LoopDType::F16, LoopDialect::Msl) => {
                    write!(out, "((int)(float){buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("])");
                }
                (LoopDType::F16, LoopDialect::Rust) => {
                    write!(out, "(cf_f16_to_f32({buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("]) as isize)");
                }
                (
                    LoopDType::F16,
                    LoopDialect::C99 | LoopDialect::Cuda | LoopDialect::Hip | LoopDialect::OpenCl,
                ) => {
                    write!(out, "((int)cf_f16_to_f32({buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("]))");
                }
                (LoopDType::BF16, LoopDialect::Rust) => {
                    write!(out, "(cf_bf16_to_f32({buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("]) as isize)");
                }
                (LoopDType::BF16, _) if !matches!(dialect, LoopDialect::Wgsl) => {
                    write!(out, "((int)cf_bf16_to_f32({buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("]))");
                }
                (LoopDType::Bool, LoopDialect::Rust) => {
                    write!(out, "(if {buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("] { 1_isize } else { 0_isize })");
                }
                (_, LoopDialect::Rust) => {
                    write!(out, "({buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("] as isize)");
                }
                (_, LoopDialect::Wgsl) => {
                    out.push_str("i32(");
                    write_wgsl_buf_access(out, buf, arena_offsets, |o| {
                        write_index_expr_typed(o, index, dialect, buf_dtypes, arena_offsets)
                    })?;
                    out.push(')');
                }
                _ => {
                    write!(out, "((int){buf}[")?;
                    write_index_expr_typed(out, index, dialect, buf_dtypes, arena_offsets)?;
                    out.push_str("])");
                }
            }
        }
        IndexExpr::Clamp { val, lo, hi } => match dialect {
            LoopDialect::Rust => {
                out.push('(');
                write_signed_index_typed(out, val, dialect, buf_dtypes, arena_offsets)?;
                write!(out, ").clamp({lo}, {hi})")?;
            }
            LoopDialect::Wgsl => {
                out.push_str("clamp(");
                write_signed_index_typed(out, val, dialect, buf_dtypes, arena_offsets)?;
                write!(out, ", i32({lo}), i32({hi}))")?;
            }
            _ => {
                out.push_str("((");
                write_signed_index_typed(out, val, dialect, buf_dtypes, arena_offsets)?;
                write!(out, ") < {lo} ? {lo} : ((")?;
                write_signed_index_typed(out, val, dialect, buf_dtypes, arena_offsets)?;
                write!(out, ") > {hi} ? {hi} : (")?;
                write_signed_index_typed(out, val, dialect, buf_dtypes, arena_offsets)?;
                out.push_str(")))");
            }
        },
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Rem(a, b) => {
            let sym = match expr {
                IndexExpr::Add(..) => "+",
                IndexExpr::Sub(..) => "-",
                IndexExpr::Mul(..) => "*",
                IndexExpr::Div(..) => "/",
                IndexExpr::Rem(..) => "%",
                _ => "",
            };
            out.push('(');
            write_signed_index_typed(out, a, dialect, buf_dtypes, arena_offsets)?;
            write!(out, " {sym} ")?;
            write_signed_index_typed(out, b, dialect, buf_dtypes, arena_offsets)?;
            out.push(')');
        }
    }
    Ok(())
}

fn write_unsigned_index_typed(
    out: &mut String,
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    match expr {
        IndexExpr::Const(v) => match dialect {
            LoopDialect::Wgsl => write!(out, "{v}u")?,
            _ => write!(out, "{v}")?,
        },
        IndexExpr::Var(v) => out.push_str(v),
        IndexExpr::LoadToInt { .. } | IndexExpr::Sub(..) | IndexExpr::Clamp { .. } => match dialect
        {
            LoopDialect::Rust => {
                out.push('(');
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push_str(" as usize)");
            }
            LoopDialect::Wgsl => {
                out.push_str("u32(");
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push(')');
            }
            _ => {
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
            }
        },
        IndexExpr::Add(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Rem(a, b) => {
            let sym = match expr {
                IndexExpr::Add(..) => "+",
                IndexExpr::Mul(..) => "*",
                IndexExpr::Div(..) => "/",
                IndexExpr::Rem(..) => "%",
                _ => "",
            };
            out.push('(');
            write_unsigned_index_typed(out, a, dialect, buf_dtypes, arena_offsets)?;
            write!(out, " {sym} ")?;
            write_unsigned_index_typed(out, b, dialect, buf_dtypes, arena_offsets)?;
            out.push(')');
        }
    }
    Ok(())
}

fn write_index_expr_typed(
    out: &mut String,
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    let start = out.len();
    if index_needs_signed(expr) {
        match dialect {
            LoopDialect::Rust => {
                out.push('(');
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push_str(" as usize)");
            }
            LoopDialect::Wgsl => {
                out.push_str("u32(");
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push(')');
            }
            _ => {
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
            }
        }
    } else {
        write_unsigned_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
    }
    strip_outer_parens_from(out, start);
    Ok(())
}

fn expr_supports_int(expr: &LoopExpr, buf_dtypes: &IndexMap<String, LoopDType>, top: bool) -> bool {
    match expr {
        LoopExpr::ConstF32(v) => v.is_finite() && v.fract() == 0.0 && v.abs() <= 16_777_216.0,
        LoopExpr::Var(_) | LoopExpr::IndexAsF32(_) => true,
        LoopExpr::Load { buf, .. } => {
            let dt = buf_dtypes.get(buf).copied().unwrap_or(LoopDType::F32);
            top || dt.is_int() || dt == LoopDType::Bool
        }
        LoopExpr::Unary {
            op: UnaryLoopOp::Neg | UnaryLoopOp::Abs | UnaryLoopOp::Sign,
            arg,
        } => expr_supports_int(arg, buf_dtypes, false),
        LoopExpr::Binary {
            op:
                BinaryLoopOp::Add
                | BinaryLoopOp::Sub
                | BinaryLoopOp::Mul
                | BinaryLoopOp::Div
                | BinaryLoopOp::Max
                | BinaryLoopOp::Min,
            lhs,
            rhs,
        } => expr_supports_int(lhs, buf_dtypes, false) && expr_supports_int(rhs, buf_dtypes, false),
        LoopExpr::Compare { lhs, rhs, .. } => {
            expr_supports_int(lhs, buf_dtypes, false) && expr_supports_int(rhs, buf_dtypes, false)
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => {
            cond_supports_int(cond, buf_dtypes)
                && expr_supports_int(on_true, buf_dtypes, false)
                && expr_supports_int(on_false, buf_dtypes, false)
        }
        _ => false,
    }
}

fn cond_supports_int(cond: &LoopExpr, buf_dtypes: &IndexMap<String, LoopDType>) -> bool {
    match cond {
        LoopExpr::Compare { lhs, rhs, .. } => {
            expr_supports_int(lhs, buf_dtypes, false) && expr_supports_int(rhs, buf_dtypes, false)
        }
        other => expr_supports_int(other, buf_dtypes, false),
    }
}

fn choose_compute_mode(
    dst_dt: LoopDType,
    expr: &LoopExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
) -> ComputeMode {
    if dst_dt == LoopDType::F64
        && matches!(
            dialect,
            LoopDialect::C99
                | LoopDialect::Cuda
                | LoopDialect::Hip
                | LoopDialect::OpenCl
                | LoopDialect::Rust
        )
    {
        return ComputeMode::F64;
    }
    if dst_dt.is_int() && expr_supports_int(expr, buf_dtypes, true) {
        return ComputeMode::Int(dst_dt);
    }
    ComputeMode::F32
}

fn strip_outer_parens_from(out: &mut String, start: usize) {
    let mut s = &out[start..];
    let mut trim = 0usize;
    loop {
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            break;
        }
        let mut depth = 0usize;
        let mut outer_wraps_all = true;
        for (idx, &b) in bytes.iter().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && idx + 1 < bytes.len() {
                        outer_wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if outer_wraps_all && depth == 0 {
            s = &s[1..s.len() - 1];
            trim += 1;
        } else {
            break;
        }
    }
    if trim > 0 {
        let new_end = out.len() - trim;
        out.truncate(new_end);
        out.drain(start..start + trim);
    }
}

fn write_paren_receiver(
    out: &mut String,
    write_inner: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    out.push('(');
    let start = out.len();
    write_inner(out)?;
    strip_outer_parens_from(out, start);
    out.push(')');
    Ok(())
}

fn write_load_to_mode(
    out: &mut String,
    src_dt: LoopDType,
    dialect: LoopDialect,
    mode: ComputeMode,
    write_raw: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    match mode {
        ComputeMode::F32 => match src_dt {
            LoopDType::F32 => write_raw(out),
            LoopDType::F16 => match dialect {
                LoopDialect::Msl => {
                    out.push_str("((float)");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                }
                LoopDialect::Wgsl => write_raw(out),
                _ => {
                    out.push_str("cf_f16_to_f32(");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                }
            },
            LoopDType::BF16 => match dialect {
                LoopDialect::Wgsl => write_raw(out),
                _ => {
                    out.push_str("cf_bf16_to_f32(");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                }
            },
            LoopDType::Bool => match dialect {
                LoopDialect::Rust => {
                    out.push_str("(if ");
                    write_raw(out)?;
                    out.push_str(" { 1.0_f32 } else { 0.0_f32 })");
                    Ok(())
                }
                LoopDialect::Wgsl => {
                    out.push_str("f32(");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                }
                _ => {
                    out.push_str("((float)(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
            _ => match dialect {
                LoopDialect::Rust => {
                    out.push('(');
                    write_raw(out)?;
                    out.push_str(" as f32)");
                    Ok(())
                }
                LoopDialect::Wgsl => {
                    out.push_str("f32(");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                }
                _ => {
                    out.push_str("((float)(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
        },
        ComputeMode::F64 => match src_dt {
            LoopDType::F64 => write_raw(out),
            LoopDType::F16 => match dialect {
                LoopDialect::Rust => {
                    out.push_str("(cf_f16_to_f32(");
                    write_raw(out)?;
                    out.push_str(") as f64)");
                    Ok(())
                }
                _ => {
                    out.push_str("((double)cf_f16_to_f32(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
            LoopDType::BF16 => match dialect {
                LoopDialect::Rust => {
                    out.push_str("(cf_bf16_to_f32(");
                    write_raw(out)?;
                    out.push_str(") as f64)");
                    Ok(())
                }
                _ => {
                    out.push_str("((double)cf_bf16_to_f32(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
            LoopDType::Bool => match dialect {
                LoopDialect::Rust => {
                    out.push_str("(if ");
                    write_raw(out)?;
                    out.push_str(" { 1.0_f64 } else { 0.0_f64 })");
                    Ok(())
                }
                _ => {
                    out.push_str("((double)(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
            _ => match dialect {
                LoopDialect::Rust => {
                    out.push('(');
                    write_raw(out)?;
                    out.push_str(" as f64)");
                    Ok(())
                }
                _ => {
                    out.push_str("((double)(");
                    write_raw(out)?;
                    out.push_str("))");
                    Ok(())
                }
            },
        },
        ComputeMode::Int(int_dt) => {
            if src_dt == int_dt {
                return write_raw(out);
            }
            let write_as_f32 = |out: &mut String| -> Result<()> {
                if src_dt == LoopDType::F16 {
                    match dialect {
                        LoopDialect::Msl => {
                            out.push_str("((float)");
                            write_raw(out)?;
                            out.push(')');
                            Ok(())
                        }
                        LoopDialect::Wgsl => write_raw(out),
                        _ => {
                            out.push_str("cf_f16_to_f32(");
                            write_raw(out)?;
                            out.push(')');
                            Ok(())
                        }
                    }
                } else if src_dt == LoopDType::BF16 && !matches!(dialect, LoopDialect::Wgsl) {
                    out.push_str("cf_bf16_to_f32(");
                    write_raw(out)?;
                    out.push(')');
                    Ok(())
                } else {
                    write_raw(out)
                }
            };
            let ty = target_type_name(int_dt, dialect);
            match dialect {
                LoopDialect::Rust => {
                    if src_dt == LoopDType::Bool {
                        out.push_str("(if ");
                        write_as_f32(out)?;
                        write!(out, " {{ 1_{ty} }} else {{ 0_{ty} }})")?;
                    } else {
                        out.push('(');
                        write_as_f32(out)?;
                        write!(out, " as {ty})")?;
                    }
                }
                LoopDialect::Wgsl => {
                    write!(out, "{ty}(")?;
                    write_as_f32(out)?;
                    out.push(')');
                }
                _ => {
                    write!(out, "(({ty})(")?;
                    write_as_f32(out)?;
                    out.push_str("))");
                }
            }
            Ok(())
        }
    }
}

fn write_narrow_f64_to_f32(
    out: &mut String,
    src_mode: ComputeMode,
    dialect: LoopDialect,
    write_expr: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    if src_mode == ComputeMode::F64 {
        match dialect {
            LoopDialect::Rust => {
                out.push('(');
                write_expr(out)?;
                out.push_str(" as f32)");
            }
            _ => {
                out.push_str("((float)(");
                write_expr(out)?;
                out.push_str("))");
            }
        }
        Ok(())
    } else {
        write_expr(out)
    }
}

fn write_cast_mode_for_store(
    out: &mut String,
    src_mode: ComputeMode,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    write_expr: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    match (src_mode, dst_dt) {
        (ComputeMode::F32, LoopDType::F32) | (ComputeMode::F64, LoopDType::F64) => write_expr(out),
        (ComputeMode::Int(m), dt) if m == dt => write_expr(out),
        (_, LoopDType::F16) => match dialect {
            LoopDialect::Msl => {
                out.push_str("half(");
                let start = out.len();
                write_narrow_f64_to_f32(out, src_mode, dialect, write_expr)?;
                strip_outer_parens_from(out, start);
                out.push(')');
                Ok(())
            }
            LoopDialect::Wgsl => write_narrow_f64_to_f32(out, src_mode, dialect, write_expr),
            _ => {
                out.push_str("cf_f32_to_f16(");
                let start = out.len();
                write_narrow_f64_to_f32(out, src_mode, dialect, write_expr)?;
                strip_outer_parens_from(out, start);
                out.push(')');
                Ok(())
            }
        },
        (_, LoopDType::BF16) => match dialect {
            LoopDialect::Wgsl => write_narrow_f64_to_f32(out, src_mode, dialect, write_expr),
            _ => {
                out.push_str("cf_f32_to_bf16(");
                let start = out.len();
                write_narrow_f64_to_f32(out, src_mode, dialect, write_expr)?;
                strip_outer_parens_from(out, start);
                out.push(')');
                Ok(())
            }
        },
        (_, LoopDType::Bool) => {
            let zero = match (src_mode, dialect) {
                (ComputeMode::F64, LoopDialect::Rust) => "0.0_f64",
                (ComputeMode::F64, _) => "0.0",
                (ComputeMode::F32, LoopDialect::Rust) => "0.0_f32",
                (ComputeMode::F32, LoopDialect::Wgsl) => "0.0",
                (ComputeMode::F32, _) => "0.0f",
                (ComputeMode::Int(dt), _) => target_zero_lit(dt, dialect),
            };
            match dialect {
                LoopDialect::Wgsl => {
                    out.push_str("select(0u, 1u, (");
                    write_expr(out)?;
                    write!(out, ") != {zero})")?;
                }
                _ => {
                    out.push_str("((");
                    write_expr(out)?;
                    write!(out, ") != {zero})")?;
                }
            }
            Ok(())
        }
        _ => {
            let ty = target_type_name(dst_dt, dialect);
            match dialect {
                LoopDialect::Rust => {
                    out.push('(');
                    write_expr(out)?;
                    write!(out, " as {ty})")?;
                }
                LoopDialect::Wgsl => {
                    write!(out, "{ty}(")?;
                    write_expr(out)?;
                    out.push(')');
                }
                _ => {
                    write!(out, "(({ty})(")?;
                    write_expr(out)?;
                    out.push_str("))");
                }
            }
            Ok(())
        }
    }
}

fn write_bool_expr_typed(
    out: &mut String,
    expr: &LoopExpr,
    dialect: LoopDialect,
    mode: ComputeMode,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    match expr {
        LoopExpr::Compare { op, lhs, rhs } => {
            out.push('(');
            write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
            write!(out, " {} ", op.symbol())?;
            write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
            out.push(')');
        }
        LoopExpr::IsNan(arg) => match dialect {
            LoopDialect::Rust => {
                write_paren_receiver(out, |o| {
                    write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                })?;
                out.push_str(".is_nan()");
            }
            LoopDialect::Wgsl => {
                out.push('(');
                write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(" != ");
                write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push(')');
            }
            _ => {
                out.push_str("isnan(");
                write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push(')');
            }
        },
        other => {
            out.push_str("((");
            write_expr_mode(out, other, dialect, mode, buf_dtypes, arena_offsets)?;
            out.push_str(") != ");
            match (mode, dialect) {
                (ComputeMode::Int(dt), _) => out.push_str(target_zero_lit(dt, dialect)),
                (ComputeMode::F64, LoopDialect::Rust) => out.push_str("0.0_f64"),
                (ComputeMode::F64, _) => out.push_str("0.0"),
                (ComputeMode::F32, _) => write_f32_lit(out, 0.0, dialect)?,
            }
            out.push(')');
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatPrecision {
    F32,
    F64,
}

impl FloatPrecision {
    fn compute_mode(self) -> ComputeMode {
        match self {
            Self::F32 => ComputeMode::F32,
            Self::F64 => ComputeMode::F64,
        }
    }

    fn rust_type(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    fn c_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    fn c_lit_suffix(self) -> &'static str {
        match self {
            Self::F32 => "f",
            Self::F64 => "",
        }
    }
}

#[derive(Clone, Copy)]
struct ExprEmitCtx<'a> {
    dialect: LoopDialect,
    buf_dtypes: &'a IndexMap<String, LoopDType>,
    arena_offsets: Option<&'a WgslBufferRemap<'a>>,
}

impl ExprEmitCtx<'_> {
    fn write_expr(&self, out: &mut String, expr: &LoopExpr, mode: ComputeMode) -> Result<()> {
        write_expr_mode(
            out,
            expr,
            self.dialect,
            mode,
            self.buf_dtypes,
            self.arena_offsets,
        )
    }
}

fn rust_float_unary_method(op: UnaryLoopOp) -> Option<&'static str> {
    match op {
        UnaryLoopOp::Abs => Some(".abs()"),
        UnaryLoopOp::Exp => Some(".exp()"),
        UnaryLoopOp::Log => Some(".ln()"),
        UnaryLoopOp::Tanh => Some(".tanh()"),
        UnaryLoopOp::Sqrt => Some(".sqrt()"),
        UnaryLoopOp::Sin => Some(".sin()"),
        UnaryLoopOp::Cos => Some(".cos()"),
        UnaryLoopOp::Floor => Some(".floor()"),
        UnaryLoopOp::Ceil => Some(".ceil()"),
        UnaryLoopOp::Trunc => Some(".trunc()"),
        UnaryLoopOp::RoundNearestEven => Some(".round_ties_even()"),
        _ => None,
    }
}

fn float_unary_call_name(
    op: UnaryLoopOp,
    dialect: LoopDialect,
    precision: FloatPrecision,
) -> Option<&'static str> {
    let (f64_name, f32_c_name, f32_wgsl_name) = match op {
        UnaryLoopOp::Abs => ("fabs", "fabsf", "abs"),
        UnaryLoopOp::Exp => ("exp", "expf", "exp"),
        UnaryLoopOp::Log => ("log", "logf", "log"),
        UnaryLoopOp::Tanh => ("tanh", "tanhf", "tanh"),
        UnaryLoopOp::Sqrt => ("sqrt", "sqrtf", "sqrt"),
        UnaryLoopOp::Sin => ("sin", "sinf", "sin"),
        UnaryLoopOp::Cos => ("cos", "cosf", "cos"),
        UnaryLoopOp::Floor => ("floor", "floorf", "floor"),
        UnaryLoopOp::Ceil => ("ceil", "ceilf", "ceil"),
        UnaryLoopOp::Trunc => {
            if precision == FloatPrecision::F32
                && matches!(
                    dialect,
                    LoopDialect::Wgsl | LoopDialect::Msl | LoopDialect::OpenCl
                )
            {
                return Some("trunc");
            }
            ("trunc", "truncf", "trunc")
        }
        UnaryLoopOp::RoundNearestEven => {
            ("cf_round_ties_even_f64", "cf_round_ties_even_f32", "round")
        }
        _ => return None,
    };
    Some(match (precision, dialect) {
        (FloatPrecision::F64, _) => f64_name,
        (FloatPrecision::F32, LoopDialect::Wgsl) => f32_wgsl_name,
        (FloatPrecision::F32, _) => f32_c_name,
    })
}

fn write_unary_expr_mode(
    out: &mut String,
    expr: &LoopExpr,
    op: UnaryLoopOp,
    arg: &LoopExpr,
    mode: ComputeMode,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    if op == UnaryLoopOp::Neg {
        out.push_str("(-(");
        ctx.write_expr(out, arg, mode)?;
        out.push_str("))");
        return Ok(());
    }
    match mode {
        ComputeMode::Int(dt) => write_int_unary_expr(out, expr, op, arg, dt, ctx),
        ComputeMode::F64 => write_float_unary_expr(out, op, arg, FloatPrecision::F64, ctx),
        ComputeMode::F32 => write_float_unary_expr(out, op, arg, FloatPrecision::F32, ctx),
    }
}

fn write_int_unary_expr(
    out: &mut String,
    expr: &LoopExpr,
    op: UnaryLoopOp,
    arg: &LoopExpr,
    dt: LoopDType,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    let mode = ComputeMode::Int(dt);
    let dialect = ctx.dialect;
    match (op, dialect) {
        (UnaryLoopOp::Abs, LoopDialect::Rust) => {
            write_paren_receiver(out, |o| ctx.write_expr(o, arg, mode))?;
            out.push_str(".abs()");
        }
        (UnaryLoopOp::Abs, LoopDialect::Wgsl) => {
            out.push_str("abs(");
            ctx.write_expr(out, arg, mode)?;
            out.push(')');
        }
        (UnaryLoopOp::Abs, _) => {
            let zero = target_zero_lit(dt, dialect);
            let ty = target_type_name(dt, dialect);
            out.push_str("((");
            ctx.write_expr(out, arg, mode)?;
            write!(out, ") < {zero} ? ({ty})(-(")?;
            ctx.write_expr(out, arg, mode)?;
            out.push_str(")) : (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
        (UnaryLoopOp::Sign, LoopDialect::Rust) => {
            out.push_str("(if (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") > ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(" { ");
            write_int_lit(out, 1, dt, dialect)?;
            out.push_str(" } else if (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") < ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(" { ");
            write_int_lit(out, -1, dt, dialect)?;
            out.push_str(" } else { ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(" })");
        }
        (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
            out.push_str("select(select(");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(", ");
            write_int_lit(out, -1, dt, dialect)?;
            out.push_str(", (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") < ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str("), ");
            write_int_lit(out, 1, dt, dialect)?;
            out.push_str(", (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") > ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push(')');
        }
        (UnaryLoopOp::Sign, _) => {
            out.push_str("(((");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") > ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(") ? ");
            write_int_lit(out, 1, dt, dialect)?;
            out.push_str(" : (((");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") < ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str(") ? ");
            write_int_lit(out, -1, dt, dialect)?;
            out.push_str(" : ");
            write_int_lit(out, 0, dt, dialect)?;
            out.push_str("))");
        }
        (UnaryLoopOp::BitNot, LoopDialect::Wgsl) if dt == LoopDType::Bool => {
            out.push_str("select(0u, 1u, (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") == 0u)");
        }
        (UnaryLoopOp::BitNot, _) if dt == LoopDType::Bool || dialect == LoopDialect::Rust => {
            out.push_str("(!(");
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
        (UnaryLoopOp::BitNot, _) => {
            out.push_str("(~(");
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
        _ => {
            ctx.write_expr(out, expr, ComputeMode::F32)?;
        }
    }
    Ok(())
}

fn write_float_unary_expr(
    out: &mut String,
    op: UnaryLoopOp,
    arg: &LoopExpr,
    precision: FloatPrecision,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    let mode = precision.compute_mode();
    let dialect = ctx.dialect;
    if dialect == LoopDialect::Rust
        && let Some(method) = rust_float_unary_method(op)
    {
        write_paren_receiver(out, |o| ctx.write_expr(o, arg, mode))?;
        out.push_str(method);
        return Ok(());
    }
    if dialect != LoopDialect::Rust
        && let Some(fn_name) = float_unary_call_name(op, dialect, precision)
    {
        out.push_str(fn_name);
        out.push('(');
        ctx.write_expr(out, arg, mode)?;
        out.push(')');
        return Ok(());
    }
    let rust_ty = precision.rust_type();
    match (op, dialect) {
        (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
            write!(out, "(1.0_{rust_ty} / ")?;
            write_paren_receiver(out, |o| ctx.write_expr(o, arg, mode))?;
            out.push_str(".sqrt())");
        }
        (UnaryLoopOp::Rsqrt, _) => {
            let (one, sqrt_fn) = match (precision, dialect) {
                (FloatPrecision::F64, _) | (FloatPrecision::F32, LoopDialect::Wgsl) => {
                    ("1.0", "sqrt")
                }
                (FloatPrecision::F32, _) => ("1.0f", "sqrtf"),
            };
            write!(out, "({one} / {sqrt_fn}(")?;
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
        (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
            write!(out, "(1.0_{rust_ty} / (1.0_{rust_ty} + (-(")?;
            ctx.write_expr(out, arg, mode)?;
            out.push_str(")).exp()))");
        }
        (UnaryLoopOp::Logistic, _) => {
            let (one, exp_fn) = match (precision, dialect) {
                (FloatPrecision::F64, _) | (FloatPrecision::F32, LoopDialect::Wgsl) => {
                    ("1.0", "exp")
                }
                (FloatPrecision::F32, _) => ("1.0f", "expf"),
            };
            write!(out, "({one} / ({one} + {exp_fn}(-(")?;
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))))");
        }
        (UnaryLoopOp::Sign, LoopDialect::Rust) => {
            out.push_str("(if (");
            ctx.write_expr(out, arg, mode)?;
            write!(out, ") > 0.0_{rust_ty} {{ 1.0_{rust_ty} }} else if (")?;
            ctx.write_expr(out, arg, mode)?;
            write!(
                out,
                ") < 0.0_{rust_ty} {{ -1.0_{rust_ty} }} else {{ 0.0_{rust_ty} }})"
            )?;
        }
        (UnaryLoopOp::Sign, LoopDialect::Wgsl) if precision == FloatPrecision::F32 => {
            out.push_str("select(select(0.0, -1.0, (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") < 0.0), 1.0, (");
            ctx.write_expr(out, arg, mode)?;
            out.push_str(") > 0.0)");
        }
        (UnaryLoopOp::Sign, _) => {
            let sfx = precision.c_lit_suffix();
            out.push_str("(((");
            ctx.write_expr(out, arg, mode)?;
            write!(out, ") > 0.0{sfx}) ? 1.0{sfx} : (((")?;
            ctx.write_expr(out, arg, mode)?;
            write!(out, ") < 0.0{sfx}) ? -1.0{sfx} : 0.0{sfx}))")?;
        }
        (UnaryLoopOp::BitNot, LoopDialect::Rust) => {
            out.push_str("((!(");
            ctx.write_expr(out, arg, mode)?;
            write!(out, " as i32)) as {rust_ty})")?;
        }
        (UnaryLoopOp::BitNot, LoopDialect::Wgsl) => {
            out.push_str("f32(~i32(");
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
        (UnaryLoopOp::BitNot, _) => {
            let c_ty = precision.c_type();
            write!(out, "(({c_ty})(~(int32_t)(")?;
            ctx.write_expr(out, arg, mode)?;
            out.push_str(")))");
        }
        _ => {
            out.push_str("(-(");
            ctx.write_expr(out, arg, mode)?;
            out.push_str("))");
        }
    }
    Ok(())
}

fn binary_arith_symbol(op: BinaryLoopOp) -> Option<&'static str> {
    match op {
        BinaryLoopOp::Add => Some(" + "),
        BinaryLoopOp::Sub => Some(" - "),
        BinaryLoopOp::Mul => Some(" * "),
        BinaryLoopOp::Div => Some(" / "),
        _ => None,
    }
}

fn write_infix_binary(
    out: &mut String,
    lhs: &LoopExpr,
    sym: &str,
    rhs: &LoopExpr,
    mode: ComputeMode,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    out.push('(');
    ctx.write_expr(out, lhs, mode)?;
    out.push_str(sym);
    ctx.write_expr(out, rhs, mode)?;
    out.push(')');
    Ok(())
}

fn write_binary_expr_mode(
    out: &mut String,
    expr: &LoopExpr,
    op: BinaryLoopOp,
    lhs: &LoopExpr,
    rhs: &LoopExpr,
    mode: ComputeMode,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    if let Some(sym) = binary_arith_symbol(op) {
        return write_infix_binary(out, lhs, sym, rhs, mode, ctx);
    }
    if ctx.dialect == LoopDialect::Rust && matches!(op, BinaryLoopOp::Max | BinaryLoopOp::Min) {
        let method = if op == BinaryLoopOp::Max {
            ".max("
        } else {
            ".min("
        };
        write_paren_receiver(out, |o| ctx.write_expr(o, lhs, mode))?;
        out.push_str(method);
        ctx.write_expr(out, rhs, mode)?;
        out.push(')');
        return Ok(());
    }
    match mode {
        ComputeMode::Int(dt) => write_int_binary_expr(out, expr, op, lhs, rhs, dt, ctx),
        ComputeMode::F64 => write_float_binary_expr(out, op, lhs, rhs, FloatPrecision::F64, ctx),
        ComputeMode::F32 => write_float_binary_expr(out, op, lhs, rhs, FloatPrecision::F32, ctx),
    }
}

fn write_int_binary_expr(
    out: &mut String,
    expr: &LoopExpr,
    op: BinaryLoopOp,
    lhs: &LoopExpr,
    rhs: &LoopExpr,
    dt: LoopDType,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    let mode = ComputeMode::Int(dt);
    let dialect = ctx.dialect;
    match (op, dialect) {
        (BinaryLoopOp::Max, LoopDialect::Wgsl) => {
            out.push_str("max(");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(", ");
            ctx.write_expr(out, rhs, mode)?;
            out.push(')');
        }
        (BinaryLoopOp::Max, _) => {
            out.push_str("((");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(") > (");
            ctx.write_expr(out, rhs, mode)?;
            out.push_str(") ? (");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(") : (");
            ctx.write_expr(out, rhs, mode)?;
            out.push_str("))");
        }
        (BinaryLoopOp::Min, LoopDialect::Wgsl) => {
            out.push_str("min(");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(", ");
            ctx.write_expr(out, rhs, mode)?;
            out.push(')');
        }
        (BinaryLoopOp::Min, _) => {
            out.push_str("((");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(") < (");
            ctx.write_expr(out, rhs, mode)?;
            out.push_str(") ? (");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(") : (");
            ctx.write_expr(out, rhs, mode)?;
            out.push_str("))");
        }
        (BinaryLoopOp::Pow, _) => {
            ctx.write_expr(out, expr, ComputeMode::F32)?;
        }
        (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, LoopDialect::Wgsl)
            if dt == LoopDType::Bool =>
        {
            let cmp = match op {
                BinaryLoopOp::BitAnd => ") != 0u) && ((",
                BinaryLoopOp::BitOr => ") != 0u) || ((",
                _ => ") != 0u) != ((",
            };
            out.push_str("select(0u, 1u, ((");
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(cmp);
            ctx.write_expr(out, rhs, mode)?;
            out.push_str(") != 0u))");
        }
        (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _)
            if dt == LoopDType::Bool && dialect != LoopDialect::Rust =>
        {
            match op {
                BinaryLoopOp::BitAnd => write_infix_binary(out, lhs, " && ", rhs, mode, ctx)?,
                BinaryLoopOp::BitOr => write_infix_binary(out, lhs, " || ", rhs, mode, ctx)?,
                _ => {
                    out.push_str("(((");
                    ctx.write_expr(out, lhs, mode)?;
                    out.push_str(") != 0) != ((");
                    ctx.write_expr(out, rhs, mode)?;
                    out.push_str(") != 0))");
                }
            }
        }
        (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _) => {
            let sym = match op {
                BinaryLoopOp::BitAnd => " & ",
                BinaryLoopOp::BitOr => " | ",
                _ => " ^ ",
            };
            write_infix_binary(out, lhs, sym, rhs, mode, ctx)?;
        }
        _ => {
            if let Some(sym) = binary_arith_symbol(op) {
                write_infix_binary(out, lhs, sym, rhs, mode, ctx)?;
            }
        }
    }
    Ok(())
}

fn write_float_binary_expr(
    out: &mut String,
    op: BinaryLoopOp,
    lhs: &LoopExpr,
    rhs: &LoopExpr,
    precision: FloatPrecision,
    ctx: ExprEmitCtx<'_>,
) -> Result<()> {
    let mode = precision.compute_mode();
    let dialect = ctx.dialect;
    match (op, dialect) {
        (BinaryLoopOp::Pow, LoopDialect::Rust) => {
            write_paren_receiver(out, |o| ctx.write_expr(o, lhs, mode))?;
            out.push_str(".powf(");
            ctx.write_expr(out, rhs, mode)?;
            out.push(')');
        }
        (BinaryLoopOp::Max | BinaryLoopOp::Min | BinaryLoopOp::Pow, _) => {
            let (f64_name, f32_c_name, f32_wgsl_name) = match op {
                BinaryLoopOp::Max => ("fmax", "fmaxf", "max"),
                BinaryLoopOp::Min => ("fmin", "fminf", "min"),
                _ => ("pow", "powf", "pow"),
            };
            let fn_name = match (precision, dialect) {
                (FloatPrecision::F64, _) => f64_name,
                (FloatPrecision::F32, LoopDialect::Wgsl) => f32_wgsl_name,
                (FloatPrecision::F32, _) => f32_c_name,
            };
            out.push_str(fn_name);
            out.push('(');
            ctx.write_expr(out, lhs, mode)?;
            out.push_str(", ");
            ctx.write_expr(out, rhs, mode)?;
            out.push(')');
        }
        (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _) => {
            let sym = match op {
                BinaryLoopOp::BitAnd => "&",
                BinaryLoopOp::BitOr => "|",
                _ => "^",
            };
            match dialect {
                LoopDialect::Rust => {
                    let rust_ty = precision.rust_type();
                    out.push_str("((((");
                    ctx.write_expr(out, lhs, mode)?;
                    write!(out, ") as i32) {sym} ((")?;
                    ctx.write_expr(out, rhs, mode)?;
                    write!(out, ") as i32)) as {rust_ty})")?;
                }
                LoopDialect::Wgsl => {
                    out.push_str("f32(i32(");
                    ctx.write_expr(out, lhs, mode)?;
                    write!(out, ") {sym} i32(")?;
                    ctx.write_expr(out, rhs, mode)?;
                    out.push_str("))");
                }
                _ => {
                    let c_ty = precision.c_type();
                    write!(out, "(({c_ty})((int32_t)(")?;
                    ctx.write_expr(out, lhs, mode)?;
                    write!(out, ") {sym} (int32_t)(")?;
                    ctx.write_expr(out, rhs, mode)?;
                    out.push_str(")))");
                }
            }
        }
        _ => {
            if let Some(sym) = binary_arith_symbol(op) {
                write_infix_binary(out, lhs, sym, rhs, mode, ctx)?;
            }
        }
    }
    Ok(())
}

fn write_expr_mode(
    out: &mut String,
    expr: &LoopExpr,
    dialect: LoopDialect,
    mode: ComputeMode,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    match expr {
        LoopExpr::ConstF32(v) => match mode {
            ComputeMode::F32 => write_f32_lit(out, *v, dialect)?,
            ComputeMode::F64 => write_f64_lit(out, f64::from(*v), dialect)?,
            ComputeMode::Int(dt) => write_int_lit(out, *v as i64, dt, dialect)?,
        },
        LoopExpr::Var(v) => out.push_str(v),
        LoopExpr::IndexAsF32(idx) => {
            let write_idx = |o: &mut String| -> Result<()> {
                if index_needs_signed(idx) {
                    write_signed_index_typed(o, idx, dialect, buf_dtypes, arena_offsets)
                } else {
                    write_unsigned_index_typed(o, idx, dialect, buf_dtypes, arena_offsets)
                }
            };
            match mode {
                ComputeMode::F64 => match dialect {
                    LoopDialect::Rust => {
                        out.push_str("((");
                        write_idx(out)?;
                        out.push_str(") as f64)");
                    }
                    _ => {
                        out.push_str("((double)(");
                        write_idx(out)?;
                        out.push_str("))");
                    }
                },
                ComputeMode::Int(dt) => {
                    let ty = target_type_name(dt, dialect);
                    match dialect {
                        LoopDialect::Rust => {
                            out.push_str("((");
                            write_idx(out)?;
                            write!(out, ") as {ty})")?;
                        }
                        LoopDialect::Wgsl => {
                            write!(out, "{ty}(")?;
                            write_idx(out)?;
                            out.push(')');
                        }
                        _ => {
                            write!(out, "(({ty})(")?;
                            write_idx(out)?;
                            out.push_str("))");
                        }
                    }
                }
                ComputeMode::F32 => match dialect {
                    LoopDialect::Rust => {
                        out.push_str("((");
                        write_idx(out)?;
                        out.push_str(") as f32)");
                    }
                    LoopDialect::Wgsl => {
                        out.push_str("f32(");
                        write_idx(out)?;
                        out.push(')');
                    }
                    _ => {
                        out.push_str("((float)(");
                        write_idx(out)?;
                        out.push_str("))");
                    }
                },
            }
        }
        LoopExpr::Load { buf, index } => {
            let src_dt = buf_dtypes.get(buf).copied().unwrap_or(LoopDType::F32);
            write_load_to_mode(out, src_dt, dialect, mode, |o| {
                if matches!(dialect, LoopDialect::Wgsl) {
                    write_wgsl_buf_access(o, buf, arena_offsets, |o2| {
                        write_index_expr_typed(o2, index, dialect, buf_dtypes, arena_offsets)
                    })
                } else {
                    o.push_str(buf);
                    o.push('[');
                    write_index_expr_typed(o, index, dialect, buf_dtypes, arena_offsets)?;
                    o.push(']');
                    Ok(())
                }
            })?;
        }
        LoopExpr::Unary { op, arg } => {
            let ctx = ExprEmitCtx {
                dialect,
                buf_dtypes,
                arena_offsets,
            };
            write_unary_expr_mode(out, expr, *op, arg, mode, ctx)?;
        }
        LoopExpr::Binary { op, lhs, rhs } => {
            let ctx = ExprEmitCtx {
                dialect,
                buf_dtypes,
                arena_offsets,
            };
            write_binary_expr_mode(out, expr, *op, lhs, rhs, mode, ctx)?;
        }
        LoopExpr::Compare { op, lhs, rhs } => {
            let sym = op.symbol();
            let write_one = |o: &mut String| -> Result<()> {
                match mode {
                    ComputeMode::Int(dt) => write_int_lit(o, 1, dt, dialect),
                    ComputeMode::F64 => write_f64_lit(o, 1.0, dialect),
                    ComputeMode::F32 => write_f32_lit(o, 1.0, dialect),
                }
            };
            let write_zero = |o: &mut String| -> Result<()> {
                match mode {
                    ComputeMode::Int(dt) => write_int_lit(o, 0, dt, dialect),
                    ComputeMode::F64 => write_f64_lit(o, 0.0, dialect),
                    ComputeMode::F32 => write_f32_lit(o, 0.0, dialect),
                }
            };
            match dialect {
                LoopDialect::Rust => {
                    out.push_str("(if ");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    write!(out, " {sym} ")?;
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(" { ");
                    write_one(out)?;
                    out.push_str(" } else { ");
                    write_zero(out)?;
                    out.push_str(" })");
                }
                LoopDialect::Wgsl => {
                    out.push_str("select(");
                    write_zero(out)?;
                    out.push_str(", ");
                    write_one(out)?;
                    out.push_str(", ");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    write!(out, " {sym} ")?;
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                _ => {
                    out.push_str("((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    write!(out, " {sym} ")?;
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? ");
                    write_one(out)?;
                    out.push_str(" : ");
                    write_zero(out)?;
                    out.push(')');
                }
            }
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => match dialect {
            LoopDialect::Rust => {
                out.push_str("(if ");
                write_bool_expr_typed(out, cond, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(" { ");
                write_expr_mode(out, on_true, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(" } else { ");
                write_expr_mode(out, on_false, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(" })");
            }
            LoopDialect::Wgsl => {
                out.push_str("select(");
                write_expr_mode(out, on_false, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(", ");
                write_expr_mode(out, on_true, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(", ");
                write_bool_expr_typed(out, cond, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push(')');
            }
            _ => {
                out.push_str("((");
                write_bool_expr_typed(out, cond, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(") ? (");
                write_expr_mode(out, on_true, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str(") : (");
                write_expr_mode(out, on_false, dialect, mode, buf_dtypes, arena_offsets)?;
                out.push_str("))");
            }
        },
        LoopExpr::IsNan(arg) => {
            let f_mode = if mode == ComputeMode::F64 {
                ComputeMode::F64
            } else {
                ComputeMode::F32
            };
            match (mode, dialect) {
                (ComputeMode::F64, LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(").is_nan() { 1.0_f64 } else { 0.0_f64 })");
                }
                (ComputeMode::F64, _) => {
                    out.push_str("(isnan(");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? 1.0 : 0.0)");
                }
                (ComputeMode::Int(dt), LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(").is_nan() { ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(" } else { ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push_str(" })");
                }
                (ComputeMode::Int(dt), LoopDialect::Wgsl) => {
                    out.push_str("select(");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push_str(", ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(", (");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(" != ");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (ComputeMode::Int(dt), _) => {
                    out.push_str("(isnan(");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(" : ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push(')');
                }
                (ComputeMode::F32, LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(").is_nan() { 1.0_f32 } else { 0.0_f32 })");
                }
                (ComputeMode::F32, LoopDialect::Wgsl) => {
                    out.push_str("select(0.0, 1.0, (");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(" != ");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (ComputeMode::F32, _) => {
                    out.push_str("(isnan(");
                    write_expr_mode(out, arg, dialect, f_mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? 1.0f : 0.0f)");
                }
            }
        }
        LoopExpr::DequantI8 {
            val,
            scale,
            zero_point,
        } => match dialect {
            LoopDialect::Rust => {
                out.push_str("(((((");
                write_expr_mode(
                    out,
                    val,
                    dialect,
                    ComputeMode::F32,
                    buf_dtypes,
                    arena_offsets,
                )?;
                write!(out, ") as i32) - ({zero_point})) as f32) * ")?;
                write_f32_lit(out, *scale, dialect)?;
                out.push(')');
            }
            LoopDialect::Wgsl => {
                out.push_str("(f32(i32(");
                write_expr_mode(
                    out,
                    val,
                    dialect,
                    ComputeMode::F32,
                    buf_dtypes,
                    arena_offsets,
                )?;
                write!(out, ") - ({zero_point})) * ")?;
                write_f32_lit(out, *scale, dialect)?;
                out.push(')');
            }
            _ => {
                out.push_str("(((float)(((int)(");
                write_expr_mode(
                    out,
                    val,
                    dialect,
                    ComputeMode::F32,
                    buf_dtypes,
                    arena_offsets,
                )?;
                write!(out, ")) - ({zero_point}))) * ")?;
                write_f32_lit(out, *scale, dialect)?;
                out.push(')');
            }
        },
    }
    Ok(())
}

pub(super) fn write_top_loop_expr_for_dst(
    out: &mut String,
    expr: &LoopExpr,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    let mode = choose_compute_mode(dst_dt, expr, dialect, buf_dtypes);
    let start = out.len();
    write_cast_mode_for_store(out, mode, dst_dt, dialect, |o| {
        write_expr_mode(o, expr, dialect, mode, buf_dtypes, arena_offsets)
    })?;
    strip_outer_parens_from(out, start);
    Ok(())
}

fn write_loop_cond_typed(
    out: &mut String,
    cond: &LoopCond,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
) -> Result<()> {
    match cond {
        LoopCond::InBounds { expr, lo, hi } => match dialect {
            LoopDialect::Wgsl => {
                write!(out, "(i32({lo}) <= ")?;
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push_str(" && ");
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                write!(out, " < i32({hi}))")?;
            }
            _ => {
                write!(out, "({lo} <= ")?;
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                out.push_str(" && ");
                write_signed_index_typed(out, expr, dialect, buf_dtypes, arena_offsets)?;
                write!(out, " < {hi})")?;
            }
        },
        LoopCond::And(a, b) => {
            out.push('(');
            write_loop_cond_typed(out, a, dialect, buf_dtypes, arena_offsets)?;
            out.push_str(" && ");
            write_loop_cond_typed(out, b, dialect, buf_dtypes, arena_offsets)?;
            out.push(')');
        }
        LoopCond::NonZero(expr) => {
            write_bool_expr_typed(
                out,
                expr,
                dialect,
                ComputeMode::F32,
                buf_dtypes,
                arena_offsets,
            )?;
        }
    }
    Ok(())
}

/// Checks whether a slice of statements allocates any heap buffer (`len > STACK_ARENA_MAX_ELEMS`).
pub fn stmts_use_heap_alloc(stmts: &[LoopStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LoopStmt::Alloc { len, .. } => *len > STACK_ARENA_MAX_ELEMS,
        LoopStmt::For { body, .. } => stmts_use_heap_alloc(body),
        LoopStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_use_heap_alloc(then_body) || stmts_use_heap_alloc(else_body),
        _ => false,
    })
}

/// Checks whether a slice of statements emits any dense constant fill (needing `memcpy` in C99).
pub fn stmts_use_dense_const_fill(stmts: &[LoopStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LoopStmt::ConstFill { values, .. } => match values {
            ConstFillValues::Dense(v) => !v.is_empty(),
            ConstFillValues::DenseF64(v) => !v.is_empty(),
            ConstFillValues::DenseInt(v) => !v.is_empty(),
            _ => false,
        },
        LoopStmt::For { body, .. } => stmts_use_dense_const_fill(body),
        LoopStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_use_dense_const_fill(then_body) || stmts_use_dense_const_fill(else_body),
        _ => false,
    })
}

fn count_loop_stmt_stats(stmts: &[LoopStmt]) -> (usize, usize) {
    let mut dense_elems = 0usize;
    let mut stmt_count = 0usize;
    for stmt in stmts {
        stmt_count = stmt_count.saturating_add(1);
        match stmt {
            LoopStmt::ConstFill { values, .. } => {
                let n = match values {
                    ConstFillValues::Dense(v) => v.len(),
                    ConstFillValues::DenseF64(v) => v.len(),
                    ConstFillValues::DenseInt(v) => v.len(),
                    _ => 0,
                };
                dense_elems = dense_elems.saturating_add(n);
            }
            LoopStmt::For { body, .. } => {
                let (d, s) = count_loop_stmt_stats(body);
                dense_elems = dense_elems.saturating_add(d);
                stmt_count = stmt_count.saturating_add(s);
            }
            LoopStmt::If {
                then_body,
                else_body,
                ..
            } => {
                let (d1, s1) = count_loop_stmt_stats(then_body);
                let (d2, s2) = count_loop_stmt_stats(else_body);
                dense_elems = dense_elems.saturating_add(d1).saturating_add(d2);
                stmt_count = stmt_count.saturating_add(s1).saturating_add(s2);
            }
            _ => {}
        }
    }
    (dense_elems, stmt_count)
}

/// Estimates an initial `String` capacity for emitting source code from `loop_mod`.
pub fn estimate_loop_module_output_capacity(loop_mod: &LoopModule) -> usize {
    const MAX_OUTPUT_CAPACITY_ESTIMATE: usize = 256 * 1024 * 1024;
    let mut dense_elems = 0usize;
    let mut stmt_count = 0usize;
    for kernel in &loop_mod.kernels {
        let (d, s) = count_loop_stmt_stats(&kernel.body);
        dense_elems = dense_elems.saturating_add(d);
        stmt_count = stmt_count.saturating_add(s);
    }
    dense_elems
        .saturating_mul(18)
        .saturating_add(stmt_count.saturating_mul(128))
        .saturating_add(4096)
        .min(MAX_OUTPUT_CAPACITY_ESTIMATE)
}

pub(crate) fn write_const_elem_lit(
    out: &mut String,
    f32_val: Option<f32>,
    f64_val: Option<f64>,
    int_val: Option<i64>,
    dst_dt: LoopDType,
    dialect: LoopDialect,
) -> Result<()> {
    match dst_dt {
        LoopDType::F64 => {
            let v = f64_val.unwrap_or_else(|| f64::from(f32_val.unwrap_or(0.0)));
            if matches!(dialect, LoopDialect::Wgsl | LoopDialect::Msl) {
                write_f32_lit(out, v as f32, dialect)
            } else {
                write_f64_lit(out, v, dialect)
            }
        }
        LoopDType::F16 => {
            let v = f32_val.unwrap_or_else(|| f64_val.unwrap_or(0.0) as f32);
            match dialect {
                LoopDialect::Wgsl => {
                    write_wgsl_f32(out, v)?;
                    Ok(())
                }
                LoopDialect::Msl => {
                    out.push_str("half(");
                    write_c_f32(out, v)?;
                    out.push(')');
                    Ok(())
                }
                LoopDialect::Rust => {
                    write!(out, "0x{:04x}_u16", f32_to_f16_bits(v))?;
                    Ok(())
                }
                _ => {
                    write!(out, "0x{:04x}u", f32_to_f16_bits(v))?;
                    Ok(())
                }
            }
        }
        LoopDType::BF16 => {
            let v = f32_val.unwrap_or_else(|| f64_val.unwrap_or(0.0) as f32);
            match dialect {
                LoopDialect::Wgsl => {
                    write_wgsl_f32(out, v)?;
                    Ok(())
                }
                LoopDialect::Rust => {
                    write!(out, "0x{:04x}_u16", f32_to_bf16_bits(v))?;
                    Ok(())
                }
                _ => {
                    write!(out, "0x{:04x}u", f32_to_bf16_bits(v))?;
                    Ok(())
                }
            }
        }
        dt if dt.is_int() || dt == LoopDType::Bool => {
            let v = int_val.unwrap_or_else(|| f32_val.unwrap_or(0.0) as i64);
            write_int_lit(out, v, dt, dialect)
        }
        _ => write_f32_lit(out, f32_val.unwrap_or(0.0), dialect),
    }
}

fn write_dense_elem_range(
    out: &mut String,
    range: std::ops::Range<usize>,
    mut write_elem: impl FnMut(&mut String, usize) -> Result<()>,
) -> Result<()> {
    let start = range.start;
    for i in range {
        if i > start {
            out.push_str(", ");
        }
        write_elem(out, i)?;
    }
    Ok(())
}

fn emit_dense_rust_f32_bits_array(
    out: &mut String,
    indent: usize,
    dst: &str,
    vals: &[f32],
) -> Result<()> {
    let len = vals.len();
    if len == 0 {
        return Ok(());
    }
    let rust_bits_name = if dst == "_CF_BITS" {
        "_CF_CONST_BITS"
    } else {
        "_CF_BITS"
    };
    write_indent(out, indent);
    writeln!(out, "{{")?;
    write_indent(out, indent + 1);
    write!(out, "static {rust_bits_name}: [u32; {len}] = [")?;
    write_rust_f32_bits_array(out, vals);
    writeln!(out, "];")?;
    write_indent(out, indent + 1);
    writeln!(
        out,
        "for _ci in 0..{len} {{ {dst}[_ci] = \
         f32::from_bits({rust_bits_name}[_ci]); }}"
    )?;
    write_indent(out, indent);
    writeln!(out, "}}")?;
    Ok(())
}

struct ConstFillContext<'a> {
    indent: usize,
    dst: &'a str,
    dialect: LoopDialect,
    thread_var: &'a str,
    arena_offsets: Option<&'a WgslBufferRemap<'a>>,
    dense_const_fast_threshold: usize,
}

impl ConstFillContext<'_> {
    fn emit_dense_const_array(
        &self,
        out: &mut String,
        len: usize,
        dst_dt: LoopDType,
        mut write_range: impl FnMut(&mut String, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let indent = self.indent;
        let dst = self.dst;
        let dialect = self.dialect;
        let thread_var = self.thread_var;
        let ty = target_type_name(dst_dt, dialect);
        if matches!(dialect, LoopDialect::Wgsl) {
            const WGSL_CHUNK_ELEMS: usize = 1024;
            let (dst_buf, base_offset) = match self
                .arena_offsets
                .and_then(|r| r.arena)
                .and_then(|(arena_name, m)| m.get(dst).map(|&off| (arena_name, off)))
            {
                Some((arena_name, off)) => (arena_name, off),
                None => (dst, 0),
            };
            let tmp_name = if dst_buf == "_cf_data" {
                "_cf_const_data"
            } else {
                "_cf_data"
            };
            let mut offset = 0usize;
            while offset < len {
                let chunk_len = (len - offset).min(WGSL_CHUNK_ELEMS);
                let end = offset + chunk_len;
                write_indent(out, indent);
                if offset == 0 {
                    writeln!(out, "if ({thread_var} < {chunk_len}u) {{")?;
                } else {
                    writeln!(
                        out,
                        "if ({thread_var} >= {offset}u && {thread_var} < {end}u) {{"
                    )?;
                }
                write_indent(out, indent + 1);
                write!(
                    out,
                    "var {tmp_name}: array<{ty}, {chunk_len}> = array<{ty}, {chunk_len}>("
                )?;
                write_range(out, offset..end)?;
                writeln!(out, ");")?;
                write_indent(out, indent + 1);
                if base_offset == 0 && offset == 0 {
                    writeln!(out, "{dst_buf}[{thread_var}] = {tmp_name}[{thread_var}];")?;
                } else if base_offset == 0 {
                    writeln!(
                        out,
                        "{dst_buf}[{thread_var}] = {tmp_name}[{thread_var} - {offset}u];"
                    )?;
                } else if offset == 0 {
                    writeln!(
                        out,
                        "{dst_buf}[{base_offset}u + {thread_var}] = {tmp_name}[{thread_var}];"
                    )?;
                } else {
                    writeln!(
                        out,
                        "{dst_buf}[{base_offset}u + {thread_var}] = \
                         {tmp_name}[{thread_var} - {offset}u];"
                    )?;
                }
                write_indent(out, indent);
                writeln!(out, "}}")?;
                offset += chunk_len;
            }
            return Ok(());
        }
        let tmp_name = if dst == "_cf_data" {
            "_cf_const_data"
        } else {
            "_cf_data"
        };
        let rust_tmp_name = if dst == "_CF_DATA" {
            "_CF_CONST_DATA"
        } else {
            "_CF_DATA"
        };
        match dialect {
            LoopDialect::Rust => {
                write_indent(out, indent);
                writeln!(out, "{{")?;
                write_indent(out, indent + 1);
                write!(out, "static {rust_tmp_name}: [{ty}; {len}] = [")?;
                write_range(out, 0..len)?;
                writeln!(out, "];")?;
                write_indent(out, indent + 1);
                writeln!(out, "{dst}[..{len}].copy_from_slice(&{rust_tmp_name});")?;
                write_indent(out, indent);
                writeln!(out, "}}")?;
            }
            LoopDialect::C99 => {
                write_indent(out, indent);
                writeln!(out, "{{")?;
                write_indent(out, indent + 1);
                write!(out, "static const {ty} {tmp_name}[{len}] = {{ ")?;
                write_range(out, 0..len)?;
                writeln!(out, " }};")?;
                write_indent(out, indent + 1);
                writeln!(out, "memcpy({dst}, {tmp_name}, sizeof({tmp_name}));")?;
                write_indent(out, indent);
                writeln!(out, "}}")?;
            }
            LoopDialect::Msl => {
                const GPU_C_CHUNK_ELEMS: usize = 1024;
                let mut offset = 0usize;
                while offset < len {
                    let chunk_len = (len - offset).min(GPU_C_CHUNK_ELEMS);
                    let end = offset + chunk_len;
                    write_indent(out, indent);
                    writeln!(out, "{{")?;
                    write_indent(out, indent + 1);
                    write!(out, "const {ty} {tmp_name}[{chunk_len}] = {{ ")?;
                    write_range(out, offset..end)?;
                    writeln!(out, " }};")?;
                    write_indent(out, indent + 1);
                    if offset == 0 {
                        writeln!(
                            out,
                            "if ({thread_var} < {chunk_len}u) \
                             {{ {dst}[{thread_var}] = {tmp_name}[{thread_var}]; }}"
                        )?;
                    } else {
                        writeln!(
                            out,
                            "if ({thread_var} >= {offset}u && {thread_var} < {end}u) \
                             {{ {dst}[{thread_var}] = {tmp_name}[{thread_var} - {offset}u]; }}"
                        )?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                    offset += chunk_len;
                }
            }
            _ => {
                const GPU_C_CHUNK_ELEMS: usize = 1024;
                let stride = match dialect {
                    LoopDialect::OpenCl => "(int)get_global_size(0)",
                    _ => "blockDim.x * gridDim.x",
                };
                let mut offset = 0usize;
                while offset < len {
                    let chunk_len = (len - offset).min(GPU_C_CHUNK_ELEMS);
                    write_indent(out, indent);
                    writeln!(out, "{{")?;
                    write_indent(out, indent + 1);
                    write!(out, "const {ty} {tmp_name}[{chunk_len}] = {{ ")?;
                    write_range(out, offset..offset + chunk_len)?;
                    writeln!(out, " }};")?;
                    write_indent(out, indent + 1);
                    if offset == 0 {
                        writeln!(
                            out,
                            "for (int _ci = {thread_var}; _ci < {chunk_len}; \
                             _ci += {stride}) {{ {dst}[_ci] = {tmp_name}[_ci]; }}"
                        )?;
                    } else {
                        writeln!(
                            out,
                            "for (int _ci = {thread_var}; _ci < {chunk_len}; \
                             _ci += {stride}) {{ {dst}[{offset} + _ci] = {tmp_name}[_ci]; }}"
                        )?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                    offset += chunk_len;
                }
            }
        }
        Ok(())
    }

    fn emit_const_fill_elems(
        &self,
        out: &mut String,
        values: &ConstFillValues,
        dst_dt: LoopDType,
    ) -> Result<()> {
        let dialect = self.dialect;
        match values {
            ConstFillValues::Splat { value, len } => self.emit_const_splat_loop(out, *len, |buf| {
                write_const_elem_lit(buf, Some(*value), None, None, dst_dt, dialect)
            }),
            ConstFillValues::SplatF64 { value, len } => {
                self.emit_const_splat_loop(out, *len, |buf| {
                    write_const_elem_lit(buf, None, Some(*value), None, dst_dt, dialect)
                })
            }
            ConstFillValues::SplatInt { value, len } => {
                self.emit_const_splat_loop(out, *len, |buf| {
                    write_const_elem_lit(buf, None, None, Some(*value), dst_dt, dialect)
                })
            }
            ConstFillValues::Dense(vals)
                if dst_dt == LoopDType::F32 && vals.len() >= self.dense_const_fast_threshold =>
            {
                if dialect == LoopDialect::Rust {
                    emit_dense_rust_f32_bits_array(out, self.indent, self.dst, vals)
                } else {
                    self.emit_dense_const_array(out, vals.len(), dst_dt, |buf, range| {
                        if dialect == LoopDialect::Wgsl {
                            write_wgsl_f32_hex_array(buf, &vals[range]);
                        } else {
                            write_c_f32_hex_array(buf, &vals[range]);
                        }
                        Ok(())
                    })
                }
            }
            ConstFillValues::Dense(vals) => {
                self.emit_dense_const_array(out, vals.len(), dst_dt, |buf, range| {
                    write_dense_elem_range(buf, range, |b, i| {
                        write_const_elem_lit(b, Some(vals[i]), None, None, dst_dt, dialect)
                    })
                })
            }
            ConstFillValues::DenseF64(vals) => {
                self.emit_dense_const_array(out, vals.len(), dst_dt, |buf, range| {
                    write_dense_elem_range(buf, range, |b, i| {
                        write_const_elem_lit(b, None, Some(vals[i]), None, dst_dt, dialect)
                    })
                })
            }
            ConstFillValues::DenseInt(vals) => {
                self.emit_dense_const_array(out, vals.len(), dst_dt, |buf, range| {
                    write_dense_elem_range(buf, range, |b, i| {
                        write_const_elem_lit(b, None, None, Some(vals[i]), dst_dt, dialect)
                    })
                })
            }
        }
    }

    fn emit_const_splat_loop<F>(&self, out: &mut String, len: usize, write_lit: F) -> Result<()>
    where
        F: FnOnce(&mut String) -> Result<()>,
    {
        let indent = self.indent;
        let dst = self.dst;
        let thread_var = self.thread_var;
        write_indent(out, indent);
        match self.dialect {
            LoopDialect::Rust => {
                write!(out, "for _ci in 0..{len} {{ {dst}[_ci] = ")?;
            }
            LoopDialect::Wgsl => match self
                .arena_offsets
                .and_then(|r| r.arena)
                .and_then(|(arena_name, m)| m.get(dst).map(|&off| (arena_name, off)))
            {
                Some((arena_name, 0)) => {
                    write!(
                        out,
                        "if ({thread_var} < {len}u) {{ {arena_name}[{thread_var}] = "
                    )?;
                }
                Some((arena_name, off)) => {
                    write!(
                        out,
                        "if ({thread_var} < {len}u) {{ {arena_name}[{off}u + {thread_var}] = "
                    )?;
                }
                None => {
                    write!(out, "if ({thread_var} < {len}u) {{ {dst}[{thread_var}] = ")?;
                }
            },
            LoopDialect::Msl => {
                write!(out, "if ({thread_var} < {len}u) {{ {dst}[{thread_var}] = ")?;
            }
            LoopDialect::OpenCl => {
                write!(
                    out,
                    "for (int _ci = {thread_var}; _ci < {len}; \
                     _ci += (int)get_global_size(0)) {{ {dst}[_ci] = "
                )?;
            }
            LoopDialect::Cuda | LoopDialect::Hip => {
                write!(
                    out,
                    "for (int _ci = {thread_var}; _ci < {len}; \
                     _ci += blockDim.x * gridDim.x) {{ {dst}[_ci] = "
                )?;
            }
            LoopDialect::C99 => {
                write!(
                    out,
                    "for (int _ci = 0; _ci < {len}; ++_ci) {{ {dst}[_ci] = "
                )?;
            }
        }
        write_lit(out)?;
        writeln!(out, "; }}")?;
        Ok(())
    }
}

/// Emits a C-family statement (`C99`, `Cuda`, `Hip`, `Msl`, or `OpenCl`) from a typed [`LoopStmt`].
#[expect(clippy::too_many_arguments)]
pub fn emit_c_family_loop_stmt(
    out: &mut String,
    stmt: &LoopStmt,
    ret_name: &str,
    dialect: LoopDialect,
    thread_var: &str,
    indent: usize,
    map_outer_for_to_thread: bool,
    grid_stride_for: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    heap_allocs: Option<&mut Vec<String>>,
) -> Result<()> {
    emit_c_family_loop_stmt_with_threshold(
        out,
        stmt,
        &[ret_name],
        dialect,
        thread_var,
        indent,
        map_outer_for_to_thread,
        grid_stride_for,
        buf_dtypes,
        heap_allocs,
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
    )
}

/// C99-specific loop emission options threaded from [`crate::codegen::TargetConfig`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct C99LoopEmitOptions {
    pub enable_openmp: bool,
}

fn stmts_contain_for(stmts: &[LoopStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LoopStmt::For { .. } | LoopStmt::TiledGemm(_) => true,
        LoopStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_contain_for(then_body) || stmts_contain_for(else_body),
        _ => false,
    })
}

fn is_c99_loop_body_pragma_safe(body: &[LoopStmt], ret_names: &[&str]) -> bool {
    fn check_stmts<'a>(
        stmts: &'a [LoopStmt],
        ret_names: &[&str],
        local_scalars: &mut HashSet<&'a str>,
    ) -> bool {
        for stmt in stmts {
            match stmt {
                LoopStmt::Call { .. } | LoopStmt::TiledGemm(_) => return false,
                LoopStmt::Alloc { name, len } => {
                    if !ret_names.contains(&name.as_str()) && (*len).max(1) > STACK_ARENA_MAX_ELEMS
                    {
                        return false;
                    }
                }
                LoopStmt::LetScalar { name, .. } => {
                    local_scalars.insert(name.as_str());
                }
                LoopStmt::SetScalar { name, .. } => {
                    if !local_scalars.contains(name.as_str()) {
                        return false;
                    }
                }
                LoopStmt::For { body, .. } => {
                    let mut nested = local_scalars.clone();
                    if !check_stmts(body, ret_names, &mut nested) {
                        return false;
                    }
                }
                LoopStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    let mut then_locals = local_scalars.clone();
                    if !check_stmts(then_body, ret_names, &mut then_locals) {
                        return false;
                    }
                    let mut else_locals = local_scalars.clone();
                    if !check_stmts(else_body, ret_names, &mut else_locals) {
                        return false;
                    }
                }
                LoopStmt::Comment(_) | LoopStmt::ConstFill { .. } | LoopStmt::Assign { .. } => {}
            }
        }
        true
    }
    let mut local_scalars = HashSet::new();
    check_stmts(body, ret_names, &mut local_scalars)
}

fn write_c99_unroll_pragma(out: &mut String, indent: usize, unroll: usize) -> Result<()> {
    writeln!(out, "#if defined(__clang__)")?;
    write_indent(out, indent);
    writeln!(out, "#pragma clang loop unroll_count({unroll})")?;
    writeln!(out, "#elif defined(__GNUC__)")?;
    write_indent(out, indent);
    writeln!(out, "#pragma GCC unroll {unroll}")?;
    writeln!(out, "#endif")?;
    Ok(())
}

pub(super) fn write_c99_omp_or_unroll_pragma(
    out: &mut String,
    indent: usize,
    omp_pragma: &str,
    unroll: usize,
) -> Result<()> {
    writeln!(out, "#ifdef _OPENMP")?;
    write_indent(out, indent);
    writeln!(out, "{omp_pragma}")?;
    if unroll > 1 {
        writeln!(out, "#elif defined(__clang__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma clang loop unroll_count({unroll})")?;
        writeln!(out, "#elif defined(__GNUC__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma GCC unroll {unroll}")?;
    }
    writeln!(out, "#endif")?;
    Ok(())
}

struct CFamilyLoopEmitter<'a> {
    ret_names: &'a [&'a str],
    dialect: LoopDialect,
    thread_var: &'a str,
    buf_dtypes: &'a IndexMap<String, LoopDType>,
    heap_allocs: Option<&'a mut Vec<String>>,
    dense_const_fast_threshold: usize,
    c99_opts: C99LoopEmitOptions,
    in_parallel_region: bool,
}

impl CFamilyLoopEmitter<'_> {
    fn emit_stmt(
        &mut self,
        out: &mut String,
        stmt: &LoopStmt,
        indent: usize,
        map_outer_for_to_thread: bool,
        grid_stride_for: bool,
    ) -> Result<()> {
        let dialect = self.dialect;
        let thread_var = self.thread_var;
        let buf_dtypes = self.buf_dtypes;
        match stmt {
            LoopStmt::Comment(c) => {
                let safe = sanitize_comment(c);
                write_indent(out, indent);
                writeln!(out, "// {safe}")?;
            }
            LoopStmt::Alloc { name, len } if !self.ret_names.contains(&name.as_str()) => {
                let alloc_len = (*len).max(1);
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                let ty = target_type_name(dt, dialect);
                write_indent(out, indent);
                if matches!(dialect, LoopDialect::C99) && alloc_len > STACK_ARENA_MAX_ELEMS {
                    writeln!(
                        out,
                        "{ty}* {name} = ({ty}*)calloc({alloc_len}u, sizeof({ty}));"
                    )?;
                    if let Some(track) = self.heap_allocs.as_deref_mut() {
                        track.push(name.clone());
                    }
                } else {
                    writeln!(out, "{ty} {name}[{alloc_len}] = {{0}};")?;
                }
            }
            LoopStmt::Alloc { .. } => {}
            LoopStmt::ConstFill { dst, values } => {
                let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
                ConstFillContext {
                    indent,
                    dst,
                    dialect,
                    thread_var,
                    arena_offsets: None,
                    dense_const_fast_threshold: self.dense_const_fast_threshold,
                }
                .emit_const_fill_elems(out, values, dt)?;
            }
            LoopStmt::LetScalar { name, init } => {
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                let ty = target_type_name(dt, dialect);
                write_indent(out, indent);
                write!(out, "{ty} {name} = ")?;
                write_top_loop_expr_for_dst(out, init, dt, dialect, buf_dtypes, None)?;
                writeln!(out, ";")?;
            }
            LoopStmt::SetScalar { name, expr } => {
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                write_indent(out, indent);
                write!(out, "{name} = ")?;
                write_top_loop_expr_for_dst(out, expr, dt, dialect, buf_dtypes, None)?;
                writeln!(out, ";")?;
            }
            LoopStmt::For {
                var,
                lower,
                upper,
                step,
                parallel,
                vectorized,
                unroll,
                body,
            } => {
                let st = (*step).max(1);
                if *unroll > 1 && matches!(dialect, LoopDialect::Cuda) {
                    write_indent(out, indent);
                    writeln!(out, "#pragma unroll {unroll}")?;
                }
                if grid_stride_for {
                    write_indent(out, indent);
                    if st > 1 || *lower > 0 {
                        writeln!(
                            out,
                            "for (int {var} = {lower} + {thread_var} * {st}; \
                             {var} < {upper}; {var} += blockDim.x * gridDim.x * {st}) {{"
                        )?;
                    } else {
                        writeln!(
                            out,
                            "for (int {var} = {thread_var}; {var} < {upper}; \
                             {var} += blockDim.x * gridDim.x) {{"
                        )?;
                    }
                    for inner in body {
                        self.emit_stmt(out, inner, indent + 1, false, false)?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                } else if map_outer_for_to_thread {
                    let idx_ty = if matches!(dialect, LoopDialect::Msl) {
                        "uint"
                    } else {
                        "const int"
                    };
                    if st > 1 || *lower > 0 {
                        write_indent(out, indent);
                        writeln!(out, "if ({lower} + {thread_var} * {st} < {upper}) {{")?;
                        write_indent(out, indent + 1);
                        writeln!(out, "{idx_ty} {var} = {lower} + {thread_var} * {st};")?;
                    } else {
                        write_indent(out, indent);
                        writeln!(out, "if ({thread_var} < {upper}) {{")?;
                        write_indent(out, indent + 1);
                        writeln!(out, "{idx_ty} {var} = {thread_var};")?;
                    }
                    for inner in body {
                        self.emit_stmt(out, inner, indent + 1, false, false)?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                } else {
                    let mut entered_parallel = false;
                    if matches!(dialect, LoopDialect::C99) {
                        let body_safe = is_c99_loop_body_pragma_safe(body, self.ret_names);
                        let is_innermost = !stmts_contain_for(body);
                        let emit_omp_parallel = self.c99_opts.enable_openmp
                            && !self.in_parallel_region
                            && *parallel
                            && body_safe;
                        let emit_omp_simd = !emit_omp_parallel
                            && self.c99_opts.enable_openmp
                            && *vectorized
                            && is_innermost
                            && body_safe;
                        if emit_omp_parallel {
                            write_c99_omp_or_unroll_pragma(
                                out,
                                indent,
                                "#pragma omp parallel for schedule(static) \
                                 if(cf_num_threads != 1) num_threads(cf_num_threads)",
                                *unroll,
                            )?;
                            entered_parallel = true;
                        } else if emit_omp_simd {
                            write_c99_omp_or_unroll_pragma(
                                out,
                                indent,
                                "#pragma omp simd",
                                *unroll,
                            )?;
                        } else if *unroll > 1 {
                            write_c99_unroll_pragma(out, indent, *unroll)?;
                        }
                    }
                    write_indent(out, indent);
                    writeln!(
                        out,
                        "for (int {var} = {lower}; {var} < {upper}; {var} += {st}) {{"
                    )?;
                    let prev_in_parallel = self.in_parallel_region;
                    if entered_parallel {
                        self.in_parallel_region = true;
                    }
                    let body_res = (|| -> Result<()> {
                        for inner in body {
                            self.emit_stmt(out, inner, indent + 1, false, false)?;
                        }
                        Ok(())
                    })();
                    self.in_parallel_region = prev_in_parallel;
                    body_res?;
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                }
            }
            LoopStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                write_indent(out, indent);
                out.push_str("if (");
                write_loop_cond_typed(out, cond, dialect, buf_dtypes, None)?;
                writeln!(out, ") {{")?;
                for inner in then_body {
                    self.emit_stmt(out, inner, indent + 1, false, false)?;
                }
                if !else_body.is_empty() {
                    write_indent(out, indent);
                    writeln!(out, "}} else {{")?;
                    for inner in else_body {
                        self.emit_stmt(out, inner, indent + 1, false, false)?;
                    }
                }
                write_indent(out, indent);
                writeln!(out, "}}")?;
            }
            LoopStmt::Assign { dst, index, expr } => {
                let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
                write_indent(out, indent);
                out.push_str(dst);
                out.push('[');
                write_index_expr_typed(out, index, dialect, buf_dtypes, None)?;
                out.push_str("] = ");
                write_top_loop_expr_for_dst(out, expr, dt, dialect, buf_dtypes, None)?;
                writeln!(out, ";")?;
            }
            LoopStmt::Call {
                callee, args, dst, ..
            } => {
                write_indent(out, indent);
                write!(out, "{callee}(")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(arg);
                }
                if !args.is_empty() {
                    out.push_str(", ");
                }
                writeln!(out, "{dst});")?;
            }
            LoopStmt::TiledGemm(g) => {
                if matches!(dialect, LoopDialect::C99) {
                    super::loop_gemm::emit_c99_tiled_gemm(
                        out,
                        g,
                        indent,
                        buf_dtypes,
                        self.c99_opts,
                        self.in_parallel_region,
                    )?;
                } else {
                    super::loop_gemm::emit_gpu_c_tiled_gemm(
                        out, g, dialect, 64, indent, buf_dtypes,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn emit_c_family_loop_stmt_with_threshold(
    out: &mut String,
    stmt: &LoopStmt,
    ret_names: &[&str],
    dialect: LoopDialect,
    thread_var: &str,
    indent: usize,
    map_outer_for_to_thread: bool,
    grid_stride_for: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    heap_allocs: Option<&mut Vec<String>>,
    dense_const_fast_threshold: usize,
) -> Result<()> {
    emit_c_family_loop_stmt_with_options(
        out,
        stmt,
        ret_names,
        dialect,
        thread_var,
        indent,
        map_outer_for_to_thread,
        grid_stride_for,
        buf_dtypes,
        heap_allocs,
        dense_const_fast_threshold,
        C99LoopEmitOptions::default(),
    )
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn emit_c_family_loop_stmt_with_options(
    out: &mut String,
    stmt: &LoopStmt,
    ret_names: &[&str],
    dialect: LoopDialect,
    thread_var: &str,
    indent: usize,
    map_outer_for_to_thread: bool,
    grid_stride_for: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    heap_allocs: Option<&mut Vec<String>>,
    dense_const_fast_threshold: usize,
    c99_opts: C99LoopEmitOptions,
) -> Result<()> {
    let mut emitter = CFamilyLoopEmitter {
        ret_names,
        dialect,
        thread_var,
        buf_dtypes,
        heap_allocs,
        dense_const_fast_threshold,
        c99_opts,
        in_parallel_region: false,
    };
    emitter.emit_stmt(out, stmt, indent, map_outer_for_to_thread, grid_stride_for)
}

/// Emits standalone Rust statements from a typed [`LoopStmt`].
pub fn emit_rust_loop_stmt(
    stmt: &LoopStmt,
    ret_name: &str,
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
    out: &mut String,
) -> Result<()> {
    emit_rust_loop_stmt_with_threshold(
        stmt,
        &[ret_name],
        indent,
        buf_dtypes,
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
        out,
    )
}

pub(crate) fn emit_rust_loop_stmt_with_threshold(
    stmt: &LoopStmt,
    ret_names: &[&str],
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
    dense_const_fast_threshold: usize,
    out: &mut String,
) -> Result<()> {
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            write_indent(out, indent);
            writeln!(out, "// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if !ret_names.contains(&name.as_str()) => {
            let alloc_len = (*len).max(1);
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let zero = target_zero_lit(dt, LoopDialect::Rust);
            write_indent(out, indent);
            if alloc_len > STACK_ARENA_MAX_ELEMS {
                writeln!(out, "let mut {name} = vec![{zero}; {alloc_len}];")?;
            } else {
                writeln!(out, "let mut {name} = [{zero}; {alloc_len}];")?;
            }
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            ConstFillContext {
                indent,
                dst,
                dialect: LoopDialect::Rust,
                thread_var: "",
                arena_offsets: None,
                dense_const_fast_threshold,
            }
            .emit_const_fill_elems(out, values, dt)?;
        }
        LoopStmt::LetScalar { name, init } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, LoopDialect::Rust);
            write_indent(out, indent);
            write!(out, "let mut {name}: {ty} = ")?;
            write_top_loop_expr_for_dst(out, init, dt, LoopDialect::Rust, buf_dtypes, None)?;
            writeln!(out, ";")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            write_indent(out, indent);
            write!(out, "{name} = ")?;
            write_top_loop_expr_for_dst(out, expr, dt, LoopDialect::Rust, buf_dtypes, None)?;
            writeln!(out, ";")?;
        }
        LoopStmt::For {
            var,
            lower,
            upper,
            step,
            parallel,
            vectorized,
            unroll,
            body,
        } => {
            if *parallel {
                write_indent(out, indent);
                writeln!(out, "// [parallel]")?;
            }
            if *vectorized {
                write_indent(out, indent);
                writeln!(out, "// [vectorize]")?;
            }
            if *unroll > 1 {
                write_indent(out, indent);
                writeln!(out, "// [unroll({unroll})]")?;
            }
            write_indent(out, indent);
            if *step <= 1 {
                writeln!(out, "for {var} in {lower}..{upper} {{")?;
            } else {
                writeln!(out, "for {var} in ({lower}..{upper}).step_by({step}) {{")?;
            }
            for inner in body {
                emit_rust_loop_stmt_with_threshold(
                    inner,
                    ret_names,
                    indent + 1,
                    buf_dtypes,
                    dense_const_fast_threshold,
                    out,
                )?;
            }
            write_indent(out, indent);
            writeln!(out, "}}")?;
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            write_indent(out, indent);
            out.push_str("if ");
            let start = out.len();
            write_loop_cond_typed(out, cond, LoopDialect::Rust, buf_dtypes, None)?;
            strip_outer_parens_from(out, start);
            writeln!(out, " {{")?;
            for inner in then_body {
                emit_rust_loop_stmt_with_threshold(
                    inner,
                    ret_names,
                    indent + 1,
                    buf_dtypes,
                    dense_const_fast_threshold,
                    out,
                )?;
            }
            if !else_body.is_empty() {
                write_indent(out, indent);
                writeln!(out, "}} else {{")?;
                for inner in else_body {
                    emit_rust_loop_stmt_with_threshold(
                        inner,
                        ret_names,
                        indent + 1,
                        buf_dtypes,
                        dense_const_fast_threshold,
                        out,
                    )?;
                }
            }
            write_indent(out, indent);
            writeln!(out, "}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            write_indent(out, indent);
            out.push_str(dst);
            out.push('[');
            write_index_expr_typed(out, index, LoopDialect::Rust, buf_dtypes, None)?;
            out.push_str("] = ");
            write_top_loop_expr_for_dst(out, expr, dt, LoopDialect::Rust, buf_dtypes, None)?;
            writeln!(out, ";")?;
        }
        LoopStmt::Call {
            callee, args, dst, ..
        } => {
            write_indent(out, indent);
            write!(out, "{dst} = {callee}(")?;
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push('&');
                out.push_str(arg);
            }
            writeln!(out, ");")?;
        }
        LoopStmt::TiledGemm(g) => {
            super::loop_gemm::emit_rust_tiled_gemm(out, g, indent, buf_dtypes, None)?;
        }
    }
    Ok(())
}

/// Emits WebGPU WGSL statements from a typed [`LoopStmt`].
pub fn emit_wgsl_loop_stmt(
    stmt: &LoopStmt,
    ret_name: &str,
    indent: usize,
    map_outer_to_gid: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
    out: &mut String,
) -> Result<()> {
    let remap = arena_offsets.map(|arena| WgslBufferRemap {
        arena: Some(arena),
        consts: None,
    });
    emit_wgsl_loop_stmt_with_threshold(
        stmt,
        &[ret_name],
        indent,
        map_outer_to_gid,
        buf_dtypes,
        remap.as_ref(),
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
        out,
    )
}

struct WgslLoopEmitter<'a> {
    ret_names: &'a [&'a str],
    buf_dtypes: &'a IndexMap<String, LoopDType>,
    arena_offsets: Option<&'a WgslBufferRemap<'a>>,
    dense_const_fast_threshold: usize,
}

impl WgslLoopEmitter<'_> {
    fn emit_stmt(
        &self,
        stmt: &LoopStmt,
        indent: usize,
        map_outer_to_gid: bool,
        out: &mut String,
    ) -> Result<()> {
        let buf_dtypes = self.buf_dtypes;
        let arena_offsets = self.arena_offsets;
        match stmt {
            LoopStmt::Comment(c) => {
                let safe = sanitize_comment(c);
                write_indent(out, indent);
                writeln!(out, "// {safe}")?;
            }
            LoopStmt::Alloc { name, len }
                if !self.ret_names.contains(&name.as_str())
                    && !arena_offsets
                        .and_then(|r| r.arena)
                        .is_some_and(|(_, m)| m.contains_key(name.as_str()))
                    && !arena_offsets
                        .and_then(|r| r.consts)
                        .is_some_and(|(_, m)| m.contains_key(name.as_str())) =>
            {
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                let ty = target_type_name(dt, LoopDialect::Wgsl);
                write_indent(out, indent);
                writeln!(out, "var {name}: array<{ty}, {len}>;")?;
            }
            LoopStmt::Alloc { .. } => {}
            LoopStmt::ConstFill { dst, values } => {
                let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
                ConstFillContext {
                    indent,
                    dst,
                    dialect: LoopDialect::Wgsl,
                    thread_var: "gid.x",
                    arena_offsets,
                    dense_const_fast_threshold: self.dense_const_fast_threshold,
                }
                .emit_const_fill_elems(out, values, dt)?;
            }
            LoopStmt::LetScalar { name, init } => {
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                let ty = target_type_name(dt, LoopDialect::Wgsl);
                write_indent(out, indent);
                write!(out, "var {name}: {ty} = ")?;
                write_top_loop_expr_for_dst(
                    out,
                    init,
                    dt,
                    LoopDialect::Wgsl,
                    buf_dtypes,
                    arena_offsets,
                )?;
                writeln!(out, ";")?;
            }
            LoopStmt::SetScalar { name, expr } => {
                let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
                write_indent(out, indent);
                write!(out, "{name} = ")?;
                write_top_loop_expr_for_dst(
                    out,
                    expr,
                    dt,
                    LoopDialect::Wgsl,
                    buf_dtypes,
                    arena_offsets,
                )?;
                writeln!(out, ";")?;
            }
            LoopStmt::For {
                var,
                lower,
                upper,
                step,
                body,
                ..
            } => {
                let st = (*step).max(1);
                if map_outer_to_gid && *lower == 0 && st == 1 {
                    write_indent(out, indent);
                    writeln!(out, "if (gid.x < {upper}u) {{")?;
                    write_indent(out, indent + 1);
                    writeln!(out, "let {var}: u32 = gid.x;")?;
                    for inner in body {
                        self.emit_stmt(inner, indent + 1, false, out)?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                } else {
                    write_indent(out, indent);
                    writeln!(
                        out,
                        "for (var {var}: u32 = {lower}u; {var} < {upper}u; \
                         {var} = {var} + {st}u) {{"
                    )?;
                    for inner in body {
                        self.emit_stmt(inner, indent + 1, false, out)?;
                    }
                    write_indent(out, indent);
                    writeln!(out, "}}")?;
                }
            }
            LoopStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                write_indent(out, indent);
                out.push_str("if (");
                write_loop_cond_typed(out, cond, LoopDialect::Wgsl, buf_dtypes, arena_offsets)?;
                writeln!(out, ") {{")?;
                for inner in then_body {
                    self.emit_stmt(inner, indent + 1, false, out)?;
                }
                if !else_body.is_empty() {
                    write_indent(out, indent);
                    writeln!(out, "}} else {{")?;
                    for inner in else_body {
                        self.emit_stmt(inner, indent + 1, false, out)?;
                    }
                }
                write_indent(out, indent);
                writeln!(out, "}}")?;
            }
            LoopStmt::Assign { dst, index, expr } => {
                let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
                write_indent(out, indent);
                write_wgsl_buf_access(out, dst, arena_offsets, |o| {
                    write_index_expr_typed(o, index, LoopDialect::Wgsl, buf_dtypes, arena_offsets)
                })?;
                out.push_str(" = ");
                write_top_loop_expr_for_dst(
                    out,
                    expr,
                    dt,
                    LoopDialect::Wgsl,
                    buf_dtypes,
                    arena_offsets,
                )?;
                writeln!(out, ";")?;
            }
            LoopStmt::Call {
                callee, args, dst, ..
            } => {
                write_indent(out, indent);
                write!(out, "// Unsupported nested call @{callee}(")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(arg);
                }
                writeln!(out, ") -> {dst}")?;
            }
            LoopStmt::TiledGemm(g) => {
                super::loop_gemm::emit_wgsl_tiled_gemm(
                    out,
                    g,
                    64,
                    "cf_sh_lhs",
                    "cf_sh_rhs",
                    indent,
                    buf_dtypes,
                    arena_offsets,
                )?;
            }
        }
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn emit_wgsl_loop_stmt_with_threshold(
    stmt: &LoopStmt,
    ret_names: &[&str],
    indent: usize,
    map_outer_to_gid: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&WgslBufferRemap<'_>>,
    dense_const_fast_threshold: usize,
    out: &mut String,
) -> Result<()> {
    let emitter = WgslLoopEmitter {
        ret_names,
        buf_dtypes,
        arena_offsets,
        dense_const_fast_threshold,
    };
    emitter.emit_stmt(stmt, indent, map_outer_to_gid, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_DIALECTS: [LoopDialect; 7] = [
        LoopDialect::C99,
        LoopDialect::Cuda,
        LoopDialect::Hip,
        LoopDialect::Msl,
        LoopDialect::OpenCl,
        LoopDialect::Rust,
        LoopDialect::Wgsl,
    ];

    const ALL_UNARY_OPS: [UnaryLoopOp; 16] = [
        UnaryLoopOp::Neg,
        UnaryLoopOp::Abs,
        UnaryLoopOp::Exp,
        UnaryLoopOp::Log,
        UnaryLoopOp::Tanh,
        UnaryLoopOp::Sqrt,
        UnaryLoopOp::Rsqrt,
        UnaryLoopOp::Sin,
        UnaryLoopOp::Cos,
        UnaryLoopOp::Logistic,
        UnaryLoopOp::Floor,
        UnaryLoopOp::Ceil,
        UnaryLoopOp::Trunc,
        UnaryLoopOp::RoundNearestEven,
        UnaryLoopOp::Sign,
        UnaryLoopOp::BitNot,
    ];

    const ALL_BINARY_OPS: [BinaryLoopOp; 10] = [
        BinaryLoopOp::Add,
        BinaryLoopOp::Sub,
        BinaryLoopOp::Mul,
        BinaryLoopOp::Div,
        BinaryLoopOp::Max,
        BinaryLoopOp::Min,
        BinaryLoopOp::Pow,
        BinaryLoopOp::BitAnd,
        BinaryLoopOp::BitOr,
        BinaryLoopOp::BitXor,
    ];

    fn render_expr(expr: &LoopExpr, dialect: LoopDialect, mode: ComputeMode) -> Result<String> {
        let mut out = String::new();
        let dtypes = IndexMap::new();
        write_expr_mode(&mut out, expr, dialect, mode, &dtypes, None)?;
        Ok(out)
    }

    fn unary_var(op: UnaryLoopOp) -> LoopExpr {
        LoopExpr::Unary {
            op,
            arg: Box::new(LoopExpr::Var("x".to_string())),
        }
    }

    fn binary_vars(op: BinaryLoopOp) -> LoopExpr {
        LoopExpr::Binary {
            op,
            lhs: Box::new(LoopExpr::Var("a".to_string())),
            rhs: Box::new(LoopExpr::Var("b".to_string())),
        }
    }

    #[test]
    fn test_unary_ops_f32_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_UNARY_OPS {
                let got = render_expr(&unary_var(op), dialect, ComputeMode::F32)?;
                let expected = match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => "(-(x))",
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => "(x).abs()",
                    (UnaryLoopOp::Abs, LoopDialect::Wgsl) => "abs(x)",
                    (UnaryLoopOp::Abs, _) => "fabsf(x)",
                    (UnaryLoopOp::Exp, LoopDialect::Rust) => "(x).exp()",
                    (UnaryLoopOp::Exp, LoopDialect::Wgsl) => "exp(x)",
                    (UnaryLoopOp::Exp, _) => "expf(x)",
                    (UnaryLoopOp::Log, LoopDialect::Rust) => "(x).ln()",
                    (UnaryLoopOp::Log, LoopDialect::Wgsl) => "log(x)",
                    (UnaryLoopOp::Log, _) => "logf(x)",
                    (UnaryLoopOp::Tanh, LoopDialect::Rust) => "(x).tanh()",
                    (UnaryLoopOp::Tanh, LoopDialect::Wgsl) => "tanh(x)",
                    (UnaryLoopOp::Tanh, _) => "tanhf(x)",
                    (UnaryLoopOp::Sqrt, LoopDialect::Rust) => "(x).sqrt()",
                    (UnaryLoopOp::Sqrt, LoopDialect::Wgsl) => "sqrt(x)",
                    (UnaryLoopOp::Sqrt, _) => "sqrtf(x)",
                    (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => "(1.0_f32 / (x).sqrt())",
                    (UnaryLoopOp::Rsqrt, LoopDialect::Wgsl) => "(1.0 / sqrt(x))",
                    (UnaryLoopOp::Rsqrt, _) => "(1.0f / sqrtf(x))",
                    (UnaryLoopOp::Sin, LoopDialect::Rust) => "(x).sin()",
                    (UnaryLoopOp::Sin, LoopDialect::Wgsl) => "sin(x)",
                    (UnaryLoopOp::Sin, _) => "sinf(x)",
                    (UnaryLoopOp::Cos, LoopDialect::Rust) => "(x).cos()",
                    (UnaryLoopOp::Cos, LoopDialect::Wgsl) => "cos(x)",
                    (UnaryLoopOp::Cos, _) => "cosf(x)",
                    (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                        "(1.0_f32 / (1.0_f32 + (-(x)).exp()))"
                    }
                    (UnaryLoopOp::Logistic, LoopDialect::Wgsl) => "(1.0 / (1.0 + exp(-(x))))",
                    (UnaryLoopOp::Logistic, _) => "(1.0f / (1.0f + expf(-(x))))",
                    (UnaryLoopOp::Floor, LoopDialect::Rust) => "(x).floor()",
                    (UnaryLoopOp::Floor, LoopDialect::Wgsl) => "floor(x)",
                    (UnaryLoopOp::Floor, _) => "floorf(x)",
                    (UnaryLoopOp::Ceil, LoopDialect::Rust) => "(x).ceil()",
                    (UnaryLoopOp::Ceil, LoopDialect::Wgsl) => "ceil(x)",
                    (UnaryLoopOp::Ceil, _) => "ceilf(x)",
                    (UnaryLoopOp::Trunc, LoopDialect::Rust) => "(x).trunc()",
                    (
                        UnaryLoopOp::Trunc,
                        LoopDialect::Wgsl | LoopDialect::Msl | LoopDialect::OpenCl,
                    ) => "trunc(x)",
                    (UnaryLoopOp::Trunc, _) => "truncf(x)",
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => "(x).round_ties_even()",
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Wgsl) => "round(x)",
                    (UnaryLoopOp::RoundNearestEven, _) => "cf_round_ties_even_f32(x)",
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                        "(if (x) > 0.0_f32 { 1.0_f32 } else if (x) < 0.0_f32 { -1.0_f32 } \
                         else { 0.0_f32 })"
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
                        "select(select(0.0, -1.0, (x) < 0.0), 1.0, (x) > 0.0)"
                    }
                    (UnaryLoopOp::Sign, _) => {
                        "(((x) > 0.0f) ? 1.0f : (((x) < 0.0f) ? -1.0f : 0.0f))"
                    }
                    (UnaryLoopOp::BitNot, LoopDialect::Rust) => "((!(x as i32)) as f32)",
                    (UnaryLoopOp::BitNot, LoopDialect::Wgsl) => "f32(~i32(x))",
                    (UnaryLoopOp::BitNot, _) => "((float)(~(int32_t)(x)))",
                };
                assert_eq!(got, expected, "F32 unary {op:?} on {dialect:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_unary_ops_f64_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_UNARY_OPS {
                let got = render_expr(&unary_var(op), dialect, ComputeMode::F64)?;
                let expected = match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => "(-(x))",
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => "(x).abs()",
                    (UnaryLoopOp::Abs, _) => "fabs(x)",
                    (UnaryLoopOp::Exp, LoopDialect::Rust) => "(x).exp()",
                    (UnaryLoopOp::Exp, _) => "exp(x)",
                    (UnaryLoopOp::Log, LoopDialect::Rust) => "(x).ln()",
                    (UnaryLoopOp::Log, _) => "log(x)",
                    (UnaryLoopOp::Tanh, LoopDialect::Rust) => "(x).tanh()",
                    (UnaryLoopOp::Tanh, _) => "tanh(x)",
                    (UnaryLoopOp::Sqrt, LoopDialect::Rust) => "(x).sqrt()",
                    (UnaryLoopOp::Sqrt, _) => "sqrt(x)",
                    (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => "(1.0_f64 / (x).sqrt())",
                    (UnaryLoopOp::Rsqrt, _) => "(1.0 / sqrt(x))",
                    (UnaryLoopOp::Sin, LoopDialect::Rust) => "(x).sin()",
                    (UnaryLoopOp::Sin, _) => "sin(x)",
                    (UnaryLoopOp::Cos, LoopDialect::Rust) => "(x).cos()",
                    (UnaryLoopOp::Cos, _) => "cos(x)",
                    (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                        "(1.0_f64 / (1.0_f64 + (-(x)).exp()))"
                    }
                    (UnaryLoopOp::Logistic, _) => "(1.0 / (1.0 + exp(-(x))))",
                    (UnaryLoopOp::Floor, LoopDialect::Rust) => "(x).floor()",
                    (UnaryLoopOp::Floor, _) => "floor(x)",
                    (UnaryLoopOp::Ceil, LoopDialect::Rust) => "(x).ceil()",
                    (UnaryLoopOp::Ceil, _) => "ceil(x)",
                    (UnaryLoopOp::Trunc, LoopDialect::Rust) => "(x).trunc()",
                    (UnaryLoopOp::Trunc, _) => "trunc(x)",
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => "(x).round_ties_even()",
                    (UnaryLoopOp::RoundNearestEven, _) => "cf_round_ties_even_f64(x)",
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                        "(if (x) > 0.0_f64 { 1.0_f64 } else if (x) < 0.0_f64 { -1.0_f64 } \
                         else { 0.0_f64 })"
                    }
                    (UnaryLoopOp::Sign, _) => "(((x) > 0.0) ? 1.0 : (((x) < 0.0) ? -1.0 : 0.0))",
                    (UnaryLoopOp::BitNot, LoopDialect::Rust) => "((!(x as i32)) as f64)",
                    (UnaryLoopOp::BitNot, LoopDialect::Wgsl) => "f32(~i32(x))",
                    (UnaryLoopOp::BitNot, _) => "((double)(~(int32_t)(x)))",
                };
                assert_eq!(got, expected, "F64 unary {op:?} on {dialect:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_unary_ops_int_and_bool_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_UNARY_OPS {
                let got_i32 =
                    render_expr(&unary_var(op), dialect, ComputeMode::Int(LoopDType::I32))?;
                let expected_i32 = match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => "(-(x))".to_string(),
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => "(x).abs()".to_string(),
                    (UnaryLoopOp::Abs, LoopDialect::Wgsl) => "abs(x)".to_string(),
                    (UnaryLoopOp::Abs, _) => {
                        let ty = target_type_name(LoopDType::I32, dialect);
                        format!("((x) < 0 ? ({ty})(-(x)) : (x))")
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                        "(if (x) > 0_i32 { 1_i32 } else if (x) < 0_i32 { -1_i32 } \
                         else { 0_i32 })"
                            .to_string()
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
                        "select(select(i32(0), i32(-1), (x) < i32(0)), i32(1), (x) > i32(0))"
                            .to_string()
                    }
                    (UnaryLoopOp::Sign, _) => {
                        let ty = target_type_name(LoopDType::I32, dialect);
                        format!(
                            "(((x) > (({ty})0)) ? (({ty})1) : \
                             (((x) < (({ty})0)) ? (({ty})-1) : (({ty})0)))"
                        )
                    }
                    (UnaryLoopOp::BitNot, LoopDialect::Rust) => "(!(x))".to_string(),
                    (UnaryLoopOp::BitNot, _) => "(~(x))".to_string(),
                    _ => render_expr(&unary_var(op), dialect, ComputeMode::F32)?,
                };
                assert_eq!(got_i32, expected_i32, "I32 unary {op:?} on {dialect:?}");
            }

            let got_bool_not = render_expr(
                &unary_var(UnaryLoopOp::BitNot),
                dialect,
                ComputeMode::Int(LoopDType::Bool),
            )?;
            let expected_bool_not = match dialect {
                LoopDialect::Wgsl => "select(0u, 1u, (x) == 0u)",
                _ => "(!(x))",
            };
            assert_eq!(
                got_bool_not, expected_bool_not,
                "Bool BitNot on {dialect:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_binary_ops_f32_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_BINARY_OPS {
                let got = render_expr(&binary_vars(op), dialect, ComputeMode::F32)?;
                let expected = match (op, dialect) {
                    (BinaryLoopOp::Add, _) => "(a + b)",
                    (BinaryLoopOp::Sub, _) => "(a - b)",
                    (BinaryLoopOp::Mul, _) => "(a * b)",
                    (BinaryLoopOp::Div, _) => "(a / b)",
                    (BinaryLoopOp::Max, LoopDialect::Rust) => "(a).max(b)",
                    (BinaryLoopOp::Max, LoopDialect::Wgsl) => "max(a, b)",
                    (BinaryLoopOp::Max, _) => "fmaxf(a, b)",
                    (BinaryLoopOp::Min, LoopDialect::Rust) => "(a).min(b)",
                    (BinaryLoopOp::Min, LoopDialect::Wgsl) => "min(a, b)",
                    (BinaryLoopOp::Min, _) => "fminf(a, b)",
                    (BinaryLoopOp::Pow, LoopDialect::Rust) => "(a).powf(b)",
                    (BinaryLoopOp::Pow, LoopDialect::Wgsl) => "pow(a, b)",
                    (BinaryLoopOp::Pow, _) => "powf(a, b)",
                    (BinaryLoopOp::BitAnd, LoopDialect::Rust) => {
                        "((((a) as i32) & ((b) as i32)) as f32)"
                    }
                    (BinaryLoopOp::BitAnd, LoopDialect::Wgsl) => "f32(i32(a) & i32(b))",
                    (BinaryLoopOp::BitAnd, _) => "((float)((int32_t)(a) & (int32_t)(b)))",
                    (BinaryLoopOp::BitOr, LoopDialect::Rust) => {
                        "((((a) as i32) | ((b) as i32)) as f32)"
                    }
                    (BinaryLoopOp::BitOr, LoopDialect::Wgsl) => "f32(i32(a) | i32(b))",
                    (BinaryLoopOp::BitOr, _) => "((float)((int32_t)(a) | (int32_t)(b)))",
                    (BinaryLoopOp::BitXor, LoopDialect::Rust) => {
                        "((((a) as i32) ^ ((b) as i32)) as f32)"
                    }
                    (BinaryLoopOp::BitXor, LoopDialect::Wgsl) => "f32(i32(a) ^ i32(b))",
                    (BinaryLoopOp::BitXor, _) => "((float)((int32_t)(a) ^ (int32_t)(b)))",
                };
                assert_eq!(got, expected, "F32 binary {op:?} on {dialect:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_binary_ops_f64_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_BINARY_OPS {
                let got = render_expr(&binary_vars(op), dialect, ComputeMode::F64)?;
                let expected = match (op, dialect) {
                    (BinaryLoopOp::Add, _) => "(a + b)",
                    (BinaryLoopOp::Sub, _) => "(a - b)",
                    (BinaryLoopOp::Mul, _) => "(a * b)",
                    (BinaryLoopOp::Div, _) => "(a / b)",
                    (BinaryLoopOp::Max, LoopDialect::Rust) => "(a).max(b)",
                    (BinaryLoopOp::Max, _) => "fmax(a, b)",
                    (BinaryLoopOp::Min, LoopDialect::Rust) => "(a).min(b)",
                    (BinaryLoopOp::Min, _) => "fmin(a, b)",
                    (BinaryLoopOp::Pow, LoopDialect::Rust) => "(a).powf(b)",
                    (BinaryLoopOp::Pow, _) => "pow(a, b)",
                    (BinaryLoopOp::BitAnd, LoopDialect::Rust) => {
                        "((((a) as i32) & ((b) as i32)) as f64)"
                    }
                    (BinaryLoopOp::BitAnd, LoopDialect::Wgsl) => "f32(i32(a) & i32(b))",
                    (BinaryLoopOp::BitAnd, _) => "((double)((int32_t)(a) & (int32_t)(b)))",
                    (BinaryLoopOp::BitOr, LoopDialect::Rust) => {
                        "((((a) as i32) | ((b) as i32)) as f64)"
                    }
                    (BinaryLoopOp::BitOr, LoopDialect::Wgsl) => "f32(i32(a) | i32(b))",
                    (BinaryLoopOp::BitOr, _) => "((double)((int32_t)(a) | (int32_t)(b)))",
                    (BinaryLoopOp::BitXor, LoopDialect::Rust) => {
                        "((((a) as i32) ^ ((b) as i32)) as f64)"
                    }
                    (BinaryLoopOp::BitXor, LoopDialect::Wgsl) => "f32(i32(a) ^ i32(b))",
                    (BinaryLoopOp::BitXor, _) => "((double)((int32_t)(a) ^ (int32_t)(b)))",
                };
                assert_eq!(got, expected, "F64 binary {op:?} on {dialect:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_binary_ops_int_and_bool_all_dialects() -> Result<()> {
        for dialect in ALL_DIALECTS {
            for op in ALL_BINARY_OPS {
                let got_i32 =
                    render_expr(&binary_vars(op), dialect, ComputeMode::Int(LoopDType::I32))?;
                let expected_i32 = match (op, dialect) {
                    (BinaryLoopOp::Add, _) => "(a + b)".to_string(),
                    (BinaryLoopOp::Sub, _) => "(a - b)".to_string(),
                    (BinaryLoopOp::Mul, _) => "(a * b)".to_string(),
                    (BinaryLoopOp::Div, _) => "(a / b)".to_string(),
                    (BinaryLoopOp::Max, LoopDialect::Rust) => "(a).max(b)".to_string(),
                    (BinaryLoopOp::Max, LoopDialect::Wgsl) => "max(a, b)".to_string(),
                    (BinaryLoopOp::Max, _) => "((a) > (b) ? (a) : (b))".to_string(),
                    (BinaryLoopOp::Min, LoopDialect::Rust) => "(a).min(b)".to_string(),
                    (BinaryLoopOp::Min, LoopDialect::Wgsl) => "min(a, b)".to_string(),
                    (BinaryLoopOp::Min, _) => "((a) < (b) ? (a) : (b))".to_string(),
                    (BinaryLoopOp::Pow, _) => {
                        render_expr(&binary_vars(op), dialect, ComputeMode::F32)?
                    }
                    (BinaryLoopOp::BitAnd, _) => "(a & b)".to_string(),
                    (BinaryLoopOp::BitOr, _) => "(a | b)".to_string(),
                    (BinaryLoopOp::BitXor, _) => "(a ^ b)".to_string(),
                };
                assert_eq!(got_i32, expected_i32, "I32 binary {op:?} on {dialect:?}");
            }

            for op in [
                BinaryLoopOp::BitAnd,
                BinaryLoopOp::BitOr,
                BinaryLoopOp::BitXor,
            ] {
                let got_bool =
                    render_expr(&binary_vars(op), dialect, ComputeMode::Int(LoopDType::Bool))?;
                let expected_bool = match (op, dialect) {
                    (BinaryLoopOp::BitAnd, LoopDialect::Wgsl) => {
                        "select(0u, 1u, ((a) != 0u) && ((b) != 0u))"
                    }
                    (BinaryLoopOp::BitOr, LoopDialect::Wgsl) => {
                        "select(0u, 1u, ((a) != 0u) || ((b) != 0u))"
                    }
                    (BinaryLoopOp::BitXor, LoopDialect::Wgsl) => {
                        "select(0u, 1u, ((a) != 0u) != ((b) != 0u))"
                    }
                    (BinaryLoopOp::BitAnd, LoopDialect::Rust) => "(a & b)",
                    (BinaryLoopOp::BitOr, LoopDialect::Rust) => "(a | b)",
                    (BinaryLoopOp::BitXor, LoopDialect::Rust) => "(a ^ b)",
                    (BinaryLoopOp::BitAnd, _) => "(a && b)",
                    (BinaryLoopOp::BitOr, _) => "(a || b)",
                    (BinaryLoopOp::BitXor, _) => "(((a) != 0) != ((b) != 0))",
                    _ => "",
                };
                assert_eq!(got_bool, expected_bool, "Bool binary {op:?} on {dialect:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_dialect_edge_cases_trunc_and_float_bitwise() -> Result<()> {
        let trunc = unary_var(UnaryLoopOp::Trunc);
        assert_eq!(
            render_expr(&trunc, LoopDialect::Wgsl, ComputeMode::F32)?,
            "trunc(x)"
        );
        assert_eq!(
            render_expr(&trunc, LoopDialect::Msl, ComputeMode::F32)?,
            "trunc(x)"
        );
        assert_eq!(
            render_expr(&trunc, LoopDialect::OpenCl, ComputeMode::F32)?,
            "trunc(x)"
        );
        assert_eq!(
            render_expr(&trunc, LoopDialect::C99, ComputeMode::F32)?,
            "truncf(x)"
        );

        let bit_not = unary_var(UnaryLoopOp::BitNot);
        assert_eq!(
            render_expr(&bit_not, LoopDialect::Rust, ComputeMode::F64)?,
            "((!(x as i32)) as f64)"
        );
        assert_eq!(
            render_expr(&bit_not, LoopDialect::Wgsl, ComputeMode::F64)?,
            "f32(~i32(x))"
        );
        assert_eq!(
            render_expr(&bit_not, LoopDialect::C99, ComputeMode::F64)?,
            "((double)(~(int32_t)(x)))"
        );
        assert_eq!(
            render_expr(&bit_not, LoopDialect::Rust, ComputeMode::F32)?,
            "((!(x as i32)) as f32)"
        );
        assert_eq!(
            render_expr(&bit_not, LoopDialect::Wgsl, ComputeMode::F32)?,
            "f32(~i32(x))"
        );
        assert_eq!(
            render_expr(&bit_not, LoopDialect::C99, ComputeMode::F32)?,
            "((float)(~(int32_t)(x)))"
        );

        for (op, sym) in [
            (BinaryLoopOp::BitAnd, "&"),
            (BinaryLoopOp::BitOr, "|"),
            (BinaryLoopOp::BitXor, "^"),
        ] {
            let expr = binary_vars(op);
            assert_eq!(
                render_expr(&expr, LoopDialect::Rust, ComputeMode::F64)?,
                format!("((((a) as i32) {sym} ((b) as i32)) as f64)")
            );
            assert_eq!(
                render_expr(&expr, LoopDialect::Wgsl, ComputeMode::F64)?,
                format!("f32(i32(a) {sym} i32(b))")
            );
            assert_eq!(
                render_expr(&expr, LoopDialect::C99, ComputeMode::F64)?,
                format!("((double)((int32_t)(a) {sym} (int32_t)(b)))")
            );
            assert_eq!(
                render_expr(&expr, LoopDialect::Rust, ComputeMode::F32)?,
                format!("((((a) as i32) {sym} ((b) as i32)) as f32)")
            );
            assert_eq!(
                render_expr(&expr, LoopDialect::Wgsl, ComputeMode::F32)?,
                format!("f32(i32(a) {sym} i32(b))")
            );
            assert_eq!(
                render_expr(&expr, LoopDialect::C99, ComputeMode::F32)?,
                format!("((float)((int32_t)(a) {sym} (int32_t)(b)))")
            );
        }
        Ok(())
    }
}
