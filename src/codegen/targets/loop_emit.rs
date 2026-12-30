//! Shared Multi-Target LoopIR Statement & Expression Emitter (`loop_emit`).
//!
//! Renders typed [`IndexExpr`], [`LoopExpr`], [`LoopCond`], and [`LoopStmt`] nodes across C99,
//! CUDA, HIP, MSL, OpenCL, Rust, and WebGPU WGSL without intermediate C-string regex translation,
//! supporting native multi-dtype storage and compute (`f32`, `f64`, `f16`, `bf16`, `i8..i64`,
//! `u8..u64`, and `bool`).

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
use std::collections::HashMap;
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
        LoopStmt::Comment(_)
        | LoopStmt::Alloc { .. }
        | LoopStmt::ConstFill { .. }
        | LoopStmt::Call { .. } => false,
    })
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
    writeln!(
        out,
        "{qual} float cf_round_ties_even_f32(float x) {{\n\
         \x20   if (!(x == x) || {abs_f}(x) >= 8388608.0f) return x;\n\
         \x20   float a = {abs_f}(x);\n\
         \x20   if (a < 0.5f) return {cs_f}(0.0f, x);\n\
         \x20   float f = {floor_f}(a);\n\
         \x20   float d = a - f;\n\
         \x20   float r = (d > 0.5f) ? (f + 1.0f) : (d < 0.5f) ? f\n\
         \x20       : (({floor_f}(f * 0.5f) == f * 0.5f) ? f : (f + 1.0f));\n\
         \x20   return {cs_f}(r, x);\n\
         }}"
    )?;
    if matches!(
        dialect,
        LoopDialect::C99 | LoopDialect::Cuda | LoopDialect::Hip | LoopDialect::OpenCl
    ) {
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
    }
    Ok(())
}

const INDENT_SPACES: &str = "                                                                ";

fn write_indent(out: &mut String, indent: usize) {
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

fn write_wgsl_buf_access(
    out: &mut String,
    buf: &str,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
    write_idx: impl FnOnce(&mut String) -> Result<()>,
) -> Result<()> {
    if let Some((arena_name, map)) = arena_offsets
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
    } else {
        out.push_str(buf);
        out.push('[');
        write_idx(out)?;
        out.push(']');
    }
    Ok(())
}

fn write_signed_index_typed(
    out: &mut String,
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
        (_, LoopDType::F16) => {
            let write_as_f32 = |out: &mut String| -> Result<()> {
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
            };
            match dialect {
                LoopDialect::Msl => {
                    out.push_str("half(");
                    let start = out.len();
                    write_as_f32(out)?;
                    strip_outer_parens_from(out, start);
                    out.push(')');
                    Ok(())
                }
                LoopDialect::Wgsl => write_as_f32(out),
                _ => {
                    out.push_str("cf_f32_to_f16(");
                    let start = out.len();
                    write_as_f32(out)?;
                    strip_outer_parens_from(out, start);
                    out.push(')');
                    Ok(())
                }
            }
        }
        (_, LoopDType::BF16) => {
            let write_as_f32 = |out: &mut String| -> Result<()> {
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
            };
            match dialect {
                LoopDialect::Wgsl => write_as_f32(out),
                _ => {
                    out.push_str("cf_f32_to_bf16(");
                    let start = out.len();
                    write_as_f32(out)?;
                    strip_outer_parens_from(out, start);
                    out.push(')');
                    Ok(())
                }
            }
        }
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
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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

fn write_expr_mode(
    out: &mut String,
    expr: &LoopExpr,
    dialect: LoopDialect,
    mode: ComputeMode,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> Result<()> {
    match expr {
        LoopExpr::ConstF32(v) => match mode {
            ComputeMode::F32 => write_f32_lit(out, *v, dialect)?,
            ComputeMode::F64 => write_f64_lit(out, *v as f64, dialect)?,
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
        LoopExpr::Unary { op, arg } => match mode {
            ComputeMode::Int(dt) => match (op, dialect) {
                (UnaryLoopOp::Neg, _) => {
                    out.push_str("(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".abs()");
                }
                (UnaryLoopOp::Abs, LoopDialect::Wgsl) => {
                    out.push_str("abs(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Abs, _) => {
                    let zero = target_zero_lit(dt, dialect);
                    let ty = target_type_name(dt, dialect);
                    out.push_str("((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    write!(out, ") < {zero} ? ({ty})(-(")?;
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")) : (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push_str(" { ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(" } else if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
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
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push_str("), ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(", (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sign, _) => {
                    out.push_str("(((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > ");
                    write_int_lit(out, 0, dt, dialect)?;
                    out.push_str(") ? ");
                    write_int_lit(out, 1, dt, dialect)?;
                    out.push_str(" : (((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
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
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") == 0u)");
                }
                (UnaryLoopOp::BitNot, _) if dt == LoopDType::Bool => {
                    out.push_str("(!(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::BitNot, LoopDialect::Rust) => {
                    out.push_str("(!(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::BitNot, _) => {
                    out.push_str("(~(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                _ => {
                    write_expr_mode(
                        out,
                        expr,
                        dialect,
                        ComputeMode::F32,
                        buf_dtypes,
                        arena_offsets,
                    )?;
                }
            },
            ComputeMode::F64 => match (op, dialect) {
                (UnaryLoopOp::Neg, _) => {
                    out.push_str("(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".abs()");
                }
                (UnaryLoopOp::Abs, _) => {
                    out.push_str("fabs(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Exp, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".exp()");
                }
                (UnaryLoopOp::Exp, _) => {
                    out.push_str("exp(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Log, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".ln()");
                }
                (UnaryLoopOp::Log, _) => {
                    out.push_str("log(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Tanh, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".tanh()");
                }
                (UnaryLoopOp::Tanh, _) => {
                    out.push_str("tanh(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sqrt, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sqrt()");
                }
                (UnaryLoopOp::Sqrt, _) => {
                    out.push_str("sqrt(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
                    out.push_str("(1.0_f64 / ");
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sqrt())");
                }
                (UnaryLoopOp::Rsqrt, _) => {
                    out.push_str("(1.0 / sqrt(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Sin, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sin()");
                }
                (UnaryLoopOp::Sin, _) => {
                    out.push_str("sin(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Cos, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".cos()");
                }
                (UnaryLoopOp::Cos, _) => {
                    out.push_str("cos(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                    out.push_str("(1.0_f64 / (1.0_f64 + (-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")).exp()))");
                }
                (UnaryLoopOp::Logistic, _) => {
                    out.push_str("(1.0 / (1.0 + exp(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))))");
                }
                (UnaryLoopOp::Floor, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".floor()");
                }
                (UnaryLoopOp::Floor, _) => {
                    out.push_str("floor(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Ceil, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".ceil()");
                }
                (UnaryLoopOp::Ceil, _) => {
                    out.push_str("ceil(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Trunc, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".trunc()");
                }
                (UnaryLoopOp::Trunc, _) => {
                    out.push_str("trunc(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".round_ties_even()");
                }
                (UnaryLoopOp::RoundNearestEven, _) => {
                    out.push_str("cf_round_ties_even_f64(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > 0.0_f64 { 1.0_f64 } else if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < 0.0_f64 { -1.0_f64 } else { 0.0_f64 })");
                }
                (UnaryLoopOp::Sign, _) => {
                    out.push_str("(((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > 0.0) ? 1.0 : (((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < 0.0) ? -1.0 : 0.0))");
                }
                (UnaryLoopOp::BitNot, LoopDialect::Rust) => {
                    out.push_str("((!(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(" as i32)) as f64)");
                }
                (UnaryLoopOp::BitNot, LoopDialect::Wgsl) => {
                    out.push_str("f32(~i32(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::BitNot, _) => {
                    out.push_str("((double)(~(int32_t)(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")))");
                }
            },
            ComputeMode::F32 => match (op, dialect) {
                (UnaryLoopOp::Neg, _) => {
                    out.push_str("(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".abs()");
                }
                (UnaryLoopOp::Abs, LoopDialect::Wgsl) => {
                    out.push_str("abs(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Abs, _) => {
                    out.push_str("fabsf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Exp, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".exp()");
                }
                (UnaryLoopOp::Exp, LoopDialect::Wgsl) => {
                    out.push_str("exp(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Exp, _) => {
                    out.push_str("expf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Log, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".ln()");
                }
                (UnaryLoopOp::Log, LoopDialect::Wgsl) => {
                    out.push_str("log(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Log, _) => {
                    out.push_str("logf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Tanh, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".tanh()");
                }
                (UnaryLoopOp::Tanh, LoopDialect::Wgsl) => {
                    out.push_str("tanh(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Tanh, _) => {
                    out.push_str("tanhf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sqrt, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sqrt()");
                }
                (UnaryLoopOp::Sqrt, LoopDialect::Wgsl) => {
                    out.push_str("sqrt(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sqrt, _) => {
                    out.push_str("sqrtf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
                    out.push_str("(1.0_f32 / ");
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sqrt())");
                }
                (UnaryLoopOp::Rsqrt, LoopDialect::Wgsl) => {
                    out.push_str("(1.0 / sqrt(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Rsqrt, _) => {
                    out.push_str("(1.0f / sqrtf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::Sin, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".sin()");
                }
                (UnaryLoopOp::Sin, LoopDialect::Wgsl) => {
                    out.push_str("sin(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sin, _) => {
                    out.push_str("sinf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Cos, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".cos()");
                }
                (UnaryLoopOp::Cos, LoopDialect::Wgsl) => {
                    out.push_str("cos(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Cos, _) => {
                    out.push_str("cosf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                    out.push_str("(1.0_f32 / (1.0_f32 + (-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")).exp()))");
                }
                (UnaryLoopOp::Logistic, LoopDialect::Wgsl) => {
                    out.push_str("(1.0 / (1.0 + exp(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))))");
                }
                (UnaryLoopOp::Logistic, _) => {
                    out.push_str("(1.0f / (1.0f + expf(-(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))))");
                }
                (UnaryLoopOp::Floor, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".floor()");
                }
                (UnaryLoopOp::Floor, LoopDialect::Wgsl) => {
                    out.push_str("floor(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Floor, _) => {
                    out.push_str("floorf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Ceil, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".ceil()");
                }
                (UnaryLoopOp::Ceil, LoopDialect::Wgsl) => {
                    out.push_str("ceil(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Ceil, _) => {
                    out.push_str("ceilf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Trunc, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".trunc()");
                }
                (
                    UnaryLoopOp::Trunc,
                    LoopDialect::Wgsl | LoopDialect::Msl | LoopDialect::OpenCl,
                ) => {
                    out.push_str("trunc(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Trunc, _) => {
                    out.push_str("truncf(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, arg, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".round_ties_even()");
                }
                (UnaryLoopOp::RoundNearestEven, LoopDialect::Wgsl) => {
                    out.push_str("round(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::RoundNearestEven, _) => {
                    out.push_str("cf_round_ties_even_f32(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                    out.push_str("(if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > 0.0_f32 { 1.0_f32 } else if (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < 0.0_f32 { -1.0_f32 } else { 0.0_f32 })");
                }
                (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
                    out.push_str("select(select(0.0, -1.0, (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < 0.0), 1.0, (");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > 0.0)");
                }
                (UnaryLoopOp::Sign, _) => {
                    out.push_str("(((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > 0.0f) ? 1.0f : (((");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < 0.0f) ? -1.0f : 0.0f))");
                }
                (UnaryLoopOp::BitNot, LoopDialect::Rust) => {
                    out.push_str("((!(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(" as i32)) as f32)");
                }
                (UnaryLoopOp::BitNot, LoopDialect::Wgsl) => {
                    out.push_str("f32(~i32(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (UnaryLoopOp::BitNot, _) => {
                    out.push_str("((float)(~(int32_t)(");
                    write_expr_mode(out, arg, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")))");
                }
            },
        },
        LoopExpr::Binary { op, lhs, rhs } => match mode {
            ComputeMode::Int(dt) => match (op, dialect) {
                (
                    BinaryLoopOp::Add | BinaryLoopOp::Sub | BinaryLoopOp::Mul | BinaryLoopOp::Div,
                    _,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::Add => " + ",
                        BinaryLoopOp::Sub => " - ",
                        BinaryLoopOp::Mul => " * ",
                        _ => " / ",
                    };
                    out.push('(');
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".max(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, LoopDialect::Wgsl) => {
                    out.push_str("max(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, _) => {
                    out.push_str("((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") > (");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? (");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") : (");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (BinaryLoopOp::Min, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".min(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, LoopDialect::Wgsl) => {
                    out.push_str("min(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, _) => {
                    out.push_str("((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") < (");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") ? (");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") : (");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (BinaryLoopOp::Pow, _) => {
                    write_expr_mode(
                        out,
                        expr,
                        dialect,
                        ComputeMode::F32,
                        buf_dtypes,
                        arena_offsets,
                    )?;
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Wgsl,
                ) if dt == LoopDType::Bool => {
                    let cmp = match op {
                        BinaryLoopOp::BitAnd => ") != 0u) && ((",
                        BinaryLoopOp::BitOr => ") != 0u) || ((",
                        _ => ") != 0u) != ((",
                    };
                    out.push_str("select(0u, 1u, ((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(cmp);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") != 0u))");
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Rust,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => " & ",
                        BinaryLoopOp::BitOr => " | ",
                        _ => " ^ ",
                    };
                    out.push('(');
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _)
                    if dt == LoopDType::Bool =>
                {
                    match op {
                        BinaryLoopOp::BitAnd => {
                            out.push('(');
                            write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                            out.push_str(" && ");
                            write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                            out.push(')');
                        }
                        BinaryLoopOp::BitOr => {
                            out.push('(');
                            write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                            out.push_str(" || ");
                            write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                            out.push(')');
                        }
                        _ => {
                            out.push_str("(((");
                            write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                            out.push_str(") != 0) != ((");
                            write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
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
                    out.push('(');
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
            },
            ComputeMode::F64 => match (op, dialect) {
                (
                    BinaryLoopOp::Add | BinaryLoopOp::Sub | BinaryLoopOp::Mul | BinaryLoopOp::Div,
                    _,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::Add => " + ",
                        BinaryLoopOp::Sub => " - ",
                        BinaryLoopOp::Mul => " * ",
                        _ => " / ",
                    };
                    out.push('(');
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".max(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, _) => {
                    out.push_str("fmax(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".min(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, _) => {
                    out.push_str("fmin(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Pow, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".powf(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Pow, _) => {
                    out.push_str("pow(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Rust,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & (",
                        BinaryLoopOp::BitOr => ") | (",
                        _ => ") ^ (",
                    };
                    out.push_str("((((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") as i32");
                    out.push_str(sym);
                    out.push('(');
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") as i32)) as f64)");
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Wgsl,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & i32(",
                        BinaryLoopOp::BitOr => ") | i32(",
                        _ => ") ^ i32(",
                    };
                    out.push_str("f32(i32(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & (int32_t)(",
                        BinaryLoopOp::BitOr => ") | (int32_t)(",
                        _ => ") ^ (int32_t)(",
                    };
                    out.push_str("((double)((int32_t)(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")))");
                }
            },
            ComputeMode::F32 => match (op, dialect) {
                (
                    BinaryLoopOp::Add | BinaryLoopOp::Sub | BinaryLoopOp::Mul | BinaryLoopOp::Div,
                    _,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::Add => " + ",
                        BinaryLoopOp::Sub => " - ",
                        BinaryLoopOp::Mul => " * ",
                        _ => " / ",
                    };
                    out.push('(');
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".max(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, LoopDialect::Wgsl) => {
                    out.push_str("max(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Max, _) => {
                    out.push_str("fmaxf(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".min(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, LoopDialect::Wgsl) => {
                    out.push_str("min(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Min, _) => {
                    out.push_str("fminf(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Pow, LoopDialect::Rust) => {
                    write_paren_receiver(out, |o| {
                        write_expr_mode(o, lhs, dialect, mode, buf_dtypes, arena_offsets)
                    })?;
                    out.push_str(".powf(");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Pow, LoopDialect::Wgsl) => {
                    out.push_str("pow(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (BinaryLoopOp::Pow, _) => {
                    out.push_str("powf(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(", ");
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push(')');
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Rust,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & (",
                        BinaryLoopOp::BitOr => ") | (",
                        _ => ") ^ (",
                    };
                    out.push_str("((((");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") as i32");
                    out.push_str(sym);
                    out.push('(');
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(") as i32)) as f32)");
                }
                (
                    BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor,
                    LoopDialect::Wgsl,
                ) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & i32(",
                        BinaryLoopOp::BitOr => ") | i32(",
                        _ => ") ^ i32(",
                    };
                    out.push_str("f32(i32(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str("))");
                }
                (BinaryLoopOp::BitAnd | BinaryLoopOp::BitOr | BinaryLoopOp::BitXor, _) => {
                    let sym = match op {
                        BinaryLoopOp::BitAnd => ") & (int32_t)(",
                        BinaryLoopOp::BitOr => ") | (int32_t)(",
                        _ => ") ^ (int32_t)(",
                    };
                    out.push_str("((float)((int32_t)(");
                    write_expr_mode(out, lhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(sym);
                    write_expr_mode(out, rhs, dialect, mode, buf_dtypes, arena_offsets)?;
                    out.push_str(")))");
                }
            },
        },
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

fn write_top_loop_expr_for_dst(
    out: &mut String,
    expr: &LoopExpr,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
            let v = f64_val.unwrap_or_else(|| f32_val.unwrap_or(0.0) as f64);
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
    arena_offsets: Option<(&'a str, &'a HashMap<&'a str, usize>)>,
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
                write_indent(out, indent);
                writeln!(out, "{{")?;
                write_indent(out, indent + 1);
                write!(
                    out,
                    "var {tmp_name}: array<{ty}, {chunk_len}> = array<{ty}, {chunk_len}>("
                )?;
                write_range(out, offset..offset + chunk_len)?;
                writeln!(out, ");")?;
                let total_offset = base_offset + offset;
                write_indent(out, indent + 1);
                if total_offset == 0 {
                    writeln!(
                        out,
                        "for (var _ci: u32 = 0u; _ci < {chunk_len}u; \
                         _ci = _ci + 1u) {{ {dst_buf}[_ci] = {tmp_name}[_ci]; }}"
                    )?;
                } else {
                    writeln!(
                        out,
                        "for (var _ci: u32 = 0u; _ci < {chunk_len}u; \
                         _ci = _ci + 1u) {{ {dst_buf}[{total_offset}u + _ci] = {tmp_name}[_ci]; }}"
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
                .and_then(|(arena_name, m)| m.get(dst).map(|&off| (arena_name, off)))
            {
                Some((arena_name, 0)) => {
                    write!(
                        out,
                        "for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                         {{ {arena_name}[_ci] = "
                    )?;
                }
                Some((arena_name, off)) => {
                    write!(
                        out,
                        "for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                         {{ {arena_name}[{off}u + _ci] = "
                    )?;
                }
                None => {
                    write!(
                        out,
                        "for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                         {{ {dst}[_ci] = "
                    )?;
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
#[allow(clippy::too_many_arguments)]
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

struct CFamilyLoopEmitter<'a> {
    ret_names: &'a [&'a str],
    dialect: LoopDialect,
    thread_var: &'a str,
    buf_dtypes: &'a IndexMap<String, LoopDType>,
    heap_allocs: Option<&'a mut Vec<String>>,
    dense_const_fast_threshold: usize,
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
                unroll,
                body,
                ..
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
                    write_indent(out, indent);
                    writeln!(
                        out,
                        "for (int {var} = {lower}; {var} < {upper}; {var} += {st}) {{"
                    )?;
                    for inner in body {
                        self.emit_stmt(out, inner, indent + 1, false, false)?;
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
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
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
    let mut emitter = CFamilyLoopEmitter {
        ret_names,
        dialect,
        thread_var,
        buf_dtypes,
        heap_allocs,
        dense_const_fast_threshold,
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
    emit_wgsl_loop_stmt_with_threshold(
        stmt,
        &[ret_name],
        indent,
        map_outer_to_gid,
        buf_dtypes,
        arena_offsets,
        DEFAULT_DENSE_CONST_FAST_THRESHOLD,
        out,
    )
}

struct WgslLoopEmitter<'a> {
    ret_names: &'a [&'a str],
    buf_dtypes: &'a IndexMap<String, LoopDType>,
    arena_offsets: Option<(&'a str, &'a HashMap<&'a str, usize>)>,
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
                    && !arena_offsets.is_some_and(|(_, m)| m.contains_key(name.as_str())) =>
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
                    thread_var: "",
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
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wgsl_loop_stmt_with_threshold(
    stmt: &LoopStmt,
    ret_names: &[&str],
    indent: usize,
    map_outer_to_gid: bool,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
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
