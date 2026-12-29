//! Shared Multi-Target LoopIR Statement & Expression Emitter (`loop_emit`).
//!
//! Renders typed [`IndexExpr`], [`LoopExpr`], [`LoopCond`], and [`LoopStmt`] nodes across C99,
//! CUDA, HIP, MSL, OpenCL, Rust, and WebGPU WGSL without intermediate C-string regex translation,
//! supporting native multi-dtype storage and compute (`f32`, `f64`, `f16`, `bf16`, `i8..i64`,
//! `u8..u64`, and `bool`).

use crate::codegen::{
    DEFAULT_DENSE_CONST_FAST_THRESHOLD, STACK_ARENA_MAX_ELEMS, format_c_f32, format_rust_f32,
    format_wgsl_f32, sanitize_comment, write_c_f32, write_c_f32_hex_array, write_rust_f32,
    write_rust_f32_bits_array, write_wgsl_f32, write_wgsl_f32_hex_array,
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

fn write_f32_lit(out: &mut String, v: f32, dialect: LoopDialect) -> Result<()> {
    match dialect {
        LoopDialect::Rust => write_rust_f32(out, v)?,
        LoopDialect::Wgsl => write_wgsl_f32(out, v)?,
        _ => write_c_f32(out, v)?,
    }
    Ok(())
}

fn format_f32_lit(v: f32, dialect: LoopDialect) -> String {
    match dialect {
        LoopDialect::Rust => format_rust_f32(v),
        LoopDialect::Wgsl => format_wgsl_f32(v),
        _ => format_c_f32(v),
    }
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

fn format_f64_lit(v: f64, dialect: LoopDialect) -> String {
    let mut out = String::with_capacity(24);
    let _ = write_f64_lit(&mut out, v, dialect);
    out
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

fn format_int_lit(v: i64, dt: LoopDType, dialect: LoopDialect) -> String {
    let mut out = String::with_capacity(24);
    let _ = write_int_lit(&mut out, v, dt, dialect);
    out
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

fn format_wgsl_buf_access(
    buf: &str,
    idx: &str,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    if let Some((arena_name, map)) = arena_offsets
        && let Some(&off) = map.get(buf)
    {
        if off == 0 {
            format!("{arena_name}[{idx}]")
        } else {
            format!("{arena_name}[{off}u + ({idx})]")
        }
    } else {
        format!("{buf}[{idx}]")
    }
}

fn render_signed_index_typed(
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    match expr {
        IndexExpr::Const(v) => match dialect {
            LoopDialect::Rust => format!("{v}_isize"),
            LoopDialect::Wgsl => format!("i32({v})"),
            _ => format!("{v}"),
        },
        IndexExpr::Var(v) => match dialect {
            LoopDialect::Rust => format!("({v} as isize)"),
            LoopDialect::Wgsl => format!("i32({v})"),
            _ => format!("((int){v})"),
        },
        IndexExpr::LoadToInt { buf, index } => {
            let idx = render_index_expr_typed(index, dialect, buf_dtypes, arena_offsets);
            let src_dt = buf_dtypes.get(buf).copied().unwrap_or(LoopDType::F32);
            match (src_dt, dialect) {
                (LoopDType::F16, LoopDialect::Msl) => format!("((int)(float){buf}[{idx}])"),
                (LoopDType::F16, LoopDialect::Rust) => {
                    format!("(cf_f16_to_f32({buf}[{idx}]) as isize)")
                }
                (
                    LoopDType::F16,
                    LoopDialect::C99 | LoopDialect::Cuda | LoopDialect::Hip | LoopDialect::OpenCl,
                ) => {
                    format!("((int)cf_f16_to_f32({buf}[{idx}]))")
                }
                (LoopDType::BF16, LoopDialect::Rust) => {
                    format!("(cf_bf16_to_f32({buf}[{idx}]) as isize)")
                }
                (LoopDType::BF16, _) if !matches!(dialect, LoopDialect::Wgsl) => {
                    format!("((int)cf_bf16_to_f32({buf}[{idx}]))")
                }
                (LoopDType::Bool, LoopDialect::Rust) => {
                    format!("(if {buf}[{idx}] {{ 1_isize }} else {{ 0_isize }})")
                }
                (_, LoopDialect::Rust) => format!("({buf}[{idx}] as isize)"),
                (_, LoopDialect::Wgsl) => {
                    let access = format_wgsl_buf_access(buf, &idx, arena_offsets);
                    format!("i32({access})")
                }
                _ => format!("((int){buf}[{idx}])"),
            }
        }
        IndexExpr::Clamp { val, lo, hi } => {
            let v = render_signed_index_typed(val, dialect, buf_dtypes, arena_offsets);
            match dialect {
                LoopDialect::Rust => format!("({v}).clamp({lo}, {hi})"),
                LoopDialect::Wgsl => format!("clamp({v}, i32({lo}), i32({hi}))"),
                _ => format!("(({v}) < {lo} ? {lo} : (({v}) > {hi} ? {hi} : ({v})))"),
            }
        }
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
            let la = render_signed_index_typed(a, dialect, buf_dtypes, arena_offsets);
            let rb = render_signed_index_typed(b, dialect, buf_dtypes, arena_offsets);
            format!("({la} {sym} {rb})")
        }
    }
}

fn render_unsigned_index_typed(
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    match expr {
        IndexExpr::Const(v) => match dialect {
            LoopDialect::Wgsl => format!("{v}u"),
            _ => format!("{v}"),
        },
        IndexExpr::Var(v) => v.clone(),
        IndexExpr::LoadToInt { .. } | IndexExpr::Sub(..) | IndexExpr::Clamp { .. } => {
            let signed = render_signed_index_typed(expr, dialect, buf_dtypes, arena_offsets);
            match dialect {
                LoopDialect::Rust => format!("({signed} as usize)"),
                LoopDialect::Wgsl => format!("u32({signed})"),
                _ => signed,
            }
        }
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
            let la = render_unsigned_index_typed(a, dialect, buf_dtypes, arena_offsets);
            let rb = render_unsigned_index_typed(b, dialect, buf_dtypes, arena_offsets);
            format!("({la} {sym} {rb})")
        }
    }
}

fn render_index_expr_typed(
    expr: &IndexExpr,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    let raw = if index_needs_signed(expr) {
        let signed = render_signed_index_typed(expr, dialect, buf_dtypes, arena_offsets);
        match dialect {
            LoopDialect::Rust => format!("({signed} as usize)"),
            LoopDialect::Wgsl => format!("u32({signed})"),
            _ => signed,
        }
    } else {
        render_unsigned_index_typed(expr, dialect, buf_dtypes, arena_offsets)
    };
    unwrap_outer_parens(&raw).to_string()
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

fn unwrap_outer_parens(mut s: &str) -> &str {
    loop {
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return s;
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
        } else {
            return s;
        }
    }
}

fn paren_receiver(s: &str) -> String {
    format!("({})", unwrap_outer_parens(s))
}

fn load_to_mode(raw: String, src_dt: LoopDType, dialect: LoopDialect, mode: ComputeMode) -> String {
    match mode {
        ComputeMode::F32 => match src_dt {
            LoopDType::F32 => raw,
            LoopDType::F16 => match dialect {
                LoopDialect::Msl => format!("((float){raw})"),
                LoopDialect::Wgsl => raw,
                _ => format!("cf_f16_to_f32({raw})"),
            },
            LoopDType::BF16 => match dialect {
                LoopDialect::Wgsl => raw,
                _ => format!("cf_bf16_to_f32({raw})"),
            },
            LoopDType::Bool => match dialect {
                LoopDialect::Rust => format!("(if {raw} {{ 1.0_f32 }} else {{ 0.0_f32 }})"),
                LoopDialect::Wgsl => format!("f32({raw})"),
                _ => format!("((float)({raw}))"),
            },
            _ => match dialect {
                LoopDialect::Rust => format!("({raw} as f32)"),
                LoopDialect::Wgsl => format!("f32({raw})"),
                _ => format!("((float)({raw}))"),
            },
        },
        ComputeMode::F64 => match src_dt {
            LoopDType::F64 => raw,
            LoopDType::F16 => match dialect {
                LoopDialect::Rust => format!("(cf_f16_to_f32({raw}) as f64)"),
                _ => format!("((double)cf_f16_to_f32({raw}))"),
            },
            LoopDType::BF16 => match dialect {
                LoopDialect::Rust => format!("(cf_bf16_to_f32({raw}) as f64)"),
                _ => format!("((double)cf_bf16_to_f32({raw}))"),
            },
            LoopDType::Bool => match dialect {
                LoopDialect::Rust => format!("(if {raw} {{ 1.0_f64 }} else {{ 0.0_f64 }})"),
                _ => format!("((double)({raw}))"),
            },
            _ => match dialect {
                LoopDialect::Rust => format!("({raw} as f64)"),
                _ => format!("((double)({raw}))"),
            },
        },
        ComputeMode::Int(int_dt) => {
            if src_dt == int_dt {
                return raw;
            }
            let as_f32 = if src_dt == LoopDType::F16 {
                match dialect {
                    LoopDialect::Msl => format!("((float){raw})"),
                    LoopDialect::Wgsl => raw,
                    _ => format!("cf_f16_to_f32({raw})"),
                }
            } else if src_dt == LoopDType::BF16 && !matches!(dialect, LoopDialect::Wgsl) {
                format!("cf_bf16_to_f32({raw})")
            } else {
                raw
            };
            let ty = target_type_name(int_dt, dialect);
            match dialect {
                LoopDialect::Rust => {
                    if src_dt == LoopDType::Bool {
                        format!("(if {as_f32} {{ 1_{ty} }} else {{ 0_{ty} }})")
                    } else {
                        format!("({as_f32} as {ty})")
                    }
                }
                LoopDialect::Wgsl => format!("{ty}({as_f32})"),
                _ => format!("(({ty})({as_f32}))"),
            }
        }
    }
}

fn cast_mode_for_store(
    rendered: String,
    src_mode: ComputeMode,
    dst_dt: LoopDType,
    dialect: LoopDialect,
) -> String {
    match (src_mode, dst_dt) {
        (ComputeMode::F32, LoopDType::F32) | (ComputeMode::F64, LoopDType::F64) => rendered,
        (ComputeMode::Int(m), dt) if m == dt => rendered,
        (_, LoopDType::F16) => {
            let as_f32 = if src_mode == ComputeMode::F64 {
                match dialect {
                    LoopDialect::Rust => format!("({rendered} as f32)"),
                    _ => format!("((float)({rendered}))"),
                }
            } else {
                rendered
            };
            let inner = unwrap_outer_parens(&as_f32);
            match dialect {
                LoopDialect::Msl => format!("half({inner})"),
                LoopDialect::Wgsl => as_f32,
                _ => format!("cf_f32_to_f16({inner})"),
            }
        }
        (_, LoopDType::BF16) => {
            let as_f32 = if src_mode == ComputeMode::F64 {
                match dialect {
                    LoopDialect::Rust => format!("({rendered} as f32)"),
                    _ => format!("((float)({rendered}))"),
                }
            } else {
                rendered
            };
            let inner = unwrap_outer_parens(&as_f32);
            match dialect {
                LoopDialect::Wgsl => as_f32,
                _ => format!("cf_f32_to_bf16({inner})"),
            }
        }
        (_, LoopDType::Bool) => {
            let zero = match (src_mode, dialect) {
                (ComputeMode::F64, LoopDialect::Rust) => "0.0_f64".to_string(),
                (ComputeMode::F64, _) => "0.0".to_string(),
                (ComputeMode::F32, LoopDialect::Rust) => "0.0_f32".to_string(),
                (ComputeMode::F32, LoopDialect::Wgsl) => "0.0".to_string(),
                (ComputeMode::F32, _) => "0.0f".to_string(),
                (ComputeMode::Int(dt), _) => target_zero_lit(dt, dialect).to_string(),
            };
            match dialect {
                LoopDialect::Wgsl => format!("select(0u, 1u, ({rendered}) != {zero})"),
                _ => format!("(({rendered}) != {zero})"),
            }
        }
        _ => {
            let ty = target_type_name(dst_dt, dialect);
            match dialect {
                LoopDialect::Rust => format!("({rendered} as {ty})"),
                LoopDialect::Wgsl => format!("{ty}({rendered})"),
                _ => format!("(({ty})({rendered}))"),
            }
        }
    }
}

fn render_bool_expr_typed(
    expr: &LoopExpr,
    dialect: LoopDialect,
    mode: ComputeMode,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    match expr {
        LoopExpr::Compare { op, lhs, rhs } => {
            let l = render_expr_mode(lhs, dialect, mode, buf_dtypes, arena_offsets);
            let r = render_expr_mode(rhs, dialect, mode, buf_dtypes, arena_offsets);
            format!("({l} {} {r})", op.symbol())
        }
        LoopExpr::IsNan(arg) => {
            let a = render_expr_mode(arg, dialect, mode, buf_dtypes, arena_offsets);
            match dialect {
                LoopDialect::Rust => format!("{}.is_nan()", paren_receiver(&a)),
                LoopDialect::Wgsl => format!("({a} != {a})"),
                _ => format!("isnan({a})"),
            }
        }
        other => {
            let v = render_expr_mode(other, dialect, mode, buf_dtypes, arena_offsets);
            let zero = match (mode, dialect) {
                (ComputeMode::Int(dt), _) => target_zero_lit(dt, dialect).to_string(),
                (ComputeMode::F64, LoopDialect::Rust) => "0.0_f64".to_string(),
                (ComputeMode::F64, _) => "0.0".to_string(),
                (ComputeMode::F32, _) => format_f32_lit(0.0, dialect),
            };
            format!("(({v}) != {zero})")
        }
    }
}

fn render_expr_mode(
    expr: &LoopExpr,
    dialect: LoopDialect,
    mode: ComputeMode,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    match expr {
        LoopExpr::ConstF32(v) => match mode {
            ComputeMode::F32 => format_f32_lit(*v, dialect),
            ComputeMode::F64 => format_f64_lit(*v as f64, dialect),
            ComputeMode::Int(dt) => format_int_lit(*v as i64, dt, dialect),
        },
        LoopExpr::Var(v) => v.clone(),
        LoopExpr::IndexAsF32(idx) => {
            let rendered = if index_needs_signed(idx) {
                render_signed_index_typed(idx, dialect, buf_dtypes, arena_offsets)
            } else {
                render_unsigned_index_typed(idx, dialect, buf_dtypes, arena_offsets)
            };
            match mode {
                ComputeMode::F64 => match dialect {
                    LoopDialect::Rust => format!("(({rendered}) as f64)"),
                    _ => format!("((double)({rendered}))"),
                },
                ComputeMode::Int(dt) => {
                    let ty = target_type_name(dt, dialect);
                    match dialect {
                        LoopDialect::Rust => format!("(({rendered}) as {ty})"),
                        LoopDialect::Wgsl => format!("{ty}({rendered})"),
                        _ => format!("(({ty})({rendered}))"),
                    }
                }
                ComputeMode::F32 => match dialect {
                    LoopDialect::Rust => format!("(({rendered}) as f32)"),
                    LoopDialect::Wgsl => format!("f32({rendered})"),
                    _ => format!("((float)({rendered}))"),
                },
            }
        }
        LoopExpr::Load { buf, index } => {
            let idx = render_index_expr_typed(index, dialect, buf_dtypes, arena_offsets);
            let src_dt = buf_dtypes.get(buf).copied().unwrap_or(LoopDType::F32);
            let access = if matches!(dialect, LoopDialect::Wgsl) {
                format_wgsl_buf_access(buf, &idx, arena_offsets)
            } else {
                format!("{buf}[{idx}]")
            };
            load_to_mode(access, src_dt, dialect, mode)
        }
        LoopExpr::Unary { op, arg } => {
            let a = render_expr_mode(arg, dialect, mode, buf_dtypes, arena_offsets);
            match mode {
                ComputeMode::Int(dt) => match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => format!("(-({a}))"),
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                        format!("{}.abs()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Abs, LoopDialect::Wgsl) => format!("abs({a})"),
                    (UnaryLoopOp::Abs, _) => {
                        let zero = target_zero_lit(dt, dialect);
                        let ty = target_type_name(dt, dialect);
                        format!("(({a}) < {zero} ? ({ty})(-({a})) : ({a}))")
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => {
                        let z = format_int_lit(0, dt, dialect);
                        let p = format_int_lit(1, dt, dialect);
                        let n = format_int_lit(-1, dt, dialect);
                        format!(
                            "(if ({a}) > {z} {{ {p} }} else if ({a}) < {z} \
                             {{ {n} }} else {{ {z} }})"
                        )
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
                        let z = format_int_lit(0, dt, dialect);
                        let p = format_int_lit(1, dt, dialect);
                        let n = format_int_lit(-1, dt, dialect);
                        format!("select(select({z}, {n}, ({a}) < {z}), {p}, ({a}) > {z})")
                    }
                    (UnaryLoopOp::Sign, _) => {
                        let z = format_int_lit(0, dt, dialect);
                        let p = format_int_lit(1, dt, dialect);
                        let n = format_int_lit(-1, dt, dialect);
                        format!("((({a}) > {z}) ? {p} : ((({a}) < {z}) ? {n} : {z}))")
                    }
                    _ => {
                        render_expr_mode(expr, dialect, ComputeMode::F32, buf_dtypes, arena_offsets)
                    }
                },
                ComputeMode::F64 => match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => format!("(-({a}))"),
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                        format!("{}.abs()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Abs, _) => format!("fabs({a})"),
                    (UnaryLoopOp::Exp, LoopDialect::Rust) => {
                        format!("{}.exp()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Exp, _) => format!("exp({a})"),
                    (UnaryLoopOp::Log, LoopDialect::Rust) => {
                        format!("{}.ln()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Log, _) => format!("log({a})"),
                    (UnaryLoopOp::Tanh, LoopDialect::Rust) => {
                        format!("{}.tanh()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Tanh, _) => format!("tanh({a})"),
                    (UnaryLoopOp::Sqrt, LoopDialect::Rust) => {
                        format!("{}.sqrt()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Sqrt, _) => format!("sqrt({a})"),
                    (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
                        format!("(1.0_f64 / {}.sqrt())", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Rsqrt, _) => format!("(1.0 / sqrt({a}))"),
                    (UnaryLoopOp::Sin, LoopDialect::Rust) => {
                        format!("{}.sin()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Sin, _) => format!("sin({a})"),
                    (UnaryLoopOp::Cos, LoopDialect::Rust) => {
                        format!("{}.cos()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Cos, _) => format!("cos({a})"),
                    (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                        format!("(1.0_f64 / (1.0_f64 + (-({a})).exp()))")
                    }
                    (UnaryLoopOp::Logistic, _) => format!("(1.0 / (1.0 + exp(-({a}))))"),
                    (UnaryLoopOp::Floor, LoopDialect::Rust) => {
                        format!("{}.floor()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Floor, _) => format!("floor({a})"),
                    (UnaryLoopOp::Ceil, LoopDialect::Rust) => {
                        format!("{}.ceil()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Ceil, _) => format!("ceil({a})"),
                    (UnaryLoopOp::Trunc, LoopDialect::Rust) => {
                        format!("{}.trunc()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Trunc, _) => format!("trunc({a})"),
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => {
                        format!("{}.round_ties_even()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::RoundNearestEven, _) => {
                        format!("cf_round_ties_even_f64({a})")
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => format!(
                        "(if ({a}) > 0.0_f64 {{ 1.0_f64 }} else if ({a}) < 0.0_f64 \
                             {{ -1.0_f64 }} else {{ 0.0_f64 }})"
                    ),
                    (UnaryLoopOp::Sign, _) => {
                        format!("((({a}) > 0.0) ? 1.0 : ((({a}) < 0.0) ? -1.0 : 0.0))")
                    }
                },
                ComputeMode::F32 => match (op, dialect) {
                    (UnaryLoopOp::Neg, _) => format!("(-({a}))"),
                    (UnaryLoopOp::Abs, LoopDialect::Rust) => {
                        format!("{}.abs()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Abs, LoopDialect::Wgsl) => format!("abs({a})"),
                    (UnaryLoopOp::Abs, _) => format!("fabsf({a})"),
                    (UnaryLoopOp::Exp, LoopDialect::Rust) => {
                        format!("{}.exp()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Exp, LoopDialect::Wgsl) => format!("exp({a})"),
                    (UnaryLoopOp::Exp, _) => format!("expf({a})"),
                    (UnaryLoopOp::Log, LoopDialect::Rust) => format!("{}.ln()", paren_receiver(&a)),
                    (UnaryLoopOp::Log, LoopDialect::Wgsl) => format!("log({a})"),
                    (UnaryLoopOp::Log, _) => format!("logf({a})"),
                    (UnaryLoopOp::Tanh, LoopDialect::Rust) => {
                        format!("{}.tanh()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Tanh, LoopDialect::Wgsl) => format!("tanh({a})"),
                    (UnaryLoopOp::Tanh, _) => format!("tanhf({a})"),
                    (UnaryLoopOp::Sqrt, LoopDialect::Rust) => {
                        format!("{}.sqrt()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Sqrt, LoopDialect::Wgsl) => format!("sqrt({a})"),
                    (UnaryLoopOp::Sqrt, _) => format!("sqrtf({a})"),
                    (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
                        format!("(1.0_f32 / {}.sqrt())", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Rsqrt, LoopDialect::Wgsl) => format!("(1.0 / sqrt({a}))"),
                    (UnaryLoopOp::Rsqrt, _) => format!("(1.0f / sqrtf({a}))"),
                    (UnaryLoopOp::Sin, LoopDialect::Rust) => {
                        format!("{}.sin()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Sin, LoopDialect::Wgsl) => format!("sin({a})"),
                    (UnaryLoopOp::Sin, _) => format!("sinf({a})"),
                    (UnaryLoopOp::Cos, LoopDialect::Rust) => {
                        format!("{}.cos()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Cos, LoopDialect::Wgsl) => format!("cos({a})"),
                    (UnaryLoopOp::Cos, _) => format!("cosf({a})"),
                    (UnaryLoopOp::Logistic, LoopDialect::Rust) => {
                        format!("(1.0_f32 / (1.0_f32 + (-({a})).exp()))")
                    }
                    (UnaryLoopOp::Logistic, LoopDialect::Wgsl) => {
                        format!("(1.0 / (1.0 + exp(-({a}))))")
                    }
                    (UnaryLoopOp::Logistic, _) => format!("(1.0f / (1.0f + expf(-({a}))))"),
                    (UnaryLoopOp::Floor, LoopDialect::Rust) => {
                        format!("{}.floor()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Floor, LoopDialect::Wgsl) => format!("floor({a})"),
                    (UnaryLoopOp::Floor, _) => format!("floorf({a})"),
                    (UnaryLoopOp::Ceil, LoopDialect::Rust) => {
                        format!("{}.ceil()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::Ceil, LoopDialect::Wgsl) => format!("ceil({a})"),
                    (UnaryLoopOp::Ceil, _) => format!("ceilf({a})"),
                    (UnaryLoopOp::Trunc, LoopDialect::Rust) => {
                        format!("{}.trunc()", paren_receiver(&a))
                    }
                    (
                        UnaryLoopOp::Trunc,
                        LoopDialect::Wgsl | LoopDialect::Msl | LoopDialect::OpenCl,
                    ) => {
                        format!("trunc({a})")
                    }
                    (UnaryLoopOp::Trunc, _) => format!("truncf({a})"),
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Rust) => {
                        format!("{}.round_ties_even()", paren_receiver(&a))
                    }
                    (UnaryLoopOp::RoundNearestEven, LoopDialect::Wgsl) => format!("round({a})"),
                    (UnaryLoopOp::RoundNearestEven, _) => {
                        format!("cf_round_ties_even_f32({a})")
                    }
                    (UnaryLoopOp::Sign, LoopDialect::Rust) => format!(
                        "(if ({a}) > 0.0_f32 {{ 1.0_f32 }} else if ({a}) < 0.0_f32 \
                         {{ -1.0_f32 }} else {{ 0.0_f32 }})"
                    ),
                    (UnaryLoopOp::Sign, LoopDialect::Wgsl) => {
                        format!("select(select(0.0, -1.0, ({a}) < 0.0), 1.0, ({a}) > 0.0)")
                    }
                    (UnaryLoopOp::Sign, _) => {
                        format!("((({a}) > 0.0f) ? 1.0f : ((({a}) < 0.0f) ? -1.0f : 0.0f))")
                    }
                },
            }
        }
        LoopExpr::Binary { op, lhs, rhs } => {
            let l = render_expr_mode(lhs, dialect, mode, buf_dtypes, arena_offsets);
            let r = render_expr_mode(rhs, dialect, mode, buf_dtypes, arena_offsets);
            match mode {
                ComputeMode::Int(_) => match (op, dialect) {
                    (BinaryLoopOp::Add, _) => format!("({l} + {r})"),
                    (BinaryLoopOp::Sub, _) => format!("({l} - {r})"),
                    (BinaryLoopOp::Mul, _) => format!("({l} * {r})"),
                    (BinaryLoopOp::Div, _) => format!("({l} / {r})"),
                    (BinaryLoopOp::Max, LoopDialect::Rust) => {
                        format!("{}.max({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Max, LoopDialect::Wgsl) => format!("max({l}, {r})"),
                    (BinaryLoopOp::Max, _) => format!("(({l}) > ({r}) ? ({l}) : ({r}))"),
                    (BinaryLoopOp::Min, LoopDialect::Rust) => {
                        format!("{}.min({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Min, LoopDialect::Wgsl) => format!("min({l}, {r})"),
                    (BinaryLoopOp::Min, _) => format!("(({l}) < ({r}) ? ({l}) : ({r}))"),
                    (BinaryLoopOp::Pow, _) => {
                        render_expr_mode(expr, dialect, ComputeMode::F32, buf_dtypes, arena_offsets)
                    }
                },
                ComputeMode::F64 => match (op, dialect) {
                    (BinaryLoopOp::Add, _) => format!("({l} + {r})"),
                    (BinaryLoopOp::Sub, _) => format!("({l} - {r})"),
                    (BinaryLoopOp::Mul, _) => format!("({l} * {r})"),
                    (BinaryLoopOp::Div, _) => format!("({l} / {r})"),
                    (BinaryLoopOp::Max, LoopDialect::Rust) => {
                        format!("{}.max({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Max, _) => format!("fmax({l}, {r})"),
                    (BinaryLoopOp::Min, LoopDialect::Rust) => {
                        format!("{}.min({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Min, _) => format!("fmin({l}, {r})"),
                    (BinaryLoopOp::Pow, LoopDialect::Rust) => {
                        format!("{}.powf({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Pow, _) => format!("pow({l}, {r})"),
                },
                ComputeMode::F32 => match (op, dialect) {
                    (BinaryLoopOp::Add, _) => format!("({l} + {r})"),
                    (BinaryLoopOp::Sub, _) => format!("({l} - {r})"),
                    (BinaryLoopOp::Mul, _) => format!("({l} * {r})"),
                    (BinaryLoopOp::Div, _) => format!("({l} / {r})"),
                    (BinaryLoopOp::Max, LoopDialect::Rust) => {
                        format!("{}.max({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Max, LoopDialect::Wgsl) => format!("max({l}, {r})"),
                    (BinaryLoopOp::Max, _) => format!("fmaxf({l}, {r})"),
                    (BinaryLoopOp::Min, LoopDialect::Rust) => {
                        format!("{}.min({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Min, LoopDialect::Wgsl) => format!("min({l}, {r})"),
                    (BinaryLoopOp::Min, _) => format!("fminf({l}, {r})"),
                    (BinaryLoopOp::Pow, LoopDialect::Rust) => {
                        format!("{}.powf({r})", paren_receiver(&l))
                    }
                    (BinaryLoopOp::Pow, LoopDialect::Wgsl) => format!("pow({l}, {r})"),
                    (BinaryLoopOp::Pow, _) => format!("powf({l}, {r})"),
                },
            }
        }
        LoopExpr::Compare { op, lhs, rhs } => {
            let l = render_expr_mode(lhs, dialect, mode, buf_dtypes, arena_offsets);
            let r = render_expr_mode(rhs, dialect, mode, buf_dtypes, arena_offsets);
            let sym = op.symbol();
            let (one, zero) = match (mode, dialect) {
                (ComputeMode::Int(dt), _) => (
                    format_int_lit(1, dt, dialect),
                    format_int_lit(0, dt, dialect),
                ),
                (ComputeMode::F64, _) => {
                    (format_f64_lit(1.0, dialect), format_f64_lit(0.0, dialect))
                }
                (ComputeMode::F32, _) => {
                    (format_f32_lit(1.0, dialect), format_f32_lit(0.0, dialect))
                }
            };
            match dialect {
                LoopDialect::Rust => format!("(if {l} {sym} {r} {{ {one} }} else {{ {zero} }})"),
                LoopDialect::Wgsl => format!("select({zero}, {one}, {l} {sym} {r})"),
                _ => format!("(({l} {sym} {r}) ? {one} : {zero})"),
            }
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => {
            let c = render_bool_expr_typed(cond, dialect, mode, buf_dtypes, arena_offsets);
            let t = render_expr_mode(on_true, dialect, mode, buf_dtypes, arena_offsets);
            let f = render_expr_mode(on_false, dialect, mode, buf_dtypes, arena_offsets);
            match dialect {
                LoopDialect::Rust => format!("(if {c} {{ {t} }} else {{ {f} }})"),
                LoopDialect::Wgsl => format!("select({f}, {t}, {c})"),
                _ => format!("(({c}) ? ({t}) : ({f}))"),
            }
        }
        LoopExpr::IsNan(arg) => {
            let f_mode = if mode == ComputeMode::F64 {
                ComputeMode::F64
            } else {
                ComputeMode::F32
            };
            let a = render_expr_mode(arg, dialect, f_mode, buf_dtypes, arena_offsets);
            match (mode, dialect) {
                (ComputeMode::F64, LoopDialect::Rust) => {
                    format!("(if ({a}).is_nan() {{ 1.0_f64 }} else {{ 0.0_f64 }})")
                }
                (ComputeMode::F64, _) => format!("(isnan({a}) ? 1.0 : 0.0)"),
                (ComputeMode::Int(dt), LoopDialect::Rust) => {
                    let o = format_int_lit(1, dt, dialect);
                    let z = format_int_lit(0, dt, dialect);
                    format!("(if ({a}).is_nan() {{ {o} }} else {{ {z} }})")
                }
                (ComputeMode::Int(dt), LoopDialect::Wgsl) => {
                    let o = format_int_lit(1, dt, dialect);
                    let z = format_int_lit(0, dt, dialect);
                    format!("select({z}, {o}, ({a} != {a}))")
                }
                (ComputeMode::Int(dt), _) => {
                    let o = format_int_lit(1, dt, dialect);
                    let z = format_int_lit(0, dt, dialect);
                    format!("(isnan({a}) ? {o} : {z})")
                }
                (ComputeMode::F32, LoopDialect::Rust) => {
                    format!("(if ({a}).is_nan() {{ 1.0_f32 }} else {{ 0.0_f32 }})")
                }
                (ComputeMode::F32, LoopDialect::Wgsl) => format!("select(0.0, 1.0, ({a} != {a}))"),
                (ComputeMode::F32, _) => format!("(isnan({a}) ? 1.0f : 0.0f)"),
            }
        }
        LoopExpr::DequantI8 {
            val,
            scale,
            zero_point,
        } => {
            let v = render_expr_mode(val, dialect, ComputeMode::F32, buf_dtypes, arena_offsets);
            let sc = format_f32_lit(*scale, dialect);
            match dialect {
                LoopDialect::Rust => {
                    format!("((((({v}) as i32) - ({zero_point})) as f32) * {sc})")
                }
                LoopDialect::Wgsl => format!("(f32(i32({v}) - ({zero_point})) * {sc})"),
                _ => format!("(((float)(((int)({v})) - ({zero_point}))) * {sc})"),
            }
        }
    }
}

fn render_top_loop_expr_for_dst(
    expr: &LoopExpr,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    let mode = choose_compute_mode(dst_dt, expr, dialect, buf_dtypes);
    let raw = render_expr_mode(expr, dialect, mode, buf_dtypes, arena_offsets);
    let conv = cast_mode_for_store(raw, mode, dst_dt, dialect);
    unwrap_outer_parens(&conv).to_string()
}

fn render_loop_cond_typed(
    cond: &LoopCond,
    dialect: LoopDialect,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> String {
    match cond {
        LoopCond::InBounds { expr, lo, hi } => {
            let e = render_signed_index_typed(expr, dialect, buf_dtypes, arena_offsets);
            match dialect {
                LoopDialect::Wgsl => format!("(i32({lo}) <= {e} && {e} < i32({hi}))"),
                _ => format!("({lo} <= {e} && {e} < {hi})"),
            }
        }
        LoopCond::And(a, b) => format!(
            "({} && {})",
            render_loop_cond_typed(a, dialect, buf_dtypes, arena_offsets),
            render_loop_cond_typed(b, dialect, buf_dtypes, arena_offsets)
        ),
        LoopCond::NonZero(expr) => {
            render_bool_expr_typed(expr, dialect, ComputeMode::F32, buf_dtypes, arena_offsets)
        }
    }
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
    pad: &str,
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
    writeln!(out, "{pad}{{")?;
    write!(out, "{pad}    static {rust_bits_name}: [u32; {len}] = [")?;
    write_rust_f32_bits_array(out, vals);
    writeln!(out, "];")?;
    writeln!(
        out,
        "{pad}    for _ci in 0..{len} {{ {dst}[_ci] = \
         f32::from_bits({rust_bits_name}[_ci]); }}"
    )?;
    writeln!(out, "{pad}}}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_dense_const_array(
    out: &mut String,
    pad: &str,
    dst: &str,
    len: usize,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    thread_var: &str,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
    mut write_range: impl FnMut(&mut String, std::ops::Range<usize>) -> Result<()>,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let ty = target_type_name(dst_dt, dialect);
    if matches!(dialect, LoopDialect::Wgsl) {
        const WGSL_CHUNK_ELEMS: usize = 1024;
        let (dst_buf, base_offset) = match arena_offsets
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
            writeln!(out, "{pad}{{")?;
            write!(
                out,
                "{pad}    var {tmp_name}: array<{ty}, {chunk_len}> = array<{ty}, {chunk_len}>("
            )?;
            write_range(out, offset..offset + chunk_len)?;
            writeln!(out, ");")?;
            let total_offset = base_offset + offset;
            if total_offset == 0 {
                writeln!(
                    out,
                    "{pad}    for (var _ci: u32 = 0u; _ci < {chunk_len}u; \
                     _ci = _ci + 1u) {{ {dst_buf}[_ci] = {tmp_name}[_ci]; }}"
                )?;
            } else {
                writeln!(
                    out,
                    "{pad}    for (var _ci: u32 = 0u; _ci < {chunk_len}u; \
                     _ci = _ci + 1u) {{ {dst_buf}[{total_offset}u + _ci] = {tmp_name}[_ci]; }}"
                )?;
            }
            writeln!(out, "{pad}}}")?;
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
            writeln!(out, "{pad}{{")?;
            write!(out, "{pad}    static {rust_tmp_name}: [{ty}; {len}] = [")?;
            write_range(out, 0..len)?;
            writeln!(out, "];")?;
            writeln!(
                out,
                "{pad}    {dst}[..{len}].copy_from_slice(&{rust_tmp_name});"
            )?;
            writeln!(out, "{pad}}}")?;
        }
        LoopDialect::C99 => {
            writeln!(out, "{pad}{{")?;
            write!(out, "{pad}    static const {ty} {tmp_name}[{len}] = {{ ")?;
            write_range(out, 0..len)?;
            writeln!(out, " }};")?;
            writeln!(
                out,
                "{pad}    memcpy({dst}, {tmp_name}, sizeof({tmp_name}));"
            )?;
            writeln!(out, "{pad}}}")?;
        }
        LoopDialect::Msl => {
            const GPU_C_CHUNK_ELEMS: usize = 1024;
            let mut offset = 0usize;
            while offset < len {
                let chunk_len = (len - offset).min(GPU_C_CHUNK_ELEMS);
                let end = offset + chunk_len;
                writeln!(out, "{pad}{{")?;
                write!(out, "{pad}    const {ty} {tmp_name}[{chunk_len}] = {{ ")?;
                write_range(out, offset..end)?;
                writeln!(out, " }};")?;
                if offset == 0 {
                    writeln!(
                        out,
                        "{pad}    if ({thread_var} < {chunk_len}u) \
                         {{ {dst}[{thread_var}] = {tmp_name}[{thread_var}]; }}"
                    )?;
                } else {
                    writeln!(
                        out,
                        "{pad}    if ({thread_var} >= {offset}u && {thread_var} < {end}u) \
                         {{ {dst}[{thread_var}] = {tmp_name}[{thread_var} - {offset}u]; }}"
                    )?;
                }
                writeln!(out, "{pad}}}")?;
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
                writeln!(out, "{pad}{{")?;
                write!(out, "{pad}    const {ty} {tmp_name}[{chunk_len}] = {{ ")?;
                write_range(out, offset..offset + chunk_len)?;
                writeln!(out, " }};")?;
                if offset == 0 {
                    writeln!(
                        out,
                        "{pad}    for (int _ci = {thread_var}; _ci < {chunk_len}; \
                         _ci += {stride}) {{ {dst}[_ci] = {tmp_name}[_ci]; }}"
                    )?;
                } else {
                    writeln!(
                        out,
                        "{pad}    for (int _ci = {thread_var}; _ci < {chunk_len}; \
                         _ci += {stride}) {{ {dst}[{offset} + _ci] = {tmp_name}[_ci]; }}"
                    )?;
                }
                writeln!(out, "{pad}}}")?;
                offset += chunk_len;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_const_fill_elems(
    out: &mut String,
    pad: &str,
    dst: &str,
    values: &ConstFillValues,
    dst_dt: LoopDType,
    dialect: LoopDialect,
    thread_var: &str,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
    dense_const_fast_threshold: usize,
) -> Result<()> {
    match values {
        ConstFillValues::Splat { value, len } => emit_const_splat_loop(
            out,
            pad,
            dst,
            *len,
            dialect,
            thread_var,
            arena_offsets,
            |buf| write_const_elem_lit(buf, Some(*value), None, None, dst_dt, dialect),
        ),
        ConstFillValues::SplatF64 { value, len } => emit_const_splat_loop(
            out,
            pad,
            dst,
            *len,
            dialect,
            thread_var,
            arena_offsets,
            |buf| write_const_elem_lit(buf, None, Some(*value), None, dst_dt, dialect),
        ),
        ConstFillValues::SplatInt { value, len } => emit_const_splat_loop(
            out,
            pad,
            dst,
            *len,
            dialect,
            thread_var,
            arena_offsets,
            |buf| write_const_elem_lit(buf, None, None, Some(*value), dst_dt, dialect),
        ),
        ConstFillValues::Dense(vals)
            if dst_dt == LoopDType::F32 && vals.len() >= dense_const_fast_threshold =>
        {
            if dialect == LoopDialect::Rust {
                emit_dense_rust_f32_bits_array(out, pad, dst, vals)
            } else {
                emit_dense_const_array(
                    out,
                    pad,
                    dst,
                    vals.len(),
                    dst_dt,
                    dialect,
                    thread_var,
                    arena_offsets,
                    |buf, range| {
                        if dialect == LoopDialect::Wgsl {
                            write_wgsl_f32_hex_array(buf, &vals[range]);
                        } else {
                            write_c_f32_hex_array(buf, &vals[range]);
                        }
                        Ok(())
                    },
                )
            }
        }
        ConstFillValues::Dense(vals) => emit_dense_const_array(
            out,
            pad,
            dst,
            vals.len(),
            dst_dt,
            dialect,
            thread_var,
            arena_offsets,
            |buf, range| {
                write_dense_elem_range(buf, range, |b, i| {
                    write_const_elem_lit(b, Some(vals[i]), None, None, dst_dt, dialect)
                })
            },
        ),
        ConstFillValues::DenseF64(vals) => emit_dense_const_array(
            out,
            pad,
            dst,
            vals.len(),
            dst_dt,
            dialect,
            thread_var,
            arena_offsets,
            |buf, range| {
                write_dense_elem_range(buf, range, |b, i| {
                    write_const_elem_lit(b, None, Some(vals[i]), None, dst_dt, dialect)
                })
            },
        ),
        ConstFillValues::DenseInt(vals) => emit_dense_const_array(
            out,
            pad,
            dst,
            vals.len(),
            dst_dt,
            dialect,
            thread_var,
            arena_offsets,
            |buf, range| {
                write_dense_elem_range(buf, range, |b, i| {
                    write_const_elem_lit(b, None, None, Some(vals[i]), dst_dt, dialect)
                })
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_const_splat_loop<F>(
    out: &mut String,
    pad: &str,
    dst: &str,
    len: usize,
    dialect: LoopDialect,
    thread_var: &str,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
    write_lit: F,
) -> Result<()>
where
    F: FnOnce(&mut String) -> Result<()>,
{
    match dialect {
        LoopDialect::Rust => {
            write!(out, "{pad}for _ci in 0..{len} {{ {dst}[_ci] = ")?;
        }
        LoopDialect::Wgsl => match arena_offsets
            .and_then(|(arena_name, m)| m.get(dst).map(|&off| (arena_name, off)))
        {
            Some((arena_name, 0)) => {
                write!(
                    out,
                    "{pad}for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                     {{ {arena_name}[_ci] = "
                )?;
            }
            Some((arena_name, off)) => {
                write!(
                    out,
                    "{pad}for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                     {{ {arena_name}[{off}u + _ci] = "
                )?;
            }
            None => {
                write!(
                    out,
                    "{pad}for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) {{ {dst}[_ci] = "
                )?;
            }
        },
        LoopDialect::Msl => {
            write!(
                out,
                "{pad}if ({thread_var} < {len}u) {{ {dst}[{thread_var}] = "
            )?;
        }
        LoopDialect::OpenCl => {
            write!(
                out,
                "{pad}for (int _ci = {thread_var}; _ci < {len}; \
                 _ci += (int)get_global_size(0)) {{ {dst}[_ci] = "
            )?;
        }
        LoopDialect::Cuda | LoopDialect::Hip => {
            write!(
                out,
                "{pad}for (int _ci = {thread_var}; _ci < {len}; \
                 _ci += blockDim.x * gridDim.x) {{ {dst}[_ci] = "
            )?;
        }
        LoopDialect::C99 => {
            write!(
                out,
                "{pad}for (int _ci = 0; _ci < {len}; ++_ci) {{ {dst}[_ci] = "
            )?;
        }
    }
    write_lit(out)?;
    writeln!(out, "; }}")?;
    Ok(())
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
    let mut heap_allocs = heap_allocs;
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if !ret_names.contains(&name.as_str()) => {
            let alloc_len = (*len).max(1);
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, dialect);
            if matches!(dialect, LoopDialect::C99) && alloc_len > STACK_ARENA_MAX_ELEMS {
                writeln!(
                    out,
                    "{pad}{ty}* {name} = ({ty}*)calloc({alloc_len}u, sizeof({ty}));"
                )?;
                if let Some(track) = heap_allocs.as_deref_mut() {
                    track.push(name.clone());
                }
            } else {
                writeln!(out, "{pad}{ty} {name}[{alloc_len}] = {{0}};")?;
            }
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            emit_const_fill_elems(
                out,
                &pad,
                dst,
                values,
                dt,
                dialect,
                thread_var,
                None,
                dense_const_fast_threshold,
            )?;
        }
        LoopStmt::LetScalar { name, init } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, dialect);
            let init_s = render_top_loop_expr_for_dst(init, dt, dialect, buf_dtypes, None);
            writeln!(out, "{pad}{ty} {name} = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let expr_s = render_top_loop_expr_for_dst(expr, dt, dialect, buf_dtypes, None);
            writeln!(out, "{pad}{name} = {expr_s};")?;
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
                writeln!(out, "{pad}#pragma unroll {unroll}")?;
            }
            if grid_stride_for {
                if st > 1 || *lower > 0 {
                    writeln!(
                        out,
                        "{pad}for (int {var} = {lower} + {thread_var} * {st}; {var} < {upper}; \
                         {var} += blockDim.x * gridDim.x * {st}) {{"
                    )?;
                } else {
                    writeln!(
                        out,
                        "{pad}for (int {var} = {thread_var}; {var} < {upper}; \
                         {var} += blockDim.x * gridDim.x) {{"
                    )?;
                }
                for inner in body {
                    emit_c_family_loop_stmt_with_threshold(
                        out,
                        inner,
                        ret_names,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        buf_dtypes,
                        heap_allocs.as_deref_mut(),
                        dense_const_fast_threshold,
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            } else if map_outer_for_to_thread {
                let idx_ty = if matches!(dialect, LoopDialect::Msl) {
                    "uint"
                } else {
                    "const int"
                };
                if st > 1 || *lower > 0 {
                    writeln!(out, "{pad}if ({lower} + {thread_var} * {st} < {upper}) {{")?;
                    writeln!(
                        out,
                        "{pad}    {idx_ty} {var} = {lower} + {thread_var} * {st};"
                    )?;
                } else {
                    writeln!(out, "{pad}if ({thread_var} < {upper}) {{")?;
                    writeln!(out, "{pad}    {idx_ty} {var} = {thread_var};")?;
                }
                for inner in body {
                    emit_c_family_loop_stmt_with_threshold(
                        out,
                        inner,
                        ret_names,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        buf_dtypes,
                        heap_allocs.as_deref_mut(),
                        dense_const_fast_threshold,
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            } else {
                writeln!(
                    out,
                    "{pad}for (int {var} = {lower}; {var} < {upper}; {var} += {st}) {{"
                )?;
                for inner in body {
                    emit_c_family_loop_stmt_with_threshold(
                        out,
                        inner,
                        ret_names,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        buf_dtypes,
                        heap_allocs.as_deref_mut(),
                        dense_const_fast_threshold,
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            }
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_str = render_loop_cond_typed(cond, dialect, buf_dtypes, None);
            writeln!(out, "{pad}if ({c_str}) {{")?;
            for inner in then_body {
                emit_c_family_loop_stmt_with_threshold(
                    out,
                    inner,
                    ret_names,
                    dialect,
                    thread_var,
                    indent + 1,
                    false,
                    false,
                    buf_dtypes,
                    heap_allocs.as_deref_mut(),
                    dense_const_fast_threshold,
                )?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{")?;
                for inner in else_body {
                    emit_c_family_loop_stmt_with_threshold(
                        out,
                        inner,
                        ret_names,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        buf_dtypes,
                        heap_allocs.as_deref_mut(),
                        dense_const_fast_threshold,
                    )?;
                }
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            let idx_s = render_index_expr_typed(index, dialect, buf_dtypes, None);
            let expr_s = render_top_loop_expr_for_dst(expr, dt, dialect, buf_dtypes, None);
            writeln!(out, "{pad}{dst}[{idx_s}] = {expr_s};")?;
        }
        LoopStmt::Call {
            callee, args, dst, ..
        } => {
            let mut call_args = args.clone();
            call_args.push(dst.clone());
            writeln!(out, "{pad}{callee}({});", call_args.join(", "))?;
        }
    }
    Ok(())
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
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if !ret_names.contains(&name.as_str()) => {
            let alloc_len = (*len).max(1);
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let zero = target_zero_lit(dt, LoopDialect::Rust);
            if alloc_len > STACK_ARENA_MAX_ELEMS {
                writeln!(out, "{pad}let mut {name} = vec![{zero}; {alloc_len}];")?;
            } else {
                writeln!(out, "{pad}let mut {name} = [{zero}; {alloc_len}];")?;
            }
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            emit_const_fill_elems(
                out,
                &pad,
                dst,
                values,
                dt,
                LoopDialect::Rust,
                "",
                None,
                dense_const_fast_threshold,
            )?;
        }
        LoopStmt::LetScalar { name, init } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, LoopDialect::Rust);
            let init_s =
                render_top_loop_expr_for_dst(init, dt, LoopDialect::Rust, buf_dtypes, None);
            writeln!(out, "{pad}let mut {name}: {ty} = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let expr_s =
                render_top_loop_expr_for_dst(expr, dt, LoopDialect::Rust, buf_dtypes, None);
            writeln!(out, "{pad}{name} = {expr_s};")?;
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
                writeln!(out, "{pad}// [parallel]")?;
            }
            if *vectorized {
                writeln!(out, "{pad}// [vectorize]")?;
            }
            if *unroll > 1 {
                writeln!(out, "{pad}// [unroll({unroll})]")?;
            }
            if *step <= 1 {
                writeln!(out, "{pad}for {var} in {lower}..{upper} {{")?;
            } else {
                writeln!(
                    out,
                    "{pad}for {var} in ({lower}..{upper}).step_by({step}) {{"
                )?;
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
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_raw = render_loop_cond_typed(cond, LoopDialect::Rust, buf_dtypes, None);
            let c_str = unwrap_outer_parens(&c_raw);
            writeln!(out, "{pad}if {c_str} {{")?;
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
                writeln!(out, "{pad}}} else {{")?;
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
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            let r_index = render_index_expr_typed(index, LoopDialect::Rust, buf_dtypes, None);
            let r_expr =
                render_top_loop_expr_for_dst(expr, dt, LoopDialect::Rust, buf_dtypes, None);
            writeln!(out, "{pad}{dst}[{r_index}] = {r_expr};")?;
        }
        LoopStmt::Call {
            callee, args, dst, ..
        } => {
            let ref_args: Vec<String> = args.iter().map(|a| format!("&{a}")).collect();
            writeln!(out, "{pad}{dst} = {callee}({});", ref_args.join(", "))?;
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
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len }
            if !ret_names.contains(&name.as_str())
                && !arena_offsets.is_some_and(|(_, m)| m.contains_key(name.as_str())) =>
        {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, LoopDialect::Wgsl);
            writeln!(out, "{pad}var {name}: array<{ty}, {len}>;")?;
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            emit_const_fill_elems(
                out,
                &pad,
                dst,
                values,
                dt,
                LoopDialect::Wgsl,
                "",
                arena_offsets,
                dense_const_fast_threshold,
            )?;
        }
        LoopStmt::LetScalar { name, init } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let ty = target_type_name(dt, LoopDialect::Wgsl);
            let init_s = render_top_loop_expr_for_dst(
                init,
                dt,
                LoopDialect::Wgsl,
                buf_dtypes,
                arena_offsets,
            );
            writeln!(out, "{pad}var {name}: {ty} = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let dt = buf_dtypes.get(name).copied().unwrap_or(LoopDType::F32);
            let expr_s = render_top_loop_expr_for_dst(
                expr,
                dt,
                LoopDialect::Wgsl,
                buf_dtypes,
                arena_offsets,
            );
            writeln!(out, "{pad}{name} = {expr_s};")?;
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
                writeln!(out, "{pad}if (gid.x < {upper}u) {{")?;
                writeln!(out, "{pad}    let {var}: u32 = gid.x;")?;
                for inner in body {
                    emit_wgsl_loop_stmt_with_threshold(
                        inner,
                        ret_names,
                        indent + 1,
                        false,
                        buf_dtypes,
                        arena_offsets,
                        dense_const_fast_threshold,
                        out,
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            } else {
                writeln!(
                    out,
                    "{pad}for (var {var}: u32 = {lower}u; {var} < {upper}u; \
                     {var} = {var} + {st}u) {{"
                )?;
                for inner in body {
                    emit_wgsl_loop_stmt_with_threshold(
                        inner,
                        ret_names,
                        indent + 1,
                        false,
                        buf_dtypes,
                        arena_offsets,
                        dense_const_fast_threshold,
                        out,
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            }
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_str = render_loop_cond_typed(cond, LoopDialect::Wgsl, buf_dtypes, arena_offsets);
            writeln!(out, "{pad}if ({c_str}) {{")?;
            for inner in then_body {
                emit_wgsl_loop_stmt_with_threshold(
                    inner,
                    ret_names,
                    indent + 1,
                    false,
                    buf_dtypes,
                    arena_offsets,
                    dense_const_fast_threshold,
                    out,
                )?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{")?;
                for inner in else_body {
                    emit_wgsl_loop_stmt_with_threshold(
                        inner,
                        ret_names,
                        indent + 1,
                        false,
                        buf_dtypes,
                        arena_offsets,
                        dense_const_fast_threshold,
                        out,
                    )?;
                }
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let dt = buf_dtypes.get(dst).copied().unwrap_or(LoopDType::F32);
            let w_index =
                render_index_expr_typed(index, LoopDialect::Wgsl, buf_dtypes, arena_offsets);
            let w_expr = render_top_loop_expr_for_dst(
                expr,
                dt,
                LoopDialect::Wgsl,
                buf_dtypes,
                arena_offsets,
            );
            let lhs = format_wgsl_buf_access(dst, &w_index, arena_offsets);
            writeln!(out, "{pad}{lhs} = {w_expr};")?;
        }
        LoopStmt::Call {
            callee, args, dst, ..
        } => {
            writeln!(
                out,
                "{pad}// Unsupported nested call @{callee}({}) -> {dst}",
                args.join(", ")
            )?;
        }
    }
    Ok(())
}
