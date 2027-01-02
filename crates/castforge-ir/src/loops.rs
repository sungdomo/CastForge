//! Lower-Level Typed Imperative Loop Intermediate Representation (`LoopModule`, `LoopKernel`,
//! `LoopStmt`, `LoopExpr`, `IndexExpr`, `LoopCond`).
//!
//! While [`crate::mlir::Module`] represents high-level SSA tensor operations (`stablehlo.*`,
//! `castforge.*`), [`LoopModule`] represents lowered imperative kernels composed of typed scalar
//! buffers, constant fills, affine `For` loops, bounds-guard `If` conditionals, scalar
//! accumulators, and indexed scalar assignments over structured AST expressions (`LoopExpr`,
//! `IndexExpr`, `LoopCond`).

use crate::mlir::DType;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, Div, Mul, Rem, Sub};
use std::sync::Arc;

/// Scalar element storage/compute dtype inside [`LoopKernel`] and [`ConstFillValues`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LoopDType {
    #[default]
    F32,
    F64,
    F16,
    BF16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl LoopDType {
    /// Maps an MLIR tensor element [`DType`] to its [`LoopDType`] representation.
    pub fn from_ir_dtype(dt: &DType) -> Self {
        match dt {
            DType::F64 => Self::F64,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::I1 => Self::Bool,
            DType::I8 | DType::I4 | DType::F8E4M3FN | DType::F8E5M2 => Self::I8,
            DType::I16 => Self::I16,
            DType::I32 => Self::I32,
            DType::I64 | DType::Index => Self::I64,
            DType::U8 | DType::U4 => Self::U8,
            DType::U16 => Self::U16,
            DType::U32 => Self::U32,
            DType::U64 => Self::U64,
            DType::F32 | DType::QuantUniform { .. } => Self::F32,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::F16 | Self::BF16)
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    pub fn is_int(self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    pub fn is_half_storage(self) -> bool {
        matches!(self, Self::F16 | Self::BF16)
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    pub fn ir_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "i1",
        }
    }
}

/// Typed integer indexing expression inside [`LoopStmt`] and [`LoopExpr`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexExpr {
    /// Constant integer offset/multiplier.
    Const(i64),
    /// Loop induction variable or scalar integer symbol (`idx`, `row`, `col`, ...).
    Var(String),
    /// Indexed load from a buffer cast to an integer index (`(int)buf[index]`).
    LoadToInt {
        buf: String,
        index: Box<IndexExpr>,
    },
    Add(Box<IndexExpr>, Box<IndexExpr>),
    Sub(Box<IndexExpr>, Box<IndexExpr>),
    Mul(Box<IndexExpr>, Box<IndexExpr>),
    Div(Box<IndexExpr>, Box<IndexExpr>),
    Rem(Box<IndexExpr>, Box<IndexExpr>),
    Clamp {
        val: Box<IndexExpr>,
        lo: i64,
        hi: i64,
    },
}

impl IndexExpr {
    pub fn c(v: i64) -> Self {
        Self::Const(v)
    }

    pub fn u(v: usize) -> Self {
        Self::Const(v as i64)
    }

    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub fn load_int(buf: impl Into<String>, index: IndexExpr) -> Self {
        Self::LoadToInt {
            buf: buf.into(),
            index: Box::new(index),
        }
    }

    #[deprecated(note = "use the `+` operator (`std::ops::Add`) instead")]
    #[allow(clippy::should_implement_trait)]
    pub fn add(lhs: IndexExpr, rhs: IndexExpr) -> Self {
        lhs + rhs
    }

    #[deprecated(note = "use the `-` operator (`std::ops::Sub`) instead")]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(lhs: IndexExpr, rhs: IndexExpr) -> Self {
        lhs - rhs
    }

    #[deprecated(note = "use the `*` operator (`std::ops::Mul`) instead")]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(lhs: IndexExpr, rhs: IndexExpr) -> Self {
        lhs * rhs
    }

    #[deprecated(note = "use the `/` operator (`std::ops::Div`) instead")]
    #[allow(clippy::should_implement_trait)]
    pub fn div(lhs: IndexExpr, rhs: IndexExpr) -> Self {
        lhs / rhs
    }

    #[deprecated(note = "use the `%` operator (`std::ops::Rem`) instead")]
    #[allow(clippy::should_implement_trait)]
    pub fn rem(lhs: IndexExpr, rhs: IndexExpr) -> Self {
        lhs % rhs
    }

    pub fn clamp(val: IndexExpr, lo: i64, hi: i64) -> Self {
        Self::Clamp {
            val: Box::new(val),
            lo,
            hi,
        }
    }

    /// Returns `true` if `buf_name` is loaded inside this index expression.
    pub fn references_buffer(&self, buf_name: &str) -> bool {
        match self {
            Self::Const(_) | Self::Var(_) => false,
            Self::LoadToInt { buf, index } => buf == buf_name || index.references_buffer(buf_name),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b) => a.references_buffer(buf_name) || b.references_buffer(buf_name),
            Self::Clamp { val, .. } => val.references_buffer(buf_name),
        }
    }

    /// Renames all references to buffer `from` into `to`.
    pub fn rename_buffer(&mut self, from: &str, to: &str) {
        match self {
            Self::Const(_) | Self::Var(_) => {}
            Self::LoadToInt { buf, index } => {
                if buf == from {
                    *buf = to.to_string();
                }
                index.rename_buffer(from, to);
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b) => {
                a.rename_buffer(from, to);
                b.rename_buffer(from, to);
            }
            Self::Clamp { val, .. } => val.rename_buffer(from, to),
        }
    }

    /// Returns `true` if any reference to `buf_name` occurs inside this index expression.
    pub fn has_any_buffer_access(&self, buf_name: &str) -> bool {
        self.references_buffer(buf_name)
    }

    fn precedence(&self) -> u8 {
        match self {
            Self::Const(_) | Self::Var(_) | Self::LoadToInt { .. } | Self::Clamp { .. } => 3,
            Self::Mul(_, _) | Self::Div(_, _) | Self::Rem(_, _) => 2,
            Self::Add(_, _) | Self::Sub(_, _) => 1,
        }
    }
}

impl Add for IndexExpr {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::Add(Box::new(self), Box::new(rhs))
    }
}

impl Sub for IndexExpr {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::Sub(Box::new(self), Box::new(rhs))
    }
}

impl Mul for IndexExpr {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
}

impl Div for IndexExpr {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        Self::Div(Box::new(self), Box::new(rhs))
    }
}

impl Rem for IndexExpr {
    type Output = Self;

    fn rem(self, rhs: Self) -> Self::Output {
        Self::Rem(Box::new(self), Box::new(rhs))
    }
}

impl fmt::Display for IndexExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(v) => write!(f, "{v}"),
            Self::Var(v) => write!(f, "{v}"),
            Self::LoadToInt { buf, index } => write!(f, "int({buf}[{index}])"),
            Self::Clamp { val, lo, hi } => write!(f, "clamp({val}, {lo}, {hi})"),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b) => {
                let op_sym = match self {
                    Self::Add(..) => "+",
                    Self::Sub(..) => "-",
                    Self::Mul(..) => "*",
                    Self::Div(..) => "/",
                    Self::Rem(..) => "%",
                    _ => "",
                };
                let my_p = self.precedence();
                if a.precedence() < my_p {
                    write!(f, "({a})")?;
                } else {
                    write!(f, "{a}")?;
                }
                write!(f, " {op_sym} ")?;
                if b.precedence() < my_p
                    || (b.precedence() == my_p && matches!(self, Self::Sub(..) | Self::Div(..)))
                {
                    write!(f, "({b})")
                } else {
                    write!(f, "{b}")
                }
            }
        }
    }
}

/// Unary scalar floating-point operation in [`LoopExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryLoopOp {
    Neg,
    Abs,
    Exp,
    Log,
    Tanh,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Logistic,
    Floor,
    Ceil,
    Trunc,
    RoundNearestEven,
    Sign,
    BitNot,
}

impl UnaryLoopOp {
    /// Human-readable canonical name for IR display.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Tanh => "tanh",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Logistic => "sigmoid",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Trunc => "trunc",
            Self::RoundNearestEven => "round_nearest_even",
            Self::Sign => "sign",
            Self::BitNot => "bit_not",
        }
    }
}

/// Binary scalar floating-point operation in [`LoopExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryLoopOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
}

/// Scalar comparison operation in [`LoopExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CmpLoopOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpLoopOp {
    /// Parses a StableHLO comparison direction string (`EQ`, `NE`, `LT`, `LE`, `GT`, `GE`).
    pub fn from_dir(dir: &str) -> Self {
        match dir.trim() {
            "NE" => Self::Ne,
            "LT" => Self::Lt,
            "LE" => Self::Le,
            "GT" => Self::Gt,
            "GE" => Self::Ge,
            _ => Self::Eq,
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Typed scalar expression evaluated inside [`LoopStmt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LoopExpr {
    ConstF32(f32),
    /// Scalar local binding (`LetScalar` / `SetScalar`) or induction value.
    Var(String),
    /// Integer [`IndexExpr`] converted to `f32` (used by `stablehlo.iota`).
    IndexAsF32(Box<IndexExpr>),
    /// Indexed buffer load (`buf[index]`).
    Load {
        buf: String,
        index: IndexExpr,
    },
    Unary {
        op: UnaryLoopOp,
        arg: Box<LoopExpr>,
    },
    Binary {
        op: BinaryLoopOp,
        lhs: Box<LoopExpr>,
        rhs: Box<LoopExpr>,
    },
    Compare {
        op: CmpLoopOp,
        lhs: Box<LoopExpr>,
        rhs: Box<LoopExpr>,
    },
    Select {
        cond: Box<LoopExpr>,
        on_true: Box<LoopExpr>,
        on_false: Box<LoopExpr>,
    },
    IsNan(Box<LoopExpr>),
    DequantI8 {
        val: Box<LoopExpr>,
        scale: f32,
        zero_point: i64,
    },
}

impl LoopExpr {
    pub fn f32(v: f32) -> Self {
        Self::ConstF32(v)
    }

    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub fn index_as_f32(index: IndexExpr) -> Self {
        Self::IndexAsF32(Box::new(index))
    }

    pub fn load(buf: impl Into<String>, index: IndexExpr) -> Self {
        Self::Load {
            buf: buf.into(),
            index,
        }
    }

    pub fn unary(op: UnaryLoopOp, arg: LoopExpr) -> Self {
        Self::Unary {
            op,
            arg: Box::new(arg),
        }
    }

    pub fn binary(op: BinaryLoopOp, lhs: LoopExpr, rhs: LoopExpr) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn cmp(op: CmpLoopOp, lhs: LoopExpr, rhs: LoopExpr) -> Self {
        Self::Compare {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn select(cond: LoopExpr, on_true: LoopExpr, on_false: LoopExpr) -> Self {
        Self::Select {
            cond: Box::new(cond),
            on_true: Box::new(on_true),
            on_false: Box::new(on_false),
        }
    }

    pub fn is_nan(arg: LoopExpr) -> Self {
        Self::IsNan(Box::new(arg))
    }

    pub fn dequant_i8(val: LoopExpr, scale: f32, zero_point: i64) -> Self {
        Self::DequantI8 {
            val: Box::new(val),
            scale,
            zero_point,
        }
    }

    /// Returns `true` if `buf_name` is read anywhere in this expression.
    pub fn references_buffer(&self, buf_name: &str) -> bool {
        match self {
            Self::ConstF32(_) | Self::Var(_) => false,
            Self::IndexAsF32(idx) => idx.references_buffer(buf_name),
            Self::Load { buf, index } => buf == buf_name || index.references_buffer(buf_name),
            Self::Unary { arg, .. } | Self::IsNan(arg) | Self::DequantI8 { val: arg, .. } => {
                arg.references_buffer(buf_name)
            }
            Self::Binary { lhs, rhs, .. } | Self::Compare { lhs, rhs, .. } => {
                lhs.references_buffer(buf_name) || rhs.references_buffer(buf_name)
            }
            Self::Select {
                cond,
                on_true,
                on_false,
            } => {
                cond.references_buffer(buf_name)
                    || on_true.references_buffer(buf_name)
                    || on_false.references_buffer(buf_name)
            }
        }
    }

    /// Renames all references to buffer `from` into `to`.
    pub fn rename_buffer(&mut self, from: &str, to: &str) {
        match self {
            Self::ConstF32(_) | Self::Var(_) => {}
            Self::IndexAsF32(idx) => idx.rename_buffer(from, to),
            Self::Load { buf, index } => {
                if buf == from {
                    *buf = to.to_string();
                }
                index.rename_buffer(from, to);
            }
            Self::Unary { arg, .. } | Self::IsNan(arg) | Self::DequantI8 { val: arg, .. } => {
                arg.rename_buffer(from, to);
            }
            Self::Binary { lhs, rhs, .. } | Self::Compare { lhs, rhs, .. } => {
                lhs.rename_buffer(from, to);
                rhs.rename_buffer(from, to);
            }
            Self::Select {
                cond,
                on_true,
                on_false,
            } => {
                cond.rename_buffer(from, to);
                on_true.rename_buffer(from, to);
                on_false.rename_buffer(from, to);
            }
        }
    }

    /// Returns `true` if `buf_name` is read anywhere at an index other than
    /// `IndexExpr::Var(loop_var)`.
    pub fn has_non_pointwise_access(&self, buf_name: &str, loop_var: &str) -> bool {
        match self {
            Self::ConstF32(_) | Self::Var(_) => false,
            Self::IndexAsF32(idx) => idx.has_any_buffer_access(buf_name),
            Self::Load { buf, index } => {
                if index.has_any_buffer_access(buf_name) {
                    return true;
                }
                if buf == buf_name {
                    return !matches!(index, IndexExpr::Var(v) if v == loop_var);
                }
                false
            }
            Self::Unary { arg, .. } | Self::IsNan(arg) | Self::DequantI8 { val: arg, .. } => {
                arg.has_non_pointwise_access(buf_name, loop_var)
            }
            Self::Binary { lhs, rhs, .. } | Self::Compare { lhs, rhs, .. } => {
                lhs.has_non_pointwise_access(buf_name, loop_var)
                    || rhs.has_non_pointwise_access(buf_name, loop_var)
            }
            Self::Select {
                cond,
                on_true,
                on_false,
            } => {
                cond.has_non_pointwise_access(buf_name, loop_var)
                    || on_true.has_non_pointwise_access(buf_name, loop_var)
                    || on_false.has_non_pointwise_access(buf_name, loop_var)
            }
        }
    }

    /// Substitutes pointwise loads `Load { buf: buf_name, index: Var(loop_var) }` with
    /// `replacement`.
    pub fn substitute_pointwise_load(
        &mut self,
        buf_name: &str,
        loop_var: &str,
        replacement: &LoopExpr,
    ) {
        match self {
            Self::ConstF32(_) | Self::Var(_) | Self::IndexAsF32(_) => {}
            Self::Load { buf, index } => {
                if buf == buf_name && matches!(index, IndexExpr::Var(v) if v == loop_var) {
                    *self = replacement.clone();
                }
            }
            Self::Unary { arg, .. } | Self::IsNan(arg) | Self::DequantI8 { val: arg, .. } => {
                arg.substitute_pointwise_load(buf_name, loop_var, replacement);
            }
            Self::Binary { lhs, rhs, .. } | Self::Compare { lhs, rhs, .. } => {
                lhs.substitute_pointwise_load(buf_name, loop_var, replacement);
                rhs.substitute_pointwise_load(buf_name, loop_var, replacement);
            }
            Self::Select {
                cond,
                on_true,
                on_false,
            } => {
                cond.substitute_pointwise_load(buf_name, loop_var, replacement);
                on_true.substitute_pointwise_load(buf_name, loop_var, replacement);
                on_false.substitute_pointwise_load(buf_name, loop_var, replacement);
            }
        }
    }

    fn precedence(&self) -> u8 {
        match self {
            Self::ConstF32(_)
            | Self::Var(_)
            | Self::IndexAsF32(_)
            | Self::Load { .. }
            | Self::Unary { .. }
            | Self::IsNan(_)
            | Self::DequantI8 { .. }
            | Self::Binary {
                op:
                    BinaryLoopOp::Max
                    | BinaryLoopOp::Min
                    | BinaryLoopOp::Pow
                    | BinaryLoopOp::BitAnd
                    | BinaryLoopOp::BitOr
                    | BinaryLoopOp::BitXor,
                ..
            } => 4,
            Self::Binary {
                op: BinaryLoopOp::Mul | BinaryLoopOp::Div,
                ..
            } => 3,
            Self::Binary {
                op: BinaryLoopOp::Add | BinaryLoopOp::Sub,
                ..
            } => 2,
            Self::Compare { .. } | Self::Select { .. } => 1,
        }
    }
}

impl fmt::Display for LoopExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConstF32(v) => write!(f, "{v:?}"),
            Self::Var(v) => write!(f, "{v}"),
            Self::IndexAsF32(idx) => write!(f, "f32({idx})"),
            Self::Load { buf, index } => write!(f, "{buf}[{index}]"),
            Self::Unary { op, arg } => write!(f, "{}({arg})", op.as_str()),
            Self::IsNan(arg) => write!(f, "isnan({arg})"),
            Self::DequantI8 {
                val,
                scale,
                zero_point,
            } => write!(f, "dequant_i8({val}, scale={scale:?}, zp={zero_point})"),
            Self::Binary { op, lhs, rhs } => match op {
                BinaryLoopOp::Max => write!(f, "max({lhs}, {rhs})"),
                BinaryLoopOp::Min => write!(f, "min({lhs}, {rhs})"),
                BinaryLoopOp::Pow => write!(f, "pow({lhs}, {rhs})"),
                BinaryLoopOp::BitAnd => write!(f, "bit_and({lhs}, {rhs})"),
                BinaryLoopOp::BitOr => write!(f, "bit_or({lhs}, {rhs})"),
                BinaryLoopOp::BitXor => write!(f, "bit_xor({lhs}, {rhs})"),
                BinaryLoopOp::Add | BinaryLoopOp::Sub | BinaryLoopOp::Mul | BinaryLoopOp::Div => {
                    let sym = match op {
                        BinaryLoopOp::Add => "+",
                        BinaryLoopOp::Sub => "-",
                        BinaryLoopOp::Mul => "*",
                        BinaryLoopOp::Div => "/",
                        _ => "",
                    };
                    let my_p = self.precedence();
                    if lhs.precedence() < my_p {
                        write!(f, "({lhs})")?;
                    } else {
                        write!(f, "{lhs}")?;
                    }
                    write!(f, " {sym} ")?;
                    if rhs.precedence() < my_p
                        || (rhs.precedence() == my_p
                            && matches!(op, BinaryLoopOp::Sub | BinaryLoopOp::Div))
                    {
                        write!(f, "({rhs})")
                    } else {
                        write!(f, "{rhs}")
                    }
                }
            },
            Self::Compare { op, lhs, rhs } => write!(f, "({lhs} {} {rhs})", op.symbol()),
            Self::Select {
                cond,
                on_true,
                on_false,
            } => write!(f, "select({cond}, {on_true}, {on_false})"),
        }
    }
}

/// Typed boolean condition in [`LoopStmt::If`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LoopCond {
    /// Checks `lo <= expr && expr < hi`.
    InBounds { expr: IndexExpr, lo: i64, hi: i64 },
    /// Logical conjunction `a && b`.
    And(Box<LoopCond>, Box<LoopCond>),
    /// Checks `expr != 0.0`.
    NonZero(LoopExpr),
}

impl LoopCond {
    pub fn in_bounds(expr: IndexExpr, lo: i64, hi: i64) -> Self {
        Self::InBounds { expr, lo, hi }
    }

    pub fn and(lhs: LoopCond, rhs: LoopCond) -> Self {
        Self::And(Box::new(lhs), Box::new(rhs))
    }

    pub fn non_zero(expr: LoopExpr) -> Self {
        Self::NonZero(expr)
    }

    pub fn references_buffer(&self, buf_name: &str) -> bool {
        match self {
            Self::InBounds { expr, .. } => expr.references_buffer(buf_name),
            Self::And(a, b) => a.references_buffer(buf_name) || b.references_buffer(buf_name),
            Self::NonZero(e) => e.references_buffer(buf_name),
        }
    }

    pub fn rename_buffer(&mut self, from: &str, to: &str) {
        match self {
            Self::InBounds { expr, .. } => expr.rename_buffer(from, to),
            Self::And(a, b) => {
                a.rename_buffer(from, to);
                b.rename_buffer(from, to);
            }
            Self::NonZero(e) => e.rename_buffer(from, to),
        }
    }

    pub fn has_non_pointwise_access(&self, buf_name: &str, loop_var: &str) -> bool {
        match self {
            Self::InBounds { expr, .. } => expr.has_any_buffer_access(buf_name),
            Self::And(a, b) => {
                a.has_non_pointwise_access(buf_name, loop_var)
                    || b.has_non_pointwise_access(buf_name, loop_var)
            }
            Self::NonZero(e) => e.has_non_pointwise_access(buf_name, loop_var),
        }
    }
}

impl fmt::Display for LoopCond {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InBounds { expr, lo, hi } => write!(f, "{lo} <= {expr} < {hi}"),
            Self::And(a, b) => write!(f, "({a}) && ({b})"),
            Self::NonZero(e) => write!(f, "({e} != 0.0)"),
        }
    }
}

/// Constant initialization payload for [`LoopStmt::ConstFill`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstFillValues {
    Splat { value: f32, len: usize },
    Dense(Arc<[f32]>),
    SplatF64 { value: f64, len: usize },
    DenseF64(Vec<f64>),
    SplatInt { value: i64, len: usize },
    DenseInt(Vec<i64>),
}

/// Loop permutation order for CPU cache-blocked [`TiledGemmStmt`] lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GemmTileOrder {
    /// Classic inner-product order (`i -> j -> p`).
    Mnk,
    /// Broadcast-A / row-streaming order (`i -> p -> j`, unit-stride `rhs` and `dst`).
    #[default]
    Mkn,
    /// Column-stationary order (`j -> p -> i`).
    Nkm,
}

impl GemmTileOrder {
    /// Canonical lowercase name for Loop-IR display and comments.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mnk => "mnk",
            Self::Mkn => "mkn",
            Self::Nkm => "nkm",
        }
    }
}

/// Optional RHS dequantization transform for [`TiledGemmStmt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GemmRhsDequant {
    /// Multiply loaded `rhs` by per-column `scale_buf[j]` (`fused_dequant_matmul`).
    PerColScale { scale_buf: String },
    /// Affine INT8 dequantization `(rhs - zero_point) * scale` (`fused_qmatmul`).
    AffineI8 { scale: f32, zero_point: i64 },
}

/// Optional post-bias activation for [`TiledGemmStmt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GemmEpilogueAct {
    None,
    Relu,
    Silu,
    Gelu,
    Tanh,
    /// Multiply `(acc + bias)` by per-column `scale_buf[j]`.
    BiasScale {
        scale_buf: String,
    },
}

/// Optional fused bias + activation + residual epilogue for [`TiledGemmStmt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GemmEpilogue {
    /// Bias buffer identifier.
    pub bias: String,
    /// When `true`, `bias` is indexed by `j` (`bias_len <= n`); otherwise by `out_idx`.
    pub bias_broadcast_n: bool,
    /// Post-bias elementwise activation.
    pub activation: GemmEpilogueAct,
    /// Optional residual buffer added after activation, indexed by `out_idx`.
    pub residual: Option<String>,
}

/// Structured tiled matrix multiplication statement in [`LoopStmt`].
///
/// Lowered to cache-blocked, unit-stride vectorized loops on CPU targets (C99, Rust) and to
/// workgroup shared-memory tiled kernels with barriers on GPU targets (CUDA, HIP, MSL, OpenCL,
/// WGSL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TiledGemmStmt {
    pub dst: String,
    pub lhs: String,
    pub rhs: String,
    pub batch: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub lhs_transposed: bool,
    pub packed_rhs: bool,
    pub loop_order: GemmTileOrder,
    pub parallel: bool,
    pub vectorized: bool,
    pub unroll: usize,
    pub acc_dtype: LoopDType,
    pub lhs_prologue: Option<UnaryLoopOp>,
    pub rhs_dequant: Option<GemmRhsDequant>,
    pub epilogue: Option<GemmEpilogue>,
}

impl TiledGemmStmt {
    /// Total output elements (`batch * m * n`).
    pub fn total_out(&self) -> usize {
        self.batch
            .saturating_mul(self.m)
            .saturating_mul(self.n)
            .max(1)
    }

    /// Returns `true` if `buf_name` is referenced by any operand, dequant scale, or epilogue.
    pub fn references_buffer(&self, buf_name: &str) -> bool {
        if self.dst == buf_name || self.lhs == buf_name || self.rhs == buf_name {
            return true;
        }
        if let Some(GemmRhsDequant::PerColScale { scale_buf }) = &self.rhs_dequant
            && scale_buf == buf_name
        {
            return true;
        }
        if let Some(ep) = &self.epilogue {
            if ep.bias == buf_name {
                return true;
            }
            if let GemmEpilogueAct::BiasScale { scale_buf } = &ep.activation
                && scale_buf == buf_name
            {
                return true;
            }
            if ep.residual.as_deref() == Some(buf_name) {
                return true;
            }
        }
        false
    }

    /// Renames all buffer references matching `from` to `to`.
    pub fn rename_buffer(&mut self, from: &str, to: &str) {
        if self.dst == from {
            self.dst = to.to_string();
        }
        if self.lhs == from {
            self.lhs = to.to_string();
        }
        if self.rhs == from {
            self.rhs = to.to_string();
        }
        if let Some(GemmRhsDequant::PerColScale { scale_buf }) = &mut self.rhs_dequant
            && scale_buf == from
        {
            *scale_buf = to.to_string();
        }
        if let Some(ep) = &mut self.epilogue {
            if ep.bias == from {
                ep.bias = to.to_string();
            }
            if let GemmEpilogueAct::BiasScale { scale_buf } = &mut ep.activation
                && scale_buf == from
            {
                *scale_buf = to.to_string();
            }
            if let Some(res) = &mut ep.residual
                && res == from
            {
                *res = to.to_string();
            }
        }
    }
}

/// Statement in the progressive typed Loop IR ([`LoopModule`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LoopStmt {
    /// Comment annotation (`// ...`).
    Comment(String),
    /// Static buffer declaration (`float buf[N];`).
    Alloc { name: String, len: usize },
    /// Constant buffer initialization (`dst[0..N] = constant`).
    ConstFill {
        dst: String,
        values: ConstFillValues,
    },
    /// Scalar local binding (`let mut name = init;`).
    LetScalar { name: String, init: LoopExpr },
    /// Scalar local mutation (`name = expr;`).
    SetScalar { name: String, expr: LoopExpr },
    /// Bounded affine loop (`for var in (lower..upper).step_by(step)`).
    For {
        var: String,
        lower: usize,
        upper: usize,
        step: usize,
        parallel: bool,
        vectorized: bool,
        unroll: usize,
        body: Vec<LoopStmt>,
    },
    /// Conditional statement (`if cond { ... } else { ... }`).
    If {
        cond: LoopCond,
        then_body: Vec<LoopStmt>,
        else_body: Vec<LoopStmt>,
    },
    /// Indexed scalar assignment (`dst[idx] = expr;`).
    Assign {
        dst: String,
        index: IndexExpr,
        expr: LoopExpr,
    },
    /// Function call (`dst = callee(args...);`).
    Call {
        callee: String,
        args: Vec<String>,
        dst: String,
        dst_len: usize,
    },
    /// Structured tiled GEMM (shared-memory tiled on GPU; cache-blocked on CPU).
    TiledGemm(Box<TiledGemmStmt>),
}

impl LoopStmt {
    /// Returns `true` if `buf_name` is referenced anywhere inside this statement.
    pub fn references_buffer(&self, buf_name: &str) -> bool {
        match self {
            Self::Comment(_) | Self::Alloc { .. } => false,
            Self::ConstFill { dst, .. } => dst == buf_name,
            Self::LetScalar { init, .. } => init.references_buffer(buf_name),
            Self::SetScalar { expr, .. } => expr.references_buffer(buf_name),
            Self::For { body, .. } => body.iter().any(|s| s.references_buffer(buf_name)),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                cond.references_buffer(buf_name)
                    || then_body.iter().any(|s| s.references_buffer(buf_name))
                    || else_body.iter().any(|s| s.references_buffer(buf_name))
            }
            Self::Assign { dst, index, expr } => {
                dst == buf_name
                    || index.references_buffer(buf_name)
                    || expr.references_buffer(buf_name)
            }
            Self::Call { dst, args, .. } => dst == buf_name || args.iter().any(|a| a == buf_name),
            Self::TiledGemm(g) => g.references_buffer(buf_name),
        }
    }

    /// Renames buffer references from `from` to `to` across compute statements (excluding
    /// `Alloc`, whose alias elimination is handled by buffer reuse passes).
    pub fn rename_buffer(&mut self, from: &str, to: &str) {
        match self {
            Self::Comment(_) | Self::Alloc { .. } => {}
            Self::ConstFill { dst, .. } => {
                if dst == from {
                    *dst = to.to_string();
                }
            }
            Self::LetScalar { init, .. } => init.rename_buffer(from, to),
            Self::SetScalar { expr, .. } => expr.rename_buffer(from, to),
            Self::For { body, .. } => {
                for inner in body {
                    inner.rename_buffer(from, to);
                }
            }
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                cond.rename_buffer(from, to);
                for s in then_body {
                    s.rename_buffer(from, to);
                }
                for s in else_body {
                    s.rename_buffer(from, to);
                }
            }
            Self::Assign { dst, index, expr } => {
                if dst == from {
                    *dst = to.to_string();
                }
                index.rename_buffer(from, to);
                expr.rename_buffer(from, to);
            }
            Self::Call { dst, args, .. } => {
                if dst == from {
                    *dst = to.to_string();
                }
                for a in args {
                    if a == from {
                        *a = to.to_string();
                    }
                }
            }
            Self::TiledGemm(g) => g.rename_buffer(from, to),
        }
    }

    /// Returns `true` if `buf_name` is accessed inside `self` in a non-pointwise manner with
    /// respect to `loop_var`.
    pub fn has_non_pointwise_access(&self, buf_name: &str, loop_var: &str) -> bool {
        match self {
            Self::Comment(_) | Self::Alloc { .. } => false,
            Self::ConstFill { dst, .. } => dst == buf_name,
            Self::LetScalar { init, .. } => init.has_non_pointwise_access(buf_name, loop_var),
            Self::SetScalar { expr, .. } => expr.has_non_pointwise_access(buf_name, loop_var),
            Self::Assign { dst, index, expr } => {
                if dst == buf_name && !matches!(index, IndexExpr::Var(v) if v == loop_var) {
                    return true;
                }
                index.has_any_buffer_access(buf_name)
                    || expr.has_non_pointwise_access(buf_name, loop_var)
            }
            Self::For { body, .. } => body
                .iter()
                .any(|s| s.has_non_pointwise_access(buf_name, loop_var)),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                cond.has_non_pointwise_access(buf_name, loop_var)
                    || then_body
                        .iter()
                        .any(|s| s.has_non_pointwise_access(buf_name, loop_var))
                    || else_body
                        .iter()
                        .any(|s| s.has_non_pointwise_access(buf_name, loop_var))
            }
            Self::Call { dst, args, .. } => dst == buf_name || args.iter().any(|a| a == buf_name),
            Self::TiledGemm(g) => g.references_buffer(buf_name),
        }
    }
}

/// Lowered function kernel in [`LoopModule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopKernel {
    /// Sanitized function symbol name.
    pub name: String,
    /// Input buffer parameters `(name, num_elements)`.
    pub params: Vec<(String, usize)>,
    /// Ordered output buffer parameters `(name, num_elements)`.
    pub outputs: Vec<(String, usize)>,
    /// Whether the function was marked private visibility.
    pub is_private: bool,
    /// Per-buffer scalar element dtype (missing entries default to [`LoopDType::F32`]).
    #[serde(default)]
    pub buffer_dtypes: IndexMap<String, LoopDType>,
    /// Shared `f32` arena workspace length in elements (`0` when no arena reuse is active).
    #[serde(default)]
    pub arena_len: usize,
    /// Mapping from arena-backed `f32` intermediate buffer name to element offset in `cf_arena`.
    #[serde(default)]
    pub arena_offsets: IndexMap<String, usize>,
    /// Sequence of loop and buffer statements.
    pub body: Vec<LoopStmt>,
}

impl LoopKernel {
    /// Returns `true` if `name` is one of this kernel's output buffers.
    pub fn is_output_buffer(&self, name: &str) -> bool {
        self.outputs.iter().any(|(n, _)| n == name)
    }

    /// Returns the element [`LoopDType`] for `name`, defaulting to [`LoopDType::F32`].
    pub fn buffer_dtype(&self, name: &str) -> LoopDType {
        self.buffer_dtypes
            .get(name)
            .copied()
            .unwrap_or(LoopDType::F32)
    }

    /// Returns `true` if any parameter, output, local buffer, or constant uses `dt`.
    pub fn uses_dtype(&self, dt: LoopDType) -> bool {
        self.buffer_dtypes.values().any(|&v| v == dt)
    }

    /// Returns `true` if any buffer in this kernel has a non-`f32` native dtype.
    pub fn uses_non_f32_types(&self) -> bool {
        self.buffer_dtypes.values().any(|&v| v != LoopDType::F32)
    }

    /// Returns `true` if any buffer uses an integer or 16-bit storage type (`stddef`/`stdint`).
    pub fn uses_int_or_half_types(&self) -> bool {
        self.buffer_dtypes
            .values()
            .any(|v| v.is_int() || v.is_half_storage() || *v == LoopDType::Bool)
    }
}

/// Progressive Loop IR module lowered from a Tensor-level [`crate::mlir::Module`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopModule {
    /// Module name.
    pub name: String,
    /// Lowered kernel functions.
    pub kernels: Vec<LoopKernel>,
}

fn sanitize_ctrl(s: &str) -> String {
    s.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

impl fmt::Display for LoopModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "// CastForge Progressive Loop IR (module: {})",
            sanitize_ctrl(&self.name)
        )?;
        for kernel in &self.kernels {
            let params_str = kernel
                .params
                .iter()
                .map(|(n, len)| {
                    let dt = kernel.buffer_dtype(n).ir_name();
                    format!("{n}: &{dt}[{len}]")
                })
                .collect::<Vec<_>>()
                .join(", ");
            if kernel.outputs.len() == 1 {
                let (out_name, out_len) = &kernel.outputs[0];
                let out_dt = kernel.buffer_dtype(out_name).ir_name();
                writeln!(
                    f,
                    "kernel @{}({}) -> {out_name}: &mut {out_dt}[{out_len}] {{",
                    kernel.name, params_str
                )?;
            } else {
                let outs_str = kernel
                    .outputs
                    .iter()
                    .map(|(n, len)| {
                        let dt = kernel.buffer_dtype(n).ir_name();
                        format!("{n}: &mut {dt}[{len}]")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(
                    f,
                    "kernel @{}({}) -> ({outs_str}) {{",
                    kernel.name, params_str
                )?;
            }
            for stmt in &kernel.body {
                fmt_stmt(f, kernel, stmt, 1)?;
            }
            writeln!(f, "}}")?;
        }
        Ok(())
    }
}

fn fmt_stmt(
    f: &mut fmt::Formatter<'_>,
    kernel: &LoopKernel,
    stmt: &LoopStmt,
    indent: usize,
) -> fmt::Result {
    let pad = "  ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => writeln!(f, "{pad}// {}", sanitize_ctrl(c)),
        LoopStmt::Alloc { name, len } => {
            let dt = kernel.buffer_dtype(name).ir_name();
            writeln!(f, "{pad}alloc {name}: {dt}[{len}]")
        }
        LoopStmt::ConstFill { dst, values } => match values {
            ConstFillValues::Splat { value, len } => {
                writeln!(f, "{pad}fill {dst}[0..{len}] = splat({value:?})")
            }
            ConstFillValues::Dense(vals) => {
                writeln!(
                    f,
                    "{pad}fill {dst}[0..{}] = dense({} vals)",
                    vals.len(),
                    vals.len()
                )
            }
            ConstFillValues::SplatF64 { value, len } => {
                writeln!(f, "{pad}fill {dst}[0..{len}] = splat_f64({value:?})")
            }
            ConstFillValues::DenseF64(vals) => {
                writeln!(
                    f,
                    "{pad}fill {dst}[0..{}] = dense_f64({} vals)",
                    vals.len(),
                    vals.len()
                )
            }
            ConstFillValues::SplatInt { value, len } => {
                writeln!(f, "{pad}fill {dst}[0..{len}] = splat_int({value})")
            }
            ConstFillValues::DenseInt(vals) => {
                writeln!(
                    f,
                    "{pad}fill {dst}[0..{}] = dense_int({} vals)",
                    vals.len(),
                    vals.len()
                )
            }
        },
        LoopStmt::LetScalar { name, init } => writeln!(f, "{pad}let {name} = {init}"),
        LoopStmt::SetScalar { name, expr } => writeln!(f, "{pad}{name} = {expr}"),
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
            let mut tags = Vec::new();
            if *parallel {
                tags.push("parallel".to_string());
            }
            if *vectorized {
                tags.push("vectorize".to_string());
            }
            if *unroll > 1 {
                tags.push(format!("unroll({unroll})"));
            }
            let attr = if tags.is_empty() {
                String::new()
            } else {
                format!(" #[{}]", tags.join(", "))
            };
            writeln!(f, "{pad}for {var} in {lower}..{upper} step {step}{attr} {{")?;
            for inner in body {
                fmt_stmt(f, kernel, inner, indent + 1)?;
            }
            writeln!(f, "{pad}}}")
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            writeln!(f, "{pad}if {cond} {{")?;
            for s in then_body {
                fmt_stmt(f, kernel, s, indent + 1)?;
            }
            if !else_body.is_empty() {
                writeln!(f, "{pad}}} else {{")?;
                for s in else_body {
                    fmt_stmt(f, kernel, s, indent + 1)?;
                }
            }
            writeln!(f, "{pad}}}")
        }
        LoopStmt::Assign { dst, index, expr } => {
            writeln!(f, "{pad}{dst}[{index}] = {expr}")
        }
        LoopStmt::Call {
            callee,
            args,
            dst,
            dst_len,
        } => {
            let dt = kernel.buffer_dtype(dst).ir_name();
            writeln!(
                f,
                "{pad}{dst}: {dt}[{dst_len}] = call @{callee}({})",
                args.join(", ")
            )
        }
        LoopStmt::TiledGemm(g) => {
            let mut tags = Vec::new();
            if g.parallel {
                tags.push("parallel".to_string());
            }
            if g.vectorized {
                tags.push("vectorize".to_string());
            }
            if g.unroll > 1 {
                tags.push(format!("unroll({})", g.unroll));
            }
            let attr = if tags.is_empty() {
                String::new()
            } else {
                format!(" #[{}]", tags.join(", "))
            };
            writeln!(
                f,
                "{pad}tiled_gemm {} = {} @ {} [B={}, M={}, K={}, N={}] \
                 tiles=({},{},{}) order={} acc={}{attr}",
                g.dst,
                g.lhs,
                g.rhs,
                g.batch,
                g.m,
                g.k,
                g.n,
                g.tile_m,
                g.tile_n,
                g.tile_k,
                g.loop_order.as_str(),
                g.acc_dtype.ir_name(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::IndexExpr;

    #[test]
    fn index_expr_ops_build_expected_ast_and_display() {
        let a = IndexExpr::var("a");
        let b = IndexExpr::u(4);

        let add = a.clone() + b.clone();
        assert_eq!(
            add,
            IndexExpr::Add(Box::new(a.clone()), Box::new(b.clone()))
        );
        assert_eq!(add.to_string(), "a + 4");

        let sub = a.clone() - b.clone();
        assert_eq!(
            sub,
            IndexExpr::Sub(Box::new(a.clone()), Box::new(b.clone()))
        );
        assert_eq!(sub.to_string(), "a - 4");

        let mul = a.clone() * b.clone();
        assert_eq!(
            mul,
            IndexExpr::Mul(Box::new(a.clone()), Box::new(b.clone()))
        );
        assert_eq!(mul.to_string(), "a * 4");

        let div = a.clone() / b.clone();
        assert_eq!(
            div,
            IndexExpr::Div(Box::new(a.clone()), Box::new(b.clone()))
        );
        assert_eq!(div.to_string(), "a / 4");

        let rem = a.clone() % b.clone();
        assert_eq!(rem, IndexExpr::Rem(Box::new(a), Box::new(b)));
        assert_eq!(rem.to_string(), "a % 4");
    }

    #[test]
    fn index_expr_ops_precedence_and_associativity() {
        let a = IndexExpr::var("a");
        let b = IndexExpr::var("b");
        let c = IndexExpr::var("c");

        let mul_add = a.clone() * b.clone() + c.clone();
        assert_eq!(mul_add.to_string(), "a * b + c");

        let add_mul = (a.clone() + b.clone()) * c.clone();
        assert_eq!(add_mul.to_string(), "(a + b) * c");

        let left_sub = a.clone() - b.clone() - c.clone();
        assert_eq!(left_sub.to_string(), "a - b - c");

        let right_sub = a.clone() - (b.clone() - c.clone());
        assert_eq!(right_sub.to_string(), "a - (b - c)");
        assert_ne!(left_sub, right_sub);

        let left_div = a.clone() / b.clone() / c.clone();
        assert_eq!(left_div.to_string(), "a / b / c");

        let right_div = a.clone() / (b.clone() / c.clone());
        assert_eq!(right_div.to_string(), "a / (b / c)");
        assert_ne!(left_div, right_div);

        let add_rem = (a.clone() + b.clone()) % c.clone();
        assert_eq!(add_rem.to_string(), "(a + b) % c");

        let left_add = (a.clone() + b.clone()) + c.clone();
        let right_add = a + (b + c);
        assert_ne!(left_add, right_add);
        assert_eq!(left_add.to_string(), "a + b + c");
        assert_eq!(right_add.to_string(), "a + b + c");
    }

    #[test]
    #[allow(deprecated)]
    fn index_expr_deprecated_shims_match_operators() {
        let a = IndexExpr::var("row");
        let b = IndexExpr::u(8);

        assert_eq!(IndexExpr::add(a.clone(), b.clone()), a.clone() + b.clone());
        assert_eq!(
            IndexExpr::add(a.clone(), b.clone()).to_string(),
            (a.clone() + b.clone()).to_string()
        );

        assert_eq!(IndexExpr::sub(a.clone(), b.clone()), a.clone() - b.clone());
        assert_eq!(
            IndexExpr::sub(a.clone(), b.clone()).to_string(),
            (a.clone() - b.clone()).to_string()
        );

        assert_eq!(IndexExpr::mul(a.clone(), b.clone()), a.clone() * b.clone());
        assert_eq!(
            IndexExpr::mul(a.clone(), b.clone()).to_string(),
            (a.clone() * b.clone()).to_string()
        );

        assert_eq!(IndexExpr::div(a.clone(), b.clone()), a.clone() / b.clone());
        assert_eq!(
            IndexExpr::div(a.clone(), b.clone()).to_string(),
            (a.clone() / b.clone()).to_string()
        );

        assert_eq!(IndexExpr::rem(a.clone(), b.clone()), a.clone() % b.clone());
        assert_eq!(
            IndexExpr::rem(a.clone(), b.clone()).to_string(),
            (a % b).to_string()
        );
    }
}
