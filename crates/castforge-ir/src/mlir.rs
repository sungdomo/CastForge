//! Core MLIR-compatible SSA Compute Graph arena, type system, attributes, operations, blocks,
//! regions, and [`Module`] representation (`castforge::ir::mlir`).

use crate::TensorStore;
use anyhow::Result;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use slotmap::{SecondaryMap, SlotMap, new_key_type};
use smallvec::SmallVec;
use std::fmt;
use std::sync::Arc;

/// Element data types supported in tensor and scalar types.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    I1,
    I4,
    I8,
    I16,
    I32,
    I64,
    U4,
    U8,
    U16,
    U32,
    U64,
    F8E4M3FN,
    F8E5M2,
    F16,
    BF16,
    F32,
    F64,
    Index,
    QuantUniform {
        storage_type: Box<DType>,
        expressed_type: Box<DType>,
        scale: String,
        zero_point: i64,
    },
}

impl DType {
    pub fn bit_width(&self) -> usize {
        match self {
            DType::I1 => 1,
            DType::I4 | DType::U4 => 4,
            DType::I8 | DType::U8 | DType::F8E4M3FN | DType::F8E5M2 => 8,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 16,
            DType::I32 | DType::U32 | DType::F32 => 32,
            DType::I64 | DType::U64 | DType::F64 | DType::Index => 64,
            DType::QuantUniform { storage_type, .. } => storage_type.bit_width(),
        }
    }

    /// Returns the element storage byte width used by dense tensor encodings.
    pub(crate) const fn storage_byte_width(&self) -> usize {
        match self {
            DType::I1
            | DType::I4
            | DType::U4
            | DType::I8
            | DType::U8
            | DType::F8E4M3FN
            | DType::F8E5M2
            | DType::QuantUniform { .. } => 1,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::Index => 8,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(
            self,
            DType::F8E4M3FN | DType::F8E5M2 | DType::F16 | DType::BF16 | DType::F32 | DType::F64
        )
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::I1 => write!(f, "i1"),
            DType::I4 => write!(f, "i4"),
            DType::I8 => write!(f, "i8"),
            DType::I16 => write!(f, "i16"),
            DType::I32 => write!(f, "i32"),
            DType::I64 => write!(f, "i64"),
            DType::U4 => write!(f, "ui4"),
            DType::U8 => write!(f, "ui8"),
            DType::U16 => write!(f, "ui16"),
            DType::U32 => write!(f, "ui32"),
            DType::U64 => write!(f, "ui64"),
            DType::F8E4M3FN => write!(f, "f8E4M3FN"),
            DType::F8E5M2 => write!(f, "f8E5M2"),
            DType::F16 => write!(f, "f16"),
            DType::BF16 => write!(f, "bf16"),
            DType::F32 => write!(f, "f32"),
            DType::F64 => write!(f, "f64"),
            DType::Index => write!(f, "index"),
            DType::QuantUniform {
                storage_type,
                expressed_type,
                scale,
                zero_point,
            } => write!(
                f,
                "!quant.uniform<{storage_type}:{expressed_type},{scale}:{zero_point}>"
            ),
        }
    }
}

/// Tensor dimension (static, dynamic `?`, or symbolic).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dim {
    Static(i64),
    Dynamic,
    Symbolic(String),
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Static(d) => write!(f, "{d}"),
            Dim::Dynamic => write!(f, "?"),
            Dim::Symbolic(s) => write!(f, "{s}"),
        }
    }
}

/// Ranked or unranked tensor type (`tensor<4x8xf32>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorType {
    pub shape: Vec<Dim>,
    pub dtype: DType,
    pub encoding: Option<String>,
}

impl TensorType {
    pub fn new(shape: Vec<Dim>, dtype: DType) -> Self {
        Self {
            shape,
            dtype,
            encoding: None,
        }
    }

    pub fn static_shape(dims: &[i64], dtype: DType) -> Self {
        Self {
            shape: dims.iter().copied().map(Dim::Static).collect(),
            dtype,
            encoding: None,
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Maximum allowed tensor rank (number of dimensions) enforced across IR parsers.
    pub const MAX_TENSOR_RANK: usize = 64;

    /// Maximum allowed number of elements in a single static tensor by default (`10^9` elements).
    pub const MAX_TENSOR_ELEMENTS: i64 = 1_000_000_000;

    /// Returns the currently configured maximum allowed static tensor element count.
    pub fn max_tensor_elements() -> i64 {
        MAX_TENSOR_ELEMENTS_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Configures the global maximum static tensor element limit (clamped to at least `1`).
    pub fn set_max_tensor_elements(limit: i64) {
        MAX_TENSOR_ELEMENTS_LIMIT.store(limit.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn num_elements(&self) -> Option<i64> {
        let mut prod = 1i64;
        for d in &self.shape {
            match d {
                Dim::Static(n) if *n >= 0 => prod = prod.checked_mul(*n)?,
                _ => return None,
            }
        }
        Some(prod)
    }

    /// Returns the checked byte footprint of this static tensor, or `None` if dynamic/overflowing.
    pub fn checked_byte_len(&self) -> Option<usize> {
        let elems = usize::try_from(self.num_elements()?).ok()?;
        elems.checked_mul(self.dtype.storage_byte_width())
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tensor<")?;
        for d in &self.shape {
            write!(f, "{d}x")?;
        }
        write!(f, "{}", self.dtype)?;
        if let Some(enc) = &self.encoding {
            write!(f, ", {enc}")?;
        }
        write!(f, ">")
    }
}

/// IR Type representation (compatible with MLIR type system).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Type {
    Tensor(TensorType),
    Scalar(DType),
    Tuple(Vec<Type>),
    Function {
        inputs: Vec<Type>,
        results: Vec<Type>,
    },
    Opaque(String),
}

impl Type {
    pub fn as_tensor(&self) -> Option<&TensorType> {
        match self {
            Type::Tensor(t) => Some(t),
            _ => None,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Tensor(t) => write!(f, "{t}"),
            Type::Scalar(d) => write!(f, "{d}"),
            Type::Tuple(items) => {
                write!(f, "tuple<")?;
                for (i, ty) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{ty}")?;
                }
                write!(f, ">")
            }
            Type::Function { inputs, results } => {
                write!(f, "(")?;
                for (i, inp) in inputs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{inp}")?;
                }
                write!(f, ") -> ")?;
                if results.len() == 1 {
                    write!(f, "{}", results[0])
                } else {
                    write!(f, "(")?;
                    for (i, res) in results.iter().enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{res}")?;
                    }
                    write!(f, ")")
                }
            }
            Type::Opaque(raw) => write!(f, "{raw}"),
        }
    }
}

/// Compile-time attributes attached to MLIR/StableHLO operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Attribute {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    SymbolRef(String),
    Type(Type),
    Array(Vec<Attribute>),
    DenseIntArray(Vec<i64>),
    DenseF64Array(Vec<f64>),
    DenseElements {
        ty: TensorType,
        raw_literal: Arc<str>,
    },
    /// Reference to a weight tensor stored in the Module's `TensorStore`
    TensorRef {
        key: String,
        ty: TensorType,
    },
    Dictionary(IndexMap<String, Attribute>),
    Opaque(String),
}

impl Attribute {
    /// Constructs a scalar splat `Attribute::DenseElements` directly from a single `f32` value
    /// without allocating or formatting a dense element vector.
    pub fn splat_f32(ty: TensorType, value: f32) -> Self {
        Attribute::DenseElements {
            ty,
            raw_literal: Arc::from(format!("{value:?}")),
        }
    }

    pub fn as_int_slice(&self) -> Option<&[i64]> {
        match self {
            Attribute::DenseIntArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Attribute::String(s) | Attribute::SymbolRef(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// If this attribute is a scalar/splat `DenseElements` constant (e.g., `dense<0.0>` or a
    /// bracketed literal where all elements are identical), parses and returns its scalar `f64`
    /// value.
    pub fn as_splat_f64(&self) -> Option<f64> {
        match self {
            Attribute::DenseElements { raw_literal, .. } => {
                let s = raw_literal.trim();
                if !s.starts_with('[') {
                    return s.parse::<f64>().ok();
                }
                let mut first: Option<f64> = None;
                for tok in s.split(',') {
                    let tok = crate::tensor_store::trim_dense_element(tok);
                    if tok.is_empty() {
                        continue;
                    }
                    let val = tok.parse::<f64>().ok()?;
                    match first {
                        None => first = Some(val),
                        Some(f) if (val - f) == 0.0 => {}
                        Some(_) => return None,
                    }
                }
                first
            }
            Attribute::Float(f) => Some(*f),
            Attribute::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn is_splat_zero(&self) -> bool {
        self.as_splat_f64().map(|v| v == 0.0).unwrap_or(false)
    }

    pub fn is_splat_one(&self) -> bool {
        self.as_splat_f64()
            .map(|v| (v - 1.0).abs() < f64::EPSILON)
            .unwrap_or(false)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Attribute::Float(f) => Some(*f),
            _ => None,
        }
    }
}

impl fmt::Display for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Attribute::Bool(b) => write!(f, "{b}"),
            Attribute::Int(i) => write!(f, "{i}"),
            Attribute::Float(v) => write!(f, "{v:?}"),
            Attribute::String(s) => write!(f, "\"{}\"", s.escape_default()),
            Attribute::SymbolRef(s) => write!(f, "@{s}"),
            Attribute::Type(ty) => write!(f, "{ty}"),
            Attribute::Array(items) => {
                write!(f, "[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{item}")?;
                }
                write!(f, "]")
            }
            Attribute::DenseIntArray(vals) => {
                write!(f, "array<i64: ")?;
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v}")?;
                }
                write!(f, ">")
            }
            Attribute::DenseF64Array(vals) => {
                write!(f, "array<f64: ")?;
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v:?}")?;
                }
                write!(f, ">")
            }
            Attribute::DenseElements { ty, raw_literal } => {
                write!(f, "dense<{raw_literal}> : {ty}")
            }
            Attribute::TensorRef { key, ty } => {
                write!(f, "dense_resource<{key}> : {ty}")
            }
            Attribute::Dictionary(map) => {
                write!(f, "{{")?;
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{k} = {v}")?;
                }
                write!(f, "}}")
            }
            Attribute::Opaque(raw) => write!(f, "{raw}"),
        }
    }
}

/// Optional source and IR context attached to verification diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VerifyContext {
    pub func_name: Option<String>,
    pub ssa_result: Option<String>,
    pub location: Location,
}

impl VerifyContext {
    /// Returns `true` when no enclosing function, SSA result, or source location is set.
    pub fn is_empty(&self) -> bool {
        self.func_name.is_none() && self.ssa_result.is_none() && self.location == Location::Unknown
    }

    /// Formats the available context fields as a human-readable prefix ending in `": "`,
    /// or returns an empty string when no context is present.
    pub fn format_prefix(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut parts = Vec::new();
        match (&self.func_name, &self.ssa_result) {
            (Some(f), Some(r)) => parts.push(format!("in @{f} (%{r})")),
            (Some(f), None) => parts.push(format!("in @{f}")),
            (None, Some(r)) => parts.push(format!("(%{r})")),
            (None, None) => {}
        }
        if self.location != Location::Unknown {
            parts.push(format!("at {}", self.location));
        }
        format!("{}: ", parts.join(" "))
    }
}

#[derive(Debug)]
pub enum VerifyError {
    InvalidRootRegion,
    DanglingOperand {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    DanglingResult {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    DanglingRegion {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    DanglingBlockArgument,
    DanglingBlock,
    DanglingOp,
    InvalidValueDef,
    DuplicateBlock {
        block_index: usize,
        label: Option<String>,
        func_name: Option<String>,
    },
    DuplicateOp {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    ArenaKeyMismatch {
        kind: &'static str,
    },
    TerminatorNotLast {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    UseBeforeDef {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    UnresolvedCallee {
        callee: String,
        ctx: Box<VerifyContext>,
    },
    CallArityMismatch {
        callee: String,
        expected: usize,
        got: usize,
        ctx: Box<VerifyContext>,
    },
    OpArityMismatch {
        op_name: String,
        expected: usize,
        got: usize,
        ctx: Box<VerifyContext>,
    },
    NonDominatingUse {
        op_name: String,
        ctx: Box<VerifyContext>,
    },
    ImplicitBroadcast {
        op_name: String,
        lhs_shape: String,
        rhs_shape: String,
        ctx: Box<VerifyContext>,
    },
    ShapeOrAttributeMismatch {
        op_name: String,
        detail: String,
        ctx: Box<VerifyContext>,
    },
    ParentBlockIndexMismatch {
        op_name: String,
    },
    UseDefIndexMismatch {
        expected: usize,
        tracked: usize,
    },
    RegionRefCountMismatch {
        expected: usize,
        tracked: usize,
    },
    Multiple(Vec<VerifyError>),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyError::InvalidRootRegion => {
                write!(f, "Module root_region does not exist in regions arena")
            }
            VerifyError::DanglingOperand { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` references missing operand ValueId",
                    ctx.format_prefix()
                )
            }
            VerifyError::DanglingResult { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` references missing result ValueId",
                    ctx.format_prefix()
                )
            }
            VerifyError::DanglingRegion { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` references missing RegionId",
                    ctx.format_prefix()
                )
            }
            VerifyError::DanglingBlockArgument => {
                write!(f, "Block references missing argument ValueId")
            }
            VerifyError::DanglingBlock => write!(f, "Region references missing BlockId"),
            VerifyError::DanglingOp => write!(f, "Block references missing OpId"),
            VerifyError::InvalidValueDef => write!(
                f,
                "SSA Value definition metadata does not match owning Operation or Block"
            ),
            VerifyError::DuplicateBlock {
                block_index,
                label,
                func_name,
            } => {
                if let Some(func) = func_name {
                    write!(f, "in @{func}: ")?;
                }
                match label {
                    Some(lbl) => write!(
                        f,
                        "Block `^{lbl}` (index {block_index}) is referenced by more than one Region"
                    ),
                    None => write!(
                        f,
                        "Block `^bb{block_index}` is referenced by more than one Region"
                    ),
                }
            }
            VerifyError::DuplicateOp { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` appears in more than one Block",
                    ctx.format_prefix()
                )
            }
            VerifyError::ArenaKeyMismatch { kind } => {
                write!(f, "SlotMap key identity mismatch for `{kind}`")
            }
            VerifyError::TerminatorNotLast { op_name, ctx } => {
                write!(
                    f,
                    "{}Terminator operation `{op_name}` is not the final operation in its block",
                    ctx.format_prefix()
                )
            }
            VerifyError::UseBeforeDef { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` uses operand before its definition in scope",
                    ctx.format_prefix()
                )
            }
            VerifyError::UnresolvedCallee { callee, ctx } => {
                write!(
                    f,
                    "{}Call operation references undefined function `@{callee}`",
                    ctx.format_prefix()
                )
            }
            VerifyError::CallArityMismatch {
                callee,
                expected,
                got,
                ctx,
            } => {
                write!(
                    f,
                    "{}Call to `@{callee}` passes {got} operand(s), expected {expected}",
                    ctx.format_prefix()
                )
            }
            VerifyError::ShapeOrAttributeMismatch {
                op_name,
                detail,
                ctx,
            } => {
                write!(
                    f,
                    "{}Operation `{op_name}` failed shape/attribute verification: {detail}",
                    ctx.format_prefix()
                )
            }
            VerifyError::OpArityMismatch {
                op_name,
                expected,
                got,
                ctx,
            } => {
                write!(
                    f,
                    "{}Operation `{op_name}` has {got} operand(s), expected {expected}",
                    ctx.format_prefix()
                )
            }
            VerifyError::NonDominatingUse { op_name, ctx } => {
                write!(
                    f,
                    "{}Operation `{op_name}` uses operand from a non-dominating sibling block",
                    ctx.format_prefix()
                )
            }
            VerifyError::ImplicitBroadcast {
                op_name,
                lhs_shape,
                rhs_shape,
                ctx,
            } => {
                write!(
                    f,
                    "{}Operation `{op_name}` has mismatched operand shapes \
                     ({lhs_shape} vs {rhs_shape}); StableHLO forbids implicit broadcast",
                    ctx.format_prefix()
                )
            }
            VerifyError::ParentBlockIndexMismatch { op_name } => {
                write!(f, "Parent-block index mismatch for operation `{op_name}`")
            }
            VerifyError::UseDefIndexMismatch { expected, tracked } => {
                write!(
                    f,
                    "Use-def index mismatch for value: expected {expected} use(s), \
                     tracked {tracked}"
                )
            }
            VerifyError::RegionRefCountMismatch { expected, tracked } => {
                write!(
                    f,
                    "Region ownership index mismatch: expected {expected} owner(s), \
                     tracked {tracked}"
                )
            }
            VerifyError::Multiple(errors) => {
                writeln!(f, "{} IR verification errors:", errors.len())?;
                for (i, err) in errors.iter().enumerate() {
                    if i + 1 < errors.len() {
                        writeln!(f, "  {}. {err}", i + 1)?;
                    } else {
                        write!(f, "  {}. {err}", i + 1)?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl VerifyError {
    /// Returns the source [`Location`] attached to this verification error, if any.
    pub fn location(&self) -> Option<&Location> {
        match self {
            VerifyError::DanglingOperand { ctx, .. }
            | VerifyError::DanglingResult { ctx, .. }
            | VerifyError::DanglingRegion { ctx, .. }
            | VerifyError::DuplicateOp { ctx, .. }
            | VerifyError::TerminatorNotLast { ctx, .. }
            | VerifyError::UseBeforeDef { ctx, .. }
            | VerifyError::UnresolvedCallee { ctx, .. }
            | VerifyError::CallArityMismatch { ctx, .. }
            | VerifyError::OpArityMismatch { ctx, .. }
            | VerifyError::NonDominatingUse { ctx, .. }
            | VerifyError::ImplicitBroadcast { ctx, .. }
            | VerifyError::ShapeOrAttributeMismatch { ctx, .. } => Some(&ctx.location),
            VerifyError::InvalidRootRegion
            | VerifyError::DanglingBlockArgument
            | VerifyError::DanglingBlock
            | VerifyError::DanglingOp
            | VerifyError::InvalidValueDef
            | VerifyError::DuplicateBlock { .. }
            | VerifyError::ArenaKeyMismatch { .. }
            | VerifyError::ParentBlockIndexMismatch { .. }
            | VerifyError::UseDefIndexMismatch { .. }
            | VerifyError::RegionRefCountMismatch { .. }
            | VerifyError::Multiple(_) => None,
        }
    }
}

impl std::error::Error for VerifyError {}

static MAX_TENSOR_ELEMENTS_LIMIT: std::sync::atomic::AtomicI64 =
    std::sync::atomic::AtomicI64::new(TensorType::MAX_TENSOR_ELEMENTS);

new_key_type! {
    pub struct OpId;
    pub struct ValueId;
    pub struct BlockId;
    pub struct RegionId;
}

impl ValueId {
    /// Returns the opaque 64-bit representation of this arena key for fast non-cryptographic
    /// hashing (e.g., GVN).
    #[inline]
    pub fn as_raw_u64(self) -> u64 {
        slotmap::Key::data(&self).as_ffi()
    }
}

/// Source location metadata (mirrors MLIR `loc(...)`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Location {
    #[default]
    Unknown,
    Named(String),
    FileLineCol {
        file: String,
        line: u32,
        col: u32,
    },
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Location::Unknown => write!(f, "loc(unknown)"),
            Location::Named(name) => write!(f, "loc(\"{name}\")"),
            Location::FileLineCol { file, line, col } => {
                write!(f, "loc(\"{file}\":{line}:{col})")
            }
        }
    }
}

/// Qualified operation name (`dialect.op_name`, e.g., `stablehlo.add`, `func.func`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OpName {
    pub dialect: String,
    pub name: String,
}

impl OpName {
    pub fn new(dialect: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            dialect: dialect.into(),
            name: name.into(),
        }
    }

    pub fn parse(qualified: &str) -> Self {
        if let Some((dialect, name)) = qualified.split_once('.') {
            Self::new(dialect, name)
        } else {
            Self::new("builtin", qualified)
        }
    }

    pub fn full_name(&self) -> String {
        if self.dialect == "builtin" && self.name == "module" {
            "builtin.module".to_string()
        } else {
            format!("{}.{}", self.dialect, self.name)
        }
    }
}

impl fmt::Display for OpName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.dialect, self.name)
    }
}

/// How an SSA Value is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueDef {
    OpResult { op: OpId, index: u32 },
    BlockArgument { block: BlockId, index: u32 },
}

/// An SSA Value in the compute graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Value {
    pub id: ValueId,
    /// Optional user-preserved SSA identifier (e.g., `arg0`, `0`, `hidden_states`).
    pub ssa_name: Option<String>,
    pub ty: Type,
    pub def: ValueDef,
}

/// Descriptor bundling the fields needed to construct a new [`Operation`].
#[derive(Debug, Clone)]
pub struct OpDesc {
    pub name: OpName,
    pub operands: SmallVec<[ValueId; 4]>,
    pub result_types: Vec<(Option<String>, Type)>,
    pub attributes: IndexMap<String, Attribute>,
    pub regions: Vec<RegionId>,
    pub custom_syntax: bool,
    pub location: Location,
}

impl OpDesc {
    /// Creates a descriptor with `name`, `custom_syntax: true`, `location: Location::Unknown`,
    /// and empty operand, result, attribute, and region collections.
    pub fn new(name: OpName) -> Self {
        Self {
            name,
            operands: SmallVec::new(),
            result_types: Vec::new(),
            attributes: IndexMap::new(),
            regions: Vec::new(),
            custom_syntax: true,
            location: Location::Unknown,
        }
    }
}

/// An MLIR-compatible Operation node in the arena.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operation {
    pub id: OpId,
    pub name: OpName,
    pub operands: SmallVec<[ValueId; 4]>,
    pub results: SmallVec<[ValueId; 2]>,
    pub attributes: IndexMap<String, Attribute>,
    pub regions: Vec<RegionId>,
    pub custom_syntax: bool,
    pub location: Location,
}

impl Operation {
    pub fn is_op(&self, dialect: &str, name: &str) -> bool {
        self.name.dialect == dialect && self.name.name == name
    }

    /// Returns true if this operation is a block/region terminator (`return`, `yield`, `br`, etc.).
    pub fn is_terminator(&self) -> bool {
        matches!(self.name.name.as_str(), "return" | "yield")
            || matches!(
                (self.name.dialect.as_str(), self.name.name.as_str()),
                ("cf", "br" | "cond_br") | ("scf", "condition")
            )
    }

    /// Returns true if nested regions of this operation are isolated from the enclosing SSA scope.
    pub fn is_isolated_from_above(&self) -> bool {
        matches!(
            (self.name.dialect.as_str(), self.name.name.as_str()),
            ("builtin", "module")
                | ("func", "func")
                | ("stablehlo", "reduce")
                | ("stablehlo", "reduce_window")
                | ("stablehlo", "sort")
                | ("stablehlo", "scatter")
                | ("stablehlo", "map")
        )
    }

    /// Returns true if this operation has no side effects and can be safely eliminated when unused.
    pub fn is_pure(&self) -> bool {
        if self.is_terminator() {
            return false;
        }
        match (self.name.dialect.as_str(), self.name.name.as_str()) {
            ("func", "return") | ("func", "func") | ("func", "call") => false,
            ("stablehlo", "composite") => {
                let comp_name = self.attributes.get("name").and_then(|a| a.as_str());
                !matches!(
                    comp_name,
                    Some(
                        "castforge.profile_region"
                            | "castforge.nan_guard"
                            | "castforge.kv_cache_update"
                            | "castforge.all_reduce"
                            | "castforge.send"
                            | "castforge.recv"
                    )
                )
            }
            ("stablehlo", "custom_call") => {
                // Unless marked has_side_effect = true, custom_call is pure
                !matches!(
                    self.attributes.get("has_side_effect"),
                    Some(Attribute::Bool(true))
                )
            }
            ("stablehlo", name) => !matches!(
                name,
                "send"
                    | "recv"
                    | "infeed"
                    | "outfeed"
                    | "after_all"
                    | "all_reduce"
                    | "all_gather"
                    | "reduce_scatter"
                    | "all_to_all"
                    | "collective_permute"
                    | "rng"
                    | "rng_bit_generator"
            ),
            ("castforge", name) => !matches!(
                name,
                "kv_cache_update"
                    | "all_reduce"
                    | "all_gather"
                    | "reduce_scatter"
                    | "all_to_all"
                    | "send"
                    | "recv"
                    | "stream_wait"
                    | "offload_to_host"
                    | "offload_to_device"
                    | "profile_region"
            ),
            _ => false,
        }
    }
}

/// A basic block containing a sequence of operations and block arguments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub id: BlockId,
    pub label: Option<String>,
    pub arguments: Vec<ValueId>,
    pub ops: Vec<OpId>,
}

/// A region containing one or more blocks (e.g., function body, module body, loop body).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    pub id: RegionId,
    pub blocks: Vec<BlockId>,
}

/// Adaptive per-value user list: inline `SmallVec` for low fanout, promoted to `HashMap` for
/// high fanout so insertion, removal, and lookup stay $O(1)$ even on heavily shared values.
#[derive(Debug, Clone)]
pub(crate) enum UseList {
    Inline(SmallVec<[(OpId, u32); 4]>),
    Hashed(std::collections::HashMap<OpId, u32>),
}

impl Default for UseList {
    fn default() -> Self {
        Self::Inline(SmallVec::new())
    }
}

impl UseList {
    const PROMOTE_THRESHOLD: usize = 8;

    fn add(&mut self, op_id: OpId, delta: u32) {
        if delta == 0 {
            return;
        }
        match self {
            Self::Inline(vec) => {
                for (id, cnt) in vec.iter_mut() {
                    if *id == op_id {
                        *cnt = cnt.saturating_add(delta);
                        return;
                    }
                }
                if vec.len() >= Self::PROMOTE_THRESHOLD {
                    let mut map = std::collections::HashMap::with_capacity(vec.len() + 4);
                    for (id, cnt) in vec.drain(..) {
                        map.insert(id, cnt);
                    }
                    map.insert(op_id, delta);
                    *self = Self::Hashed(map);
                } else {
                    vec.push((op_id, delta));
                }
            }
            Self::Hashed(map) => {
                let entry = map.entry(op_id).or_insert(0);
                *entry = entry.saturating_add(delta);
            }
        }
    }

    fn remove(&mut self, op_id: OpId, delta: u32) {
        if delta == 0 {
            return;
        }
        match self {
            Self::Inline(vec) => {
                if let Some(pos) = vec.iter().position(|(id, _)| *id == op_id) {
                    if vec[pos].1 <= delta {
                        vec.swap_remove(pos);
                    } else {
                        vec[pos].1 -= delta;
                    }
                }
            }
            Self::Hashed(map) => {
                if let Some(cnt) = map.get_mut(&op_id) {
                    if *cnt <= delta {
                        map.remove(&op_id);
                    } else {
                        *cnt -= delta;
                    }
                }
            }
        }
    }

    fn count_for(&self, op_id: OpId) -> u32 {
        match self {
            Self::Inline(vec) => vec
                .iter()
                .find_map(|&(id, cnt)| (id == op_id).then_some(cnt))
                .unwrap_or(0),
            Self::Hashed(map) => map.get(&op_id).copied().unwrap_or(0),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline(vec) => vec.len(),
            Self::Hashed(map) => map.len(),
        }
    }
}

/// Per-`ValueId` incremental use-def tracking entry.
#[derive(Debug, Clone, Default)]
pub(crate) struct ValueUseEntry {
    pub(crate) total_uses: usize,
    pub(crate) users: UseList,
}

/// Top-level CastForge Dual-Plane IR Module (SSA Compute Graph + Weight TensorStore).
#[derive(Debug, Clone, Serialize)]
pub struct Module {
    pub name: Option<String>,
    pub ops: SlotMap<OpId, Operation>,
    pub values: SlotMap<ValueId, Value>,
    pub blocks: SlotMap<BlockId, Block>,
    pub regions: SlotMap<RegionId, Region>,
    pub root_region: RegionId,
    pub tensor_store: TensorStore,
    /// Preserved GGUF v2/v3 metadata key-value pairs (e.g., `general.architecture`,
    /// hyperparameters, `tokenizer.ggml.*`) for lossless GGUF round-tripping.
    #[serde(default)]
    pub gguf_metadata: IndexMap<String, crate::GgufMetadataValue>,
    #[serde(skip)]
    pub(crate) op_parent_block: SecondaryMap<OpId, BlockId>,
    #[serde(skip)]
    pub(crate) op_block_pos: SecondaryMap<OpId, isize>,
    #[serde(skip)]
    pub(crate) block_shift_hint: SecondaryMap<BlockId, isize>,
    #[serde(skip)]
    pub(crate) block_tail_drift: SecondaryMap<BlockId, u8>,
    #[serde(skip)]
    pub(crate) value_uses: SecondaryMap<ValueId, ValueUseEntry>,
    #[serde(skip)]
    pub(crate) region_ref_counts: SecondaryMap<RegionId, usize>,
}

impl<'de> Deserialize<'de> for Module {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct ModuleData {
            name: Option<String>,
            ops: SlotMap<OpId, Operation>,
            values: SlotMap<ValueId, Value>,
            blocks: SlotMap<BlockId, Block>,
            regions: SlotMap<RegionId, Region>,
            root_region: RegionId,
            tensor_store: TensorStore,
            #[serde(default)]
            gguf_metadata: IndexMap<String, crate::GgufMetadataValue>,
        }
        let data = ModuleData::deserialize(deserializer)?;
        let mut module = Self {
            name: data.name,
            ops: data.ops,
            values: data.values,
            blocks: data.blocks,
            regions: data.regions,
            root_region: data.root_region,
            tensor_store: data.tensor_store,
            gguf_metadata: data.gguf_metadata,
            op_parent_block: SecondaryMap::new(),
            op_block_pos: SecondaryMap::new(),
            block_shift_hint: SecondaryMap::new(),
            block_tail_drift: SecondaryMap::new(),
            value_uses: SecondaryMap::new(),
            region_ref_counts: SecondaryMap::new(),
        };
        module.rebuild_indices();
        Ok(module)
    }
}

impl Default for Module {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Module {
    pub fn new(name: Option<String>) -> Self {
        let mut module = Self {
            name,
            ops: SlotMap::with_key(),
            values: SlotMap::with_key(),
            blocks: SlotMap::with_key(),
            regions: SlotMap::with_key(),
            root_region: RegionId::default(),
            tensor_store: TensorStore::default(),
            gguf_metadata: IndexMap::new(),
            op_parent_block: SecondaryMap::new(),
            op_block_pos: SecondaryMap::new(),
            block_shift_hint: SecondaryMap::new(),
            block_tail_drift: SecondaryMap::new(),
            value_uses: SecondaryMap::new(),
            region_ref_counts: SecondaryMap::new(),
        };
        let entry_block = module.create_block(None);
        let root_region = module.create_region(vec![entry_block]);
        module.root_region = root_region;
        module
    }

    /// Rebuilds all derived incremental indices (`op_parent_block`, block position hints,
    /// `value_uses`, and `region_ref_counts`) from the IR arenas.
    pub fn rebuild_indices(&mut self) {
        self.op_parent_block.clear();
        self.op_block_pos.clear();
        self.block_shift_hint.clear();
        self.block_tail_drift.clear();
        self.value_uses.clear();
        self.region_ref_counts.clear();

        for (block_id, block) in &self.blocks {
            for (pos, &op_id) in block.ops.iter().enumerate() {
                self.op_parent_block.insert(op_id, block_id);
                self.op_block_pos.insert(op_id, pos as isize);
            }
        }
        for (op_id, op) in &self.ops {
            for &operand in &op.operands {
                Self::record_use_in(&mut self.value_uses, operand, op_id, 1);
            }
            for &reg_id in &op.regions {
                if let Some(cnt) = self.region_ref_counts.get_mut(reg_id) {
                    *cnt += 1;
                } else {
                    self.region_ref_counts.insert(reg_id, 1);
                }
            }
        }
    }

    fn record_use_in(
        value_uses: &mut SecondaryMap<ValueId, ValueUseEntry>,
        val: ValueId,
        op_id: OpId,
        delta: u32,
    ) {
        if delta == 0 {
            return;
        }
        if let Some(entry) = value_uses.get_mut(val) {
            entry.total_uses = entry.total_uses.saturating_add(delta as usize);
            entry.users.add(op_id, delta);
        } else {
            let mut entry = ValueUseEntry {
                total_uses: delta as usize,
                users: UseList::default(),
            };
            entry.users.add(op_id, delta);
            value_uses.insert(val, entry);
        }
    }

    fn remove_use_in(
        value_uses: &mut SecondaryMap<ValueId, ValueUseEntry>,
        val: ValueId,
        op_id: OpId,
        delta: u32,
    ) {
        if delta == 0 {
            return;
        }
        let empty = if let Some(entry) = value_uses.get_mut(val) {
            entry.total_uses = entry.total_uses.saturating_sub(delta as usize);
            entry.users.remove(op_id, delta);
            entry.total_uses == 0
        } else {
            false
        };
        if empty {
            value_uses.remove(val);
        }
    }

    fn register_op_operands(&mut self, op_id: OpId, operands: &[ValueId]) {
        for &val in operands {
            Self::record_use_in(&mut self.value_uses, val, op_id, 1);
        }
    }

    fn unregister_op_operands(&mut self, op_id: OpId, operands: &[ValueId]) {
        for &val in operands {
            Self::remove_use_in(&mut self.value_uses, val, op_id, 1);
        }
    }

    fn register_op_regions(&mut self, regions: &[RegionId]) {
        for &reg_id in regions {
            if let Some(cnt) = self.region_ref_counts.get_mut(reg_id) {
                *cnt += 1;
            } else {
                self.region_ref_counts.insert(reg_id, 1);
            }
        }
    }

    pub(crate) fn attach_region_to_op(&mut self, op_id: OpId, region_id: RegionId) {
        if let Some(op) = self.ops.get_mut(op_id) {
            op.regions.push(region_id);
        }
        self.register_op_regions(&[region_id]);
    }

    fn locate_op_in_block(&self, block: BlockId, op_id: OpId) -> Option<usize> {
        let blk = self.blocks.get(block)?;
        let len = blk.ops.len();
        if len == 0 {
            return None;
        }
        if let Some(&hint) = self.op_block_pos.get(op_id) {
            let delta = self.block_shift_hint.get(block).copied().unwrap_or(0);
            let est = (hint + delta).clamp(0, (len - 1) as isize) as usize;
            if blk.ops[est] == op_id {
                return Some(est);
            }
            let max_dist = est.max(len - 1 - est);
            for d in 1..=max_dist {
                if est >= d && blk.ops[est - d] == op_id {
                    return Some(est - d);
                }
                if est + d < len && blk.ops[est + d] == op_id {
                    return Some(est + d);
                }
            }
            return None;
        }
        blk.ops.iter().position(|&id| id == op_id)
    }

    fn unlink_op_from_block_fast(&mut self, block: BlockId, op_id: OpId) -> bool {
        let Some(pos) = self.locate_op_in_block(block, op_id) else {
            return false;
        };
        let need_reindex = if let Some(blk) = self.blocks.get_mut(block) {
            let half = blk.ops.len() / 2;
            blk.ops.remove(pos);
            self.op_parent_block.remove(op_id);
            self.op_block_pos.remove(op_id);
            if pos < half {
                let new_delta = self
                    .block_shift_hint
                    .get(block)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(1);
                if new_delta.unsigned_abs() > 16 {
                    true
                } else {
                    self.block_shift_hint.insert(block, new_delta);
                    false
                }
            } else {
                false
            }
        } else {
            return false;
        };
        if need_reindex {
            self.reindex_block_positions(block);
        }
        true
    }

    fn reindex_block_positions(&mut self, block: BlockId) {
        self.block_shift_hint.remove(block);
        self.block_tail_drift.remove(block);
        if let Some(blk) = self.blocks.get(block) {
            for (pos, &op_id) in blk.ops.iter().enumerate() {
                self.op_parent_block.insert(op_id, block);
                self.op_block_pos.insert(op_id, pos as isize);
            }
        }
    }

    pub fn body_block(&self) -> BlockId {
        self.regions[self.root_region].blocks[0]
    }

    pub fn create_block(&mut self, label: Option<String>) -> BlockId {
        self.blocks.insert_with_key(|id| Block {
            id,
            label,
            arguments: Vec::new(),
            ops: Vec::new(),
        })
    }

    pub fn create_region(&mut self, blocks: Vec<BlockId>) -> RegionId {
        self.regions.insert_with_key(|id| Region { id, blocks })
    }

    pub fn add_block_argument(
        &mut self,
        block: BlockId,
        ssa_name: Option<String>,
        ty: Type,
    ) -> ValueId {
        let index = self.blocks[block].arguments.len() as u32;
        let val_id = self.values.insert_with_key(|id| Value {
            id,
            ssa_name,
            ty,
            def: ValueDef::BlockArgument { block, index },
        });
        self.blocks[block].arguments.push(val_id);
        val_id
    }

    pub fn add_operation(&mut self, block: BlockId, desc: OpDesc) -> OpId {
        let pos = self.blocks[block].ops.len();
        self.insert_operation_at(block, pos, desc)
    }

    /// Creates a new operation in the module arenas and registers its operand uses and nested
    /// region ownership without linking it into any block's operation list.
    ///
    /// Intended for batch block rewrites (such as [`BlockRewriter`]) that link many newly created
    /// operations into `block.ops` in a single linear pass.
    pub fn create_operation_unlinked(&mut self, desc: OpDesc) -> OpId {
        let OpDesc {
            name,
            operands,
            result_types,
            attributes,
            regions,
            custom_syntax,
            location,
        } = desc;
        let op_id = self.ops.insert_with_key(|id| Operation {
            id,
            name,
            operands,
            results: SmallVec::new(),
            attributes,
            regions,
            custom_syntax,
            location,
        });

        let mut results = SmallVec::with_capacity(result_types.len());
        for (idx, (ssa_name, ty)) in result_types.into_iter().enumerate() {
            let val_id = self.values.insert_with_key(|id| Value {
                id,
                ssa_name,
                ty,
                def: ValueDef::OpResult {
                    op: op_id,
                    index: idx as u32,
                },
            });
            results.push(val_id);
        }
        self.ops[op_id].results = results;
        let operands_copy = self.ops[op_id].operands.clone();
        let regions_copy = self.ops[op_id].regions.clone();
        self.register_op_operands(op_id, &operands_copy);
        self.register_op_regions(&regions_copy);
        op_id
    }

    /// Creates a new operation and inserts it at `index` (clamped to `block.ops.len()`) in
    /// `block`, updating parent-block, position, use-def, and region ownership indices.
    pub fn insert_operation_at(&mut self, block: BlockId, index: usize, desc: OpDesc) -> OpId {
        let _ = &self.blocks[block];
        let op_id = self.create_operation_unlinked(desc);
        self.insert_existing_op_at(block, index, op_id);
        op_id
    }

    /// Creates a new operation and inserts it immediately before `before_op` in `block`
    /// (or appends it to `block` if `before_op` is not found).
    pub fn insert_operation_before(
        &mut self,
        block: BlockId,
        before_op: OpId,
        desc: OpDesc,
    ) -> OpId {
        let pos = self
            .locate_op_in_block(block, before_op)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        self.insert_operation_at(block, pos, desc)
    }

    /// Creates a new operation and inserts it immediately after `after_op` in `block`
    /// (or appends it to `block` if `after_op` is not found).
    pub fn insert_operation_after(&mut self, block: BlockId, after_op: OpId, desc: OpDesc) -> OpId {
        let pos = self
            .locate_op_in_block(block, after_op)
            .map(|p| p + 1)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        self.insert_operation_at(block, pos, desc)
    }

    /// Replaces the full operand list of `op_id` while keeping incremental use-def indices in sync.
    pub fn set_operands(&mut self, op_id: OpId, operands: impl Into<SmallVec<[ValueId; 4]>>) {
        let new_operands = operands.into();
        let Some(old_operands) = self
            .ops
            .get_mut(op_id)
            .map(|op| std::mem::replace(&mut op.operands, new_operands))
        else {
            return;
        };
        let new_copy = self.ops[op_id].operands.clone();
        self.unregister_op_operands(op_id, &old_operands);
        self.register_op_operands(op_id, &new_copy);
    }

    /// Updates operand at `index` of `op_id` to `value` while keeping use-def indices in sync.
    /// Returns `true` if `op_id` existed and `index` was in bounds.
    pub fn set_operand(&mut self, op_id: OpId, index: usize, value: ValueId) -> bool {
        let Some(old) = self
            .ops
            .get_mut(op_id)
            .and_then(|op| op.operands.get_mut(index))
            .map(|slot| std::mem::replace(slot, value))
        else {
            return false;
        };
        if old != value {
            Self::remove_use_in(&mut self.value_uses, old, op_id, 1);
            Self::record_use_in(&mut self.value_uses, value, op_id, 1);
        }
        true
    }

    /// Clears all operands of `op_id` while keeping incremental use-def indices in sync.
    pub fn clear_operands(&mut self, op_id: OpId) {
        let Some(old_operands) = self
            .ops
            .get_mut(op_id)
            .map(|op| std::mem::take(&mut op.operands))
        else {
            return;
        };
        self.unregister_op_operands(op_id, &old_operands);
    }

    /// Appends `value` to `op_id`'s operands while keeping incremental use-def indices in sync.
    pub fn push_operand(&mut self, op_id: OpId, value: ValueId) {
        if let Some(op) = self.ops.get_mut(op_id) {
            op.operands.push(value);
            Self::record_use_in(&mut self.value_uses, value, op_id, 1);
        }
    }

    /// Swaps operands at indices `a` and `b` of `op_id` if both indices are in bounds.
    pub fn swap_operands(&mut self, op_id: OpId, a: usize, b: usize) {
        if let Some(op) = self.ops.get_mut(op_id)
            && a < op.operands.len()
            && b < op.operands.len()
        {
            op.operands.swap(a, b);
        }
    }

    /// Replaces all occurrences of `from` with `to` in `op_id`'s operands, updating use-def
    /// indices and returning the number of replaced operand slots.
    pub fn replace_operand_in_op(&mut self, op_id: OpId, from: ValueId, to: ValueId) -> usize {
        if from == to {
            return 0;
        }
        let Some(op) = self.ops.get_mut(op_id) else {
            return 0;
        };
        let mut count = 0u32;
        for slot in &mut op.operands {
            if *slot == from {
                *slot = to;
                count += 1;
            }
        }
        if count > 0 {
            Self::remove_use_in(&mut self.value_uses, from, op_id, count);
            Self::record_use_in(&mut self.value_uses, to, op_id, count);
        }
        count as usize
    }

    /// Replaces the entire operation list of `block`, synchronizing `op_parent_block` and
    /// position hints for both removed and retained operations.
    pub fn set_block_ops(&mut self, block: BlockId, new_ops: Vec<OpId>) {
        if let Some(blk) = self.blocks.get_mut(block) {
            for &old_id in &blk.ops {
                if self.op_parent_block.get(old_id) == Some(&block) {
                    self.op_parent_block.remove(old_id);
                    self.op_block_pos.remove(old_id);
                }
            }
            blk.ops = new_ops;
            self.reindex_block_positions(block);
        }
    }

    /// Retains only operations in `block` matching `predicate`, clearing `op_parent_block` for
    /// unlinked operations and refreshing block position hints.
    pub fn retain_block_ops<F: FnMut(OpId) -> bool>(&mut self, block: BlockId, mut predicate: F) {
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.ops.retain(|&id| {
                let keep = predicate(id);
                if !keep {
                    self.op_parent_block.remove(id);
                    self.op_block_pos.remove(id);
                }
                keep
            });
            self.reindex_block_positions(block);
        }
    }

    /// Moves `op_id` within `block` (or from its current block into `block`) to immediately
    /// before `before_op`.
    pub fn move_op_before(&mut self, block: BlockId, op_id: OpId, before_op: OpId) {
        if op_id == before_op {
            return;
        }
        if let Some(owner) = self.op_parent_block.get(op_id).copied() {
            self.unlink_op_from_block_fast(owner, op_id);
        }
        let pos = self
            .locate_op_in_block(block, before_op)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        self.insert_existing_op_at(block, pos, op_id);
    }

    /// Moves `op_id` within `block` (or from its current block into `block`) to immediately
    /// after `after_op`.
    pub fn move_op_after(&mut self, block: BlockId, op_id: OpId, after_op: OpId) {
        if op_id == after_op {
            return;
        }
        if let Some(owner) = self.op_parent_block.get(op_id).copied() {
            self.unlink_op_from_block_fast(owner, op_id);
        }
        let pos = self
            .locate_op_in_block(block, after_op)
            .map(|p| p + 1)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        self.insert_existing_op_at(block, pos, op_id);
    }

    /// Moves `op_id` to `index` (clamped to `block.ops.len()`) in `block`.
    pub fn move_op_to(&mut self, block: BlockId, op_id: OpId, index: usize) {
        if let Some(owner) = self.op_parent_block.get(op_id).copied() {
            self.unlink_op_from_block_fast(owner, op_id);
        }
        self.insert_existing_op_at(block, index, op_id);
    }

    /// Moves a slice of operations in order to immediately before `before_op` in `block`.
    pub fn move_ops_before(&mut self, block: BlockId, ops: &[OpId], before_op: OpId) {
        if ops.is_empty() || !self.blocks.contains_key(block) {
            return;
        }
        let mut seen = std::collections::HashSet::with_capacity(ops.len());
        let unique_ops: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&id| id != before_op && seen.insert(id))
            .collect();
        if unique_ops.is_empty() {
            return;
        }
        for &op_id in &unique_ops {
            if let Some(owner) = self.op_parent_block.get(op_id).copied() {
                self.unlink_op_from_block_fast(owner, op_id);
            }
        }
        let pos = self
            .locate_op_in_block(block, before_op)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.ops.splice(pos..pos, unique_ops);
            self.reindex_block_positions(block);
        }
    }

    /// Moves a slice of operations in order to immediately after `after_op` in `block`.
    pub fn move_ops_after(&mut self, block: BlockId, ops: &[OpId], after_op: OpId) {
        if ops.is_empty() || !self.blocks.contains_key(block) {
            return;
        }
        let mut seen = std::collections::HashSet::with_capacity(ops.len());
        let unique_ops: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&id| id != after_op && seen.insert(id))
            .collect();
        if unique_ops.is_empty() {
            return;
        }
        for &op_id in &unique_ops {
            if let Some(owner) = self.op_parent_block.get(op_id).copied() {
                self.unlink_op_from_block_fast(owner, op_id);
            }
        }
        let pos = self
            .locate_op_in_block(block, after_op)
            .map(|p| p + 1)
            .unwrap_or_else(|| self.blocks[block].ops.len());
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.ops.splice(pos..pos, unique_ops);
            self.reindex_block_positions(block);
        }
    }

    /// Moves a slice of operations in order to the front (index 0) of `block`.
    pub fn move_ops_to_front(&mut self, block: BlockId, ops: &[OpId]) {
        if ops.is_empty() || !self.blocks.contains_key(block) {
            return;
        }
        let mut seen = std::collections::HashSet::with_capacity(ops.len());
        let unique_ops: Vec<OpId> = ops.iter().copied().filter(|&id| seen.insert(id)).collect();
        for &op_id in &unique_ops {
            if let Some(owner) = self.op_parent_block.get(op_id).copied() {
                self.unlink_op_from_block_fast(owner, op_id);
            }
        }
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.ops.splice(0..0, unique_ops);
            self.reindex_block_positions(block);
        }
    }

    /// Replaces `target_op` in `block` with `replacement_ops` in place (unlinking `target_op`
    /// from `block` without deleting it from `self.ops`, and moving `replacement_ops` into its
    /// position).
    pub fn replace_block_op_with(
        &mut self,
        block: BlockId,
        target_op: OpId,
        replacement_ops: &[OpId],
    ) {
        if self.locate_op_in_block(block, target_op).is_none()
            || replacement_ops.contains(&target_op)
        {
            return;
        }
        let mut seen = std::collections::HashSet::with_capacity(replacement_ops.len());
        let unique_repls: Vec<OpId> = replacement_ops
            .iter()
            .copied()
            .filter(|&id| seen.insert(id))
            .collect();
        for &op_id in &unique_repls {
            if let Some(owner) = self.op_parent_block.get(op_id).copied() {
                self.unlink_op_from_block_fast(owner, op_id);
            }
        }
        let Some(pos) = self.locate_op_in_block(block, target_op) else {
            return;
        };
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.ops.splice(pos..=pos, unique_repls);
            self.op_parent_block.remove(target_op);
            self.op_block_pos.remove(target_op);
            self.reindex_block_positions(block);
        }
    }

    fn insert_existing_op_at(&mut self, block: BlockId, index: usize, op_id: OpId) {
        let delta = self.block_shift_hint.get(block).copied().unwrap_or(0);
        let mut need_reindex = false;
        if let Some(blk) = self.blocks.get_mut(block) {
            let clamped = index.min(blk.ops.len());
            if clamped == blk.ops.len() {
                blk.ops.push(op_id);
                self.op_block_pos
                    .insert(op_id, (clamped as isize).saturating_sub(delta));
            } else {
                let half = blk.ops.len() / 2;
                blk.ops.insert(clamped, op_id);
                if clamped < half {
                    let new_delta = delta.saturating_add(1);
                    if new_delta.unsigned_abs() > 16 {
                        need_reindex = true;
                    } else {
                        self.block_shift_hint.insert(block, new_delta);
                        self.op_block_pos
                            .insert(op_id, (clamped as isize).saturating_sub(new_delta));
                    }
                } else {
                    self.op_block_pos
                        .insert(op_id, (clamped as isize).saturating_sub(delta));
                    let tail_len = blk.ops.len() - 1 - clamped;
                    if tail_len <= 32 {
                        for (offset, &tail_op) in blk.ops[clamped + 1..].iter().enumerate() {
                            let pos = clamped + 1 + offset;
                            self.op_block_pos
                                .insert(tail_op, (pos as isize).saturating_sub(delta));
                        }
                    } else {
                        let drift = self
                            .block_tail_drift
                            .get(block)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(1);
                        if drift > 16 {
                            need_reindex = true;
                        } else {
                            self.block_tail_drift.insert(block, drift);
                        }
                    }
                }
            }
            self.op_parent_block.insert(op_id, block);
        }
        if need_reindex {
            self.reindex_block_positions(block);
        }
    }

    /// Builds a reverse use-list map (`ValueId -> [OpId]`) from the incremental use-def index.
    pub fn build_use_map(&self) -> std::collections::HashMap<ValueId, SmallVec<[OpId; 4]>> {
        let mut uses: std::collections::HashMap<ValueId, SmallVec<[OpId; 4]>> =
            std::collections::HashMap::with_capacity(self.value_uses.len());
        for (val_id, entry) in &self.value_uses {
            if entry.total_uses == 0 {
                continue;
            }
            let list = uses.entry(val_id).or_default();
            match &entry.users {
                UseList::Inline(vec) => {
                    for &(op_id, cnt) in vec {
                        if cnt > 0 && self.ops.contains_key(op_id) && !list.contains(&op_id) {
                            list.push(op_id);
                        }
                    }
                }
                UseList::Hashed(map) => {
                    for (&op_id, &cnt) in map {
                        if cnt > 0 && self.ops.contains_key(op_id) && !list.contains(&op_id) {
                            list.push(op_id);
                        }
                    }
                }
            }
            if list.is_empty() {
                uses.remove(&val_id);
            }
        }
        uses
    }

    /// Rewrites all operand uses according to `rewrites` (following chains transitively with
    /// cycle protection) in $O(\sum \text{uses})$ time using the incremental use-def index.
    pub fn batch_replace_uses(
        &mut self,
        rewrites: &std::collections::HashMap<ValueId, ValueId>,
    ) -> usize {
        if rewrites.is_empty() {
            return 0;
        }
        let max_hops = rewrites.len().min(64);
        let mut resolved: std::collections::HashMap<ValueId, ValueId> =
            std::collections::HashMap::with_capacity(rewrites.len());
        for &orig in rewrites.keys() {
            let mut cur = orig;
            for _ in 0..max_hops {
                match rewrites.get(&cur) {
                    Some(&next) if next != cur => cur = next,
                    _ => break,
                }
            }
            if cur != orig {
                resolved.insert(orig, cur);
            }
        }
        if resolved.is_empty() {
            return 0;
        }
        let mut affected_ops: std::collections::HashSet<OpId> = std::collections::HashSet::new();
        for &from in resolved.keys() {
            if let Some(entry) = self.value_uses.get(from) {
                match &entry.users {
                    UseList::Inline(vec) => {
                        for &(op_id, _) in vec {
                            affected_ops.insert(op_id);
                        }
                    }
                    UseList::Hashed(map) => {
                        for &op_id in map.keys() {
                            affected_ops.insert(op_id);
                        }
                    }
                }
            }
        }
        let mut count = 0usize;
        for op_id in affected_ops {
            let Some(op) = self.ops.get_mut(op_id) else {
                continue;
            };
            let mut changes: SmallVec<[(ValueId, ValueId); 4]> = SmallVec::new();
            for operand in &mut op.operands {
                let orig = *operand;
                if let Some(&target) = resolved.get(&orig) {
                    *operand = target;
                    changes.push((orig, target));
                    count += 1;
                }
            }
            for (orig, target) in changes {
                Self::remove_use_in(&mut self.value_uses, orig, op_id, 1);
                Self::record_use_in(&mut self.value_uses, target, op_id, 1);
            }
        }
        count
    }

    /// Returns `(orphaned_ops, orphaned_values)` unreachable from `self.root_region`.
    pub fn audit_orphans(&self) -> (usize, usize) {
        let mut live_ops = std::collections::HashSet::with_capacity(self.ops.len());
        let mut live_vals = std::collections::HashSet::with_capacity(self.values.len());
        let mut stack = vec![self.root_region];
        let mut seen_regs = std::collections::HashSet::new();
        while let Some(reg_id) = stack.pop() {
            if !seen_regs.insert(reg_id) {
                continue;
            }
            let Some(reg) = self.regions.get(reg_id) else {
                continue;
            };
            for &blk_id in &reg.blocks {
                let Some(blk) = self.blocks.get(blk_id) else {
                    continue;
                };
                for &arg in &blk.arguments {
                    live_vals.insert(arg);
                }
                for &op_id in &blk.ops {
                    live_ops.insert(op_id);
                    if let Some(op) = self.ops.get(op_id) {
                        for &res in &op.results {
                            live_vals.insert(res);
                        }
                        for &child_reg in &op.regions {
                            stack.push(child_reg);
                        }
                    }
                }
            }
        }
        let orphan_ops = self.ops.len().saturating_sub(live_ops.len());
        let orphan_vals = self.values.len().saturating_sub(live_vals.len());
        (orphan_ops, orphan_vals)
    }

    /// Replace uses of `from` with `to` in operations matching `predicate` in
    /// $O(\text{uses})$ time using the incremental use-def index.
    pub fn replace_all_uses_if<F: FnMut(OpId) -> bool>(
        &mut self,
        from: ValueId,
        to: ValueId,
        mut predicate: F,
    ) -> usize {
        if from == to {
            return 0;
        }
        let user_ops: Vec<OpId> = match self.value_uses.get(from) {
            Some(entry) if entry.total_uses > 0 => match &entry.users {
                UseList::Inline(vec) => vec.iter().map(|&(id, _)| id).collect(),
                UseList::Hashed(map) => map.keys().copied().collect(),
            },
            _ => return 0,
        };
        let mut total_replaced = 0usize;
        for op_id in user_ops {
            if predicate(op_id) {
                total_replaced += self.replace_operand_in_op(op_id, from, to);
            }
        }
        total_replaced
    }

    /// Replace all uses of `from` with `to` in $O(\text{uses})$ time using the incremental
    /// use-def index.
    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) -> usize {
        if from == to {
            return 0;
        }
        let Some(entry) = self.value_uses.remove(from) else {
            return 0;
        };
        if entry.total_uses == 0 {
            return 0;
        }
        let mut total_replaced = 0usize;
        let rewrite_op = |ops: &mut SlotMap<OpId, Operation>,
                          value_uses: &mut SecondaryMap<ValueId, ValueUseEntry>,
                          op_id: OpId|
         -> usize {
            let Some(op) = ops.get_mut(op_id) else {
                return 0;
            };
            let mut op_count = 0u32;
            for operand in &mut op.operands {
                if *operand == from {
                    *operand = to;
                    op_count += 1;
                }
            }
            if op_count > 0 {
                Self::record_use_in(value_uses, to, op_id, op_count);
            }
            op_count as usize
        };
        match entry.users {
            UseList::Inline(vec) => {
                for (op_id, _) in vec {
                    total_replaced += rewrite_op(&mut self.ops, &mut self.value_uses, op_id);
                }
            }
            UseList::Hashed(map) => {
                for (op_id, _) in map {
                    total_replaced += rewrite_op(&mut self.ops, &mut self.value_uses, op_id);
                }
            }
        }
        total_replaced
    }

    /// Returns the live, unique consumer `OpId`s referencing `val` in $O(\text{uses})$ time
    /// from the incremental use-def index, filtering out stale operation IDs.
    ///
    /// Iteration order is unspecified (high-fanout values use `UseList::Hashed`); callers that
    /// depend on deterministic ordering should sort by block position or `OpId`.
    pub fn users_of(&self, val: ValueId) -> SmallVec<[OpId; 4]> {
        let Some(entry) = self.value_uses.get(val) else {
            return SmallVec::new();
        };
        if entry.total_uses == 0 {
            return SmallVec::new();
        }
        match &entry.users {
            UseList::Inline(vec) => {
                let mut users = SmallVec::with_capacity(vec.len());
                for &(op_id, cnt) in vec {
                    if cnt > 0 && self.ops.contains_key(op_id) && !users.contains(&op_id) {
                        users.push(op_id);
                    }
                }
                users
            }
            UseList::Hashed(map) => {
                let mut users = SmallVec::with_capacity(map.len());
                for (&op_id, &cnt) in map {
                    if cnt > 0 && self.ops.contains_key(op_id) {
                        users.push(op_id);
                    }
                }
                users
            }
        }
    }

    /// Count how many operation operands reference `val` in $O(1)$ time.
    pub fn use_count(&self, val: ValueId) -> usize {
        self.value_uses.get(val).map_or(0, |entry| entry.total_uses)
    }

    /// Returns a reference-count map (`ValueId -> use_count`) across all active operations
    /// from the incremental use-def index.
    pub fn compute_use_counts(&self) -> std::collections::HashMap<ValueId, usize> {
        let mut counts = std::collections::HashMap::with_capacity(self.value_uses.len());
        for (val, entry) in &self.value_uses {
            if entry.total_uses > 0 {
                counts.insert(val, entry.total_uses);
            }
        }
        counts
    }

    /// Returns `true` if `op_id` and every non-terminator operation inside its nested regions
    /// are pure.
    pub fn is_op_pure(&self, op_id: OpId) -> bool {
        self.is_op_pure_depth(op_id, 0)
    }

    fn is_op_pure_depth(&self, op_id: OpId, depth: usize) -> bool {
        if depth > 64 {
            return false;
        }
        let Some(op) = self.ops.get(op_id) else {
            return false;
        };
        if !op.is_pure() {
            return false;
        }
        for &reg_id in &op.regions {
            let Some(reg) = self.regions.get(reg_id) else {
                return false;
            };
            for &blk_id in &reg.blocks {
                let Some(blk) = self.blocks.get(blk_id) else {
                    return false;
                };
                for &child_id in &blk.ops {
                    let Some(child) = self.ops.get(child_id) else {
                        return false;
                    };
                    if child.is_terminator() {
                        continue;
                    }
                    if !self.is_op_pure_depth(child_id, depth + 1) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns all active `OpId`s in `block`.
    pub fn block_ops(&self, block: BlockId) -> Vec<OpId> {
        self.blocks[block].ops.clone()
    }

    /// Returns the owning [`BlockId`] of `op_id` in $O(1)$ time if it belongs to a block in
    /// this module.
    pub fn parent_block(&self, op_id: OpId) -> Option<BlockId> {
        if !self.ops.contains_key(op_id) {
            return None;
        }
        let &bid = self.op_parent_block.get(op_id)?;
        self.blocks.contains_key(bid).then_some(bid)
    }

    /// Removes `op_id` from its actual owning block (if any) and deletes it and owned
    /// results/regions from the module arenas.
    pub fn erase_op(&mut self, op_id: OpId) -> bool {
        if !self.ops.contains_key(op_id) {
            return false;
        }
        if let Some(owner_blk) = self.parent_block(op_id) {
            self.unlink_op_from_block_fast(owner_blk, op_id);
        }
        self.remove_op_unlinked(op_id);
        true
    }

    /// Removes `op_id` from `block` (or its actual owning block if `block` does not contain it)
    /// and deletes it (and any nested regions) from the arena.
    pub fn remove_op(&mut self, block: BlockId, op_id: OpId) {
        let mut unlinked = false;
        if let Some(owner_blk) = self.parent_block(op_id) {
            unlinked = self.unlink_op_from_block_fast(owner_blk, op_id);
        }
        if !unlinked {
            unlinked = self.unlink_op_from_block_fast(block, op_id);
        }
        if !unlinked {
            let block_ids: Vec<BlockId> = self.blocks.keys().collect();
            for bid in block_ids {
                if self.unlink_op_from_block_fast(bid, op_id) {
                    break;
                }
            }
        }
        self.remove_op_unlinked(op_id);
    }

    /// Removes `op_id` (and its owned results and unshared nested regions) from the module arenas
    /// assuming it has already been unlinked from its parent block.
    pub fn remove_op_unlinked(&mut self, op_id: OpId) {
        self.op_parent_block.remove(op_id);
        self.op_block_pos.remove(op_id);
        if let Some(op) = self.ops.remove(op_id) {
            self.unregister_op_operands(op_id, &op.operands);
            for res in op.results {
                if self.values.get(res).is_some_and(
                    |v| matches!(v.def, ValueDef::OpResult { op: owner, .. } if owner == op_id),
                ) {
                    self.values.remove(res);
                    self.value_uses.remove(res);
                }
            }
            for reg_id in op.regions {
                let should_remove = match self.region_ref_counts.get_mut(reg_id) {
                    Some(cnt) if *cnt > 1 => {
                        *cnt -= 1;
                        false
                    }
                    _ => {
                        self.region_ref_counts.remove(reg_id);
                        true
                    }
                };
                if should_remove {
                    self.remove_region(reg_id);
                }
            }
        }
    }

    /// Removes `region_id` (and all blocks, block arguments, and operations inside it) from the
    /// module arenas.
    pub fn remove_region(&mut self, region_id: RegionId) {
        self.region_ref_counts.remove(region_id);
        if let Some(region) = self.regions.remove(region_id) {
            for blk_id in region.blocks {
                self.block_shift_hint.remove(blk_id);
                self.block_tail_drift.remove(blk_id);
                if let Some(blk) = self.blocks.remove(blk_id) {
                    for arg in blk.arguments {
                        self.values.remove(arg);
                        self.value_uses.remove(arg);
                    }
                    for op_id in blk.ops {
                        self.remove_op_unlinked(op_id);
                    }
                }
            }
        }
    }

    /// Returns top-level function operations (`func.func`) inside the module.
    pub fn functions(&self) -> Vec<OpId> {
        let body = self.body_block();
        self.blocks[body]
            .ops
            .iter()
            .copied()
            .filter(|&op_id| {
                self.ops
                    .get(op_id)
                    .map(|op| op.is_op("func", "func"))
                    .unwrap_or(false)
            })
            .collect()
    }

    /// Returns all live operations reachable from `self.root_region` in program order.
    pub fn live_ops(&self) -> Vec<OpId> {
        let mut out = Vec::new();
        self.collect_region_live_ops(self.root_region, &mut out);
        out
    }

    fn collect_region_live_ops(&self, region_id: RegionId, out: &mut Vec<OpId>) {
        let Some(region) = self.regions.get(region_id) else {
            return;
        };
        for &blk_id in &region.blocks {
            let Some(blk) = self.blocks.get(blk_id) else {
                continue;
            };
            for &op_id in &blk.ops {
                if let Some(op) = self.ops.get(op_id) {
                    out.push(op_id);
                    for &child_reg in &op.regions {
                        self.collect_region_live_ops(child_reg, out);
                    }
                }
            }
        }
    }

    /// Deep-clones `src_regions` from `src_module` into `self`, updating `val_map`.
    pub fn clone_regions_from(
        &mut self,
        src_module: &Module,
        src_regions: &[RegionId],
        val_map: &mut std::collections::HashMap<ValueId, ValueId>,
    ) -> Vec<RegionId> {
        let mut cloned_regs = Vec::with_capacity(src_regions.len());
        for &src_reg_id in src_regions {
            let Some(src_reg) = src_module.regions.get(src_reg_id) else {
                continue;
            };
            let mut dst_blocks = Vec::with_capacity(src_reg.blocks.len());
            for &src_blk_id in &src_reg.blocks {
                let Some(src_blk) = src_module.blocks.get(src_blk_id) else {
                    continue;
                };
                let dst_blk = self.create_block(src_blk.label.clone());
                for &arg_id in &src_blk.arguments {
                    let v = &src_module.values[arg_id];
                    let new_arg =
                        self.add_block_argument(dst_blk, v.ssa_name.clone(), v.ty.clone());
                    val_map.insert(arg_id, new_arg);
                }
                for &op_id in &src_blk.ops {
                    let Some(op) = src_module.ops.get(op_id) else {
                        continue;
                    };
                    let mapped_operands: SmallVec<[ValueId; 4]> = op
                        .operands
                        .iter()
                        .map(|&v| val_map.get(&v).copied().unwrap_or(v))
                        .collect();
                    let res_specs: Vec<(Option<String>, Type)> = op
                        .results
                        .iter()
                        .map(|&r| {
                            let rv = &src_module.values[r];
                            (rv.ssa_name.clone(), rv.ty.clone())
                        })
                        .collect();
                    let child_regs = self.clone_regions_from(src_module, &op.regions, val_map);
                    let new_op_id = self.add_operation(
                        dst_blk,
                        OpDesc {
                            name: op.name.clone(),
                            operands: mapped_operands,
                            result_types: res_specs,
                            attributes: op.attributes.clone(),
                            regions: child_regs,
                            custom_syntax: op.custom_syntax,
                            location: op.location.clone(),
                        },
                    );
                    for (&old_r, &new_r) in
                        op.results.iter().zip(self.ops[new_op_id].results.iter())
                    {
                        val_map.insert(old_r, new_r);
                    }
                }
                dst_blocks.push(dst_blk);
            }
            cloned_regs.push(self.create_region(dst_blocks));
        }
        cloned_regs
    }

    /// Deep-clones `src_regions` within `self`, updating `val_map`.
    pub fn clone_regions_local(
        &mut self,
        src_regions: &[RegionId],
        val_map: &mut std::collections::HashMap<ValueId, ValueId>,
    ) -> Vec<RegionId> {
        let mut cloned_regs = Vec::with_capacity(src_regions.len());
        for &src_reg_id in src_regions {
            let Some(src_blocks) = self.regions.get(src_reg_id).map(|r| r.blocks.clone()) else {
                continue;
            };
            let mut dst_blocks = Vec::with_capacity(src_blocks.len());
            for src_blk_id in src_blocks {
                let Some((label, args, ops)) = self
                    .blocks
                    .get(src_blk_id)
                    .map(|b| (b.label.clone(), b.arguments.clone(), b.ops.clone()))
                else {
                    continue;
                };
                let dst_blk = self.create_block(label);
                for arg_id in args {
                    let (ssa_name, ty) = {
                        let v = &self.values[arg_id];
                        (v.ssa_name.clone(), v.ty.clone())
                    };
                    let new_arg = self.add_block_argument(dst_blk, ssa_name, ty);
                    val_map.insert(arg_id, new_arg);
                }
                for op_id in ops {
                    let Some(op) = self.ops.get(op_id).cloned() else {
                        continue;
                    };
                    let mapped_operands: SmallVec<[ValueId; 4]> = op
                        .operands
                        .iter()
                        .map(|&v| val_map.get(&v).copied().unwrap_or(v))
                        .collect();
                    let res_specs: Vec<(Option<String>, Type)> = op
                        .results
                        .iter()
                        .map(|&r| {
                            let rv = &self.values[r];
                            (rv.ssa_name.clone(), rv.ty.clone())
                        })
                        .collect();
                    let child_regs = self.clone_regions_local(&op.regions, val_map);
                    let new_op_id = self.add_operation(
                        dst_blk,
                        OpDesc {
                            name: op.name,
                            operands: mapped_operands,
                            result_types: res_specs,
                            attributes: op.attributes,
                            regions: child_regs,
                            custom_syntax: op.custom_syntax,
                            location: op.location,
                        },
                    );
                    for (&old_r, &new_r) in
                        op.results.iter().zip(self.ops[new_op_id].results.iter())
                    {
                        val_map.insert(old_r, new_r);
                    }
                }
                dst_blocks.push(dst_blk);
            }
            cloned_regs.push(self.create_region(dst_blocks));
        }
        cloned_regs
    }

    /// Returns the symbol name of the `func.func` enclosing `op_id`, if any.
    pub fn enclosing_func_name(&self, target_op: OpId) -> Option<String> {
        for fn_id in self.functions() {
            let Some(fn_op) = self.ops.get(fn_id) else {
                continue;
            };
            let Some(fn_name) = fn_op.attributes.get("sym_name").and_then(|a| a.as_str()) else {
                continue;
            };
            if fn_id == target_op {
                return Some(fn_name.to_string());
            }
            let mut stack = fn_op.regions.clone();
            while let Some(reg_id) = stack.pop() {
                let Some(region) = self.regions.get(reg_id) else {
                    continue;
                };
                for &blk_id in &region.blocks {
                    let Some(block) = self.blocks.get(blk_id) else {
                        continue;
                    };
                    for &child_id in &block.ops {
                        if child_id == target_op {
                            return Some(fn_name.to_string());
                        }
                        if let Some(child_op) = self.ops.get(child_id) {
                            stack.extend_from_slice(&child_op.regions);
                        }
                    }
                }
            }
        }
        None
    }

    fn enclosing_func_name_for_region(&self, target_reg: RegionId) -> Option<String> {
        for fn_id in self.functions() {
            let Some(fn_op) = self.ops.get(fn_id) else {
                continue;
            };
            let Some(fn_name) = fn_op.attributes.get("sym_name").and_then(|a| a.as_str()) else {
                continue;
            };
            let mut stack = fn_op.regions.clone();
            while let Some(reg_id) = stack.pop() {
                if reg_id == target_reg {
                    return Some(fn_name.to_string());
                }
                let Some(region) = self.regions.get(reg_id) else {
                    continue;
                };
                for &blk_id in &region.blocks {
                    let Some(block) = self.blocks.get(blk_id) else {
                        continue;
                    };
                    for &child_id in &block.ops {
                        if let Some(child_op) = self.ops.get(child_id) {
                            stack.extend_from_slice(&child_op.regions);
                        }
                    }
                }
            }
        }
        None
    }

    /// Builds a [`VerifyContext`] for `op_id`, using `func_name` if already known.
    pub fn op_verify_context(&self, op_id: OpId, func_name: Option<&str>) -> VerifyContext {
        let Some(op) = self.ops.get(op_id) else {
            return VerifyContext {
                func_name: func_name.map(ToString::to_string),
                ssa_result: None,
                location: Location::Unknown,
            };
        };
        let ssa_result = op
            .results
            .first()
            .and_then(|&vid| self.values.get(vid))
            .and_then(|val| val.ssa_name.clone());
        let resolved_func = func_name
            .map(ToString::to_string)
            .or_else(|| self.enclosing_func_name(op_id));
        VerifyContext {
            func_name: resolved_func,
            ssa_result,
            location: op.location.clone(),
        }
    }

    /// Verifies structural integrity of the IR (all SSA ValueIds, OpIds, BlockIds, and RegionIds
    /// resolve) as well as incremental parent-block, use-def, and region-ownership indices.
    pub fn verify(&self) -> Result<(), VerifyError> {
        self.verify_structural()?;
        self.verify_indices()
    }

    fn verify_structural(&self) -> Result<(), VerifyError> {
        let Some(root_reg) = self.regions.get(self.root_region) else {
            return Err(VerifyError::InvalidRootRegion);
        };
        if root_reg.blocks.is_empty() {
            return Err(VerifyError::DanglingBlock);
        }
        let mut seen_blocks = std::collections::HashSet::with_capacity(self.blocks.len());
        let mut seen_ops = std::collections::HashSet::with_capacity(self.ops.len());
        for (reg_key, region) in &self.regions {
            if region.id != reg_key {
                return Err(VerifyError::ArenaKeyMismatch { kind: "region" });
            }
            for (blk_idx, &block_id) in region.blocks.iter().enumerate() {
                if !seen_blocks.insert(block_id) {
                    let label = self.blocks.get(block_id).and_then(|b| b.label.clone());
                    let func_name = self.enclosing_func_name_for_region(reg_key);
                    return Err(VerifyError::DuplicateBlock {
                        block_index: blk_idx,
                        label,
                        func_name,
                    });
                }
                let Some(block) = self.blocks.get(block_id) else {
                    return Err(VerifyError::DanglingBlock);
                };
                if block.id != block_id {
                    return Err(VerifyError::ArenaKeyMismatch { kind: "block" });
                }
                for (idx, &arg_id) in block.arguments.iter().enumerate() {
                    let Some(val) = self.values.get(arg_id) else {
                        return Err(VerifyError::DanglingBlockArgument);
                    };
                    if val.id != arg_id {
                        return Err(VerifyError::ArenaKeyMismatch { kind: "value" });
                    }
                    if val.def
                        != (ValueDef::BlockArgument {
                            block: block_id,
                            index: idx as u32,
                        })
                    {
                        return Err(VerifyError::InvalidValueDef);
                    }
                }
                for &op_id in &block.ops {
                    let Some(op) = self.ops.get(op_id) else {
                        return Err(VerifyError::DanglingOp);
                    };
                    if op.id != op_id {
                        return Err(VerifyError::ArenaKeyMismatch { kind: "op" });
                    }
                    if !seen_ops.insert(op_id) {
                        return Err(VerifyError::DuplicateOp {
                            op_name: op.name.full_name(),
                            ctx: Box::new(self.op_verify_context(op_id, None)),
                        });
                    }
                    for &operand in &op.operands {
                        if !self.values.contains_key(operand) {
                            return Err(VerifyError::DanglingOperand {
                                op_name: op.name.full_name(),
                                ctx: Box::new(self.op_verify_context(op_id, None)),
                            });
                        }
                    }
                    for (idx, &result) in op.results.iter().enumerate() {
                        let Some(val) = self.values.get(result) else {
                            return Err(VerifyError::DanglingResult {
                                op_name: op.name.full_name(),
                                ctx: Box::new(self.op_verify_context(op_id, None)),
                            });
                        };
                        if val.id != result {
                            return Err(VerifyError::ArenaKeyMismatch { kind: "value" });
                        }
                        if val.def
                            != (ValueDef::OpResult {
                                op: op_id,
                                index: idx as u32,
                            })
                        {
                            return Err(VerifyError::InvalidValueDef);
                        }
                    }
                    for &reg_id in &op.regions {
                        if !self.regions.contains_key(reg_id) {
                            return Err(VerifyError::DanglingRegion {
                                op_name: op.name.full_name(),
                                ctx: Box::new(self.op_verify_context(op_id, None)),
                            });
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn verify_indices(&self) -> Result<(), VerifyError> {
        // Verify incremental parent-block, use-def, and region-ownership indices match the arenas.
        let mut expected_parent: SecondaryMap<OpId, BlockId> =
            SecondaryMap::with_capacity(self.ops.len());
        for (block_id, block) in &self.blocks {
            for &op_id in &block.ops {
                if let Some(op) = self.ops.get(op_id) {
                    if self.op_parent_block.get(op_id) != Some(&block_id) {
                        return Err(VerifyError::ParentBlockIndexMismatch {
                            op_name: op.name.full_name(),
                        });
                    }
                    expected_parent.insert(op_id, block_id);
                }
            }
        }
        for (op_id, &block_id) in &self.op_parent_block {
            let Some(op) = self.ops.get(op_id) else {
                return Err(VerifyError::ParentBlockIndexMismatch {
                    op_name: "<deleted>".to_string(),
                });
            };
            if expected_parent.get(op_id) != Some(&block_id) {
                return Err(VerifyError::ParentBlockIndexMismatch {
                    op_name: op.name.full_name(),
                });
            }
        }
        let mut expected_uses: std::collections::HashMap<ValueId, usize> =
            std::collections::HashMap::with_capacity(self.values.len());
        let mut expected_op_uses: std::collections::HashMap<(ValueId, OpId), u32> =
            std::collections::HashMap::new();
        let mut expected_reg_refs: std::collections::HashMap<RegionId, usize> =
            std::collections::HashMap::new();
        for (op_id, op) in &self.ops {
            for &operand in &op.operands {
                *expected_uses.entry(operand).or_insert(0) += 1;
                *expected_op_uses.entry((operand, op_id)).or_insert(0) += 1;
            }
            for &reg_id in &op.regions {
                *expected_reg_refs.entry(reg_id).or_insert(0) += 1;
            }
        }
        for (&val_id, &expected) in &expected_uses {
            let tracked = self.use_count(val_id);
            if tracked != expected {
                return Err(VerifyError::UseDefIndexMismatch { expected, tracked });
            }
        }
        for (val_id, entry) in &self.value_uses {
            let expected = expected_uses.get(&val_id).copied().unwrap_or(0);
            if entry.total_uses != expected {
                return Err(VerifyError::UseDefIndexMismatch {
                    expected,
                    tracked: entry.total_uses,
                });
            }
            if entry.total_uses == 0 && entry.users.len() != 0 {
                return Err(VerifyError::UseDefIndexMismatch {
                    expected: 0,
                    tracked: entry.users.len(),
                });
            }
            match &entry.users {
                UseList::Inline(vec) => {
                    for &(op_id, cnt) in vec {
                        let exp = expected_op_uses.get(&(val_id, op_id)).copied().unwrap_or(0);
                        if exp != cnt {
                            return Err(VerifyError::UseDefIndexMismatch {
                                expected: exp as usize,
                                tracked: cnt as usize,
                            });
                        }
                    }
                }
                UseList::Hashed(map) => {
                    for (&op_id, &cnt) in map {
                        let exp = expected_op_uses.get(&(val_id, op_id)).copied().unwrap_or(0);
                        if exp != cnt {
                            return Err(VerifyError::UseDefIndexMismatch {
                                expected: exp as usize,
                                tracked: cnt as usize,
                            });
                        }
                    }
                }
            }
        }
        for (&(val_id, op_id), &expected_op_cnt) in &expected_op_uses {
            let tracked_op_cnt = self
                .value_uses
                .get(val_id)
                .map_or(0, |entry| entry.users.count_for(op_id));
            if tracked_op_cnt != expected_op_cnt {
                return Err(VerifyError::UseDefIndexMismatch {
                    expected: expected_op_cnt as usize,
                    tracked: tracked_op_cnt as usize,
                });
            }
        }
        for (&reg_id, &expected) in &expected_reg_refs {
            let tracked = self.region_ref_counts.get(reg_id).copied().unwrap_or(0);
            if tracked != expected {
                return Err(VerifyError::RegionRefCountMismatch { expected, tracked });
            }
        }
        for (reg_id, &tracked) in &self.region_ref_counts {
            let expected = expected_reg_refs.get(&reg_id).copied().unwrap_or(0);
            if tracked != expected {
                return Err(VerifyError::RegionRefCountMismatch { expected, tracked });
            }
        }
        Ok(())
    }

    /// Performs strict semantic verification on top of [`Module::verify`]: checks terminator
    /// placement, lexical/block-order SSA definition before use, `func.call` callee resolution,
    /// and StableHLO arity/broadcast rules, collecting all violations in one pass.
    pub fn verify_strict(&self) -> Result<(), VerifyError> {
        let mut errors = self.verify_strict_all();
        match errors.len() {
            0 => Ok(()),
            1 => Err(errors.remove(0)),
            _ => Err(VerifyError::Multiple(errors)),
        }
    }

    /// Collects all strict verification violations in the module in a single pass.
    pub fn verify_strict_all(&self) -> Vec<VerifyError> {
        if let Err(err) = self.verify_structural() {
            return vec![err];
        }
        let defined_funcs: std::collections::HashMap<&str, usize> = self
            .functions()
            .into_iter()
            .filter_map(|fn_id| {
                let op = self.ops.get(fn_id)?;
                let name = op.attributes.get("sym_name").and_then(|a| a.as_str())?;
                let arg_count = op
                    .regions
                    .first()
                    .and_then(|&rid| self.regions.get(rid))
                    .and_then(|r| r.blocks.first())
                    .and_then(|&bid| self.blocks.get(bid))
                    .map(|b| b.arguments.len())
                    .unwrap_or(0);
                Some((name, arg_count))
            })
            .collect();
        let mut scope = StrictScope::with_capacity(self.values.len());
        let mut errors = Vec::new();
        self.verify_region_strict(
            self.root_region,
            &mut scope,
            &defined_funcs,
            None,
            &mut errors,
        );
        if let Err(err) = self.verify_indices() {
            errors.push(err);
        }
        errors
    }

    fn verify_region_strict(
        &self,
        region_id: RegionId,
        scope: &mut StrictScope,
        defined_funcs: &std::collections::HashMap<&str, usize>,
        current_func: Option<&str>,
        errors: &mut Vec<VerifyError>,
    ) {
        let Some(region) = self.regions.get(region_id) else {
            errors.push(VerifyError::DanglingBlock);
            return;
        };
        let region_mark = scope.mark();
        let num_blocks = region.blocks.len();
        let mut prior_sibling_defs: Option<std::collections::HashSet<ValueId>> = None;
        for (blk_idx, &block_id) in region.blocks.iter().enumerate() {
            let Some(block) = self.blocks.get(block_id) else {
                errors.push(VerifyError::DanglingBlock);
                continue;
            };
            let block_mark = scope.mark();
            for &arg_id in &block.arguments {
                scope.define(arg_id);
            }
            let num_ops = block.ops.len();
            for (op_idx, &op_id) in block.ops.iter().enumerate() {
                let Some(op) = self.ops.get(op_id) else {
                    errors.push(VerifyError::DanglingOp);
                    continue;
                };
                if op.is_terminator() && op_idx + 1 != num_ops {
                    errors.push(VerifyError::TerminatorNotLast {
                        op_name: op.name.full_name(),
                        ctx: Box::new(self.op_verify_context(op_id, current_func)),
                    });
                    continue;
                }
                for &operand in &op.operands {
                    if !scope.contains(operand) {
                        if prior_sibling_defs
                            .as_ref()
                            .is_some_and(|defs| defs.contains(&operand))
                        {
                            errors.push(VerifyError::NonDominatingUse {
                                op_name: op.name.full_name(),
                                ctx: Box::new(self.op_verify_context(op_id, current_func)),
                            });
                        } else {
                            errors.push(VerifyError::UseBeforeDef {
                                op_name: op.name.full_name(),
                                ctx: Box::new(self.op_verify_context(op_id, current_func)),
                            });
                        }
                    }
                }
                if op.is_op("func", "call")
                    && let Some(callee) = op.attributes.get("callee").and_then(|a| a.as_str())
                {
                    match defined_funcs.get(callee) {
                        None => {
                            errors.push(VerifyError::UnresolvedCallee {
                                callee: callee.to_string(),
                                ctx: Box::new(self.op_verify_context(op_id, current_func)),
                            });
                        }
                        Some(&expected) if op.operands.len() != expected => {
                            errors.push(VerifyError::CallArityMismatch {
                                callee: callee.to_string(),
                                expected,
                                got: op.operands.len(),
                                ctx: Box::new(self.op_verify_context(op_id, current_func)),
                            });
                        }
                        Some(_) => {}
                    }
                }
                if op.name.dialect == "stablehlo" {
                    let expected_arity = match op.name.name.as_str() {
                        "exponential" | "tanh" | "rsqrt" | "sqrt" | "log" | "sine" | "cosine"
                        | "abs" | "negate" | "logistic" | "round_nearest_even" | "floor"
                        | "ceil" | "not" | "transpose" | "reshape" | "broadcast_in_dim"
                        | "convert" | "slice" | "uniform_dequantize" => Some(1),
                        "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum"
                        | "power" | "and" | "or" | "xor" | "dot_general" | "convolution"
                        | "compare" | "gather" => Some(2),
                        "scatter" => Some(3),
                        _ => None,
                    };
                    if let Some(expected) = expected_arity
                        && op.operands.len() != expected
                    {
                        errors.push(VerifyError::OpArityMismatch {
                            op_name: op.name.full_name(),
                            expected,
                            got: op.operands.len(),
                            ctx: Box::new(self.op_verify_context(op_id, current_func)),
                        });
                    }
                    if matches!(
                        op.name.name.as_str(),
                        "add"
                            | "subtract"
                            | "multiply"
                            | "divide"
                            | "maximum"
                            | "minimum"
                            | "power"
                            | "compare"
                    ) && op.operands.len() == 2
                        && let (Some(lhs_t), Some(rhs_t)) = (
                            self.values[op.operands[0]].ty.as_tensor(),
                            self.values[op.operands[1]].ty.as_tensor(),
                        )
                        && lhs_t.shape != rhs_t.shape
                    {
                        errors.push(VerifyError::ImplicitBroadcast {
                            op_name: op.name.full_name(),
                            lhs_shape: lhs_t.to_string(),
                            rhs_shape: rhs_t.to_string(),
                            ctx: Box::new(self.op_verify_context(op_id, current_func)),
                        });
                    }
                }
                if let Err(err) = self.verify_op_shapes_and_attrs(op_id, op, current_func) {
                    errors.push(err);
                }
                for &res_id in &op.results {
                    scope.define(res_id);
                }
                if !op.regions.is_empty() {
                    let child_func = if op.is_op("func", "func") {
                        op.attributes
                            .get("sym_name")
                            .and_then(|a| a.as_str())
                            .or(current_func)
                    } else {
                        current_func
                    };
                    if op.is_isolated_from_above() {
                        let saved_epoch = scope.enter_isolated();
                        for &child_reg in &op.regions {
                            self.verify_region_strict(
                                child_reg,
                                scope,
                                defined_funcs,
                                child_func,
                                errors,
                            );
                        }
                        scope.exit_isolated(saved_epoch);
                    } else {
                        for &child_reg in &op.regions {
                            self.verify_region_strict(
                                child_reg,
                                scope,
                                defined_funcs,
                                child_func,
                                errors,
                            );
                        }
                    }
                }
            }
            if blk_idx > 0 {
                if blk_idx + 1 < num_blocks {
                    let defs =
                        prior_sibling_defs.get_or_insert_with(std::collections::HashSet::new);
                    scope.rollback_into(block_mark, defs);
                } else {
                    scope.rollback(block_mark);
                }
            }
        }
        scope.rollback(region_mark);
    }

    /// Performs layout-agnostic shape and attribute verification for core StableHLO ops and
    /// `castforge.im2col`. Layout-specific constraints (e.g., NHWC conv, 1D gather/scatter table)
    /// belong in backends that assume those layouts.
    fn verify_op_shapes_and_attrs(
        &self,
        op_id: OpId,
        op: &Operation,
        current_func: Option<&str>,
    ) -> Result<(), VerifyError> {
        let shape_err = |op_name: &str, detail: String| VerifyError::ShapeOrAttributeMismatch {
            op_name: op_name.to_string(),
            detail,
            ctx: Box::new(self.op_verify_context(op_id, current_func)),
        };
        let static_dims = |ty: &TensorType| -> Option<Vec<usize>> {
            ty.shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n >= 0 => usize::try_from(*n).ok(),
                    _ => None,
                })
                .collect()
        };
        let checked_prod =
            |dims: &[usize]| dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));

        let comp_name = if op.name.dialect == "castforge" {
            Some(op.name.name.as_str())
        } else if op.is_op("stablehlo", "composite") {
            op.attributes
                .get("name")
                .and_then(|a| a.as_str())
                .and_then(|s| s.strip_prefix("castforge."))
        } else {
            None
        };
        if let Some(short) = comp_name {
            return self.verify_castforge_composite_shapes_and_attrs(
                op_id,
                op,
                short,
                current_func,
            );
        }

        if op.name.dialect != "stablehlo" {
            return Ok(());
        }

        match op.name.name.as_str() {
            "reshape" | "convert" | "exponential" | "tanh" | "rsqrt" | "sqrt" | "log" | "sine"
            | "cosine" | "abs" | "negate" | "logistic" | "round_nearest_even" | "floor"
            | "ceil" | "not" => {
                let op_name = op.name.full_name();
                let (&src_id, &res_id) = match (op.operands.first(), op.results.first()) {
                    (Some(s), Some(r)) if op.operands.len() == 1 => (s, r),
                    _ => {
                        return Err(shape_err(
                            &op_name,
                            "requires 1 operand and 1 result".into(),
                        ));
                    }
                };
                if let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) {
                    if let Some(in_dims) = static_dims(in_ty) {
                        let _ = checked_prod(&in_dims).ok_or_else(|| {
                            shape_err(&op_name, "operand element count overflow".into())
                        })?;
                    }
                    if let Some(out_dims) = static_dims(out_ty) {
                        let _ = checked_prod(&out_dims).ok_or_else(|| {
                            shape_err(&op_name, "result element count overflow".into())
                        })?;
                    }
                    if let (Some(ie), Some(oe)) = (in_ty.num_elements(), out_ty.num_elements())
                        && ie != oe
                    {
                        return Err(shape_err(
                            &op_name,
                            format!("operand elements {ie} != result elements {oe}"),
                        ));
                    }
                }
            }
            "concatenate" => {
                let op_name = "stablehlo.concatenate";
                if op.operands.is_empty() {
                    return Err(shape_err(op_name, "requires at least 1 operand".into()));
                }
                let Some(&res_id) = op.results.first() else {
                    return Err(shape_err(op_name, "requires 1 result".into()));
                };
                let Some(out_ty) = self.values[res_id].ty.as_tensor() else {
                    return Ok(());
                };
                let dim_i64 = match op
                    .attributes
                    .get("dimension")
                    .or_else(|| op.attributes.get("iota_dimension"))
                {
                    Some(Attribute::Int(d)) => *d,
                    None => 0,
                    Some(other) => {
                        return Err(shape_err(op_name, format!("invalid dimension `{other}`")));
                    }
                };
                let dim = usize::try_from(dim_i64).map_err(|_| {
                    shape_err(op_name, format!("dimension {dim_i64} must be non-negative"))
                })?;
                if dim >= out_ty.rank() {
                    return Err(shape_err(
                        op_name,
                        format!("dimension {dim} out of bounds for rank {}", out_ty.rank()),
                    ));
                }
                let Some(out_dims) = static_dims(out_ty) else {
                    return Ok(());
                };
                let mut sum_dim = 0usize;
                for (idx, &inp) in op.operands.iter().enumerate() {
                    let Some(in_ty) = self.values[inp].ty.as_tensor() else {
                        continue;
                    };
                    if in_ty.rank() != out_dims.len() {
                        return Err(shape_err(
                            op_name,
                            format!("operand {idx} rank {} != {}", in_ty.rank(), out_dims.len()),
                        ));
                    }
                    let Some(in_dims) = static_dims(in_ty) else {
                        return Ok(());
                    };
                    for ax in 0..out_dims.len() {
                        if ax != dim && in_dims[ax] != out_dims[ax] {
                            return Err(shape_err(
                                op_name,
                                format!(
                                    "operand {idx} axis {ax} dim {} != {}",
                                    in_dims[ax], out_dims[ax]
                                ),
                            ));
                        }
                    }
                    sum_dim = sum_dim
                        .checked_add(in_dims[dim])
                        .ok_or_else(|| shape_err(op_name, "concat axis sum overflow".into()))?;
                }
                if sum_dim != out_dims[dim] {
                    return Err(shape_err(
                        op_name,
                        format!("concatenated axis {dim} sum {sum_dim} != {}", out_dims[dim]),
                    ));
                }
            }
            "slice" => {
                let op_name = "stablehlo.slice";
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                };
                let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) else {
                    return Ok(());
                };
                if in_ty.rank() != out_ty.rank() {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "input rank {} != result rank {}",
                            in_ty.rank(),
                            out_ty.rank()
                        ),
                    ));
                }
                let (Some(in_dims), Some(out_dims)) = (static_dims(in_ty), static_dims(out_ty))
                else {
                    return Ok(());
                };
                let rank = in_dims.len();
                let starts = op
                    .attributes
                    .get("start_indices")
                    .and_then(|a| a.as_int_slice())
                    .unwrap_or(&[]);
                let limits = op
                    .attributes
                    .get("limit_indices")
                    .and_then(|a| a.as_int_slice())
                    .unwrap_or(&[]);
                let strides = op
                    .attributes
                    .get("strides")
                    .and_then(|a| a.as_int_slice())
                    .unwrap_or(&[]);
                for (lbl, arr) in [
                    ("start_indices", starts),
                    ("limit_indices", limits),
                    ("strides", strides),
                ] {
                    if !arr.is_empty() && arr.len() != rank {
                        return Err(shape_err(
                            op_name,
                            format!("{lbl} len {} != rank {rank}", arr.len()),
                        ));
                    }
                }
                for ax in 0..rank {
                    let s_i = starts.get(ax).copied().unwrap_or(0);
                    let st_i = strides.get(ax).copied().unwrap_or(1);
                    let s = usize::try_from(s_i)
                        .map_err(|_| shape_err(op_name, format!("axis {ax} start {s_i} < 0")))?;
                    if st_i < 1 {
                        return Err(shape_err(op_name, format!("axis {ax} stride {st_i} < 1")));
                    }
                    let st = usize::try_from(st_i)
                        .map_err(|_| shape_err(op_name, format!("axis {ax} stride overflow")))?;
                    if let Some(&l_i) = limits.get(ax) {
                        let l = usize::try_from(l_i).map_err(|_| {
                            shape_err(op_name, format!("axis {ax} limit {l_i} < 0"))
                        })?;
                        if s > l || l > in_dims[ax] {
                            return Err(shape_err(
                                op_name,
                                format!("axis {ax} slice [{s}, {l}) OOB for dim {}", in_dims[ax]),
                            ));
                        }
                        let span = l - s;
                        let exp = if span == 0 { 0 } else { (span - 1) / st + 1 };
                        if out_dims[ax] != exp {
                            return Err(shape_err(
                                op_name,
                                format!("axis {ax} expected dim {exp}, got {}", out_dims[ax]),
                            ));
                        }
                    }
                    if out_dims[ax] > 0 {
                        let last = (out_dims[ax] - 1)
                            .checked_mul(st)
                            .and_then(|v| v.checked_add(s))
                            .ok_or_else(|| {
                                shape_err(op_name, format!("axis {ax} index overflow"))
                            })?;
                        if last >= in_dims[ax] {
                            return Err(shape_err(
                                op_name,
                                format!("axis {ax} max read {last} >= dim {}", in_dims[ax]),
                            ));
                        }
                    }
                }
            }
            "transpose" => {
                let op_name = "stablehlo.transpose";
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                };
                let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) else {
                    return Ok(());
                };
                let rank = in_ty.rank();
                if out_ty.rank() != rank {
                    return Err(shape_err(
                        op_name,
                        format!("input rank {rank} != result rank {}", out_ty.rank()),
                    ));
                }
                let perm = op
                    .attributes
                    .get("permutation")
                    .and_then(|a| a.as_int_slice())
                    .unwrap_or(&[]);
                if perm.len() != rank {
                    return Err(shape_err(
                        op_name,
                        format!("permutation len {} != rank {rank}", perm.len()),
                    ));
                }
                let mut seen = vec![false; rank];
                for (out_ax, &p) in perm.iter().enumerate() {
                    let in_ax = usize::try_from(p).map_err(|_| {
                        shape_err(op_name, format!("permutation[{out_ax}]={p} negative"))
                    })?;
                    if in_ax >= rank || seen[in_ax] {
                        return Err(shape_err(
                            op_name,
                            format!("invalid or duplicate permutation axis {in_ax}"),
                        ));
                    }
                    seen[in_ax] = true;
                    if let (Dim::Static(id), Dim::Static(od)) =
                        (&in_ty.shape[in_ax], &out_ty.shape[out_ax])
                        && id != od
                    {
                        return Err(shape_err(
                            op_name,
                            format!("axis {out_ax} dim mismatch: expected {id}, got {od}"),
                        ));
                    }
                }
            }
            "dot_general" => {
                let op_name = "stablehlo.dot_general";
                if op.operands.len() != 2 {
                    return Err(shape_err(op_name, "requires 2 operands".into()));
                }
                let Some(&res_id) = op.results.first() else {
                    return Err(shape_err(op_name, "requires 1 result".into()));
                };
                let (Some(lhs_ty), Some(rhs_ty), Some(out_ty)) = (
                    self.values[op.operands[0]].ty.as_tensor(),
                    self.values[op.operands[1]].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) else {
                    return Ok(());
                };
                let attr_axes = |k: &str, def: &[i64]| -> Vec<i64> {
                    op.attributes
                        .get(k)
                        .and_then(|a| a.as_int_slice())
                        .map(|s| s.to_vec())
                        .unwrap_or_else(|| def.to_vec())
                };
                let lb = attr_axes("lhs_batching_dimensions", &[]);
                let rb = attr_axes("rhs_batching_dimensions", &[]);
                let lc = attr_axes("lhs_contracting_dimensions", &[1]);
                let rc = attr_axes("rhs_contracting_dimensions", &[0]);
                if lb.len() != rb.len() || lc.len() != rc.len() {
                    return Err(shape_err(op_name, "batch/contracting rank mismatch".into()));
                }
                let check_axes = |a: &[i64], b: &[i64], rank: usize, side: &str| {
                    let mut used = vec![false; rank];
                    for &ax in a.iter().chain(b.iter()) {
                        let u = usize::try_from(ax).map_err(|_| {
                            shape_err(op_name, format!("{side} axis {ax} negative"))
                        })?;
                        if u >= rank || used[u] {
                            return Err(shape_err(
                                op_name,
                                format!("invalid or duplicate {side} axis {u}"),
                            ));
                        }
                        used[u] = true;
                    }
                    Ok(used)
                };
                let l_used = check_axes(&lb, &lc, lhs_ty.rank(), "lhs")?;
                let r_used = check_axes(&rb, &rc, rhs_ty.rank(), "rhs")?;
                let (Some(ld), Some(rd), Some(od)) = (
                    static_dims(lhs_ty),
                    static_dims(rhs_ty),
                    static_dims(out_ty),
                ) else {
                    return Ok(());
                };
                for (&l, &r) in lb.iter().zip(&rb) {
                    if ld[l as usize] != rd[r as usize] {
                        return Err(shape_err(
                            op_name,
                            format!(
                                "batching dim mismatch: lhs[{l}]={} vs rhs[{r}]={}",
                                ld[l as usize], rd[r as usize]
                            ),
                        ));
                    }
                }
                for (&l, &r) in lc.iter().zip(&rc) {
                    if ld[l as usize] != rd[r as usize] {
                        return Err(shape_err(
                            op_name,
                            format!(
                                "contracting dim mismatch: lhs[{l}]={} vs rhs[{r}]={}",
                                ld[l as usize], rd[r as usize]
                            ),
                        ));
                    }
                }
                let mut exp = Vec::new();
                for &l in &lb {
                    exp.push(ld[l as usize]);
                }
                for (ax, &d) in ld.iter().enumerate() {
                    if !l_used[ax] {
                        exp.push(d);
                    }
                }
                for (ax, &d) in rd.iter().enumerate() {
                    if !r_used[ax] {
                        exp.push(d);
                    }
                }
                if od != exp {
                    return Err(shape_err(
                        op_name,
                        format!("expected output shape {exp:?}, got {od:?}"),
                    ));
                }
                let _ = checked_prod(&ld)
                    .ok_or_else(|| shape_err(op_name, "lhs element count overflow".into()))?;
                let _ = checked_prod(&rd)
                    .ok_or_else(|| shape_err(op_name, "rhs element count overflow".into()))?;
                let _ = checked_prod(&od)
                    .ok_or_else(|| shape_err(op_name, "result element count overflow".into()))?;
            }
            "uniform_dequantize" => {
                let op_name = "stablehlo.uniform_dequantize";
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                };
                if let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) && let (Some(ie), Some(oe)) = (in_ty.num_elements(), out_ty.num_elements())
                    && ie != oe
                {
                    return Err(shape_err(
                        op_name,
                        format!("operand elements {ie} != result elements {oe}"),
                    ));
                }
            }
            "gather" => {
                let op_name = "stablehlo.gather";
                if let Err(msg) = crate::stablehlo::validate_gather_op(self, op) {
                    return Err(shape_err(op_name, msg));
                }
            }
            "scatter" => {
                let op_name = "stablehlo.scatter";
                if op.operands.len() != 3 {
                    return Err(shape_err(op_name, "requires 3 operands".into()));
                }
                if let Some(&res_id) = op.results.first()
                    && let (Some(dst_ty), Some(out_ty)) = (
                        self.values[op.operands[0]].ty.as_tensor(),
                        self.values[res_id].ty.as_tensor(),
                    )
                    && dst_ty.shape != out_ty.shape
                {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "result shape {:?} must match operand shape {:?}",
                            out_ty.shape, dst_ty.shape
                        ),
                    ));
                }
            }
            "convolution" => {
                let op_name = "stablehlo.convolution";
                if op.operands.len() != 2 {
                    return Err(shape_err(op_name, "requires 2 operands".into()));
                }
                for key in ["window_strides", "rhs_dilation"] {
                    if let Some(arr) = op.attributes.get(key).and_then(|a| a.as_int_slice())
                        && let Some(&v) = arr.iter().find(|&&v| v < 1)
                    {
                        return Err(shape_err(op_name, format!("{key} value {v} must be >= 1")));
                    }
                }
                for key in ["stride_h", "stride_w", "dilation_h", "dilation_w"] {
                    if let Some(Attribute::Int(v)) = op.attributes.get(key)
                        && *v < 1
                    {
                        return Err(shape_err(op_name, format!("{key}={v} must be >= 1")));
                    }
                }
                if let Some(arr) = op.attributes.get("padding").and_then(|a| a.as_int_slice())
                    && let Some(&v) = arr.iter().find(|&&v| v < 0)
                {
                    return Err(shape_err(
                        op_name,
                        format!("padding value {v} must be >= 0"),
                    ));
                }
                for key in ["pad_h", "pad_w"] {
                    if let Some(Attribute::Int(v)) = op.attributes.get(key)
                        && *v < 0
                    {
                        return Err(shape_err(op_name, format!("{key}={v} must be >= 0")));
                    }
                }
                if let Some(Attribute::Int(g)) = op.attributes.get("feature_group_count")
                    && *g < 1
                {
                    return Err(shape_err(
                        op_name,
                        format!("feature_group_count={g} must be >= 1"),
                    ));
                }
            }
            "reduce_window" => {
                let op_name = "stablehlo.reduce_window";
                if op.operands.len() != 2 {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "requires exactly 2 operands (input and init_value), got {}",
                            op.operands.len()
                        ),
                    ));
                }
                if op.results.len() != 1 {
                    return Err(shape_err(
                        op_name,
                        format!("requires exactly 1 result, got {}", op.results.len()),
                    ));
                }
                let Some(win_dims) = op
                    .attributes
                    .get("window_dimensions")
                    .and_then(|a| a.as_int_slice())
                else {
                    return Err(shape_err(
                        op_name,
                        "missing or non-integer-array required `window_dimensions` attribute"
                            .into(),
                    ));
                };
                if win_dims.is_empty() {
                    return Err(shape_err(
                        op_name,
                        "window_dimensions must be non-empty".into(),
                    ));
                }
                for (key, min_val) in [
                    ("window_dimensions", 1),
                    ("window_strides", 1),
                    ("base_dilations", 1),
                    ("window_dilations", 1),
                ] {
                    if let Some(raw_attr) = op.attributes.get(key) {
                        let Some(arr) = raw_attr.as_int_slice() else {
                            return Err(shape_err(
                                op_name,
                                format!("{key} attribute must be an integer array"),
                            ));
                        };
                        if arr.len() != win_dims.len() {
                            return Err(shape_err(
                                op_name,
                                format!(
                                    "{key} len {} != window_dimensions len {}",
                                    arr.len(),
                                    win_dims.len()
                                ),
                            ));
                        }
                        if let Some(&v) = arr.iter().find(|&&v| v < min_val) {
                            return Err(shape_err(
                                op_name,
                                format!("{key} value {v} must be >= {min_val}"),
                            ));
                        }
                    }
                }
                if let Some(raw_pads) = op.attributes.get("padding") {
                    let Some(pads) = raw_pads.as_int_slice() else {
                        return Err(shape_err(
                            op_name,
                            "padding attribute must be an integer array".into(),
                        ));
                    };
                    if pads.len() != win_dims.len() * 2 {
                        return Err(shape_err(
                            op_name,
                            format!(
                                "padding len {} != 2 * rank ({})",
                                pads.len(),
                                win_dims.len() * 2
                            ),
                        ));
                    }
                    if let Some(&v) = pads.iter().find(|&&v| v < 0) {
                        return Err(shape_err(
                            op_name,
                            format!("padding value {v} must be >= 0"),
                        ));
                    }
                }
                if let Some(raw_red) = op.attributes.get("reducer") {
                    let Some(reducer) = raw_red.as_str() else {
                        return Err(shape_err(
                            op_name,
                            "reducer attribute must be a string".into(),
                        ));
                    };
                    let ok = reducer.contains("add")
                        || reducer.contains("max")
                        || reducer.contains("min")
                        || reducer.contains("mul");
                    if !ok {
                        return Err(shape_err(
                            op_name,
                            format!("unsupported reducer `{reducer}`"),
                        ));
                    }
                } else if op.regions.is_empty() {
                    return Err(shape_err(
                        op_name,
                        "requires either a `reducer` attribute or a reducer region".into(),
                    ));
                }
                if let (Some(in_ty), Some(out_ty)) = (
                    self.values[op.operands[0]].ty.as_tensor(),
                    self.values[op.results[0]].ty.as_tensor(),
                ) {
                    let rank = in_ty.rank();
                    if win_dims.len() != rank {
                        return Err(shape_err(
                            op_name,
                            format!(
                                "window_dimensions len {} != input rank {rank}",
                                win_dims.len()
                            ),
                        ));
                    }
                    if out_ty.rank() != rank {
                        return Err(shape_err(
                            op_name,
                            format!("output rank {} != input rank {rank}", out_ty.rank()),
                        ));
                    }
                    let strides = op
                        .attributes
                        .get("window_strides")
                        .and_then(|a| a.as_int_slice());
                    let base_dils = op
                        .attributes
                        .get("base_dilations")
                        .and_then(|a| a.as_int_slice());
                    let win_dils = op
                        .attributes
                        .get("window_dilations")
                        .and_then(|a| a.as_int_slice());
                    let pads = op.attributes.get("padding").and_then(|a| a.as_int_slice());
                    for d in 0..rank {
                        if let (Dim::Static(in_d), Dim::Static(out_d)) =
                            (&in_ty.shape[d], &out_ty.shape[d])
                        {
                            if *in_d < 0 {
                                return Err(shape_err(
                                    op_name,
                                    format!("axis {d}: negative input dim {in_d}"),
                                ));
                            }
                            let bd = base_dils.and_then(|a| a.get(d)).copied().unwrap_or(1);
                            let wd = win_dils.and_then(|a| a.get(d)).copied().unwrap_or(1);
                            let st = strides.and_then(|a| a.get(d)).copied().unwrap_or(1);
                            let p_lo = pads.and_then(|a| a.get(2 * d)).copied().unwrap_or(0);
                            let p_hi = pads.and_then(|a| a.get(2 * d + 1)).copied().unwrap_or(0);
                            let dilated_in = if *in_d == 0 {
                                0i64
                            } else {
                                (*in_d - 1)
                                    .checked_mul(bd)
                                    .and_then(|v| v.checked_add(1))
                                    .ok_or_else(|| {
                                        shape_err(
                                            op_name,
                                            format!("axis {d}: dilated input overflow"),
                                        )
                                    })?
                            };
                            let eff_win = (win_dims[d] - 1)
                                .checked_mul(wd)
                                .and_then(|v| v.checked_add(1))
                                .ok_or_else(|| {
                                    shape_err(
                                        op_name,
                                        format!("axis {d}: effective window overflow"),
                                    )
                                })?;
                            let padded = dilated_in
                                .checked_add(p_lo)
                                .and_then(|v| v.checked_add(p_hi))
                                .ok_or_else(|| {
                                    shape_err(op_name, format!("axis {d}: padded extent overflow"))
                                })?;
                            if padded < eff_win {
                                return Err(shape_err(
                                    op_name,
                                    format!(
                                        "axis {d}: effective window {eff_win} exceeds \
                                         padded input {padded}"
                                    ),
                                ));
                            }
                            let expected =
                                ((padded - eff_win) / st).checked_add(1).ok_or_else(|| {
                                    shape_err(op_name, format!("axis {d}: output dim overflow"))
                                })?;
                            if *out_d != expected {
                                return Err(shape_err(
                                    op_name,
                                    format!("axis {d}: output dim {out_d} != expected {expected}"),
                                ));
                            }
                        }
                    }
                }
            }
            "broadcast_in_dim" => {
                let op_name = "stablehlo.broadcast_in_dim";
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                };
                if op.operands.len() != 1 || op.results.len() != 1 {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                }
                let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) else {
                    return Ok(());
                };
                let bcast_dims: &[i64] = match op.attributes.get("broadcast_dimensions") {
                    Some(attr) => attr.as_int_slice().ok_or_else(|| {
                        shape_err(
                            op_name,
                            "broadcast_dimensions attribute must be an integer array".into(),
                        )
                    })?,
                    None => &[],
                };
                let in_rank = in_ty.rank();
                let out_rank = out_ty.rank();
                if bcast_dims.len() != in_rank {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "broadcast_dimensions len {} != input rank {in_rank}",
                            bcast_dims.len()
                        ),
                    ));
                }
                if in_rank > out_rank {
                    return Err(shape_err(
                        op_name,
                        format!("input rank {in_rank} exceeds output rank {out_rank}"),
                    ));
                }
                let mut seen = vec![false; out_rank];
                for (in_ax, &raw_out_ax) in bcast_dims.iter().enumerate() {
                    let out_ax = usize::try_from(raw_out_ax).map_err(|_| {
                        shape_err(
                            op_name,
                            format!("broadcast_dimensions[{in_ax}]={raw_out_ax} negative"),
                        )
                    })?;
                    if out_ax >= out_rank || seen[out_ax] {
                        return Err(shape_err(
                            op_name,
                            format!("invalid or duplicate broadcast dimension {out_ax}"),
                        ));
                    }
                    seen[out_ax] = true;
                    if let (Dim::Static(in_d), Dim::Static(out_d)) =
                        (&in_ty.shape[in_ax], &out_ty.shape[out_ax])
                    {
                        if *in_d < 0 || *out_d < 0 {
                            return Err(shape_err(
                                op_name,
                                format!(
                                    "negative static dim: in[{in_ax}]={in_d}, \
                                     out[{out_ax}]={out_d}"
                                ),
                            ));
                        }
                        if *in_d != 1 && *in_d != *out_d {
                            return Err(shape_err(
                                op_name,
                                format!(
                                    "incompatible broadcast dim: in[{in_ax}]={in_d} cannot \
                                     broadcast to out[{out_ax}]={out_d}"
                                ),
                            ));
                        }
                    }
                }
                if let Some(in_dims) = static_dims(in_ty) {
                    let _ = checked_prod(&in_dims).ok_or_else(|| {
                        shape_err(op_name, "operand element count overflow".into())
                    })?;
                }
                if let Some(out_dims) = static_dims(out_ty) {
                    let _ = checked_prod(&out_dims).ok_or_else(|| {
                        shape_err(op_name, "result element count overflow".into())
                    })?;
                }
            }
            "reduce" => {
                let op_name = "stablehlo.reduce";
                let n_res = op.results.len();
                if n_res == 0 || (op.operands.len() != n_res * 2 && op.operands.len() != n_res) {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "requires 2*N (or N) operands for N>=1 results, got {} operands and \
                             {n_res} results",
                            op.operands.len(),
                        ),
                    ));
                }
                let red_dims: &[i64] = match op.attributes.get("dimensions") {
                    Some(attr) => attr.as_int_slice().ok_or_else(|| {
                        shape_err(
                            op_name,
                            "dimensions attribute must be an integer array".into(),
                        )
                    })?,
                    None => &[],
                };
                for (idx, &res_id) in op.results.iter().enumerate() {
                    let in_id = op.operands[idx];
                    let (Some(in_ty), Some(out_ty)) = (
                        self.values[in_id].ty.as_tensor(),
                        self.values[res_id].ty.as_tensor(),
                    ) else {
                        continue;
                    };
                    let in_rank = in_ty.rank();
                    let mut reduced = vec![false; in_rank];
                    for &raw_ax in red_dims {
                        let ax = usize::try_from(raw_ax).map_err(|_| {
                            shape_err(op_name, format!("reduction dimension {raw_ax} negative"))
                        })?;
                        if ax >= in_rank || reduced[ax] {
                            return Err(shape_err(
                                op_name,
                                format!("invalid or duplicate reduction dimension {ax}"),
                            ));
                        }
                        reduced[ax] = true;
                    }
                    let expected_rank = in_rank - red_dims.len();
                    let scalar_1d_full_reduce =
                        expected_rank == 0 && out_ty.shape.as_slice() == [Dim::Static(1)];
                    if !scalar_1d_full_reduce {
                        if out_ty.rank() != expected_rank {
                            return Err(shape_err(
                                op_name,
                                format!(
                                    "output rank {} != expected rank {expected_rank} after \
                                     reducing {} dims from rank {in_rank}",
                                    out_ty.rank(),
                                    red_dims.len()
                                ),
                            ));
                        }
                        let mut out_ax = 0usize;
                        for (in_ax, is_red) in reduced.iter().enumerate() {
                            if *is_red {
                                continue;
                            }
                            if let (Dim::Static(in_d), Dim::Static(out_d)) =
                                (&in_ty.shape[in_ax], &out_ty.shape[out_ax])
                                && in_d != out_d
                            {
                                return Err(shape_err(
                                    op_name,
                                    format!(
                                        "output axis {out_ax} dim mismatch: expected {in_d} \
                                         (from input axis {in_ax}), got {out_d}"
                                    ),
                                ));
                            }
                            out_ax += 1;
                        }
                    }
                    if let Some(in_dims) = static_dims(in_ty) {
                        let _ = checked_prod(&in_dims).ok_or_else(|| {
                            shape_err(op_name, "operand element count overflow".into())
                        })?;
                    }
                    if let Some(out_dims) = static_dims(out_ty) {
                        let _ = checked_prod(&out_dims).ok_or_else(|| {
                            shape_err(op_name, "result element count overflow".into())
                        })?;
                    }
                }
            }
            "reverse" => {
                let op_name = "stablehlo.reverse";
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                };
                if op.operands.len() != 1 || op.results.len() != 1 {
                    return Err(shape_err(op_name, "requires 1 operand and 1 result".into()));
                }
                let (Some(in_ty), Some(out_ty)) = (
                    self.values[src_id].ty.as_tensor(),
                    self.values[res_id].ty.as_tensor(),
                ) else {
                    return Ok(());
                };
                if in_ty.shape != out_ty.shape {
                    return Err(shape_err(
                        op_name,
                        format!(
                            "result shape {:?} must match operand shape {:?}",
                            out_ty.shape, in_ty.shape
                        ),
                    ));
                }
                let rev_dims: &[i64] = match op.attributes.get("dimensions") {
                    Some(attr) => attr.as_int_slice().ok_or_else(|| {
                        shape_err(
                            op_name,
                            "dimensions attribute must be an integer array".into(),
                        )
                    })?,
                    None => &[],
                };
                let rank = in_ty.rank();
                let mut seen = vec![false; rank];
                for &raw_ax in rev_dims {
                    let ax = usize::try_from(raw_ax).map_err(|_| {
                        shape_err(op_name, format!("reverse dimension {raw_ax} negative"))
                    })?;
                    if ax >= rank || seen[ax] {
                        return Err(shape_err(
                            op_name,
                            format!("invalid or duplicate reverse dimension {ax}"),
                        ));
                    }
                    seen[ax] = true;
                }
                if let Some(in_dims) = static_dims(in_ty) {
                    let _ = checked_prod(&in_dims).ok_or_else(|| {
                        shape_err(op_name, "operand element count overflow".into())
                    })?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn verify_castforge_composite_shapes_and_attrs(
        &self,
        op_id: OpId,
        op: &Operation,
        short: &str,
        current_func: Option<&str>,
    ) -> Result<(), VerifyError> {
        let op_name_owned = format!("castforge.{short}");
        let op_name = op_name_owned.as_str();
        let shape_err = |detail: String| VerifyError::ShapeOrAttributeMismatch {
            op_name: op_name.to_string(),
            detail,
            ctx: Box::new(self.op_verify_context(op_id, current_func)),
        };
        let static_dims = |vid: ValueId| -> Result<Option<Vec<usize>>, VerifyError> {
            let Some(ty) = self.values[vid].ty.as_tensor() else {
                return Ok(None);
            };
            let Some(dims) = ty
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n >= 0 => usize::try_from(*n).ok(),
                    _ => None,
                })
                .collect::<Option<Vec<usize>>>()
            else {
                return Ok(None);
            };
            let _ = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| shape_err("tensor element count overflow".into()))?;
            Ok(Some(dims))
        };
        let static_elems = |vid: ValueId| -> Result<Option<usize>, VerifyError> {
            let Some(dims) = static_dims(vid)? else {
                return Ok(None);
            };
            let prod = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| shape_err("tensor element count overflow".into()))?;
            Ok(Some(prod))
        };
        let require_result = || -> Result<ValueId, VerifyError> {
            op.results
                .first()
                .copied()
                .ok_or_else(|| shape_err("requires 1 result".into()))
        };
        let checked_mul = |a: usize, b: usize, label: &str| -> Result<usize, VerifyError> {
            a.checked_mul(b)
                .ok_or_else(|| shape_err(format!("{label} overflow")))
        };
        let verify_matmul_2d = || -> Result<Option<(usize, usize)>, VerifyError> {
            let res_id = require_result()?;
            let packed = op
                .attributes
                .get("packed_rhs")
                .is_some_and(|a| matches!(a, Attribute::Bool(true)));
            let (Some(ld), Some(rd), Some(out_elems)) = (
                static_dims(op.operands[0])?,
                static_dims(op.operands[1])?,
                static_elems(res_id)?,
            ) else {
                return Ok(None);
            };
            if ld.len() != 2 || rd.len() != 2 {
                return Err(shape_err(format!(
                    "requires 2D lhs and rhs tensors, got ranks {} and {}",
                    ld.len(),
                    rd.len()
                )));
            }
            let (m, k) = (ld[0], ld[1]);
            let (rhs_k, n) = if packed {
                (rd[1], rd[0])
            } else {
                (rd[0], rd[1])
            };
            if m == 0 || k == 0 || n == 0 {
                return Err(shape_err(format!(
                    "matrix dimensions must be > 0, got m={m}, k={k}, n={n}"
                )));
            }
            if k != rhs_k {
                return Err(shape_err(format!(
                    "contracting dim mismatch: lhs k={k} vs rhs k={rhs_k}"
                )));
            }
            let out_ext = checked_mul(m, n, "output extent")?;
            if out_elems != out_ext {
                return Err(shape_err(format!(
                    "expected output length {out_ext} ({m}x{n}), got {out_elems}"
                )));
            }
            Ok(Some((n, out_ext)))
        };
        let verify_norm_io =
            |residual_id: Option<ValueId>| -> Result<Option<(usize, usize)>, VerifyError> {
                let res_id = require_result()?;
                let xd = static_dims(op.operands[0])?;
                let re = match residual_id {
                    Some(rid) => Some(static_elems(rid)?),
                    None => None,
                };
                let oe = static_elems(res_id)?;
                let (Some(xd), Some(oe)) = (xd, oe) else {
                    return Ok(None);
                };
                let re = match re {
                    Some(Some(re)) => Some(re),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let xe = xd
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| shape_err("input element count overflow".into()))?;
                if xe == 0 || oe == 0 {
                    return Err(shape_err("tensor must be non-empty".into()));
                }
                match re {
                    Some(re) => {
                        if xe != oe || re != oe {
                            return Err(shape_err(format!(
                                "operand lengths ({xe}, {re}) must match result {oe}"
                            )));
                        }
                    }
                    None => {
                        if xe != oe {
                            return Err(shape_err(format!(
                                "input elements {xe} != result elements {oe}"
                            )));
                        }
                    }
                }
                let cols = xd.last().copied().unwrap_or(oe);
                Ok(Some((cols, oe)))
            };
        let verify_norm_param = |param_id: ValueId,
                                 cols: usize,
                                 oe: usize,
                                 param_index: Option<usize>|
         -> Result<(), VerifyError> {
            if let Some(pe) = static_elems(param_id)?
                && pe != cols
                && pe != oe
            {
                let msg = match param_index {
                    Some(idx) => format!(
                        "norm parameter {idx} length {pe} must match cols {cols} or result {oe}"
                    ),
                    None => format!("weight length {pe} must match cols {cols} or result {oe}"),
                };
                return Err(shape_err(msg));
            }
            Ok(())
        };
        let verify_elementwise_operands = || -> Result<(), VerifyError> {
            let res_id = require_result()?;
            if let Some(oe) = static_elems(res_id)? {
                if oe == 0 {
                    return Err(shape_err("tensor must be non-empty".into()));
                }
                for (idx, &oid) in op.operands.iter().enumerate() {
                    if let Some(ie) = static_elems(oid)?
                        && ie != oe
                    {
                        return Err(shape_err(format!(
                            "operand {idx} elements {ie} != result elements {oe}"
                        )));
                    }
                }
            }
            Ok(())
        };

        match short {
            "im2col" => {
                let (Some(&src_id), Some(&res_id)) = (op.operands.first(), op.results.first())
                else {
                    return Err(shape_err("requires >= 1 operand and 1 result".into()));
                };
                let (Some(in_dims), Some(res_elems)) =
                    (static_dims(src_id)?, static_elems(res_id)?)
                else {
                    return Ok(());
                };
                let get_int = |key: &str, default: usize, min: i64| -> Result<usize, VerifyError> {
                    match op.attributes.get(key) {
                        None => Ok(default),
                        Some(Attribute::Int(v)) if *v >= min => usize::try_from(*v)
                            .map_err(|_| shape_err(format!("{key}={v} out of range"))),
                        Some(other) => Err(shape_err(format!(
                            "invalid {key} attribute `{other}` (must be >= {min})"
                        ))),
                    }
                };
                let n = in_dims.first().copied().unwrap_or(1);
                let c = in_dims.get(3).copied().unwrap_or(1);
                let kh = get_int("kh", 1, 1)?;
                let kw = get_int("kw", 1, 1)?;
                let _ = get_int("stride_h", 1, 1)?;
                let _ = get_int("stride_w", 1, 1)?;
                let _ = get_int("pad_h", 0, 0)?;
                let _ = get_int("pad_w", 0, 0)?;
                let oh = get_int("oh", 1, 1)?;
                let ow = get_int("ow", 1, 1)?;
                let out_extent = n
                    .checked_mul(oh)
                    .and_then(|v| v.checked_mul(ow))
                    .and_then(|v| v.checked_mul(kh))
                    .and_then(|v| v.checked_mul(kw))
                    .and_then(|v| v.checked_mul(c))
                    .ok_or_else(|| shape_err("output extent overflow".into()))?;
                if out_extent != res_elems {
                    return Err(shape_err(format!(
                        "computed output extent {out_extent} != result length {res_elems}"
                    )));
                }
            }
            "fused_matmul_epilogue" => {
                if op.operands.len() < 3 {
                    return Err(shape_err(format!(
                        "requires at least 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                let Some((n, out_ext)) = verify_matmul_2d()? else {
                    return Ok(());
                };
                for (idx, &extra_id) in op.operands[2..].iter().enumerate() {
                    if let Some(elems) = static_elems(extra_id)?
                        && elems != 1
                        && elems != n
                        && elems != out_ext
                    {
                        return Err(shape_err(format!(
                            "epilogue operand {} length {elems} must be 1, {n}, or {out_ext}",
                            idx + 2
                        )));
                    }
                }
            }
            "fused_moe" => {
                if op.operands.len() < 5 {
                    return Err(shape_err(format!(
                        "requires at least 5 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                let (Some(xd), Some(w0d), Some(w1d), Some(out_elems)) = (
                    static_dims(op.operands[0])?,
                    static_dims(op.operands[1])?,
                    static_dims(op.operands[2])?,
                    static_elems(res_id)?,
                ) else {
                    return Ok(());
                };
                if xd.len() != 2 || w0d.len() != 2 || w1d.len() != 2 {
                    return Err(shape_err("requires 2D tensors for x, w0, and w1".into()));
                }
                let (m, k) = (xd[0], xd[1]);
                let n = w0d[1];
                if m == 0 || k == 0 || n == 0 {
                    return Err(shape_err(format!(
                        "matrix dimensions must be > 0, got m={m}, k={k}, n={n}"
                    )));
                }
                if w0d[0] != k || w1d[0] != k || w1d[1] != n {
                    return Err(shape_err(format!(
                        "expert weight shape mismatch: expected [{k}, {n}], \
                         got w0={w0d:?}, w1={w1d:?}"
                    )));
                }
                let out_ext = checked_mul(m, n, "output extent")?;
                if out_elems != out_ext {
                    return Err(shape_err(format!(
                        "expected output length {out_ext} ({m}x{n}), got {out_elems}"
                    )));
                }
                for (lbl, &gid) in [("g0", &op.operands[3]), ("g1", &op.operands[4])] {
                    if let Some(ge) = static_elems(gid)?
                        && ge != out_ext
                    {
                        return Err(shape_err(format!(
                            "gate {lbl} length {ge} != expected {out_ext}"
                        )));
                    }
                }
            }
            "fused_attention" => {
                if op.operands.len() < 3 {
                    return Err(shape_err(format!(
                        "requires at least 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                let k_transposed = op
                    .attributes
                    .get("k_transposed")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let (Some(qd), Some(kd), Some(vd), Some(out_elems)) = (
                    static_dims(op.operands[0])?,
                    static_dims(op.operands[1])?,
                    static_dims(op.operands[2])?,
                    static_elems(res_id)?,
                ) else {
                    return Ok(());
                };
                if qd.len() != 2 || kd.len() != 2 || vd.len() != 2 {
                    return Err(shape_err(format!(
                        "requires 2D q, k, v tensors, got ranks {}, {}, {}",
                        qd.len(),
                        kd.len(),
                        vd.len()
                    )));
                }
                let (seq_q, d_k) = (qd[0], qd[1]);
                let (seq_kv, d_v) = (vd[0], vd[1]);
                if seq_q == 0 || d_k == 0 || seq_kv == 0 || d_v == 0 {
                    return Err(shape_err(format!(
                        "attention dims must be > 0, got q={qd:?}, v={vd:?}"
                    )));
                }
                let _ = checked_mul(seq_kv, d_k, "k extent")?;
                let _ = checked_mul(kd[0], kd[1], "k tensor length")?;
                let expected_k = if k_transposed {
                    [seq_kv, d_k]
                } else {
                    [d_k, seq_kv]
                };
                if kd != expected_k {
                    return Err(shape_err(format!(
                        "k shape {kd:?} incompatible with expected {expected_k:?} \
                         (k_transposed={k_transposed}, seq_kv={seq_kv}, d_k={d_k})"
                    )));
                }
                let _ = checked_mul(seq_q, seq_kv, "score extent")?;
                let out_ext = checked_mul(seq_q, d_v, "output extent")?;
                if out_elems != out_ext {
                    return Err(shape_err(format!(
                        "expected output length {out_ext} ({seq_q}x{d_v}), got {out_elems}"
                    )));
                }
                if let Some(&mask_id) = op.operands.get(3)
                    && let Some(mask_elems) = static_elems(mask_id)?
                    && mask_elems == 0
                {
                    return Err(shape_err("mask tensor must be non-empty".into()));
                }
            }
            "fused_qmatmul" => {
                if op.operands.len() < 2 {
                    return Err(shape_err(format!(
                        "requires at least 2 operands, got {}",
                        op.operands.len()
                    )));
                }
                let Some((n, out_ext)) = verify_matmul_2d()? else {
                    return Ok(());
                };
                if let Some(&bias_id) = op.operands.get(2)
                    && let Some(be) = static_elems(bias_id)?
                    && be != 1
                    && be != n
                    && be != out_ext
                {
                    return Err(shape_err(format!(
                        "bias length {be} must be 1, {n}, or {out_ext}"
                    )));
                }
                if let Some(&z_id) = op.operands.get(3)
                    && let Some(ze) = static_elems(z_id)?
                    && ze == 0
                {
                    return Err(shape_err("epilogue operand 3 must be non-empty".into()));
                }
            }
            "fused_gated_mlp" => {
                if op.operands.len() != 2 && op.operands.len() < 4 {
                    return Err(shape_err(format!(
                        "requires 2 or >= 4 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                if op.operands.len() == 2 {
                    let packed = op
                        .attributes
                        .get("packed_rhs")
                        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                    let (Some(xd), Some(wd), Some(out_elems)) = (
                        static_dims(op.operands[0])?,
                        static_dims(op.operands[1])?,
                        static_elems(res_id)?,
                    ) else {
                        return Ok(());
                    };
                    if xd.len() != 2 || wd.len() != 2 {
                        return Err(shape_err("requires 2D input and weight tensors".into()));
                    }
                    let (m, k) = (xd[0], xd[1]);
                    let (wk, wide_n) = if packed {
                        (wd[1], wd[0])
                    } else {
                        (wd[0], wd[1])
                    };
                    if m == 0 || k == 0 || wide_n < 2 || !wide_n.is_multiple_of(2) {
                        return Err(shape_err(format!(
                            "invalid gated MLP dims m={m}, k={k}, wide_n={wide_n} \
                             (wide_n must be even and >= 2)"
                        )));
                    }
                    if k != wk {
                        return Err(shape_err(format!(
                            "contracting dim mismatch: lhs k={k} vs weight k={wk}"
                        )));
                    }
                    let n = wide_n / 2;
                    let out_ext = checked_mul(m, n, "output extent")?;
                    if out_elems != out_ext {
                        return Err(shape_err(format!(
                            "expected output length {out_ext} ({m}x{n}), got {out_elems}"
                        )));
                    }
                } else {
                    let (Some(xd), Some(wgd), Some(wud), Some(wdd), Some(out_elems)) = (
                        static_dims(op.operands[0])?,
                        static_dims(op.operands[1])?,
                        static_dims(op.operands[2])?,
                        static_dims(op.operands[3])?,
                        static_elems(res_id)?,
                    ) else {
                        return Ok(());
                    };
                    if xd.len() != 2 || wgd.len() != 2 || wud.len() != 2 || wdd.len() != 2 {
                        return Err(shape_err(
                            "requires 2D tensors for x, w_gate, w_up, w_down".into(),
                        ));
                    }
                    let (m, k) = (xd[0], xd[1]);
                    let (h, d) = (wgd[1], wdd[1]);
                    if m == 0 || k == 0 || h == 0 || d == 0 {
                        return Err(shape_err("gated MLP dims must be > 0".into()));
                    }
                    if wgd[0] != k || wud[0] != k || wud[1] != h || wdd[0] != h {
                        return Err(shape_err(format!(
                            "incompatible gated MLP weight shapes: x={xd:?}, \
                             w_gate={wgd:?}, w_up={wud:?}, w_down={wdd:?}"
                        )));
                    }
                    let out_ext = checked_mul(m, d, "output extent")?;
                    if out_elems != out_ext {
                        return Err(shape_err(format!(
                            "expected output length {out_ext} ({m}x{d}), got {out_elems}"
                        )));
                    }
                }
            }
            "fused_softmax" | "fused_log_softmax" | "fused_gelu" => {
                if op.operands.len() != 1 {
                    return Err(shape_err(format!(
                        "requires 1 operand, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                if let (Some(ie), Some(oe)) = (static_elems(op.operands[0])?, static_elems(res_id)?)
                {
                    if ie == 0 || oe == 0 {
                        return Err(shape_err("tensor must be non-empty".into()));
                    }
                    if ie != oe {
                        return Err(shape_err(format!(
                            "operand elements {ie} != result elements {oe}"
                        )));
                    }
                }
            }
            "fused_rmsnorm" => {
                if op.operands.is_empty() || op.operands.len() > 2 {
                    return Err(shape_err(format!(
                        "requires 1 or 2 operands, got {}",
                        op.operands.len()
                    )));
                }
                if let Some((cols, oe)) = verify_norm_io(None)?
                    && let Some(&w_id) = op.operands.get(1)
                {
                    verify_norm_param(w_id, cols, oe, None)?;
                }
            }
            "fused_residual_rmsnorm" => {
                if op.operands.len() < 2 || op.operands.len() > 3 {
                    return Err(shape_err(format!(
                        "requires 2 or 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                if let Some((cols, oe)) = verify_norm_io(Some(op.operands[1]))?
                    && let Some(&w_id) = op.operands.get(2)
                {
                    verify_norm_param(w_id, cols, oe, None)?;
                }
            }
            "fused_layernorm" => {
                if op.operands.is_empty() || op.operands.len() > 3 {
                    return Err(shape_err(format!(
                        "requires 1 to 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                if let Some((cols, oe)) = verify_norm_io(None)? {
                    for (idx, &param_id) in op.operands[1..].iter().enumerate() {
                        verify_norm_param(param_id, cols, oe, Some(idx + 1))?;
                    }
                }
            }
            "fused_swiglu" | "fused_geglu" => {
                if op.operands.len() != 2 {
                    return Err(shape_err(format!(
                        "requires 2 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                if let (Some(ge), Some(ue), Some(oe)) = (
                    static_elems(op.operands[0])?,
                    static_elems(op.operands[1])?,
                    static_elems(res_id)?,
                ) {
                    if oe == 0 {
                        return Err(shape_err("tensor must be non-empty".into()));
                    }
                    if ge != oe || ue != oe {
                        return Err(shape_err(format!(
                            "operand lengths ({ge}, {ue}) must match result {oe}"
                        )));
                    }
                }
            }
            "fused_rope" => {
                if op.operands.len() != 3 {
                    return Err(shape_err(format!(
                        "requires 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                if let (Some(xd), Some(ce), Some(se), Some(oe)) = (
                    static_dims(op.operands[0])?,
                    static_elems(op.operands[1])?,
                    static_elems(op.operands[2])?,
                    static_elems(res_id)?,
                ) {
                    let xe = xd
                        .iter()
                        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                        .ok_or_else(|| shape_err("input element count overflow".into()))?;
                    if oe == 0 || xe != oe || ce != oe || se != oe {
                        return Err(shape_err(format!(
                            "operand lengths ({xe}, {ce}, {se}) must be > 0 and match result {oe}"
                        )));
                    }
                    let cols = xd.last().copied().unwrap_or(oe);
                    if cols < 2 || !cols.is_multiple_of(2) || !oe.is_multiple_of(cols) {
                        return Err(shape_err(format!(
                            "trailing dim {cols} must be even, >= 2, and divide {oe}"
                        )));
                    }
                }
            }
            "fused_add_max" | "fma" | "fused_fma" => {
                if op.operands.len() != 3 {
                    return Err(shape_err(format!(
                        "requires 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                verify_elementwise_operands()?;
            }
            "fused_add_relu" => {
                if op.operands.len() < 2 || op.operands.len() > 3 {
                    return Err(shape_err(format!(
                        "requires 2 or 3 operands, got {}",
                        op.operands.len()
                    )));
                }
                verify_elementwise_operands()?;
            }
            "fused_map_reduce" => {
                if op.operands.len() < 2 {
                    return Err(shape_err(format!(
                        "requires at least 2 operands, got {}",
                        op.operands.len()
                    )));
                }
                let res_id = require_result()?;
                if let (Some(xe), Some(inite), Some(oe)) = (
                    static_elems(op.operands[0])?,
                    static_elems(op.operands[1])?,
                    static_elems(res_id)?,
                ) {
                    if oe == 0 || inite == 0 {
                        return Err(shape_err("tensors must be non-empty".into()));
                    }
                    if xe < oe || !xe.is_multiple_of(oe) {
                        return Err(shape_err(format!(
                            "input elements {xe} must be a positive multiple of result {oe}"
                        )));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Strips source location metadata (`Location::Unknown`) from all operations in the
    /// module, returning the number of operations modified.
    pub fn strip_debug_info(&mut self) -> usize {
        let mut modified = 0usize;
        for (_, op) in &mut self.ops {
            if op.location != Location::Unknown {
                op.location = Location::Unknown;
                modified += 1;
            }
        }
        modified
    }
}

/// Reusable O(1)-rollback lexical SSA scope tracker for [`Module::verify_strict`].
struct StrictScope {
    defined_epoch: SecondaryMap<ValueId, u32>,
    trail: Vec<(ValueId, Option<u32>)>,
    epoch: u32,
    next_epoch: u32,
}

impl StrictScope {
    fn with_capacity(num_values: usize) -> Self {
        Self {
            defined_epoch: SecondaryMap::with_capacity(num_values),
            trail: Vec::with_capacity(num_values),
            epoch: 0,
            next_epoch: 0,
        }
    }

    #[inline]
    fn contains(&self, val: ValueId) -> bool {
        self.defined_epoch.get(val) == Some(&self.epoch)
    }

    #[inline]
    fn define(&mut self, val: ValueId) {
        let prev = self.defined_epoch.insert(val, self.epoch);
        self.trail.push((val, prev));
    }

    #[inline]
    fn mark(&self) -> usize {
        self.trail.len()
    }

    #[inline]
    fn rollback(&mut self, mark: usize) {
        while self.trail.len() > mark {
            if let Some((val, prev)) = self.trail.pop() {
                match prev {
                    Some(prev_epoch) => {
                        self.defined_epoch.insert(val, prev_epoch);
                    }
                    None => {
                        self.defined_epoch.remove(val);
                    }
                }
            }
        }
    }

    #[inline]
    fn rollback_into(&mut self, mark: usize, unwound: &mut std::collections::HashSet<ValueId>) {
        while self.trail.len() > mark {
            if let Some((val, prev)) = self.trail.pop() {
                unwound.insert(val);
                match prev {
                    Some(prev_epoch) => {
                        self.defined_epoch.insert(val, prev_epoch);
                    }
                    None => {
                        self.defined_epoch.remove(val);
                    }
                }
            }
        }
    }

    #[inline]
    fn enter_isolated(&mut self) -> u32 {
        let saved = self.epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
        self.epoch = self.next_epoch;
        saved
    }

    #[inline]
    fn exit_isolated(&mut self, saved_epoch: u32) {
        self.epoch = saved_epoch;
    }
}

/// Linear-time per-block index of non-return value uses, last-use positions, and
/// prefix-sum barrier counts.
#[derive(Debug, Clone)]
pub struct BlockPositionIndex {
    op_count: usize,
    /// Per-value `(non_return_use_count, last_use_pos, last_use_op)`.
    value_uses: SecondaryMap<ValueId, (usize, usize, OpId)>,
    barrier_prefix: Vec<usize>,
}

impl BlockPositionIndex {
    /// Builds a `BlockPositionIndex` over `ops` in a single linear pass, counting
    /// barrier operations matched by `is_barrier`.
    pub fn build<F>(module: &Module, ops: &[OpId], mut is_barrier: F) -> Self
    where
        F: FnMut(&Operation) -> bool,
    {
        let mut value_uses: SecondaryMap<ValueId, (usize, usize, OpId)> =
            SecondaryMap::with_capacity(ops.len());
        let mut barrier_prefix = Vec::with_capacity(ops.len() + 1);
        barrier_prefix.push(0);

        let mut barriers_so_far = 0usize;
        for (pos, &op_id) in ops.iter().enumerate() {
            if let Some(op) = module.ops.get(op_id) {
                if is_barrier(op) {
                    barriers_so_far += 1;
                }
                if !op.is_op("func", "return") {
                    for &operand in &op.operands {
                        if let Some((count, last_pos, last_op)) = value_uses.get_mut(operand) {
                            if *last_pos != pos {
                                *count += 1;
                                *last_pos = pos;
                                *last_op = op_id;
                            }
                        } else {
                            value_uses.insert(operand, (1, pos, op_id));
                        }
                    }
                }
            }
            barrier_prefix.push(barriers_so_far);
        }

        Self {
            op_count: ops.len(),
            value_uses,
            barrier_prefix,
        }
    }

    /// Returns the number of operations indexed in this block.
    pub fn len(&self) -> usize {
        self.op_count
    }

    /// Returns `true` if the indexed block contains no operations.
    pub fn is_empty(&self) -> bool {
        self.op_count == 0
    }

    /// Returns the number of distinct non-`func.return` operations in the block
    /// that use `val`.
    pub fn non_return_use_count(&self, val: ValueId) -> usize {
        self.value_uses.get(val).map_or(0, |&(count, _, _)| count)
    }

    /// Returns the `(index, OpId)` of the last non-`func.return` operation in the
    /// block that uses `val`, if any.
    pub fn last_non_return_use(&self, val: ValueId) -> Option<(usize, OpId)> {
        self.value_uses
            .get(val)
            .map(|&(_, last_pos, last_op)| (last_pos, last_op))
    }

    /// Returns the number of barrier operations strictly between `def_pos` and
    /// `use_pos` (i.e., in `ops[def_pos + 1..use_pos]`) in $O(1)$ time.
    pub fn barriers_between(&self, def_pos: usize, use_pos: usize) -> usize {
        let start = def_pos.saturating_add(1);
        let end = use_pos.min(self.op_count);
        if start >= end {
            return 0;
        }
        self.barrier_prefix[end] - self.barrier_prefix[start]
    }

    /// Returns `true` if at least one barrier operation lies strictly between
    /// `def_pos` and `use_pos` in $O(1)$ time.
    pub fn has_barrier_between(&self, def_pos: usize, use_pos: usize) -> bool {
        self.barriers_between(def_pos, use_pos) > 0
    }
}

/// Linear-time batch rewriter for a single [`Block`].
///
/// Collects deferred op insertions (before or after anchor ops) and removals without shifting
/// `block.ops` on every edit, then rebuilds `block.ops` and refreshes block position indices in
/// one $O(N)$ pass via [`BlockRewriter::apply`].
///
/// Also maintains an $O(1)$ position map of the block's initial operations and a live membership
/// set so passes can predicate [`Module::replace_all_uses_if`] without cloning `block.ops`.
///
/// **Invariant:** Always call [`apply`](Self::apply) after recording edits. Because
/// [`create_and_insert_before`](Self::create_and_insert_before),
/// [`create_and_insert_after`](Self::create_and_insert_after), and
/// [`erase_op`](Self::erase_op) mutate `module.ops` immediately while deferring `block.ops`
/// updates, dropping a dirty `BlockRewriter` without calling `apply` (for example, on an early
/// `?` return) leaves orphan ops or dangling `block.ops` entries.
#[must_use = "BlockRewriter edits are deferred until apply(module) is called"]
#[derive(Debug)]
pub struct BlockRewriter {
    block: BlockId,
    initial_pos: SecondaryMap<OpId, usize>,
    member_ops: SecondaryMap<OpId, ()>,
    insert_before: SecondaryMap<OpId, SmallVec<[(OpId, u32); 2]>>,
    insert_after: SecondaryMap<OpId, SmallVec<[(OpId, u32); 2]>>,
    move_after: SecondaryMap<OpId, SmallVec<[(OpId, u32); 2]>>,
    move_gen: SecondaryMap<OpId, u32>,
    removed: SecondaryMap<OpId, ()>,
    inserted_count: usize,
    removed_count: usize,
    dirty: bool,
}

impl BlockRewriter {
    /// Creates a new `BlockRewriter` snapshotting initial op positions and membership for `block`.
    pub fn new(module: &Module, block: BlockId) -> Self {
        let cap = module.blocks.get(block).map_or(0, |b| b.ops.len());
        let mut initial_pos = SecondaryMap::with_capacity(cap);
        let mut member_ops = SecondaryMap::with_capacity(cap);
        if let Some(blk) = module.blocks.get(block) {
            for (idx, &op_id) in blk.ops.iter().enumerate() {
                initial_pos.insert(op_id, idx);
                member_ops.insert(op_id, ());
            }
        }
        Self {
            block,
            initial_pos,
            member_ops,
            insert_before: SecondaryMap::new(),
            insert_after: SecondaryMap::new(),
            move_after: SecondaryMap::new(),
            move_gen: SecondaryMap::new(),
            removed: SecondaryMap::new(),
            inserted_count: 0,
            removed_count: 0,
            dirty: false,
        }
    }

    /// Returns the target [`BlockId`] managed by this rewriter.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// Returns the initial 0-based index of `op_id` in `block` at rewriter creation time, if any.
    #[inline]
    pub fn initial_position(&self, op_id: OpId) -> Option<usize> {
        self.initial_pos.get(op_id).copied()
    }

    /// Returns `true` if `op_id` was present in `block` when this rewriter was created.
    #[inline]
    pub fn contains_initial(&self, op_id: OpId) -> bool {
        self.initial_pos.contains_key(op_id)
    }

    /// Returns `true` if `op_id` is currently a live member of `block` (either initially present
    /// or scheduled for insertion, and not marked removed).
    #[inline]
    pub fn contains_op(&self, op_id: OpId) -> bool {
        self.member_ops.contains_key(op_id)
    }

    /// Schedules an already-created unlinked `new_op` to be inserted immediately before `anchor`
    /// in insertion order when [`apply`](Self::apply) runs.
    ///
    /// `anchor` must belong to this block (either an initial op, even if marked removed, or an
    /// op previously scheduled for insertion via this rewriter).
    pub fn insert_before(&mut self, anchor: OpId, new_op: OpId) {
        debug_assert!(
            self.contains_initial(anchor) || self.contains_op(anchor),
            "BlockRewriter::insert_before anchor must belong to this block"
        );
        if let Some(list) = self.insert_before.get_mut(anchor) {
            list.push((new_op, 0));
        } else {
            let mut list = SmallVec::new();
            list.push((new_op, 0));
            self.insert_before.insert(anchor, list);
        }
        self.member_ops.insert(new_op, ());
        self.inserted_count += 1;
        self.dirty = true;
    }

    /// Schedules an already-created unlinked `new_op` to be inserted immediately after `anchor`
    /// in insertion order when [`apply`](Self::apply) runs.
    ///
    /// `anchor` must belong to this block (either an initial op, even if marked removed, or an
    /// op previously scheduled for insertion via this rewriter).
    pub fn insert_after(&mut self, anchor: OpId, new_op: OpId) {
        debug_assert!(
            self.contains_initial(anchor) || self.contains_op(anchor),
            "BlockRewriter::insert_after anchor must belong to this block"
        );
        if let Some(list) = self.insert_after.get_mut(anchor) {
            list.push((new_op, 0));
        } else {
            let mut list = SmallVec::new();
            list.push((new_op, 0));
            self.insert_after.insert(anchor, list);
        }
        self.member_ops.insert(new_op, ());
        self.inserted_count += 1;
        self.dirty = true;
    }

    /// Schedules an operation `op_id` to be relocated immediately before `anchor` when
    /// [`apply`](Self::apply) runs.
    ///
    /// `op_id` may either already belong to this block or be an already-unlinked op being moved
    /// in from another block. Repeated moves of the same `op_id` supersede earlier moves so
    /// `op_id` is emitted once at its final destination. Multiple ops moved before the same
    /// `anchor` are emitted in call order, matching [`Module::move_op_before`].
    ///
    /// **Chained moves & acyclicity:** Moves attach `op_id` to `anchor` in the deferred rewrite
    /// graph, so if `op_a` is moved relative to `op_b` and `op_b` is later moved relative to
    /// `op_c`, `op_a` stays attached to `op_b` and moves with it (unlike eager
    /// [`Module::move_op_before`], which leaves `op_a` behind). Active move dependencies must
    /// remain acyclic when [`apply`](Self::apply) runs; cyclic moves panic rather than silently
    /// dropping live ops.
    pub fn move_before(&mut self, op_id: OpId, anchor: OpId) {
        if op_id == anchor {
            return;
        }
        debug_assert!(
            !self.removed.contains_key(op_id),
            "BlockRewriter::move_before cannot move a removed op"
        );
        debug_assert!(
            self.contains_initial(anchor) || self.contains_op(anchor),
            "BlockRewriter::move_before anchor must belong to this block"
        );
        if !self.contains_initial(op_id) && !self.contains_op(op_id) {
            self.inserted_count += 1;
        }
        let gen_id = self.move_gen.get(op_id).copied().unwrap_or(0) + 1;
        self.move_gen.insert(op_id, gen_id);
        if let Some(list) = self.insert_before.get_mut(anchor) {
            list.push((op_id, gen_id));
        } else {
            let mut list = SmallVec::new();
            list.push((op_id, gen_id));
            self.insert_before.insert(anchor, list);
        }
        if !self.removed.contains_key(op_id) {
            self.member_ops.insert(op_id, ());
        }
        self.dirty = true;
    }

    /// Schedules an operation `op_id` to be relocated immediately after `anchor` when
    /// [`apply`](Self::apply) runs.
    ///
    /// `op_id` may either already belong to this block or be an already-unlinked op being moved
    /// in from another block. Repeated moves of the same `op_id` supersede earlier moves so
    /// `op_id` is emitted once at its final destination. Multiple ops moved after the same
    /// `anchor` are placed immediately after `anchor` in LIFO order (most recent move closest to
    /// `anchor`), matching [`Module::move_op_after`].
    ///
    /// **Chained moves & acyclicity:** Moves attach `op_id` to `anchor` in the deferred rewrite
    /// graph, so if `op_a` is moved relative to `op_b` and `op_b` is later moved relative to
    /// `op_c`, `op_a` stays attached to `op_b` and moves with it (unlike eager
    /// [`Module::move_op_after`], which leaves `op_a` behind). Active move dependencies must
    /// remain acyclic when [`apply`](Self::apply) runs; cyclic moves panic rather than silently
    /// dropping live ops.
    pub fn move_after(&mut self, op_id: OpId, anchor: OpId) {
        if op_id == anchor {
            return;
        }
        debug_assert!(
            !self.removed.contains_key(op_id),
            "BlockRewriter::move_after cannot move a removed op"
        );
        debug_assert!(
            self.contains_initial(anchor) || self.contains_op(anchor),
            "BlockRewriter::move_after anchor must belong to this block"
        );
        if !self.contains_initial(op_id) && !self.contains_op(op_id) {
            self.inserted_count += 1;
        }
        let gen_id = self.move_gen.get(op_id).copied().unwrap_or(0) + 1;
        self.move_gen.insert(op_id, gen_id);
        if let Some(list) = self.move_after.get_mut(anchor) {
            list.push((op_id, gen_id));
        } else {
            let mut list = SmallVec::new();
            list.push((op_id, gen_id));
            self.move_after.insert(anchor, list);
        }
        if !self.removed.contains_key(op_id) {
            self.member_ops.insert(op_id, ());
        }
        self.dirty = true;
    }

    /// Creates a new unlinked operation in `module` and schedules it for insertion immediately
    /// before `anchor` when [`apply`](Self::apply) runs.
    pub fn create_and_insert_before(
        &mut self,
        module: &mut Module,
        anchor: OpId,
        desc: OpDesc,
    ) -> OpId {
        let op_id = module.create_operation_unlinked(desc);
        self.insert_before(anchor, op_id);
        op_id
    }

    /// Creates a new unlinked operation in `module` and schedules it for insertion immediately
    /// after `anchor` when [`apply`](Self::apply) runs.
    pub fn create_and_insert_after(
        &mut self,
        module: &mut Module,
        anchor: OpId,
        desc: OpDesc,
    ) -> OpId {
        let op_id = module.create_operation_unlinked(desc);
        self.insert_after(anchor, op_id);
        op_id
    }

    /// Marks `op_id` for removal from `block` (and from `module` arenas on [`apply`](Self::apply)).
    pub fn mark_removed(&mut self, op_id: OpId) {
        if self.removed.insert(op_id, ()).is_none() {
            self.removed_count += 1;
        }
        self.member_ops.remove(op_id);
        self.dirty = true;
    }

    /// Immediately removes `op_id` from `module` arenas and incremental use-def indices while
    /// deferring its unlinking from `block.ops` until [`apply`](Self::apply).
    pub fn erase_op(&mut self, module: &mut Module, op_id: OpId) {
        self.mark_removed(op_id);
        module.remove_op_unlinked(op_id);
    }

    /// Rebuilds `block.ops` in a single $O(N)$ pass, refreshes block position indices, and
    /// deletes any remaining marked-removed operations from `module` arenas.
    ///
    /// # Panics
    ///
    /// Panics before mutating `module` if active move dependencies form a cycle or reference an
    /// unreachable anchor such that one or more live operations would be dropped.
    pub fn apply(self, module: &mut Module) {
        if !self.dirty {
            return;
        }
        let Some(blk) = module.blocks.get(self.block) else {
            return;
        };
        let cap = blk
            .ops
            .len()
            .saturating_add(self.inserted_count)
            .saturating_sub(self.removed_count);
        let mut new_ops = Vec::with_capacity(cap);
        let mut stack: Vec<(OpId, u8, u32)> = Vec::with_capacity(blk.ops.len());
        for &op_id in blk.ops.iter().rev() {
            stack.push((op_id, 0, 0));
        }
        while let Some((op_id, phase, expected_gen)) = stack.pop() {
            let current_gen = self.move_gen.get(op_id).copied().unwrap_or(0);
            if expected_gen != current_gen {
                continue;
            }
            match phase {
                0 => {
                    stack.push((op_id, 1, expected_gen));
                    if let Some(before) = self.insert_before.get(op_id) {
                        for &(ins, g) in before.iter().rev() {
                            stack.push((ins, 0, g));
                        }
                    }
                }
                1 => {
                    if !self.removed.contains_key(op_id) {
                        new_ops.push(op_id);
                    }
                    if let Some(after) = self.insert_after.get(op_id) {
                        for &(ins, g) in after.iter().rev() {
                            stack.push((ins, 0, g));
                        }
                    }
                    if let Some(moved_after) = self.move_after.get(op_id) {
                        for &(mv, g) in moved_after {
                            stack.push((mv, 0, g));
                        }
                    }
                }
                _ => {}
            }
        }
        assert_eq!(
            new_ops.len(),
            self.member_ops.len(),
            "BlockRewriter::apply detected cyclic or unreachable move dependencies \
             (emitted {} of {} live ops)",
            new_ops.len(),
            self.member_ops.len(),
        );
        module.set_block_ops(self.block, new_ops);
        for (op_id, ()) in self.removed {
            if module.ops.contains_key(op_id) {
                module.remove_op_unlinked(op_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;
    use std::collections::HashMap;

    #[test]
    fn test_use_map_batch_replace_unlinked_removal_and_verify_strict() {
        let src = concat!(
            "module @unit_mlir {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %v1 = stablehlo.tanh %x : tensor<4xf32>\n",
            "    %v2 = stablehlo.exponential %x : tensor<4xf32>\n",
            "    %v3 = stablehlo.negate %v1 : tensor<4xf32>\n",
            "    func.return %v3 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse unit_mlir");
        let fn_id = m.functions()[0];
        let blk_id = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let op1 = m.blocks[blk_id].ops[0];
        let op2 = m.blocks[blk_id].ops[1];
        let op3 = m.blocks[blk_id].ops[2];
        let v1 = m.ops[op1].results[0];
        let v2 = m.ops[op2].results[0];

        let use_map = m.build_use_map();
        assert_eq!(use_map.get(&v1).map(|u| u.as_slice()), Some(&[op3][..]));

        let rewrites = HashMap::from([(v1, v2)]);
        assert_eq!(m.batch_replace_uses(&rewrites), 1);
        assert_eq!(m.ops[op3].operands.as_slice(), &[v2]);

        m.blocks[blk_id].ops.retain(|&id| id != op1);
        m.remove_op_unlinked(op1);
        assert_eq!(m.audit_orphans(), (0, 0));
        assert!(m.verify_strict().is_ok());

        let mut bad = m.clone();
        bad.blocks[blk_id].ops.swap(1, 2);
        assert!(matches!(
            bad.verify_strict(),
            Err(VerifyError::TerminatorNotLast { .. })
        ));

        // Parent-block tracking & erase_op / wrong-block remove_op safety
        assert_eq!(m.parent_block(op2), Some(blk_id));
        let root_blk = m.body_block();
        m.remove_op(root_blk, op2);
        assert!(m.parent_block(op2).is_none());
        assert!(!m.blocks[blk_id].ops.contains(&op2));
        assert!(m.erase_op(op3));
        assert!(!m.erase_op(op3));
        assert_eq!(m.audit_orphans(), (0, 0));
    }

    #[test]
    fn test_positional_insert_before_after_fallback_custom_syntax_and_parent_cache() {
        let src = concat!(
            "module @pos_insert {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %v1 = stablehlo.tanh %x : tensor<4xf32>\n",
            "    %v2 = stablehlo.negate %v1 : tensor<4xf32>\n",
            "    func.return %v2 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse pos_insert");
        let fn_id = m.functions()[0];
        let blk_id = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let arg_x = m.blocks[blk_id].arguments[0];
        let ty = m.values[arg_x].ty.clone();
        let op1 = m.blocks[blk_id].ops[0];
        let op2 = m.blocks[blk_id].ops[1];
        let ret_op = m.blocks[blk_id].ops[2];

        // 1. insert_operation_before splices immediately before anchor and propagates custom_syntax
        let before_id = m.insert_operation_before(
            blk_id,
            op2,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(None, ty.clone())],
                custom_syntax: false,
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        assert_eq!(m.blocks[blk_id].ops, vec![op1, before_id, op2, ret_op]);
        assert!(!m.ops[before_id].custom_syntax);
        assert_eq!(m.op_parent_block.get(before_id), Some(&blk_id));
        assert_eq!(m.parent_block(before_id), Some(blk_id));
        assert_eq!(m.ops[before_id].results.len(), 1);

        // 2. insert_operation_after splices immediately after anchor and propagates custom_syntax
        let after_id = m.insert_operation_after(
            blk_id,
            op1,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(None, ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "exponential"))
            },
        );
        assert_eq!(
            m.blocks[blk_id].ops,
            vec![op1, after_id, before_id, op2, ret_op]
        );
        assert!(m.ops[after_id].custom_syntax);
        assert_eq!(m.op_parent_block.get(after_id), Some(&blk_id));
        assert_eq!(m.parent_block(after_id), Some(blk_id));

        // 3. Missing anchor falls back to appending to the end of the block for both methods
        let missing_anchor = fn_id; // belongs to root block, not blk_id
        let fallback_before = m.insert_operation_before(
            blk_id,
            missing_anchor,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(None, ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "sine"))
            },
        );
        let fallback_after = m.insert_operation_after(
            blk_id,
            missing_anchor,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(None, ty)],
                custom_syntax: false,
                ..OpDesc::new(OpName::new("stablehlo", "cosine"))
            },
        );
        assert_eq!(
            m.blocks[blk_id].ops,
            vec![
                op1,
                after_id,
                before_id,
                op2,
                ret_op,
                fallback_before,
                fallback_after
            ]
        );
        assert_eq!(m.op_parent_block.get(fallback_before), Some(&blk_id));
        assert_eq!(m.op_parent_block.get(fallback_after), Some(&blk_id));
        assert_eq!(m.parent_block(fallback_before), Some(blk_id));
        assert_eq!(m.parent_block(fallback_after), Some(blk_id));
        assert!(!m.ops[fallback_after].custom_syntax);
        assert_eq!(m.audit_orphans(), (0, 0));
    }

    #[test]
    fn test_enriched_verify_diagnostics_and_aggregation() {
        // 1. ImplicitBroadcast includes @main, %y, loc(...), and MLIR tensor notation
        let bcast_src = concat!(
            "module @m {\n",
            "  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {\n",
            "    %y = stablehlo.add %a, %b : ",
            "(tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32> loc(\"model.py\":42:8)\n",
            "    func.return %y : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let bcast_mod = parse_mlir(bcast_src).expect("parse bcast_src");
        let err = bcast_mod
            .verify_strict()
            .expect_err("implicit broadcast must fail");
        let msg = err.to_string();
        assert!(msg.contains("@main"), "expected @main in: {msg}");
        assert!(msg.contains("%y"), "expected %y in: {msg}");
        assert!(
            msg.contains("loc(\"model.py\":42:8)"),
            "expected loc in: {msg}"
        );
        assert!(
            msg.contains("tensor<2x4xf32> vs tensor<4xf32>"),
            "expected MLIR tensor notation in: {msg}"
        );

        // 2. Multiple strict verification errors are collected in one pass
        let multi_src = concat!(
            "module @m {\n",
            "  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {\n",
            "    %y1 = stablehlo.add %a, %b : ",
            "(tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32> loc(\"model.py\":10:4)\n",
            "    %y2 = stablehlo.multiply %a, %b : ",
            "(tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32> loc(\"model.py\":11:4)\n",
            "    func.return %y2 : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let multi_mod = parse_mlir(multi_src).expect("parse multi_src");
        let multi_err = multi_mod
            .verify_strict()
            .expect_err("two implicit broadcasts must fail");
        assert!(matches!(multi_err, VerifyError::Multiple(ref errs) if errs.len() == 2));
        let multi_msg = multi_err.to_string();
        assert!(multi_msg.contains("%y1") && multi_msg.contains("loc(\"model.py\":10:4)"));
        assert!(multi_msg.contains("%y2") && multi_msg.contains("loc(\"model.py\":11:4)"));

        // 3. DuplicateBlock formats human-readable block index and never SlotMap debug keys
        let mut dup_mod = parse_mlir(bcast_src).expect("parse for dup block");
        let fn_id = dup_mod.functions()[0];
        let fn_reg = dup_mod.ops[fn_id].regions[0];
        let blk_id = dup_mod.regions[fn_reg].blocks[0];
        dup_mod.regions[fn_reg].blocks.push(blk_id);
        let dup_err = dup_mod.verify().expect_err("duplicate block must fail");
        let dup_msg = dup_err.to_string();
        assert!(
            !dup_msg.contains("BlockId(") && !dup_msg.contains("KeyData("),
            "raw SlotMap key leaked in: {dup_msg}"
        );
        assert!(
            dup_msg.contains("^bb1") || dup_msg.contains("index 1"),
            "expected readable block index in: {dup_msg}"
        );
    }

    #[test]
    fn test_incremental_indices_edits_replacements_clones_serde_and_verify() {
        let src = concat!(
            "module @inc_idx_test {\n",
            "  func.func @f(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %sq = stablehlo.multiply %x, %x : tensor<4xf32>\n",
            "    %sum = stablehlo.add %sq, %y : tensor<4xf32>\n",
            "    func.return %sum : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse inc_idx_test");
        assert!(m.verify_strict().is_ok());

        let fn_id = m.functions()[0];
        let fn_reg = m.ops[fn_id].regions[0];
        let blk = m.regions[fn_reg].blocks[0];
        let x = m.blocks[blk].arguments[0];
        let y = m.blocks[blk].arguments[1];
        let sq_op = m.blocks[blk].ops[0];
        let sum_op = m.blocks[blk].ops[1];
        let ret_op = m.blocks[blk].ops[2];
        let sq_val = m.ops[sq_op].results[0];
        let sum_val = m.ops[sum_op].results[0];
        let f32_4 = m.values[x].ty.clone();

        // Duplicate operand counting: %x is used twice in %sq.
        assert_eq!(m.use_count(x), 2);
        assert_eq!(m.use_count(y), 1);
        assert_eq!(m.use_count(sq_val), 1);
        assert_eq!(m.parent_block(sq_op), Some(blk));
        assert_eq!(m.parent_block(sum_op), Some(blk));

        // Operand edit helpers: swap_operands, set_operand, set_operands, replace_operand_in_op.
        m.swap_operands(sum_op, 0, 1);
        assert_eq!(m.ops[sum_op].operands.as_slice(), &[y, sq_val]);
        assert!(m.verify_strict().is_ok());

        m.set_operand(sq_op, 1, y);
        assert_eq!(m.use_count(x), 1);
        assert_eq!(m.use_count(y), 2);
        assert!(m.verify_strict().is_ok());

        m.replace_operand_in_op(sq_op, y, x);
        assert_eq!(m.use_count(x), 2);
        assert_eq!(m.use_count(y), 1);

        // High-fanout (>8 users) exercises Inline -> Hashed UseList promotion.
        let mut fanout_ops = Vec::new();
        for i in 0..12 {
            let op_id = m.insert_operation_before(
                blk,
                ret_op,
                OpDesc {
                    operands: smallvec::smallvec![sq_val],
                    result_types: vec![(Some(format!("fan_{i}")), f32_4.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "tanh"))
                },
            );
            fanout_ops.push(op_id);
        }
        assert_eq!(m.use_count(sq_val), 13);
        assert!(m.verify_strict().is_ok());

        // Chained replacements via replace_all_uses and batch_replace_uses.
        let chain_a = m.insert_operation_after(
            blk,
            sq_op,
            OpDesc {
                operands: smallvec::smallvec![x],
                result_types: vec![(Some("chain_a".to_string()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "negate"))
            },
        );
        let chain_a_val = m.ops[chain_a].results[0];
        let chain_b = m.insert_operation_after(
            blk,
            chain_a,
            OpDesc {
                operands: smallvec::smallvec![y],
                result_types: vec![(Some("chain_b".to_string()), f32_4)],
                ..OpDesc::new(OpName::new("stablehlo", "cosine"))
            },
        );
        let chain_b_val = m.ops[chain_b].results[0];

        assert_eq!(m.replace_all_uses(sq_val, chain_a_val), 13);
        assert_eq!(m.use_count(sq_val), 0);
        assert_eq!(m.use_count(chain_a_val), 13);
        assert!(m.verify_strict().is_ok());

        let rewrites = HashMap::from([(chain_a_val, chain_b_val), (sum_val, chain_b_val)]);
        let replaced = m.batch_replace_uses(&rewrites);
        assert_eq!(replaced, 14);
        assert_eq!(m.use_count(chain_a_val), 0);
        assert_eq!(m.use_count(chain_b_val), 14);
        assert!(m.verify_strict().is_ok());

        // Remove dead fanout ops and verify O(1) hint-based removals preserve indices.
        for &op_id in &fanout_ops {
            m.clear_operands(op_id);
            assert!(m.erase_op(op_id));
        }
        assert_eq!(m.use_count(chain_b_val), 2);
        m.remove_op(blk, sq_op);
        m.remove_op(blk, chain_a);
        assert!(m.parent_block(sq_op).is_none());
        assert_eq!(m.audit_orphans(), (0, 0));
        assert!(m.verify_strict().is_ok());

        // Region cloning (local & cross-module) and shared-region reference counting.
        let mut local_map = HashMap::new();
        let cloned_regs = m.clone_regions_local(&[fn_reg], &mut local_map);
        assert_eq!(cloned_regs.len(), 1);
        let cloned_reg = cloned_regs[0];
        let root_blk = m.body_block();
        let mut fn2_attrs = IndexMap::new();
        fn2_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("f_clone".to_string()),
        );
        let fn2_op = m.add_operation(
            root_blk,
            OpDesc {
                attributes: fn2_attrs,
                regions: vec![cloned_reg],
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );
        assert!(m.verify_strict().is_ok());

        // Cross-module clone_regions_from keeps indices consistent in destination module.
        let mut dst = Module::new(Some("dst".to_string()));
        let mut xmap = HashMap::new();
        let dst_regs = dst.clone_regions_from(&m, &[fn_reg], &mut xmap);
        let mut dst_attrs = IndexMap::new();
        dst_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("f_dst".to_string()),
        );
        let dst_root = dst.body_block();
        dst.add_operation(
            dst_root,
            OpDesc {
                attributes: dst_attrs,
                regions: dst_regs,
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );
        assert!(dst.verify_strict().is_ok());

        // Serde JSON round-trip rebuilds all skipped indices automatically.
        let json = serde_json::to_string(&m).expect("serialize module");
        let rt: Module = serde_json::from_str(&json).expect("deserialize module");
        assert!(rt.verify_strict().is_ok());
        assert_eq!(rt.use_count(chain_b_val), m.use_count(chain_b_val));
        assert_eq!(rt.parent_block(fn2_op), Some(root_blk));

        // Verify catches induced parent-block, use-def, and region-refcount index drift.
        let mut bad_parent = rt.clone();
        bad_parent.op_parent_block.remove(sum_op);
        assert!(matches!(
            bad_parent.verify(),
            Err(VerifyError::ParentBlockIndexMismatch { .. })
        ));

        let mut bad_uses = rt.clone();
        bad_uses.ops[sum_op].operands.push(x);
        assert!(matches!(
            bad_uses.verify(),
            Err(VerifyError::UseDefIndexMismatch { .. })
        ));

        let mut bad_reg = rt;
        bad_reg.region_ref_counts.insert(fn_reg, 99);
        assert!(matches!(
            bad_reg.verify(),
            Err(VerifyError::RegionRefCountMismatch {
                expected: 1,
                tracked: 99,
            })
        ));

        // Removing cloned function cleans up its unshared region cleanly.
        m.erase_op(fn2_op);
        assert!(!m.regions.contains_key(cloned_reg));
        assert_eq!(m.audit_orphans(), (0, 0));
        assert!(m.verify_strict().is_ok());
    }

    #[test]
    fn test_verify_strict_unary_reshape_convert_and_fused_composites() {
        let unary_ops = [
            "reshape",
            "convert",
            "exponential",
            "tanh",
            "rsqrt",
            "sqrt",
            "log",
            "sine",
            "cosine",
            "abs",
            "negate",
            "logistic",
        ];
        for op in unary_ops {
            let bad = format!(
                "module @bad_{op} {{\n\
                 \x20\x20func.func @main(%x: tensor<1xf32>) -> tensor<16xf32> {{\n\
                 \x20\x20\x20\x20%0 = \"stablehlo.{op}\"(%x) : (tensor<1xf32>) -> tensor<16xf32>\n\
                 \x20\x20\x20\x20func.return %0 : tensor<16xf32>\n\
                 \x20\x20}}\n\
                 }}\n"
            );
            let m = parse_mlir(&bad).expect("parse bad unary");
            let err = m.verify_strict().expect_err("must reject mismatched unary");
            assert!(
                matches!(err, VerifyError::ShapeOrAttributeMismatch { .. }),
                "{op} expected ShapeOrAttributeMismatch, got {err:?}"
            );
        }

        let bad_composites: &[(&str, &str)] = &[
            (
                "fused_matmul_epilogue_oob_write",
                r#"module @bad_mm {
  func.func @main(%a: tensor<64x1xf32>, %b: tensor<1x64xf32>, %bias: tensor<4096xf32>)
      -> tensor<1xf32> {
    %0 = stablehlo.composite %a, %b, %bias
      {name = "castforge.fused_matmul_epilogue", epilogue = "bias"}
      : (tensor<64x1xf32>, tensor<1x64xf32>, tensor<4096xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}"#,
            ),
            (
                "fused_moe_bad_out",
                r#"module @bad_moe {
  func.func @main(%x: tensor<2x4xf32>, %w0: tensor<4x3xf32>, %w1: tensor<4x3xf32>,
      %g0: tensor<2x3xf32>, %g1: tensor<2x3xf32>) -> tensor<1xf32> {
    %0 = stablehlo.composite %x, %w0, %w1, %g0, %g1 {name = "castforge.fused_moe"}
      : (tensor<2x4xf32>, tensor<4x3xf32>, tensor<4x3xf32>,
         tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}"#,
            ),
            (
                "fused_attention_bad_k",
                r#"module @bad_attn {
  func.func @main(%q: tensor<2x4xf32>, %k: tensor<1x1xf32>, %v: tensor<2x4xf32>)
      -> tensor<2x4xf32> {
    %0 = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", k_transposed = true}
      : (tensor<2x4xf32>, tensor<1x1xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_bad_bias",
                r#"module @bad_qmm {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<4x3xi8>, %b: tensor<5xf32>)
      -> tensor<2x3xf32> {
    %0 = stablehlo.composite %a, %w, %b {name = "castforge.fused_qmatmul"}
      : (tensor<2x4xf32>, tensor<4x3xi8>, tensor<5xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_gated_mlp_odd_wide_n",
                r#"module @bad_mlp {
  func.func @main(%x: tensor<2x4xf32>, %w: tensor<4x3xf32>) -> tensor<2x1xf32> {
    %0 = stablehlo.composite %x, %w {name = "castforge.fused_gated_mlp"}
      : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x1xf32>
    func.return %0 : tensor<2x1xf32>
  }
}"#,
            ),
            (
                "fused_softmax_mismatch",
                r#"module @bad_sm {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x8xf32> {
    %0 = stablehlo.composite %x {name = "castforge.fused_softmax"}
      : (tensor<2x4xf32>) -> tensor<2x8xf32>
    func.return %0 : tensor<2x8xf32>
  }
}"#,
            ),
            (
                "fused_log_softmax_mismatch",
                r#"module @bad_lsm {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.composite %x {name = "castforge.fused_log_softmax"}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    func.return %0 : tensor<2x2xf32>
  }
}"#,
            ),
            (
                "fused_rmsnorm_bad_weight",
                r#"module @bad_rms {
  func.func @main(%x: tensor<2x4xf32>, %w: tensor<2xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %w {name = "castforge.fused_rmsnorm"}
      : (tensor<2x4xf32>, tensor<2xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_residual_rmsnorm_bad_res",
                r#"module @bad_rrms {
  func.func @main(%x: tensor<2x4xf32>, %r: tensor<2x2xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %r {name = "castforge.fused_residual_rmsnorm"}
      : (tensor<2x4xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_layernorm_bad_gamma",
                r#"module @bad_ln {
  func.func @main(%x: tensor<2x4xf32>, %g: tensor<3xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %g {name = "castforge.fused_layernorm"}
      : (tensor<2x4xf32>, tensor<3xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_swiglu_mismatch",
                r#"module @bad_swi {
  func.func @main(%g: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<4xf32> {
    %0 = stablehlo.composite %g, %u {name = "castforge.fused_swiglu"}
      : (tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
            (
                "fused_rope_odd_cols",
                r#"module @bad_rope {
  func.func @main(%x: tensor<2x3xf32>, %c: tensor<2x3xf32>, %s: tensor<2x3xf32>)
      -> tensor<2x3xf32> {
    %0 = stablehlo.composite %x, %c, %s {name = "castforge.fused_rope"}
      : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_gelu_mismatch",
                r#"module @bad_gelu {
  func.func @main(%x: tensor<4xf32>) -> tensor<8xf32> {
    %0 = stablehlo.composite %x {name = "castforge.fused_gelu"}
      : (tensor<4xf32>) -> tensor<8xf32>
    func.return %0 : tensor<8xf32>
  }
}"#,
            ),
            (
                "fused_geglu_mismatch",
                r#"module @bad_geglu {
  func.func @main(%g: tensor<4xf32>, %u: tensor<4xf32>) -> tensor<8xf32> {
    %0 = stablehlo.composite %g, %u {name = "castforge.fused_geglu"}
      : (tensor<4xf32>, tensor<4xf32>) -> tensor<8xf32>
    func.return %0 : tensor<8xf32>
  }
}"#,
            ),
            (
                "fused_add_relu_mismatch",
                r#"module @bad_add_relu {
  func.func @main(%a: tensor<4xf32>, %b: tensor<2xf32>) -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b {name = "castforge.fused_add_relu"}
      : (tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
            (
                "fused_fma_mismatch",
                r#"module @bad_fma {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<2xf32>)
      -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b, %c {name = "castforge.fused_fma"}
      : (tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
            (
                "fused_matmul_epilogue_arity",
                r#"module @bad_mm_arity {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.composite %a, %b {name = "castforge.fused_matmul_epilogue"}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %0 : tensor<2x2xf32>
  }
}"#,
            ),
            (
                "fused_matmul_epilogue_zero_dim",
                r#"module @bad_mm_zero {
  func.func @main(%a: tensor<0x2xf32>, %b: tensor<2x2xf32>, %bias: tensor<2xf32>)
      -> tensor<0x2xf32> {
    %0 = stablehlo.composite %a, %b, %bias {name = "castforge.fused_matmul_epilogue"}
      : (tensor<0x2xf32>, tensor<2x2xf32>, tensor<2xf32>) -> tensor<0x2xf32>
    func.return %0 : tensor<0x2xf32>
  }
}"#,
            ),
        ];

        for (label, src) in bad_composites {
            let m = parse_mlir(src).expect(label);
            let err = m.verify_strict().expect_err(label);
            assert!(
                matches!(err, VerifyError::ShapeOrAttributeMismatch { .. }),
                "{label}: expected ShapeOrAttributeMismatch, got {err:?}"
            );
        }
    }

    #[test]
    fn test_composite_verifier_refactored_shape_helpers() {
        let exact_error_cases: &[(&str, &str, &str, &str)] = &[
            (
                "fused_matmul_epilogue_rank",
                "castforge.fused_matmul_epilogue",
                "requires 2D lhs and rhs tensors, got ranks 1 and 2",
                r#"module @mm_rank {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4x3xf32>, %bias: tensor<3xf32>)
      -> tensor<3xf32> {
    %0 = stablehlo.composite %a, %b, %bias {name = "castforge.fused_matmul_epilogue"}
      : (tensor<4xf32>, tensor<4x3xf32>, tensor<3xf32>) -> tensor<3xf32>
    func.return %0 : tensor<3xf32>
  }
}"#,
            ),
            (
                "fused_matmul_epilogue_packed_k_mismatch",
                "castforge.fused_matmul_epilogue",
                "contracting dim mismatch: lhs k=4 vs rhs k=3",
                r#"module @mm_packed_k {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<5x3xf32>, %bias: tensor<5xf32>)
      -> tensor<2x5xf32> {
    %0 = stablehlo.composite %a, %b, %bias
      {name = "castforge.fused_matmul_epilogue", packed_rhs = true}
      : (tensor<2x4xf32>, tensor<5x3xf32>, tensor<5xf32>) -> tensor<2x5xf32>
    func.return %0 : tensor<2x5xf32>
  }
}"#,
            ),
            (
                "fused_matmul_epilogue_bad_trailing_operand",
                "castforge.fused_matmul_epilogue",
                "epilogue operand 2 length 5 must be 1, 3, or 6",
                r#"module @mm_epilogue_len {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>, %bias: tensor<5xf32>)
      -> tensor<2x3xf32> {
    %0 = stablehlo.composite %a, %b, %bias {name = "castforge.fused_matmul_epilogue"}
      : (tensor<2x4xf32>, tensor<4x3xf32>, tensor<5xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_packed_out_mismatch",
                "castforge.fused_qmatmul",
                "expected output length 6 (2x3), got 4",
                r#"module @qmm_packed_out {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<3x4xi8>) -> tensor<2x2xf32> {
    %0 = stablehlo.composite %a, %w
      {name = "castforge.fused_qmatmul", packed_rhs = true}
      : (tensor<2x4xf32>, tensor<3x4xi8>) -> tensor<2x2xf32>
    func.return %0 : tensor<2x2xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_bad_bias",
                "castforge.fused_qmatmul",
                "bias length 5 must be 1, 3, or 6",
                r#"module @qmm_bias {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<4x3xi8>, %b: tensor<5xf32>)
      -> tensor<2x3xf32> {
    %0 = stablehlo.composite %a, %w, %b {name = "castforge.fused_qmatmul"}
      : (tensor<2x4xf32>, tensor<4x3xi8>, tensor<5xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_empty_epilogue_operand_3",
                "castforge.fused_qmatmul",
                "epilogue operand 3 must be non-empty",
                r#"module @qmm_z_empty {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<4x3xi8>, %b: tensor<3xf32>,
      %z: tensor<0xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.composite %a, %w, %b, %z {name = "castforge.fused_qmatmul"}
      : (tensor<2x4xf32>, tensor<4x3xi8>, tensor<3xf32>, tensor<0xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_rmsnorm_io_mismatch",
                "castforge.fused_rmsnorm",
                "input elements 8 != result elements 4",
                r#"module @rms_io {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.composite %x {name = "castforge.fused_rmsnorm"}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    func.return %0 : tensor<2x2xf32>
  }
}"#,
            ),
            (
                "fused_rmsnorm_bad_weight",
                "castforge.fused_rmsnorm",
                "weight length 2 must match cols 4 or result 8",
                r#"module @rms_w {
  func.func @main(%x: tensor<2x4xf32>, %w: tensor<2xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %w {name = "castforge.fused_rmsnorm"}
      : (tensor<2x4xf32>, tensor<2xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_residual_rmsnorm_bad_residual",
                "castforge.fused_residual_rmsnorm",
                "operand lengths (8, 4) must match result 8",
                r#"module @rrms_res {
  func.func @main(%x: tensor<2x4xf32>, %r: tensor<2x2xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %r {name = "castforge.fused_residual_rmsnorm"}
      : (tensor<2x4xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_residual_rmsnorm_bad_weight",
                "castforge.fused_residual_rmsnorm",
                "weight length 3 must match cols 4 or result 8",
                r#"module @rrms_w {
  func.func @main(%x: tensor<2x4xf32>, %r: tensor<2x4xf32>, %w: tensor<3xf32>)
      -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %r, %w {name = "castforge.fused_residual_rmsnorm"}
      : (tensor<2x4xf32>, tensor<2x4xf32>, tensor<3xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_layernorm_bad_param_2",
                "castforge.fused_layernorm",
                "norm parameter 2 length 5 must match cols 4 or result 8",
                r#"module @ln_beta {
  func.func @main(%x: tensor<2x4xf32>, %g: tensor<4xf32>, %b: tensor<5xf32>)
      -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %g, %b {name = "castforge.fused_layernorm"}
      : (tensor<2x4xf32>, tensor<4xf32>, tensor<5xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_add_max_mismatch",
                "castforge.fused_add_max",
                "operand 2 elements 2 != result elements 4",
                r#"module @add_max_bad {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<2xf32>)
      -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b, %c {name = "castforge.fused_add_max"}
      : (tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
            (
                "fma_empty_result",
                "castforge.fma",
                "tensor must be non-empty",
                r#"module @fma_empty {
  func.func @main(%a: tensor<0xf32>, %b: tensor<0xf32>, %c: tensor<0xf32>)
      -> tensor<0xf32> {
    %0 = stablehlo.composite %a, %b, %c {name = "castforge.fma"}
      : (tensor<0xf32>, tensor<0xf32>, tensor<0xf32>) -> tensor<0xf32>
    func.return %0 : tensor<0xf32>
  }
}"#,
            ),
            (
                "fused_fma_arity",
                "castforge.fused_fma",
                "requires 3 operands, got 2",
                r#"module @fma_arity {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b {name = "castforge.fused_fma"}
      : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
            (
                "fused_add_relu_mismatch",
                "castforge.fused_add_relu",
                "operand 1 elements 2 != result elements 4",
                r#"module @add_relu_bad {
  func.func @main(%a: tensor<4xf32>, %b: tensor<2xf32>) -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b {name = "castforge.fused_add_relu"}
      : (tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
        ];

        for (label, expected_op, expected_detail, src) in exact_error_cases {
            let m = parse_mlir(src).expect(label);
            let err = m.verify_strict().expect_err(label);
            match err {
                VerifyError::ShapeOrAttributeMismatch {
                    op_name, detail, ..
                } => {
                    assert_eq!(op_name, *expected_op, "{label}: op_name mismatch");
                    assert_eq!(detail, *expected_detail, "{label}: detail mismatch");
                }
                other => panic!("{label}: expected ShapeOrAttributeMismatch, got {other:?}"),
            }
        }

        let dynamic_and_valid_cases: &[(&str, &str)] = &[
            (
                "fused_matmul_epilogue_dynamic_early_return",
                r#"module @mm_dyn {
  func.func @main(%a: tensor<?x4xf32>, %b: tensor<4x3xf32>, %bias: tensor<99xf32>)
      -> tensor<?x3xf32> {
    %0 = stablehlo.composite %a, %b, %bias {name = "castforge.fused_matmul_epilogue"}
      : (tensor<?x4xf32>, tensor<4x3xf32>, tensor<99xf32>) -> tensor<?x3xf32>
    func.return %0 : tensor<?x3xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_dynamic_early_return",
                r#"module @qmm_dyn {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<4x?xi8>, %b: tensor<99xf32>,
      %z: tensor<0xf32>) -> tensor<2x?xf32> {
    %0 = stablehlo.composite %a, %w, %b, %z {name = "castforge.fused_qmatmul"}
      : (tensor<2x4xf32>, tensor<4x?xi8>, tensor<99xf32>, tensor<0xf32>) -> tensor<2x?xf32>
    func.return %0 : tensor<2x?xf32>
  }
}"#,
            ),
            (
                "fused_qmatmul_valid_packed",
                r#"module @qmm_ok {
  func.func @main(%a: tensor<2x4xf32>, %w: tensor<3x4xi8>, %b: tensor<3xf32>)
      -> tensor<2x3xf32> {
    %0 = stablehlo.composite %a, %w, %b
      {name = "castforge.fused_qmatmul", packed_rhs = true}
      : (tensor<2x4xf32>, tensor<3x4xi8>, tensor<3xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "fused_rmsnorm_dynamic_early_return",
                r#"module @rms_dyn {
  func.func @main(%x: tensor<?x4xf32>, %w: tensor<99xf32>) -> tensor<?x4xf32> {
    %0 = stablehlo.composite %x, %w {name = "castforge.fused_rmsnorm"}
      : (tensor<?x4xf32>, tensor<99xf32>) -> tensor<?x4xf32>
    func.return %0 : tensor<?x4xf32>
  }
}"#,
            ),
            (
                "fused_residual_rmsnorm_dynamic_residual_early_return",
                r#"module @rrms_dyn {
  func.func @main(%x: tensor<2x4xf32>, %r: tensor<?x4xf32>, %w: tensor<99xf32>)
      -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %r, %w {name = "castforge.fused_residual_rmsnorm"}
      : (tensor<2x4xf32>, tensor<?x4xf32>, tensor<99xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "fused_layernorm_dynamic_early_return",
                r#"module @ln_dyn {
  func.func @main(%x: tensor<2x4xf32>, %g: tensor<99xf32>, %b: tensor<99xf32>)
      -> tensor<?x4xf32> {
    %0 = stablehlo.composite %x, %g, %b {name = "castforge.fused_layernorm"}
      : (tensor<2x4xf32>, tensor<99xf32>, tensor<99xf32>) -> tensor<?x4xf32>
    func.return %0 : tensor<?x4xf32>
  }
}"#,
            ),
            (
                "fused_fma_dynamic_result_early_return",
                r#"module @fma_dyn {
  func.func @main(%a: tensor<4xf32>, %b: tensor<2xf32>, %c: tensor<8xf32>)
      -> tensor<?xf32> {
    %0 = stablehlo.composite %a, %b, %c {name = "castforge.fused_fma"}
      : (tensor<4xf32>, tensor<2xf32>, tensor<8xf32>) -> tensor<?xf32>
    func.return %0 : tensor<?xf32>
  }
}"#,
            ),
            (
                "fused_add_relu_dynamic_operand_ok",
                r#"module @add_relu_dyn {
  func.func @main(%a: tensor<4xf32>, %b: tensor<?xf32>, %c: tensor<4xf32>)
      -> tensor<4xf32> {
    %0 = stablehlo.composite %a, %b, %c {name = "castforge.fused_add_relu"}
      : (tensor<4xf32>, tensor<?xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %0 : tensor<4xf32>
  }
}"#,
            ),
        ];

        for (label, src) in dynamic_and_valid_cases {
            let m = parse_mlir(src).expect(label);
            m.verify_strict()
                .unwrap_or_else(|e| panic!("{label}: expected Ok(()), got {e:?}"));
        }
    }

    #[test]
    fn test_verify_indices_parent_block_drift_deleted_and_stale() {
        let src = concat!(
            "module @parent_drift {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %y = stablehlo.tanh %x : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let base = parse_mlir(src).expect("parse parent_drift");
        let fn_id = base.functions()[0];
        let fn_reg = base.ops[fn_id].regions[0];
        let blk_id = base.regions[fn_reg].blocks[0];
        let tanh_op = base.blocks[blk_id].ops[0];
        let root_blk = base.body_block();

        // 1. Deleted op lingering in op_parent_block reports "<deleted>".
        let mut deleted_drift = base.clone();
        let dead_op = deleted_drift.insert_operation_before(
            blk_id,
            tanh_op,
            OpDesc {
                operands: smallvec::smallvec![deleted_drift.blocks[blk_id].arguments[0]],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        deleted_drift.remove_op(blk_id, dead_op);
        assert!(!deleted_drift.ops.contains_key(dead_op));
        deleted_drift.op_parent_block.insert(dead_op, blk_id);
        assert!(matches!(
            deleted_drift.verify(),
            Err(VerifyError::ParentBlockIndexMismatch { ref op_name }) if op_name == "<deleted>"
        ));

        // 2. Stale (non-existent) block entry in op_parent_block reports the op's name.
        let mut stale_blk_drift = base.clone();
        let temp_blk = stale_blk_drift.create_block(None);
        stale_blk_drift.blocks.remove(temp_blk);
        stale_blk_drift.blocks[blk_id]
            .ops
            .retain(|&id| id != tanh_op);
        stale_blk_drift.op_parent_block.insert(tanh_op, temp_blk);
        assert!(matches!(
            stale_blk_drift.verify(),
            Err(VerifyError::ParentBlockIndexMismatch { ref op_name })
                if op_name == "stablehlo.tanh"
        ));

        // 3. Mismatched valid block entry (op unlinked from blk_id, pointing at root_blk).
        let mut wrong_blk_drift = base.clone();
        wrong_blk_drift.blocks[blk_id]
            .ops
            .retain(|&id| id != tanh_op);
        wrong_blk_drift.op_parent_block.insert(tanh_op, root_blk);
        assert!(matches!(
            wrong_blk_drift.verify(),
            Err(VerifyError::ParentBlockIndexMismatch { ref op_name })
                if op_name == "stablehlo.tanh"
        ));

        // 4. Op in block.ops whose op_parent_block points elsewhere.
        let mut forward_drift = base;
        forward_drift.op_parent_block.insert(tanh_op, root_blk);
        assert!(matches!(
            forward_drift.verify(),
            Err(VerifyError::ParentBlockIndexMismatch { ref op_name })
                if op_name == "stablehlo.tanh"
        ));
    }

    #[test]
    fn test_verify_strict_use_before_def_and_non_dominating_use() {
        // 1. UseBeforeDef within a single block.
        let flat_src = concat!(
            "module @ubd {\n",
            "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<2xf32>\n",
            "    %b = stablehlo.negate %a : tensor<2xf32>\n",
            "    func.return %b : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut ubd = parse_mlir(flat_src).expect("parse ubd");
        let fn_id = ubd.functions()[0];
        let blk = ubd.regions[ubd.ops[fn_id].regions[0]].blocks[0];
        ubd.blocks[blk].ops.swap(0, 1);
        assert!(matches!(
            ubd.verify_strict(),
            Err(VerifyError::UseBeforeDef { ref op_name, .. }) if op_name == "stablehlo.negate"
        ));

        // 2. Multi-block region: entry block dominates later blocks, non-entry sibling defs
        //    report NonDominatingUse, while forward uses inside the same sibling block report
        //    UseBeforeDef.
        let cfg_src = concat!(
            "module @cfg_dom {\n",
            "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %entry = stablehlo.tanh %x : tensor<2xf32>\n",
            "    \"cf.br\"(%entry) : (tensor<2xf32>) -> ()\n",
            "  ^bb1(%a: tensor<2xf32>):\n",
            "    %s1 = stablehlo.negate %a : tensor<2xf32>\n",
            "    \"cf.br\"(%s1) : (tensor<2xf32>) -> ()\n",
            "  ^bb2(%b: tensor<2xf32>):\n",
            "    %s2 = stablehlo.abs %b : tensor<2xf32>\n",
            "    %sum = stablehlo.add %entry, %s2 : tensor<2xf32>\n",
            "    func.return %sum : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let cfg_ok = parse_mlir(cfg_src).expect("parse cfg_dom");
        assert!(cfg_ok.verify_strict().is_ok());

        let fn_id = cfg_ok.functions()[0];
        let fn_reg = cfg_ok.ops[fn_id].regions[0];
        let bb1 = cfg_ok.regions[fn_reg].blocks[1];
        let bb2 = cfg_ok.regions[fn_reg].blocks[2];
        let bb1_arg = cfg_ok.blocks[bb1].arguments[0];
        let s1_val = cfg_ok.ops[cfg_ok.blocks[bb1].ops[0]].results[0];
        let sum_op = cfg_ok.blocks[bb2].ops[1];

        // Using %s1 (op result from ^bb1) in ^bb2 -> NonDominatingUse.
        let mut non_dom_res = cfg_ok.clone();
        non_dom_res.set_operand(sum_op, 0, s1_val);
        assert!(matches!(
            non_dom_res.verify_strict(),
            Err(VerifyError::NonDominatingUse { ref op_name, .. }) if op_name == "stablehlo.add"
        ));

        // Using %a (block arg from ^bb1) in ^bb2 -> NonDominatingUse.
        let mut non_dom_arg = cfg_ok.clone();
        non_dom_arg.set_operand(sum_op, 0, bb1_arg);
        assert!(matches!(
            non_dom_arg.verify_strict(),
            Err(VerifyError::NonDominatingUse { ref op_name, .. }) if op_name == "stablehlo.add"
        ));

        // Swapping ops inside ^bb2 triggers UseBeforeDef (not NonDominatingUse).
        let mut sib_ubd = cfg_ok;
        sib_ubd.blocks[bb2].ops.swap(0, 1);
        assert!(matches!(
            sib_ubd.verify_strict(),
            Err(VerifyError::UseBeforeDef { ref op_name, .. }) if op_name == "stablehlo.add"
        ));
    }

    #[test]
    fn test_verify_strict_isolated_and_non_isolated_nested_regions() {
        let mut m = Module::new(Some("nested_scopes".to_string()));
        let f32_4 = Type::Tensor(TensorType::new(vec![Dim::Static(4)], DType::F32));

        let fn_blk = m.create_block(None);
        let arg_x = m.add_block_argument(fn_blk, Some("x".into()), f32_4.clone());
        let fn_reg = m.create_region(vec![fn_blk]);

        let outer_op = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("outer".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "tanh"))
            },
        );
        let outer_val = m.ops[outer_op].results[0];

        // 1. Isolated-from-above op (`stablehlo.reduce`): inner region uses its own block args,
        //    and outer values remain visible after it exits.
        let red_blk = m.create_block(None);
        let red_lhs = m.add_block_argument(red_blk, Some("lhs".into()), f32_4.clone());
        let red_rhs = m.add_block_argument(red_blk, Some("rhs".into()), f32_4.clone());
        let red_reg = m.create_region(vec![red_blk]);
        let red_add = m.add_operation(
            red_blk,
            OpDesc {
                operands: smallvec::smallvec![red_lhs, red_rhs],
                result_types: vec![(Some("acc".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "add"))
            },
        );
        let red_acc = m.ops[red_add].results[0];
        m.add_operation(
            red_blk,
            OpDesc {
                operands: smallvec::smallvec![red_acc],
                ..OpDesc::new(OpName::new("stablehlo", "return"))
            },
        );
        let reduce_op = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![outer_val],
                result_types: vec![(Some("reduced".into()), f32_4.clone())],
                regions: vec![red_reg],
                ..OpDesc::new(OpName::new("stablehlo", "reduce"))
            },
        );
        let reduced_val = m.ops[reduce_op].results[0];

        // 2. Non-isolated op (`scf.if`) with two sibling regions (`then` and `else`):
        //    both regions can read `outer_val` and `reduced_val`.
        let then_blk = m.create_block(None);
        let then_reg = m.create_region(vec![then_blk]);
        let then_op = m.add_operation(
            then_blk,
            OpDesc {
                operands: smallvec::smallvec![outer_val],
                result_types: vec![(Some("then_v".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "negate"))
            },
        );
        let then_val = m.ops[then_op].results[0];
        m.add_operation(
            then_blk,
            OpDesc {
                operands: smallvec::smallvec![then_val],
                ..OpDesc::new(OpName::new("scf", "yield"))
            },
        );

        let else_blk = m.create_block(None);
        let else_reg = m.create_region(vec![else_blk]);
        let else_op = m.add_operation(
            else_blk,
            OpDesc {
                operands: smallvec::smallvec![reduced_val],
                result_types: vec![(Some("else_v".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        let else_val = m.ops[else_op].results[0];
        m.add_operation(
            else_blk,
            OpDesc {
                operands: smallvec::smallvec![else_val],
                ..OpDesc::new(OpName::new("scf", "yield"))
            },
        );

        let if_op = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("if_res".into()), f32_4.clone())],
                regions: vec![then_reg, else_reg],
                ..OpDesc::new(OpName::new("scf", "if"))
            },
        );
        let if_res = m.ops[if_op].results[0];

        // Post-region op uses both `outer_val` (still visible) and `if_res`.
        let after_op = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![outer_val, if_res],
                result_types: vec![(Some("final".into()), f32_4)],
                ..OpDesc::new(OpName::new("stablehlo", "add"))
            },
        );
        let final_val = m.ops[after_op].results[0];
        m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![final_val],
                ..OpDesc::new(OpName::new("func", "return"))
            },
        );

        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("main".to_string()),
        );
        let root_blk = m.body_block();
        m.add_operation(
            root_blk,
            OpDesc {
                attributes: fn_attrs,
                regions: vec![fn_reg],
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );

        // Baseline valid module with isolated + non-isolated regions passes.
        assert!(m.verify_strict().is_ok());

        // Isolated boundary rejects capturing outer_val inside stablehlo.reduce.
        let mut bad_isolated = m.clone();
        bad_isolated.set_operand(red_add, 0, outer_val);
        assert!(matches!(
            bad_isolated.verify_strict(),
            Err(VerifyError::UseBeforeDef { ref op_name, .. }) if op_name == "stablehlo.add"
        ));

        // Non-isolated child region (`then`) does not leak defs into sibling region (`else`).
        let mut leak_to_sibling_reg = m.clone();
        leak_to_sibling_reg.set_operand(else_op, 0, then_val);
        assert!(matches!(
            leak_to_sibling_reg.verify_strict(),
            Err(VerifyError::UseBeforeDef { ref op_name, .. }) if op_name == "stablehlo.abs"
        ));

        // Non-isolated child region (`then`) does not leak defs into subsequent parent block ops.
        let mut leak_to_parent = m;
        leak_to_parent.set_operand(after_op, 0, then_val);
        assert!(matches!(
            leak_to_parent.verify_strict(),
            Err(VerifyError::UseBeforeDef { ref op_name, .. }) if op_name == "stablehlo.add"
        ));
    }

    #[test]
    fn test_users_of_inline_hashed_dedup_and_stale_filtering() {
        let ir = r#"
module @users_of_test {
  func.func @f(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %sq = stablehlo.multiply %x, %x : tensor<4xf32>
    %sum = stablehlo.add %sq, %y : tensor<4xf32>
    func.return %sum : tensor<4xf32>
  }
}
"#;
        let mut m = parse_mlir(ir).expect("parse users_of test IR");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let x = m.blocks[blk].arguments[0];
        let sq_op = m.blocks[blk].ops[0];
        let sum_op = m.blocks[blk].ops[1];
        let ret_op = m.blocks[blk].ops[2];
        let sq_val = m.ops[sq_op].results[0];
        let f32_4 = m.values[x].ty.clone();

        // Duplicate operand in a single op is deduplicated in Inline mode.
        assert_eq!(m.use_count(x), 2);
        assert_eq!(m.users_of(x).as_slice(), &[sq_op]);

        // Promote sq_val to UseList::Hashed (>8 unique users).
        let mut expected_users = std::collections::HashSet::from([sum_op]);
        let mut fanout_ops = Vec::new();
        for i in 0..10 {
            let op_id = m.insert_operation_before(
                blk,
                ret_op,
                OpDesc {
                    operands: smallvec::smallvec![sq_val, sq_val],
                    result_types: vec![(Some(format!("fan_{i}")), f32_4.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "multiply"))
                },
            );
            expected_users.insert(op_id);
            fanout_ops.push(op_id);
        }
        let hashed_users = m.users_of(sq_val);
        assert_eq!(hashed_users.len(), expected_users.len());
        let hashed_set: std::collections::HashSet<OpId> = hashed_users.into_iter().collect();
        assert_eq!(hashed_set, expected_users);

        // Removing an op directly from module.ops leaves a stale OpId in value_uses;
        // users_of must filter it out for both Hashed and Inline entries.
        let stale_hashed = fanout_ops[0];
        m.ops.remove(stale_hashed);
        expected_users.remove(&stale_hashed);
        let filtered_hashed: std::collections::HashSet<OpId> =
            m.users_of(sq_val).into_iter().collect();
        assert_eq!(filtered_hashed, expected_users);

        m.ops.remove(sq_op);
        assert!(m.users_of(x).is_empty());
    }

    #[test]
    fn test_block_position_index_uses_and_barriers() {
        let ir = r#"
module @block_pos_test {
  func.func @f(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %a = stablehlo.tanh %x : tensor<4x4xf32>
    %b = stablehlo.multiply %a, %a : tensor<4x4xf32>
    %d = stablehlo.dot_general %b, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %c = stablehlo.add %d, %a : tensor<4x4xf32>
    func.return %c : tensor<4x4xf32>
  }
}
"#;
        let m = parse_mlir(ir).expect("parse block_pos test IR");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let ops = m.block_ops(blk);
        let op_a = ops[0];
        let op_b = ops[1];
        let op_c = ops[3];
        let val_a = m.ops[op_a].results[0];
        let val_b = m.ops[op_b].results[0];
        let val_c = m.ops[op_c].results[0];

        let idx = BlockPositionIndex::build(&m, &ops, |op| op.is_op("stablehlo", "dot_general"));
        assert_eq!(idx.len(), 5);
        assert!(!idx.is_empty());

        // %a is used twice by %b (counts as 1 op) and once by %c -> 2 non-return users.
        assert_eq!(idx.non_return_use_count(val_a), 2);
        assert_eq!(idx.last_non_return_use(val_a), Some((3, op_c)));
        // %b is used by %d (index 2).
        assert_eq!(idx.non_return_use_count(val_b), 1);
        assert_eq!(idx.last_non_return_use(val_b), Some((2, ops[2])));
        // %c is only used by func.return -> 0 non-return users.
        assert_eq!(idx.non_return_use_count(val_c), 0);
        assert_eq!(idx.last_non_return_use(val_c), None);

        // Barrier (%d at index 2) lies strictly between %a (0) and %c (3), not between 0 and 2.
        assert_eq!(idx.barriers_between(0, 3), 1);
        assert!(idx.has_barrier_between(0, 3));
        assert_eq!(idx.barriers_between(0, 2), 0);
        assert!(!idx.has_barrier_between(0, 2));
        assert_eq!(idx.barriers_between(2, 4), 0);
        assert_eq!(idx.barriers_between(3, 3), 0);
        assert_eq!(idx.barriers_between(0, 99), 1);
    }

    #[test]
    fn test_block_rewriter_batch_insert_before_after_and_erase() {
        let ir = r#"
module @rewriter_test {
  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.tanh %x : tensor<4xf32>
    %dead = stablehlo.abs %x : tensor<4xf32>
    %b = stablehlo.negate %a : tensor<4xf32>
    func.return %b : tensor<4xf32>
  }
}
"#;
        let mut m = parse_mlir(ir).expect("parse rewriter test IR");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let ops = m.block_ops(blk);
        let (op_a, op_dead, op_b, op_ret) = (ops[0], ops[1], ops[2], ops[3]);
        let val_x = m.blocks[blk].arguments[0];
        let val_a = m.ops[op_a].results[0];
        let ty = m.values[val_x].ty.clone();

        // No-op apply leaves block unchanged.
        let noop = BlockRewriter::new(&m, blk);
        assert_eq!(noop.block(), blk);
        assert_eq!(noop.initial_position(op_a), Some(0));
        assert_eq!(noop.initial_position(op_b), Some(2));
        noop.apply(&mut m);
        assert_eq!(m.block_ops(blk), ops);

        // Batch before/after insertions + immediate erase.
        let mut rw = BlockRewriter::new(&m, blk);
        let pre1 = rw.create_and_insert_before(
            &mut m,
            op_a,
            OpDesc {
                operands: SmallVec::from_slice(&[val_x]),
                result_types: vec![(Some("pre1".to_string()), ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "floor"))
            },
        );
        let pre1_val = m.ops[pre1].results[0];
        let pre2 = rw.create_and_insert_before(
            &mut m,
            op_a,
            OpDesc {
                operands: SmallVec::from_slice(&[pre1_val]),
                result_types: vec![(Some("pre2".to_string()), ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "ceil"))
            },
        );
        let pre2_val = m.ops[pre2].results[0];
        m.set_operand(op_a, 0, pre2_val);

        let post = rw.create_and_insert_after(
            &mut m,
            op_a,
            OpDesc {
                operands: SmallVec::from_slice(&[val_a]),
                result_types: vec![(Some("post".to_string()), ty)],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        let post_val = m.ops[post].results[0];
        assert!(rw.contains_op(post));
        assert!(!rw.contains_initial(post));

        let replaced = m.replace_all_uses_if(val_a, post_val, |u| {
            rw.initial_position(u).is_some_and(|p| p > 0)
        });
        assert_eq!(replaced, 1);

        rw.erase_op(&mut m, op_dead);
        assert!(!rw.contains_op(op_dead));
        assert!(!m.ops.contains_key(op_dead));

        rw.apply(&mut m);

        assert_eq!(m.block_ops(blk), vec![pre1, pre2, op_a, post, op_b, op_ret]);
        assert_eq!(m.ops[op_b].operands[0], post_val);
        assert_eq!(m.parent_block(pre1), Some(blk));
        assert_eq!(m.parent_block(post), Some(blk));
        assert_eq!(m.parent_block(op_dead), None);
        m.verify().expect("rewritten module must verify");
    }

    #[test]
    fn test_block_rewriter_nested_anchor_on_inserted_op() {
        let src = concat!(
            "module @nested_rw {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<4xf32>\n",
            "    func.return %a : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let op_a = m.blocks[blk].ops[0];
        let op_ret = m.blocks[blk].ops[1];
        let arg_x = m.blocks[blk].arguments[0];
        let ty = m.values[arg_x].ty.clone();

        let mut rw = BlockRewriter::new(&m, blk);
        let mid1 = rw.create_and_insert_after(
            &mut m,
            op_a,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(Some("mid1".to_string()), ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        let mid_pre = rw.create_and_insert_before(
            &mut m,
            mid1,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(Some("mid_pre".to_string()), ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "negate"))
            },
        );
        let mid_post = rw.create_and_insert_after(
            &mut m,
            mid1,
            OpDesc {
                operands: SmallVec::from_slice(&[arg_x]),
                result_types: vec![(Some("mid_post".to_string()), ty)],
                ..OpDesc::new(OpName::new("stablehlo", "sqrt"))
            },
        );
        rw.apply(&mut m);
        assert_eq!(
            m.block_ops(blk),
            vec![op_a, mid_pre, mid1, mid_post, op_ret]
        );
        m.verify().expect("nested rewrite module must verify");
    }

    #[test]
    fn test_block_rewriter_move_after_before_repeated_and_erase() {
        let src = concat!(
            "module @move_rw {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<4xf32>\n",
            "    %b = stablehlo.abs %x : tensor<4xf32>\n",
            "    %c = stablehlo.negate %x : tensor<4xf32>\n",
            "    %d = stablehlo.sqrt %x : tensor<4xf32>\n",
            "    func.return %d : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let ops = m.block_ops(blk);
        let (op_a, op_b, op_c, op_d, op_ret) = (ops[0], ops[1], ops[2], ops[3], ops[4]);

        // Move op_a after op_b, then move op_a again after op_c; move op_b after op_c (LIFO ->
        // op_b immediately after op_c, before op_a); move op_d before op_c; then erase op_b.
        let mut rw = BlockRewriter::new(&m, blk);
        rw.move_after(op_a, op_b);
        rw.move_after(op_a, op_c);
        rw.move_after(op_b, op_c);
        rw.move_before(op_d, op_c);
        rw.erase_op(&mut m, op_b);
        rw.apply(&mut m);

        assert_eq!(m.block_ops(blk), vec![op_d, op_c, op_a, op_ret]);
        assert!(!m.ops.contains_key(op_b));
        m.verify().expect("moved module must verify");

        // Verify LIFO ordering when two ops are moved after the same anchor.
        let mut rw2 = BlockRewriter::new(&m, blk);
        rw2.move_after(op_d, op_c);
        rw2.move_after(op_a, op_c);
        rw2.apply(&mut m);
        assert_eq!(m.block_ops(blk), vec![op_c, op_a, op_d, op_ret]);
        m.verify().expect("lifo move_after module must verify");

        // Verify temporary move cycles broken by a superseding move succeed cleanly.
        let mut rw3 = BlockRewriter::new(&m, blk);
        rw3.move_after(op_a, op_d);
        rw3.move_after(op_d, op_a);
        rw3.move_after(op_a, op_c);
        rw3.apply(&mut m);
        assert_eq!(m.block_ops(blk), vec![op_c, op_a, op_d, op_ret]);
        m.verify().expect("broken move cycle module must verify");
    }

    #[test]
    fn test_block_rewriter_cross_block_move_after_is_lifo() {
        let mut m = Module::new(Some("cross_block_lifo".into()));
        let f32_4 = Type::Tensor(TensorType::new(vec![Dim::Static(4)], DType::F32));
        let fn_blk = m.create_block(None);
        let arg_x = m.add_block_argument(fn_blk, Some("x".into()), f32_4.clone());
        let fn_reg = m.create_region(vec![fn_blk]);
        let root = m.body_block();
        m.add_operation(
            root,
            OpDesc {
                attributes: [("sym_name".into(), Attribute::String("f".into()))]
                    .into_iter()
                    .collect(),
                regions: vec![fn_reg],
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );
        let t1 = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("t1".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            },
        );
        let t2 = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("t2".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "negate"))
            },
        );
        let inner_blk = m.create_block(None);
        let inner_reg = m.create_region(vec![inner_blk]);
        let anchor = m.add_operation(
            inner_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("u".into()), f32_4.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "tanh"))
            },
        );
        let u_val = m.ops[anchor].results[0];
        let yld = m.add_operation(
            inner_blk,
            OpDesc {
                operands: smallvec::smallvec![u_val],
                ..OpDesc::new(OpName::new("scf", "yield"))
            },
        );
        let if_op = m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![arg_x],
                result_types: vec![(Some("r".into()), f32_4)],
                regions: vec![inner_reg],
                ..OpDesc::new(OpName::new("scf", "if"))
            },
        );
        let r_val = m.ops[if_op].results[0];
        m.add_operation(
            fn_blk,
            OpDesc {
                operands: smallvec::smallvec![r_val],
                ..OpDesc::new(OpName::new("func", "return"))
            },
        );

        let mut rw = BlockRewriter::new(&m, inner_blk);
        m.retain_block_ops(fn_blk, |id| id != t2);
        rw.move_after(t2, anchor);
        m.retain_block_ops(fn_blk, |id| id != t1);
        rw.move_after(t1, anchor);
        rw.apply(&mut m);

        // LIFO order: most recently moved cross-block op (t1) sits closest to anchor.
        assert_eq!(m.block_ops(inner_blk), vec![anchor, t1, t2, yld]);
        assert_eq!(m.parent_block(t1), Some(inner_blk));
        assert_eq!(m.parent_block(t2), Some(inner_blk));
        m.verify_strict()
            .expect("cross-block LIFO move_after must verify_strict");
    }

    #[test]
    #[should_panic(expected = "cyclic or unreachable move dependencies")]
    fn test_block_rewriter_rejects_move_cycle() {
        let src = concat!(
            "module @move_cycle {\n",
            "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<4xf32>\n",
            "    %b = stablehlo.abs %x : tensor<4xf32>\n",
            "    func.return %b : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut m = parse_mlir(src).expect("parse");
        let fn_id = m.functions()[0];
        let blk = m.regions[m.ops[fn_id].regions[0]].blocks[0];
        let ops = m.block_ops(blk);
        let (op_a, op_b) = (ops[0], ops[1]);

        let mut rw = BlockRewriter::new(&m, blk);
        rw.move_after(op_a, op_b);
        rw.move_after(op_b, op_a);
        rw.apply(&mut m);
    }

    #[test]
    fn test_dtype_storage_byte_width_all_variants() {
        let cases: &[(DType, usize)] = &[
            (DType::I1, 1),
            (DType::I4, 1),
            (DType::U4, 1),
            (DType::I8, 1),
            (DType::U8, 1),
            (DType::F8E4M3FN, 1),
            (DType::F8E5M2, 1),
            (
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.5".to_string(),
                    zero_point: 0,
                },
                1,
            ),
            (
                DType::QuantUniform {
                    storage_type: Box::new(DType::I16),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.5".to_string(),
                    zero_point: 0,
                },
                1,
            ),
            (DType::I16, 2),
            (DType::U16, 2),
            (DType::F16, 2),
            (DType::BF16, 2),
            (DType::I32, 4),
            (DType::U32, 4),
            (DType::F32, 4),
            (DType::I64, 8),
            (DType::U64, 8),
            (DType::F64, 8),
            (DType::Index, 8),
        ];

        for (dtype, expected) in cases {
            assert_eq!(
                dtype.storage_byte_width(),
                *expected,
                "unexpected storage_byte_width for {dtype}"
            );
        }

        // Verify const evaluation works for non-heap variants.
        const F32_BYTES: usize = DType::F32.storage_byte_width();
        const F8_BYTES: usize = DType::F8E4M3FN.storage_byte_width();
        assert_eq!(F32_BYTES, 4);
        assert_eq!(F8_BYTES, 1);
    }

    #[test]
    fn test_verify_strict_broadcast_in_dim_reduce_and_reverse() {
        // Valid broadcast_in_dim (1 -> 1024 and 4 -> 4)
        let ok_bcast = parse_mlir(
            r#"
module @ok_bcast {
  func.func @main(%x: tensor<1x4xf32>) -> tensor<1024x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0, 1]
      : (tensor<1x4xf32>) -> tensor<1024x4xf32>
    func.return %y : tensor<1024x4xf32>
  }
}
"#,
        )
        .expect("parse ok_bcast");
        assert!(ok_bcast.verify_strict().is_ok());

        // Invalid broadcast_in_dim: static mismatch 2 -> 1024
        let bad_bcast_dim = parse_mlir(
            r#"
module @bad_bcast_dim {
  func.func @main(%x: tensor<2xf32>) -> tensor<1024xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<2xf32>) -> tensor<1024xf32>
    func.return %y : tensor<1024xf32>
  }
}
"#,
        )
        .expect("parse bad_bcast_dim");
        assert!(matches!(
            bad_bcast_dim.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.broadcast_in_dim"
        ));

        // Invalid broadcast_in_dim: duplicate axis
        let bad_bcast_dup = parse_mlir(
            r#"
module @bad_bcast_dup {
  func.func @main(%x: tensor<1x1xf32>) -> tensor<4x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0, 0] : (tensor<1x1xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#,
        )
        .expect("parse bad_bcast_dup");
        assert!(matches!(
            bad_bcast_dup.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.broadcast_in_dim"
        ));

        // Invalid broadcast_in_dim: out-of-bounds axis
        let bad_bcast_oob = parse_mlir(
            r#"
module @bad_bcast_oob {
  func.func @main(%x: tensor<4xf32>) -> tensor<4x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [2] : (tensor<4xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#,
        )
        .expect("parse bad_bcast_oob");
        assert!(matches!(
            bad_bcast_oob.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.broadcast_in_dim"
        ));

        // Valid reduce
        let ok_red = parse_mlir(
            r#"
module @ok_red {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %y = stablehlo.reduce %x, %z {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#,
        )
        .expect("parse ok_red");
        assert!(ok_red.verify_strict().is_ok());

        // Invalid reduce: mismatched output shape
        let bad_red_shape = parse_mlir(
            r#"
module @bad_red_shape {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<8xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %y = stablehlo.reduce %x, %z {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<8xf32>
    func.return %y : tensor<8xf32>
  }
}
"#,
        )
        .expect("parse bad_red_shape");
        assert!(matches!(
            bad_red_shape.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.reduce"
        ));

        // Invalid reduce: duplicate reduction axis
        let bad_red_dup = parse_mlir(
            r#"
module @bad_red_dup {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<f32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %y = stablehlo.reduce %x, %z {dimensions = [0, 0], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<f32>
    func.return %y : tensor<f32>
  }
}
"#,
        )
        .expect("parse bad_red_dup");
        assert!(matches!(
            bad_red_dup.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.reduce"
        ));

        // Valid reverse
        let ok_rev = parse_mlir(
            r#"
module @ok_rev {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = "stablehlo.reverse"(%x) {dimensions = array<i64: 1>}
      : (tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#,
        )
        .expect("parse ok_rev");
        assert!(ok_rev.verify_strict().is_ok());

        // Invalid reverse: mismatched output shape
        let bad_rev_shape = parse_mlir(
            r#"
module @bad_rev_shape {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<4x4xf32> {
    %y = "stablehlo.reverse"(%x) {dimensions = array<i64: 0>}
      : (tensor<2x4xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#,
        )
        .expect("parse bad_rev_shape");
        assert!(matches!(
            bad_rev_shape.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.reverse"
        ));

        // Invalid reverse: out-of-bounds axis
        let bad_rev_axis = parse_mlir(
            r#"
module @bad_rev_axis {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = "stablehlo.reverse"(%x) {dimensions = array<i64: 2>}
      : (tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#,
        )
        .expect("parse bad_rev_axis");
        assert!(matches!(
            bad_rev_axis.verify_strict(),
            Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
                if op_name == "stablehlo.reverse"
        ));
    }

    #[test]
    fn test_insert_operation_at_tail_hints_and_bounded_reindex() {
        let mut m = Module::new(Some("tail_hint_test".to_string()));
        let blk = m.body_block();
        let arg = m.add_block_argument(
            blk,
            Some("x".to_string()),
            Type::Tensor(TensorType::new(vec![Dim::Static(4)], DType::F32)),
        );
        let ty = m.values[arg].ty.clone();

        // Populate 100 ops plus a trailing return op.
        let mut cur = arg;
        for _ in 0..100 {
            let id = m.add_operation(
                blk,
                OpDesc {
                    operands: SmallVec::from_slice(&[cur]),
                    result_types: vec![(None, ty.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "negate"))
                },
            );
            cur = m.ops[id].results[0];
        }
        let ret_id = m.add_operation(
            blk,
            OpDesc {
                operands: SmallVec::from_slice(&[cur]),
                ..OpDesc::new(OpName::new("func", "return"))
            },
        );

        // 1. Repeated near-tail inserts before ret_id (tail_len == 1 <= 32):
        //    ret_id's position hint must stay exact on every insert with zero drift.
        for _ in 0..64 {
            let ins = m.insert_operation_before(
                blk,
                ret_id,
                OpDesc {
                    operands: SmallVec::from_slice(&[cur]),
                    result_types: vec![(None, ty.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "abs"))
                },
            );
            cur = m.ops[ins].results[0];
            let expected_pos = m.blocks[blk].ops.len() - 1;
            let delta = m.block_shift_hint.get(blk).copied().unwrap_or(0);
            let hint = m.op_block_pos.get(ret_id).copied().unwrap_or(-1);
            assert_eq!((hint + delta) as usize, expected_pos);
            assert_eq!(m.locate_op_in_block(blk, ret_id), Some(expected_pos));
        }

        // 2. Repeated mid-right inserts (clamped >= half, tail_len > 32):
        //    must trigger bounded reindexing so drift never exceeds 16.
        let anchor_idx = (m.blocks[blk].ops.len() * 3) / 5;
        let anchor_id = m.blocks[blk].ops[anchor_idx];
        for _ in 0..40 {
            m.insert_operation_before(
                blk,
                anchor_id,
                OpDesc {
                    operands: SmallVec::from_slice(&[arg]),
                    result_types: vec![(None, ty.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "abs"))
                },
            );
            let drift = m.block_tail_drift.get(blk).copied().unwrap_or(0);
            assert!(drift <= 16, "tail drift {drift} exceeded bound 16");
        }
        let actual_ret_pos = m.blocks[blk]
            .ops
            .iter()
            .position(|&id| id == ret_id)
            .expect("ret_id in block");
        assert_eq!(m.locate_op_in_block(blk, ret_id), Some(actual_ret_pos));
    }

    #[test]
    fn test_move_op_to_reindexing_bounds() {
        let mut m = Module::new(Some("move_reindex".to_string()));
        let blk = m.create_block(None);
        let arg = m.add_block_argument(
            blk,
            Some("x".to_string()),
            Type::Tensor(TensorType::new(vec![Dim::Static(4)], DType::F32)),
        );
        let ty = m.values[arg].ty.clone();

        for _ in 0..100 {
            m.add_operation(
                blk,
                OpDesc {
                    operands: SmallVec::from_slice(&[arg]),
                    result_types: vec![(None, ty.clone())],
                    ..OpDesc::new(OpName::new("stablehlo", "negate"))
                },
            );
        }

        // 1. Repeated left-half moves (clamped < half) must bound shift_hint <= 16.
        for _ in 0..40 {
            let unlinked = m.create_operation_unlinked(OpDesc {
                operands: SmallVec::from_slice(&[arg]),
                result_types: vec![(None, ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            });
            m.move_op_to(blk, unlinked, 2);
            let delta = m.block_shift_hint.get(blk).copied().unwrap_or(0);
            assert!(
                delta.unsigned_abs() <= 16,
                "shift hint {delta} exceeded bound 16"
            );
        }

        // 2. Repeated mid-right moves (clamped >= half, tail_len > 32) must bound drift <= 16.
        for _ in 0..40 {
            let unlinked = m.create_operation_unlinked(OpDesc {
                operands: SmallVec::from_slice(&[arg]),
                result_types: vec![(None, ty.clone())],
                ..OpDesc::new(OpName::new("stablehlo", "abs"))
            });
            let mid_right = (m.blocks[blk].ops.len() * 3) / 5;
            m.move_op_to(blk, unlinked, mid_right);
            let drift = m.block_tail_drift.get(blk).copied().unwrap_or(0);
            assert!(drift <= 16, "tail drift {drift} exceeded bound 16");
        }

        for (idx, &op_id) in m.blocks[blk].ops.iter().enumerate() {
            assert_eq!(m.locate_op_in_block(blk, op_id), Some(idx));
        }
    }

    #[test]
    #[should_panic]
    fn test_insert_operation_at_panics_on_invalid_block_id() {
        let mut m = Module::new(Some("invalid_blk_insert".to_string()));
        let missing_blk = m.create_block(None);
        m.blocks.remove(missing_blk);
        m.insert_operation_at(missing_blk, 0, OpDesc::new(OpName::new("stablehlo", "abs")));
    }

    #[test]
    fn test_move_op_to_invalid_block_id_is_noop() {
        let mut m = Module::new(Some("invalid_blk_move".to_string()));
        let valid_blk = m.create_block(None);
        let kept_op = m.add_operation(valid_blk, OpDesc::new(OpName::new("stablehlo", "abs")));
        let unlinked_op = m.create_operation_unlinked(OpDesc::new(OpName::new("stablehlo", "abs")));
        let missing_blk = m.create_block(None);
        m.blocks.remove(missing_blk);

        m.move_op_to(missing_blk, unlinked_op, 0);

        assert_eq!(m.parent_block(unlinked_op), None);
        assert_eq!(m.blocks[valid_blk].ops, vec![kept_op]);
    }
}
