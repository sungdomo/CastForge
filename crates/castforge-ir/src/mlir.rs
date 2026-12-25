//! Core MLIR-compatible SSA Compute Graph arena, type system, attributes, operations, blocks,
//! regions, and [`Module`] representation (`castforge::ir::mlir`).

use crate::TensorStore;
use anyhow::Result;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use slotmap::{SlotMap, new_key_type};
use smallvec::SmallVec;
use std::fmt;

/// Element data types supported in tensor and scalar types.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    I1,
    I4,
    I8,
    I16,
    I32,
    I64,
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
            DType::I4 => 4,
            DType::I8 | DType::U8 | DType::F8E4M3FN | DType::F8E5M2 => 8,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 16,
            DType::I32 | DType::U32 | DType::F32 => 32,
            DType::I64 | DType::U64 | DType::F64 | DType::Index => 64,
            DType::QuantUniform { storage_type, .. } => storage_type.bit_width(),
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
                "!quant.uniform<{}:{},{}:{}>",
                storage_type, expressed_type, scale, zero_point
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
        let elem_bytes = match &self.dtype {
            DType::I1 | DType::I4 | DType::I8 | DType::U8 | DType::F8E4M3FN | DType::F8E5M2 => 1,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::Index => 8,
            DType::QuantUniform { .. } => 1,
        };
        elems.checked_mul(elem_bytes)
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
        raw_literal: String,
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
                let cleaned: String = s
                    .chars()
                    .map(|c| if c == '[' || c == ']' { ' ' } else { c })
                    .collect();
                let mut first: Option<f64> = None;
                for tok in cleaned.split(',') {
                    let tok = tok.trim();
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

impl std::error::Error for VerifyError {}

static MAX_TENSOR_ELEMENTS_LIMIT: std::sync::atomic::AtomicI64 =
    std::sync::atomic::AtomicI64::new(TensorType::MAX_TENSOR_ELEMENTS);

new_key_type! {
    pub struct OpId;
    pub struct ValueId;
    pub struct BlockId;
    pub struct RegionId;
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

/// Top-level CastForge Dual-Plane IR Module (SSA Compute Graph + Weight TensorStore).
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub(crate) op_parent_block: std::collections::HashMap<OpId, BlockId>,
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
            op_parent_block: std::collections::HashMap::new(),
        };
        let entry_block = module.create_block(None);
        let root_region = module.create_region(vec![entry_block]);
        module.root_region = root_region;
        module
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

    #[allow(clippy::too_many_arguments)]
    fn alloc_operation(
        &mut self,
        name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        result_types: Vec<(Option<String>, Type)>,
        attributes: IndexMap<String, Attribute>,
        regions: Vec<RegionId>,
        custom_syntax: bool,
        location: Location,
    ) -> OpId {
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
        op_id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_operation(
        &mut self,
        block: BlockId,
        name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        result_types: Vec<(Option<String>, Type)>,
        attributes: IndexMap<String, Attribute>,
        regions: Vec<RegionId>,
        custom_syntax: bool,
        location: Location,
    ) -> OpId {
        let op_id = self.alloc_operation(
            name,
            operands,
            result_types,
            attributes,
            regions,
            custom_syntax,
            location,
        );
        self.blocks[block].ops.push(op_id);
        self.op_parent_block.insert(op_id, block);
        op_id
    }

    /// Allocates an operation and inserts it into `block` immediately before `before_op`.
    ///
    /// If `before_op` is not present in `block`, the operation is appended to the end of `block`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_operation_before(
        &mut self,
        block: BlockId,
        before_op: OpId,
        name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        result_types: Vec<(Option<String>, Type)>,
        attributes: IndexMap<String, Attribute>,
        regions: Vec<RegionId>,
        custom_syntax: bool,
        location: Location,
    ) -> OpId {
        let op_id = self.alloc_operation(
            name,
            operands,
            result_types,
            attributes,
            regions,
            custom_syntax,
            location,
        );
        let block_ops = &mut self.blocks[block].ops;
        if let Some(pos) = block_ops.iter().position(|&id| id == before_op) {
            block_ops.insert(pos, op_id);
        } else {
            block_ops.push(op_id);
        }
        self.op_parent_block.insert(op_id, block);
        op_id
    }

    /// Allocates an operation and inserts it into `block` immediately after `after_op`.
    ///
    /// If `after_op` is not present in `block`, the operation is appended to the end of `block`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_operation_after(
        &mut self,
        block: BlockId,
        after_op: OpId,
        name: OpName,
        operands: SmallVec<[ValueId; 4]>,
        result_types: Vec<(Option<String>, Type)>,
        attributes: IndexMap<String, Attribute>,
        regions: Vec<RegionId>,
        custom_syntax: bool,
        location: Location,
    ) -> OpId {
        let op_id = self.alloc_operation(
            name,
            operands,
            result_types,
            attributes,
            regions,
            custom_syntax,
            location,
        );
        let block_ops = &mut self.blocks[block].ops;
        if let Some(pos) = block_ops.iter().position(|&id| id == after_op) {
            block_ops.insert(pos + 1, op_id);
        } else {
            block_ops.push(op_id);
        }
        self.op_parent_block.insert(op_id, block);
        op_id
    }

    /// Builds an $O(N)$ reverse use-list map (`ValueId -> [OpId]`) across all live operations in
    /// the module.
    pub fn build_use_map(&self) -> std::collections::HashMap<ValueId, SmallVec<[OpId; 4]>> {
        let mut uses: std::collections::HashMap<ValueId, SmallVec<[OpId; 4]>> =
            std::collections::HashMap::with_capacity(self.values.len());
        for (_, region) in &self.regions {
            for &block_id in &region.blocks {
                let Some(block) = self.blocks.get(block_id) else {
                    continue;
                };
                for &op_id in &block.ops {
                    if let Some(op) = self.ops.get(op_id) {
                        for &operand in &op.operands {
                            let list = uses.entry(operand).or_default();
                            if !list.contains(&op_id) {
                                list.push(op_id);
                            }
                        }
                    }
                }
            }
        }
        uses
    }

    /// Rewrites all operand uses in a single $O(N)$ pass according to `rewrites` (following
    /// chains transitively with cycle protection).
    pub fn batch_replace_uses(
        &mut self,
        rewrites: &std::collections::HashMap<ValueId, ValueId>,
    ) -> usize {
        if rewrites.is_empty() {
            return 0;
        }
        let mut count = 0usize;
        for (_, op) in &mut self.ops {
            for operand in &mut op.operands {
                let orig = *operand;
                let mut cur = orig;
                for _ in 0..rewrites.len().min(64) {
                    match rewrites.get(&cur) {
                        Some(&next) if next != cur => cur = next,
                        _ => break,
                    }
                }
                if cur != orig {
                    *operand = cur;
                    count += 1;
                }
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

    /// Replace all uses of `from` with `to` across all operations in the module.
    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) -> usize {
        if from == to {
            return 0;
        }
        let mut count = 0;
        for (_, op) in &mut self.ops {
            for operand in &mut op.operands {
                if *operand == from {
                    *operand = to;
                    count += 1;
                }
            }
        }
        count
    }

    /// Count how many operation operands reference `val`.
    pub fn use_count(&self, val: ValueId) -> usize {
        let mut count = 0;
        for (_, region) in &self.regions {
            for &block_id in &region.blocks {
                for &op_id in &self.blocks[block_id].ops {
                    if let Some(op) = self.ops.get(op_id) {
                        count += op.operands.iter().filter(|&&v| v == val).count();
                    }
                }
            }
        }
        count
    }

    /// Computes a reference-count map (`ValueId -> use_count`) across all active operations
    /// in the module in a single $O(N)$ pass.
    pub fn compute_use_counts(&self) -> std::collections::HashMap<ValueId, usize> {
        let mut counts = std::collections::HashMap::with_capacity(self.values.len());
        for (_, region) in &self.regions {
            for &block_id in &region.blocks {
                for &op_id in &self.blocks[block_id].ops {
                    if let Some(op) = self.ops.get(op_id) {
                        for &operand in &op.operands {
                            *counts.entry(operand).or_insert(0) += 1;
                        }
                    }
                }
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

    /// Returns the owning [`BlockId`] of `op_id` if it belongs to a block in this module.
    pub fn parent_block(&self, op_id: OpId) -> Option<BlockId> {
        if let Some(&bid) = self.op_parent_block.get(&op_id)
            && self.blocks.get(bid).is_some_and(|b| b.ops.contains(&op_id))
        {
            return Some(bid);
        }
        for (bid, blk) in &self.blocks {
            if blk.ops.contains(&op_id) {
                return Some(bid);
            }
        }
        None
    }

    /// Removes `op_id` from its actual owning block (if any) and deletes it and owned
    /// results/regions from the module arenas.
    pub fn erase_op(&mut self, op_id: OpId) -> bool {
        if !self.ops.contains_key(op_id) {
            return false;
        }
        if let Some(owner_blk) = self.parent_block(op_id)
            && let Some(blk) = self.blocks.get_mut(owner_blk)
        {
            blk.ops.retain(|&id| id != op_id);
        }
        self.remove_op_unlinked(op_id);
        true
    }

    /// Removes `op_id` from `block` (or its actual owning block if `block` does not contain it)
    /// and deletes it (and any nested regions) from the arena.
    pub fn remove_op(&mut self, block: BlockId, op_id: OpId) {
        let mut removed_from_block = false;
        if let Some(blk) = self.blocks.get_mut(block) {
            let before = blk.ops.len();
            blk.ops.retain(|&id| id != op_id);
            removed_from_block = blk.ops.len() != before;
        }
        if !removed_from_block
            && let Some(owner_blk) = self.parent_block(op_id)
            && let Some(blk) = self.blocks.get_mut(owner_blk)
        {
            blk.ops.retain(|&id| id != op_id);
        }
        self.remove_op_unlinked(op_id);
    }

    /// Removes `op_id` (and its owned results and unshared nested regions) from the module arenas
    /// assuming it has already been unlinked from its parent block.
    pub fn remove_op_unlinked(&mut self, op_id: OpId) {
        self.op_parent_block.remove(&op_id);
        if let Some(op) = self.ops.remove(op_id) {
            for res in op.results {
                if self.values.get(res).is_some_and(
                    |v| matches!(v.def, ValueDef::OpResult { op: owner, .. } if owner == op_id),
                ) {
                    self.values.remove(res);
                }
            }
            for reg_id in op.regions {
                if !self
                    .ops
                    .values()
                    .any(|other| other.regions.contains(&reg_id))
                {
                    self.remove_region(reg_id);
                }
            }
        }
    }

    /// Removes `region_id` (and all blocks, block arguments, and operations inside it) from the
    /// module arenas.
    pub fn remove_region(&mut self, region_id: RegionId) {
        if let Some(region) = self.regions.remove(region_id) {
            for blk_id in region.blocks {
                if let Some(blk) = self.blocks.remove(blk_id) {
                    for arg in blk.arguments {
                        self.values.remove(arg);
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
                        op.name.clone(),
                        mapped_operands,
                        res_specs,
                        op.attributes.clone(),
                        child_regs,
                        op.custom_syntax,
                        op.location.clone(),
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
                        op.name,
                        mapped_operands,
                        res_specs,
                        op.attributes,
                        child_regs,
                        op.custom_syntax,
                        op.location,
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
    /// resolve).
    pub fn verify(&self) -> Result<(), VerifyError> {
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
        if let Err(err) = self.verify() {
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
        let outer_scope = std::collections::HashSet::new();
        let mut errors = Vec::new();
        self.verify_region_strict(
            self.root_region,
            &outer_scope,
            &defined_funcs,
            None,
            &mut errors,
        );
        errors
    }

    fn verify_region_strict(
        &self,
        region_id: RegionId,
        outer_scope: &std::collections::HashSet<ValueId>,
        defined_funcs: &std::collections::HashMap<&str, usize>,
        current_func: Option<&str>,
        errors: &mut Vec<VerifyError>,
    ) {
        let Some(region) = self.regions.get(region_id) else {
            errors.push(VerifyError::DanglingBlock);
            return;
        };
        let mut entry_scope = outer_scope.clone();
        let mut prior_sibling_defs = std::collections::HashSet::new();
        for (blk_idx, &block_id) in region.blocks.iter().enumerate() {
            let Some(block) = self.blocks.get(block_id) else {
                errors.push(VerifyError::DanglingBlock);
                continue;
            };
            let mut blk_scope = if blk_idx == 0 {
                outer_scope.clone()
            } else {
                entry_scope.clone()
            };
            for &arg_id in &block.arguments {
                blk_scope.insert(arg_id);
                if blk_idx == 0 {
                    entry_scope.insert(arg_id);
                } else {
                    prior_sibling_defs.insert(arg_id);
                }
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
                    if !blk_scope.contains(&operand) {
                        if prior_sibling_defs.contains(&operand) {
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
                        | "abs" | "negate" | "logistic" | "transpose" | "reshape"
                        | "broadcast_in_dim" | "convert" | "slice" | "uniform_dequantize" => {
                            Some(1)
                        }
                        "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum"
                        | "power" | "dot_general" | "convolution" | "compare" | "gather" => Some(2),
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
                    blk_scope.insert(res_id);
                    if blk_idx == 0 {
                        entry_scope.insert(res_id);
                    } else {
                        prior_sibling_defs.insert(res_id);
                    }
                }
                let child_outer = if op.is_isolated_from_above() {
                    std::collections::HashSet::new()
                } else {
                    blk_scope.clone()
                };
                let child_func = if op.is_op("func", "func") {
                    op.attributes
                        .get("sym_name")
                        .and_then(|a| a.as_str())
                        .or(current_func)
                } else {
                    current_func
                };
                for &child_reg in &op.regions {
                    self.verify_region_strict(
                        child_reg,
                        &child_outer,
                        defined_funcs,
                        child_func,
                        errors,
                    );
                }
            }
        }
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

        let is_im2col = op.is_op("castforge", "im2col")
            || (op.is_op("stablehlo", "composite")
                && op.attributes.get("name").and_then(|a| a.as_str()) == Some("castforge.im2col"));
        if is_im2col {
            let op_name = "castforge.im2col";
            let (&src_id, &res_id) = match (op.operands.first(), op.results.first()) {
                (Some(s), Some(r)) => (s, r),
                _ => {
                    return Err(shape_err(
                        op_name,
                        "requires >= 1 operand and 1 result".into(),
                    ));
                }
            };
            let (Some(src_ty), Some(res_ty)) = (
                self.values[src_id].ty.as_tensor(),
                self.values[res_id].ty.as_tensor(),
            ) else {
                return Ok(());
            };
            let (Some(in_dims), Some(res_elems)) = (
                static_dims(src_ty),
                res_ty.num_elements().and_then(|n| usize::try_from(n).ok()),
            ) else {
                return Ok(());
            };
            let get_int = |key: &str, default: usize, min: i64| -> Result<usize, VerifyError> {
                match op.attributes.get(key) {
                    None => Ok(default),
                    Some(Attribute::Int(v)) if *v >= min => usize::try_from(*v)
                        .map_err(|_| shape_err(op_name, format!("{key}={v} out of range"))),
                    Some(other) => Err(shape_err(
                        op_name,
                        format!("invalid {key} attribute `{other}` (must be >= {min})"),
                    )),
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
                .ok_or_else(|| shape_err(op_name, "output extent overflow".into()))?;
            if out_extent != res_elems {
                return Err(shape_err(
                    op_name,
                    format!("computed output extent {out_extent} != result length {res_elems}"),
                ));
            }
            return Ok(());
        }

        if op.name.dialect != "stablehlo" {
            return Ok(());
        }

        match op.name.name.as_str() {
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
                let (&src_id, &res_id) = match (op.operands.first(), op.results.first()) {
                    (Some(s), Some(r)) => (s, r),
                    _ => return Err(shape_err(op_name, "requires 1 operand and 1 result".into())),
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
                let (&src_id, &res_id) = match (op.operands.first(), op.results.first()) {
                    (Some(s), Some(r)) => (s, r),
                    _ => return Err(shape_err(op_name, "requires 1 operand and 1 result".into())),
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
                let (&src_id, &res_id) = match (op.operands.first(), op.results.first()) {
                    (Some(s), Some(r)) => (s, r),
                    _ => return Err(shape_err(op_name, "requires 1 operand and 1 result".into())),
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
                if op.operands.len() != 2 {
                    return Err(shape_err(op_name, "requires 2 operands".into()));
                }
                if let Some(tbl_ty) = self.values[op.operands[0]].ty.as_tensor()
                    && let Some(slice_sizes) = op
                        .attributes
                        .get("slice_sizes")
                        .and_then(|a| a.as_int_slice())
                {
                    if slice_sizes.len() != tbl_ty.rank() {
                        return Err(shape_err(
                            op_name,
                            format!(
                                "slice_sizes len {} != operand rank {}",
                                slice_sizes.len(),
                                tbl_ty.rank()
                            ),
                        ));
                    }
                    for (ax, &sz) in slice_sizes.iter().enumerate() {
                        if sz < 0 {
                            return Err(shape_err(op_name, format!("slice_sizes[{ax}]={sz} < 0")));
                        }
                        if let Dim::Static(d) = tbl_ty.shape[ax]
                            && sz > d
                        {
                            return Err(shape_err(
                                op_name,
                                format!("slice_sizes[{ax}]={sz} exceeds operand dim {d}"),
                            ));
                        }
                    }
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
            OpName::new("stablehlo", "abs"),
            SmallVec::from_slice(&[arg_x]),
            vec![(None, ty.clone())],
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
        );
        assert_eq!(m.blocks[blk_id].ops, vec![op1, before_id, op2, ret_op]);
        assert!(!m.ops[before_id].custom_syntax);
        assert_eq!(m.op_parent_block.get(&before_id), Some(&blk_id));
        assert_eq!(m.parent_block(before_id), Some(blk_id));
        assert_eq!(m.ops[before_id].results.len(), 1);

        // 2. insert_operation_after splices immediately after anchor and propagates custom_syntax
        let after_id = m.insert_operation_after(
            blk_id,
            op1,
            OpName::new("stablehlo", "exponential"),
            SmallVec::from_slice(&[arg_x]),
            vec![(None, ty.clone())],
            IndexMap::new(),
            Vec::new(),
            true,
            Location::Unknown,
        );
        assert_eq!(
            m.blocks[blk_id].ops,
            vec![op1, after_id, before_id, op2, ret_op]
        );
        assert!(m.ops[after_id].custom_syntax);
        assert_eq!(m.op_parent_block.get(&after_id), Some(&blk_id));
        assert_eq!(m.parent_block(after_id), Some(blk_id));

        // 3. Missing anchor falls back to appending to the end of the block for both methods
        let missing_anchor = fn_id; // belongs to root block, not blk_id
        let fallback_before = m.insert_operation_before(
            blk_id,
            missing_anchor,
            OpName::new("stablehlo", "sine"),
            SmallVec::from_slice(&[arg_x]),
            vec![(None, ty.clone())],
            IndexMap::new(),
            Vec::new(),
            true,
            Location::Unknown,
        );
        let fallback_after = m.insert_operation_after(
            blk_id,
            missing_anchor,
            OpName::new("stablehlo", "cosine"),
            SmallVec::from_slice(&[arg_x]),
            vec![(None, ty)],
            IndexMap::new(),
            Vec::new(),
            false,
            Location::Unknown,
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
        assert_eq!(m.op_parent_block.get(&fallback_before), Some(&blk_id));
        assert_eq!(m.op_parent_block.get(&fallback_after), Some(&blk_id));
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
}
