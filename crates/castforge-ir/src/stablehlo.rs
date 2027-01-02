//! Strongly-typed `stablehlo` and `func` dialect views and shape verifiers
//! (`castforge::ir::stablehlo`).

use crate::{Attribute, Dim, Module, OpId, Operation, Type, ValueId};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Dimension numbers for `stablehlo.dot_general`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DotDimensionNumbers {
    pub lhs_batching_dimensions: Vec<i64>,
    pub rhs_batching_dimensions: Vec<i64>,
    pub lhs_contracting_dimensions: Vec<i64>,
    pub rhs_contracting_dimensions: Vec<i64>,
}

/// Strongly-typed view of `stablehlo` operations for ergonomic pattern matching in passes.
#[derive(Debug, Clone, PartialEq)]
pub enum StableHloOp {
    Constant {
        value: Attribute,
        result: ValueId,
    },
    Iota {
        iota_dimension: i64,
        result: ValueId,
    },
    Add {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Subtract {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Multiply {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Divide {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Maximum {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Minimum {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Exp {
        operand: ValueId,
        result: ValueId,
    },
    Tanh {
        operand: ValueId,
        result: ValueId,
    },
    Rsqrt {
        operand: ValueId,
        result: ValueId,
    },
    Sqrt {
        operand: ValueId,
        result: ValueId,
    },
    Log {
        operand: ValueId,
        result: ValueId,
    },
    Sine {
        operand: ValueId,
        result: ValueId,
    },
    Cosine {
        operand: ValueId,
        result: ValueId,
    },
    Abs {
        operand: ValueId,
        result: ValueId,
    },
    Negate {
        operand: ValueId,
        result: ValueId,
    },
    Logistic {
        operand: ValueId,
        result: ValueId,
    },
    RoundNearestEven {
        operand: ValueId,
        result: ValueId,
    },
    Floor {
        operand: ValueId,
        result: ValueId,
    },
    Ceil {
        operand: ValueId,
        result: ValueId,
    },
    Not {
        operand: ValueId,
        result: ValueId,
    },
    And {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Or {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Xor {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Power {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Clamp {
        min: ValueId,
        operand: ValueId,
        max: ValueId,
        result: ValueId,
    },
    Pad {
        operand: ValueId,
        padding_value: ValueId,
        edge_padding_low: Vec<i64>,
        edge_padding_high: Vec<i64>,
        interior_padding: Vec<i64>,
        result: ValueId,
    },
    Gather {
        operand: ValueId,
        start_indices: ValueId,
        offset_dims: Vec<i64>,
        collapsed_slice_dims: Vec<i64>,
        operand_batching_dims: Vec<i64>,
        start_indices_batching_dims: Vec<i64>,
        start_index_map: Vec<i64>,
        index_vector_dim: Option<i64>,
        slice_sizes: Vec<i64>,
        result: ValueId,
    },
    Scatter {
        operand: ValueId,
        scatter_indices: ValueId,
        updates: ValueId,
        result: ValueId,
    },
    DynamicSlice {
        operand: ValueId,
        start_indices: Vec<ValueId>,
        slice_sizes: Vec<i64>,
        result: ValueId,
    },
    DynamicUpdateSlice {
        operand: ValueId,
        update: ValueId,
        start_indices: Vec<ValueId>,
        result: ValueId,
    },
    While {
        operands: Vec<ValueId>,
        results: Vec<ValueId>,
    },
    Case {
        index: ValueId,
        results: Vec<ValueId>,
    },
    Convert {
        operand: ValueId,
        result: ValueId,
    },
    UniformDequantize {
        operand: ValueId,
        result: ValueId,
    },
    Reshape {
        operand: ValueId,
        result: ValueId,
    },
    Transpose {
        operand: ValueId,
        permutation: Vec<i64>,
        result: ValueId,
    },
    BroadcastInDim {
        operand: ValueId,
        broadcast_dimensions: Vec<i64>,
        result: ValueId,
    },
    Slice {
        operand: ValueId,
        start_indices: Vec<i64>,
        limit_indices: Vec<i64>,
        strides: Vec<i64>,
        result: ValueId,
    },
    Concatenate {
        inputs: Vec<ValueId>,
        dimension: i64,
        result: ValueId,
    },
    Compare {
        lhs: ValueId,
        rhs: ValueId,
        direction: String,
        result: ValueId,
    },
    Select {
        pred: ValueId,
        on_true: ValueId,
        on_false: ValueId,
        result: ValueId,
    },
    DotGeneral {
        lhs: ValueId,
        rhs: ValueId,
        dimension_numbers: DotDimensionNumbers,
        result: ValueId,
    },
    Convolution {
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    },
    Reduce {
        inputs: Vec<ValueId>,
        init_values: Vec<ValueId>,
        dimensions: Vec<i64>,
        reducer_op: Option<String>,
        results: Vec<ValueId>,
    },
    ReduceWindow {
        inputs: Vec<ValueId>,
        init_values: Vec<ValueId>,
        window_dimensions: Vec<i64>,
        window_strides: Vec<i64>,
        base_dilations: Vec<i64>,
        window_dilations: Vec<i64>,
        padding: Vec<i64>,
        reducer_op: Option<String>,
        results: Vec<ValueId>,
    },
    Composite {
        name: String,
        decomposition: String,
        inputs: Vec<ValueId>,
        results: Vec<ValueId>,
    },
    CustomCall {
        call_target_name: String,
        inputs: Vec<ValueId>,
        results: Vec<ValueId>,
    },
    Return {
        operands: Vec<ValueId>,
    },
    Other {
        op_name: String,
    },
}

impl StableHloOp {
    /// Attempt to classify a generic `Operation` into a strongly-typed `StableHloOp`.
    pub fn from_op(op: &Operation) -> Option<Self> {
        if op.name.dialect != "stablehlo" {
            return None;
        }
        let first_res = op.results.first().copied();
        match op.name.name.as_str() {
            "constant" => Some(StableHloOp::Constant {
                value: op.attributes.get("value")?.clone(),
                result: first_res?,
            }),
            "iota" => {
                let dim = match op.attributes.get("iota_dimension") {
                    Some(Attribute::Int(d)) => *d,
                    _ => 0,
                };
                Some(StableHloOp::Iota {
                    iota_dimension: dim,
                    result: first_res?,
                })
            }
            "add" => Some(StableHloOp::Add {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "subtract" => Some(StableHloOp::Subtract {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "multiply" => Some(StableHloOp::Multiply {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "divide" => Some(StableHloOp::Divide {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "maximum" => Some(StableHloOp::Maximum {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "minimum" => Some(StableHloOp::Minimum {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "exponential" => Some(StableHloOp::Exp {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "tanh" => Some(StableHloOp::Tanh {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "rsqrt" => Some(StableHloOp::Rsqrt {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "sqrt" => Some(StableHloOp::Sqrt {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "log" => Some(StableHloOp::Log {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "sine" => Some(StableHloOp::Sine {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "cosine" => Some(StableHloOp::Cosine {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "abs" => Some(StableHloOp::Abs {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "negate" => Some(StableHloOp::Negate {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "logistic" => Some(StableHloOp::Logistic {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "round_nearest_even" => Some(StableHloOp::RoundNearestEven {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "floor" => Some(StableHloOp::Floor {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "ceil" => Some(StableHloOp::Ceil {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "not" => Some(StableHloOp::Not {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "and" => Some(StableHloOp::And {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "or" => Some(StableHloOp::Or {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "xor" => Some(StableHloOp::Xor {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "power" => Some(StableHloOp::Power {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "clamp" => Some(StableHloOp::Clamp {
                min: *op.operands.first()?,
                operand: *op.operands.get(1)?,
                max: *op.operands.get(2)?,
                result: first_res?,
            }),
            "pad" => {
                let edge_padding_low = op
                    .attributes
                    .get("edge_padding_low")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let edge_padding_high = op
                    .attributes
                    .get("edge_padding_high")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let interior_padding = op
                    .attributes
                    .get("interior_padding")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                Some(StableHloOp::Pad {
                    operand: *op.operands.first()?,
                    padding_value: *op.operands.get(1)?,
                    edge_padding_low,
                    edge_padding_high,
                    interior_padding,
                    result: first_res?,
                })
            }
            "gather" => {
                let get_ints = |key: &str| {
                    op.attributes
                        .get(key)
                        .and_then(|a| a.as_int_slice())
                        .map(|s| s.to_vec())
                        .unwrap_or_default()
                };
                let index_vector_dim = match op.attributes.get("index_vector_dim") {
                    Some(Attribute::Int(v)) => Some(*v),
                    _ => None,
                };
                Some(StableHloOp::Gather {
                    operand: *op.operands.first()?,
                    start_indices: *op.operands.get(1)?,
                    offset_dims: get_ints("offset_dims"),
                    collapsed_slice_dims: get_ints("collapsed_slice_dims"),
                    operand_batching_dims: get_ints("operand_batching_dims"),
                    start_indices_batching_dims: get_ints("start_indices_batching_dims"),
                    start_index_map: get_ints("start_index_map"),
                    index_vector_dim,
                    slice_sizes: get_ints("slice_sizes"),
                    result: first_res?,
                })
            }
            "scatter" => Some(StableHloOp::Scatter {
                operand: *op.operands.first()?,
                scatter_indices: *op.operands.get(1)?,
                updates: *op.operands.get(2)?,
                result: first_res?,
            }),
            "dynamic_slice" => {
                let slice_sizes = op
                    .attributes
                    .get("slice_sizes")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                Some(StableHloOp::DynamicSlice {
                    operand: *op.operands.first()?,
                    start_indices: op.operands.iter().skip(1).copied().collect(),
                    slice_sizes,
                    result: first_res?,
                })
            }
            "dynamic_update_slice" => Some(StableHloOp::DynamicUpdateSlice {
                operand: *op.operands.first()?,
                update: *op.operands.get(1)?,
                start_indices: op.operands.iter().skip(2).copied().collect(),
                result: first_res?,
            }),
            "while" => Some(StableHloOp::While {
                operands: op.operands.to_vec(),
                results: op.results.to_vec(),
            }),
            "case" => Some(StableHloOp::Case {
                index: *op.operands.first()?,
                results: op.results.to_vec(),
            }),
            "convert" => Some(StableHloOp::Convert {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "uniform_dequantize" => Some(StableHloOp::UniformDequantize {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "reshape" => Some(StableHloOp::Reshape {
                operand: *op.operands.first()?,
                result: first_res?,
            }),
            "transpose" => {
                let perm = op
                    .attributes
                    .get("permutation")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                Some(StableHloOp::Transpose {
                    operand: *op.operands.first()?,
                    permutation: perm,
                    result: first_res?,
                })
            }
            "broadcast_in_dim" => {
                let dims = op
                    .attributes
                    .get("broadcast_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                Some(StableHloOp::BroadcastInDim {
                    operand: *op.operands.first()?,
                    broadcast_dimensions: dims,
                    result: first_res?,
                })
            }
            "slice" => {
                let start_indices = op
                    .attributes
                    .get("start_indices")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let limit_indices = op
                    .attributes
                    .get("limit_indices")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let strides = op
                    .attributes
                    .get("strides")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![1; start_indices.len()]);
                Some(StableHloOp::Slice {
                    operand: *op.operands.first()?,
                    start_indices,
                    limit_indices,
                    strides,
                    result: first_res?,
                })
            }
            "concatenate" => {
                let dimension = match op
                    .attributes
                    .get("dimension")
                    .or_else(|| op.attributes.get("iota_dimension"))
                {
                    Some(Attribute::Int(d)) => *d,
                    _ => 0,
                };
                Some(StableHloOp::Concatenate {
                    inputs: op.operands.to_vec(),
                    dimension,
                    result: first_res?,
                })
            }
            "compare" => {
                let direction = op
                    .attributes
                    .get("comparison_direction")
                    .and_then(|a| a.as_str())
                    .unwrap_or("EQ")
                    .to_string();
                Some(StableHloOp::Compare {
                    lhs: *op.operands.first()?,
                    rhs: *op.operands.get(1)?,
                    direction,
                    result: first_res?,
                })
            }
            "select" => Some(StableHloOp::Select {
                pred: *op.operands.first()?,
                on_true: *op.operands.get(1)?,
                on_false: *op.operands.get(2)?,
                result: first_res?,
            }),
            "dot_general" => {
                let lhs_batching_dimensions = op
                    .attributes
                    .get("lhs_batching_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let rhs_batching_dimensions = op
                    .attributes
                    .get("rhs_batching_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let lhs_contracting_dimensions = op
                    .attributes
                    .get("lhs_contracting_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![1]);
                let rhs_contracting_dimensions = op
                    .attributes
                    .get("rhs_contracting_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![0]);

                Some(StableHloOp::DotGeneral {
                    lhs: *op.operands.first()?,
                    rhs: *op.operands.get(1)?,
                    dimension_numbers: DotDimensionNumbers {
                        lhs_batching_dimensions,
                        rhs_batching_dimensions,
                        lhs_contracting_dimensions,
                        rhs_contracting_dimensions,
                    },
                    result: first_res?,
                })
            }
            "convolution" => Some(StableHloOp::Convolution {
                lhs: *op.operands.first()?,
                rhs: *op.operands.get(1)?,
                result: first_res?,
            }),
            "reduce" => {
                let half = op.operands.len() / 2;
                let inputs = op.operands[..half].to_vec();
                let init_values = op.operands[half..].to_vec();
                let dimensions = op
                    .attributes
                    .get("dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let reducer_op = op
                    .attributes
                    .get("reducer")
                    .and_then(|a| a.as_str())
                    .map(|s| s.to_string());
                Some(StableHloOp::Reduce {
                    inputs,
                    init_values,
                    dimensions,
                    reducer_op,
                    results: op.results.to_vec(),
                })
            }
            "reduce_window" => {
                let half = op.operands.len() / 2;
                let inputs = op.operands[..half].to_vec();
                let init_values = op.operands[half..].to_vec();
                let window_dimensions = op
                    .attributes
                    .get("window_dimensions")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                let rank = window_dimensions.len();
                let window_strides = op
                    .attributes
                    .get("window_strides")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![1; rank]);
                let base_dilations = op
                    .attributes
                    .get("base_dilations")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![1; rank]);
                let window_dilations = op
                    .attributes
                    .get("window_dilations")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![1; rank]);
                let padding = op
                    .attributes
                    .get("padding")
                    .and_then(|a| a.as_int_slice())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![0; rank * 2]);
                let reducer_op = op
                    .attributes
                    .get("reducer")
                    .and_then(|a| a.as_str())
                    .map(|s| s.to_string());
                Some(StableHloOp::ReduceWindow {
                    inputs,
                    init_values,
                    window_dimensions,
                    window_strides,
                    base_dilations,
                    window_dilations,
                    padding,
                    reducer_op,
                    results: op.results.to_vec(),
                })
            }
            "composite" => Some(StableHloOp::Composite {
                name: op
                    .attributes
                    .get("name")
                    .and_then(|a| a.as_str())
                    .unwrap_or("composite")
                    .to_string(),
                decomposition: op
                    .attributes
                    .get("decomposition")
                    .and_then(|a| a.as_str())
                    .unwrap_or("")
                    .to_string(),
                inputs: op.operands.to_vec(),
                results: op.results.to_vec(),
            }),
            "custom_call" => Some(StableHloOp::CustomCall {
                call_target_name: op
                    .attributes
                    .get("call_target_name")
                    .and_then(|a| a.as_str())
                    .unwrap_or("")
                    .to_string(),
                inputs: op.operands.to_vec(),
                results: op.results.to_vec(),
            }),
            "return" => Some(StableHloOp::Return {
                operands: op.operands.to_vec(),
            }),
            other => Some(StableHloOp::Other {
                op_name: other.to_string(),
            }),
        }
    }
}

/// Structured StableHLO shape verification error carrying operation and source context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeVerifyError {
    pub op_name: String,
    pub func_name: Option<String>,
    pub ssa_result: Option<String>,
    pub location: crate::Location,
    pub message: String,
}

impl std::fmt::Display for ShapeVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ctx = crate::VerifyContext {
            func_name: self.func_name.clone(),
            ssa_result: self.ssa_result.clone(),
            location: self.location.clone(),
        };
        write!(f, "{}{}", ctx.format_prefix(), self.message)
    }
}

impl std::error::Error for ShapeVerifyError {}

/// Formats one or more [`ShapeVerifyError`] diagnostics into a single display message.
pub fn format_shape_verify_errors(errors: &[ShapeVerifyError]) -> String {
    if errors.len() == 1 {
        return errors[0].to_string();
    }
    let mut out = format!("{} StableHLO shape verification errors:", errors.len());
    for (i, err) in errors.iter().enumerate() {
        let _ = write!(out, "\n  {}. {err}", i + 1);
    }
    out
}

/// Validates StableHLO tensor shape rules across all live operations in `module`, returning all
/// violations found in one pass.
pub fn verify_module_stablehlo_shapes(module: &Module) -> Vec<ShapeVerifyError> {
    let mut errors = Vec::new();
    for op_id in module.live_ops() {
        if let Err(err) = verify_stablehlo_shapes(module, op_id) {
            errors.push(*err);
        }
    }
    errors
}

/// Validates StableHLO tensor shape rules for `op_id` inside `module`.
pub fn verify_stablehlo_shapes(module: &Module, op_id: OpId) -> Result<(), Box<ShapeVerifyError>> {
    let Some(op) = module.ops.get(op_id) else {
        return Ok(());
    };
    let Some(hlo) = StableHloOp::from_op(op) else {
        return Ok(());
    };

    let make_err = |message: String| -> Box<ShapeVerifyError> {
        let ctx = module.op_verify_context(op_id, None);
        Box::new(ShapeVerifyError {
            op_name: op.name.full_name(),
            func_name: ctx.func_name,
            ssa_result: ctx.ssa_result,
            location: ctx.location,
            message,
        })
    };

    match hlo {
        StableHloOp::Transpose {
            operand,
            permutation,
            result,
        } => {
            let Some(in_ty) = module.values[operand].ty.as_tensor() else {
                return Ok(());
            };
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            if in_ty.rank() != permutation.len() || out_ty.rank() != permutation.len() {
                return Err(make_err(format!(
                    "stablehlo.transpose rank mismatch: input rank {}, perm {:?}, output rank {}",
                    in_ty.rank(),
                    permutation,
                    out_ty.rank()
                )));
            }
            for (out_idx, &in_idx) in permutation.iter().enumerate() {
                let Some(in_dim) = in_ty.shape.get(in_idx as usize) else {
                    return Err(make_err(format!(
                        "stablehlo.transpose permutation index {in_idx} out of bounds"
                    )));
                };
                let out_dim = &out_ty.shape[out_idx];
                if let (Dim::Static(a), Dim::Static(b)) = (in_dim, out_dim)
                    && a != b
                {
                    return Err(make_err(format!(
                        "stablehlo.transpose dim mismatch at axis {out_idx}: {a} vs {b}"
                    )));
                }
            }
        }
        StableHloOp::Reshape { operand, result } => {
            let Some(in_ty) = module.values[operand].ty.as_tensor() else {
                return Ok(());
            };
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            if let (Some(in_elems), Some(out_elems)) = (in_ty.num_elements(), out_ty.num_elements())
                && in_elems != out_elems
            {
                return Err(make_err(format!(
                    "stablehlo.reshape count mismatch: {in_ty} ({in_elems}) vs {out_ty}"
                )));
            }
        }
        StableHloOp::Slice {
            operand,
            start_indices,
            limit_indices,
            strides,
            result,
        } => {
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            let _ = operand;
            for (i, &start) in start_indices.iter().enumerate() {
                let limit = *limit_indices.get(i).unwrap_or(&start);
                let stride = (*strides.get(i).unwrap_or(&1)).max(1);
                let expected = (limit - start + stride - 1) / stride;
                if let Some(Dim::Static(actual)) = out_ty.shape.get(i)
                    && *actual != expected
                {
                    return Err(make_err(format!(
                        "stablehlo.slice axis {i} expected dim {expected}, got {actual}"
                    )));
                }
            }
        }
        StableHloOp::DynamicUpdateSlice {
            operand, result, ..
        } => {
            let Some(in_ty) = module.values[operand].ty.as_tensor() else {
                return Ok(());
            };
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            if in_ty.shape != out_ty.shape {
                return Err(make_err(format!(
                    "stablehlo.dynamic_update_slice result shape {out_ty} \
                     must match operand {in_ty}"
                )));
            }
        }
        StableHloOp::Clamp {
            operand, result, ..
        } => {
            let Some(in_ty) = module.values[operand].ty.as_tensor() else {
                return Ok(());
            };
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            if in_ty.shape != out_ty.shape {
                return Err(make_err(format!(
                    "stablehlo.clamp result shape {out_ty} must match operand {in_ty}"
                )));
            }
        }
        StableHloOp::DotGeneral {
            lhs,
            rhs,
            dimension_numbers,
            ..
        } => {
            let Some(lhs_ty) = module.values[lhs].ty.as_tensor() else {
                return Ok(());
            };
            let Some(rhs_ty) = module.values[rhs].ty.as_tensor() else {
                return Ok(());
            };
            if dimension_numbers.lhs_batching_dimensions.len()
                != dimension_numbers.rhs_batching_dimensions.len()
            {
                return Err(make_err(
                    "stablehlo.dot_general batching dimension count mismatch".to_string(),
                ));
            }
            for (&lb, &rb) in dimension_numbers
                .lhs_batching_dimensions
                .iter()
                .zip(dimension_numbers.rhs_batching_dimensions.iter())
            {
                if let (Some(Dim::Static(a)), Some(Dim::Static(b))) =
                    (lhs_ty.shape.get(lb as usize), rhs_ty.shape.get(rb as usize))
                    && a != b
                {
                    return Err(make_err(format!(
                        "stablehlo.dot_general batching dim mismatch: \
                         lhs[{lb}]={a} vs rhs[{rb}]={b}"
                    )));
                }
            }
            for (&lc, &rc) in dimension_numbers
                .lhs_contracting_dimensions
                .iter()
                .zip(dimension_numbers.rhs_contracting_dimensions.iter())
            {
                if let (Some(Dim::Static(a)), Some(Dim::Static(b))) =
                    (lhs_ty.shape.get(lc as usize), rhs_ty.shape.get(rc as usize))
                    && a != b
                {
                    return Err(make_err(format!(
                        "stablehlo.dot_general contracting dim mismatch: \
                         lhs[{lc}]={a} vs rhs[{rc}]={b}"
                    )));
                }
            }
        }
        StableHloOp::Concatenate {
            inputs,
            dimension,
            result,
        } => {
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            let axis = dimension as usize;
            let mut sum_axis = 0i64;
            let mut all_static = true;
            for &inp in &inputs {
                let Some(in_ty) = module.values[inp].ty.as_tensor() else {
                    continue;
                };
                if in_ty.rank() != out_ty.rank() {
                    return Err(make_err(format!(
                        "stablehlo.concatenate input rank {} != result rank {}",
                        in_ty.rank(),
                        out_ty.rank()
                    )));
                }
                match in_ty.shape.get(axis) {
                    Some(Dim::Static(n)) => sum_axis += *n,
                    _ => all_static = false,
                }
            }
            if all_static
                && let Some(Dim::Static(out_n)) = out_ty.shape.get(axis)
                && *out_n != sum_axis
            {
                return Err(make_err(format!(
                    "stablehlo.concatenate axis {axis} sum {sum_axis} != result dim {out_n}"
                )));
            }
        }
        StableHloOp::BroadcastInDim {
            operand,
            broadcast_dimensions,
            result,
        } => {
            let Some(in_ty) = module.values[operand].ty.as_tensor() else {
                return Ok(());
            };
            let Some(out_ty) = module.values[result].ty.as_tensor() else {
                return Ok(());
            };
            for &bdim in &broadcast_dimensions {
                if bdim < 0 || (bdim as usize) >= out_ty.rank() {
                    return Err(make_err(format!(
                        "stablehlo.broadcast_in_dim axis {bdim} out of bounds for rank {}",
                        out_ty.rank()
                    )));
                }
            }
            if broadcast_dimensions.len() == in_ty.rank() {
                for (in_axis, &bdim) in broadcast_dimensions.iter().enumerate() {
                    if let (Some(Dim::Static(in_d)), Some(Dim::Static(out_d))) =
                        (in_ty.shape.get(in_axis), out_ty.shape.get(bdim as usize))
                        && *in_d != 1
                        && in_d != out_d
                    {
                        return Err(make_err(format!(
                            "stablehlo.broadcast_in_dim dim mismatch at axis {in_axis} -> {bdim}: \
                             {in_d} vs {out_d}"
                        )));
                    }
                }
            }
        }
        StableHloOp::Iota {
            iota_dimension,
            result,
        } => {
            if let Some(out_ty) = module.values[result].ty.as_tensor()
                && out_ty.rank() > 0
                && (iota_dimension < 0 || (iota_dimension as usize) >= out_ty.rank())
            {
                return Err(make_err(format!(
                    "stablehlo.iota dim {iota_dimension} out of bounds for rank {}",
                    out_ty.rank()
                )));
            }
        }
        StableHloOp::Reduce {
            inputs,
            dimensions,
            results,
            ..
        } => {
            if let Some(&inp) = inputs.first()
                && let Some(in_ty) = module.values[inp].ty.as_tensor()
            {
                for &dim in &dimensions {
                    if dim < 0 || (dim as usize) >= in_ty.rank() {
                        return Err(make_err(format!(
                            "stablehlo.reduce dimension {dim} out of bounds for rank {}",
                            in_ty.rank()
                        )));
                    }
                }
                if let Some(&res) = results.first()
                    && let Some(out_ty) = module.values[res].ty.as_tensor()
                {
                    let expected_rank = in_ty.rank().saturating_sub(dimensions.len());
                    if out_ty.rank() != expected_rank && out_ty.rank() != in_ty.rank() {
                        return Err(make_err(format!(
                            "stablehlo.reduce output rank {} incompatible with input rank {} \
                             and reduced dims {:?}",
                            out_ty.rank(),
                            in_ty.rank(),
                            dimensions
                        )));
                    }
                }
            }
        }
        StableHloOp::ReduceWindow {
            inputs,
            init_values,
            window_dimensions,
            window_strides,
            base_dilations,
            window_dilations,
            padding,
            results,
            ..
        } => {
            if inputs.len() != 1 || init_values.len() != 1 {
                return Err(make_err(
                    "stablehlo.reduce_window requires exactly 1 input and 1 init_value operand"
                        .to_string(),
                ));
            }
            if results.len() != 1 {
                return Err(make_err(format!(
                    "stablehlo.reduce_window result count {} != 1",
                    results.len()
                )));
            }
            if let Some(&inp) = inputs.first()
                && let Some(in_ty) = module.values[inp].ty.as_tensor()
            {
                let rank = in_ty.rank();
                if window_dimensions.len() != rank {
                    return Err(make_err(format!(
                        "stablehlo.reduce_window window_dimensions len {} != input rank {rank}",
                        window_dimensions.len()
                    )));
                }
                if window_strides.len() != rank {
                    return Err(make_err(format!(
                        "stablehlo.reduce_window window_strides len {} != input rank {rank}",
                        window_strides.len()
                    )));
                }
                if base_dilations.len() != rank {
                    return Err(make_err(format!(
                        "stablehlo.reduce_window base_dilations len {} != input rank {rank}",
                        base_dilations.len()
                    )));
                }
                if window_dilations.len() != rank {
                    return Err(make_err(format!(
                        "stablehlo.reduce_window window_dilations len {} != input rank {rank}",
                        window_dilations.len()
                    )));
                }
                if padding.len() != rank * 2 {
                    return Err(make_err(format!(
                        "stablehlo.reduce_window padding len {} != 2 * input rank {}",
                        padding.len(),
                        rank * 2
                    )));
                }
                for d in 0..rank {
                    if window_dimensions[d] < 1 {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window window_dimensions[{d}]={} must be >= 1",
                            window_dimensions[d]
                        )));
                    }
                    if window_strides[d] < 1 {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window window_strides[{d}]={} must be >= 1",
                            window_strides[d]
                        )));
                    }
                    if base_dilations[d] < 1 {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window base_dilations[{d}]={} must be >= 1",
                            base_dilations[d]
                        )));
                    }
                    if window_dilations[d] < 1 {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window window_dilations[{d}]={} must be >= 1",
                            window_dilations[d]
                        )));
                    }
                    if padding[2 * d] < 0 || padding[2 * d + 1] < 0 {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window padding[{d}]=[{}, {}] must be >= 0",
                            padding[2 * d],
                            padding[2 * d + 1]
                        )));
                    }
                }
                if let Some(&res) = results.first()
                    && let Some(out_ty) = module.values[res].ty.as_tensor()
                {
                    if out_ty.rank() != rank {
                        return Err(make_err(format!(
                            "stablehlo.reduce_window output rank {} != input rank {rank}",
                            out_ty.rank()
                        )));
                    }
                    for d in 0..rank {
                        if let (Dim::Static(in_d), Dim::Static(out_d)) =
                            (&in_ty.shape[d], &out_ty.shape[d])
                        {
                            if *in_d < 0 {
                                return Err(make_err(format!(
                                    "stablehlo.reduce_window axis {d}: negative input dim {in_d}"
                                )));
                            }
                            let dilated_in = if *in_d == 0 {
                                0i64
                            } else {
                                (*in_d - 1)
                                    .checked_mul(base_dilations[d])
                                    .and_then(|v| v.checked_add(1))
                                    .ok_or_else(|| {
                                        make_err(format!(
                                            "stablehlo.reduce_window axis {d}: \
                                             dilated input overflow"
                                        ))
                                    })?
                            };
                            let eff_win = (window_dimensions[d] - 1)
                                .checked_mul(window_dilations[d])
                                .and_then(|v| v.checked_add(1))
                                .ok_or_else(|| {
                                    make_err(format!(
                                        "stablehlo.reduce_window axis {d}: \
                                         effective window overflow"
                                    ))
                                })?;
                            let padded = dilated_in
                                .checked_add(padding[2 * d])
                                .and_then(|v| v.checked_add(padding[2 * d + 1]))
                                .ok_or_else(|| {
                                    make_err(format!(
                                        "stablehlo.reduce_window axis {d}: \
                                         padded extent overflow"
                                    ))
                                })?;
                            if padded < eff_win {
                                return Err(make_err(format!(
                                    "stablehlo.reduce_window axis {d}: window {eff_win} exceeds \
                                     padded input {padded}"
                                )));
                            }
                            let expected = ((padded - eff_win) / window_strides[d])
                                .checked_add(1)
                                .ok_or_else(|| {
                                    make_err(format!(
                                        "stablehlo.reduce_window axis {d}: output dim overflow"
                                    ))
                                })?;
                            if *out_d != expected {
                                return Err(make_err(format!(
                                    "stablehlo.reduce_window axis {d}: output dim {out_d} != \
                                     expected {expected}"
                                )));
                            }
                        }
                    }
                }
            }
        }
        StableHloOp::Select {
            pred,
            on_true,
            on_false,
            result,
        } => {
            if let (Some(t_ty), Some(f_ty), Some(out_ty)) = (
                module.values[on_true].ty.as_tensor(),
                module.values[on_false].ty.as_tensor(),
                module.values[result].ty.as_tensor(),
            ) {
                if t_ty.rank() != out_ty.rank() || f_ty.rank() != out_ty.rank() {
                    return Err(make_err(format!(
                        "stablehlo.select rank mismatch: on_true={}, on_false={}, out={}",
                        t_ty.rank(),
                        f_ty.rank(),
                        out_ty.rank()
                    )));
                }
                for i in 0..out_ty.rank() {
                    if let (Dim::Static(dt), Dim::Static(df), Dim::Static(do_)) =
                        (&t_ty.shape[i], &f_ty.shape[i], &out_ty.shape[i])
                        && (*dt != *do_ || *df != *do_)
                    {
                        return Err(make_err(format!(
                            "stablehlo.select implicit broadcast at axis {i}: \
                             on_true={dt}, on_false={df}, out={do_}"
                        )));
                    }
                }
                if let Some(p_ty) = module.values[pred].ty.as_tensor()
                    && p_ty.rank() != 0
                    && p_ty.rank() != out_ty.rank()
                {
                    return Err(make_err(format!(
                        "stablehlo.select pred rank {} must be 0 or match output rank {}",
                        p_ty.rank(),
                        out_ty.rank()
                    )));
                }
            }
        }
        StableHloOp::Pad {
            operand,
            edge_padding_low,
            edge_padding_high,
            interior_padding,
            result,
            ..
        } => {
            if let (Some(in_ty), Some(out_ty)) = (
                module.values[operand].ty.as_tensor(),
                module.values[result].ty.as_tensor(),
            ) && in_ty.rank() == out_ty.rank()
                && edge_padding_low.len() == in_ty.rank()
                && edge_padding_high.len() == in_ty.rank()
            {
                for i in 0..in_ty.rank() {
                    if let (Dim::Static(in_d), Dim::Static(out_d)) =
                        (&in_ty.shape[i], &out_ty.shape[i])
                    {
                        let low = edge_padding_low[i];
                        let high = edge_padding_high[i];
                        let interior = interior_padding.get(i).copied().unwrap_or(0);
                        let expected = *in_d + low + high + (*in_d - 1).max(0) * interior;
                        if *out_d != expected {
                            return Err(make_err(format!(
                                "stablehlo.pad axis {i} expected dim {expected}, got {out_d}"
                            )));
                        }
                    }
                }
            }
        }
        StableHloOp::Gather { .. } => {
            if let Err(msg) = validate_gather_op(module, op) {
                return Err(make_err(format!("stablehlo.gather {msg}")));
            }
        }
        StableHloOp::DynamicSlice {
            operand,
            slice_sizes,
            result,
            ..
        } => {
            if let (Some(in_ty), Some(out_ty)) = (
                module.values[operand].ty.as_tensor(),
                module.values[result].ty.as_tensor(),
            ) && !slice_sizes.is_empty()
            {
                if slice_sizes.len() != in_ty.rank() || slice_sizes.len() != out_ty.rank() {
                    return Err(make_err(format!(
                        "stablehlo.dynamic_slice slice_sizes len {} != rank {}",
                        slice_sizes.len(),
                        in_ty.rank()
                    )));
                }
                for (i, &sz) in slice_sizes.iter().enumerate() {
                    if let Dim::Static(out_d) = out_ty.shape[i]
                        && out_d != sz
                    {
                        return Err(make_err(format!(
                            "stablehlo.dynamic_slice axis {i} slice_size {sz} != out dim {out_d}"
                        )));
                    }
                }
            }
        }
        StableHloOp::Exp { operand, result }
        | StableHloOp::Tanh { operand, result }
        | StableHloOp::Rsqrt { operand, result }
        | StableHloOp::Sqrt { operand, result }
        | StableHloOp::Log { operand, result }
        | StableHloOp::Sine { operand, result }
        | StableHloOp::Cosine { operand, result }
        | StableHloOp::Abs { operand, result }
        | StableHloOp::Negate { operand, result }
        | StableHloOp::Logistic { operand, result }
        | StableHloOp::RoundNearestEven { operand, result }
        | StableHloOp::Floor { operand, result }
        | StableHloOp::Ceil { operand, result }
        | StableHloOp::Not { operand, result }
        | StableHloOp::UniformDequantize { operand, result } => {
            if let (Some(in_ty), Some(out_ty)) = (
                module.values[operand].ty.as_tensor(),
                module.values[result].ty.as_tensor(),
            ) {
                if in_ty.rank() != out_ty.rank() {
                    return Err(make_err(format!(
                        "{} rank mismatch: {} vs {}",
                        op.name,
                        in_ty.rank(),
                        out_ty.rank()
                    )));
                }
                for (i, (a, b)) in in_ty.shape.iter().zip(out_ty.shape.iter()).enumerate() {
                    if let (Dim::Static(da), Dim::Static(db)) = (a, b)
                        && da != db
                    {
                        return Err(make_err(format!(
                            "{} dim mismatch at axis {i}: {da} vs {db}",
                            op.name
                        )));
                    }
                }
            }
        }
        StableHloOp::Add { lhs, rhs, result }
        | StableHloOp::Subtract { lhs, rhs, result }
        | StableHloOp::Multiply { lhs, rhs, result }
        | StableHloOp::Divide { lhs, rhs, result }
        | StableHloOp::Maximum { lhs, rhs, result }
        | StableHloOp::Minimum { lhs, rhs, result }
        | StableHloOp::Power { lhs, rhs, result }
        | StableHloOp::And { lhs, rhs, result }
        | StableHloOp::Or { lhs, rhs, result }
        | StableHloOp::Xor { lhs, rhs, result }
        | StableHloOp::Compare {
            lhs, rhs, result, ..
        } => {
            if let (Some(l_ty), Some(r_ty), Some(out_ty)) = (
                module.values[lhs].ty.as_tensor(),
                module.values[rhs].ty.as_tensor(),
                module.values[result].ty.as_tensor(),
            ) {
                if l_ty.rank() != r_ty.rank() || l_ty.rank() != out_ty.rank() {
                    return Err(make_err(format!(
                        "{} shape mismatch: lhs={l_ty}, rhs={r_ty}, out={out_ty}",
                        op.name
                    )));
                }
                for i in 0..out_ty.rank() {
                    if let (Dim::Static(dl), Dim::Static(dr), Dim::Static(do_)) =
                        (&l_ty.shape[i], &r_ty.shape[i], &out_ty.shape[i])
                        && (*dl != *do_ || *dr != *do_)
                    {
                        return Err(make_err(format!(
                            "{} implicit broadcast at axis {i}: lhs={dl}, rhs={dr}, out={do_}",
                            op.name
                        )));
                    }
                }
            }
        }
        _ => {}
    }

    Ok(())
}

/// Per-operand-dimension coordinate contribution plan for a resolved `stablehlo.gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherOperandDimPlan {
    /// Result dimension supplying this operand dimension when it is in `operand_batching_dims`.
    pub batch_result_dim: Option<usize>,
    /// Position `j` in `start_index_map` supplying the clamped start index, paired with the
    /// inclusive upper clamp bound `operand_shape[d].saturating_sub(slice_sizes[d])`.
    pub start_index_pos: Option<(usize, usize)>,
    /// Result dimension supplying the slice offset when this operand dimension is non-collapsed.
    pub offset_result_dim: Option<usize>,
}

/// Resolved and validated StableHLO `gather` specification for static tensor shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGatherSpec {
    pub operand_shape: Vec<usize>,
    pub start_indices_shape: Vec<usize>,
    pub result_shape: Vec<usize>,
    pub offset_dims: Vec<usize>,
    pub collapsed_slice_dims: Vec<usize>,
    pub operand_batching_dims: Vec<usize>,
    pub start_indices_batching_dims: Vec<usize>,
    pub start_index_map: Vec<usize>,
    pub index_vector_dim: usize,
    pub slice_sizes: Vec<usize>,
    /// Result dimensions not in `offset_dims` (ascending), 1-to-1 with `si_batch_dims`.
    pub result_batch_dims: Vec<usize>,
    /// `start_indices` dimensions not equal to `index_vector_dim` (ascending).
    pub si_batch_dims: Vec<usize>,
    /// Operand dimensions not in `collapsed_slice_dims` or `operand_batching_dims` (ascending),
    /// 1-to-1 with `offset_dims`.
    pub non_collapsed_operand_dims: Vec<usize>,
    pub operand_strides: Vec<usize>,
    pub start_indices_strides: Vec<usize>,
    pub result_strides: Vec<usize>,
    /// Per-operand-dimension coordinate contribution plan (length == `operand_shape.len()`).
    pub operand_dim_plans: Vec<GatherOperandDimPlan>,
}

fn gather_row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(dims[i + 1]);
    }
    strides
}

fn check_dim_list_unique(
    name: &str,
    dims: &[i64],
    rank: usize,
    require_sorted: bool,
) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(dims.len());
    for (i, &d) in dims.iter().enumerate() {
        if d < 0 || (d as usize) >= rank {
            return Err(format!("{name}[{i}]={d} out of range for rank {rank}"));
        }
        let du = d as usize;
        if require_sorted && let Some(&prev) = out.last() {
            if du <= prev {
                return Err(format!(
                    "{name} must be strictly ascending and unique, got {dims:?}"
                ));
            }
        } else if out.contains(&du) {
            return Err(format!("{name} contains duplicate dimension {d}"));
        }
        out.push(du);
    }
    Ok(out)
}

#[expect(clippy::too_many_arguments)]
fn validate_gather_dims_and_shapes(
    op_shape: &[Dim],
    si_shape: &[Dim],
    res_shape: &[Dim],
    has_explicit_dim_attrs: bool,
    raw_offset_dims: &[i64],
    raw_collapsed_slice_dims: &[i64],
    raw_operand_batching_dims: &[i64],
    raw_start_indices_batching_dims: &[i64],
    raw_start_index_map: &[i64],
    raw_index_vector_dim: Option<i64>,
    raw_slice_sizes: Option<&[i64]>,
) -> Result<(), String> {
    let op_rank = op_shape.len();
    let si_rank = si_shape.len();
    let res_rank = res_shape.len();

    if let Some(ss) = raw_slice_sizes {
        if ss.len() != op_rank {
            return Err(format!(
                "slice_sizes len {} != operand rank {op_rank}",
                ss.len()
            ));
        }
        for (ax, &sz) in ss.iter().enumerate() {
            if sz < 0 {
                return Err(format!("slice_sizes[{ax}]={sz} < 0"));
            }
            if let Dim::Static(d) = op_shape[ax]
                && sz > d
            {
                return Err(format!("slice_sizes[{ax}]={sz} exceeds operand dim {d}"));
            }
        }
    }

    let (offset_dims, collapsed_dims, op_batch_dims, si_batching_dims, start_index_map, ivd) =
        if !has_explicit_dim_attrs {
            if op_rank == 0 {
                return Err("legacy axis-0 gather requires operand rank >= 1".to_string());
            }
            let default_offsets: Vec<usize> = (si_rank..si_rank + op_rank - 1).collect();
            (
                default_offsets,
                vec![0usize],
                vec![],
                vec![],
                vec![0usize],
                si_rank,
            )
        } else {
            let ivd_raw = raw_index_vector_dim.unwrap_or(si_rank as i64);
            if ivd_raw < 0 || (ivd_raw as usize) > si_rank {
                return Err(format!(
                    "index_vector_dim={ivd_raw} out of range for start_indices rank {si_rank}"
                ));
            }
            let ivd = ivd_raw as usize;
            let offset_dims =
                check_dim_list_unique("offset_dims", raw_offset_dims, res_rank, true)?;
            let collapsed_dims = check_dim_list_unique(
                "collapsed_slice_dims",
                raw_collapsed_slice_dims,
                op_rank,
                true,
            )?;
            let op_batch_dims = check_dim_list_unique(
                "operand_batching_dims",
                raw_operand_batching_dims,
                op_rank,
                true,
            )?;
            let si_batching_dims = check_dim_list_unique(
                "start_indices_batching_dims",
                raw_start_indices_batching_dims,
                si_rank,
                false,
            )?;
            let start_index_map =
                check_dim_list_unique("start_index_map", raw_start_index_map, op_rank, false)?;
            (
                offset_dims,
                collapsed_dims,
                op_batch_dims,
                si_batching_dims,
                start_index_map,
                ivd,
            )
        };

    if op_batch_dims.len() != si_batching_dims.len() {
        return Err(format!(
            "operand_batching_dims len {} != start_indices_batching_dims len {}",
            op_batch_dims.len(),
            si_batching_dims.len()
        ));
    }

    for &ob in &op_batch_dims {
        if collapsed_dims.contains(&ob) {
            return Err(format!(
                "operand_batching_dims and collapsed_slice_dims overlap at dim {ob}"
            ));
        }
        if start_index_map.contains(&ob) {
            return Err(format!(
                "operand_batching_dims and start_index_map overlap at dim {ob}"
            ));
        }
    }
    for (&ob, &sb) in op_batch_dims.iter().zip(si_batching_dims.iter()) {
        if sb == ivd {
            return Err(format!(
                "start_indices_batching_dims contains index_vector_dim {ivd}"
            ));
        }
        if let (Dim::Static(od), Dim::Static(sd)) = (&op_shape[ob], &si_shape[sb])
            && od != sd
        {
            return Err(format!(
                "batching dim size mismatch: operand[{ob}]={od} != start_indices[{sb}]={sd}"
            ));
        }
    }

    let res_is_statically_empty = res_shape.iter().any(|d| matches!(d, Dim::Static(0)));
    if !res_is_statically_empty {
        for (ax, dim) in op_shape.iter().enumerate() {
            if matches!(dim, Dim::Static(0)) {
                return Err(format!("operand dim[{ax}] is 0 for non-empty result"));
            }
        }
    }

    if let Some(ss) = raw_slice_sizes {
        for &cd in &collapsed_dims {
            if (!res_is_statically_empty && ss[cd] != 1) || ss[cd] > 1 {
                let req = if res_is_statically_empty {
                    "<= 1"
                } else {
                    "== 1"
                };
                return Err(format!(
                    "collapsed_slice_dims dim {cd} requires slice_sizes[{cd}] {req}, got {}",
                    ss[cd]
                ));
            }
        }
        for &ob in &op_batch_dims {
            if (!res_is_statically_empty && ss[ob] != 1) || ss[ob] > 1 {
                let req = if res_is_statically_empty {
                    "<= 1"
                } else {
                    "== 1"
                };
                return Err(format!(
                    "operand_batching_dims dim {ob} requires slice_sizes[{ob}] {req}, got {}",
                    ss[ob]
                ));
            }
        }
    }

    let expected_iv_len = if ivd == si_rank {
        Some(1i64)
    } else {
        match si_shape[ivd] {
            Dim::Static(n) => Some(n),
            Dim::Dynamic | Dim::Symbolic(_) => None,
        }
    };
    if let Some(iv_len) = expected_iv_len
        && start_index_map.len() as i64 != iv_len
    {
        return Err(format!(
            "start_index_map len {} != index vector size {iv_len} \
             (index_vector_dim={ivd})",
            start_index_map.len()
        ));
    }

    let non_collapsed_op_dims: Vec<usize> = (0..op_rank)
        .filter(|d| !collapsed_dims.contains(d) && !op_batch_dims.contains(d))
        .collect();
    if offset_dims.len() != non_collapsed_op_dims.len() {
        return Err(format!(
            "offset_dims len {} != non-collapsed/non-batched operand dims len {}",
            offset_dims.len(),
            non_collapsed_op_dims.len()
        ));
    }

    let si_batch_dims: Vec<usize> = (0..si_rank).filter(|&d| d != ivd).collect();
    let expected_res_rank = offset_dims.len() + si_batch_dims.len();
    if res_rank != expected_res_rank {
        return Err(format!(
            "result rank {res_rank} != expected {expected_res_rank} \
             (offset_dims={} + start_indices batch dims={})",
            offset_dims.len(),
            si_batch_dims.len()
        ));
    }

    let res_batch_dims: Vec<usize> = (0..res_rank).filter(|d| !offset_dims.contains(d)).collect();
    for (&rd, &sd) in res_batch_dims.iter().zip(si_batch_dims.iter()) {
        if let (Dim::Static(r_sz), Dim::Static(s_sz)) = (&res_shape[rd], &si_shape[sd])
            && r_sz != s_sz
        {
            return Err(format!(
                "result batch dim [{rd}]={r_sz} != start_indices[{sd}]={s_sz}"
            ));
        }
    }

    if let Some(ss) = raw_slice_sizes {
        for (&rd, &od) in offset_dims.iter().zip(non_collapsed_op_dims.iter()) {
            if let Dim::Static(r_sz) = res_shape[rd]
                && r_sz != ss[od]
            {
                return Err(format!(
                    "result offset dim [{rd}]={r_sz} != slice_sizes[{od}]={}",
                    ss[od]
                ));
            }
        }
    } else {
        for (&rd, &od) in offset_dims.iter().zip(non_collapsed_op_dims.iter()) {
            if let (Dim::Static(r_sz), Dim::Static(o_sz)) = (&res_shape[rd], &op_shape[od])
                && r_sz > o_sz
            {
                return Err(format!(
                    "result offset dim [{rd}]={r_sz} exceeds operand[{od}]={o_sz}"
                ));
            }
        }
    }

    Ok(())
}

struct RawGatherAttrs<'a> {
    has_explicit_dim_attrs: bool,
    offset_dims: &'a [i64],
    collapsed_slice_dims: &'a [i64],
    operand_batching_dims: &'a [i64],
    start_indices_batching_dims: &'a [i64],
    start_index_map: &'a [i64],
    index_vector_dim: Option<i64>,
    slice_sizes: Option<&'a [i64]>,
}

fn extract_gather_attrs(op: &Operation) -> Result<RawGatherAttrs<'_>, String> {
    let get_int_list = |key: &str| -> Result<&[i64], String> {
        match op.attributes.get(key) {
            None => Ok(&[]),
            Some(attr) => attr
                .as_int_slice()
                .ok_or_else(|| format!("attribute `{key}` must be an integer array")),
        }
    };
    let slice_sizes = match op.attributes.get("slice_sizes") {
        None => None,
        Some(attr) => Some(
            attr.as_int_slice()
                .ok_or_else(|| "attribute `slice_sizes` must be an integer array".to_string())?,
        ),
    };
    let index_vector_dim = match op.attributes.get("index_vector_dim") {
        None => None,
        Some(Attribute::Int(v)) => Some(*v),
        Some(_) => {
            return Err("attribute `index_vector_dim` must be an integer".to_string());
        }
    };
    let has_explicit_dim_attrs = op.attributes.contains_key("offset_dims")
        || op.attributes.contains_key("collapsed_slice_dims")
        || op.attributes.contains_key("operand_batching_dims")
        || op.attributes.contains_key("start_indices_batching_dims")
        || op.attributes.contains_key("start_index_map")
        || op.attributes.contains_key("index_vector_dim");

    Ok(RawGatherAttrs {
        has_explicit_dim_attrs,
        offset_dims: get_int_list("offset_dims")?,
        collapsed_slice_dims: get_int_list("collapsed_slice_dims")?,
        operand_batching_dims: get_int_list("operand_batching_dims")?,
        start_indices_batching_dims: get_int_list("start_indices_batching_dims")?,
        start_index_map: get_int_list("start_index_map")?,
        index_vector_dim,
        slice_sizes,
    })
}

/// Validates a `stablehlo.gather` operation's operands, dimension numbers, `slice_sizes`, and
/// output shape compatibility (supporting both explicit attributes and legacy 2D axis-0 gathers).
pub fn validate_gather_op(module: &Module, op: &Operation) -> Result<(), String> {
    if op.operands.len() != 2 {
        return Err("requires 2 operands".to_string());
    }
    let Some(&res_id) = op.results.first() else {
        return Err("requires 1 result".to_string());
    };
    let Some(op_ty) = module.values[op.operands[0]].ty.as_tensor() else {
        return Ok(());
    };
    let Some(si_ty) = module.values[op.operands[1]].ty.as_tensor() else {
        return Ok(());
    };
    let Some(res_ty) = module.values[res_id].ty.as_tensor() else {
        return Ok(());
    };
    if op_ty.dtype != res_ty.dtype {
        return Err(format!(
            "operand dtype {} != result dtype {}",
            op_ty.dtype, res_ty.dtype
        ));
    }

    let attrs = extract_gather_attrs(op)?;
    validate_gather_dims_and_shapes(
        &op_ty.shape,
        &si_ty.shape,
        &res_ty.shape,
        attrs.has_explicit_dim_attrs,
        attrs.offset_dims,
        attrs.collapsed_slice_dims,
        attrs.operand_batching_dims,
        attrs.start_indices_batching_dims,
        attrs.start_index_map,
        attrs.index_vector_dim,
        attrs.slice_sizes,
    )
}

impl ResolvedGatherSpec {
    /// Resolves and validates a `stablehlo.gather` operation from a [`Module`] and [`Operation`].
    pub fn from_module_op(module: &Module, op: &Operation) -> Result<Self, String> {
        if op.operands.len() != 2 {
            return Err("stablehlo.gather requires 2 operands".to_string());
        }
        let Some(&res_id) = op.results.first() else {
            return Err("stablehlo.gather requires 1 result".to_string());
        };
        let static_shape = |val: ValueId, role: &str| -> Result<Vec<usize>, String> {
            let ty = module.values[val]
                .ty
                .as_tensor()
                .ok_or_else(|| format!("stablehlo.gather {role} is not a tensor"))?;
            let mut out = Vec::with_capacity(ty.shape.len());
            for (ax, dim) in ty.shape.iter().enumerate() {
                match *dim {
                    Dim::Static(n) if n >= 0 => out.push(n as usize),
                    _ => {
                        return Err(format!(
                            "stablehlo.gather {role} dim[{ax}] must be static and >= 0"
                        ));
                    }
                }
            }
            Ok(out)
        };
        let op_shape = static_shape(op.operands[0], "operand")?;
        let si_shape = static_shape(op.operands[1], "start_indices")?;
        let res_shape = static_shape(res_id, "result")?;
        let attrs = extract_gather_attrs(op).map_err(|e| format!("stablehlo.gather {e}"))?;

        Self::from_shapes_and_attrs(
            &op_shape,
            &si_shape,
            &res_shape,
            attrs.has_explicit_dim_attrs,
            attrs.offset_dims,
            attrs.collapsed_slice_dims,
            attrs.operand_batching_dims,
            attrs.start_indices_batching_dims,
            attrs.start_index_map,
            attrs.index_vector_dim,
            attrs.slice_sizes,
        )
    }

    /// Resolves and validates a `stablehlo.gather` specification from static shapes and parsed
    /// attributes (deriving legacy 2D axis-0 defaults when dimension attributes are omitted).
    #[expect(clippy::too_many_arguments)]
    pub fn from_shapes_and_attrs(
        operand_shape: &[usize],
        start_indices_shape: &[usize],
        result_shape: &[usize],
        has_explicit_dim_attrs: bool,
        raw_offset_dims: &[i64],
        raw_collapsed_slice_dims: &[i64],
        raw_operand_batching_dims: &[i64],
        raw_start_indices_batching_dims: &[i64],
        raw_start_index_map: &[i64],
        raw_index_vector_dim: Option<i64>,
        raw_slice_sizes: Option<&[i64]>,
    ) -> Result<Self, String> {
        let to_dims = |s: &[usize]| s.iter().map(|&d| Dim::Static(d as i64)).collect::<Vec<_>>();
        let op_dims = to_dims(operand_shape);
        let si_dims = to_dims(start_indices_shape);
        let res_dims = to_dims(result_shape);

        validate_gather_dims_and_shapes(
            &op_dims,
            &si_dims,
            &res_dims,
            has_explicit_dim_attrs,
            raw_offset_dims,
            raw_collapsed_slice_dims,
            raw_operand_batching_dims,
            raw_start_indices_batching_dims,
            raw_start_index_map,
            raw_index_vector_dim,
            raw_slice_sizes,
        )?;

        let op_len: usize = operand_shape.iter().product();
        let res_len: usize = result_shape.iter().product();
        if op_len == 0 && res_len > 0 {
            return Err("operand cannot be empty for non-empty result".to_string());
        }

        let op_rank = operand_shape.len();
        let si_rank = start_indices_shape.len();
        let res_rank = result_shape.len();

        let (
            offset_dims,
            collapsed_slice_dims,
            operand_batching_dims,
            start_indices_batching_dims,
            start_index_map,
            index_vector_dim,
        ) = if !has_explicit_dim_attrs {
            let default_offsets: Vec<usize> = (si_rank..si_rank + op_rank - 1).collect();
            (
                default_offsets,
                vec![0usize],
                vec![],
                vec![],
                vec![0usize],
                si_rank,
            )
        } else {
            (
                raw_offset_dims.iter().map(|&d| d as usize).collect(),
                raw_collapsed_slice_dims
                    .iter()
                    .map(|&d| d as usize)
                    .collect(),
                raw_operand_batching_dims
                    .iter()
                    .map(|&d| d as usize)
                    .collect(),
                raw_start_indices_batching_dims
                    .iter()
                    .map(|&d| d as usize)
                    .collect(),
                raw_start_index_map.iter().map(|&d| d as usize).collect(),
                raw_index_vector_dim.unwrap_or(si_rank as i64) as usize,
            )
        };

        let non_collapsed_operand_dims: Vec<usize> = (0..op_rank)
            .filter(|d| !collapsed_slice_dims.contains(d) && !operand_batching_dims.contains(d))
            .collect();
        let si_batch_dims: Vec<usize> = (0..si_rank).filter(|&d| d != index_vector_dim).collect();
        let result_batch_dims: Vec<usize> =
            (0..res_rank).filter(|d| !offset_dims.contains(d)).collect();

        let slice_sizes: Vec<usize> = if let Some(ss) = raw_slice_sizes {
            ss.iter().map(|&v| v as usize).collect()
        } else {
            let mut ss = vec![1usize; op_rank];
            for (&od, &rd) in non_collapsed_operand_dims.iter().zip(offset_dims.iter()) {
                ss[od] = result_shape[rd];
            }
            ss
        };

        let operand_strides = gather_row_major_strides(operand_shape);
        let start_indices_strides = gather_row_major_strides(start_indices_shape);
        let result_strides = gather_row_major_strides(result_shape);

        let mut operand_dim_plans = Vec::with_capacity(op_rank);
        for d in 0..op_rank {
            let batch_result_dim = operand_batching_dims
                .iter()
                .position(|&ob| ob == d)
                .and_then(|b| {
                    let sb = start_indices_batching_dims[b];
                    si_batch_dims
                        .iter()
                        .position(|&s| s == sb)
                        .map(|pos| result_batch_dims[pos])
                });
            let start_index_pos = start_index_map.iter().position(|&sm| sm == d).map(|j| {
                let max_start = operand_shape[d].saturating_sub(slice_sizes[d].max(1));
                (j, max_start)
            });
            let offset_result_dim = non_collapsed_operand_dims
                .iter()
                .position(|&nc| nc == d)
                .map(|k| offset_dims[k]);
            operand_dim_plans.push(GatherOperandDimPlan {
                batch_result_dim,
                start_index_pos,
                offset_result_dim,
            });
        }

        Ok(Self {
            operand_shape: operand_shape.to_vec(),
            start_indices_shape: start_indices_shape.to_vec(),
            result_shape: result_shape.to_vec(),
            offset_dims,
            collapsed_slice_dims,
            operand_batching_dims,
            start_indices_batching_dims,
            start_index_map,
            index_vector_dim,
            slice_sizes,
            result_batch_dims,
            si_batch_dims,
            non_collapsed_operand_dims,
            operand_strides,
            start_indices_strides,
            result_strides,
            operand_dim_plans,
        })
    }

    /// Returns `Some((num_rows, row_width, num_idx))` when this gather is equivalent to a
    /// contiguous 1D axis-0 row lookup (allowing backends to use the row-copy fast path).
    pub fn is_contiguous_axis0_row_lookup(&self) -> Option<(usize, usize, usize)> {
        if self.operand_shape.is_empty()
            || !self.operand_batching_dims.is_empty()
            || !self.start_indices_batching_dims.is_empty()
            || self.collapsed_slice_dims != [0]
            || self.start_index_map != [0]
        {
            return None;
        }
        let si_rank = self.start_indices_shape.len();
        let ivd_is_trailing_unit = self.index_vector_dim == si_rank
            || (self.index_vector_dim + 1 == si_rank
                && self.start_indices_shape[self.index_vector_dim] == 1);
        if !ivd_is_trailing_unit {
            return None;
        }
        if self.slice_sizes.first().copied() != Some(1) {
            return None;
        }
        for d in 1..self.operand_shape.len() {
            if self.slice_sizes[d] != self.operand_shape[d] {
                return None;
            }
        }
        let batch_count = self.si_batch_dims.len();
        let expected_offsets: Vec<usize> = (batch_count..self.result_shape.len()).collect();
        if self.offset_dims != expected_offsets {
            return None;
        }
        let num_rows = self.operand_shape[0];
        let row_width: usize = self.operand_shape[1..].iter().product();
        let num_idx: usize = self.start_indices_shape.iter().product();
        let res_len: usize = self.result_shape.iter().product();
        if num_rows == 0 || row_width == 0 || res_len != num_idx.saturating_mul(row_width) {
            return None;
        }
        Some((num_rows, row_width, num_idx))
    }

    /// Maps a flat result index `out_flat` to a flat `operand` index using StableHLO gather
    /// semantics, reading `start_indices` entries via `read_start_index`.
    pub fn map_output_index(
        &self,
        out_flat: usize,
        read_start_index: impl Fn(usize) -> isize,
    ) -> usize {
        let mut out_coord = vec![0usize; self.result_shape.len()];
        let mut rem = out_flat;
        for r in 0..self.result_shape.len() {
            let stride = self.result_strides[r];
            if let Some(q) = rem.checked_div(stride) {
                out_coord[r] = q;
                rem %= stride;
            } else {
                out_coord[r] = 0;
            }
        }

        let mut si_base_flat = 0usize;
        for (&rd, &sd) in self.result_batch_dims.iter().zip(self.si_batch_dims.iter()) {
            si_base_flat += out_coord[rd] * self.start_indices_strides[sd];
        }
        let ivd_stride = if self.index_vector_dim == self.start_indices_shape.len() {
            0
        } else {
            self.start_indices_strides[self.index_vector_dim]
        };

        let mut op_flat = 0usize;
        for (d, plan) in self.operand_dim_plans.iter().enumerate() {
            let mut coord = 0usize;
            if let Some(rd) = plan.batch_result_dim {
                coord += out_coord[rd];
            }
            if let Some((j, max_start)) = plan.start_index_pos {
                let si_flat = si_base_flat + j * ivd_stride;
                let raw = read_start_index(si_flat);
                coord += raw.clamp(0, max_start as isize) as usize;
            }
            if let Some(rd) = plan.offset_result_dim {
                coord += out_coord[rd];
            }
            op_flat += coord * self.operand_strides[d];
        }
        op_flat
    }
}

/// Helper to query function metadata from a `func.func` operation.
pub struct FuncView<'a> {
    pub op_id: OpId,
    pub sym_name: &'a str,
    pub function_type: Option<&'a Type>,
}

impl<'a> FuncView<'a> {
    pub fn from_op(module: &'a Module, op_id: OpId) -> Option<Self> {
        let op = module.ops.get(op_id)?;
        if !op.is_op("func", "func") {
            return None;
        }
        let sym_name = op.attributes.get("sym_name")?.as_str()?;
        let function_type = match op.attributes.get("function_type") {
            Some(Attribute::Type(ty)) => Some(ty),
            _ => None,
        };
        Some(Self {
            op_id,
            sym_name,
            function_type,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_mlir;

    #[test]
    fn test_shape_verify_error_includes_context_and_aggregates() {
        let src = concat!(
            "module @m {\n",
            "  func.func @main(%x: tensor<2x4xf32>) -> tensor<3x3xf32> {\n",
            "    %r1 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<3x3xf32> ",
            "loc(\"model.py\":99:4)\n",
            "    %r2 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<5x5xf32> ",
            "loc(\"model.py\":104:4)\n",
            "    func.return %r1 : tensor<3x3xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(src).expect("parse module with shape mismatches");
        let errors = verify_module_stablehlo_shapes(&module);
        assert_eq!(errors.len(), 2);
        assert_eq!(errors[0].func_name.as_deref(), Some("main"));
        assert_eq!(errors[0].ssa_result.as_deref(), Some("r1"));
        assert_eq!(errors[0].location.to_string(), "loc(\"model.py\":99:4)");
        assert_eq!(errors[1].ssa_result.as_deref(), Some("r2"));
        assert_eq!(errors[1].location.to_string(), "loc(\"model.py\":104:4)");

        let formatted = format_shape_verify_errors(&errors);
        assert!(formatted.contains("@main"));
        assert!(formatted.contains("%r1"));
        assert!(formatted.contains("loc(\"model.py\":99:4)"));
        assert!(formatted.contains("%r2"));
        assert!(formatted.contains("loc(\"model.py\":104:4)"));
    }

    #[test]
    fn test_gather_op_parses_all_dimension_and_batching_attributes() {
        let mlir = r#"
module @gather_full {
  func.func @main(%d: tensor<2x3x4xf32>, %i: tensor<2x5x1xi64>) -> tensor<2x5x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [2],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 2,
      slice_sizes = [1, 1, 4]
      : (tensor<2x3x4xf32>, tensor<2x5x1xi64>) -> tensor<2x5x4xf32>
    func.return %y : tensor<2x5x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse full gather");
        assert!(module.verify_strict().is_ok());
        let gather_op = module
            .ops
            .values()
            .find(|op| op.is_op("stablehlo", "gather"))
            .expect("find gather op");
        let parsed = StableHloOp::from_op(gather_op).expect("classify gather");
        match parsed {
            StableHloOp::Gather {
                offset_dims,
                collapsed_slice_dims,
                operand_batching_dims,
                start_indices_batching_dims,
                start_index_map,
                index_vector_dim,
                slice_sizes,
                ..
            } => {
                assert_eq!(offset_dims, vec![2]);
                assert_eq!(collapsed_slice_dims, vec![1]);
                assert_eq!(operand_batching_dims, vec![0]);
                assert_eq!(start_indices_batching_dims, vec![0]);
                assert_eq!(start_index_map, vec![1]);
                assert_eq!(index_vector_dim, Some(2));
                assert_eq!(slice_sizes, vec![1, 1, 4]);
            }
            other => panic!("expected StableHloOp::Gather, got {other:?}"),
        }

        let spec = ResolvedGatherSpec::from_module_op(&module, gather_op).expect("resolve spec");
        assert!(spec.is_contiguous_axis0_row_lookup().is_none());
    }

    #[test]
    fn test_gather_legacy_defaults_and_fast_path() {
        let mlir = r#"
module @gather_legacy {
  func.func @main(%d: tensor<5x4xf32>, %i: tensor<2x3xi64>) -> tensor<2x3x4xf32> {
    %y = "stablehlo.gather"(%d, %i) {slice_sizes = [1, 4]}
      : (tensor<5x4xf32>, tensor<2x3xi64>) -> tensor<2x3x4xf32>
    func.return %y : tensor<2x3x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse legacy gather");
        assert!(module.verify_strict().is_ok());
        let gather_op = module
            .ops
            .values()
            .find(|op| op.is_op("stablehlo", "gather"))
            .expect("find gather op");
        let spec = ResolvedGatherSpec::from_module_op(&module, gather_op).expect("resolve legacy");
        assert_eq!(spec.offset_dims, vec![2]);
        assert_eq!(spec.collapsed_slice_dims, vec![0]);
        assert_eq!(spec.start_index_map, vec![0]);
        assert_eq!(spec.index_vector_dim, 2);
        assert_eq!(spec.is_contiguous_axis0_row_lookup(), Some((5, 4, 6)));
    }

    #[test]
    fn test_gather_verifier_rejects_invalid_attribute_combinations() {
        let bad_cases: &[(&str, &str)] = &[
            (
                "offset_dims out of range",
                r#"
module @bad1 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [5], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [1, 4]
      : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "duplicate collapsed_slice_dims",
                r#"
module @bad2 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2x2xi64>) -> tensor<2xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [], collapsed_slice_dims = [0, 0],
      start_index_map = [0, 1], index_vector_dim = 1, slice_sizes = [1, 1]
      : (tensor<3x4xf32>, tensor<2x2xi64>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}"#,
            ),
            (
                "overlapping operand_batching_dims and collapsed_slice_dims",
                r#"
module @bad3 {
  func.func @main(%d: tensor<2x3x4xf32>, %i: tensor<2x5x1xi64>) -> tensor<2x5x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [2], collapsed_slice_dims = [0],
      operand_batching_dims = [0], start_indices_batching_dims = [0],
      start_index_map = [1], index_vector_dim = 2, slice_sizes = [1, 1, 4]
      : (tensor<2x3x4xf32>, tensor<2x5x1xi64>) -> tensor<2x5x4xf32>
    func.return %y : tensor<2x5x4xf32>
  }
}"#,
            ),
            (
                "start_index_map len mismatch",
                r#"
module @bad4 {
  func.func @main(%d: tensor<2x3x4xf32>, %i: tensor<5x2xi64>) -> tensor<5x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [0, 1],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [1, 1, 4]
      : (tensor<2x3x4xf32>, tensor<5x2xi64>) -> tensor<5x4xf32>
    func.return %y : tensor<5x4xf32>
  }
}"#,
            ),
            (
                "output shape mismatch",
                r#"
module @bad5 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x3xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [1, 4]
      : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x3xf32>
    func.return %y : tensor<2x3xf32>
  }
}"#,
            ),
            (
                "batching dim size mismatch",
                r#"
module @bad6 {
  func.func @main(%d: tensor<2x3x4xf32>, %i: tensor<3x5x1xi64>) -> tensor<3x5x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [2], collapsed_slice_dims = [1],
      operand_batching_dims = [0], start_indices_batching_dims = [0],
      start_index_map = [1], index_vector_dim = 2, slice_sizes = [1, 1, 4]
      : (tensor<2x3x4xf32>, tensor<3x5x1xi64>) -> tensor<3x5x4xf32>
    func.return %y : tensor<3x5x4xf32>
  }
}"#,
            ),
            (
                "zero slice_size on collapsed dim for non-empty result",
                r#"
module @bad7 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [0, 4]
      : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "empty operand with explicit zero slice_size for non-empty result",
                r#"
module @bad8 {
  func.func @main(%d: tensor<0x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [0, 4]
      : (tensor<0x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "empty operand with omitted slice_sizes for non-empty result",
                r#"
module @bad9 {
  func.func @main(%d: tensor<0x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = "stablehlo.gather"(%d, %i) {
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1
    } : (tensor<0x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "operand and result dtype mismatch",
                r#"
module @bad10 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xi32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [1, 4]
      : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x4xi32>
    func.return %y : tensor<2x4xi32>
  }
}"#,
            ),
            (
                "malformed offset_dims attribute type",
                r#"
module @bad11 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = "stablehlo.gather"(%d, %i) {
      offset_dims = "bad", collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = 1, slice_sizes = [1, 4]
    } : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
            (
                "malformed index_vector_dim attribute type",
                r#"
module @bad12 {
  func.func @main(%d: tensor<3x4xf32>, %i: tensor<2xi64>) -> tensor<2x4xf32> {
    %y = "stablehlo.gather"(%d, %i) {
      offset_dims = [1], collapsed_slice_dims = [0],
      start_index_map = [0], index_vector_dim = [1], slice_sizes = [1, 4]
    } : (tensor<3x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}"#,
            ),
        ];

        for &(label, src) in bad_cases {
            let module = parse_mlir(src).unwrap_or_else(|e| panic!("parse {label}: {e}"));
            let err = module
                .verify_strict()
                .expect_err(&format!("{label} must fail verify_strict"));
            assert!(
                err.to_string().contains("stablehlo.gather"),
                "{label} unexpected error: {err}"
            );
        }
    }

    #[test]
    fn test_gather_valid_zero_sized_batched_and_zero_stride_map() {
        let mlir = r#"
module @gather_empty_batched {
  func.func @main(%d: tensor<0x4xf32>, %i: tensor<0x1xi64>) -> tensor<0x4xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [1], collapsed_slice_dims = [],
      operand_batching_dims = [0], start_indices_batching_dims = [0],
      start_index_map = [1], index_vector_dim = 1, slice_sizes = [0, 4]
      : (tensor<0x4xf32>, tensor<0x1xi64>) -> tensor<0x4xf32>
    func.return %y : tensor<0x4xf32>
  }
}"#;
        let module = parse_mlir(mlir).expect("parse empty batched gather");
        assert!(module.verify_strict().is_ok());
        let gather_op = module
            .ops
            .values()
            .find(|op| op.is_op("stablehlo", "gather"))
            .expect("find gather op");
        let spec = ResolvedGatherSpec::from_module_op(&module, gather_op).expect("resolve spec");
        assert_eq!(spec.result_shape, vec![0, 4]);
        // Also ensure zero-stride leading dim in result_strides never divides by zero.
        let mid_empty = ResolvedGatherSpec::from_shapes_and_attrs(
            &[2, 3, 4],
            &[2, 0, 1],
            &[2, 0, 4],
            true,
            &[2],
            &[1],
            &[0],
            &[0],
            &[1],
            Some(2),
            Some(&[1, 1, 4]),
        )
        .expect("resolve mid-empty gather");
        assert_eq!(mid_empty.result_strides[0], 0);
        let _ = mid_empty.map_output_index(0, |_| 0);
    }
}
