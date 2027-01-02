//! Reference IR interpreter (`evaluate_module`, `evaluate_function`) and numerical verification /
//! pass bisection engine (`verify_module_numerics`, `bisect_module_snapshots`).

use crate::codegen::{
    BatchedDotGeneralDims, FusedLoopArg, ReduceWindowReducer, ReduceWindowSpec,
    batched_dot_general_dims, compute_strides, conv2d_params, norm_params,
    parse_fused_loop_chain_steps, reduce_window_general_plan, reverse_dimensions, rowwise_shape,
    scatter_update_kind, splat_f32_attr, tensor_len, tensor_shape_dims,
};
use crate::ir::{Attribute, DType, Dim, Module, OpId, Operation, Type, ValueId};
use crate::stablehlo::StableHloOp;
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};

const MAX_EVAL_CALL_DEPTH: usize = 64;
const MAX_WHILE_ITERS: usize = 1024;

/// Classification of a non-finite numerical mismatch between expected and actual elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonFiniteKind {
    /// One or both compared elements were `NaN`.
    Nan,
    /// One or both compared elements were infinite and did not match (`+Inf` vs `-Inf` or finite).
    Inf,
}

impl std::fmt::Display for NonFiniteKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Nan => f.write_str("NaN"),
            Self::Inf => f.write_str("Inf"),
        }
    }
}

/// Pinpoint diagnostic details for a failing (or worst) element comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NumericMismatchDetail {
    /// Zero-based index of the output tensor containing the element.
    pub output_index: usize,
    /// Zero-based flat element index within that output tensor.
    pub element_index: usize,
    /// Expected (baseline) element value.
    pub expected: f32,
    /// Actual (transformed) element value.
    pub actual: f32,
    /// Absolute difference (`|expected - actual|`, or `f32::INFINITY` for non-finite mismatches).
    pub abs_diff: f32,
    /// Non-finite mismatch cause (`NaN` vs `Inf`), if applicable.
    pub non_finite_kind: Option<NonFiniteKind>,
}

/// Numerical comparison report between two IR evaluations (e.g. before vs. after optimization).
#[derive(Debug, Clone)]
pub struct NumericVerificationReport {
    pub passed: bool,
    pub max_abs_diff: f32,
    pub max_rel_diff: f32,
    pub tolerance: f32,
    pub atol: f32,
    pub rtol: f32,
    pub num_outputs_checked: usize,
    /// Pinpoint details for the worst finite difference or first non-finite mismatch.
    pub worst_mismatch: Option<NumericMismatchDetail>,
}

impl NumericVerificationReport {
    /// Formats an actionable failure diagnostic message including tensor/element coordinates,
    /// expected vs. actual values, absolute difference, and any `NaN`/`Inf` mismatch cause.
    pub fn format_failure(&self) -> String {
        if let Some(m) = self.worst_mismatch {
            if let Some(kind) = m.non_finite_kind {
                format!(
                    "Numerical verification failed: non-finite {kind} mismatch at \
                     output[{}][{}] (expected={}, actual={}, abs_diff={:.6e})",
                    m.output_index, m.element_index, m.expected, m.actual, m.abs_diff
                )
            } else {
                format!(
                    "Numerical verification failed: max_abs_diff {:.6e} \
                     (max_rel_diff {:.6e}, atol {:.2e}, rtol {:.2e}) at \
                     output[{}][{}] (expected={}, actual={}, abs_diff={:.6e})",
                    self.max_abs_diff,
                    self.max_rel_diff,
                    self.atol,
                    self.rtol,
                    m.output_index,
                    m.element_index,
                    m.expected,
                    m.actual,
                    m.abs_diff
                )
            }
        } else {
            format!(
                "Numerical verification failed: max_abs_diff {:.6e} > tol {:.2e}",
                self.max_abs_diff, self.tolerance
            )
        }
    }
}

/// Generates deterministic synthetic inputs (`[-0.5, 0.5]` ramp) for a function's parameters.
pub fn generate_synthetic_inputs(module: &Module, fn_op_id: Option<OpId>) -> Result<Vec<Vec<f32>>> {
    let fns = module.functions();
    let target_fn = fn_op_id
        .or_else(|| fns.first().copied())
        .ok_or_else(|| anyhow!("Module contains no func.func to evaluate"))?;
    let fn_op = &module.ops[target_fn];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow!("Function has no body region"))?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow!("Function region has no entry block"))?;
    let block = &module.blocks[blk_id];

    let mut inputs = Vec::with_capacity(block.arguments.len());
    for (arg_idx, &arg_id) in block.arguments.iter().enumerate() {
        let len = tensor_len(module, arg_id);
        let vec: Vec<f32> = (0..len)
            .map(|i| {
                let raw = ((i * 7 + arg_idx * 13 + 3) % 19) as f32;
                (raw - 9.0) * 0.1
            })
            .collect();
        inputs.push(vec);
    }
    Ok(inputs)
}

/// Verifies that `before` and `after` modules produce numerically equivalent outputs
/// within `tolerance` on deterministic synthetic inputs.
pub fn verify_module_numerics(
    before: &Module,
    after: &Module,
    tolerance: f32,
) -> Result<NumericVerificationReport> {
    let inputs = generate_synthetic_inputs(before, None)?;
    let out_before = evaluate_module(before, &inputs)?;
    let out_after = evaluate_module(after, &inputs)?;
    compare_output_tensors(&out_before, &out_after, tolerance)
}

/// Compares two sets of evaluated output tensors using a single absolute tolerance and returns a
/// [`NumericVerificationReport`].
pub fn compare_output_tensors(
    out_before: &[Vec<f32>],
    out_after: &[Vec<f32>],
    tolerance: f32,
) -> Result<NumericVerificationReport> {
    compare_output_tensors_with_tol(out_before, out_after, tolerance, 0.0)
}

/// Compares two sets of evaluated output tensors using combined absolute (`atol`) and relative
/// (`rtol`) tolerances, checking `|a - b| <= atol + rtol * |b|` for every finite element pair
/// where `b` is the reference (`out_before`) and `a` is the candidate (`out_after`).
pub fn compare_output_tensors_with_tol(
    out_before: &[Vec<f32>],
    out_after: &[Vec<f32>],
    atol: f32,
    rtol: f32,
) -> Result<NumericVerificationReport> {
    if !atol.is_finite() || atol < 0.0 {
        bail!("Invalid absolute tolerance `atol`: {atol} (must be finite and >= 0)");
    }
    if !rtol.is_finite() || rtol < 0.0 {
        bail!("Invalid relative tolerance `rtol`: {rtol} (must be finite and >= 0)");
    }
    if out_before.len() != out_after.len() {
        return Err(anyhow!(
            "Output count mismatch: before={} vs after={}",
            out_before.len(),
            out_after.len()
        ));
    }

    let mut max_abs_diff = 0.0_f32;
    let mut max_rel_diff = 0.0_f32;
    let mut has_non_finite_mismatch = false;
    let mut within_tol = true;
    let mut checked = 0usize;
    let mut worst_mismatch: Option<NumericMismatchDetail> = None;
    let mut worst_violation_diff = -1.0_f32;

    for (out_idx, (before, after)) in out_before.iter().zip(out_after.iter()).enumerate() {
        if before.len() != after.len() {
            return Err(anyhow!(
                "Output tensor shape mismatch at output[{out_idx}]: \
                 before len={} vs after len={}",
                before.len(),
                after.len()
            ));
        }
        for (elem_idx, (&b, &a)) in before.iter().zip(after.iter()).enumerate() {
            if b.is_nan() || a.is_nan() {
                if !has_non_finite_mismatch {
                    worst_mismatch = Some(NumericMismatchDetail {
                        output_index: out_idx,
                        element_index: elem_idx,
                        expected: b,
                        actual: a,
                        abs_diff: f32::INFINITY,
                        non_finite_kind: Some(NonFiniteKind::Nan),
                    });
                }
                has_non_finite_mismatch = true;
                max_abs_diff = f32::INFINITY;
                max_rel_diff = f32::INFINITY;
            } else if (!b.is_finite() || !a.is_finite()) && b != a {
                if !has_non_finite_mismatch {
                    worst_mismatch = Some(NumericMismatchDetail {
                        output_index: out_idx,
                        element_index: elem_idx,
                        expected: b,
                        actual: a,
                        abs_diff: f32::INFINITY,
                        non_finite_kind: Some(NonFiniteKind::Inf),
                    });
                }
                has_non_finite_mismatch = true;
                max_abs_diff = f32::INFINITY;
                max_rel_diff = f32::INFINITY;
            } else if b.is_finite() && a.is_finite() {
                let abs_diff = (a - b).abs();
                let diff_f64 = (f64::from(a) - f64::from(b)).abs();
                let limit_f64 = f64::from(atol) + f64::from(rtol) * f64::from(b).abs();
                let elem_ok = diff_f64 <= limit_f64;
                if !elem_ok {
                    within_tol = false;
                }
                if !has_non_finite_mismatch {
                    if abs_diff > max_abs_diff {
                        max_abs_diff = abs_diff;
                    }
                    if b != 0.0 {
                        let rel_diff = abs_diff / b.abs();
                        if rel_diff > max_rel_diff {
                            max_rel_diff = rel_diff;
                        }
                    } else if !elem_ok {
                        max_rel_diff = f32::INFINITY;
                    }
                    if !elem_ok && abs_diff > worst_violation_diff {
                        worst_violation_diff = abs_diff;
                        worst_mismatch = Some(NumericMismatchDetail {
                            output_index: out_idx,
                            element_index: elem_idx,
                            expected: b,
                            actual: a,
                            abs_diff,
                            non_finite_kind: None,
                        });
                    } else if worst_violation_diff < 0.0
                        && (worst_mismatch.is_none() || abs_diff >= max_abs_diff)
                    {
                        worst_mismatch = Some(NumericMismatchDetail {
                            output_index: out_idx,
                            element_index: elem_idx,
                            expected: b,
                            actual: a,
                            abs_diff,
                            non_finite_kind: None,
                        });
                    }
                }
            }
            checked += 1;
        }
    }

    Ok(NumericVerificationReport {
        passed: !has_non_finite_mismatch && within_tol,
        max_abs_diff,
        max_rel_diff,
        tolerance: atol,
        atol,
        rtol,
        num_outputs_checked: checked,
        worst_mismatch,
    })
}

/// Extended numerical comparison report including RMSE, cosine similarity, and threshold checks.
#[derive(Debug, Clone)]
pub struct NumericDiffReport {
    /// Core element-wise tolerance comparison report (`atol`, `rtol`, `max_abs_diff`,
    /// `max_rel_diff`, `worst_mismatch`).
    pub verification: NumericVerificationReport,
    /// Root mean squared error across all compared output elements (`f64::INFINITY` on non-finite
    /// values).
    pub rmse: f64,
    /// Cosine similarity across flattened output elements (`1.0` for identical zero vectors, `0.0`
    /// for mismatched zero vectors, `f64::NAN` on non-finite values).
    pub cosine_similarity: f64,
    /// Optional minimum cosine similarity threshold (`cosine_similarity >= min_cosine`).
    pub min_cosine: Option<f64>,
    /// Optional maximum RMSE threshold (`rmse <= max_rmse`).
    pub max_rmse: Option<f64>,
    /// Whether `cosine_similarity` satisfied `min_cosine` (and all compared values were finite).
    pub cosine_passed: bool,
    /// Whether `rmse` satisfied `max_rmse` (and all compared values were finite).
    pub rmse_passed: bool,
    /// Overall pass status (`verification.passed && cosine_passed && rmse_passed`).
    pub passed: bool,
}

impl NumericDiffReport {
    /// Formats an actionable failure diagnostic describing which tolerance or metric checks
    /// failed.
    pub fn format_failure(&self) -> String {
        let mut reasons = Vec::new();
        if !self.verification.passed {
            reasons.push(self.verification.format_failure());
        }
        if !self.rmse_passed {
            if let Some(limit) = self.max_rmse {
                reasons.push(format!(
                    "RMSE {:.6e} exceeds max_rmse {:.2e}",
                    self.rmse, limit
                ));
            } else {
                reasons.push(format!("Non-finite RMSE ({:.6e})", self.rmse));
            }
        }
        if !self.cosine_passed {
            if let Some(limit) = self.min_cosine {
                reasons.push(format!(
                    "cosine_similarity {:.6} is below min_cosine {:.6}",
                    self.cosine_similarity, limit
                ));
            } else {
                reasons.push(format!(
                    "Non-finite cosine_similarity ({:.6})",
                    self.cosine_similarity
                ));
            }
        }
        if reasons.is_empty() {
            "Numeric diff failed".to_string()
        } else {
            reasons.join("; ")
        }
    }
}

/// Compares two sets of evaluated output tensors using `atol`/`rtol` tolerances together with
/// aggregate RMSE and cosine similarity metrics and optional `min_cosine` / `max_rmse` thresholds.
///
/// Zero-norm output vectors are defined to have cosine similarity `1.0` when both sides are zero
/// and `0.0` when only one side is zero. Any non-finite value (`NaN` or `Inf`) fails both
/// tolerance and metric checks.
pub fn compare_output_tensors_with_metrics(
    out_before: &[Vec<f32>],
    out_after: &[Vec<f32>],
    atol: f32,
    rtol: f32,
    min_cosine: Option<f64>,
    max_rmse: Option<f64>,
) -> Result<NumericDiffReport> {
    if let Some(mc) = min_cosine
        && (!mc.is_finite() || !(-1.0..=1.0).contains(&mc))
    {
        bail!(
            "Invalid minimum cosine similarity `min_cosine`: {mc} \
             (must be finite and in [-1.0, 1.0])"
        );
    }
    if let Some(mr) = max_rmse
        && (!mr.is_finite() || mr < 0.0)
    {
        bail!("Invalid maximum RMSE `max_rmse`: {mr} (must be finite and >= 0)");
    }

    let mut verification = compare_output_tensors_with_tol(out_before, out_after, atol, rtol)?;

    let mut sum_sq_err = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut total_elems = 0usize;
    let mut first_non_finite: Option<(usize, usize, f32, f32, NonFiniteKind)> = None;

    for (out_idx, (before, after)) in out_before.iter().zip(out_after.iter()).enumerate() {
        for (elem_idx, (&b, &a)) in before.iter().zip(after.iter()).enumerate() {
            total_elems += 1;
            if !b.is_finite() || !a.is_finite() {
                if first_non_finite.is_none() {
                    let kind = if b.is_nan() || a.is_nan() {
                        NonFiniteKind::Nan
                    } else {
                        NonFiniteKind::Inf
                    };
                    first_non_finite = Some((out_idx, elem_idx, b, a, kind));
                }
                continue;
            }
            let b64 = f64::from(b);
            let a64 = f64::from(a);
            let diff = a64 - b64;
            sum_sq_err += diff * diff;
            dot += b64 * a64;
            norm_b_sq += b64 * b64;
            norm_a_sq += a64 * a64;
        }
    }

    if let Some((out_idx, elem_idx, expected, actual, kind)) = first_non_finite {
        verification.passed = false;
        verification.max_abs_diff = f32::INFINITY;
        verification.max_rel_diff = f32::INFINITY;
        if verification
            .worst_mismatch
            .is_none_or(|m| m.non_finite_kind.is_none())
        {
            verification.worst_mismatch = Some(NumericMismatchDetail {
                output_index: out_idx,
                element_index: elem_idx,
                expected,
                actual,
                abs_diff: f32::INFINITY,
                non_finite_kind: Some(kind),
            });
        }
        return Ok(NumericDiffReport {
            verification,
            rmse: f64::INFINITY,
            cosine_similarity: f64::NAN,
            min_cosine,
            max_rmse,
            cosine_passed: false,
            rmse_passed: false,
            passed: false,
        });
    }

    let (rmse, cosine_similarity) = if total_elems == 0 {
        (0.0_f64, 1.0_f64)
    } else {
        let rmse_val = (sum_sq_err / (total_elems as f64)).sqrt();
        let cos_val = if sum_sq_err == 0.0 {
            1.0_f64
        } else {
            let norm_b = norm_b_sq.sqrt();
            let norm_a = norm_a_sq.sqrt();
            if norm_b == 0.0 && norm_a == 0.0 {
                1.0_f64
            } else if norm_b == 0.0 || norm_a == 0.0 {
                0.0_f64
            } else {
                (dot / (norm_b * norm_a)).clamp(-1.0, 1.0)
            }
        };
        (rmse_val, cos_val)
    };

    let rmse_passed = max_rmse.is_none_or(|limit| rmse <= limit);
    let cosine_passed = min_cosine.is_none_or(|limit| cosine_similarity >= limit);
    let passed = verification.passed && rmse_passed && cosine_passed;

    Ok(NumericDiffReport {
        verification,
        rmse,
        cosine_similarity,
        min_cosine,
        max_rmse,
        cosine_passed,
        rmse_passed,
        passed,
    })
}

/// Counts of nested subgraph executions whose internal intermediate tensors were not traced.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmittedSubgraphCounts {
    /// Number of `stablehlo.while` condition/body region evaluations skipped during tracing.
    pub while_regions: usize,
    /// Number of `stablehlo.case` branch region evaluations skipped during tracing.
    pub case_branches: usize,
    /// Number of `func.call` callee evaluations skipped during tracing.
    pub func_calls: usize,
}

impl OmittedSubgraphCounts {
    /// Returns the total number of skipped nested subgraph executions.
    pub const fn total(&self) -> usize {
        self.while_regions + self.case_branches + self.func_calls
    }

    /// Returns `true` if no nested subgraph executions were skipped.
    pub const fn is_empty(&self) -> bool {
        self.total() == 0
    }
}

/// Snapshot of an evaluated intermediate SSA tensor captured during interpreter execution.
#[derive(Debug, Clone, PartialEq)]
pub struct IntermediateTensorSnapshot {
    /// Formatted SSA value name (e.g. `"%0"` or `"%h1"`).
    pub ssa_name: String,
    /// Producing operation name (e.g. `"stablehlo.add"`).
    pub op_name: String,
    /// Tensor shape dimensions (e.g. `vec![2, 4]` for `tensor<2x4xf32>`, empty for scalar).
    pub shape: Vec<usize>,
    /// Element data type string (e.g. `"f32"`, `"bf16"`, `"i32"`).
    pub dtype: String,
    /// Number of elements in the evaluated tensor (`values.len()`).
    pub element_count: usize,
    /// Evaluated `f32` tensor elements.
    pub values: Vec<f32>,
}

/// Final outputs and ordered intermediate SSA tensor snapshots from function evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionTraceResult {
    /// Final return tensors produced by the function.
    pub outputs: Vec<Vec<f32>>,
    /// Intermediate SSA tensor snapshots recorded in topological execution order.
    pub intermediates: Vec<IntermediateTensorSnapshot>,
    /// Counts of nested subgraph executions skipped during tracing.
    pub omitted_subgraphs: OmittedSubgraphCounts,
}

/// Strategy used to align an intermediate tensor pair between baseline and candidate modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMatchKind {
    /// Matched by identical SSA value name.
    SsaName,
    /// Matched by fallback topological operator position (matching op name and element count).
    TopologicalOp,
}

impl std::fmt::Display for TensorMatchKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SsaName => f.write_str("ssa_name"),
            Self::TopologicalOp => f.write_str("topological_op"),
        }
    }
}

/// Which module side an unmatched intermediate tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorSide {
    /// Present only in the baseline module.
    Baseline,
    /// Present only in the candidate module.
    Candidate,
}

impl std::fmt::Display for TensorSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Baseline => f.write_str("baseline"),
            Self::Candidate => f.write_str("candidate"),
        }
    }
}

/// Metadata for an intermediate tensor that could not be aligned across modules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnmatchedTensorInfo {
    /// Module side containing this unmatched tensor (`baseline` or `candidate`).
    pub side: TensorSide,
    /// Zero-based topological execution index within that module.
    pub order_index: usize,
    /// Formatted SSA value name.
    pub ssa_name: String,
    /// Producing operator name.
    pub op_name: String,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Element data type string.
    pub dtype: String,
    /// Number of elements in the tensor.
    pub element_count: usize,
}

/// Per-tensor numerical comparison result for an aligned intermediate SSA tensor pair.
#[derive(Debug, Clone)]
pub struct IntermediateTensorDiff {
    /// Zero-based topological execution index in the baseline module.
    pub baseline_index: usize,
    /// Zero-based topological execution index in the candidate module.
    pub candidate_index: usize,
    /// Baseline SSA value name.
    pub ssa_name: String,
    /// Candidate SSA value name (may differ from `ssa_name` under topological fallback).
    pub candidate_ssa_name: String,
    /// Baseline producing operator name.
    pub op_name: String,
    /// Candidate producing operator name (may differ when an operator is rewritten or fused).
    pub candidate_op_name: String,
    /// Alignment strategy used to pair this tensor.
    pub match_kind: TensorMatchKind,
    /// Baseline tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Candidate tensor shape dimensions.
    pub candidate_shape: Vec<usize>,
    /// Baseline element data type string.
    pub dtype: String,
    /// Candidate element data type string.
    pub candidate_dtype: String,
    /// Shape or dtype mismatch diagnostic when baseline and candidate types differ.
    pub type_mismatch: Option<String>,
    /// Number of elements compared.
    pub element_count: usize,
    /// Full numerical diff metrics (`max_abs_diff`, `max_rel_diff`, `rmse`,
    /// `cosine_similarity`, `worst_mismatch`, and pass/fail status).
    pub report: NumericDiffReport,
}

/// Formats an MLIR-style tensor type string (e.g. `tensor<2x4xf32>` or `tensor<f32>`).
pub fn format_tensor_type_label(shape: &[usize], dtype: &str) -> String {
    if shape.is_empty() {
        format!("tensor<{dtype}>")
    } else {
        let dims = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{dims}x{dtype}>")
    }
}

fn describe_type_mismatch(
    base_shape: &[usize],
    base_dtype: &str,
    cand_shape: &[usize],
    cand_dtype: &str,
) -> Option<String> {
    let shape_diff = base_shape != cand_shape;
    let dtype_diff = base_dtype != cand_dtype;
    if !shape_diff && !dtype_diff {
        return None;
    }
    let expected = format_tensor_type_label(base_shape, base_dtype);
    let actual = format_tensor_type_label(cand_shape, cand_dtype);
    let kind = match (shape_diff, dtype_diff) {
        (true, true) => "shape and dtype mismatch",
        (true, false) => "shape mismatch",
        (false, true) => "dtype mismatch",
        (false, false) => return None,
    };
    Some(format!("{kind}: expected {expected}, got {actual}"))
}

impl IntermediateTensorDiff {
    /// Formats an actionable failure diagnostic identifying this tensor's SSA name,
    /// producing operator, element index, and metric, type, or non-finite failure reason.
    pub fn format_failure(&self) -> String {
        let ssa_label = if self.ssa_name == self.candidate_ssa_name {
            self.ssa_name.clone()
        } else {
            format!("{} (candidate {})", self.ssa_name, self.candidate_ssa_name)
        };
        let op_label = if self.op_name == self.candidate_op_name {
            self.op_name.clone()
        } else {
            format!("{} -> {}", self.op_name, self.candidate_op_name)
        };
        if let Some(type_err) = &self.type_mismatch {
            return format!("Intermediate tensor {ssa_label} (op `{op_label}`) failed: {type_err}");
        }
        if let Some(m) = self.report.verification.worst_mismatch
            && let Some(kind) = m.non_finite_kind
        {
            return format!(
                "Intermediate tensor {ssa_label} (op `{op_label}`) failed: \
                 non-finite {kind} at element[{}] (expected={}, actual={})",
                m.element_index, m.expected, m.actual
            );
        }
        format!(
            "Intermediate tensor {ssa_label} (op `{op_label}`) failed: {}",
            self.report.format_failure()
        )
    }
}

/// Summary of intermediate SSA tensor alignment and comparison across two evaluated functions.
#[derive(Debug, Clone)]
pub struct IntermediateDiffSummary {
    /// Per-tensor comparison results in baseline topological execution order.
    pub tensors: Vec<IntermediateTensorDiff>,
    /// First failing intermediate tensor in topological execution order, if any.
    pub first_mismatch: Option<IntermediateTensorDiff>,
    /// Intermediate tensors that could not be aligned (e.g. from fused or eliminated ops).
    pub unmatched_tensors: Vec<UnmatchedTensorInfo>,
    /// Global alignment failure diagnostic (e.g. zero aligned tensors with unmatched tensors).
    pub alignment_failure: Option<String>,
    /// Whether comparison halted early due to `stop_on_first_mismatch`.
    pub stopped_early: bool,
    /// Whether all compared intermediate tensors passed tolerance and metric checks.
    pub passed: bool,
}

/// Aligns and compares intermediate SSA tensor snapshots from baseline and candidate evaluations.
///
/// Alignment matches identical SSA names first (detecting shape or dtype drift as a failing
/// mismatch), then falls back to monotonic topological operator position matching (`op_name`,
/// `shape`, `dtype`, and `element_count`) for cross-format comparisons where SSA names differ.
/// Any remaining tensors from either side are recorded in
/// [`IntermediateDiffSummary::unmatched_tensors`]. If zero tensors align while unmatched tensors
/// exist, [`IntermediateDiffSummary::passed`] is `false` with an alignment failure diagnostic.
pub fn compare_intermediate_tensors(
    baseline: &[IntermediateTensorSnapshot],
    candidate: &[IntermediateTensorSnapshot],
    atol: f32,
    rtol: f32,
    min_cosine: Option<f64>,
    max_rmse: Option<f64>,
    stop_on_first_mismatch: bool,
) -> Result<IntermediateDiffSummary> {
    // Validate tolerance and metric thresholds upfront even if no tensors match.
    let _ = compare_output_tensors_with_metrics(&[], &[], atol, rtol, min_cosine, max_rmse)?;

    let mut base_used = vec![false; baseline.len()];
    let mut cand_used = vec![false; candidate.len()];
    let mut matched_pairs: Vec<(usize, usize, TensorMatchKind)> = Vec::new();

    // Pass 1: exact SSA name match (preferring identical shape/dtype, then matching element
    // count, then any unused candidate with the same SSA name so type/shape drift fails loudly).
    let mut cand_by_name: HashMap<&str, VecDeque<usize>> = HashMap::new();
    for (j, snap) in candidate.iter().enumerate() {
        cand_by_name
            .entry(snap.ssa_name.as_str())
            .or_default()
            .push_back(j);
    }
    for (i, base_snap) in baseline.iter().enumerate() {
        if let Some(queue) = cand_by_name.get_mut(base_snap.ssa_name.as_str()) {
            let pos = queue
                .iter()
                .position(|&j| {
                    !cand_used[j]
                        && candidate[j].shape == base_snap.shape
                        && candidate[j].dtype == base_snap.dtype
                        && candidate[j].element_count == base_snap.element_count
                })
                .or_else(|| {
                    queue.iter().position(|&j| {
                        !cand_used[j] && candidate[j].element_count == base_snap.element_count
                    })
                })
                .or_else(|| queue.iter().position(|&j| !cand_used[j]));
            if let Some(pos) = pos
                && let Some(j) = queue.remove(pos)
            {
                base_used[i] = true;
                cand_used[j] = true;
                matched_pairs.push((i, j, TensorMatchKind::SsaName));
            }
        }
    }

    // Pass 2: fallback topological operator position match (op_name + shape + dtype + len).
    let mut cand_cursor = 0usize;
    for (i, base_snap) in baseline.iter().enumerate() {
        if base_used[i] {
            continue;
        }
        let found = (cand_cursor..candidate.len()).find(|&j| {
            !cand_used[j]
                && candidate[j].op_name == base_snap.op_name
                && candidate[j].element_count == base_snap.element_count
                && candidate[j].shape == base_snap.shape
                && candidate[j].dtype == base_snap.dtype
        });
        if let Some(j) = found {
            base_used[i] = true;
            cand_used[j] = true;
            cand_cursor = j + 1;
            matched_pairs.push((i, j, TensorMatchKind::TopologicalOp));
        }
    }

    // Preserve baseline topological execution order.
    matched_pairs.sort_by_key(|&(base_idx, _, _)| base_idx);

    let mut unmatched_tensors = Vec::new();
    for (i, snap) in baseline.iter().enumerate() {
        if !base_used[i] {
            unmatched_tensors.push(UnmatchedTensorInfo {
                side: TensorSide::Baseline,
                order_index: i,
                ssa_name: snap.ssa_name.clone(),
                op_name: snap.op_name.clone(),
                shape: snap.shape.clone(),
                dtype: snap.dtype.clone(),
                element_count: snap.element_count,
            });
        }
    }
    for (j, snap) in candidate.iter().enumerate() {
        if !cand_used[j] {
            unmatched_tensors.push(UnmatchedTensorInfo {
                side: TensorSide::Candidate,
                order_index: j,
                ssa_name: snap.ssa_name.clone(),
                op_name: snap.op_name.clone(),
                shape: snap.shape.clone(),
                dtype: snap.dtype.clone(),
                element_count: snap.element_count,
            });
        }
    }

    let mut tensors = Vec::with_capacity(matched_pairs.len());
    let mut first_mismatch: Option<IntermediateTensorDiff> = None;
    let mut stopped_early = false;

    for (pair_idx, &(base_idx, cand_idx, match_kind)) in matched_pairs.iter().enumerate() {
        let base_snap = &baseline[base_idx];
        let cand_snap = &candidate[cand_idx];
        let mut type_mismatch = describe_type_mismatch(
            &base_snap.shape,
            &base_snap.dtype,
            &cand_snap.shape,
            &cand_snap.dtype,
        );
        let mut report = if base_snap.values.len() == cand_snap.values.len() {
            compare_output_tensors_with_metrics(
                std::slice::from_ref(&base_snap.values),
                std::slice::from_ref(&cand_snap.values),
                atol,
                rtol,
                min_cosine,
                max_rmse,
            )?
        } else {
            if type_mismatch.is_none() {
                type_mismatch = Some(format!(
                    "element count mismatch: expected {}, got {}",
                    base_snap.values.len(),
                    cand_snap.values.len()
                ));
            }
            NumericDiffReport {
                verification: NumericVerificationReport {
                    max_abs_diff: 0.0,
                    max_rel_diff: 0.0,
                    tolerance: atol,
                    atol,
                    rtol,
                    passed: false,
                    num_outputs_checked: 0,
                    worst_mismatch: None,
                },
                rmse: 0.0,
                cosine_similarity: 0.0,
                min_cosine,
                max_rmse,
                cosine_passed: false,
                rmse_passed: false,
                passed: false,
            }
        };
        if type_mismatch.is_some() {
            report.passed = false;
        }
        let diff = IntermediateTensorDiff {
            baseline_index: base_idx,
            candidate_index: cand_idx,
            ssa_name: base_snap.ssa_name.clone(),
            candidate_ssa_name: cand_snap.ssa_name.clone(),
            op_name: base_snap.op_name.clone(),
            candidate_op_name: cand_snap.op_name.clone(),
            match_kind,
            shape: base_snap.shape.clone(),
            candidate_shape: cand_snap.shape.clone(),
            dtype: base_snap.dtype.clone(),
            candidate_dtype: cand_snap.dtype.clone(),
            type_mismatch,
            element_count: base_snap.element_count,
            report,
        };
        let failed = !diff.report.passed;
        if failed && first_mismatch.is_none() {
            first_mismatch = Some(diff.clone());
        }
        tensors.push(diff);
        if failed && stop_on_first_mismatch {
            stopped_early = pair_idx + 1 < matched_pairs.len();
            break;
        }
    }

    let alignment_failure = (!baseline.is_empty() && !candidate.is_empty() && tensors.is_empty())
        .then(|| {
            let baseline_unmatched = unmatched_tensors
                .iter()
                .filter(|u| u.side == TensorSide::Baseline)
                .count();
            let candidate_unmatched = unmatched_tensors
                .iter()
                .filter(|u| u.side == TensorSide::Candidate)
                .count();
            format!(
                "Zero intermediate tensors aligned between baseline and candidate \
                 ({baseline_unmatched} baseline unmatched, {candidate_unmatched} candidate \
                 unmatched)"
            )
        });

    let passed = first_mismatch.is_none() && alignment_failure.is_none();
    Ok(IntermediateDiffSummary {
        tensors,
        first_mismatch,
        unmatched_tensors,
        alignment_failure,
        stopped_early,
        passed,
    })
}

/// Numerical verification result for a single step in [`bisect_module_snapshots`].
#[derive(Debug, Clone)]
pub struct BisectStep {
    /// Step index (`0..`).
    pub step_index: usize,
    /// Pass name executed at this step.
    pub pass_name: String,
    /// Maximum absolute numerical difference against the baseline `Module`.
    pub max_abs_diff: f32,
    /// Whether this step stayed within `tolerance`.
    pub passed: bool,
}

/// Complete bisection report across a sequence of pass snapshots.
#[derive(Debug, Clone)]
pub struct BisectReport {
    /// Per-step numerical comparison results.
    pub steps: Vec<BisectStep>,
    /// Name of the first pass that exceeded `tolerance`, if any.
    pub first_failing_pass: Option<String>,
}

/// Evaluates a sequence of `(pass_name, module_snapshot)` pairs against `baseline` to pinpoint
/// the exact pass where numerical drift exceeds `tolerance`.
///
/// Evaluates `baseline` once up front and reuses its reference output across all snapshots.
pub fn bisect_module_snapshots(
    baseline: &Module,
    snapshots: &[(String, Module)],
    tolerance: f32,
) -> Result<BisectReport> {
    let inputs = generate_synthetic_inputs(baseline, None)?;
    let out_base = evaluate_module(baseline, &inputs)?;
    let mut steps = Vec::with_capacity(snapshots.len());
    let mut first_failing_pass = None;
    for (idx, (pass_name, snap)) in snapshots.iter().enumerate() {
        let out_snap = evaluate_module(snap, &inputs)?;
        let rep = compare_output_tensors(&out_base, &out_snap, tolerance)?;
        if !rep.passed && first_failing_pass.is_none() {
            first_failing_pass = Some(pass_name.clone());
        }
        steps.push(BisectStep {
            step_index: idx,
            pass_name: pass_name.clone(),
            max_abs_diff: rep.max_abs_diff,
            passed: rep.passed,
        });
    }
    Ok(BisectReport {
        steps,
        first_failing_pass,
    })
}

/// Evaluates the entry function of `module` with the given `inputs` and returns its output tensors.
pub fn evaluate_module(module: &Module, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let fns = module.functions();
    let fn_op_id = *fns
        .first()
        .ok_or_else(|| anyhow!("No func.func in module"))?;
    evaluate_function(module, fn_op_id, inputs)
}

/// Evaluates the first `func.func` in `module` while recording per-operator timings in `profiler`.
pub fn evaluate_module_profiled(
    module: &Module,
    inputs: &[Vec<f32>],
    profiler: &mut crate::codegen::OpProfiler,
) -> Result<Vec<Vec<f32>>> {
    let fns = module.functions();
    let fn_op_id = *fns
        .first()
        .ok_or_else(|| anyhow!("No func.func in module"))?;
    evaluate_function_profiled(module, fn_op_id, inputs, profiler)
}

/// Evaluates a specific `func.func` operation in `module`.
pub fn evaluate_function(
    module: &Module,
    fn_op_id: OpId,
    inputs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    evaluate_function_inner(module, fn_op_id, inputs, 0, None, None)
}

#[derive(Default)]
struct TraceCollector {
    snapshots: Vec<IntermediateTensorSnapshot>,
    omitted_subgraphs: OmittedSubgraphCounts,
}

/// Evaluates a specific `func.func` operation in `module`, recording ordered intermediate SSA
/// tensor snapshots alongside the final return outputs.
pub fn evaluate_function_with_trace(
    module: &Module,
    fn_op_id: OpId,
    inputs: &[Vec<f32>],
) -> Result<FunctionTraceResult> {
    let mut trace = TraceCollector::default();
    let outputs = evaluate_function_inner(module, fn_op_id, inputs, 0, None, Some(&mut trace))?;
    Ok(FunctionTraceResult {
        outputs,
        intermediates: trace.snapshots,
        omitted_subgraphs: trace.omitted_subgraphs,
    })
}

/// Evaluates a specific `func.func` operation in `module`, recording per-operator wall-clock
/// timings, execution counts, and start timestamps into `profiler`.
pub fn evaluate_function_profiled(
    module: &Module,
    fn_op_id: OpId,
    inputs: &[Vec<f32>],
    profiler: &mut crate::codegen::OpProfiler,
) -> Result<Vec<Vec<f32>>> {
    evaluate_function_inner(module, fn_op_id, inputs, 0, Some(profiler), None)
}

fn evaluate_function_inner(
    module: &Module,
    fn_op_id: OpId,
    inputs: &[Vec<f32>],
    depth: usize,
    profiler: Option<&mut crate::codegen::OpProfiler>,
    trace: Option<&mut TraceCollector>,
) -> Result<Vec<Vec<f32>>> {
    let fn_op = &module.ops[fn_op_id];
    let reg_id = fn_op.regions[0];
    let blk_id = module.regions[reg_id].blocks[0];
    let block = &module.blocks[blk_id];

    if inputs.len() != block.arguments.len() {
        return Err(anyhow!(
            "Expected {} inputs, got {}",
            block.arguments.len(),
            inputs.len()
        ));
    }

    let mut env: HashMap<ValueId, Vec<f32>> = HashMap::new();
    let mut q_env: HashMap<ValueId, Vec<i8>> = HashMap::new();
    evaluate_region(
        module, reg_id, inputs, &mut env, &mut q_env, depth, profiler, trace,
    )
}

fn format_value_name(module: &Module, vid: ValueId) -> String {
    module.values[vid]
        .ssa_name
        .as_deref()
        .map_or_else(|| format!("{vid:?}"), |name| format!("%{name}"))
}

fn extract_value_shape_and_dtype(
    module: &Module,
    vid: ValueId,
    fallback_len: usize,
) -> (Vec<usize>, String) {
    match &module.values[vid].ty {
        Type::Tensor(t) => {
            let shape = t
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n >= 0 => *n as usize,
                    _ => 1,
                })
                .collect();
            (shape, t.dtype.to_string())
        }
        Type::Scalar(d) => (Vec::new(), d.to_string()),
        _ => (vec![fallback_len], "unknown".to_string()),
    }
}

fn record_trace_snapshot(
    trace: &mut Option<&mut TraceCollector>,
    module: &Module,
    op: &Operation,
    res_id: ValueId,
    env: &HashMap<ValueId, Vec<f32>>,
) {
    if let Some(collector) = trace.as_deref_mut()
        && let Some(values) = env.get(&res_id)
    {
        let (shape, dtype) = extract_value_shape_and_dtype(module, res_id, values.len());
        collector.snapshots.push(IntermediateTensorSnapshot {
            ssa_name: format_value_name(module, res_id),
            op_name: op.name.to_string(),
            shape,
            dtype,
            element_count: values.len(),
            values: values.clone(),
        });
    }
}

fn record_op_trace_snapshots(
    trace: &mut Option<&mut TraceCollector>,
    module: &Module,
    op: &Operation,
    env: &HashMap<ValueId, Vec<f32>>,
) {
    for &res_id in &op.results {
        record_trace_snapshot(trace, module, op, res_id, env);
    }
}

#[expect(clippy::too_many_arguments)]
fn evaluate_region(
    module: &Module,
    reg_id: crate::ir::RegionId,
    inputs: &[Vec<f32>],
    env: &mut HashMap<ValueId, Vec<f32>>,
    q_env: &mut HashMap<ValueId, Vec<i8>>,
    depth: usize,
    mut profiler: Option<&mut crate::codegen::OpProfiler>,
    mut trace: Option<&mut TraceCollector>,
) -> Result<Vec<Vec<f32>>> {
    let blk_id = module.regions[reg_id].blocks[0];
    let block = &module.blocks[blk_id];

    for (&arg_id, inp) in block.arguments.iter().zip(inputs.iter()) {
        env.insert(arg_id, inp.clone());
    }

    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") || op.is_op("stablehlo", "return") {
            let mut outs = Vec::with_capacity(op.operands.len());
            for &ret_val in &op.operands {
                let v = env.get(&ret_val).cloned().ok_or_else(|| {
                    anyhow!(
                        "Missing SSA value `{}` for `{}` return operand",
                        format_value_name(module, ret_val),
                        op.name
                    )
                })?;
                outs.push(v);
            }
            return Ok(outs);
        }

        if op.is_op("stablehlo", "while") && op.regions.len() >= 2 {
            let cond_reg = op.regions[0];
            let body_reg = op.regions[1];
            let mut state: Vec<Vec<f32>> = op
                .operands
                .iter()
                .map(|&v| {
                    env.get(&v).cloned().ok_or_else(|| {
                        anyhow!(
                            "Missing SSA value `{}` for `stablehlo.while` operand",
                            format_value_name(module, v)
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut terminated = false;
            for _step in 0..MAX_WHILE_ITERS {
                if let Some(collector) = trace.as_deref_mut() {
                    collector.omitted_subgraphs.while_regions += 1;
                }
                let cond_out = evaluate_region(
                    module,
                    cond_reg,
                    &state,
                    env,
                    q_env,
                    depth,
                    profiler.as_deref_mut(),
                    None,
                )?;
                let keep_going = cond_out
                    .first()
                    .and_then(|v| v.first())
                    .is_some_and(|&c| c > 0.5);
                if !keep_going {
                    terminated = true;
                    break;
                }
                if let Some(collector) = trace.as_deref_mut() {
                    collector.omitted_subgraphs.while_regions += 1;
                }
                state = evaluate_region(
                    module,
                    body_reg,
                    &state,
                    env,
                    q_env,
                    depth,
                    profiler.as_deref_mut(),
                    None,
                )?;
            }
            if !terminated {
                bail!("stablehlo.while exceeded maximum iteration limit ({MAX_WHILE_ITERS})");
            }
            for (&res_id, vec_val) in op.results.iter().zip(state) {
                env.insert(res_id, vec_val);
                record_trace_snapshot(&mut trace, module, op, res_id, env);
            }
            continue;
        }

        if op.is_op("stablehlo", "case") && !op.regions.is_empty() && !op.operands.is_empty() {
            let idx_val = env
                .get(&op.operands[0])
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let branch_idx = if idx_val < 0.0 {
                op.regions.len() - 1
            } else {
                (idx_val.round() as usize).min(op.regions.len() - 1)
            };
            if let Some(collector) = trace.as_deref_mut() {
                collector.omitted_subgraphs.case_branches += 1;
            }
            let branch_outs = evaluate_region(
                module,
                op.regions[branch_idx],
                &[],
                env,
                q_env,
                depth,
                profiler.as_deref_mut(),
                None,
            )?;
            for (&res_id, vec_val) in op.results.iter().zip(branch_outs) {
                env.insert(res_id, vec_val);
                record_trace_snapshot(&mut trace, module, op, res_id, env);
            }
            continue;
        }

        if op.is_op("func", "call") {
            let callee_sym = op
                .attributes
                .get("callee")
                .and_then(|a| a.as_str())
                .unwrap_or("");
            if let Some(callee_id) = module.functions().into_iter().find(|&fid| {
                module.ops[fid]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    == Some(callee_sym)
            }) {
                if depth >= MAX_EVAL_CALL_DEPTH {
                    bail!(
                        "Evaluator exceeded maximum call depth ({MAX_EVAL_CALL_DEPTH}) calling \
                         `@{callee_sym}`"
                    );
                }
                let call_args: Vec<Vec<f32>> = op
                    .operands
                    .iter()
                    .map(|&v| env.get(&v).cloned().unwrap_or_default())
                    .collect();
                if let Some(collector) = trace.as_deref_mut() {
                    collector.omitted_subgraphs.func_calls += 1;
                }
                let call_outs = evaluate_function_inner(
                    module,
                    callee_id,
                    &call_args,
                    depth + 1,
                    profiler.as_deref_mut(),
                    None,
                )?;
                for (&res_id, out_vec) in op.results.iter().zip(call_outs) {
                    env.insert(res_id, out_vec);
                    record_trace_snapshot(&mut trace, module, op, res_id, env);
                }
                continue;
            }
        }

        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_len = tensor_len(module, res_val);

        if op.is_op("stablehlo", "constant") {
            if env.contains_key(&res_val) {
                continue;
            }
            let t_ty = module.values[res_val]
                .ty
                .as_tensor()
                .ok_or_else(|| anyhow!("constant without tensor type"))?;
            let Some(val_attr) = op.attributes.get("value") else {
                bail!(
                    "Missing `value` attribute on `stablehlo.constant` defining `{}`",
                    format_value_name(module, res_val)
                );
            };
            if let DType::QuantUniform {
                scale, zero_point, ..
            } = &t_ty.dtype
            {
                let resolved = module.tensor_store.try_resolve_i8_attr(val_attr, res_len)?;
                if resolved.is_none()
                    && let Attribute::TensorRef { key, .. } = val_attr
                {
                    bail!("Unresolved external weight resource `{key}`");
                }
                let Some(q_vals) = resolved else {
                    bail!(
                        "Unsupported `value` attribute on quantized `stablehlo.constant` \
                         defining `{}`: {val_attr:?}",
                        format_value_name(module, res_val)
                    );
                };
                let sc = scale.parse::<f32>().unwrap_or(1.0);
                let zp = *zero_point;
                let deq: Vec<f32> = q_vals
                    .iter()
                    .map(|&q| (i32::from(q) - zp as i32) as f32 * sc)
                    .collect();
                q_env.insert(res_val, q_vals);
                env.insert(res_val, deq);
            } else {
                let resolved = module
                    .tensor_store
                    .try_resolve_f32_attr(val_attr, res_len)?;
                if resolved.is_none()
                    && let Attribute::TensorRef { key, .. } = val_attr
                {
                    bail!("Unresolved external weight resource `{key}`");
                }
                let Some(vals) =
                    resolved.or_else(|| splat_f32_attr(val_attr).map(|s| vec![s; res_len]))
                else {
                    bail!(
                        "Unsupported `value` attribute on `stablehlo.constant` defining `{}`: \
                         {val_attr:?}",
                        format_value_name(module, res_val)
                    );
                };
                env.insert(res_val, vals);
            }
            record_op_trace_snapshots(&mut trace, module, op, env);
            continue;
        }

        if op.is_op("stablehlo", "uniform_dequantize") {
            let t0 = profiler.as_ref().map(|_| std::time::Instant::now());
            let src_val = op.operands[0];
            let (scale, zp) = match module.values[src_val].ty.as_tensor().map(|t| &t.dtype) {
                Some(DType::QuantUniform {
                    scale, zero_point, ..
                }) => (scale.parse::<f32>().unwrap_or(1.0), *zero_point),
                _ => (1.0, 0),
            };
            let q_src = q_env
                .get(&src_val)
                .cloned()
                .unwrap_or_else(|| vec![0; res_len]);
            let deq: Vec<f32> = q_src
                .into_iter()
                .map(|q| (i32::from(q) - zp as i32) as f32 * scale)
                .collect();
            env.insert(res_val, deq);
            record_op_trace_snapshots(&mut trace, module, op, env);
            if let (Some(prof), Some(start)) = (profiler.as_deref_mut(), t0) {
                prof.record(module, op_id, start, start.elapsed().as_secs_f64() * 1e9);
            }
            continue;
        }

        if let Some(prof) = profiler.as_deref_mut() {
            let t0 = std::time::Instant::now();
            eval_stablehlo_op(module, op_id, res_val, res_len, env)?;
            prof.record(module, op_id, t0, t0.elapsed().as_secs_f64() * 1e9);
        } else {
            eval_stablehlo_op(module, op_id, res_val, res_len, env)?;
        }
        record_op_trace_snapshots(&mut trace, module, op, env);
    }

    Ok(Vec::new())
}

fn eval_stablehlo_op(
    module: &Module,
    op_id: OpId,
    res_val: ValueId,
    res_len: usize,
    env: &mut HashMap<ValueId, Vec<f32>>,
) -> Result<()> {
    let op = &module.ops[op_id];
    let prologue_op = op
        .attributes
        .get("castforge.prologue_op")
        .and_then(|a| a.as_str());
    let first_opnd = op.operands.first().copied();
    let get_v = |vid: ValueId| -> Result<Cow<'_, [f32]>> {
        let slice = env.get(&vid).map(Vec::as_slice).ok_or_else(|| {
            anyhow!(
                "Missing SSA value `{}` while evaluating `{}`",
                format_value_name(module, vid),
                op.name
            )
        })?;
        if Some(vid) == first_opnd
            && let Some(p_op) = prologue_op
        {
            let transformed: Vec<f32> = slice
                .iter()
                .map(|&x| match p_op {
                    "negate" => -x,
                    "abs" => x.abs(),
                    "tanh" => x.tanh(),
                    "exponential" => x.exp(),
                    "log" => x.ln(),
                    "sqrt" => x.sqrt(),
                    "rsqrt" => 1.0 / x.sqrt(),
                    "logistic" => 1.0 / (1.0 + (-x).exp()),
                    "round_nearest_even" => x.round_ties_even(),
                    "floor" => x.floor(),
                    "ceil" => x.ceil(),
                    _ => x,
                })
                .collect();
            return Ok(Cow::Owned(transformed));
        }
        Ok(Cow::Borrowed(slice))
    };

    if op.is_op("stablehlo", "log") && !op.operands.is_empty() {
        let out: Vec<f32> = get_v(op.operands[0])?.iter().map(|&x| x.ln()).collect();
        env.insert(res_val, out);
        return Ok(());
    }
    let hlo_opt = StableHloOp::from_op(op).or_else(|| {
        (op.name.dialect == "castforge").then(|| StableHloOp::Composite {
            name: format!("castforge.{}", op.name.name),
            decomposition: String::new(),
            inputs: op.operands.to_vec(),
            results: op.results.to_vec(),
        })
    });
    let Some(hlo) = hlo_opt else {
        bail!("Unsupported operation `{}` in reference evaluator", op.name);
    };

    let eval_bin = |lhs: ValueId, rhs: ValueId, f: fn(f32, f32) -> f32| -> Result<Vec<f32>> {
        let va = get_v(lhs)?;
        let vb = get_v(rhs)?;
        let la = va.len().max(1);
        let lb = vb.len().max(1);
        Ok((0..res_len)
            .map(|i| {
                let a = va.get(i % la).copied().unwrap_or(0.0);
                let b = vb.get(i % lb).copied().unwrap_or(0.0);
                f(a, b)
            })
            .collect())
    };

    let out: Vec<f32> = match hlo {
        StableHloOp::Add { lhs, rhs, .. } => eval_bin(lhs, rhs, |a, b| a + b)?,
        StableHloOp::Subtract { lhs, rhs, .. } => eval_bin(lhs, rhs, |a, b| a - b)?,
        StableHloOp::Multiply { lhs, rhs, .. } => eval_bin(lhs, rhs, |a, b| a * b)?,
        StableHloOp::Divide { lhs, rhs, .. } => eval_bin(lhs, rhs, |a, b| a / b)?,
        StableHloOp::Maximum { lhs, rhs, .. } => eval_bin(lhs, rhs, f32::max)?,
        StableHloOp::Minimum { lhs, rhs, .. } => eval_bin(lhs, rhs, f32::min)?,
        StableHloOp::Exp { operand, .. } => get_v(operand)?.iter().map(|&x| x.exp()).collect(),
        StableHloOp::Tanh { operand, .. } => get_v(operand)?.iter().map(|&x| x.tanh()).collect(),
        StableHloOp::Rsqrt { operand, .. } => {
            get_v(operand)?.iter().map(|&x| 1.0 / x.sqrt()).collect()
        }
        StableHloOp::Sqrt { operand, .. } => get_v(operand)?.iter().map(|&x| x.sqrt()).collect(),
        StableHloOp::Log { operand, .. } => get_v(operand)?.iter().map(|&x| x.ln()).collect(),
        StableHloOp::Sine { operand, .. } => get_v(operand)?.iter().map(|&x| x.sin()).collect(),
        StableHloOp::Cosine { operand, .. } => get_v(operand)?.iter().map(|&x| x.cos()).collect(),
        StableHloOp::Abs { operand, .. } => get_v(operand)?.iter().map(|&x| x.abs()).collect(),
        StableHloOp::Negate { operand, .. } => get_v(operand)?.iter().map(|&x| -x).collect(),
        StableHloOp::Logistic { operand, .. } => get_v(operand)?
            .iter()
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect(),
        StableHloOp::RoundNearestEven { operand, .. } => get_v(operand)?
            .iter()
            .copied()
            .map(f32::round_ties_even)
            .collect(),
        StableHloOp::Floor { operand, .. } => {
            get_v(operand)?.iter().copied().map(f32::floor).collect()
        }
        StableHloOp::Ceil { operand, .. } => {
            get_v(operand)?.iter().copied().map(f32::ceil).collect()
        }
        StableHloOp::Not { operand, result } => {
            let is_bool = matches!(
                module.values[result].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            get_v(operand)?
                .iter()
                .map(|&x| {
                    if is_bool {
                        if x == 0.0 { 1.0 } else { 0.0 }
                    } else {
                        (!(x as i32)) as f32
                    }
                })
                .collect()
        }
        StableHloOp::And { lhs, rhs, result } => {
            let is_bool = matches!(
                module.values[result].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            if is_bool {
                eval_bin(
                    lhs,
                    rhs,
                    |a, b| {
                        if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 }
                    },
                )?
            } else {
                eval_bin(lhs, rhs, |a, b| ((a as i32) & (b as i32)) as f32)?
            }
        }
        StableHloOp::Or { lhs, rhs, result } => {
            let is_bool = matches!(
                module.values[result].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            if is_bool {
                eval_bin(
                    lhs,
                    rhs,
                    |a, b| {
                        if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 }
                    },
                )?
            } else {
                eval_bin(lhs, rhs, |a, b| ((a as i32) | (b as i32)) as f32)?
            }
        }
        StableHloOp::Xor { lhs, rhs, result } => {
            let is_bool = matches!(
                module.values[result].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            if is_bool {
                eval_bin(
                    lhs,
                    rhs,
                    |a, b| {
                        if (a != 0.0) != (b != 0.0) { 1.0 } else { 0.0 }
                    },
                )?
            } else {
                eval_bin(lhs, rhs, |a, b| ((a as i32) ^ (b as i32)) as f32)?
            }
        }
        StableHloOp::Power { lhs, rhs, .. } => eval_bin(lhs, rhs, f32::powf)?,
        StableHloOp::Clamp {
            min, operand, max, ..
        } => {
            let mn = get_v(min)?;
            let x = get_v(operand)?;
            let mx = get_v(max)?;
            (0..res_len)
                .map(|i| {
                    let lo = mn.get(i).or_else(|| mn.first()).copied().unwrap_or(0.0);
                    let hi = mx.get(i).or_else(|| mx.first()).copied().unwrap_or(0.0);
                    x.get(i).copied().unwrap_or(0.0).max(lo).min(hi)
                })
                .collect()
        }
        StableHloOp::Pad {
            operand,
            padding_value,
            edge_padding_low,
            edge_padding_high,
            interior_padding,
            ..
        } => {
            let _ = edge_padding_high;
            let x = get_v(operand)?;
            let pad_v = get_v(padding_value)?.first().copied().unwrap_or(0.0);
            let raw_in = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![x.len()]);
            let raw_out = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let (in_dims, out_dims) = if !raw_in.is_empty() && raw_in.len() == raw_out.len() {
                (raw_in, raw_out)
            } else {
                (vec![x.len().max(1)], vec![res_len.max(1)])
            };
            let in_strides = compute_strides(&in_dims);
            let out_strides = compute_strides(&out_dims);
            let mut out_v = vec![pad_v; res_len];
            for (in_idx, &val) in x.iter().enumerate() {
                let mut out_idx = 0usize;
                let mut in_bounds = true;
                for (d, &in_d) in in_dims.iter().enumerate() {
                    let coord = (in_idx / in_strides[d].max(1)) % in_d.max(1);
                    let lo = edge_padding_low.get(d).copied().unwrap_or(0) as isize;
                    let step = interior_padding.get(d).copied().unwrap_or(0).max(0) as isize + 1;
                    let dc = lo + (coord as isize) * step;
                    if dc < 0 || (dc as usize) >= out_dims[d] {
                        in_bounds = false;
                        break;
                    }
                    out_idx += (dc as usize) * out_strides[d];
                }
                if in_bounds && out_idx < out_v.len() {
                    out_v[out_idx] = val;
                }
            }
            out_v
        }
        StableHloOp::Gather {
            operand,
            start_indices,
            ..
        } => {
            let table = get_v(operand)?;
            let indices = get_v(start_indices)?;
            let spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(module, op)
                .map_err(|e| anyhow!("{e}"))?;
            let mut out_v = Vec::with_capacity(res_len);
            if let Some((num_rows, row_width, num_idx)) = spec.is_contiguous_axis0_row_lookup() {
                for i in 0..num_idx {
                    let raw_idx = indices.get(i).copied().unwrap_or(0.0);
                    let row = (raw_idx.round() as isize).clamp(0, (num_rows as isize) - 1) as usize;
                    let start = row * row_width;
                    for c in 0..row_width {
                        if out_v.len() < res_len {
                            out_v.push(*table.get(start + c).unwrap_or(&0.0));
                        }
                    }
                }
            } else {
                for out_flat in 0..res_len {
                    let op_flat = spec.map_output_index(out_flat, |si_flat| {
                        indices.get(si_flat).copied().unwrap_or(0.0).round() as isize
                    });
                    out_v.push(*table.get(op_flat).unwrap_or(&0.0));
                }
            }
            out_v
        }
        StableHloOp::Scatter {
            operand,
            scatter_indices,
            updates,
            ..
        } => {
            let mut out_v = get_v(operand)?.into_owned();
            out_v.resize(res_len, 0.0);
            let indices = get_v(scatter_indices)?;
            let upd = get_v(updates)?;
            let dst_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len, 1]);
            let num_rows = (*dst_dims.first().unwrap_or(&1)).max(1);
            let row_width = (res_len / num_rows).max(1);
            let kind = scatter_update_kind(module, op);
            for (k, &raw_idx) in indices.iter().enumerate() {
                let row = (raw_idx.round() as isize).clamp(0, (num_rows as isize) - 1) as usize;
                let dst_base = row * row_width;
                let src_base = k * row_width;
                for c in 0..row_width {
                    if let (Some(dst_elem), Some(&u_val)) =
                        (out_v.get_mut(dst_base + c), upd.get(src_base + c))
                    {
                        match kind {
                            "add" => *dst_elem += u_val,
                            "mul" => *dst_elem *= u_val,
                            "max" => *dst_elem = dst_elem.max(u_val),
                            "min" => *dst_elem = dst_elem.min(u_val),
                            _ => *dst_elem = u_val,
                        }
                    }
                }
            }
            out_v
        }
        StableHloOp::DynamicSlice {
            operand,
            start_indices,
            slice_sizes,
            ..
        } => {
            let x = get_v(operand)?;
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![x.len()]);
            let starts: Vec<usize> = start_indices
                .iter()
                .enumerate()
                .map(|(axis, &vid)| -> Result<usize> {
                    let raw = get_v(vid)?.first().copied().unwrap_or(0.0).round() as isize;
                    let dim_len = in_dims.get(axis).copied().unwrap_or(1) as isize;
                    let sz = slice_sizes.get(axis).copied().unwrap_or(1) as isize;
                    Ok(raw.clamp(0, (dim_len - sz).max(0)) as usize)
                })
                .collect::<Result<Vec<_>>>()?;
            if in_dims.len() >= 2
                && starts.len() >= in_dims.len()
                && slice_sizes.len() >= in_dims.len()
            {
                let rank = in_dims.len();
                let in_strides = compute_strides(&in_dims);
                let out_dims: Vec<usize> = slice_sizes[..rank]
                    .iter()
                    .map(|&s| (s.max(0)) as usize)
                    .collect();
                let out_strides = compute_strides(&out_dims);
                let mut out_v = Vec::with_capacity(res_len);
                for flat in 0..res_len {
                    let mut src_idx = 0usize;
                    for ax in 0..rank {
                        let d_len = out_dims[ax].max(1);
                        let coord = (flat / out_strides[ax]) % d_len;
                        src_idx += (starts[ax] + coord) * in_strides[ax];
                    }
                    out_v.push(*x.get(src_idx).unwrap_or(&0.0));
                }
                out_v
            } else {
                let s0 = starts.first().copied().unwrap_or(0);
                (0..res_len)
                    .map(|i| *x.get(s0 + i).unwrap_or(&0.0))
                    .collect()
            }
        }
        StableHloOp::DynamicUpdateSlice {
            operand,
            update,
            start_indices,
            ..
        } => {
            let mut out_v = get_v(operand)?.into_owned();
            out_v.resize(res_len, 0.0);
            let upd = get_v(update)?;
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let upd_dims = module.values[update]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![upd.len()]);
            let starts: Vec<usize> = start_indices
                .iter()
                .enumerate()
                .map(|(axis, &vid)| -> Result<usize> {
                    let raw = get_v(vid)?.first().copied().unwrap_or(0.0).round() as isize;
                    let dim_len = in_dims.get(axis).copied().unwrap_or(1) as isize;
                    let sz = upd_dims.get(axis).copied().unwrap_or(1) as isize;
                    Ok(raw.clamp(0, (dim_len - sz).max(0)) as usize)
                })
                .collect::<Result<Vec<_>>>()?;
            if in_dims.len() >= 2
                && upd_dims.len() == in_dims.len()
                && starts.len() >= in_dims.len()
            {
                let rank = in_dims.len();
                let in_strides = compute_strides(&in_dims);
                let upd_strides = compute_strides(&upd_dims);
                for (flat, &u) in upd.iter().enumerate() {
                    let mut dst_idx = 0usize;
                    for ax in 0..rank {
                        let d_len = upd_dims[ax].max(1);
                        let coord = (flat / upd_strides[ax]) % d_len;
                        dst_idx += (starts[ax] + coord) * in_strides[ax];
                    }
                    if let Some(d) = out_v.get_mut(dst_idx) {
                        *d = u;
                    }
                }
            } else {
                let s0 = starts.first().copied().unwrap_or(0);
                for (i, &u) in upd.iter().enumerate() {
                    if let Some(d) = out_v.get_mut(s0 + i) {
                        *d = u;
                    }
                }
            }
            out_v
        }
        StableHloOp::Reshape { operand, .. } => get_v(operand)?.into_owned(),
        StableHloOp::Convert { operand, result } => {
            let vals = get_v(operand)?;
            let dst_dt = module.values[result].ty.as_tensor().map(|t| &t.dtype);
            vals.iter()
                .map(|&v| match dst_dt {
                    Some(DType::F16) => crate::ir::f16_bits_to_f32(crate::ir::f32_to_f16_bits(v)),
                    Some(DType::BF16) => {
                        crate::ir::bf16_bits_to_f32(crate::ir::f32_to_bf16_bits(v))
                    }
                    Some(DType::I1) => {
                        if v != 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Some(DType::I4) => f32::from((v.trunc().clamp(-8.0, 7.0)) as i8),
                    Some(DType::U4) => f32::from((v.trunc().clamp(0.0, 15.0)) as u8),
                    Some(DType::I8) => {
                        f32::from((v.trunc().clamp(f32::from(i8::MIN), f32::from(i8::MAX))) as i8)
                    }
                    Some(DType::U8) => f32::from((v.trunc().clamp(0.0, f32::from(u8::MAX))) as u8),
                    Some(DType::I16) => f32::from(
                        (v.trunc().clamp(f32::from(i16::MIN), f32::from(i16::MAX))) as i16,
                    ),
                    Some(DType::U16) => {
                        f32::from((v.trunc().clamp(0.0, f32::from(u16::MAX))) as u16)
                    }
                    Some(DType::I32) => v.trunc().clamp(i32::MIN as f32, 2147483520.0_f32),
                    Some(DType::U32) => v.trunc().clamp(0.0, 4294967040.0_f32),
                    _ => v,
                })
                .collect()
        }
        StableHloOp::Transpose {
            operand,
            permutation,
            ..
        } => {
            let x = get_v(operand)?;
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let rank = in_dims.len();
            if rank >= 2 && permutation.len() == rank && out_dims.len() == rank {
                let mut in_strides = vec![1usize; rank];
                let mut out_strides = vec![1usize; rank];
                for d in (0..rank - 1).rev() {
                    in_strides[d] = in_strides[d + 1] * in_dims[d + 1].max(1);
                    out_strides[d] = out_strides[d + 1] * out_dims[d + 1].max(1);
                }
                let mut t = vec![0.0_f32; res_len];
                for (out_idx, dst) in t.iter_mut().enumerate() {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    for (out_axis, &in_axis) in permutation.iter().enumerate() {
                        let coord = rem / out_strides[out_axis];
                        rem %= out_strides[out_axis];
                        if let Some(&st) = in_strides.get(in_axis as usize) {
                            in_idx += coord * st;
                        }
                    }
                    *dst = *x.get(in_idx).unwrap_or(&0.0);
                }
                t
            } else {
                x.into_owned()
            }
        }
        StableHloOp::BroadcastInDim {
            operand,
            broadcast_dimensions,
            ..
        } => {
            let x = get_v(operand)?;
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![x.len().max(1)]);
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            if !broadcast_dimensions.is_empty()
                && broadcast_dimensions.len() == in_dims.len()
                && out_dims.len() >= in_dims.len()
            {
                let out_rank = out_dims.len();
                let in_rank = in_dims.len();
                let mut out_strides = vec![1usize; out_rank];
                for d in (0..out_rank.saturating_sub(1)).rev() {
                    out_strides[d] = out_strides[d + 1] * out_dims[d + 1].max(1);
                }
                let mut in_strides = vec![1usize; in_rank];
                for d in (0..in_rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_dims[d + 1].max(1);
                }
                let mut out_coords = vec![0usize; out_rank];
                let mut out = Vec::with_capacity(res_len);
                for out_idx in 0..res_len {
                    let mut rem = out_idx;
                    for d in 0..out_rank {
                        out_coords[d] = rem / out_strides[d];
                        rem %= out_strides[d];
                    }
                    let mut in_idx = 0usize;
                    for (in_axis, &out_axis) in broadcast_dimensions.iter().enumerate() {
                        let c = out_coords.get(out_axis as usize).copied().unwrap_or(0);
                        let in_c = if in_dims[in_axis] <= 1 { 0 } else { c };
                        in_idx += in_c * in_strides[in_axis];
                    }
                    out.push(*x.get(in_idx).unwrap_or(&0.0));
                }
                out
            } else {
                let in_len = x.len().max(1);
                (0..res_len)
                    .map(|i| x[i / (res_len / in_len).max(1) % in_len])
                    .collect()
            }
        }
        StableHloOp::Slice {
            operand,
            start_indices,
            limit_indices,
            strides,
            ..
        } => {
            let x = get_v(operand)?;
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![x.len()]);
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            if !in_dims.is_empty()
                && in_dims.len() == out_dims.len()
                && start_indices.len() == in_dims.len()
                && limit_indices.len() == in_dims.len()
            {
                let in_strides = compute_strides(&in_dims);
                let out_strides = compute_strides(&out_dims);
                let mut out_v = Vec::with_capacity(res_len);
                for out_idx in 0..res_len {
                    let mut in_idx = 0usize;
                    for d in 0..in_dims.len() {
                        let coord = (out_idx / out_strides[d].max(1)) % out_dims[d].max(1);
                        let start = start_indices[d].max(0) as usize;
                        let step = strides.get(d).copied().unwrap_or(1).max(1) as usize;
                        let src_c = start + coord * step;
                        in_idx += src_c * in_strides[d];
                    }
                    out_v.push(*x.get(in_idx).unwrap_or(&0.0));
                }
                out_v
            } else {
                let s0 = start_indices.first().copied().unwrap_or(0) as usize;
                let st0 = (strides.first().copied().unwrap_or(1) as usize).max(1);
                (0..res_len)
                    .map(|i| *x.get(s0 + i * st0).unwrap_or(&0.0))
                    .collect()
            }
        }
        StableHloOp::Concatenate {
            inputs, dimension, ..
        } => {
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let dim = (dimension.max(0) as usize).min(out_dims.len().saturating_sub(1));
            let outer: usize = out_dims.iter().take(dim).product::<usize>().max(1);
            let out_cat_stride: usize = out_dims.iter().skip(dim).product::<usize>().max(1);
            let inner: usize = out_dims.iter().skip(dim + 1).product::<usize>().max(1);
            let mut out_v = vec![0.0_f32; res_len];
            let mut cat_offset = 0usize;
            for &inp in &inputs {
                let v = get_v(inp)?;
                let in_dims = module.values[inp]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![v.len().max(1)]);
                let in_cat = (*in_dims.get(dim).unwrap_or(&1)).max(1);
                let chunk = in_cat * inner;
                for o in 0..outer {
                    for c in 0..chunk {
                        let dst_idx = o * out_cat_stride + cat_offset + c;
                        if let Some(slot) = out_v.get_mut(dst_idx) {
                            *slot = *v.get(o * chunk + c).unwrap_or(&0.0);
                        }
                    }
                }
                cat_offset += chunk;
            }
            out_v
        }
        StableHloOp::Compare {
            lhs,
            rhs,
            direction,
            ..
        } => {
            let lv = get_v(lhs)?;
            let rv = get_v(rhs)?;
            let l_len = lv.len().max(1);
            let r_len = rv.len().max(1);
            (0..res_len)
                .map(|i| {
                    let a = lv.get(i % l_len).copied().unwrap_or(0.0);
                    let b = rv.get(i % r_len).copied().unwrap_or(0.0);
                    let cond = match direction.as_str() {
                        "EQ" => a == b,
                        "NE" => a != b,
                        "LT" => a < b,
                        "LE" => a <= b,
                        "GT" => a > b,
                        "GE" => a >= b,
                        _ => false,
                    };
                    if cond { 1.0 } else { 0.0 }
                })
                .collect()
        }
        StableHloOp::Select {
            pred,
            on_true,
            on_false,
            ..
        } => {
            let p = get_v(pred)?;
            let t = get_v(on_true)?;
            let f = get_v(on_false)?;
            let p_len = p.len().max(1);
            let t_len = t.len().max(1);
            let f_len = f.len().max(1);
            (0..res_len)
                .map(|i| {
                    let pv = p.get(i % p_len).copied().unwrap_or(0.0);
                    let tv = t.get(i % t_len).copied().unwrap_or(0.0);
                    let fv = f.get(i % f_len).copied().unwrap_or(0.0);
                    if pv != 0.0 { tv } else { fv }
                })
                .collect()
        }
        StableHloOp::Reduce {
            inputs,
            init_values,
            dimensions,
            reducer_op,
            ..
        } => {
            let inp = get_v(inputs[0])?;
            let in_dims = module.values[inputs[0]]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![inp.len().max(1)]);
            let init = init_values
                .first()
                .map(|&v| get_v(v))
                .transpose()?
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let inner = (inp.len() / res_len.max(1)).max(1);
            let reduce_dim0 = in_dims.len() == 2 && dimensions.as_slice() == [0];
            let is_trailing = !dimensions.is_empty()
                && in_dims.len() >= dimensions.len()
                && dimensions
                    .iter()
                    .enumerate()
                    .all(|(i, &d)| d as usize == in_dims.len() - dimensions.len() + i);
            let red_op = reducer_op.as_deref().unwrap_or("add");
            let apply_red = |acc: f32, v: f32| -> f32 {
                if red_op.contains("maximum") || red_op.contains("max") {
                    acc.max(v)
                } else if red_op.contains("minimum") || red_op.contains("min") {
                    acc.min(v)
                } else if red_op.contains("multiply") || red_op.contains("mul") {
                    acc * v
                } else {
                    acc + v
                }
            };
            if dimensions.is_empty() || in_dims.len() < 2 || reduce_dim0 || is_trailing {
                (0..res_len)
                    .map(|o| {
                        let mut acc = init;
                        for k in 0..inner {
                            let idx = if reduce_dim0 {
                                k * res_len + o
                            } else {
                                o * inner + k
                            };
                            acc = apply_red(acc, *inp.get(idx).unwrap_or(&0.0));
                        }
                        acc
                    })
                    .collect()
            } else {
                let kept_axes: Vec<usize> = (0..in_dims.len())
                    .filter(|d| !dimensions.contains(&(*d as i64)))
                    .collect();
                let red_axes: Vec<usize> = (0..in_dims.len())
                    .filter(|d| dimensions.contains(&(*d as i64)))
                    .collect();
                let in_strides = compute_strides(&in_dims);
                let kept_dims: Vec<usize> = kept_axes.iter().map(|&d| in_dims[d]).collect();
                let out_strides = compute_strides(&kept_dims);
                let red_dims: Vec<usize> = red_axes.iter().map(|&d| in_dims[d]).collect();
                let red_strides = compute_strides(&red_dims);
                let red_total: usize = red_dims.iter().product::<usize>().max(1);
                (0..res_len)
                    .map(|o| {
                        let mut base = 0usize;
                        for (pos, &ax) in kept_axes.iter().enumerate() {
                            let dim = in_dims[ax].max(1);
                            base += ((o / out_strides[pos]) % dim) * in_strides[ax];
                        }
                        let mut acc = init;
                        for k in 0..red_total {
                            let mut idx = base;
                            for (pos, &ax) in red_axes.iter().enumerate() {
                                let dim = in_dims[ax].max(1);
                                idx += ((k / red_strides[pos]) % dim) * in_strides[ax];
                            }
                            acc = apply_red(acc, *inp.get(idx).unwrap_or(&0.0));
                        }
                        acc
                    })
                    .collect()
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
            reducer_op,
            ..
        } => {
            if inputs.len() != 1 || init_values.len() != 1 {
                bail!(
                    "stablehlo.reduce_window requires exactly 1 input and 1 init_value, \
                     got {} and {}",
                    inputs.len(),
                    init_values.len()
                );
            }
            let inp = get_v(inputs[0])?;
            let spec = ReduceWindowSpec {
                window_dimensions: &window_dimensions,
                window_strides: &window_strides,
                base_dilations: &base_dilations,
                window_dilations: &window_dilations,
                padding: &padding,
                reducer_op: reducer_op.as_deref(),
            };
            let plan =
                reduce_window_general_plan(module, inputs[0], res_val, inp.len(), res_len, &spec)?;
            let rank = plan.in_dims.len();
            let init = init_values
                .first()
                .map(|&v| get_v(v))
                .transpose()?
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let apply_red = |acc: f32, v: f32| -> f32 {
                match plan.reducer {
                    ReduceWindowReducer::Max => acc.max(v),
                    ReduceWindowReducer::Min => acc.min(v),
                    ReduceWindowReducer::Mul => acc * v,
                    ReduceWindowReducer::Add => acc + v,
                }
            };
            (0..res_len)
                .map(|o| {
                    let mut acc = init;
                    for wk in 0..plan.win_total {
                        let mut in_idx = 0usize;
                        let mut in_bounds = true;
                        for d in 0..rank {
                            let oc = (o / plan.out_strides[d]) % plan.out_dims[d].max(1);
                            let wc = (wk / plan.win_strides_flat[d]) % plan.win_dims[d];
                            let pos = (oc * plan.strides[d] + wc * plan.win_dils[d]) as isize
                                - plan.pad_low[d];
                            if pos < 0 || pos % plan.base_dils[d] != 0 {
                                in_bounds = false;
                                break;
                            }
                            let ic = (pos / plan.base_dils[d]) as usize;
                            if ic >= plan.in_dims[d] {
                                in_bounds = false;
                                break;
                            }
                            in_idx += ic * plan.in_strides[d];
                        }
                        let val = if in_bounds {
                            *inp.get(in_idx).unwrap_or(&init)
                        } else {
                            init
                        };
                        acc = apply_red(acc, val);
                    }
                    acc
                })
                .collect()
        }
        StableHloOp::DotGeneral {
            lhs,
            rhs,
            dimension_numbers: dims,
            ..
        } => {
            let packed = dims
                .rhs_contracting_dimensions
                .last()
                .copied()
                .is_some_and(|d| {
                    let rank = module.values[rhs]
                        .ty
                        .as_tensor()
                        .map(|t| t.rank())
                        .unwrap_or(2);
                    d as usize == rank.saturating_sub(1) && rank == 2
                });
            eval_dot_general(module, lhs, rhs, res_val, &dims, packed, &get_v)?
        }
        StableHloOp::Convolution { lhs, rhs, .. } => {
            eval_conv_2d(module, op, lhs, rhs, res_val, res_len, &get_v)?
        }
        StableHloOp::Composite { name, inputs, .. } => {
            if name == "castforge.fused_add_max" && inputs.len() == 3 {
                let (a, b, c) = (get_v(inputs[0])?, get_v(inputs[1])?, get_v(inputs[2])?);
                (0..res_len).map(|i| (a[i] + b[i]).max(c[i])).collect()
            } else if name == "castforge.fused_matmul_epilogue" && inputs.len() >= 3 {
                let packed = op
                    .attributes
                    .get("packed_rhs")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let mm = eval_matmul_2d(module, inputs[0], inputs[1], packed, &get_v)?;
                let bias = get_v(inputs[2])?;
                let epilogue = op
                    .attributes
                    .get("epilogue")
                    .and_then(|a| a.as_str())
                    .unwrap_or("bias");
                let (base_ep, has_residual) = if let Some(base) = epilogue.strip_suffix("_residual")
                {
                    (base, true)
                } else {
                    (epilogue, false)
                };
                let z: Cow<'_, [f32]> = match inputs.get(3) {
                    Some(&v) => get_v(v)?,
                    None => Cow::Borrowed(&[0.0_f32][..]),
                };
                let res_vec = if has_residual {
                    inputs.last().map(|&v| get_v(v)).transpose()?
                } else {
                    None
                };
                let b_len = bias.len().max(1);
                let z_len = z.len().max(1);
                (0..res_len)
                    .map(|i| {
                        let val = mm[i] + bias[i % b_len];
                        let act = match base_ep {
                            "bias_relu" | "relu" => val.max(z[i % z_len]),
                            "bias_tanh" | "tanh" => val.tanh(),
                            "bias_silu" | "silu" => val / (1.0 + (-val).exp()),
                            "bias_gelu" | "gelu" => eval_gelu_scalar(val),
                            "bias_scale" => val * z[i % z_len],
                            _ => val,
                        };
                        if let Some(rv) = &res_vec {
                            act + rv[i % rv.len().max(1)]
                        } else {
                            act
                        }
                    })
                    .collect()
            } else if name == "castforge.fused_softmax" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                let (rows, cols) = rowwise_shape(module, res_val, res_len);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let row_slice = &x[r * cols..(r + 1) * cols];
                    let max_v = row_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0_f32;
                    for c in 0..cols {
                        let e = (row_slice[c] - max_v).exp();
                        out[r * cols + c] = e;
                        sum += e;
                    }
                    for c in 0..cols {
                        out[r * cols + c] /= sum;
                    }
                }
                out
            } else if name == "castforge.topk" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                let in_dims = module.values[inputs[0]]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, x.len().max(1)]);
                let in_cols = in_dims
                    .last()
                    .copied()
                    .unwrap_or_else(|| x.len().max(1))
                    .max(1);
                let out_dims = module.values[res_val]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, res_len]);
                let k = *out_dims.last().unwrap_or(&1).max(&1);
                let rows = (res_len / k).max(1);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let start = (r * in_cols).min(x.len());
                    let end = (start + in_cols).min(x.len());
                    let mut row_vals: Vec<f32> = x[start..end].to_vec();
                    row_vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                    for c in 0..k {
                        out[r * k + c] = row_vals.get(c).copied().unwrap_or(0.0);
                    }
                }
                out
            } else if name == "castforge.fused_rmsnorm" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                let w_opt = inputs.get(1).map(|&v| get_v(v)).transpose()?;
                let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let mut sq_sum = 0.0_f32;
                    for c in 0..cols {
                        let v = x[r * cols + c];
                        sq_sum += v * v;
                    }
                    let inv_rms = 1.0_f32 / (sq_sum / (cols as f32) + eps).sqrt();
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let w_val = w_opt
                            .as_ref()
                            .and_then(|w| w.get(idx).or_else(|| w.get(c)).copied())
                            .unwrap_or(1.0);
                        out[idx] = x[idx] * inv_rms * w_val;
                    }
                }
                out
            } else if name == "castforge.fused_swiglu" && inputs.len() >= 2 {
                let g = get_v(inputs[0])?;
                let u = get_v(inputs[1])?;
                (0..res_len)
                    .map(|i| (g[i] / (1.0 + (-g[i]).exp())) * u[i])
                    .collect()
            } else if name == "castforge.fused_rope" && inputs.len() >= 3 {
                let (x, cos_v, sin_v) = (get_v(inputs[0])?, get_v(inputs[1])?, get_v(inputs[2])?);
                let dims = module.values[res_val]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, res_len]);
                let cols = *dims.last().unwrap_or(&res_len).max(&2);
                let rows = (res_len / cols).max(1);
                let half = cols / 2;
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let rot = if c < half {
                            -x[r * cols + c + half]
                        } else {
                            x[r * cols + c - half]
                        };
                        out[idx] = x[idx] * cos_v[idx] + rot * sin_v[idx];
                    }
                }
                out
            } else if name == "castforge.fused_attention" && inputs.len() >= 3 {
                let scale = match op.attributes.get("scale") {
                    Some(Attribute::Float(f)) => *f as f32,
                    _ => 1.0_f32,
                };
                let k_transposed = op
                    .attributes
                    .get("k_transposed")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                eval_fused_attention_2d(
                    module,
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    inputs.get(3).copied(),
                    scale,
                    k_transposed,
                    &get_v,
                )?
            } else if name == "castforge.fused_loop_chain" {
                let steps_str = op
                    .attributes
                    .get("steps")
                    .and_then(|a| a.as_str())
                    .unwrap_or("");
                eval_fused_loop_chain(res_len, &inputs, steps_str, &get_v)?
            } else if name == "castforge.fused_qmatmul" && inputs.len() >= 2 {
                let packed = op
                    .attributes
                    .get("packed_rhs")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let mm = eval_matmul_2d(module, inputs[0], inputs[1], packed, &get_v)?;
                if inputs.len() >= 3 {
                    let bias = get_v(inputs[2])?;
                    let epilogue = op
                        .attributes
                        .get("epilogue")
                        .and_then(|a| a.as_str())
                        .unwrap_or("bias");
                    let z: Cow<'_, [f32]> = match inputs.get(3) {
                        Some(&v) => get_v(v)?,
                        None => Cow::Borrowed(&[0.0_f32][..]),
                    };
                    let b_len = bias.len().max(1);
                    let z_len = z.len().max(1);
                    (0..res_len)
                        .map(|i| {
                            let val = mm[i] + bias[i % b_len];
                            match epilogue {
                                "bias_relu" | "relu" => val.max(z[i % z_len]),
                                "bias_tanh" | "tanh" => val.tanh(),
                                "bias_silu" | "silu" => val / (1.0 + (-val).exp()),
                                "bias_gelu" | "gelu" => eval_gelu_scalar(val),
                                "bias_scale" => val * z[i % z_len],
                                _ => val,
                            }
                        })
                        .collect()
                } else {
                    mm
                }
            } else if name == "castforge.fused_residual_rmsnorm" && inputs.len() >= 2 {
                let (x, res_in) = (get_v(inputs[0])?, get_v(inputs[1])?);
                let w_opt = inputs.get(2).map(|&v| get_v(v)).transpose()?;
                let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let mut sq_sum = 0.0_f32;
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let h = x[idx] + res_in[idx];
                        sq_sum += h * h;
                    }
                    let inv_rms = 1.0_f32 / (sq_sum / (cols as f32) + eps).sqrt();
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let h = x[idx] + res_in[idx];
                        let w_val = w_opt
                            .as_ref()
                            .and_then(|w| w.get(idx).or_else(|| w.get(c)).copied())
                            .unwrap_or(1.0);
                        out[idx] = h * inv_rms * w_val;
                    }
                }
                out
            } else if name == "castforge.fused_layernorm" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                let g_opt = inputs.get(1).map(|&v| get_v(v)).transpose()?;
                let b_opt = inputs.get(2).map(|&v| get_v(v)).transpose()?;
                let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let mut sum = 0.0_f32;
                    for c in 0..cols {
                        sum += x[r * cols + c];
                    }
                    let mean = sum / (cols as f32);
                    let mut var_sum = 0.0_f32;
                    for c in 0..cols {
                        let d = x[r * cols + c] - mean;
                        var_sum += d * d;
                    }
                    let inv_std = 1.0_f32 / (var_sum / (cols as f32) + eps).sqrt();
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let g_v = g_opt
                            .as_ref()
                            .and_then(|g| g.get(idx).or_else(|| g.get(c)).copied())
                            .unwrap_or(1.0);
                        let b_v = b_opt
                            .as_ref()
                            .and_then(|b| b.get(idx).or_else(|| b.get(c)).copied())
                            .unwrap_or(0.0);
                        out[idx] = (x[idx] - mean) * inv_std * g_v + b_v;
                    }
                }
                out
            } else if name == "castforge.fused_gelu" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                x.iter().copied().map(eval_gelu_scalar).collect()
            } else if name == "castforge.fused_geglu" && inputs.len() >= 2 {
                let (g, u) = (get_v(inputs[0])?, get_v(inputs[1])?);
                (0..res_len)
                    .map(|i| eval_gelu_scalar(g[i]) * u[i])
                    .collect()
            } else if name == "castforge.fused_gated_mlp" && inputs.len() >= 2 {
                let packed = op
                    .attributes
                    .get("packed_rhs")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let act = op
                    .attributes
                    .get("activation")
                    .and_then(|a| a.as_str())
                    .unwrap_or("swiglu");
                let wide = eval_matmul_2d(module, inputs[0], inputs[1], packed, &get_v)?;
                let out_dims = module.values[res_val]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, res_len]);
                let n = *out_dims.last().unwrap_or(&res_len).max(&1);
                let m = (res_len / n).max(1);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..m {
                    for c in 0..n {
                        let gate = wide[r * (2 * n) + c];
                        let up = wide[r * (2 * n) + n + c];
                        let g_act = if act == "geglu" {
                            eval_gelu_scalar(gate)
                        } else {
                            gate / (1.0 + (-gate).exp())
                        };
                        out[r * n + c] = g_act * up;
                    }
                }
                out
            } else if name == "castforge.fused_map_reduce" && inputs.len() >= 2 {
                let x = get_v(inputs[0])?;
                let init = get_v(inputs[1])?.first().copied().unwrap_or(0.0);
                let map_op = op
                    .attributes
                    .get("map_op")
                    .and_then(|a| a.as_str())
                    .unwrap_or("exponential");
                let inner = (x.len() / res_len.max(1)).max(1);
                (0..res_len)
                    .map(|o| {
                        let mut acc = init;
                        for k in 0..inner {
                            let v = x[o * inner + k];
                            let mv = match map_op {
                                "square" => v * v,
                                "exponential" => v.exp(),
                                "tanh" => v.tanh(),
                                "rsqrt" => 1.0 / v.sqrt(),
                                _ => v,
                            };
                            acc += mv;
                        }
                        acc
                    })
                    .collect()
            } else if name == "castforge.fused_log_softmax" && !inputs.is_empty() {
                let x = get_v(inputs[0])?;
                let (rows, cols) = rowwise_shape(module, res_val, res_len);
                let mut out = vec![0.0_f32; res_len];
                for r in 0..rows {
                    let row_slice = &x[r * cols..(r + 1) * cols];
                    let max_v = row_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0_f32;
                    for &v in row_slice {
                        sum += (v - max_v).exp();
                    }
                    let lse = max_v + sum.ln();
                    for c in 0..cols {
                        out[r * cols + c] = row_slice[c] - lse;
                    }
                }
                out
            } else if name == "castforge.im2col" && !inputs.is_empty() {
                let in_dims = module.values[inputs[0]]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_default();
                let (def_h, def_w, def_c) = match in_dims.as_slice() {
                    [_, h, w, c] => (*h, *w, *c),
                    [h, w, c] => (*h, *w, *c),
                    _ => (1, 1, 1),
                };
                let get_i = |k: &str, def: usize| -> usize {
                    match op.attributes.get(k) {
                        Some(Attribute::Int(v)) if *v > 0 => *v as usize,
                        _ => def,
                    }
                };
                let h_in = get_i("h_in", def_h);
                let w_in = get_i("w_in", def_w);
                let c_in = get_i("c_in", def_c);
                let kh = get_i("kh", 1);
                let kw = get_i("kw", 1);
                eval_im2col_raw(&get_v(inputs[0])?, h_in, w_in, c_in, kh, kw, res_len)
            } else if name == "castforge.fma" && inputs.len() >= 3 {
                let (a, b, c) = (get_v(inputs[0])?, get_v(inputs[1])?, get_v(inputs[2])?);
                (0..res_len).map(|i| a[i].mul_add(b[i], c[i])).collect()
            } else if name == "castforge.fused_moe" && inputs.len() >= 5 {
                let e0 = eval_matmul_2d(module, inputs[0], inputs[1], false, &get_v)?;
                let e1 = eval_matmul_2d(module, inputs[0], inputs[2], false, &get_v)?;
                let g0 = get_v(inputs[3])?;
                let g1 = get_v(inputs[4])?;
                (0..res_len)
                    .map(|i| e0[i] * g0[i % g0.len()] + e1[i] * g1[i % g1.len()])
                    .collect()
            } else if name == "castforge.static_quantize" && !inputs.is_empty() {
                let sc = match op.attributes.get("scale") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 1.0 / 127.0,
                };
                let bits = match op.attributes.get("bits") {
                    Some(Attribute::Int(b)) => *b,
                    _ => 8,
                };
                let qmax = if bits == 4 { 7.0_f32 } else { 127.0_f32 };
                get_v(inputs[0])?
                    .iter()
                    .map(|&x| (x / sc).round().clamp(-qmax, qmax) * sc)
                    .collect()
            } else if name == "castforge.nan_guard" && !inputs.is_empty() {
                let clamp_max = match op.attributes.get("clamp_max") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 65504.0_f32,
                };
                get_v(inputs[0])?
                    .iter()
                    .map(|&x| {
                        if x.is_nan() {
                            0.0_f32
                        } else {
                            x.clamp(-clamp_max, clamp_max)
                        }
                    })
                    .collect()
            } else if matches!(
                name.as_str(),
                "castforge.profile_region"
                    | "castforge.kv_cache_update"
                    | "castforge.host_offload"
                    | "castforge.stream_wait"
                    | "castforge.all_reduce"
            ) && !inputs.is_empty()
            {
                get_v(inputs[0])?.into_owned()
            } else {
                bail!("Unsupported composite `{name}` in reference evaluator")
            }
        }
        StableHloOp::Iota { iota_dimension, .. } => {
            let dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let d = (iota_dimension.max(0) as usize).min(dims.len().saturating_sub(1));
            let dim_size = (*dims.get(d).unwrap_or(&res_len)).max(1);
            let inner: usize = dims.iter().skip(d + 1).product::<usize>().max(1);
            (0..res_len)
                .map(|i| ((i / inner) % dim_size) as f32)
                .collect()
        }
        StableHloOp::CustomCall {
            call_target_name, ..
        } => {
            bail!("Unsupported custom_call `{call_target_name}` in reference evaluator")
        }
        StableHloOp::Other { op_name } => match op_name.as_str() {
            "negate" if !op.operands.is_empty() => {
                get_v(op.operands[0])?.iter().map(|&x| -x).collect()
            }
            "abs" if !op.operands.is_empty() => {
                get_v(op.operands[0])?.iter().map(|&x| x.abs()).collect()
            }
            "cosine" if !op.operands.is_empty() => {
                get_v(op.operands[0])?.iter().map(|&x| x.cos()).collect()
            }
            "sine" if !op.operands.is_empty() => {
                get_v(op.operands[0])?.iter().map(|&x| x.sin()).collect()
            }
            "clamp" if op.operands.len() >= 3 => {
                let mn = get_v(op.operands[0])?;
                let x = get_v(op.operands[1])?;
                let mx = get_v(op.operands[2])?;
                (0..res_len)
                    .map(|i| {
                        let lo = mn.get(i).or_else(|| mn.first()).copied().unwrap_or(0.0);
                        let hi = mx.get(i).or_else(|| mx.first()).copied().unwrap_or(0.0);
                        x[i].max(lo).min(hi)
                    })
                    .collect()
            }
            "reverse" if !op.operands.is_empty() => {
                let v = get_v(op.operands[0])?;
                let in_dims = module.values[op.operands[0]]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![v.len().max(1)]);
                let rev_dims = reverse_dimensions(op);
                if in_dims.len() >= 2 && !rev_dims.is_empty() {
                    let strides = compute_strides(&in_dims);
                    let total = v.len().max(res_len);
                    (0..res_len)
                        .map(|i| {
                            let mut src_idx = 0usize;
                            for (ax, (&dim, &st)) in in_dims.iter().zip(&strides).enumerate() {
                                let d_len = dim.max(1);
                                let coord = (i / st) % d_len;
                                let src_coord = if rev_dims.contains(&ax) {
                                    d_len - 1 - coord
                                } else {
                                    coord
                                };
                                src_idx += src_coord * st;
                            }
                            *v.get(src_idx % total.max(1)).unwrap_or(&0.0)
                        })
                        .collect()
                } else {
                    let mut out = v.into_owned();
                    out.reverse();
                    out
                }
            }
            "all_reduce" | "all_gather" | "reduce_scatter" | "collective_permute"
                if !op.operands.is_empty() =>
            {
                let mut out = get_v(op.operands[0])?.into_owned();
                out.resize(res_len, 0.0);
                out
            }
            other => bail!("Unsupported operation `stablehlo.{other}` in reference evaluator"),
        },
        _ => bail!("Unsupported operation `{}` in reference evaluator", op.name),
    };

    env.insert(res_val, out);
    Ok(())
}

fn eval_matmul_2d<'a>(
    module: &Module,
    lhs: ValueId,
    rhs: ValueId,
    packed_rhs: bool,
    get_v: &dyn Fn(ValueId) -> Result<Cow<'a, [f32]>>,
) -> Result<Vec<f32>> {
    let a = get_v(lhs)?;
    let b = get_v(rhs)?;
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
    let n = if packed_rhs {
        *rhs_dims.first().unwrap_or(&1)
    } else {
        *rhs_dims.get(1).unwrap_or(&1)
    };
    let mut out = vec![0.0_f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return Ok(out);
    }
    if packed_rhs {
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b_row = &b[col * k..(col + 1) * k];
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc += a_row[kk] * b_row[kk];
                }
                out_row[col] = acc;
            }
        }
    } else {
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for kk in 0..k {
                let a_val = a_row[kk];
                let b_row = &b[kk * n..(kk + 1) * n];
                for col in 0..n {
                    out_row[col] += a_val * b_row[col];
                }
            }
        }
    }
    Ok(out)
}

fn eval_dot_general<'a>(
    module: &Module,
    lhs: ValueId,
    rhs: ValueId,
    res_val: ValueId,
    dims: &crate::stablehlo::DotDimensionNumbers,
    packed_rhs_2d: bool,
    get_v: &dyn Fn(ValueId) -> Result<Cow<'a, [f32]>>,
) -> Result<Vec<f32>> {
    if dims.lhs_batching_dimensions.is_empty() && dims.rhs_batching_dimensions.is_empty() {
        let lhs_rank = module.values[lhs]
            .ty
            .as_tensor()
            .map(|t| t.rank())
            .unwrap_or(2);
        let rhs_rank = module.values[rhs]
            .ty
            .as_tensor()
            .map(|t| t.rank())
            .unwrap_or(2);
        let lhs_transposed = dims.lhs_contracting_dimensions == [0];
        if lhs_rank <= 2 && rhs_rank <= 2 && !lhs_transposed {
            return eval_matmul_2d(module, lhs, rhs, packed_rhs_2d, get_v);
        }
    }

    let a = get_v(lhs)?;
    let b = get_v(rhs)?;
    let out_dims = module.values[res_val]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![1, 1]);

    let BatchedDotGeneralDims {
        batch_count,
        m,
        k,
        n,
        lhs_contract_first,
        rhs_contract_last,
    } = batched_dot_general_dims(module, lhs, rhs, dims);

    let out_len: usize = out_dims.iter().product::<usize>().max(batch_count * m * n);
    let mut out = vec![0.0_f32; out_len];
    let a_batch_stride = m * k;
    let b_batch_stride = k * n;
    let c_batch_stride = m * n;

    for batch in 0..batch_count {
        let a_base = batch * a_batch_stride;
        let b_base = batch * b_batch_stride;
        let c_base = batch * c_batch_stride;
        if rhs_contract_last {
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0_f32;
                    for kk in 0..k {
                        let a_idx = if lhs_contract_first {
                            a_base + kk * m + row
                        } else {
                            a_base + row * k + kk
                        };
                        let a_val = *a.get(a_idx).unwrap_or(&0.0);
                        let b_val = *b.get(b_base + col * k + kk).unwrap_or(&0.0);
                        acc += a_val * b_val;
                    }
                    if let Some(dst) = out.get_mut(c_base + row * n + col) {
                        *dst = acc;
                    }
                }
            }
        } else {
            for row in 0..m {
                let c_row_base = c_base + row * n;
                for kk in 0..k {
                    let a_idx = if lhs_contract_first {
                        a_base + kk * m + row
                    } else {
                        a_base + row * k + kk
                    };
                    let a_val = *a.get(a_idx).unwrap_or(&0.0);
                    let b_row_base = b_base + kk * n;
                    if c_row_base + n <= out.len() && b_row_base + n <= b.len() {
                        let out_row = &mut out[c_row_base..c_row_base + n];
                        let b_row = &b[b_row_base..b_row_base + n];
                        for col in 0..n {
                            out_row[col] += a_val * b_row[col];
                        }
                    } else {
                        for col in 0..n {
                            let b_val = *b.get(b_row_base + col).unwrap_or(&0.0);
                            if let Some(dst) = out.get_mut(c_row_base + col) {
                                *dst += a_val * b_val;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[expect(clippy::too_many_arguments)]
fn eval_fused_attention_2d<'a>(
    module: &Module,
    q_id: ValueId,
    k_id: ValueId,
    v_id: ValueId,
    mask_opt: Option<ValueId>,
    scale: f32,
    k_transposed: bool,
    get_v: &dyn Fn(ValueId) -> Result<Cow<'a, [f32]>>,
) -> Result<Vec<f32>> {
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
    let seq_kv = *v_dims.first().unwrap_or(&1);
    let d_v = *v_dims.get(1).unwrap_or(&1);

    let qk = eval_matmul_2d(module, q_id, k_id, k_transposed, get_v)?;
    let mask_v = mask_opt.map(get_v).transpose()?;
    let v = get_v(v_id)?;
    let mut out = vec![0.0_f32; seq_q * d_v];
    let mut probs = vec![0.0_f32; seq_kv];

    for r in 0..seq_q {
        let row_scores = &qk[r * seq_kv..(r + 1) * seq_kv];
        let max_s = row_scores
            .iter()
            .enumerate()
            .map(|(c, &s)| {
                let m_add = mask_v
                    .as_ref()
                    .and_then(|m| m.get(r * seq_kv + c).copied())
                    .unwrap_or(0.0);
                s * scale + m_add
            })
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for (c, &s) in row_scores.iter().enumerate() {
            let m_add = mask_v
                .as_ref()
                .and_then(|m| m.get(r * seq_kv + c).copied())
                .unwrap_or(0.0);
            let e = (s * scale + m_add - max_s).exp();
            probs[c] = e;
            sum += e;
        }
        for c in 0..seq_kv {
            let p = probs[c] / sum;
            for d in 0..d_v {
                out[r * d_v + d] += p * v[c * d_v + d];
            }
        }
    }
    Ok(out)
}

fn eval_fused_loop_chain<'a>(
    res_len: usize,
    inputs: &[ValueId],
    steps_str: &str,
    get_v: &dyn Fn(ValueId) -> Result<Cow<'a, [f32]>>,
) -> Result<Vec<f32>> {
    let ext: Vec<Cow<'a, [f32]>> = inputs
        .iter()
        .map(|&v| get_v(v))
        .collect::<Result<Vec<_>>>()?;
    let steps = parse_fused_loop_chain_steps(steps_str, false);
    let mut out = vec![0.0_f32; res_len];
    let mut regs: Vec<f32> = Vec::with_capacity(steps.len());

    for (i, out_elem) in out.iter_mut().enumerate() {
        regs.clear();
        for step in &steps {
            let resolve_arg = |arg_idx: usize| -> f32 {
                match step.args.get(arg_idx).copied() {
                    Some(FusedLoopArg::Step(k)) => regs.get(k).copied().unwrap_or(0.0),
                    Some(FusedLoopArg::Input(k)) => ext
                        .get(k)
                        .and_then(|v| v.get(i % v.len().max(1)).copied())
                        .unwrap_or(0.0),
                    Some(FusedLoopArg::Invalid) | None => 0.0,
                }
            };
            let a0 = resolve_arg(0);
            let a1 = resolve_arg(1);
            let val = match step.op_name {
                "add" => a0 + a1,
                "subtract" => a0 - a1,
                "multiply" => a0 * a1,
                "divide" => a0 / a1,
                "maximum" => a0.max(a1),
                "minimum" => a0.min(a1),
                "exponential" => a0.exp(),
                "tanh" => a0.tanh(),
                "rsqrt" => 1.0 / a0.sqrt(),
                _ => a0,
            };
            regs.push(val);
        }
        *out_elem = regs.last().copied().unwrap_or(0.0);
    }
    Ok(out)
}

fn eval_gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044715_f32 * x * x * x)).tanh())
}

fn eval_im2col_raw(
    x: &[f32],
    h_in: usize,
    w_in: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
    res_len: usize,
) -> Vec<f32> {
    let h_out = h_in.saturating_sub(kh).saturating_add(1).max(1);
    let w_out = w_in.saturating_sub(kw).saturating_add(1).max(1);
    let k_total = (kh * kw * c_in).max(1);
    let mut out = vec![0.0_f32; res_len];
    for oh in 0..h_out {
        for ow in 0..w_out {
            let p = oh * w_out + ow;
            for r in 0..kh {
                for s in 0..kw {
                    for c in 0..c_in {
                        let in_idx = ((oh + r) * w_in + (ow + s)) * c_in + c;
                        let out_idx = p * k_total + (r * kw + s) * c_in + c;
                        if out_idx < out.len() && in_idx < x.len() {
                            out[out_idx] = x[in_idx];
                        }
                    }
                }
            }
        }
    }
    out
}

fn eval_conv_2d<'a>(
    module: &Module,
    op: &Operation,
    lhs: ValueId,
    rhs: ValueId,
    res_val: ValueId,
    res_len: usize,
    get_v: &dyn Fn(ValueId) -> Result<Cow<'a, [f32]>>,
) -> Result<Vec<f32>> {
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
    let out_dims = module.values[res_val]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or_else(|| vec![res_len]);
    if lhs_dims.len() == 2 && rhs_dims.len() == 2 && lhs_dims[1] == rhs_dims[0] {
        return eval_matmul_2d(module, lhs, rhs, false, get_v);
    }
    if lhs_dims.len() == 4 && rhs_dims.len() == 4 && out_dims.len() == 4 {
        let (b_sz, ih, iw, ic) = (lhs_dims[0], lhs_dims[1], lhs_dims[2], lhs_dims[3]);
        let (kh, kw, w_ic, oc) = (rhs_dims[0], rhs_dims[1], rhs_dims[2], rhs_dims[3]);
        let (_, oh, ow, _) = (out_dims[0], out_dims[1], out_dims[2], out_dims[3]);
        let (sh, sw, ph, pw, dh, dw, groups) = conv2d_params(op);
        let g = groups.min(ic.max(1)).min(oc.max(1)).max(1);
        let ic_g = w_ic.max(1).min((ic / g).max(1));
        let oc_g = (oc / g).max(1);
        let lhs_all = get_v(lhs)?;
        let w = get_v(rhs)?;
        let mut out = vec![0.0_f32; res_len];
        for b in 0..b_sz {
            for oy in 0..oh {
                for ox in 0..ow {
                    for co in 0..oc {
                        let grp = co / oc_g;
                        let in_c_base = grp * ic_g;
                        let mut acc = 0.0_f32;
                        for ky in 0..kh {
                            let iy = (oy * sh + ky * dh) as isize - ph;
                            if iy < 0 || (iy as usize) >= ih {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (ox * sw + kx * dw) as isize - pw;
                                if ix < 0 || (ix as usize) >= iw {
                                    continue;
                                }
                                for ci in 0..ic_g {
                                    let a_idx = ((b * ih + iy as usize) * iw + ix as usize) * ic
                                        + in_c_base
                                        + ci;
                                    let w_idx = ((ky * kw + kx) * w_ic + ci) * oc + co;
                                    acc += *lhs_all.get(a_idx).unwrap_or(&0.0)
                                        * *w.get(w_idx).unwrap_or(&0.0);
                                }
                            }
                        }
                        let o_idx = ((b * oh + oy) * ow + ox) * oc + co;
                        if let Some(dst) = out.get_mut(o_idx) {
                            *dst = acc;
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    let n_batch = if lhs_dims.len() == 4 {
        lhs_dims[0].max(1)
    } else {
        1
    };
    let (h_in, w_in, c_in) = match lhs_dims.as_slice() {
        [h, w, c] => (*h, *w, *c),
        [_, h, w, c] => (*h, *w, *c),
        [hw, c] => (*hw, 1, *c),
        _ => (1, 1, 1),
    };
    let (kh, kw, k_total, c_out) = match rhs_dims.as_slice() {
        [kh, kw, cin, cout] => (*kh, *kw, kh * kw * cin, *cout),
        [kt, cout] => {
            let spatial = (kt / c_in.max(1)).max(1);
            let k_side = (spatial as f64).sqrt().round() as usize;
            (k_side.max(1), (spatial / k_side.max(1)).max(1), *kt, *cout)
        }
        _ => (1, 1, c_in, 1),
    };
    let m_patches = ((res_len / n_batch) / c_out.max(1)).max(1);
    let lhs_all = get_v(lhs)?;
    let batch_in_stride = h_in * w_in * c_in;
    let batch_out_stride = m_patches * c_out;
    let w = get_v(rhs)?;
    let mut out = vec![0.0_f32; res_len];
    for b in 0..n_batch {
        let in_start = b * batch_in_stride;
        let in_slice = lhs_all.get(in_start..).unwrap_or(&[]);
        let patches = eval_im2col_raw(in_slice, h_in, w_in, c_in, kh, kw, m_patches * k_total);
        for p in 0..m_patches {
            for co in 0..c_out {
                let mut acc = 0.0_f32;
                for k in 0..k_total {
                    acc += patches[p * k_total + k] * w[k * c_out + co];
                }
                let out_idx = b * batch_out_stride + p * c_out + co;
                if out_idx < out.len() {
                    out[out_idx] = acc;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compare_output_tensors_non_finite_and_bounds() {
        let rep_nan =
            compare_output_tensors(&[vec![1.0, f32::NAN]], &[vec![1.0, 2.0]], 1e-3).expect("nan");
        assert!(!rep_nan.passed);
        let nan_detail = rep_nan.worst_mismatch.expect("nan mismatch detail");
        assert_eq!(nan_detail.output_index, 0);
        assert_eq!(nan_detail.element_index, 1);
        assert!(nan_detail.expected.is_nan());
        assert_eq!(nan_detail.actual, 2.0);
        assert_eq!(nan_detail.non_finite_kind, Some(NonFiniteKind::Nan));
        let nan_msg = rep_nan.format_failure();
        assert!(nan_msg.contains("NaN"), "{nan_msg}");
        assert!(nan_msg.contains("output[0][1]"), "{nan_msg}");

        let rep_inf_mismatch = compare_output_tensors(
            &[vec![0.0], vec![1.0, f32::INFINITY]],
            &[vec![0.0], vec![1.0, f32::NEG_INFINITY]],
            1e-3,
        )
        .expect("inf mismatch");
        assert!(!rep_inf_mismatch.passed);
        let inf_detail = rep_inf_mismatch
            .worst_mismatch
            .expect("inf mismatch detail");
        assert_eq!(inf_detail.output_index, 1);
        assert_eq!(inf_detail.element_index, 1);
        assert_eq!(inf_detail.expected, f32::INFINITY);
        assert_eq!(inf_detail.actual, f32::NEG_INFINITY);
        assert_eq!(inf_detail.non_finite_kind, Some(NonFiniteKind::Inf));
        let inf_msg = rep_inf_mismatch.format_failure();
        assert!(inf_msg.contains("Inf"), "{inf_msg}");
        assert!(inf_msg.contains("output[1][1]"), "{inf_msg}");

        let rep_inf_match =
            compare_output_tensors(&[vec![f32::INFINITY]], &[vec![f32::INFINITY]], 1e-3)
                .expect("inf match");
        assert!(rep_inf_match.passed);

        assert!(compare_output_tensors(&[vec![1.0]], &[vec![1.0, 2.0]], 1e-3).is_err());

        let rep_tol = compare_output_tensors(
            &[vec![1.0, 2.0], vec![3.0, 4.0, 5.0]],
            &[vec![1.0, 2.001], vec![3.0, 4.0, 5.05]],
            1e-3,
        )
        .expect("tol fail");
        assert!(!rep_tol.passed);
        let tol_detail = rep_tol.worst_mismatch.expect("tol mismatch detail");
        assert_eq!(tol_detail.output_index, 1);
        assert_eq!(tol_detail.element_index, 2);
        assert_eq!(tol_detail.expected, 5.0);
        assert_eq!(tol_detail.actual, 5.05);
        assert!((tol_detail.abs_diff - 0.05).abs() < 1e-5);
        assert_eq!(tol_detail.non_finite_kind, None);
        let tol_msg = rep_tol.format_failure();
        assert!(tol_msg.contains("output[1][2]"), "{tol_msg}");
        assert!(tol_msg.contains("expected=5"), "{tol_msg}");
        assert!(tol_msg.contains("actual=5.05"), "{tol_msg}");
    }

    #[test]
    fn test_compare_output_tensors_with_rtol_atol_boundaries() {
        // Large magnitude: |100.5 - 100.0| = 0.5 <= 0.0 + 0.01 * 100.0 = 1.0 -> passes
        let rep_pass = compare_output_tensors_with_tol(&[vec![100.0]], &[vec![100.5]], 0.0, 0.01)
            .expect("rtol pass");
        assert!(rep_pass.passed);
        assert_eq!(rep_pass.atol, 0.0);
        assert_eq!(rep_pass.rtol, 0.01);
        assert_eq!(rep_pass.tolerance, 0.0);
        assert!((rep_pass.max_abs_diff - 0.5).abs() < 1e-6);
        assert!((rep_pass.max_rel_diff - 0.005).abs() < 1e-6);

        // Fails when absolute tolerance alone is used
        let rep_abs_fail =
            compare_output_tensors(&[vec![100.0]], &[vec![100.5]], 1e-3).expect("abs fail");
        assert!(!rep_abs_fail.passed);

        // Combined atol + rtol: |10.15 - 10.0| = 0.15 <= 0.1 + 0.01 * 10.0 = 0.2 -> passes
        let rep_combo = compare_output_tensors_with_tol(&[vec![10.0]], &[vec![10.15]], 0.1, 0.01)
            .expect("combo pass");
        assert!(rep_combo.passed);

        // Just over boundary: |10.25 - 10.0| = 0.25 > 0.1 + 0.01 * 10.0 = 0.2 -> fails
        let rep_over = compare_output_tensors_with_tol(&[vec![10.0]], &[vec![10.25]], 0.1, 0.01)
            .expect("combo fail");
        assert!(!rep_over.passed);

        // Zero reference with non-zero candidate within atol passes
        let rep_zero = compare_output_tensors_with_tol(&[vec![0.0]], &[vec![1e-5]], 1e-4, 0.0)
            .expect("zero ref");
        assert!(rep_zero.passed);

        // Negative or non-finite tolerances are rejected
        assert!(compare_output_tensors_with_tol(&[vec![1.0]], &[vec![1.0]], -1e-4, 0.0).is_err());
        assert!(compare_output_tensors_with_tol(&[vec![1.0]], &[vec![1.0]], 0.0, -1e-4).is_err());
        assert!(
            compare_output_tensors_with_tol(&[vec![1.0]], &[vec![1.0]], f32::NAN, 0.0).is_err()
        );
        assert!(
            compare_output_tensors_with_tol(&[vec![1.0]], &[vec![1.0]], 0.0, f32::INFINITY)
                .is_err()
        );
    }

    #[test]
    fn test_divide_by_zero_ieee754_semantics() {
        let mlir = r#"
module @div_zero {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %out = stablehlo.divide %a, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(mlir).expect("parse divide module");
        let inputs = vec![vec![1.0, -1.0, 0.0, 6.0], vec![0.0, 0.0, 0.0, 2.0]];
        let outs = evaluate_module(&module, &inputs).expect("evaluate divide");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].len(), 4);
        assert!(outs[0][0].is_infinite() && outs[0][0].is_sign_positive());
        assert!(outs[0][1].is_infinite() && outs[0][1].is_sign_negative());
        assert!(outs[0][2].is_nan());
        assert_eq!(outs[0][3], 3.0);
    }

    #[test]
    fn test_missing_return_operand_errors() {
        let mlir = r#"
module @missing_ret {
  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.negate %x : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
        let mut module = crate::ir::parse_mlir(mlir).expect("parse module");
        let fn_id = module.functions()[0];
        let reg_id = module.ops[fn_id].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        // Drop the defining negate op so func.return references an undefined SSA value.
        module.blocks[blk_id].ops.remove(0);

        let err = evaluate_module(&module, &[vec![1.0, 2.0]]).expect_err("missing return operand");
        let msg = err.to_string();
        assert!(msg.contains("Missing SSA value"), "{msg}");
        assert!(msg.contains("return"), "{msg}");
    }

    #[test]
    fn test_missing_while_operand_errors() {
        let mlir = r#"
module @missing_while {
  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.negate %x : tensor<2xf32>
    %w = "stablehlo.while"(%y) ({
    ^bb0(%arg: tensor<2xf32>):
      %c = stablehlo.constant dense<0.0> : tensor<1xf32>
      "stablehlo.return"(%c) : (tensor<1xf32>) -> ()
    }, {
    ^bb0(%arg: tensor<2xf32>):
      "stablehlo.return"(%arg) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    func.return %w : tensor<2xf32>
  }
}
"#;
        let mut module = crate::ir::parse_mlir(mlir).expect("parse while module");
        let fn_id = module.functions()[0];
        let reg_id = module.ops[fn_id].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        // Drop %y's defining op so stablehlo.while receives an undefined operand.
        module.blocks[blk_id].ops.remove(0);

        let err = evaluate_module(&module, &[vec![1.0, 2.0]]).expect_err("missing while operand");
        let msg = err.to_string();
        assert!(msg.contains("Missing SSA value"), "{msg}");
        assert!(msg.contains("stablehlo.while"), "{msg}");
    }

    #[test]
    fn test_missing_ssa_value_in_get_v_errors() {
        let mlir = r#"
module @missing_opnd {
  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.negate %x : tensor<2xf32>
    %z = stablehlo.add %y, %x : tensor<2xf32>
    func.return %z : tensor<2xf32>
  }
}
"#;
        let mut module = crate::ir::parse_mlir(mlir).expect("parse module");
        let fn_id = module.functions()[0];
        let reg_id = module.ops[fn_id].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        // Drop %y's defining op so stablehlo.add fails in get_v.
        module.blocks[blk_id].ops.remove(0);

        let err = evaluate_module(&module, &[vec![1.0, 2.0]]).expect_err("missing add operand");
        let msg = err.to_string();
        assert!(msg.contains("Missing SSA value"), "{msg}");
        assert!(msg.contains("stablehlo.add"), "{msg}");
    }

    #[test]
    fn test_unrecognized_or_missing_constant_attribute_errors() {
        let mlir = r#"
module @bad_const {
  func.func @forward() -> tensor<2xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<2xf32>
    func.return %c : tensor<2xf32>
  }
}
"#;
        let mut module_missing = crate::ir::parse_mlir(mlir).expect("parse module");
        let fn_id = module_missing.functions()[0];
        let reg_id = module_missing.ops[fn_id].regions[0];
        let blk_id = module_missing.regions[reg_id].blocks[0];
        let const_op_id = module_missing.blocks[blk_id].ops[0];
        module_missing.ops[const_op_id]
            .attributes
            .shift_remove("value");

        let err_missing =
            evaluate_module(&module_missing, &[]).expect_err("missing constant value");
        assert!(
            err_missing
                .to_string()
                .contains("Missing `value` attribute"),
            "{err_missing}"
        );

        let mut module_bad = crate::ir::parse_mlir(mlir).expect("parse module");
        let fn_id_b = module_bad.functions()[0];
        let reg_id_b = module_bad.ops[fn_id_b].regions[0];
        let blk_id_b = module_bad.regions[reg_id_b].blocks[0];
        let const_op_b = module_bad.blocks[blk_id_b].ops[0];
        module_bad.ops[const_op_b].attributes.insert(
            "value".to_string(),
            Attribute::String("unsupported_encoding".to_string()),
        );

        let err_bad = evaluate_module(&module_bad, &[]).expect_err("unsupported constant attr");
        let msg = err_bad.to_string();
        assert!(msg.contains("Unsupported `value` attribute"), "{msg}");
        assert!(msg.contains("unsupported_encoding"), "{msg}");
    }

    #[test]
    fn test_compare_output_tensors_with_metrics_rmse_and_cosine() {
        let before = vec![vec![1.0_f32, 0.0, 0.0, 0.0]];
        let after = vec![vec![1.0_f32, 1.0, 0.0, 0.0]];
        let rep =
            compare_output_tensors_with_metrics(&before, &after, 2.0, 0.0, Some(0.7), Some(0.6))
                .expect("metrics comparison");
        assert!(rep.passed);
        assert!(rep.verification.passed);
        assert!(rep.rmse_passed);
        assert!(rep.cosine_passed);
        assert!((rep.rmse - 0.5).abs() < 1e-12, "rmse={}", rep.rmse);
        let expected_cos = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (rep.cosine_similarity - expected_cos).abs() < 1e-12,
            "cos={}",
            rep.cosine_similarity
        );
    }

    #[test]
    fn test_compare_output_tensors_with_metrics_zero_norm_vectors() {
        let zeros = vec![vec![0.0_f32, 0.0, 0.0]];
        let nonzero = vec![vec![0.0_f32, 2.0, 0.0]];

        let same =
            compare_output_tensors_with_metrics(&zeros, &zeros, 1e-5, 0.0, Some(1.0), Some(0.0))
                .expect("identical zero vectors");
        assert!(same.passed);
        assert_eq!(same.rmse, 0.0);
        assert_eq!(same.cosine_similarity, 1.0);

        let mismatch =
            compare_output_tensors_with_metrics(&zeros, &nonzero, 10.0, 0.0, Some(0.5), None)
                .expect("zero vs nonzero");
        assert!(!mismatch.passed);
        assert!(mismatch.verification.passed);
        assert!(!mismatch.cosine_passed);
        assert_eq!(mismatch.cosine_similarity, 0.0);
        assert!(mismatch.format_failure().contains("cosine_similarity"));
    }

    #[test]
    fn test_compare_output_tensors_with_metrics_non_finite_rejected() {
        let nan_rep = compare_output_tensors_with_metrics(
            &[vec![1.0, 2.0]],
            &[vec![1.0, f32::NAN]],
            1.0,
            0.0,
            None,
            None,
        )
        .expect("nan comparison");
        assert!(!nan_rep.passed);
        assert!(!nan_rep.verification.passed);
        assert!(!nan_rep.rmse_passed);
        assert!(!nan_rep.cosine_passed);
        assert!(nan_rep.rmse.is_infinite());
        assert!(nan_rep.cosine_similarity.is_nan());

        // Identical infinities must still fail both tolerance and metric checks.
        let inf_rep = compare_output_tensors_with_metrics(
            &[vec![f32::INFINITY, 1.0]],
            &[vec![f32::INFINITY, 1.0]],
            1.0,
            0.0,
            None,
            None,
        )
        .expect("inf comparison");
        assert!(!inf_rep.passed);
        assert!(!inf_rep.verification.passed);
        assert!(!inf_rep.rmse_passed);
        assert!(!inf_rep.cosine_passed);
        assert!(inf_rep.format_failure().contains("Inf"));
    }

    #[test]
    fn test_compare_output_tensors_with_metrics_thresholds_and_errors() {
        let a = vec![vec![1.0_f32, 2.0, 3.0]];
        let b = vec![vec![1.0_f32, 2.5, 3.0]];
        let fail_rmse = compare_output_tensors_with_metrics(&a, &b, 1.0, 0.0, None, Some(0.1))
            .expect("rmse threshold fail");
        assert!(!fail_rmse.passed);
        assert!(fail_rmse.verification.passed);
        assert!(!fail_rmse.rmse_passed);
        assert!(fail_rmse.cosine_passed);
        assert!(fail_rmse.format_failure().contains("RMSE"));

        let err_cos = compare_output_tensors_with_metrics(&a, &a, 1e-4, 0.0, Some(1.5), None)
            .expect_err("invalid min_cosine");
        assert!(err_cos.to_string().contains("min_cosine"), "{err_cos}");

        let err_rmse = compare_output_tensors_with_metrics(&a, &a, 1e-4, 0.0, None, Some(-0.1))
            .expect_err("invalid max_rmse");
        assert!(err_rmse.to_string().contains("max_rmse"), "{err_rmse}");

        let err_count =
            compare_output_tensors_with_metrics(&a, &[vec![1.0], vec![2.0]], 1e-4, 0.0, None, None)
                .expect_err("output count mismatch");
        assert!(
            err_count.to_string().contains("Output count mismatch"),
            "{err_count}"
        );

        let err_shape =
            compare_output_tensors_with_metrics(&a, &[vec![1.0, 2.0]], 1e-4, 0.0, None, None)
                .expect_err("output shape mismatch");
        assert!(
            err_shape.to_string().contains("shape mismatch"),
            "{err_shape}"
        );
    }

    #[test]
    fn test_prologue_op_transforms_only_first_operand() {
        let mlir = r#"
module @prologue_test {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %out = stablehlo.add %a, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let mut module = crate::ir::parse_mlir(mlir).expect("parse prologue module");
        let fn_id = module.functions()[0];
        let reg_id = module.ops[fn_id].regions[0];
        let blk_id = module.regions[reg_id].blocks[0];
        let add_op_id = module.blocks[blk_id].ops[0];
        module.ops[add_op_id].attributes.insert(
            "castforge.prologue_op".to_string(),
            Attribute::String("negate".to_string()),
        );

        let a = vec![1.0, -2.0, 3.5, 4.0];
        let b = vec![10.0, 20.0, 30.0, 40.0];
        let outs = evaluate_module(&module, &[a, b]).expect("eval prologue");
        assert_eq!(outs, vec![vec![9.0, 22.0, 26.5, 36.0]]);
    }

    #[test]
    fn test_broadcast_in_dim_multi_rank() {
        let mlir = r#"
module @bcast_test {
  func.func @forward(%x: tensor<1x3xf32>) -> tensor<2x3x2xf32> {
    %out = stablehlo.broadcast_in_dim %x, dims = [0, 1]
      : (tensor<1x3xf32>) -> tensor<2x3x2xf32>
    func.return %out : tensor<2x3x2xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(mlir).expect("parse broadcast module");
        let outs = evaluate_module(&module, &[vec![1.0, 2.0, 3.0]]).expect("eval broadcast");
        assert_eq!(
            outs,
            vec![vec![
                1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0,
            ]]
        );
    }

    #[test]
    fn test_dot_general_packed_non_packed_and_batched_bit_exact() {
        let mlir_non_packed = r#"
module @mm_np {
  func.func @forward(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %out = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
        let mlir_packed = r#"
module @mm_pk {
  func.func @forward(%a: tensor<2x3xf32>, %b: tensor<4x3xf32>) -> tensor<2x4xf32> {
    %out = stablehlo.dot_general %a, %b, contracting_dims = [1] x [1]
      : (tensor<2x3xf32>, tensor<4x3xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
        let a = vec![0.1, -0.2, 0.3, 0.4, 0.5, -0.6];
        let b = vec![
            1.1, 1.2, 1.3, 1.4, -0.5, 0.6, -0.7, 0.8, 0.9, -1.0, 1.1, -1.2,
        ];
        // Transpose b (3x4 -> 4x3) for packed RHS
        let mut b_t = vec![0.0_f32; 12];
        for r in 0..3 {
            for c in 0..4 {
                b_t[c * 3 + r] = b[r * 4 + c];
            }
        }
        let mod_np = crate::ir::parse_mlir(mlir_non_packed).expect("parse np");
        let mod_pk = crate::ir::parse_mlir(mlir_packed).expect("parse pk");
        let out_np = evaluate_module(&mod_np, &[a.clone(), b]).expect("eval np");
        let out_pk = evaluate_module(&mod_pk, &[a, b_t]).expect("eval pk");
        // Bit-exact match between ikj non-packed and ijk packed loops
        assert_eq!(
            out_np[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_pk[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let mlir_batched = r#"
module @bmm {
  func.func @forward(%a: tensor<2x2x3xf32>, %b: tensor<2x3x2xf32>) -> tensor<2x2x2xf32> {
    %out = stablehlo.dot_general %a, %b,
      batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<2x2x3xf32>, tensor<2x3x2xf32>) -> tensor<2x2x2xf32>
    func.return %out : tensor<2x2x2xf32>
  }
}
"#;
        let mod_bmm = crate::ir::parse_mlir(mlir_batched).expect("parse bmm");
        let ba: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let bb: Vec<f32> = (1..=12).map(|v| (v as f32) * 0.5).collect();
        let out_bmm = evaluate_module(&mod_bmm, &[ba, bb]).expect("eval bmm");
        assert_eq!(
            out_bmm[0],
            vec![11.0, 14.0, 24.5, 32.0, 110.0, 122.0, 150.5, 167.0]
        );
    }

    #[test]
    fn test_fused_attention_and_loop_chain_hoisted_buffers() {
        let attn_mlir = r#"
module @attn_test {
  func.func @forward(
    %q: tensor<2x2xf32>, %k: tensor<2x2xf32>, %v: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %out = "castforge.fused_attention"(%q, %k, %v) {scale = 0.5 : f64}
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;
        let attn_mod = crate::ir::parse_mlir(attn_mlir).expect("parse attn");
        let q = vec![1.0, 0.0, 0.0, 1.0];
        let k = vec![1.0, 0.0, 0.0, 1.0];
        let v = vec![2.0, 4.0, 6.0, 8.0];
        let attn_out = evaluate_module(&attn_mod, &[q, k, v]).expect("eval attn");
        assert_eq!(attn_out[0].len(), 4);
        // Row 0 favors v[0] = [2, 4]; Row 1 favors v[1] = [6, 8]
        assert!(attn_out[0][0] < 4.0 && attn_out[0][2] > 4.0);

        let chain_mlir = r#"
module @chain_test {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %out = "castforge.fused_loop_chain"(%a, %b) {steps = "add(0,1);multiply(s0,0)"}
      : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let chain_mod = crate::ir::parse_mlir(chain_mlir).expect("parse chain");
        let chain_out = evaluate_module(
            &chain_mod,
            &[vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]],
        )
        .expect("eval chain");
        assert_eq!(chain_out[0], vec![11.0, 44.0, 99.0, 176.0]);
    }

    #[test]
    fn test_evaluate_function_with_trace_order_and_exact_ssa_match() {
        let mlir_a = r#"
module @trace_a {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %h1 = stablehlo.add %x, %c1 : tensor<4xf32>
    %c2 = stablehlo.constant dense<2.0> : tensor<4xf32>
    %y = stablehlo.multiply %h1, %c2 : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
        let mlir_b = r#"
module @trace_b {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %h1 = stablehlo.add %x, %c1 : tensor<4xf32>
    %c2 = stablehlo.constant dense<2.5> : tensor<4xf32>
    %y = stablehlo.multiply %h1, %c2 : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
        let mod_a = crate::ir::parse_mlir(mlir_a).expect("parse mod_a");
        let mod_b = crate::ir::parse_mlir(mlir_b).expect("parse mod_b");
        let fn_a = mod_a.functions()[0];
        let fn_b = mod_b.functions()[0];
        let inputs = vec![vec![1.0, 2.0, 3.0, 4.0]];

        let trace_a = evaluate_function_with_trace(&mod_a, fn_a, &inputs).expect("trace a");
        let trace_b = evaluate_function_with_trace(&mod_b, fn_b, &inputs).expect("trace b");

        assert_eq!(trace_a.intermediates.len(), 4);
        assert!(trace_a.omitted_subgraphs.is_empty());
        assert_eq!(trace_a.intermediates[0].ssa_name, "%c1");
        assert_eq!(trace_a.intermediates[0].op_name, "stablehlo.constant");
        assert_eq!(trace_a.intermediates[0].shape, vec![4]);
        assert_eq!(trace_a.intermediates[0].dtype, "f32");
        assert_eq!(trace_a.intermediates[0].element_count, 4);
        assert_eq!(trace_a.intermediates[1].ssa_name, "%h1");
        assert_eq!(trace_a.intermediates[1].op_name, "stablehlo.add");
        assert_eq!(trace_a.intermediates[1].values, vec![2.0, 3.0, 4.0, 5.0]);
        assert_eq!(trace_a.intermediates[2].ssa_name, "%c2");
        assert_eq!(trace_a.intermediates[3].ssa_name, "%y");
        assert_eq!(trace_a.intermediates[3].op_name, "stablehlo.multiply");

        // Full comparison without stop_on_first_mismatch visits all 4 tensors.
        let full = compare_intermediate_tensors(
            &trace_a.intermediates,
            &trace_b.intermediates,
            1e-4,
            0.0,
            None,
            None,
            false,
        )
        .expect("compare full");
        assert!(!full.passed);
        assert!(!full.stopped_early);
        assert!(full.alignment_failure.is_none());
        assert_eq!(full.tensors.len(), 4);
        assert!(full.unmatched_tensors.is_empty());
        assert!(full.tensors[0].report.passed);
        assert!(full.tensors[1].report.passed);
        assert!(!full.tensors[2].report.passed);
        assert!(!full.tensors[3].report.passed);
        assert_eq!(full.tensors[2].match_kind, TensorMatchKind::SsaName);
        let first = full.first_mismatch.as_ref().expect("first mismatch");
        assert_eq!(first.ssa_name, "%c2");
        assert_eq!(first.op_name, "stablehlo.constant");

        // With stop_on_first_mismatch, stops at %c2 (index 2) and skips %y (index 3).
        let stopped = compare_intermediate_tensors(
            &trace_a.intermediates,
            &trace_b.intermediates,
            1e-4,
            0.0,
            None,
            None,
            true,
        )
        .expect("compare stopped");
        assert!(!stopped.passed);
        assert!(stopped.stopped_early);
        assert_eq!(stopped.tensors.len(), 3);
        let stop_first = stopped.first_mismatch.as_ref().expect("stop first");
        assert_eq!(stop_first.ssa_name, "%c2");
        assert_eq!(stop_first.op_name, "stablehlo.constant");
    }

    #[test]
    fn test_compare_intermediate_tensors_topological_fallback_and_unmatched() {
        let baseline = vec![
            IntermediateTensorSnapshot {
                ssa_name: "%h1".to_string(),
                op_name: "stablehlo.add".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![1.0, 2.0, 3.0, 4.0],
            },
            IntermediateTensorSnapshot {
                ssa_name: "%unfused_tmp".to_string(),
                op_name: "stablehlo.rsqrt".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![1.0, 0.5, 0.25, 0.125],
            },
            IntermediateTensorSnapshot {
                ssa_name: "%y".to_string(),
                op_name: "stablehlo.multiply".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![2.0, 4.0, 6.0, 8.0],
            },
        ];
        let candidate = vec![
            IntermediateTensorSnapshot {
                ssa_name: "%v0".to_string(),
                op_name: "stablehlo.add".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![1.0, 2.0, 3.0, 4.0],
            },
            IntermediateTensorSnapshot {
                ssa_name: "%v1".to_string(),
                op_name: "castforge.fused_rmsnorm".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![0.5, 0.5, 0.5, 0.5],
            },
            IntermediateTensorSnapshot {
                ssa_name: "%v2".to_string(),
                op_name: "stablehlo.multiply".to_string(),
                shape: vec![4],
                dtype: "f32".to_string(),
                element_count: 4,
                values: vec![2.0, 4.0, 6.0, 9.0],
            },
        ];

        let summary = compare_intermediate_tensors(
            &baseline,
            &candidate,
            1e-4,
            0.0,
            Some(0.99),
            Some(0.1),
            false,
        )
        .expect("fallback compare");
        assert!(!summary.passed);
        assert_eq!(summary.tensors.len(), 2);
        assert_eq!(summary.tensors[0].ssa_name, "%h1");
        assert_eq!(summary.tensors[0].candidate_ssa_name, "%v0");
        assert_eq!(
            summary.tensors[0].match_kind,
            TensorMatchKind::TopologicalOp
        );
        assert!(summary.tensors[0].report.passed);
        assert_eq!(summary.tensors[1].ssa_name, "%y");
        assert_eq!(summary.tensors[1].candidate_ssa_name, "%v2");
        assert_eq!(
            summary.tensors[1].match_kind,
            TensorMatchKind::TopologicalOp
        );
        assert!(!summary.tensors[1].report.passed);

        assert_eq!(summary.unmatched_tensors.len(), 2);
        assert_eq!(summary.unmatched_tensors[0].side, TensorSide::Baseline);
        assert_eq!(summary.unmatched_tensors[0].ssa_name, "%unfused_tmp");
        assert_eq!(summary.unmatched_tensors[1].side, TensorSide::Candidate);
        assert_eq!(summary.unmatched_tensors[1].ssa_name, "%v1");
        assert_eq!(
            summary.unmatched_tensors[1].op_name,
            "castforge.fused_rmsnorm"
        );
    }

    #[test]
    fn test_compare_intermediate_tensors_non_finite_fails_with_op_and_index() {
        let baseline = vec![IntermediateTensorSnapshot {
            ssa_name: "%z".to_string(),
            op_name: "stablehlo.divide".to_string(),
            shape: vec![3],
            dtype: "f32".to_string(),
            element_count: 3,
            values: vec![1.0, 2.0, 3.0],
        }];
        let candidate_nan = vec![IntermediateTensorSnapshot {
            ssa_name: "%z".to_string(),
            op_name: "stablehlo.divide".to_string(),
            shape: vec![3],
            dtype: "f32".to_string(),
            element_count: 3,
            values: vec![1.0, f32::NAN, 3.0],
        }];
        let rep =
            compare_intermediate_tensors(&baseline, &candidate_nan, 1e6, 1e6, None, None, false)
                .expect("nan compare");
        assert!(!rep.passed);
        let first = rep.first_mismatch.as_ref().expect("nan mismatch");
        let wm = first
            .report
            .verification
            .worst_mismatch
            .expect("worst mismatch");
        assert_eq!(wm.element_index, 1);
        assert_eq!(wm.non_finite_kind, Some(NonFiniteKind::Nan));
        let msg = first.format_failure();
        assert!(msg.contains("%z") && msg.contains("stablehlo.divide") && msg.contains("1"));
        assert!(msg.contains("NaN"));

        let candidate_inf = vec![IntermediateTensorSnapshot {
            ssa_name: "%z".to_string(),
            op_name: "stablehlo.divide".to_string(),
            shape: vec![3],
            dtype: "f32".to_string(),
            element_count: 3,
            values: vec![1.0, 2.0, f32::INFINITY],
        }];
        let rep_inf =
            compare_intermediate_tensors(&baseline, &candidate_inf, 1e6, 1e6, None, None, false)
                .expect("inf compare");
        assert!(!rep_inf.passed);
        let first_inf = rep_inf.first_mismatch.as_ref().expect("inf mismatch");
        let wm_inf = first_inf
            .report
            .verification
            .worst_mismatch
            .expect("worst mismatch inf");
        assert_eq!(wm_inf.element_index, 2);
        assert_eq!(wm_inf.non_finite_kind, Some(NonFiniteKind::Inf));
        assert!(first_inf.format_failure().contains("Inf"));
    }

    #[test]
    fn test_compare_intermediate_tensors_shape_dtype_and_zero_alignment() {
        let vals8 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // Pass 1 exact SSA name match with shape drift (2x4 vs 4x2) must fail.
        let base_2x4 = vec![IntermediateTensorSnapshot {
            ssa_name: "%h1".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![2, 4],
            dtype: "f32".to_string(),
            element_count: 8,
            values: vals8.clone(),
        }];
        let cand_4x2 = vec![IntermediateTensorSnapshot {
            ssa_name: "%h1".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4, 2],
            dtype: "f32".to_string(),
            element_count: 8,
            values: vals8.clone(),
        }];
        let shape_diff =
            compare_intermediate_tensors(&base_2x4, &cand_4x2, 1e-4, 0.0, None, None, false)
                .expect("shape diff");
        assert!(!shape_diff.passed);
        assert_eq!(shape_diff.tensors.len(), 1);
        assert!(!shape_diff.tensors[0].report.passed);
        let shape_err = shape_diff
            .first_mismatch
            .as_ref()
            .expect("shape mismatch")
            .format_failure();
        assert!(
            shape_err.contains("shape mismatch")
                && shape_err.contains("tensor<2x4xf32>")
                && shape_err.contains("tensor<4x2xf32>"),
            "unexpected shape error: {shape_err}"
        );

        // Pass 1 exact SSA name match with dtype drift (f32 vs bf16 / i32) must fail.
        let base_f32 = vec![IntermediateTensorSnapshot {
            ssa_name: "%h1".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4],
            dtype: "f32".to_string(),
            element_count: 4,
            values: vec![1.0, 2.0, 3.0, 4.0],
        }];
        let cand_bf16 = vec![IntermediateTensorSnapshot {
            ssa_name: "%h1".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4],
            dtype: "bf16".to_string(),
            element_count: 4,
            values: vec![1.0, 2.0, 3.0, 4.0],
        }];
        let dtype_diff =
            compare_intermediate_tensors(&base_f32, &cand_bf16, 1e-4, 0.0, None, None, false)
                .expect("dtype diff");
        assert!(!dtype_diff.passed);
        let dtype_err = dtype_diff
            .first_mismatch
            .as_ref()
            .expect("dtype mismatch")
            .format_failure();
        assert!(
            dtype_err.contains("dtype mismatch")
                && dtype_err.contains("tensor<4xf32>")
                && dtype_err.contains("tensor<4xbf16>"),
            "unexpected dtype error: {dtype_err}"
        );

        // Pass 2 topological fallback must NOT pair mismatched shape or dtype, and
        // zero aligned tensors with non-empty unmatched tensors must fail.
        let cand_renamed_4x2 = vec![IntermediateTensorSnapshot {
            ssa_name: "%v0".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4, 2],
            dtype: "f32".to_string(),
            element_count: 8,
            values: vals8,
        }];
        let zero_align = compare_intermediate_tensors(
            &base_2x4,
            &cand_renamed_4x2,
            1e-4,
            0.0,
            None,
            None,
            false,
        )
        .expect("zero alignment");
        assert!(!zero_align.passed);
        assert!(zero_align.tensors.is_empty());
        assert_eq!(zero_align.unmatched_tensors.len(), 2);
        let align_err = zero_align
            .alignment_failure
            .as_deref()
            .expect("alignment failure message");
        assert!(
            align_err.contains("Zero intermediate tensors aligned"),
            "unexpected alignment error: {align_err}"
        );

        // Pass 1 SSA-name match with identical (shape, dtype) but different values.len()
        // must report an explicit element count mismatch rather than a bogus 0.0 numeric diff.
        let base_len_4 = vec![IntermediateTensorSnapshot {
            ssa_name: "%same".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4],
            dtype: "f32".to_string(),
            element_count: 4,
            values: vec![1.0, 2.0, 3.0, 4.0],
        }];
        let cand_len_3 = vec![IntermediateTensorSnapshot {
            ssa_name: "%same".to_string(),
            op_name: "stablehlo.add".to_string(),
            shape: vec![4],
            dtype: "f32".to_string(),
            element_count: 3,
            values: vec![1.0, 2.0, 3.0],
        }];
        let count_diff =
            compare_intermediate_tensors(&base_len_4, &cand_len_3, 1e-4, 0.0, None, None, false)
                .expect("element count mismatch");
        assert!(!count_diff.passed);
        assert_eq!(count_diff.tensors.len(), 1);
        let count_err = count_diff.tensors[0]
            .type_mismatch
            .as_deref()
            .expect("type_mismatch must report element count mismatch");
        assert!(
            count_err.contains("element count mismatch: expected 4, got 3"),
            "unexpected element count error: {count_err}"
        );

        // One empty side must NOT trigger the zero-alignment failure diagnostic.
        let one_empty =
            compare_intermediate_tensors(&base_len_4, &[], 1e-4, 0.0, None, None, false)
                .expect("one empty side");
        assert!(one_empty.alignment_failure.is_none());
        assert!(one_empty.passed);
        assert!(one_empty.tensors.is_empty());
        assert_eq!(one_empty.unmatched_tensors.len(), 1);
    }

    #[test]
    fn test_evaluate_function_with_trace_tracks_omitted_subgraphs() {
        let mlir = r#"
module @nested_trace {
  func.func @helper(%v: tensor<1xf32>) -> tensor<1xf32> {
    %one = stablehlo.constant dense<1.0> : tensor<1xf32>
    %out = stablehlo.add %v, %one : tensor<1xf32>
    func.return %out : tensor<1xf32>
  }
  func.func @main(%x: tensor<1xf32>) -> tensor<1xf32> {
    %c0 = stablehlo.constant dense<0.0> : tensor<1xf32>
    %lim = stablehlo.constant dense<2.0> : tensor<1xf32>
    %step = stablehlo.constant dense<1.0> : tensor<1xf32>
    %loop = "stablehlo.while"(%c0) ({
    ^bb0(%i: tensor<1xf32>):
      %cmp = stablehlo.compare LT, %i, %lim : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
      "stablehlo.return"(%cmp) : (tensor<1xi1>) -> ()
    }, {
    ^bb0(%i: tensor<1xf32>):
      %next = stablehlo.add %i, %step : tensor<1xf32>
      "stablehlo.return"(%next) : (tensor<1xf32>) -> ()
    }) : (tensor<1xf32>) -> tensor<1xf32>
    %idx = stablehlo.constant dense<0> : tensor<i32>
    %br = "stablehlo.case"(%idx) ({
      %b0 = stablehlo.add %loop, %x : tensor<1xf32>
      "stablehlo.return"(%b0) : (tensor<1xf32>) -> ()
    }, {
      %b1 = stablehlo.subtract %loop, %x : tensor<1xf32>
      "stablehlo.return"(%b1) : (tensor<1xf32>) -> ()
    }) : (tensor<i32>) -> tensor<1xf32>
    %res = func.call @helper(%br) : (tensor<1xf32>) -> tensor<1xf32>
    func.return %res : tensor<1xf32>
  }
}
"#;
        let module = crate::ir::parse_mlir(mlir).expect("parse nested module");
        let main_fn = module
            .functions()
            .into_iter()
            .find(|&fid| {
                module.ops[fid]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    == Some("main")
            })
            .expect("find @main");
        let trace =
            evaluate_function_with_trace(&module, main_fn, &[vec![3.0]]).expect("trace nested");
        assert_eq!(trace.outputs, vec![vec![6.0]]);
        assert_eq!(trace.omitted_subgraphs.while_regions, 5);
        assert_eq!(trace.omitted_subgraphs.case_branches, 1);
        assert_eq!(trace.omitted_subgraphs.func_calls, 1);
        assert_eq!(trace.omitted_subgraphs.total(), 7);
    }
}
