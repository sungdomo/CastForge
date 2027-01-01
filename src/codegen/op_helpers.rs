//! Crate-private shared op-lowering metadata, step-parsing, and flat-index helpers used across
//! the C, Rust, WGSL, and evaluator backends.

use crate::codegen::{compute_strides, matmul_dims_ex, tensor_len, tensor_shape_dims};
use crate::ir::{Attribute, Module, Operation, ValueId};
use crate::stablehlo::{DotDimensionNumbers, ResolvedGatherSpec};
use anyhow::{Result, anyhow, bail};

/// A single resolved argument token in a `castforge.fused_loop_chain` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusedLoopArg {
    /// Reference to an earlier step register `s<k>` with `k < step.index`.
    Step(usize),
    /// Reference to an external operand tensor by zero-based index.
    Input(usize),
    /// Unparseable or out-of-range token (evaluates to `0.0`).
    Invalid,
}

/// A parsed step from a `castforge.fused_loop_chain` `steps` attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FusedLoopStep<'a> {
    pub(crate) index: usize,
    pub(crate) op_name: &'a str,
    pub(crate) args: Vec<FusedLoopArg>,
}

/// Parses a semicolon-delimited `castforge.fused_loop_chain` `steps` string.
///
/// When `trim_args` is `true` (C, Rust, WGSL emitters), each argument token is `.trim()`-ed before
/// parsing. When `trim_args` is `false` (evaluator), argument tokens are parsed verbatim to
/// preserve existing evaluator behavior.
pub(crate) fn parse_fused_loop_chain_steps(
    steps_str: &str,
    trim_args: bool,
) -> Vec<FusedLoopStep<'_>> {
    let specs: Vec<&str> = steps_str.split(';').filter(|s| !s.is_empty()).collect();
    let mut parsed = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let Some((op_name, rest)) = spec.split_once('(') else {
            continue;
        };
        let args = rest
            .trim_end_matches(')')
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|raw_tok| {
                let tok = if trim_args { raw_tok.trim() } else { raw_tok };
                if let Some(step_idx) = tok
                    .strip_prefix('s')
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&k| k < idx)
                {
                    FusedLoopArg::Step(step_idx)
                } else if let Ok(k) = tok.parse::<usize>() {
                    FusedLoopArg::Input(k)
                } else {
                    FusedLoopArg::Invalid
                }
            })
            .collect();
        parsed.push(FusedLoopStep {
            index: idx,
            op_name: op_name.trim(),
            args,
        });
    }
    parsed
}

/// Resolves parsed `fused_loop_chain` arguments into target expression strings (`s<k>`, external
/// operand expression, or `zero_lit`).
pub(crate) fn resolve_fused_loop_args(
    args: &[FusedLoopArg],
    ext_exprs: &[String],
    zero_lit: &str,
) -> Vec<String> {
    args.iter()
        .map(|&arg| match arg {
            FusedLoopArg::Step(k) => format!("s{k}"),
            FusedLoopArg::Input(k) => ext_exprs
                .get(k)
                .cloned()
                .unwrap_or_else(|| zero_lit.to_string()),
            FusedLoopArg::Invalid => zero_lit.to_string(),
        })
        .collect()
}

fn tensor_dims_or(module: &Module, val: ValueId, fallback: Vec<usize>) -> Vec<usize> {
    module.values[val]
        .ty
        .as_tensor()
        .map(tensor_shape_dims)
        .unwrap_or(fallback)
}

/// Extracted NHWC input dimensions and convolution window parameters for `castforge.im2col`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Im2ColParams {
    pub(crate) n: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) c: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    pub(crate) sh: usize,
    pub(crate) sw: usize,
    pub(crate) ph: usize,
    pub(crate) pw: usize,
    pub(crate) oh: usize,
    pub(crate) ow: usize,
    pub(crate) k_dim: usize,
}

/// Extracts NHWC tensor dimensions and integer attributes for `castforge.im2col`.
pub(crate) fn im2col_params(module: &Module, op: &Operation, input: ValueId) -> Im2ColParams {
    let in_dims = tensor_dims_or(module, input, vec![1, 1, 1, 1]);
    let n = *in_dims.first().unwrap_or(&1);
    let h = *in_dims.get(1).unwrap_or(&1);
    let w = *in_dims.get(2).unwrap_or(&1);
    let c = *in_dims.get(3).unwrap_or(&1);
    let int_ge1 = |key: &str| match op.attributes.get(key) {
        Some(Attribute::Int(v)) => (*v).max(1) as usize,
        _ => 1,
    };
    let int_ge0 = |key: &str| match op.attributes.get(key) {
        Some(Attribute::Int(v)) => (*v).max(0) as usize,
        _ => 0,
    };
    let kh = int_ge1("kh");
    let kw = int_ge1("kw");
    let sh = int_ge1("stride_h");
    let sw = int_ge1("stride_w");
    let ph = int_ge0("pad_h");
    let pw = int_ge0("pad_w");
    let oh = int_ge1("oh");
    let ow = int_ge1("ow");
    let k_dim = kh * kw * c;
    Im2ColParams {
        n,
        h,
        w,
        c,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        oh,
        ow,
        k_dim,
    }
}

/// Formats the flat RHS matrix index expression for standard `[K, N]` or packed `[N, K]` weights.
pub(crate) fn packed_rhs_index_expr(packed: bool, k: usize, n: usize) -> String {
    packed_rhs_index_expr_with_suffix(packed, k, n, false)
}

fn packed_rhs_index_expr_with_suffix(
    packed: bool,
    k: usize,
    n: usize,
    unsigned_suffix: bool,
) -> String {
    let suffix = if unsigned_suffix { "u" } else { "" };
    if packed {
        format!("n * {k}{suffix} + k")
    } else {
        format!("k * {n}{suffix} + n")
    }
}

/// Computes `(rows, cols)` for row-wise ops (softmax, normalization) from `shape_val` and
/// `res_len`.
pub(crate) fn rowwise_shape(module: &Module, shape_val: ValueId, res_len: usize) -> (usize, usize) {
    let dims = tensor_dims_or(module, shape_val, vec![1, res_len]);
    let cols = (*dims.last().unwrap_or(&res_len)).max(1);
    let rows = (res_len / cols).max(1);
    (rows, cols)
}

/// Extracts `(rows, cols, eps)` for fused normalization ops from `shape_val`, `op`, and `res_len`.
pub(crate) fn norm_params(
    module: &Module,
    op: &Operation,
    shape_val: ValueId,
    res_len: usize,
) -> (usize, usize, f32) {
    let (rows, cols) = rowwise_shape(module, shape_val, res_len);
    let eps = match op.attributes.get("eps") {
        Some(Attribute::Float(f)) => *f as f32,
        _ => 1e-5_f32,
    };
    (rows, cols, eps)
}

/// Resolved batch, contraction, and layout dimensions for a batched or general `DotGeneral`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchedDotGeneralDims {
    pub(crate) batch_count: usize,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) lhs_contract_first: bool,
    pub(crate) rhs_contract_last: bool,
}

/// Computes batched `DotGeneral` dimensions and contraction-axis layout flags.
pub(crate) fn batched_dot_general_dims(
    module: &Module,
    lhs: ValueId,
    rhs: ValueId,
    dims: &DotDimensionNumbers,
) -> BatchedDotGeneralDims {
    let lhs_dims = tensor_dims_or(module, lhs, vec![1, 1]);
    let rhs_dims = tensor_dims_or(module, rhs, vec![1, 1]);
    let batch_count: usize = dims
        .lhs_batching_dimensions
        .iter()
        .filter_map(|&ax| lhs_dims.get(ax as usize).copied())
        .product::<usize>()
        .max(1);
    let k: usize = dims
        .lhs_contracting_dimensions
        .iter()
        .filter_map(|&ax| lhs_dims.get(ax as usize).copied())
        .product::<usize>()
        .max(1);
    let lhs_total: usize = lhs_dims.iter().product::<usize>().max(1);
    let rhs_total: usize = rhs_dims.iter().product::<usize>().max(1);
    let m = (lhs_total / (batch_count * k).max(1)).max(1);
    let n = (rhs_total / (batch_count * k).max(1)).max(1);
    let lhs_contract_first = dims
        .lhs_contracting_dimensions
        .last()
        .copied()
        .is_some_and(|d| !lhs_dims.is_empty() && (d as usize) + 2 == lhs_dims.len());
    let rhs_contract_last = dims
        .rhs_contracting_dimensions
        .last()
        .copied()
        .is_some_and(|d| (d as usize) + 1 == rhs_dims.len());
    BatchedDotGeneralDims {
        batch_count,
        m,
        k,
        n,
        lhs_contract_first,
        rhs_contract_last,
    }
}

/// Lowering plan for `StableHloOp::DotGeneral` shared across C and Rust backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DotGeneralPlan {
    Batched {
        batch_count: usize,
        m: usize,
        k: usize,
        n: usize,
        a_idx: String,
        b_idx: String,
        c_bs: usize,
    },
    TwoD {
        m: usize,
        k: usize,
        n: usize,
        lhs_transposed: bool,
        packed: bool,
        b_idx: String,
    },
}

/// Resolves batching, contracting, packing, and flat-index expressions for `DotGeneral`.
pub(crate) fn dot_general_plan(
    module: &Module,
    lhs: ValueId,
    rhs: ValueId,
    dims: &DotDimensionNumbers,
) -> DotGeneralPlan {
    let lhs_dims = tensor_dims_or(module, lhs, vec![1, 1]);
    let rhs_dims = tensor_dims_or(module, rhs, vec![1, 1]);
    let batch_count: usize = dims
        .lhs_batching_dimensions
        .iter()
        .filter_map(|&ax| lhs_dims.get(ax as usize).copied())
        .product::<usize>()
        .max(1);
    if batch_count > 1 || !dims.lhs_batching_dimensions.is_empty() {
        let BatchedDotGeneralDims {
            batch_count,
            m,
            k,
            n,
            lhs_contract_first,
            rhs_contract_last,
        } = batched_dot_general_dims(module, lhs, rhs, dims);
        let a_bs = m * k;
        let b_bs = k * n;
        let c_bs = m * n;
        let a_idx = if lhs_contract_first {
            format!("batch * {a_bs} + k * {m} + m")
        } else {
            format!("batch * {a_bs} + m * {k} + k")
        };
        let b_idx = if rhs_contract_last {
            format!("batch * {b_bs} + n * {k} + k")
        } else {
            format!("batch * {b_bs} + k * {n} + n")
        };
        DotGeneralPlan::Batched {
            batch_count,
            m,
            k,
            n,
            a_idx,
            b_idx,
            c_bs,
        }
    } else {
        let lhs_transposed = dims.lhs_contracting_dimensions == [0];
        let packed = dims.rhs_contracting_dimensions == [1];
        let (m, k) = if lhs_transposed {
            (
                *lhs_dims.get(1).unwrap_or(&1),
                *lhs_dims.first().unwrap_or(&1),
            )
        } else {
            (
                *lhs_dims.first().unwrap_or(&1),
                *lhs_dims.get(1).unwrap_or(&1),
            )
        };
        let n = if packed {
            *rhs_dims.first().unwrap_or(&1)
        } else {
            *rhs_dims.get(1).unwrap_or(&1)
        };
        let b_idx = packed_rhs_index_expr(packed, k, n);
        DotGeneralPlan::TwoD {
            m,
            k,
            n,
            lhs_transposed,
            packed,
            b_idx,
        }
    }
}

/// Builds the flat source-index expression (in loop variable `i`) for `BroadcastInDim`.
pub(crate) fn broadcast_in_dim_index_expr(
    module: &Module,
    operand: ValueId,
    result: ValueId,
    res_len: usize,
    broadcast_dimensions: &[i64],
) -> String {
    let in_dims = tensor_dims_or(module, operand, vec![tensor_len(module, operand).max(1)]);
    let out_dims = tensor_dims_or(module, result, vec![res_len]);
    if !broadcast_dimensions.is_empty()
        && broadcast_dimensions.len() == in_dims.len()
        && out_dims.len() >= in_dims.len()
    {
        let out_strides = compute_strides(&out_dims);
        let in_strides = compute_strides(&in_dims);
        let mut terms = Vec::new();
        for (in_axis, &out_axis) in broadcast_dimensions.iter().enumerate() {
            if in_dims[in_axis] > 1
                && let Some(&ost) = out_strides.get(out_axis as usize)
            {
                let odim = out_dims.get(out_axis as usize).copied().unwrap_or(1).max(1);
                let ist = in_strides[in_axis];
                terms.push(format!("((i / {ost}) % {odim}) * {ist}"));
            }
        }
        if terms.is_empty() {
            "0".to_string()
        } else {
            terms.join(" + ")
        }
    } else {
        let in_len = tensor_len(module, operand).max(1);
        let stride = (res_len / in_len).max(1);
        format!("(i / {stride}) % {in_len}")
    }
}

/// Computes `(red_total, idx_expr)` (in loop variables `o` and `k`) for a non-trailing `Reduce`.
pub(crate) fn reduce_non_trailing_index_expr(
    in_dims: &[usize],
    dimensions: &[i64],
) -> (usize, String) {
    let kept_axes: Vec<usize> = (0..in_dims.len())
        .filter(|d| !dimensions.contains(&(*d as i64)))
        .collect();
    let red_axes: Vec<usize> = (0..in_dims.len())
        .filter(|d| dimensions.contains(&(*d as i64)))
        .collect();
    let in_strides = compute_strides(in_dims);
    let kept_dims: Vec<usize> = kept_axes.iter().map(|&d| in_dims[d]).collect();
    let out_strides = compute_strides(&kept_dims);
    let red_dims: Vec<usize> = red_axes.iter().map(|&d| in_dims[d]).collect();
    let red_strides = compute_strides(&red_dims);
    let red_total: usize = red_dims.iter().product::<usize>().max(1);
    let mut terms = Vec::new();
    for (pos, &ax) in kept_axes.iter().enumerate() {
        let dim = in_dims[ax].max(1);
        if dim > 1 {
            terms.push(format!(
                "((o / {}) % {dim}) * {}",
                out_strides[pos], in_strides[ax]
            ));
        }
    }
    for (pos, &ax) in red_axes.iter().enumerate() {
        let dim = in_dims[ax].max(1);
        if dim > 1 {
            terms.push(format!(
                "((k / {}) % {dim}) * {}",
                red_strides[pos], in_strides[ax]
            ));
        }
    }
    let idx_expr = if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    };
    (red_total, idx_expr)
}

/// Parses the `dimensions` integer slice attribute of `stablehlo.reverse` into `Vec<usize>`.
pub(crate) fn reverse_dimensions(op: &Operation) -> Vec<usize> {
    op.attributes
        .get("dimensions")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.iter().filter_map(|&d| usize::try_from(d).ok()).collect())
        .unwrap_or_default()
}

/// Builds the flat source-index expression (in loop variable `i`) for `stablehlo.reverse`.
///
/// `wrap_1d_parens` controls whether the 1D / no-dimensions fallback expression is wrapped in
/// outer parentheses (matching existing C vs Rust codegen output verbatim).
pub(crate) fn reverse_index_expr(
    module: &Module,
    op: &Operation,
    operand: ValueId,
    wrap_1d_parens: bool,
) -> String {
    let src_len = tensor_len(module, operand).max(1);
    let in_dims = tensor_dims_or(module, operand, vec![src_len]);
    let rev_dims = reverse_dimensions(op);
    if in_dims.len() >= 2 && !rev_dims.is_empty() {
        let strides = compute_strides(&in_dims);
        let mut terms = Vec::with_capacity(in_dims.len());
        for (ax, (&dim, &st)) in in_dims.iter().zip(&strides).enumerate() {
            let d_len = dim.max(1);
            if d_len > 1 {
                if rev_dims.contains(&ax) {
                    terms.push(format!("({d_len} - 1 - ((i / {st}) % {d_len})) * {st}"));
                } else {
                    terms.push(format!("((i / {st}) % {d_len}) * {st}"));
                }
            }
        }
        if terms.is_empty() {
            "0".to_string()
        } else {
            terms.join(" + ")
        }
    } else if wrap_1d_parens {
        format!("({src_len} - 1 - (i % {src_len}))")
    } else {
        format!("{src_len} - 1 - (i % {src_len})")
    }
}

/// Extracted shape, scaling, and key-index metadata for `castforge.fused_attention`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FusedAttentionParams {
    pub(crate) seq_q: usize,
    pub(crate) d_k: usize,
    pub(crate) seq_kv: usize,
    pub(crate) d_v: usize,
    pub(crate) scale: f32,
    pub(crate) k_idx: String,
}

/// Extracts dimensions, scale, and K flat-index expression for `castforge.fused_attention`.
///
/// When `wgsl_res_len` is `Some(res_len)`, formats WGSL `u`-suffixed `k_idx`, uses `[1, res_len]`
/// fallback dimensions, and clamps `seq_q`, `d_k`, `seq_kv`, and `d_v` with `.max(1)`. When
/// `None`, preserves C/Rust `[1, 1]` fallback dimensions and unsuffixed `k_idx`.
pub(crate) fn fused_attention_params(
    module: &Module,
    op: &Operation,
    q_id: ValueId,
    v_id: ValueId,
    wgsl_res_len: Option<usize>,
) -> FusedAttentionParams {
    let (fallback, clamp_min_one, suffix) = match wgsl_res_len {
        Some(res_len) => (vec![1, res_len], true, "u"),
        None => (vec![1, 1], false, ""),
    };
    let q_dims = tensor_dims_or(module, q_id, fallback.clone());
    let v_dims = tensor_dims_or(module, v_id, fallback);
    let dim_or_one = |dims: &[usize], idx: usize| {
        let v = *dims.get(idx).unwrap_or(&1);
        if clamp_min_one { v.max(1) } else { v }
    };
    let seq_q = dim_or_one(&q_dims, 0);
    let d_k = dim_or_one(&q_dims, 1);
    let seq_kv = dim_or_one(&v_dims, 0);
    let d_v = dim_or_one(&v_dims, 1);
    let scale = match op.attributes.get("scale") {
        Some(Attribute::Float(f)) => *f as f32,
        _ => 1.0_f32,
    };
    let k_transposed = op
        .attributes
        .get("k_transposed")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let k_idx = if k_transposed {
        format!("c * {d_k}{suffix} + kd")
    } else {
        format!("kd * {seq_kv}{suffix} + c")
    };
    FusedAttentionParams {
        seq_q,
        d_k,
        seq_kv,
        d_v,
        scale,
        k_idx,
    }
}

/// Extracted matrix dimensions, activation, and weight indices for `castforge.fused_gated_mlp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FusedGatedMlpParams<'a> {
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) activation: &'a str,
    pub(crate) w_gate_idx: String,
    pub(crate) w_up_idx: String,
}

/// Extracts dimensions, activation name, and gate/up weight index expressions for gated MLP.
///
/// When `unsigned_suffix` is `true`, appends WGSL `u` suffixes to integer literals in index
/// expressions.
pub(crate) fn fused_gated_mlp_params<'a>(
    module: &Module,
    op: &'a Operation,
    x_id: ValueId,
    w_id: ValueId,
    unsigned_suffix: bool,
) -> FusedGatedMlpParams<'a> {
    let packed = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let activation = op
        .attributes
        .get("activation")
        .and_then(|a| a.as_str())
        .unwrap_or("swiglu");
    let (m, k, wide_n) = matmul_dims_ex(module, x_id, w_id, packed);
    let n = (wide_n / 2).max(1);
    let suffix = if unsigned_suffix { "u" } else { "" };
    let w_gate_idx = if packed {
        format!("n * {k}{suffix} + k")
    } else {
        format!("k * {wide_n}{suffix} + n")
    };
    let w_up_idx = if packed {
        format!("(n + {n}{suffix}) * {k}{suffix} + k")
    } else {
        format!("k * {wide_n}{suffix} + n + {n}{suffix}")
    };
    FusedGatedMlpParams {
        m,
        k,
        n,
        activation,
        w_gate_idx,
        w_up_idx,
    }
}

/// Parsed epilogue kind and optional residual flag for `castforge.fused_matmul_epilogue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatmulEpilogue<'a> {
    pub(crate) base: &'a str,
    pub(crate) has_residual: bool,
}

/// Parses the `epilogue` string attribute on `castforge.fused_matmul_epilogue`.
pub(crate) fn parse_matmul_epilogue(op: &Operation) -> MatmulEpilogue<'_> {
    let epilogue = op
        .attributes
        .get("epilogue")
        .and_then(|attr| attr.as_str())
        .unwrap_or("bias");
    if let Some(stripped) = epilogue.strip_suffix("_residual") {
        MatmulEpilogue {
            base: stripped,
            has_residual: true,
        }
    } else {
        MatmulEpilogue {
            base: epilogue,
            has_residual: false,
        }
    }
}

/// Lowering plan for `StableHloOp::Slice` shared across C, Rust, and WGSL backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlicePlan {
    TwoD {
        s0: usize,
        s1: usize,
        st0: usize,
        st1: usize,
        in_c: usize,
        out_r: usize,
        out_c: usize,
    },
    OneD {
        x_len: usize,
        s0: usize,
        st0: usize,
    },
}

/// Computes the 2D or 1D lowering parameters for `StableHloOp::Slice`.
pub(crate) fn slice_plan(
    module: &Module,
    operand: ValueId,
    result: ValueId,
    res_len: usize,
    start_indices: &[i64],
    strides: &[i64],
) -> SlicePlan {
    let in_dims = tensor_dims_or(module, operand, vec![tensor_len(module, operand).max(1)]);
    let out_dims = tensor_dims_or(module, result, vec![res_len]);
    if in_dims.len() == 2 && out_dims.len() == 2 {
        let s0 = (*start_indices.first().unwrap_or(&0)).max(0) as usize;
        let s1 = (*start_indices.get(1).unwrap_or(&0)).max(0) as usize;
        let st0 = (*strides.first().unwrap_or(&1)).max(1) as usize;
        let st1 = (*strides.get(1).unwrap_or(&1)).max(1) as usize;
        let in_c = in_dims[1].max(1);
        let (out_r, out_c) = (out_dims[0], out_dims[1]);
        SlicePlan::TwoD {
            s0,
            s1,
            st0,
            st1,
            in_c,
            out_r,
            out_c,
        }
    } else {
        let x_len = tensor_len(module, operand).max(1);
        let s0 = (*start_indices.first().unwrap_or(&0)).max(0) as usize;
        let st0 = (*strides.first().unwrap_or(&1)).max(1) as usize;
        SlicePlan::OneD { x_len, s0, st0 }
    }
}

/// Per-input chunk and offset metadata for `StableHloOp::Concatenate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConcatenateInput {
    pub(crate) value: ValueId,
    pub(crate) chunk: usize,
    pub(crate) cat_offset: usize,
}

/// Lowering plan for `StableHloOp::Concatenate` shared across C, Rust, and WGSL backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConcatenatePlan {
    pub(crate) outer: usize,
    pub(crate) out_cat_stride: usize,
    pub(crate) inputs: Vec<ConcatenateInput>,
}

/// Computes outer/inner strides and per-input chunks and offsets for `StableHloOp::Concatenate`.
pub(crate) fn concatenate_plan(
    module: &Module,
    inputs: &[ValueId],
    result: ValueId,
    res_len: usize,
    dimension: i64,
) -> ConcatenatePlan {
    let out_dims = tensor_dims_or(module, result, vec![res_len]);
    let dim = (dimension.max(0) as usize).min(out_dims.len().saturating_sub(1));
    let outer: usize = out_dims.iter().take(dim).product::<usize>().max(1);
    let out_cat_stride: usize = out_dims.iter().skip(dim).product::<usize>().max(1);
    let inner: usize = out_dims.iter().skip(dim + 1).product::<usize>().max(1);
    let mut cat_offset = 0usize;
    let mut plan_inputs = Vec::with_capacity(inputs.len());
    for &inp in inputs {
        let in_dims = tensor_dims_or(module, inp, vec![tensor_len(module, inp).max(1)]);
        let in_cat = (*in_dims.get(dim).unwrap_or(&1)).max(1);
        let chunk = in_cat * inner;
        plan_inputs.push(ConcatenateInput {
            value: inp,
            chunk,
            cat_offset,
        });
        cat_offset += chunk;
    }
    ConcatenatePlan {
        outer,
        out_cat_stride,
        inputs: plan_inputs,
    }
}

/// Builds the flat source-index expression (in loop variable `i`) for N-D `stablehlo.transpose`.
pub(crate) fn transpose_nd_index_expr(
    in_dims: &[usize],
    out_dims: &[usize],
    permutation: &[i64],
) -> String {
    let rank = in_dims.len();
    let mut in_strides = vec![1usize; rank];
    let mut out_strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        in_strides[d] = in_strides[d + 1] * in_dims[d + 1].max(1);
        out_strides[d] = out_strides[d + 1] * out_dims[d + 1].max(1);
    }
    let mut terms = Vec::with_capacity(rank);
    for (out_axis, &in_axis) in permutation.iter().enumerate() {
        let ost = out_strides[out_axis];
        let odim = out_dims[out_axis].max(1);
        let ist = in_strides.get(in_axis as usize).copied().unwrap_or(1);
        terms.push(format!("((i / {ost}) % {odim}) * {ist}"));
    }
    terms.join(" + ")
}

/// Extracted matrix dimensions, quantization parameters, RHS index, and epilogue for
/// `castforge.fused_qmatmul`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QMatmulParams<'a> {
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) scale: f32,
    pub(crate) zp: i32,
    pub(crate) b_idx: String,
    pub(crate) epilogue: &'a str,
}

/// Extracts dimensions, quantization attributes, RHS index expression, and epilogue for `qmatmul`.
///
/// When `unsigned_suffix` is `true`, appends WGSL `u` suffixes to integer literals in `b_idx`.
pub(crate) fn qmatmul_params<'a>(
    module: &Module,
    op: &'a Operation,
    lhs: ValueId,
    rhs: ValueId,
    unsigned_suffix: bool,
) -> QMatmulParams<'a> {
    let packed = op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let scale = match op.attributes.get("scale") {
        Some(Attribute::Float(f)) => *f as f32,
        _ => 1.0_f32,
    };
    let zp = match op.attributes.get("zero_point") {
        Some(Attribute::Int(z)) => *z as i32,
        _ => 0,
    };
    let (m, k, n) = matmul_dims_ex(module, lhs, rhs, packed);
    let b_idx = packed_rhs_index_expr_with_suffix(packed, k, n, unsigned_suffix);
    let epilogue = op
        .attributes
        .get("epilogue")
        .and_then(|a| a.as_str())
        .unwrap_or("bias");
    QMatmulParams {
        m,
        k,
        n,
        scale,
        zp,
        b_idx,
        epilogue,
    }
}

/// Classified scalar reduction operator for `StableHloOp::ReduceWindow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReduceWindowReducer {
    Max,
    Min,
    Mul,
    Add,
}

impl ReduceWindowReducer {
    /// Classifies a `stablehlo.reduce_window` reducer op name into a reducer kind.
    pub(crate) fn from_op_name(reducer_op: Option<&str>) -> Self {
        let red_op = reducer_op.unwrap_or("add");
        if red_op.contains("maximum") || red_op.contains("max") {
            Self::Max
        } else if red_op.contains("minimum") || red_op.contains("min") {
            Self::Min
        } else if red_op.contains("multiply") || red_op.contains("mul") {
            Self::Mul
        } else {
            Self::Add
        }
    }
}

/// Borrowed `StableHloOp::ReduceWindow` window attributes and reducer metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReduceWindowSpec<'a> {
    pub(crate) window_dimensions: &'a [i64],
    pub(crate) window_strides: &'a [i64],
    pub(crate) base_dilations: &'a [i64],
    pub(crate) window_dilations: &'a [i64],
    pub(crate) padding: &'a [i64],
    pub(crate) reducer_op: Option<&'a str>,
}

/// Specialized NCHW 2D pooling lowering plan for `StableHloOp::ReduceWindow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReduceWindowNchwPool2dPlan {
    pub(crate) reducer: ReduceWindowReducer,
    pub(crate) nc: usize,
    pub(crate) ih: usize,
    pub(crate) iw: usize,
    pub(crate) oh: usize,
    pub(crate) ow: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    pub(crate) sh: usize,
    pub(crate) sw: usize,
    pub(crate) dh: usize,
    pub(crate) dw: usize,
    pub(crate) ph: isize,
    pub(crate) pw: isize,
}

/// General N-D lowering/evaluation plan for `StableHloOp::ReduceWindow`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReduceWindowGeneralPlan {
    pub(crate) reducer: ReduceWindowReducer,
    pub(crate) in_dims: Vec<usize>,
    pub(crate) out_dims: Vec<usize>,
    pub(crate) win_dims: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) base_dils: Vec<isize>,
    pub(crate) win_dils: Vec<usize>,
    pub(crate) pad_low: Vec<isize>,
    pub(crate) in_strides: Vec<usize>,
    pub(crate) out_strides: Vec<usize>,
    pub(crate) win_strides_flat: Vec<usize>,
    pub(crate) win_total: usize,
}

/// Lowering plan for `StableHloOp::ReduceWindow` shared across C and Rust backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReduceWindowPlan {
    NchwPool2d(ReduceWindowNchwPool2dPlan),
    General(ReduceWindowGeneralPlan),
}

struct NormalizedReduceWindowDims {
    win_dims: Vec<usize>,
    strides: Vec<usize>,
    base_dils: Vec<isize>,
    win_dils: Vec<usize>,
    pad_low: Vec<isize>,
    pad_high: Vec<isize>,
}

fn normalize_reduce_window_dims(
    rank: usize,
    spec: &ReduceWindowSpec<'_>,
) -> NormalizedReduceWindowDims {
    let win_dims: Vec<usize> = (0..rank)
        .map(|d| spec.window_dimensions.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let strides: Vec<usize> = (0..rank)
        .map(|d| spec.window_strides.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let base_dils: Vec<isize> = (0..rank)
        .map(|d| spec.base_dilations.get(d).copied().unwrap_or(1).max(1) as isize)
        .collect();
    let win_dils: Vec<usize> = (0..rank)
        .map(|d| spec.window_dilations.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let pad_low: Vec<isize> = (0..rank)
        .map(|d| spec.padding.get(2 * d).copied().unwrap_or(0) as isize)
        .collect();
    let pad_high: Vec<isize> = (0..rank)
        .map(|d| spec.padding.get(2 * d + 1).copied().unwrap_or(0) as isize)
        .collect();
    NormalizedReduceWindowDims {
        win_dims,
        strides,
        base_dils,
        win_dils,
        pad_low,
        pad_high,
    }
}

fn build_reduce_window_general_plan(
    reducer: ReduceWindowReducer,
    in_dims: Vec<usize>,
    out_dims: Vec<usize>,
    norm: NormalizedReduceWindowDims,
) -> Result<ReduceWindowGeneralPlan> {
    let in_strides = compute_strides(&in_dims);
    let out_strides = compute_strides(&out_dims);
    let win_strides_flat = compute_strides(&norm.win_dims);
    let win_total: usize = norm
        .win_dims
        .iter()
        .try_fold(1usize, |acc, &w| acc.checked_mul(w))
        .ok_or_else(|| anyhow!("stablehlo.reduce_window: window size overflow"))?
        .max(1);
    Ok(ReduceWindowGeneralPlan {
        reducer,
        in_dims,
        out_dims,
        win_dims: norm.win_dims,
        strides: norm.strides,
        base_dils: norm.base_dils,
        win_dils: norm.win_dils,
        pad_low: norm.pad_low,
        in_strides,
        out_strides,
        win_strides_flat,
        win_total,
    })
}

/// Validates ranks and computes an NCHW 2D pooling or general N-D lowering plan for
/// `StableHloOp::ReduceWindow`.
pub(crate) fn reduce_window_plan(
    module: &Module,
    input: ValueId,
    result: ValueId,
    spec: &ReduceWindowSpec<'_>,
) -> Result<ReduceWindowPlan> {
    let in_dims = tensor_dims_or(module, input, Vec::new());
    let out_dims = tensor_dims_or(module, result, Vec::new());
    let rank = in_dims.len();
    if rank == 0 || out_dims.len() != rank {
        bail!(
            "stablehlo.reduce_window: invalid input/output ranks ({rank}, {})",
            out_dims.len()
        );
    }
    let reducer = ReduceWindowReducer::from_op_name(spec.reducer_op);
    let norm = normalize_reduce_window_dims(rank, spec);
    let is_nchw_pool2d = rank == 4
        && norm.win_dims[0] == 1
        && norm.win_dims[1] == 1
        && norm.strides[0] == 1
        && norm.strides[1] == 1
        && norm.pad_low[0] == 0
        && norm.pad_low[1] == 0
        && norm.pad_high[0] == 0
        && norm.pad_high[1] == 0
        && out_dims[0] == in_dims[0]
        && out_dims[1] == in_dims[1]
        && norm.base_dils.iter().all(|&b| b == 1);
    if is_nchw_pool2d {
        let (n, c, ih, iw) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
        let (oh, ow) = (out_dims[2], out_dims[3]);
        let (kh, kw) = (norm.win_dims[2], norm.win_dims[3]);
        let (sh, sw) = (norm.strides[2], norm.strides[3]);
        let (dh, dw) = (norm.win_dils[2], norm.win_dils[3]);
        let (ph, pw) = (norm.pad_low[2], norm.pad_low[3]);
        let nc = n
            .checked_mul(c)
            .ok_or_else(|| anyhow!("stablehlo.reduce_window: N*C extent overflow"))?;
        Ok(ReduceWindowPlan::NchwPool2d(ReduceWindowNchwPool2dPlan {
            reducer,
            nc,
            ih,
            iw,
            oh,
            ow,
            kh,
            kw,
            sh,
            sw,
            dh,
            dw,
            ph,
            pw,
        }))
    } else {
        Ok(ReduceWindowPlan::General(build_reduce_window_general_plan(
            reducer, in_dims, out_dims, norm,
        )?))
    }
}

/// Computes a general N-D `StableHloOp::ReduceWindow` plan with 1D shape fallbacks when tensor
/// shape metadata is absent (used by the reference evaluator).
pub(crate) fn reduce_window_general_plan(
    module: &Module,
    input: ValueId,
    result: ValueId,
    in_fallback_len: usize,
    out_fallback_len: usize,
    spec: &ReduceWindowSpec<'_>,
) -> Result<ReduceWindowGeneralPlan> {
    let in_dims = tensor_dims_or(module, input, vec![in_fallback_len.max(1)]);
    let out_dims = tensor_dims_or(module, result, vec![out_fallback_len.max(1)]);
    let rank = in_dims.len();
    let reducer = ReduceWindowReducer::from_op_name(spec.reducer_op);
    let norm = normalize_reduce_window_dims(rank, spec);
    build_reduce_window_general_plan(reducer, in_dims, out_dims, norm)
}

/// Result-dimension coordinate decomposition descriptor for `StableHloOp::Gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherResultCoord {
    pub(crate) res_dim: usize,
    pub(crate) stride: usize,
    pub(crate) dim: usize,
}

impl GatherResultCoord {
    /// Formats the target coordinate decomposition expression in loop variable `i`.
    ///
    /// Pass `lit_suffix = ""` for Rust/C99 and `lit_suffix = "u"` for WGSL.
    pub(crate) fn index_expr(&self, lit_suffix: &str) -> String {
        let stride = self.stride;
        let dim = self.dim;
        if stride == 1 && self.res_dim == 0 {
            "i".to_string()
        } else if stride == 1 {
            format!("i % {dim}{lit_suffix}")
        } else if self.res_dim == 0 {
            format!("i / {stride}{lit_suffix}")
        } else {
            format!("(i / {stride}{lit_suffix}) % {dim}{lit_suffix}")
        }
    }
}

/// Single `c_{res_dim} * stride` term contributing to `si_base` for `StableHloOp::Gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherSiTerm {
    pub(crate) res_dim: usize,
    pub(crate) stride: usize,
}

/// Clamped start-index lookup descriptor for one operand dimension in `StableHloOp::Gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherStartIndexTerm {
    pub(crate) index_pos: usize,
    pub(crate) si_offset: usize,
    pub(crate) max_start: usize,
}

impl GatherStartIndexTerm {
    /// Formats the flat `start_indices` lookup expression relative to `si_base`.
    pub(crate) fn si_index_expr(&self, lit_suffix: &str) -> String {
        let off = self.si_offset;
        if off == 0 {
            "si_base".to_string()
        } else {
            format!("si_base + {off}{lit_suffix}")
        }
    }
}

/// Per-operand-dimension coordinate terms and stride for `StableHloOp::Gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherOperandDimTerm {
    pub(crate) operand_dim: usize,
    pub(crate) batch_result_dim: Option<usize>,
    pub(crate) start_index: Option<GatherStartIndexTerm>,
    pub(crate) offset_result_dim: Option<usize>,
    pub(crate) operand_stride: usize,
}

impl GatherOperandDimTerm {
    /// Formats the combined coordinate expression for this operand dimension, if non-empty.
    pub(crate) fn coord_expr(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(rd) = self.batch_result_dim {
            parts.push(format!("c_{rd}"));
        }
        if let Some(si) = self.start_index {
            let j = si.index_pos;
            parts.push(format!("s_{j}"));
        }
        if let Some(rd) = self.offset_result_dim {
            parts.push(format!("c_{rd}"));
        }
        if parts.is_empty() {
            None
        } else if parts.len() == 1 {
            Some(parts.remove(0))
        } else {
            Some(format!("({})", parts.join(" + ")))
        }
    }
}

/// General-case index lowering plan for `StableHloOp::Gather` shared across Rust, C99, and WGSL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GatherIndexPlan {
    pub(crate) need_si: bool,
    pub(crate) has_op_contrib: bool,
    pub(crate) result_coords: Vec<GatherResultCoord>,
    pub(crate) si_base_terms: Vec<GatherSiTerm>,
    pub(crate) ivd_stride: usize,
    pub(crate) operand_dims: Vec<GatherOperandDimTerm>,
}

impl GatherIndexPlan {
    /// Formats the `si_base` initialization expression for the target language.
    pub(crate) fn si_base_expr(&self, zero_lit: &str, lit_suffix: &str) -> String {
        if self.si_base_terms.is_empty() {
            return zero_lit.to_string();
        }
        self.si_base_terms
            .iter()
            .map(|term| {
                let rd = term.res_dim;
                let s = term.stride;
                if s == 1 {
                    format!("c_{rd}")
                } else {
                    format!("c_{rd} * {s}{lit_suffix}")
                }
            })
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

/// Validates operand/`start_indices` lengths and builds a target-independent `GatherIndexPlan`.
pub(crate) fn gather_index_plan(
    spec: &ResolvedGatherSpec,
    tbl_len: usize,
    idx_len: usize,
) -> Result<GatherIndexPlan> {
    if tbl_len == 0 {
        bail!("stablehlo.gather: operand table cannot be empty for non-empty result");
    }
    let need_si = !spec.start_index_map.is_empty();
    if need_si && idx_len == 0 {
        bail!("stablehlo.gather: start_indices cannot be empty");
    }
    let mut used_res_dims = vec![false; spec.result_shape.len()];
    if need_si {
        for &rd in &spec.result_batch_dims {
            used_res_dims[rd] = true;
        }
    }
    for dim_plan in &spec.operand_dim_plans {
        if let Some(rd) = dim_plan.batch_result_dim {
            used_res_dims[rd] = true;
        }
        if let Some(rd) = dim_plan.offset_result_dim {
            used_res_dims[rd] = true;
        }
    }
    let has_op_contrib = spec.operand_dim_plans.iter().any(|p| {
        p.batch_result_dim.is_some() || p.start_index_pos.is_some() || p.offset_result_dim.is_some()
    });
    let result_coords: Vec<GatherResultCoord> = used_res_dims
        .iter()
        .enumerate()
        .filter_map(|(res_dim, &used)| {
            used.then_some(GatherResultCoord {
                res_dim,
                stride: spec.result_strides[res_dim],
                dim: spec.result_shape[res_dim],
            })
        })
        .collect();
    let si_base_terms = if need_si {
        spec.result_batch_dims
            .iter()
            .zip(&spec.si_batch_dims)
            .map(|(&res_dim, &sd)| GatherSiTerm {
                res_dim,
                stride: spec.start_indices_strides[sd],
            })
            .collect()
    } else {
        Vec::new()
    };
    let ivd_stride = if spec.index_vector_dim == spec.start_indices_shape.len() {
        0
    } else {
        spec.start_indices_strides[spec.index_vector_dim]
    };
    let operand_dims = spec
        .operand_dim_plans
        .iter()
        .enumerate()
        .map(|(operand_dim, dim_plan)| GatherOperandDimTerm {
            operand_dim,
            batch_result_dim: dim_plan.batch_result_dim,
            start_index: dim_plan.start_index_pos.map(|(index_pos, max_start)| {
                GatherStartIndexTerm {
                    index_pos,
                    si_offset: index_pos * ivd_stride,
                    max_start,
                }
            }),
            offset_result_dim: dim_plan.offset_result_dim,
            operand_stride: spec.operand_strides[operand_dim],
        })
        .collect();
    Ok(GatherIndexPlan {
        need_si,
        has_op_contrib,
        result_coords,
        si_base_terms,
        ivd_stride,
        operand_dims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, Location, OpName, TensorType, Type};
    use indexmap::IndexMap;
    use smallvec::SmallVec;

    fn make_tensor_val(module: &mut Module, shape: &[i64]) -> ValueId {
        let block = module.body_block();
        let ty = Type::Tensor(TensorType::static_shape(shape, DType::F32));
        module.add_block_argument(block, None, ty)
    }

    fn make_op(module: &mut Module, attrs: Vec<(&str, Attribute)>) -> Operation {
        let mut attributes = IndexMap::new();
        for (k, v) in attrs {
            attributes.insert(k.to_string(), v);
        }
        let block = module.body_block();
        let op_id = module.add_operation(
            block,
            OpName::new("castforge", "test"),
            SmallVec::new(),
            Vec::new(),
            attributes,
            Vec::new(),
            false,
            Location::Unknown,
        );
        module.ops[op_id].clone()
    }

    #[test]
    fn test_parse_fused_loop_chain_steps_trim_modes() {
        let steps_str = "add( 0 , 1 ); multiply( s0 , 1 ); tanh(s1); bad_step; divide(s2, s9)";

        let trimmed = parse_fused_loop_chain_steps(steps_str, true);
        assert_eq!(trimmed.len(), 4);
        assert_eq!(
            trimmed[0],
            FusedLoopStep {
                index: 0,
                op_name: "add",
                args: vec![FusedLoopArg::Input(0), FusedLoopArg::Input(1)],
            }
        );
        assert_eq!(
            trimmed[1],
            FusedLoopStep {
                index: 1,
                op_name: "multiply",
                args: vec![FusedLoopArg::Step(0), FusedLoopArg::Input(1)],
            }
        );
        assert_eq!(
            trimmed[2],
            FusedLoopStep {
                index: 2,
                op_name: "tanh",
                args: vec![FusedLoopArg::Step(1)],
            }
        );
        assert_eq!(
            trimmed[3],
            FusedLoopStep {
                index: 4,
                op_name: "divide",
                args: vec![FusedLoopArg::Step(2), FusedLoopArg::Invalid],
            }
        );

        let untrimmed = parse_fused_loop_chain_steps(steps_str, false);
        assert_eq!(untrimmed.len(), 4);
        assert_eq!(
            untrimmed[0].args,
            vec![FusedLoopArg::Invalid, FusedLoopArg::Invalid]
        );
        assert_eq!(
            untrimmed[1].args,
            vec![FusedLoopArg::Invalid, FusedLoopArg::Invalid]
        );
        assert_eq!(untrimmed[2].args, vec![FusedLoopArg::Step(1)]);
        assert_eq!(
            untrimmed[3].args,
            vec![FusedLoopArg::Step(2), FusedLoopArg::Invalid]
        );
        let ext = vec!["a[i]".to_string(), "b[i]".to_string()];
        assert_eq!(
            resolve_fused_loop_args(&trimmed[1].args, &ext, "0.0f"),
            vec!["s0".to_string(), "b[i]".to_string()]
        );
        assert_eq!(
            resolve_fused_loop_args(&trimmed[3].args, &ext, "0.0f"),
            vec!["s2".to_string(), "0.0f".to_string()]
        );
    }

    #[test]
    fn test_im2col_params() {
        let mut module = Module::new(Some("m".to_string()));
        let input = make_tensor_val(&mut module, &[2, 8, 6, 4]);
        let op = make_op(
            &mut module,
            vec![
                ("kh", Attribute::Int(3)),
                ("kw", Attribute::Int(5)),
                ("stride_h", Attribute::Int(2)),
                ("stride_w", Attribute::Int(1)),
                ("pad_h", Attribute::Int(1)),
                ("pad_w", Attribute::Int(-2)),
                ("oh", Attribute::Int(4)),
                ("ow", Attribute::Int(6)),
            ],
        );
        let params = im2col_params(&module, &op, input);
        assert_eq!(
            params,
            Im2ColParams {
                n: 2,
                h: 8,
                w: 6,
                c: 4,
                kh: 3,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 1,
                pw: 0,
                oh: 4,
                ow: 6,
                k_dim: 60,
            }
        );
    }

    #[test]
    fn test_dot_general_plan_batched_and_2d() {
        let mut module = Module::new(Some("m".to_string()));
        let lhs_b = make_tensor_val(&mut module, &[2, 3, 4]);
        let rhs_b = make_tensor_val(&mut module, &[2, 5, 4]);
        let batched_dims = DotDimensionNumbers {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![2],
            rhs_contracting_dimensions: vec![2],
        };
        assert_eq!(
            dot_general_plan(&module, lhs_b, rhs_b, &batched_dims),
            DotGeneralPlan::Batched {
                batch_count: 2,
                m: 3,
                k: 4,
                n: 5,
                a_idx: "batch * 12 + m * 4 + k".to_string(),
                b_idx: "batch * 20 + n * 4 + k".to_string(),
                c_bs: 15,
            }
        );

        let lhs_2d = make_tensor_val(&mut module, &[4, 3]);
        let rhs_2d_packed = make_tensor_val(&mut module, &[5, 4]);
        let transposed_packed_dims = DotDimensionNumbers {
            lhs_batching_dimensions: vec![],
            rhs_batching_dimensions: vec![],
            lhs_contracting_dimensions: vec![0],
            rhs_contracting_dimensions: vec![1],
        };
        assert_eq!(
            dot_general_plan(&module, lhs_2d, rhs_2d_packed, &transposed_packed_dims),
            DotGeneralPlan::TwoD {
                m: 3,
                k: 4,
                n: 5,
                lhs_transposed: true,
                packed: true,
                b_idx: "n * 4 + k".to_string(),
            }
        );

        let rhs_2d_std = make_tensor_val(&mut module, &[3, 7]);
        let std_dims = DotDimensionNumbers {
            lhs_batching_dimensions: vec![],
            rhs_batching_dimensions: vec![],
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![0],
        };
        assert_eq!(
            dot_general_plan(&module, lhs_2d, rhs_2d_std, &std_dims),
            DotGeneralPlan::TwoD {
                m: 4,
                k: 3,
                n: 7,
                lhs_transposed: false,
                packed: false,
                b_idx: "k * 7 + n".to_string(),
            }
        );
    }

    #[test]
    fn test_broadcast_in_dim_index_expr() {
        let mut module = Module::new(Some("m".to_string()));
        let operand = make_tensor_val(&mut module, &[3, 1]);
        let result = make_tensor_val(&mut module, &[2, 3, 4]);
        let mapped = broadcast_in_dim_index_expr(&module, operand, result, 24, &[1, 2]);
        assert_eq!(mapped, "((i / 4) % 3) * 1");

        let fallback = broadcast_in_dim_index_expr(&module, operand, result, 24, &[]);
        assert_eq!(fallback, "(i / 8) % 3");
    }

    #[test]
    fn test_reduce_non_trailing_index_expr() {
        let (red_total, expr) = reduce_non_trailing_index_expr(&[2, 3, 4], &[1]);
        assert_eq!(red_total, 3);
        assert_eq!(
            expr,
            "((o / 4) % 2) * 12 + ((o / 1) % 4) * 1 + ((k / 1) % 3) * 4"
        );
    }

    #[test]
    fn test_reverse_index_expr() {
        let mut module = Module::new(Some("m".to_string()));
        let val_2d = make_tensor_val(&mut module, &[2, 3]);
        let op_2d = make_op(
            &mut module,
            vec![("dimensions", Attribute::DenseIntArray(vec![1]))],
        );
        assert_eq!(
            reverse_index_expr(&module, &op_2d, val_2d, true),
            "((i / 3) % 2) * 3 + (3 - 1 - ((i / 1) % 3)) * 1"
        );

        let val_1d = make_tensor_val(&mut module, &[5]);
        let op_1d = make_op(&mut module, vec![]);
        assert_eq!(
            reverse_index_expr(&module, &op_1d, val_1d, true),
            "(5 - 1 - (i % 5))"
        );
        assert_eq!(
            reverse_index_expr(&module, &op_1d, val_1d, false),
            "5 - 1 - (i % 5)"
        );
    }

    #[test]
    fn test_fused_attention_and_gated_mlp_and_epilogue_helpers() {
        let mut module = Module::new(Some("m".to_string()));
        let q = make_tensor_val(&mut module, &[4, 8]);
        let v = make_tensor_val(&mut module, &[6, 10]);
        let attn_op = make_op(
            &mut module,
            vec![
                ("scale", Attribute::Float(0.25)),
                ("k_transposed", Attribute::Bool(true)),
            ],
        );
        let attn = fused_attention_params(&module, &attn_op, q, v, None);
        assert_eq!(attn.seq_q, 4);
        assert_eq!(attn.d_k, 8);
        assert_eq!(attn.seq_kv, 6);
        assert_eq!(attn.d_v, 10);
        assert!((attn.scale - 0.25_f32).abs() < 1e-6);
        assert_eq!(attn.k_idx, "c * 8 + kd");

        let x = make_tensor_val(&mut module, &[2, 4]);
        let w = make_tensor_val(&mut module, &[4, 12]);
        let mlp_op = make_op(
            &mut module,
            vec![
                ("packed_rhs", Attribute::Bool(false)),
                ("activation", Attribute::String("geglu".to_string())),
            ],
        );
        let mlp = fused_gated_mlp_params(&module, &mlp_op, x, w, false);
        assert_eq!(
            mlp,
            FusedGatedMlpParams {
                m: 2,
                k: 4,
                n: 6,
                activation: "geglu",
                w_gate_idx: "k * 12 + n".to_string(),
                w_up_idx: "k * 12 + n + 6".to_string(),
            }
        );

        let ep_res = make_op(
            &mut module,
            vec![(
                "epilogue",
                Attribute::String("bias_gelu_residual".to_string()),
            )],
        );
        assert_eq!(
            parse_matmul_epilogue(&ep_res),
            MatmulEpilogue {
                base: "bias_gelu",
                has_residual: true,
            }
        );

        let ep_default = make_op(&mut module, vec![]);
        assert_eq!(
            parse_matmul_epilogue(&ep_default),
            MatmulEpilogue {
                base: "bias",
                has_residual: false,
            }
        );
    }

    #[test]
    fn test_slice_plan_2d_and_1d() {
        let mut module = Module::new(Some("m".to_string()));
        let in_2d = make_tensor_val(&mut module, &[6, 8]);
        let out_2d = make_tensor_val(&mut module, &[2, 3]);
        assert_eq!(
            slice_plan(&module, in_2d, out_2d, 6, &[1, -3], &[2, 0]),
            SlicePlan::TwoD {
                s0: 1,
                s1: 0,
                st0: 2,
                st1: 1,
                in_c: 8,
                out_r: 2,
                out_c: 3,
            }
        );

        let in_1d = make_tensor_val(&mut module, &[10]);
        let out_1d = make_tensor_val(&mut module, &[4]);
        assert_eq!(
            slice_plan(&module, in_1d, out_1d, 4, &[2], &[3]),
            SlicePlan::OneD {
                x_len: 10,
                s0: 2,
                st0: 3,
            }
        );
        assert_eq!(
            slice_plan(&module, in_1d, out_1d, 4, &[-5], &[-2]),
            SlicePlan::OneD {
                x_len: 10,
                s0: 0,
                st0: 1,
            }
        );
    }

    #[test]
    fn test_concatenate_plan_multi_input() {
        let mut module = Module::new(Some("m".to_string()));
        let a = make_tensor_val(&mut module, &[2, 3, 4]);
        let b = make_tensor_val(&mut module, &[2, 5, 4]);
        let c = make_tensor_val(&mut module, &[2, 1, 4]);
        let out = make_tensor_val(&mut module, &[2, 9, 4]);
        let plan = concatenate_plan(&module, &[a, b, c], out, 72, 1);
        assert_eq!(
            plan,
            ConcatenatePlan {
                outer: 2,
                out_cat_stride: 36,
                inputs: vec![
                    ConcatenateInput {
                        value: a,
                        chunk: 12,
                        cat_offset: 0,
                    },
                    ConcatenateInput {
                        value: b,
                        chunk: 20,
                        cat_offset: 12,
                    },
                    ConcatenateInput {
                        value: c,
                        chunk: 4,
                        cat_offset: 32,
                    },
                ],
            }
        );
    }

    #[test]
    fn test_transpose_nd_index_expr() {
        let expr = transpose_nd_index_expr(&[2, 3, 4], &[4, 2, 3], &[2, 0, 1]);
        assert_eq!(
            expr,
            "((i / 6) % 4) * 1 + ((i / 3) % 2) * 12 + ((i / 1) % 3) * 4"
        );
    }

    #[test]
    fn test_qmatmul_params_packed_and_unpacked() {
        let mut module = Module::new(Some("m".to_string()));
        let lhs = make_tensor_val(&mut module, &[2, 4]);
        let rhs_packed = make_tensor_val(&mut module, &[6, 4]);
        let op_packed = make_op(
            &mut module,
            vec![
                ("packed_rhs", Attribute::Bool(true)),
                ("scale", Attribute::Float(0.125)),
                ("zero_point", Attribute::Int(-8)),
                ("epilogue", Attribute::String("bias_silu".to_string())),
            ],
        );
        let packed = qmatmul_params(&module, &op_packed, lhs, rhs_packed, false);
        assert_eq!(packed.m, 2);
        assert_eq!(packed.k, 4);
        assert_eq!(packed.n, 6);
        assert!((packed.scale - 0.125_f32).abs() < 1e-6);
        assert_eq!(packed.zp, -8);
        assert_eq!(packed.b_idx, "n * 4 + k");
        assert_eq!(packed.epilogue, "bias_silu");

        let rhs_unpacked = make_tensor_val(&mut module, &[4, 5]);
        let op_default = make_op(&mut module, vec![]);
        let unpacked = qmatmul_params(&module, &op_default, lhs, rhs_unpacked, false);
        assert_eq!(unpacked.m, 2);
        assert_eq!(unpacked.k, 4);
        assert_eq!(unpacked.n, 5);
        assert!((unpacked.scale - 1.0_f32).abs() < 1e-6);
        assert_eq!(unpacked.zp, 0);
        assert_eq!(unpacked.b_idx, "k * 5 + n");
        assert_eq!(unpacked.epilogue, "bias");
    }

    #[test]
    fn test_wgsl_unsigned_index_formatting() {
        let mut module = Module::new(Some("m".to_string()));
        let q = make_tensor_val(&mut module, &[4, 8]);
        let v = make_tensor_val(&mut module, &[6, 10]);
        let attn_t = make_op(
            &mut module,
            vec![
                ("scale", Attribute::Float(0.5)),
                ("k_transposed", Attribute::Bool(true)),
            ],
        );
        let wgsl_t = fused_attention_params(&module, &attn_t, q, v, Some(40));
        assert_eq!(wgsl_t.k_idx, "c * 8u + kd");

        let attn_nt = make_op(&mut module, vec![]);
        let wgsl_nt = fused_attention_params(&module, &attn_nt, q, v, Some(40));
        assert_eq!(wgsl_nt.k_idx, "kd * 6u + c");

        // Non-tensor fallback uses [1, res_len] and clamps zero-sized dims to 1.
        let block = module.body_block();
        let scalar_q = module.add_block_argument(block, None, Type::Scalar(DType::F32));
        let zero_v = make_tensor_val(&mut module, &[0, 0]);
        let wgsl_fb = fused_attention_params(&module, &attn_nt, scalar_q, zero_v, Some(16));
        assert_eq!(wgsl_fb.seq_q, 1);
        assert_eq!(wgsl_fb.d_k, 16);
        assert_eq!(wgsl_fb.seq_kv, 1);
        assert_eq!(wgsl_fb.d_v, 1);
        assert_eq!(wgsl_fb.k_idx, "kd * 1u + c");

        let x = make_tensor_val(&mut module, &[2, 4]);
        let w_unpacked = make_tensor_val(&mut module, &[4, 12]);
        let mlp_unpacked = make_op(&mut module, vec![("packed_rhs", Attribute::Bool(false))]);
        let wgsl_mlp_u = fused_gated_mlp_params(&module, &mlp_unpacked, x, w_unpacked, true);
        assert_eq!(wgsl_mlp_u.w_gate_idx, "k * 12u + n");
        assert_eq!(wgsl_mlp_u.w_up_idx, "k * 12u + n + 6u");

        let w_packed = make_tensor_val(&mut module, &[12, 4]);
        let mlp_packed = make_op(&mut module, vec![("packed_rhs", Attribute::Bool(true))]);
        let wgsl_mlp_p = fused_gated_mlp_params(&module, &mlp_packed, x, w_packed, true);
        assert_eq!(wgsl_mlp_p.w_gate_idx, "n * 4u + k");
        assert_eq!(wgsl_mlp_p.w_up_idx, "(n + 6u) * 4u + k");

        let rhs_packed = make_tensor_val(&mut module, &[6, 4]);
        let qm_packed = make_op(&mut module, vec![("packed_rhs", Attribute::Bool(true))]);
        let wgsl_qm_p = qmatmul_params(&module, &qm_packed, x, rhs_packed, true);
        assert_eq!(wgsl_qm_p.b_idx, "n * 4u + k");

        let rhs_unpacked = make_tensor_val(&mut module, &[4, 5]);
        let qm_unpacked = make_op(&mut module, vec![]);
        let wgsl_qm_u = qmatmul_params(&module, &qm_unpacked, x, rhs_unpacked, true);
        assert_eq!(wgsl_qm_u.b_idx, "k * 5u + n");
    }

    #[test]
    fn test_rowwise_shape_and_norm_params() {
        let mut module = Module::new(Some("m".to_string()));
        let t_3d = make_tensor_val(&mut module, &[2, 3, 4]);
        assert_eq!(rowwise_shape(&module, t_3d, 24), (6, 4));

        let t_1d = make_tensor_val(&mut module, &[8]);
        assert_eq!(rowwise_shape(&module, t_1d, 8), (1, 8));

        let block = module.body_block();
        let scalar = module.add_block_argument(block, None, Type::Scalar(DType::F32));
        assert_eq!(rowwise_shape(&module, scalar, 12), (1, 12));

        let op_default = make_op(&mut module, vec![]);
        let (rows, cols, eps) = norm_params(&module, &op_default, t_3d, 24);
        assert_eq!((rows, cols), (6, 4));
        assert!((eps - 1e-5_f32).abs() < 1e-9);

        let op_custom = make_op(&mut module, vec![("eps", Attribute::Float(1e-6))]);
        let (rows_c, cols_c, eps_c) = norm_params(&module, &op_custom, t_3d, 24);
        assert_eq!((rows_c, cols_c), (6, 4));
        assert!((eps_c - 1e-6_f32).abs() < 1e-9);
    }

    #[test]
    fn test_batched_dot_general_dims() {
        let mut module = Module::new(Some("m".to_string()));
        let lhs_b = make_tensor_val(&mut module, &[2, 3, 4]);
        let rhs_b = make_tensor_val(&mut module, &[2, 5, 4]);
        let dims_b = DotDimensionNumbers {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![2],
            rhs_contracting_dimensions: vec![2],
        };
        assert_eq!(
            batched_dot_general_dims(&module, lhs_b, rhs_b, &dims_b),
            BatchedDotGeneralDims {
                batch_count: 2,
                m: 3,
                k: 4,
                n: 5,
                lhs_contract_first: false,
                rhs_contract_last: true,
            }
        );

        let lhs_t = make_tensor_val(&mut module, &[2, 4, 3]);
        let rhs_std = make_tensor_val(&mut module, &[2, 4, 5]);
        let dims_t = DotDimensionNumbers {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![1],
        };
        assert_eq!(
            batched_dot_general_dims(&module, lhs_t, rhs_std, &dims_t),
            BatchedDotGeneralDims {
                batch_count: 2,
                m: 3,
                k: 4,
                n: 5,
                lhs_contract_first: true,
                rhs_contract_last: false,
            }
        );

        let lhs_4d = make_tensor_val(&mut module, &[2, 3, 4, 5]);
        let rhs_4d = make_tensor_val(&mut module, &[2, 3, 5, 6]);
        let dims_4d = DotDimensionNumbers {
            lhs_batching_dimensions: vec![0, 1],
            rhs_batching_dimensions: vec![0, 1],
            lhs_contracting_dimensions: vec![3],
            rhs_contracting_dimensions: vec![2],
        };
        assert_eq!(
            batched_dot_general_dims(&module, lhs_4d, rhs_4d, &dims_4d),
            BatchedDotGeneralDims {
                batch_count: 6,
                m: 4,
                k: 5,
                n: 6,
                lhs_contract_first: false,
                rhs_contract_last: false,
            }
        );
    }

    #[test]
    fn test_reverse_dimensions() {
        let mut module = Module::new(Some("m".to_string()));
        let op_valid = make_op(
            &mut module,
            vec![("dimensions", Attribute::DenseIntArray(vec![0, -1, 2]))],
        );
        assert_eq!(reverse_dimensions(&op_valid), vec![0, 2]);

        let op_empty = make_op(&mut module, vec![]);
        assert!(reverse_dimensions(&op_empty).is_empty());
    }

    #[test]
    fn test_reduce_window_reducer_classification() {
        assert_eq!(
            ReduceWindowReducer::from_op_name(None),
            ReduceWindowReducer::Add
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("stablehlo.add")),
            ReduceWindowReducer::Add
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("stablehlo.maximum")),
            ReduceWindowReducer::Max
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("max")),
            ReduceWindowReducer::Max
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("stablehlo.minimum")),
            ReduceWindowReducer::Min
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("min")),
            ReduceWindowReducer::Min
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("stablehlo.multiply")),
            ReduceWindowReducer::Mul
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("mul")),
            ReduceWindowReducer::Mul
        );
        assert_eq!(
            ReduceWindowReducer::from_op_name(Some("custom_op")),
            ReduceWindowReducer::Add
        );
    }

    #[test]
    fn test_reduce_window_plan_nchw_pool2d() {
        let mut module = Module::new(Some("m".to_string()));
        let inp = make_tensor_val(&mut module, &[2, 3, 8, 6]);
        let out = make_tensor_val(&mut module, &[2, 3, 4, 3]);
        let spec = ReduceWindowSpec {
            window_dimensions: &[1, 1, 2, 3],
            window_strides: &[1, 1, 2, 2],
            base_dilations: &[1, 1, 1, 1],
            window_dilations: &[1, 1, 1, 2],
            padding: &[0, 0, 0, 0, 1, 0, 2, 1],
            reducer_op: Some("stablehlo.maximum"),
        };
        let Ok(plan) = reduce_window_plan(&module, inp, out, &spec) else {
            panic!("expected valid NCHW 2D pool plan");
        };
        assert_eq!(
            plan,
            ReduceWindowPlan::NchwPool2d(ReduceWindowNchwPool2dPlan {
                reducer: ReduceWindowReducer::Max,
                nc: 6,
                ih: 8,
                iw: 6,
                oh: 4,
                ow: 3,
                kh: 2,
                kw: 3,
                sh: 2,
                sw: 2,
                dh: 1,
                dw: 2,
                ph: 1,
                pw: 2,
            })
        );
    }

    #[test]
    fn test_reduce_window_plan_general_strides_and_dilations() {
        let mut module = Module::new(Some("m".to_string()));
        let inp = make_tensor_val(&mut module, &[2, 3, 4]);
        let out = make_tensor_val(&mut module, &[2, 2, 2]);
        let spec = ReduceWindowSpec {
            window_dimensions: &[1, 2, 3],
            window_strides: &[1, 2, 0],
            base_dilations: &[1, 2, -1],
            window_dilations: &[1, 1, 2],
            padding: &[0, 0, 1, 1, -1, 0],
            reducer_op: Some("stablehlo.multiply"),
        };
        let Ok(plan) = reduce_window_plan(&module, inp, out, &spec) else {
            panic!("expected valid general reduce_window plan");
        };
        assert_eq!(
            plan,
            ReduceWindowPlan::General(ReduceWindowGeneralPlan {
                reducer: ReduceWindowReducer::Mul,
                in_dims: vec![2, 3, 4],
                out_dims: vec![2, 2, 2],
                win_dims: vec![1, 2, 3],
                strides: vec![1, 2, 1],
                base_dils: vec![1, 2, 1],
                win_dils: vec![1, 1, 2],
                pad_low: vec![0, 1, -1],
                in_strides: vec![12, 4, 1],
                out_strides: vec![4, 2, 1],
                win_strides_flat: vec![6, 3, 1],
                win_total: 6,
            })
        );

        // Non-unit base_dilations on 4D NCHW falls back to General.
        let inp_4d = make_tensor_val(&mut module, &[1, 2, 4, 4]);
        let out_4d = make_tensor_val(&mut module, &[1, 2, 4, 4]);
        let spec_dil = ReduceWindowSpec {
            window_dimensions: &[1, 1, 2, 2],
            window_strides: &[1, 1, 1, 1],
            base_dilations: &[1, 1, 2, 1],
            window_dilations: &[],
            padding: &[],
            reducer_op: None,
        };
        let Ok(plan_4d) = reduce_window_plan(&module, inp_4d, out_4d, &spec_dil) else {
            panic!("expected general plan for dilated 4D input");
        };
        assert!(matches!(plan_4d, ReduceWindowPlan::General(_)));
    }

    #[test]
    fn test_reduce_window_plan_errors_and_overflows() {
        let mut module = Module::new(Some("m".to_string()));
        let block = module.body_block();
        let scalar = module.add_block_argument(block, None, Type::Scalar(DType::F32));
        let t2d = make_tensor_val(&mut module, &[2, 2]);
        let t3d = make_tensor_val(&mut module, &[2, 2, 2]);
        let empty_spec = ReduceWindowSpec {
            window_dimensions: &[],
            window_strides: &[],
            base_dilations: &[],
            window_dilations: &[],
            padding: &[],
            reducer_op: None,
        };

        let Err(err_zero) = reduce_window_plan(&module, scalar, scalar, &empty_spec) else {
            panic!("expected zero-rank error");
        };
        assert!(
            err_zero
                .to_string()
                .contains("invalid input/output ranks (0, 0)")
        );

        let Err(err_mismatch) = reduce_window_plan(&module, t2d, t3d, &empty_spec) else {
            panic!("expected mismatched-rank error");
        };
        assert!(
            err_mismatch
                .to_string()
                .contains("invalid input/output ranks (2, 3)")
        );

        let huge_nchw_in = make_tensor_val(&mut module, &[i64::MAX, 3, 2, 2]);
        let huge_nchw_out = make_tensor_val(&mut module, &[i64::MAX, 3, 1, 1]);
        let nchw_spec = ReduceWindowSpec {
            window_dimensions: &[1, 1, 2, 2],
            window_strides: &[1, 1, 1, 1],
            base_dilations: &[],
            window_dilations: &[],
            padding: &[],
            reducer_op: Some("add"),
        };
        let Err(err_nc) = reduce_window_plan(&module, huge_nchw_in, huge_nchw_out, &nchw_spec)
        else {
            panic!("expected N*C overflow error");
        };
        assert!(err_nc.to_string().contains("N*C extent overflow"));

        let win_ovf_spec = ReduceWindowSpec {
            window_dimensions: &[i64::MAX, 3],
            window_strides: &[],
            base_dilations: &[],
            window_dilations: &[],
            padding: &[],
            reducer_op: Some("add"),
        };
        let Err(err_win) = reduce_window_plan(&module, t2d, t2d, &win_ovf_spec) else {
            panic!("expected window size overflow error");
        };
        assert!(err_win.to_string().contains("window size overflow"));
    }

    #[test]
    fn test_reduce_window_general_plan_1d_fallback() {
        let mut module = Module::new(Some("m".to_string()));
        let block = module.body_block();
        let scalar_in = module.add_block_argument(block, None, Type::Scalar(DType::F32));
        let scalar_out = module.add_block_argument(block, None, Type::Scalar(DType::F32));
        let spec = ReduceWindowSpec {
            window_dimensions: &[3],
            window_strides: &[2],
            base_dilations: &[1],
            window_dilations: &[1],
            padding: &[1, 1],
            reducer_op: Some("minimum"),
        };
        let Ok(plan) = reduce_window_general_plan(&module, scalar_in, scalar_out, 8, 4, &spec)
        else {
            panic!("expected 1D fallback general plan");
        };
        assert_eq!(
            plan,
            ReduceWindowGeneralPlan {
                reducer: ReduceWindowReducer::Min,
                in_dims: vec![8],
                out_dims: vec![4],
                win_dims: vec![3],
                strides: vec![2],
                base_dils: vec![1],
                win_dils: vec![1],
                pad_low: vec![1],
                in_strides: vec![1],
                out_strides: vec![1],
                win_strides_flat: vec![1],
                win_total: 3,
            }
        );
    }

    #[test]
    fn test_gather_index_plan_general_coords_terms_and_formatting() {
        // Operand [2, 5, 4], start_indices [2, 3, 2] (index_vector_dim = 2),
        // operand_batching_dims = [0], start_indices_batching_dims = [0],
        // start_index_map = [1, 2], collapsed_slice_dims = [1],
        // offset_dims = [2], slice_sizes = [1, 1, 2] -> result [2, 3, 2].
        let spec = ResolvedGatherSpec::from_shapes_and_attrs(
            &[2, 5, 4],
            &[2, 3, 2],
            &[2, 3, 2],
            true,
            &[2],
            &[1],
            &[0],
            &[0],
            &[1, 2],
            Some(2),
            Some(&[1, 1, 2]),
        )
        .expect("resolve gather spec");

        let plan = gather_index_plan(&spec, 40, 12).expect("build gather plan");
        assert!(plan.need_si);
        assert!(plan.has_op_contrib);
        assert_eq!(plan.ivd_stride, 1);
        assert_eq!(
            plan.result_coords,
            vec![
                GatherResultCoord {
                    res_dim: 0,
                    stride: 6,
                    dim: 2,
                },
                GatherResultCoord {
                    res_dim: 1,
                    stride: 2,
                    dim: 3,
                },
                GatherResultCoord {
                    res_dim: 2,
                    stride: 1,
                    dim: 2,
                },
            ]
        );
        assert_eq!(plan.result_coords[0].index_expr(""), "i / 6");
        assert_eq!(plan.result_coords[1].index_expr(""), "(i / 2) % 3");
        assert_eq!(plan.result_coords[2].index_expr(""), "i % 2");
        assert_eq!(plan.result_coords[0].index_expr("u"), "i / 6u");
        assert_eq!(plan.result_coords[1].index_expr("u"), "(i / 2u) % 3u");
        assert_eq!(plan.result_coords[2].index_expr("u"), "i % 2u");

        assert_eq!(
            plan.si_base_terms,
            vec![
                GatherSiTerm {
                    res_dim: 0,
                    stride: 6,
                },
                GatherSiTerm {
                    res_dim: 1,
                    stride: 2,
                },
            ]
        );
        assert_eq!(plan.si_base_expr("0usize", ""), "c_0 * 6 + c_1 * 2");
        assert_eq!(plan.si_base_expr("0u", "u"), "c_0 * 6u + c_1 * 2u");

        assert_eq!(
            plan.operand_dims,
            vec![
                GatherOperandDimTerm {
                    operand_dim: 0,
                    batch_result_dim: Some(0),
                    start_index: None,
                    offset_result_dim: None,
                    operand_stride: 20,
                },
                GatherOperandDimTerm {
                    operand_dim: 1,
                    batch_result_dim: None,
                    start_index: Some(GatherStartIndexTerm {
                        index_pos: 0,
                        si_offset: 0,
                        max_start: 4,
                    }),
                    offset_result_dim: None,
                    operand_stride: 4,
                },
                GatherOperandDimTerm {
                    operand_dim: 2,
                    batch_result_dim: None,
                    start_index: Some(GatherStartIndexTerm {
                        index_pos: 1,
                        si_offset: 1,
                        max_start: 2,
                    }),
                    offset_result_dim: Some(2),
                    operand_stride: 1,
                },
            ]
        );
        assert_eq!(plan.operand_dims[0].coord_expr().as_deref(), Some("c_0"));
        assert_eq!(plan.operand_dims[1].coord_expr().as_deref(), Some("s_0"));
        assert_eq!(
            plan.operand_dims[2].coord_expr().as_deref(),
            Some("(s_1 + c_2)")
        );
        let si0 = plan.operand_dims[1].start_index.expect("si0");
        let si1 = plan.operand_dims[2].start_index.expect("si1");
        assert_eq!(si0.si_index_expr(""), "si_base");
        assert_eq!(si1.si_index_expr(""), "si_base + 1");
        assert_eq!(si1.si_index_expr("u"), "si_base + 1u");
    }

    #[test]
    fn test_gather_index_plan_implicit_ivd_empty_start_map_and_errors() {
        // Implicit index_vector_dim == start_indices.len() and scalar start_indices -> si_base 0.
        let implicit_spec = ResolvedGatherSpec::from_shapes_and_attrs(
            &[4, 3],
            &[],
            &[3],
            true,
            &[0],
            &[0],
            &[],
            &[],
            &[0],
            Some(0),
            Some(&[1, 3]),
        )
        .expect("resolve implicit ivd gather");
        let implicit_plan = gather_index_plan(&implicit_spec, 12, 1).expect("implicit plan");
        assert!(implicit_plan.need_si);
        assert_eq!(implicit_plan.ivd_stride, 0);
        assert!(implicit_plan.si_base_terms.is_empty());
        assert_eq!(implicit_plan.si_base_expr("0usize", ""), "0usize");
        assert_eq!(implicit_plan.si_base_expr("0", ""), "0");
        assert_eq!(implicit_plan.si_base_expr("0u", "u"), "0u");
        assert_eq!(implicit_plan.result_coords[0].index_expr(""), "i");

        let Err(err_tbl) = gather_index_plan(&implicit_spec, 0, 1) else {
            panic!("expected empty operand error");
        };
        assert_eq!(
            err_tbl.to_string(),
            "stablehlo.gather: operand table cannot be empty for non-empty result"
        );
        let Err(err_idx) = gather_index_plan(&implicit_spec, 12, 0) else {
            panic!("expected empty start_indices error");
        };
        assert_eq!(
            err_idx.to_string(),
            "stablehlo.gather: start_indices cannot be empty"
        );

        // Empty start_index_map: idx_len == 0 is permitted, need_si and has_op_contrib are false.
        let no_si_spec = ResolvedGatherSpec::from_shapes_and_attrs(
            &[4],
            &[2, 0],
            &[2],
            true,
            &[],
            &[0],
            &[],
            &[],
            &[],
            Some(1),
            Some(&[1]),
        )
        .expect("resolve empty start_index_map gather");
        let no_si_plan = gather_index_plan(&no_si_spec, 4, 0).expect("no-si plan");
        assert!(!no_si_plan.need_si);
        assert!(!no_si_plan.has_op_contrib);
        assert!(no_si_plan.result_coords.is_empty());
        assert!(no_si_plan.si_base_terms.is_empty());
        assert_eq!(no_si_plan.operand_dims[0].coord_expr(), None);
    }
}
