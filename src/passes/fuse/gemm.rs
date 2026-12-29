//! Unified Single-Traversal GEMM Fusion (`fuse-gemm`): Horizontal Dot, Quantized Dequant-MatMul,
//! and MatMul Epilogue Fusion.

use super::epilogue::{try_fuse_dequant_at_op, try_fuse_epilogue_at_op};

use crate::ir::{
    Attribute, BlockId, ConstantWriteOptions, DType, Dim, INLINE_WEIGHT_PROMOTION_THRESHOLD,
    Location, Module, OpId, OpName, TensorType, Type, ValueDef, ValueId,
};
use crate::passes::{DeadCodeEliminationPass, Pass, PassResult};
use crate::stablehlo::StableHloOp;
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;

/// Unified Single-Traversal GEMM Fusion Pass (`fuse-gemm`).
pub struct FuseGemmPass {
    pub kind: String,
    pub pack_horizontal_weights: bool,
}

impl Default for FuseGemmPass {
    fn default() -> Self {
        Self {
            kind: "all".to_string(),
            pack_horizontal_weights: false,
        }
    }
}

impl Pass for FuseGemmPass {
    fn name(&self) -> &'static str {
        "fuse-gemm"
    }

    fn description(&self) -> &'static str {
        "Unified GEMM fusion (horizontal QKV/MLP dot, dequant+GEMM, and GEMM+epilogue)"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "fuse-horizontal-dot",
            "fuse-dequant-matmul",
            "fuse-matmul-epilogue",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let k = self.kind.to_ascii_lowercase();
        match k.as_str() {
            "horizontal" => {
                let (created, modified, mut removed) = fuse_gemm_single_traversal(
                    module,
                    GemmFusionOptions {
                        do_horiz: true,
                        pack_horiz: self.pack_horizontal_weights,
                        ..GemmFusionOptions::default()
                    },
                );
                if created > 0 || modified > 0 {
                    let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
                    removed += dce_res.ops_removed;
                }
                Ok(PassResult {
                    pass_name: self.name().to_string(),
                    changed: created > 0 || modified > 0,
                    ops_removed: removed,
                    ops_modified: modified,
                    ops_created: created,
                })
            }
            "dequant" => Ok(FuseDequantMatmulPass.run(module)?.with_name(self.name())),
            "epilogue" => Ok(FuseMatmulEpiloguePass.run(module)?.with_name(self.name())),
            _ => {
                let (created, modified, mut removed) = fuse_gemm_single_traversal(
                    module,
                    GemmFusionOptions {
                        do_horiz: true,
                        do_deq: true,
                        do_epi: true,
                        pack_horiz: self.pack_horizontal_weights,
                    },
                );
                if created > 0 || modified > 0 || removed > 0 {
                    let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
                    removed += dce_res.ops_removed;
                }
                Ok(PassResult {
                    pass_name: self.name().to_string(),
                    changed: created > 0 || modified > 0 || removed > 0,
                    ops_removed: removed,
                    ops_modified: modified,
                    ops_created: created,
                })
            }
        }
    }
}

/// Horizontal GEMM / QKV Projection Fusion Pass (`fuse-horizontal-dot`).
pub struct FuseHorizontalDotPass;

pub(crate) struct DotCandidate {
    pub(crate) dot_op_id: OpId,
    pub(crate) weight_op_id: OpId,
    pub(crate) result_val: ValueId,
    pub(crate) m_rows: usize,
    pub(crate) k_dim: usize,
    pub(crate) n_cols: usize,
}

impl Pass for FuseHorizontalDotPass {
    fn name(&self) -> &'static str {
        "fuse-horizontal-dot"
    }

    fn description(&self) -> &'static str {
        "Horizontally fuses parallel dot_general ops sharing an LHS input (e.g. Q/K/V projections)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let (created, modified, mut removed) = fuse_gemm_single_traversal(
            module,
            GemmFusionOptions {
                do_horiz: true,
                ..GemmFusionOptions::default()
            },
        );
        if created > 0 || modified > 0 {
            let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
            removed += dce_res.ops_removed;
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0 || modified > 0,
            ops_removed: removed,
            ops_modified: modified,
            ops_created: created,
        })
    }
}

/// Quantized MatMul Fusion Pass (`fuse-dequant-matmul`).
pub struct FuseDequantMatmulPass;

impl Pass for FuseDequantMatmulPass {
    fn name(&self) -> &'static str {
        "fuse-dequant-matmul"
    }

    fn description(&self) -> &'static str {
        "Fuses uniform_dequantize + dot_general into on-the-fly quantized GEMM (fused_qmatmul)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let (created, _, mut removed) = fuse_gemm_single_traversal(
            module,
            GemmFusionOptions {
                do_deq: true,
                ..GemmFusionOptions::default()
            },
        );
        if created > 0 {
            let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
            removed += dce_res.ops_removed;
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0 || removed > 0,
            ops_removed: removed,
            ops_modified: 0,
            ops_created: created,
        })
    }
}

/// Generalized MatMul Epilogue Fusion (`fuse-matmul-epilogue`).
pub struct FuseMatmulEpiloguePass;

impl Pass for FuseMatmulEpiloguePass {
    fn name(&self) -> &'static str {
        "fuse-matmul-epilogue"
    }

    fn description(&self) -> &'static str {
        "Fuses dot_general + bias add (+ relu/tanh/silu/scale epilogue) into stablehlo.composite"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let (created, _, mut removed) = fuse_gemm_single_traversal(
            module,
            GemmFusionOptions {
                do_epi: true,
                ..GemmFusionOptions::default()
            },
        );
        if created > 0 || removed > 0 {
            let dce_res = DeadCodeEliminationPass::ssa_only().run(module)?;
            removed += dce_res.ops_removed;
        }
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0 || removed > 0,
            ops_removed: removed,
            ops_modified: 0,
            ops_created: created,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GemmFusionOptions {
    pub do_horiz: bool,
    pub do_deq: bool,
    pub do_epi: bool,
    pub pack_horiz: bool,
}

/// Executes horizontal dot collection, quantized dequant+GEMM fusion, and top-down GEMM epilogue
/// fusion (`bias`, `bias_relu`, `bias_tanh`, `bias_scale`, `bias_silu`, `bias_gelu`, and chained
/// `*_residual`) in a **single forward traversal** per block.
pub(crate) fn fuse_gemm_single_traversal(
    module: &mut Module,
    opts: GemmFusionOptions,
) -> (usize, usize, usize) {
    let mut created = 0usize;
    let mut modified = 0usize;
    let mut removed = 0usize;
    let blocks: Vec<BlockId> = module.blocks.keys().collect();

    for block_id in blocks {
        let ops = module.block_ops(block_id);
        let mut groups: IndexMap<(ValueId, usize, usize), Vec<DotCandidate>> = IndexMap::new();
        let mut epi_ops: Vec<OpId> = Vec::new();
        let mut deq_ops: Vec<OpId> = Vec::new();

        for &op_id in &ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            if op.name.dialect != "stablehlo" {
                continue;
            }

            // 1. Collect horizontal constant-weight 2D dot_general candidates during the walk.
            if opts.do_horiz
                && op.name.name == "dot_general"
                && let Some(cand_entry) = try_collect_horizontal_candidate(module, op)
            {
                let (key, cand) = cand_entry;
                groups.entry(key).or_default().push(cand);
            }

            // 2. Collect top-down GEMM epilogue candidates (`bias`, activations, `*_residual`).
            if opts.do_epi
                && matches!(
                    op.name.name.as_str(),
                    "divide" | "multiply" | "maximum" | "tanh" | "add"
                )
            {
                epi_ops.push(op_id);
            }

            // 3. Collect on-the-fly weight dequantization candidates.
            if opts.do_deq
                && (op.name.name == "dot_general"
                    || (op.name.name == "composite"
                        && op.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.fused_matmul_epilogue")))
            {
                deq_ops.push(op_id);
            }
        }

        // Apply horizontal concat first so parallel projections sharing an LHS are fused
        // before epilogue fusion can consume one of the individual dot_general ops.
        if opts.do_horiz {
            let mut pending_moves: Vec<(OpId, [OpId; 2])> = Vec::new();
            for ((lhs_val, m, k), cands) in groups {
                let live_cands: Vec<DotCandidate> = cands
                    .into_iter()
                    .filter(|c| {
                        module
                            .ops
                            .get(c.dot_op_id)
                            .is_some_and(|op| op.is_op("stablehlo", "dot_general"))
                    })
                    .collect();
                if live_cands.len() < 2 {
                    continue;
                }
                let (hc, hm) = emit_horizontal_dot_group(
                    module,
                    block_id,
                    lhs_val,
                    m,
                    k,
                    &live_cands,
                    opts.pack_horiz,
                    &mut pending_moves,
                );
                created += hc;
                modified += hm;
            }
            apply_batched_moves_before(module, block_id, &pending_moves);
        }

        // Apply top-down GEMM epilogue fusion on the collected candidate ops.
        if opts.do_epi {
            for op_id in epi_ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                let op_owned = op.clone();
                let (epi_c, epi_r) = try_fuse_epilogue_at_op(module, block_id, op_id, &op_owned);
                created += epi_c;
                removed += epi_r;
                if (epi_c > 0 || epi_r > 0) && opts.do_deq {
                    deq_ops.push(op_id);
                }
            }
        }

        // Apply on-the-fly weight dequantization (`uniform_dequantize` -> `fused_qmatmul`).
        if opts.do_deq {
            for op_id in deq_ops {
                if let Some(cur_op) = module.ops.get(op_id)
                    && (cur_op.is_op("stablehlo", "dot_general")
                        || (cur_op.is_op("stablehlo", "composite")
                            && cur_op.attributes.get("name").and_then(|a| a.as_str())
                                == Some("castforge.fused_matmul_epilogue")))
                {
                    let cur_op_owned = cur_op.clone();
                    created += try_fuse_dequant_at_op(module, op_id, &cur_op_owned);
                }
            }
        }
    }

    (created, modified, removed)
}

pub(crate) fn try_collect_horizontal_candidate(
    module: &Module,
    op: &crate::ir::Operation,
) -> Option<((ValueId, usize, usize), DotCandidate)> {
    let StableHloOp::DotGeneral {
        lhs,
        rhs,
        dimension_numbers: dims,
        result,
    } = StableHloOp::from_op(op)?
    else {
        return None;
    };
    if !dims.lhs_batching_dimensions.is_empty()
        || !dims.rhs_batching_dimensions.is_empty()
        || dims.lhs_contracting_dimensions != [1]
        || dims.rhs_contracting_dimensions != [0]
    {
        return None;
    }
    let (lhs_ty, rhs_ty) = (
        module.values[lhs].ty.as_tensor()?,
        module.values[rhs].ty.as_tensor()?,
    );
    if lhs_ty.dtype != DType::F32
        || rhs_ty.dtype != DType::F32
        || lhs_ty.shape.len() != 2
        || rhs_ty.shape.len() != 2
    {
        return None;
    }
    let (Dim::Static(m), Dim::Static(k_lhs), Dim::Static(k_rhs), Dim::Static(n)) = (
        &lhs_ty.shape[0],
        &lhs_ty.shape[1],
        &rhs_ty.shape[0],
        &rhs_ty.shape[1],
    ) else {
        return None;
    };
    if k_lhs != k_rhs || *m <= 0 || *k_lhs <= 0 || *n <= 0 {
        return None;
    }
    let (m_usize, k_usize, n_usize) = (*m as usize, *k_lhs as usize, *n as usize);
    let ValueDef::OpResult { op: w_op_id, .. } = module.values[rhs].def else {
        return None;
    };
    let w_op = module.ops.get(w_op_id)?;
    if !w_op.is_op("stablehlo", "constant") || !w_op.attributes.contains_key("value") {
        return None;
    }
    Some((
        (lhs, m_usize, k_usize),
        DotCandidate {
            dot_op_id: op.id,
            weight_op_id: w_op_id,
            result_val: result,
            m_rows: m_usize,
            k_dim: k_usize,
            n_cols: n_usize,
        },
    ))
}

const TRANSPOSE_BLOCK_SIZE: usize = 32;

/// Transposes a row-major `[rows, cols]` matrix in `src` into a row-major `[cols, rows]` matrix
/// in `dst` using cache-blocked tiling.
pub(crate) fn transpose_f32_blocked_into(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    if rows == 0 || cols == 0 {
        return;
    }
    let Some(expected) = rows.checked_mul(cols) else {
        return;
    };
    if src.len() < expected || dst.len() < expected {
        return;
    }
    if rows == 1 || cols == 1 {
        dst[..expected].copy_from_slice(&src[..expected]);
        return;
    }
    for r0 in (0..rows).step_by(TRANSPOSE_BLOCK_SIZE) {
        let r_end = (r0 + TRANSPOSE_BLOCK_SIZE).min(rows);
        for c0 in (0..cols).step_by(TRANSPOSE_BLOCK_SIZE) {
            let c_end = (c0 + TRANSPOSE_BLOCK_SIZE).min(cols);
            for c in c0..c_end {
                let dst_row = &mut dst[c * rows + r0..c * rows + r_end];
                for (dr, r) in (r0..r_end).enumerate() {
                    dst_row[dr] = src[r * cols + c];
                }
            }
        }
    }
}

/// Applies batched `(anchor_op, [w_op, dot_op])` placements in a single O(N) pass over `block_id`.
pub(crate) fn apply_batched_moves_before(
    module: &mut Module,
    block_id: BlockId,
    moves: &[(OpId, [OpId; 2])],
) {
    if moves.is_empty() {
        return;
    }
    let Some(blk) = module.blocks.get(block_id) else {
        return;
    };
    let mut moved_set = std::collections::HashSet::with_capacity(moves.len() * 2);
    let mut before_map: std::collections::HashMap<OpId, SmallVec<[OpId; 2]>> =
        std::collections::HashMap::with_capacity(moves.len());
    for &(anchor, pair) in moves {
        let entry = before_map.entry(anchor).or_default();
        for op_id in pair {
            if op_id != anchor && moved_set.insert(op_id) {
                entry.push(op_id);
            }
        }
    }
    let mut new_ops = Vec::with_capacity(blk.ops.len());
    for &op_id in &blk.ops {
        if moved_set.contains(&op_id) {
            continue;
        }
        if let Some(prefix) = before_map.remove(&op_id) {
            new_ops.extend(prefix);
        }
        new_ops.push(op_id);
    }
    for &(anchor, _) in moves {
        if let Some(prefix) = before_map.remove(&anchor) {
            new_ops.extend(prefix);
        }
    }
    module.set_block_ops(block_id, new_ops);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_horizontal_dot_group(
    module: &mut Module,
    block_id: BlockId,
    lhs_val: ValueId,
    m: usize,
    k: usize,
    cands: &[DotCandidate],
    pack_weights: bool,
    pending_moves: &mut Vec<(OpId, [OpId; 2])>,
) -> (usize, usize) {
    let est_total_n = cands
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.n_cols));
    let est_fused_bytes = est_total_n
        .and_then(|tn| k.checked_mul(tn))
        .and_then(|elems| elems.checked_mul(size_of::<f32>()));
    if est_fused_bytes.is_none_or(|b| b > module.tensor_store.remaining_bytes()) {
        return (0, 0);
    }
    let (resolved_indices, fused_w, total_n, any_tensor_ref) = {
        let mut resolved: Vec<(usize, std::borrow::Cow<'_, [f32]>)> =
            Vec::with_capacity(cands.len());
        let mut any_ref = false;
        for (idx, cand) in cands.iter().enumerate() {
            let Some(w_op) = module.ops.get(cand.weight_op_id) else {
                continue;
            };
            if !w_op.is_op("stablehlo", "constant") {
                continue;
            }
            let Some(w_attr) = w_op.attributes.get("value") else {
                continue;
            };
            let Some(expected_len) = cand.k_dim.checked_mul(cand.n_cols) else {
                continue;
            };
            let Some(w_vals) =
                module
                    .tensor_store
                    .resolve_f32_constant_cow(None, w_attr, expected_len)
            else {
                continue;
            };
            if w_vals.len() != expected_len {
                continue;
            }
            if matches!(w_attr, Attribute::TensorRef { .. }) {
                any_ref = true;
            }
            resolved.push((idx, w_vals));
        }
        if resolved.len() < 2 {
            return (0, 0);
        }
        let total_n: usize = resolved.iter().map(|(i, _)| cands[*i].n_cols).sum();
        let Some(fused_elems) = k.checked_mul(total_n) else {
            return (0, 0);
        };
        let Some(fused_bytes) = fused_elems.checked_mul(size_of::<f32>()) else {
            return (0, 0);
        };
        if (any_ref || fused_elems > INLINE_WEIGHT_PROMOTION_THRESHOLD)
            && fused_bytes > module.tensor_store.remaining_bytes()
        {
            return (0, 0);
        }
        let fused_w = if pack_weights {
            let mut buf = Vec::with_capacity(fused_elems);
            buf.resize(fused_elems, 0.0_f32);
            let mut col_off = 0usize;
            for (idx, w_vals) in &resolved {
                let n_cols = cands[*idx].n_cols;
                let dst_start = col_off * k;
                let dst_end = dst_start + n_cols * k;
                transpose_f32_blocked_into(w_vals, k, n_cols, &mut buf[dst_start..dst_end]);
                col_off += n_cols;
            }
            buf
        } else {
            let mut buf = Vec::with_capacity(fused_elems);
            for row in 0..k {
                for (idx, w_vals) in &resolved {
                    let n_cols = cands[*idx].n_cols;
                    let src_start = row * n_cols;
                    buf.extend_from_slice(&w_vals[src_start..src_start + n_cols]);
                }
            }
            buf
        };
        let indices: Vec<usize> = resolved.into_iter().map(|(i, _)| i).collect();
        (indices, fused_w, total_n, any_ref)
    };

    let w_fused_ty = if pack_weights {
        TensorType {
            shape: vec![Dim::Static(total_n as i64), Dim::Static(k as i64)],
            dtype: DType::F32,
            encoding: None,
        }
    } else {
        TensorType {
            shape: vec![Dim::Static(k as i64), Dim::Static(total_n as i64)],
            dtype: DType::F32,
            encoding: None,
        }
    };
    let dot_fused_ty = TensorType {
        shape: vec![Dim::Static(m as i64), Dim::Static(total_n as i64)],
        dtype: DType::F32,
        encoding: None,
    };

    let mut w_attrs = IndexMap::new();
    let Ok(w_val_attr) = module.tensor_store.write_f32_constant(
        "fused_horiz_w",
        None,
        w_fused_ty.clone(),
        fused_w,
        ConstantWriteOptions {
            force_tensor_ref: any_tensor_ref,
            allow_overwrite_existing: false,
        },
    ) else {
        return (0, 0);
    };
    w_attrs.insert("value".to_string(), w_val_attr);

    let first_dot_id = cands[resolved_indices[0]].dot_op_id;
    let mut dot_attrs = module.ops[first_dot_id].attributes.clone();
    dot_attrs.insert(
        "castforge.horizontal_weights_folded".to_string(),
        Attribute::Bool(true),
    );
    dot_attrs.insert(
        "castforge.horizontal_fused_count".to_string(),
        Attribute::Int(resolved_indices.len() as i64),
    );
    if pack_weights {
        dot_attrs.insert(
            "lhs_contracting_dimensions".to_string(),
            Attribute::DenseIntArray(vec![1]),
        );
        dot_attrs.insert(
            "rhs_contracting_dimensions".to_string(),
            Attribute::DenseIntArray(vec![1]),
        );
        dot_attrs.insert("packed_rhs".to_string(), Attribute::Bool(true));
    }

    let w_fused_op = module.add_operation(
        block_id,
        OpName::new("stablehlo", "constant"),
        SmallVec::new(),
        vec![(None, Type::Tensor(w_fused_ty))],
        w_attrs,
        Vec::new(),
        false,
        Location::Unknown,
    );
    let w_fused_val = module.ops[w_fused_op].results[0];

    let dot_fused_op = module.add_operation(
        block_id,
        OpName::new("stablehlo", "dot_general"),
        SmallVec::from_slice(&[lhs_val, w_fused_val]),
        vec![(None, Type::Tensor(dot_fused_ty))],
        dot_attrs,
        Vec::new(),
        false,
        Location::Unknown,
    );
    let dot_fused_val = module.ops[dot_fused_op].results[0];

    pending_moves.push((first_dot_id, [w_fused_op, dot_fused_op]));

    let mut col_off = 0i64;
    let mut modified = 0usize;
    for idx in resolved_indices {
        let cand = &cands[idx];
        let n_i64 = cand.n_cols as i64;
        let mut slice_attrs = IndexMap::new();
        slice_attrs.insert(
            "start_indices".to_string(),
            Attribute::DenseIntArray(vec![0, col_off]),
        );
        slice_attrs.insert(
            "limit_indices".to_string(),
            Attribute::DenseIntArray(vec![cand.m_rows as i64, col_off + n_i64]),
        );
        slice_attrs.insert("strides".to_string(), Attribute::DenseIntArray(vec![1, 1]));

        module.set_operands(cand.dot_op_id, SmallVec::from_slice(&[dot_fused_val]));
        let op_mut = &mut module.ops[cand.dot_op_id];
        op_mut.name = OpName::new("stablehlo", "slice");
        op_mut.attributes = slice_attrs;
        op_mut.custom_syntax = true;
        let _ = cand.result_val;
        col_off += n_i64;
        modified += 1;
    }

    (2, modified)
}
