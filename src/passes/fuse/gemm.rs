//! Unified Single-Traversal GEMM Fusion (`fuse-gemm`): Horizontal Dot, Quantized Dequant-MatMul,
//! and MatMul Epilogue Fusion.

use super::epilogue::{try_fuse_dequant_at_op, try_fuse_epilogue_at_op};

use crate::ir::{
    Attribute, BlockId, DType, Dim, Location, MAX_INLINE_DENSE_ELEMENTS, Module, OpId, OpName,
    TensorType, Type, ValueDef, ValueId, format_dense_f32_literal,
};
use crate::passes::{DeadCodeEliminationPass, Pass, PassResult};
use crate::stablehlo::StableHloOp;
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;

/// Unified Single-Traversal GEMM Fusion Pass (`fuse-gemm`).
pub struct FuseGemmPass {
    pub kind: String,
}

impl Default for FuseGemmPass {
    fn default() -> Self {
        Self {
            kind: "all".to_string(),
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
            "horizontal" => Ok(FuseHorizontalDotPass.run(module)?.with_name(self.name())),
            "dequant" => Ok(FuseDequantMatmulPass.run(module)?.with_name(self.name())),
            "epilogue" => Ok(FuseMatmulEpiloguePass.run(module)?.with_name(self.name())),
            _ => PassResult::run_sequence(
                self.name(),
                module,
                &mut [
                    &mut FuseHorizontalDotPass,
                    &mut FuseDequantMatmulPass,
                    &mut FuseMatmulEpiloguePass,
                ],
            ),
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
        )?;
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
        )?;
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
        )?;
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
}

/// Executes horizontal dot collection, quantized dequant+GEMM fusion, and top-down GEMM epilogue
/// fusion (`bias`, `bias_relu`, `bias_tanh`, `bias_scale`, `bias_silu`, `bias_gelu`, and chained
/// `*_residual`) in a **single forward traversal** per block.
pub(crate) fn fuse_gemm_single_traversal(
    module: &mut Module,
    opts: GemmFusionOptions,
) -> Result<(usize, usize, usize)> {
    let mut created = 0usize;
    let mut modified = 0usize;
    let mut removed = 0usize;
    let blocks: Vec<BlockId> = module.blocks.keys().collect();

    for block_id in blocks {
        let ops = module.block_ops(block_id);
        let mut groups: IndexMap<(ValueId, usize, usize), Vec<DotCandidate>> = IndexMap::new();

        for &op_id in &ops {
            let Some(op) = module.ops.get(op_id).cloned() else {
                continue;
            };

            // 1. Collect horizontal constant-weight 2D dot_general candidates during the walk.
            if opts.do_horiz
                && let Some(cand_entry) = try_collect_horizontal_candidate(module, &op)
            {
                let (key, cand) = cand_entry;
                groups.entry(key).or_default().push(cand);
            }

            // 2. Top-down GEMM epilogue fusion (`bias`, activations, and chained `*_residual`).
            if opts.do_epi {
                let (epi_c, epi_r) = try_fuse_epilogue_at_op(module, block_id, op_id, &op);
                created += epi_c;
                removed += epi_r;
            }

            // 3. On-the-fly weight dequantization (`uniform_dequantize` -> `fused_qmatmul`).
            if opts.do_deq
                && let Some(cur_op) = module.ops.get(op_id).cloned()
            {
                created += try_fuse_dequant_at_op(module, op_id, &cur_op);
            }
        }

        // Emit horizontal concat for any `(lhs, m, k)` group with >= 2 live dot_general candidates.
        if opts.do_horiz {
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
                let (hc, hm) =
                    emit_horizontal_dot_group(module, block_id, lhs_val, m, k, &live_cands);
                created += hc;
                modified += hm;
            }
        }
    }

    Ok((created, modified, removed))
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

pub(crate) fn emit_horizontal_dot_group(
    module: &mut Module,
    block_id: BlockId,
    lhs_val: ValueId,
    m: usize,
    k: usize,
    cands: &[DotCandidate],
) -> (usize, usize) {
    let est_total_n = cands
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.n_cols));
    let est_fused_bytes = est_total_n
        .and_then(|tn| k.checked_mul(tn))
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()));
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
        let Some(fused_bytes) = fused_elems.checked_mul(std::mem::size_of::<f32>()) else {
            return (0, 0);
        };
        if (any_ref || fused_elems > MAX_INLINE_DENSE_ELEMENTS)
            && fused_bytes > module.tensor_store.remaining_bytes()
        {
            return (0, 0);
        }
        let mut fused_w = vec![0.0f32; fused_elems];
        for row in 0..k {
            let mut col_off = 0usize;
            for (idx, w_vals) in &resolved {
                let n_cols = cands[*idx].n_cols;
                let src_start = row * n_cols;
                let dst_start = row * total_n + col_off;
                fused_w[dst_start..dst_start + n_cols]
                    .copy_from_slice(&w_vals[src_start..src_start + n_cols]);
                col_off += n_cols;
            }
        }
        let indices: Vec<usize> = resolved.into_iter().map(|(i, _)| i).collect();
        (indices, fused_w, total_n, any_ref)
    };

    let w_fused_ty = TensorType {
        shape: vec![Dim::Static(k as i64), Dim::Static(total_n as i64)],
        dtype: DType::F32,
        encoding: None,
    };
    let dot_fused_ty = TensorType {
        shape: vec![Dim::Static(m as i64), Dim::Static(total_n as i64)],
        dtype: DType::F32,
        encoding: None,
    };

    let mut w_attrs = IndexMap::new();
    let w_val_attr = if any_tensor_ref || fused_w.len() > MAX_INLINE_DENSE_ELEMENTS {
        match module.tensor_store.insert_f32_tensor_ref(
            "fused_horiz_w",
            w_fused_ty.clone(),
            fused_w,
        ) {
            Ok(attr) => attr,
            Err(_) => return (0, 0),
        }
    } else {
        let raw_literal = format_dense_f32_literal(&fused_w, &w_fused_ty.shape);
        Attribute::DenseElements {
            ty: w_fused_ty.clone(),
            raw_literal,
        }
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

    let block_ops = &mut module.blocks[block_id].ops;
    block_ops.retain(|&id| id != w_fused_op && id != dot_fused_op);
    let insert_pos = block_ops
        .iter()
        .position(|&id| id == first_dot_id)
        .unwrap_or(0);
    block_ops.insert(insert_pos, w_fused_op);
    block_ops.insert(insert_pos + 1, dot_fused_op);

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

        let op_mut = &mut module.ops[cand.dot_op_id];
        op_mut.name = OpName::new("stablehlo", "slice");
        op_mut.operands = SmallVec::from_slice(&[dot_fused_val]);
        op_mut.attributes = slice_attrs;
        op_mut.custom_syntax = true;
        let _ = cand.result_val;
        col_off += n_i64;
        modified += 1;
    }

    (2, modified)
}
