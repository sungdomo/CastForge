//! Structured tiled GEMM code generation for CPU (C99, Rust) and GPU (CUDA, HIP, MSL, OpenCL,
//! WGSL) backends from [`TiledGemmStmt`].

use super::loop_emit::{
    C99LoopEmitOptions, LoopDialect, target_type_name, target_zero_lit,
    write_c99_omp_or_unroll_pragma, write_indent, write_top_loop_expr_for_dst,
    write_wgsl_buf_access,
};
use crate::ir::{
    BinaryLoopOp, GemmEpilogueAct, GemmRhsDequant, GemmTileOrder, IndexExpr, LoopDType, LoopExpr,
    TiledGemmStmt, UnaryLoopOp,
};
use anyhow::{Result, bail};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::fmt::Write;

/// Portable per-workgroup shared-memory budget (16 KiB, compatible with WebGPU & OpenCL minimums).
pub(crate) const GPU_GEMM_MAX_SHARED_BYTES: usize = 16 * 1024;

/// Maximum per-thread accumulator elements in GPU tiled GEMM to keep register pressure portable.
const GPU_GEMM_MAX_ELEMS_PER_THREAD: usize = 16;

/// Maximum CPU stack accumulator tile edge (`64 * 64 = 4096` elements <= 32 KiB on stack).
const CPU_GEMM_MAX_STACK_TILE: usize = 64;

/// Returns the byte size of one shared-memory tile element in `dialect`.
pub(crate) fn gpu_shared_elem_bytes(acc_dtype: LoopDType, dialect: LoopDialect) -> usize {
    match dialect {
        LoopDialect::Wgsl => 4,
        LoopDialect::Msl => {
            if acc_dtype == LoopDType::F64 {
                4
            } else {
                acc_dtype.byte_size().max(1)
            }
        }
        _ => acc_dtype.byte_size().max(1),
    }
}

/// Resolves effective `(tile_m, tile_n, tile_k)` for a GPU tiled GEMM within the 16 KiB
/// workgroup shared-memory budget and per-thread register budget.
pub(crate) fn resolve_gpu_gemm_tiles(
    g: &TiledGemmStmt,
    wg_size: u32,
    dialect: LoopDialect,
) -> (usize, usize, usize) {
    let sh_bytes = gpu_shared_elem_bytes(g.acc_dtype, dialect);
    let wg = (wg_size as usize).max(1);
    let mut tm = g.tile_m.max(1).min(g.m.max(1));
    let mut tn = g.tile_n.max(1).min(g.n.max(1));
    let mut tk = g.tile_k.max(1).min(g.k.max(1));

    while tm
        .saturating_mul(tk)
        .saturating_add(tk.saturating_mul(tn))
        .saturating_mul(sh_bytes)
        > GPU_GEMM_MAX_SHARED_BYTES
    {
        if tk >= tm && tk >= tn && tk > 1 {
            tk = (tk / 2).max(1);
        } else if tm >= tn && tm > 1 {
            tm = (tm / 2).max(1);
        } else if tn > 1 {
            tn = (tn / 2).max(1);
        } else {
            break;
        }
    }

    while tm.saturating_mul(tn).div_ceil(wg) > GPU_GEMM_MAX_ELEMS_PER_THREAD && (tm > 1 || tn > 1) {
        if tm >= tn && tm > 1 {
            tm = (tm / 2).max(1);
        } else if tn > 1 {
            tn = (tn / 2).max(1);
        } else {
            break;
        }
    }

    (tm, tn, tk)
}

/// Computes the 1D workgroup count (`batch * ceil(m / tm) * ceil(n / tn)`) for a GPU tiled GEMM.
pub(crate) fn gpu_gemm_workgroups_x(
    g: &TiledGemmStmt,
    wg_size: u32,
    dialect: LoopDialect,
) -> Result<u32> {
    let (tm, tn, _) = resolve_gpu_gemm_tiles(g, wg_size, dialect);
    let tiles_m = g.m.max(1).div_ceil(tm);
    let tiles_n = g.n.max(1).div_ceil(tn);
    let total = g
        .batch
        .max(1)
        .checked_mul(tiles_m)
        .and_then(|v| v.checked_mul(tiles_n))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "tiled GEMM workgroup count overflows usize (batch={}, tiles_m={}, tiles_n={})",
                g.batch,
                tiles_m,
                tiles_n
            )
        })?;
    let total_u32 = u32::try_from(total.max(1))
        .map_err(|_| anyhow::anyhow!("tiled GEMM workgroup count {total} overflows u32"))?;
    if total_u32 == 0 {
        bail!("tiled GEMM workgroup count must be >= 1");
    }
    Ok(total_u32)
}

fn gelu_expr(x: LoopExpr) -> LoopExpr {
    let x2 = LoopExpr::binary(BinaryLoopOp::Mul, x.clone(), x.clone());
    let x3 = LoopExpr::binary(BinaryLoopOp::Mul, x2, x.clone());
    let inner = LoopExpr::binary(
        BinaryLoopOp::Mul,
        LoopExpr::f32(0.797_884_6),
        LoopExpr::binary(
            BinaryLoopOp::Add,
            x.clone(),
            LoopExpr::binary(BinaryLoopOp::Mul, LoopExpr::f32(0.044_715), x3),
        ),
    );
    LoopExpr::binary(
        BinaryLoopOp::Mul,
        LoopExpr::binary(BinaryLoopOp::Mul, LoopExpr::f32(0.5), x),
        LoopExpr::binary(
            BinaryLoopOp::Add,
            LoopExpr::f32(1.0),
            LoopExpr::unary(UnaryLoopOp::Tanh, inner),
        ),
    )
}

fn build_lhs_load_expr(g: &TiledGemmStmt, lhs_idx: IndexExpr) -> LoopExpr {
    let raw = LoopExpr::load(g.lhs.clone(), lhs_idx);
    match g.lhs_prologue {
        Some(op) => LoopExpr::unary(op, raw),
        None => raw,
    }
}

fn build_rhs_load_expr(g: &TiledGemmStmt, rhs_idx: IndexExpr, j_expr: IndexExpr) -> LoopExpr {
    let raw = LoopExpr::load(g.rhs.clone(), rhs_idx);
    match &g.rhs_dequant {
        Some(GemmRhsDequant::PerColScale { scale_buf }) => {
            LoopExpr::binary(BinaryLoopOp::Mul, raw, LoopExpr::load(scale_buf, j_expr))
        }
        Some(GemmRhsDequant::AffineI8 { scale, zero_point }) => {
            LoopExpr::dequant_i8(raw, *scale, *zero_point)
        }
        None => raw,
    }
}

fn build_epilogue_expr(
    g: &TiledGemmStmt,
    acc_expr: LoopExpr,
    j_expr: IndexExpr,
    out_idx: IndexExpr,
) -> LoopExpr {
    let Some(ep) = &g.epilogue else {
        return acc_expr;
    };
    let bias_idx = if ep.bias_broadcast_n {
        j_expr.clone()
    } else {
        out_idx.clone()
    };
    let base = LoopExpr::binary(
        BinaryLoopOp::Add,
        acc_expr,
        LoopExpr::load(ep.bias.clone(), bias_idx),
    );
    let act_expr = match &ep.activation {
        GemmEpilogueAct::None => base,
        GemmEpilogueAct::Relu => LoopExpr::binary(BinaryLoopOp::Max, base, LoopExpr::f32(0.0)),
        GemmEpilogueAct::Silu => {
            let sig = LoopExpr::unary(UnaryLoopOp::Logistic, base.clone());
            LoopExpr::binary(BinaryLoopOp::Mul, base, sig)
        }
        GemmEpilogueAct::Gelu => gelu_expr(base),
        GemmEpilogueAct::Tanh => LoopExpr::unary(UnaryLoopOp::Tanh, base),
        GemmEpilogueAct::BiasScale { scale_buf } => {
            LoopExpr::binary(BinaryLoopOp::Mul, base, LoopExpr::load(scale_buf, j_expr))
        }
    };
    match &ep.residual {
        Some(res) => LoopExpr::binary(
            BinaryLoopOp::Add,
            act_expr,
            LoopExpr::load(res.clone(), out_idx),
        ),
        None => act_expr,
    }
}

fn dtypes_with_locals(
    buf_dtypes: &IndexMap<String, LoopDType>,
    acc_dtype: LoopDType,
    extra_names: &[&str],
) -> IndexMap<String, LoopDType> {
    let mut map = buf_dtypes.clone();
    for &name in extra_names {
        map.insert(name.to_string(), acc_dtype);
    }
    map
}

fn write_c99_vec_pragma(
    out: &mut String,
    indent: usize,
    c99_opts: C99LoopEmitOptions,
    vectorized: bool,
    unroll: usize,
) -> Result<()> {
    if vectorized && c99_opts.enable_openmp {
        write_c99_omp_or_unroll_pragma(out, indent, "#pragma omp simd", unroll)?;
    } else if unroll > 1 {
        writeln!(out, "#if defined(__clang__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma clang loop unroll_count({unroll})")?;
        writeln!(out, "#elif defined(__GNUC__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma GCC unroll {unroll}")?;
        writeln!(out, "#endif")?;
    } else if vectorized {
        writeln!(out, "#if defined(__clang__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma clang loop vectorize(enable)")?;
        writeln!(out, "#elif defined(__GNUC__)")?;
        write_indent(out, indent);
        writeln!(out, "#pragma GCC ivdep")?;
        writeln!(out, "#endif")?;
    }
    Ok(())
}

/// Emits cache-blocked C99 loops for [`TiledGemmStmt`].
pub(crate) fn emit_c99_tiled_gemm(
    out: &mut String,
    g: &TiledGemmStmt,
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
    c99_opts: C99LoopEmitOptions,
    in_parallel_region: bool,
) -> Result<()> {
    let m = g.m.max(1);
    let k = g.k.max(1);
    let n = g.n.max(1);
    let batch = g.batch.max(1);
    let tm = g.tile_m.max(1).min(m).min(CPU_GEMM_MAX_STACK_TILE);
    let tn = g.tile_n.max(1).min(n).min(CPU_GEMM_MAX_STACK_TILE);
    let tk = g.tile_k.max(1).min(k);
    let acc_ty = target_type_name(g.acc_dtype, LoopDialect::C99);
    let zero = target_zero_lit(g.acc_dtype, LoopDialect::C99);
    let dst_dt = buf_dtypes.get(&g.dst).copied().unwrap_or(LoopDType::F32);
    let dtypes = dtypes_with_locals(buf_dtypes, g.acc_dtype, &["cf_acc", "cf_a_val", "cf_b_val"]);

    let emit_parallel = c99_opts.enable_openmp && !in_parallel_region && g.parallel;
    let mut cur = indent;

    if batch > 1 {
        if emit_parallel {
            write_c99_omp_or_unroll_pragma(
                out,
                cur,
                "#pragma omp parallel for schedule(static) \
                 if(cf_num_threads != 1) num_threads(cf_num_threads)",
                1,
            )?;
        }
        write_indent(out, cur);
        writeln!(out, "for (int cf_b = 0; cf_b < {batch}; ++cf_b) {{")?;
        cur += 1;
        write_indent(out, cur);
        writeln!(out, "const int cf_b_lhs = cf_b * {};", m * k)?;
        write_indent(out, cur);
        writeln!(out, "const int cf_b_rhs = cf_b * {};", k * n)?;
        write_indent(out, cur);
        writeln!(out, "const int cf_b_out = cf_b * {};", m * n)?;
    }

    let lhs_idx = {
        let base = if g.lhs_transposed {
            IndexExpr::var("p") * IndexExpr::u(m) + IndexExpr::var("i")
        } else {
            IndexExpr::var("i") * IndexExpr::u(k) + IndexExpr::var("p")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_lhs") + base
        } else {
            base
        }
    };
    let rhs_idx = {
        let base = if g.packed_rhs {
            IndexExpr::var("j") * IndexExpr::u(k) + IndexExpr::var("p")
        } else {
            IndexExpr::var("p") * IndexExpr::u(n) + IndexExpr::var("j")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_rhs") + base
        } else {
            base
        }
    };
    let lhs_expr = build_lhs_load_expr(g, lhs_idx);
    let rhs_expr = build_rhs_load_expr(g, rhs_idx, IndexExpr::var("j"));
    let mac_expr = LoopExpr::binary(
        BinaryLoopOp::Add,
        LoopExpr::var("cf_acc"),
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::var("cf_a_val"),
            LoopExpr::var("cf_b_val"),
        ),
    );
    let ep_expr = build_epilogue_expr(
        g,
        LoopExpr::var("cf_acc"),
        IndexExpr::var("j"),
        IndexExpr::var("cf_out_idx"),
    );

    if g.loop_order == GemmTileOrder::Mnk && g.packed_rhs {
        if batch == 1 && emit_parallel {
            write_c99_omp_or_unroll_pragma(
                out,
                cur,
                "#pragma omp parallel for schedule(static) \
                 if(cf_num_threads != 1) num_threads(cf_num_threads)",
                1,
            )?;
        }
        write_indent(out, cur);
        writeln!(out, "for (int i_tile = 0; i_tile < {m}; i_tile += {tm}) {{")?;
        write_indent(out, cur + 1);
        writeln!(
            out,
            "const int i_end = (i_tile + {tm} < {m}) ? (i_tile + {tm}) : {m};"
        )?;
        write_indent(out, cur + 1);
        writeln!(out, "for (int j_tile = 0; j_tile < {n}; j_tile += {tn}) {{")?;
        write_indent(out, cur + 2);
        writeln!(
            out,
            "const int j_end = (j_tile + {tn} < {n}) ? (j_tile + {tn}) : {n};"
        )?;
        write_indent(out, cur + 2);
        writeln!(out, "for (int i = i_tile; i < i_end; ++i) {{")?;
        write_indent(out, cur + 3);
        writeln!(out, "for (int j = j_tile; j < j_end; ++j) {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "{acc_ty} cf_acc = {zero};")?;
        write_indent(out, cur + 4);
        writeln!(out, "for (int p_tile = 0; p_tile < {k}; p_tile += {tk}) {{")?;
        write_indent(out, cur + 5);
        writeln!(
            out,
            "const int p_end = (p_tile + {tk} < {k}) ? (p_tile + {tk}) : {k};"
        )?;
        // `p` reduces into outer scalar `cf_acc`, so suppress `#pragma omp simd` / `ivdep`
        // (while still honoring explicit `unroll > 1`) to avoid an OpenMP SIMD data race.
        write_c99_vec_pragma(out, cur + 5, c99_opts, false, g.unroll)?;
        write_indent(out, cur + 5);
        writeln!(out, "for (int p = p_tile; p < p_end; ++p) {{")?;
        write_indent(out, cur + 6);
        write!(out, "{acc_ty} cf_a_val = ")?;
        write_top_loop_expr_for_dst(out, &lhs_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        write!(out, "{acc_ty} cf_b_val = ")?;
        write_top_loop_expr_for_dst(out, &rhs_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        write!(out, "cf_acc = ")?;
        write_top_loop_expr_for_dst(out, &mac_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 5);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(
            out,
            "const int cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + i * {n} + j")
            } else {
                format!("i * {n} + j")
            }
        )?;
        write_indent(out, cur + 4);
        write!(out, "{}[cf_out_idx] = ", g.dst)?;
        write_top_loop_expr_for_dst(out, &ep_expr, dst_dt, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;
        write_indent(out, cur + 1);
        writeln!(out, "}}")?;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    } else {
        // Cache-blocked i -> p -> j (Mkn) or j -> i -> p -> j (Nkm) with unit-stride inner jj.
        let nkm = g.loop_order == GemmTileOrder::Nkm;
        if batch == 1 && emit_parallel {
            write_c99_omp_or_unroll_pragma(
                out,
                cur,
                "#pragma omp parallel for schedule(static) \
                 if(cf_num_threads != 1) num_threads(cf_num_threads)",
                1,
            )?;
        }
        if nkm {
            write_indent(out, cur);
            writeln!(out, "for (int j_tile = 0; j_tile < {n}; j_tile += {tn}) {{")?;
            write_indent(out, cur + 1);
            writeln!(
                out,
                "const int j_len = (j_tile + {tn} < {n}) ? {tn} : ({n} - j_tile);"
            )?;
            write_indent(out, cur + 1);
            writeln!(out, "for (int i_tile = 0; i_tile < {m}; i_tile += {tm}) {{")?;
            write_indent(out, cur + 2);
            writeln!(
                out,
                "const int i_len = (i_tile + {tm} < {m}) ? {tm} : ({m} - i_tile);"
            )?;
        } else {
            write_indent(out, cur);
            writeln!(out, "for (int i_tile = 0; i_tile < {m}; i_tile += {tm}) {{")?;
            write_indent(out, cur + 1);
            writeln!(
                out,
                "const int i_len = (i_tile + {tm} < {m}) ? {tm} : ({m} - i_tile);"
            )?;
            write_indent(out, cur + 1);
            writeln!(out, "for (int j_tile = 0; j_tile < {n}; j_tile += {tn}) {{")?;
            write_indent(out, cur + 2);
            writeln!(
                out,
                "const int j_len = (j_tile + {tn} < {n}) ? {tn} : ({n} - j_tile);"
            )?;
        }
        let tile_elems = tm * tn;
        write_indent(out, cur + 2);
        writeln!(out, "{acc_ty} cf_acc_tile[{tile_elems}] = {{{zero}}};")?;
        write_indent(out, cur + 2);
        writeln!(out, "for (int p_tile = 0; p_tile < {k}; p_tile += {tk}) {{")?;
        write_indent(out, cur + 3);
        writeln!(
            out,
            "const int p_end = (p_tile + {tk} < {k}) ? (p_tile + {tk}) : {k};"
        )?;
        write_indent(out, cur + 3);
        writeln!(out, "for (int ii = 0; ii < i_len; ++ii) {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "const int i = i_tile + ii;")?;
        write_indent(out, cur + 4);
        writeln!(out, "{acc_ty}* cf_acc_row = cf_acc_tile + ii * {tn};")?;
        write_indent(out, cur + 4);
        writeln!(out, "for (int p = p_tile; p < p_end; ++p) {{")?;
        write_indent(out, cur + 5);
        write!(out, "const {acc_ty} cf_a_val = ")?;
        write_top_loop_expr_for_dst(out, &lhs_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_c99_vec_pragma(out, cur + 5, c99_opts, g.vectorized, g.unroll)?;
        write_indent(out, cur + 5);
        writeln!(out, "for (int jj = 0; jj < j_len; ++jj) {{")?;
        write_indent(out, cur + 6);
        writeln!(out, "const int j = j_tile + jj;")?;
        write_indent(out, cur + 6);
        write!(out, "const {acc_ty} cf_b_val = ")?;
        write_top_loop_expr_for_dst(out, &rhs_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        writeln!(out, "{acc_ty} cf_acc = cf_acc_row[jj];")?;
        write_indent(out, cur + 6);
        write!(out, "cf_acc_row[jj] = ")?;
        write_top_loop_expr_for_dst(out, &mac_expr, g.acc_dtype, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 5);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(out, "}}")?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;

        // Epilogue & store pass
        write_indent(out, cur + 2);
        writeln!(out, "for (int ii = 0; ii < i_len; ++ii) {{")?;
        write_indent(out, cur + 3);
        writeln!(out, "const int i = i_tile + ii;")?;
        write_indent(out, cur + 3);
        writeln!(out, "const {acc_ty}* cf_acc_row = cf_acc_tile + ii * {tn};")?;
        write_c99_vec_pragma(out, cur + 3, c99_opts, g.vectorized, 1)?;
        write_indent(out, cur + 3);
        writeln!(out, "for (int jj = 0; jj < j_len; ++jj) {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "const int j = j_tile + jj;")?;
        write_indent(out, cur + 4);
        writeln!(
            out,
            "const int cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + i * {n} + j")
            } else {
                format!("i * {n} + j")
            }
        )?;
        write_indent(out, cur + 4);
        writeln!(out, "const {acc_ty} cf_acc = cf_acc_row[jj];")?;
        write_indent(out, cur + 4);
        write!(out, "{}[cf_out_idx] = ", g.dst)?;
        write_top_loop_expr_for_dst(out, &ep_expr, dst_dt, LoopDialect::C99, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;
        write_indent(out, cur + 1);
        writeln!(out, "}}")?;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    }

    if batch > 1 {
        cur -= 1;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    }
    Ok(())
}

/// Rewrites arena-backed buffer names inside a [`LoopExpr`] for Rust (`cf_arena[off + idx]`).
fn rewrite_rust_expr_arena(expr: &LoopExpr, offsets: &IndexMap<String, usize>) -> LoopExpr {
    match expr {
        LoopExpr::ConstF32(_) | LoopExpr::Var(_) => expr.clone(),
        LoopExpr::IndexAsF32(idx) => {
            LoopExpr::IndexAsF32(Box::new(rewrite_rust_index_arena(idx, offsets)))
        }
        LoopExpr::Load { buf, index } => {
            let idx = rewrite_rust_index_arena(index, offsets);
            if let Some(&off) = offsets.get(buf) {
                LoopExpr::Load {
                    buf: "cf_arena".to_string(),
                    index: IndexExpr::u(off) + idx,
                }
            } else {
                LoopExpr::Load {
                    buf: buf.clone(),
                    index: idx,
                }
            }
        }
        LoopExpr::Unary { op, arg } => LoopExpr::Unary {
            op: *op,
            arg: Box::new(rewrite_rust_expr_arena(arg, offsets)),
        },
        LoopExpr::Binary { op, lhs, rhs } => LoopExpr::Binary {
            op: *op,
            lhs: Box::new(rewrite_rust_expr_arena(lhs, offsets)),
            rhs: Box::new(rewrite_rust_expr_arena(rhs, offsets)),
        },
        LoopExpr::Compare { op, lhs, rhs } => LoopExpr::Compare {
            op: *op,
            lhs: Box::new(rewrite_rust_expr_arena(lhs, offsets)),
            rhs: Box::new(rewrite_rust_expr_arena(rhs, offsets)),
        },
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => LoopExpr::Select {
            cond: Box::new(rewrite_rust_expr_arena(cond, offsets)),
            on_true: Box::new(rewrite_rust_expr_arena(on_true, offsets)),
            on_false: Box::new(rewrite_rust_expr_arena(on_false, offsets)),
        },
        LoopExpr::IsNan(arg) => LoopExpr::IsNan(Box::new(rewrite_rust_expr_arena(arg, offsets))),
        LoopExpr::DequantI8 {
            val,
            scale,
            zero_point,
        } => LoopExpr::DequantI8 {
            val: Box::new(rewrite_rust_expr_arena(val, offsets)),
            scale: *scale,
            zero_point: *zero_point,
        },
    }
}

fn rewrite_rust_index_arena(idx: &IndexExpr, offsets: &IndexMap<String, usize>) -> IndexExpr {
    match idx {
        IndexExpr::Const(_) | IndexExpr::Var(_) => idx.clone(),
        IndexExpr::LoadToInt { buf, index } => {
            let inner = rewrite_rust_index_arena(index, offsets);
            if let Some(&off) = offsets.get(buf) {
                IndexExpr::LoadToInt {
                    buf: "cf_arena".to_string(),
                    index: Box::new(IndexExpr::u(off) + inner),
                }
            } else {
                IndexExpr::LoadToInt {
                    buf: buf.clone(),
                    index: Box::new(inner),
                }
            }
        }
        IndexExpr::Add(a, b) => IndexExpr::Add(
            Box::new(rewrite_rust_index_arena(a, offsets)),
            Box::new(rewrite_rust_index_arena(b, offsets)),
        ),
        IndexExpr::Sub(a, b) => IndexExpr::Sub(
            Box::new(rewrite_rust_index_arena(a, offsets)),
            Box::new(rewrite_rust_index_arena(b, offsets)),
        ),
        IndexExpr::Mul(a, b) => IndexExpr::Mul(
            Box::new(rewrite_rust_index_arena(a, offsets)),
            Box::new(rewrite_rust_index_arena(b, offsets)),
        ),
        IndexExpr::Div(a, b) => IndexExpr::Div(
            Box::new(rewrite_rust_index_arena(a, offsets)),
            Box::new(rewrite_rust_index_arena(b, offsets)),
        ),
        IndexExpr::Rem(a, b) => IndexExpr::Rem(
            Box::new(rewrite_rust_index_arena(a, offsets)),
            Box::new(rewrite_rust_index_arena(b, offsets)),
        ),
        IndexExpr::Clamp { val, lo, hi } => IndexExpr::Clamp {
            val: Box::new(rewrite_rust_index_arena(val, offsets)),
            lo: *lo,
            hi: *hi,
        },
    }
}

/// Emits cache-blocked Rust loops for [`TiledGemmStmt`].
pub(crate) fn emit_rust_tiled_gemm(
    out: &mut String,
    g: &TiledGemmStmt,
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<&IndexMap<String, usize>>,
) -> Result<()> {
    let m = g.m.max(1);
    let k = g.k.max(1);
    let n = g.n.max(1);
    let batch = g.batch.max(1);
    let tm = g.tile_m.max(1).min(m).min(CPU_GEMM_MAX_STACK_TILE);
    let tn = g.tile_n.max(1).min(n).min(CPU_GEMM_MAX_STACK_TILE);
    let tk = g.tile_k.max(1).min(k);
    let acc_ty = target_type_name(g.acc_dtype, LoopDialect::Rust);
    let zero = target_zero_lit(g.acc_dtype, LoopDialect::Rust);
    let dst_dt = buf_dtypes.get(&g.dst).copied().unwrap_or(LoopDType::F32);
    let dtypes = dtypes_with_locals(buf_dtypes, g.acc_dtype, &["cf_acc", "cf_a_val", "cf_b_val"]);

    let rewrite = |expr: LoopExpr| -> LoopExpr {
        match arena_offsets {
            Some(offs) if !offs.is_empty() => rewrite_rust_expr_arena(&expr, offs),
            _ => expr,
        }
    };

    let lhs_idx = {
        let base = if g.lhs_transposed {
            IndexExpr::var("p") * IndexExpr::u(m) + IndexExpr::var("i")
        } else {
            IndexExpr::var("i") * IndexExpr::u(k) + IndexExpr::var("p")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_lhs") + base
        } else {
            base
        }
    };
    let rhs_idx = {
        let base = if g.packed_rhs {
            IndexExpr::var("j") * IndexExpr::u(k) + IndexExpr::var("p")
        } else {
            IndexExpr::var("p") * IndexExpr::u(n) + IndexExpr::var("j")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_rhs") + base
        } else {
            base
        }
    };
    let lhs_expr = rewrite(build_lhs_load_expr(g, lhs_idx));
    let rhs_expr = rewrite(build_rhs_load_expr(g, rhs_idx, IndexExpr::var("j")));
    let mac_expr = LoopExpr::binary(
        BinaryLoopOp::Add,
        LoopExpr::var("cf_acc"),
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::var("cf_a_val"),
            LoopExpr::var("cf_b_val"),
        ),
    );
    let ep_expr = rewrite(build_epilogue_expr(
        g,
        LoopExpr::var("cf_acc"),
        IndexExpr::var("j"),
        IndexExpr::var("cf_out_idx"),
    ));
    let dst_arena_off = arena_offsets.and_then(|m| m.get(&g.dst).copied());

    let mut cur = indent;
    if batch > 1 {
        if g.parallel {
            write_indent(out, cur);
            writeln!(out, "// [parallel]")?;
        }
        write_indent(out, cur);
        writeln!(out, "for cf_b in 0..{batch} {{")?;
        cur += 1;
        write_indent(out, cur);
        writeln!(out, "let cf_b_lhs = cf_b * {};", m * k)?;
        write_indent(out, cur);
        writeln!(out, "let cf_b_rhs = cf_b * {};", k * n)?;
        write_indent(out, cur);
        writeln!(out, "let cf_b_out = cf_b * {};", m * n)?;
    }

    let write_dst_store = |out: &mut String, ind: usize| -> Result<()> {
        write_indent(out, ind);
        if let Some(off) = dst_arena_off {
            write!(out, "cf_arena[{off} + cf_out_idx] = ")?;
        } else {
            write!(out, "{}[cf_out_idx] = ", g.dst)?;
        }
        write_top_loop_expr_for_dst(out, &ep_expr, dst_dt, LoopDialect::Rust, &dtypes, None)?;
        writeln!(out, ";")?;
        Ok(())
    };

    if g.loop_order == GemmTileOrder::Mnk && g.packed_rhs {
        if batch == 1 && g.parallel {
            write_indent(out, cur);
            writeln!(out, "// [parallel]")?;
        }
        write_indent(out, cur);
        writeln!(out, "for i_tile in (0..{m}).step_by({tm}) {{")?;
        write_indent(out, cur + 1);
        writeln!(out, "let i_end = (i_tile + {tm}).min({m});")?;
        write_indent(out, cur + 1);
        writeln!(out, "for j_tile in (0..{n}).step_by({tn}) {{")?;
        write_indent(out, cur + 2);
        writeln!(out, "let j_end = (j_tile + {tn}).min({n});")?;
        write_indent(out, cur + 2);
        writeln!(out, "for i in i_tile..i_end {{")?;
        write_indent(out, cur + 3);
        writeln!(out, "for j in j_tile..j_end {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "let mut cf_acc: {acc_ty} = {zero};")?;
        write_indent(out, cur + 4);
        writeln!(out, "for p_tile in (0..{k}).step_by({tk}) {{")?;
        write_indent(out, cur + 5);
        writeln!(out, "let p_end = (p_tile + {tk}).min({k});")?;
        if g.vectorized {
            write_indent(out, cur + 5);
            writeln!(out, "// [vectorize]")?;
        }
        if g.unroll > 1 {
            write_indent(out, cur + 5);
            writeln!(out, "// [unroll({})]", g.unroll)?;
        }
        write_indent(out, cur + 5);
        writeln!(out, "for p in p_tile..p_end {{")?;
        write_indent(out, cur + 6);
        write!(out, "let cf_a_val: {acc_ty} = ")?;
        write_top_loop_expr_for_dst(
            out,
            &lhs_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        write!(out, "let cf_b_val: {acc_ty} = ")?;
        write_top_loop_expr_for_dst(
            out,
            &rhs_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        write!(out, "cf_acc = ")?;
        write_top_loop_expr_for_dst(
            out,
            &mac_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        write_indent(out, cur + 5);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(
            out,
            "let cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + i * {n} + j")
            } else {
                format!("i * {n} + j")
            }
        )?;
        write_dst_store(out, cur + 4)?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;
        write_indent(out, cur + 1);
        writeln!(out, "}}")?;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    } else {
        let nkm = g.loop_order == GemmTileOrder::Nkm;
        if batch == 1 && g.parallel {
            write_indent(out, cur);
            writeln!(out, "// [parallel]")?;
        }
        if nkm {
            write_indent(out, cur);
            writeln!(out, "for j_tile in (0..{n}).step_by({tn}) {{")?;
            write_indent(out, cur + 1);
            writeln!(out, "let j_len = (j_tile + {tn}).min({n}) - j_tile;")?;
            write_indent(out, cur + 1);
            writeln!(out, "for i_tile in (0..{m}).step_by({tm}) {{")?;
            write_indent(out, cur + 2);
            writeln!(out, "let i_len = (i_tile + {tm}).min({m}) - i_tile;")?;
        } else {
            write_indent(out, cur);
            writeln!(out, "for i_tile in (0..{m}).step_by({tm}) {{")?;
            write_indent(out, cur + 1);
            writeln!(out, "let i_len = (i_tile + {tm}).min({m}) - i_tile;")?;
            write_indent(out, cur + 1);
            writeln!(out, "for j_tile in (0..{n}).step_by({tn}) {{")?;
            write_indent(out, cur + 2);
            writeln!(out, "let j_len = (j_tile + {tn}).min({n}) - j_tile;")?;
        }
        let tile_elems = tm * tn;
        write_indent(out, cur + 2);
        writeln!(out, "let mut cf_acc_tile = [{zero}; {tile_elems}];")?;
        write_indent(out, cur + 2);
        writeln!(out, "for p_tile in (0..{k}).step_by({tk}) {{")?;
        write_indent(out, cur + 3);
        writeln!(out, "let p_end = (p_tile + {tk}).min({k});")?;
        write_indent(out, cur + 3);
        writeln!(out, "for ii in 0..i_len {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "let i = i_tile + ii;")?;
        write_indent(out, cur + 4);
        writeln!(
            out,
            "let cf_acc_row = &mut cf_acc_tile[ii * {tn}..ii * {tn} + j_len];"
        )?;
        write_indent(out, cur + 4);
        writeln!(out, "for p in p_tile..p_end {{")?;
        write_indent(out, cur + 5);
        write!(out, "let cf_a_val: {acc_ty} = ")?;
        write_top_loop_expr_for_dst(
            out,
            &lhs_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        if g.vectorized {
            write_indent(out, cur + 5);
            writeln!(out, "// [vectorize]")?;
        }
        if g.unroll > 1 {
            write_indent(out, cur + 5);
            writeln!(out, "// [unroll({})]", g.unroll)?;
        }
        write_indent(out, cur + 5);
        writeln!(out, "for jj in 0..j_len {{")?;
        write_indent(out, cur + 6);
        writeln!(out, "let j = j_tile + jj;")?;
        write_indent(out, cur + 6);
        write!(out, "let cf_b_val: {acc_ty} = ")?;
        write_top_loop_expr_for_dst(
            out,
            &rhs_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        write_indent(out, cur + 6);
        writeln!(out, "let cf_acc: {acc_ty} = cf_acc_row[jj];")?;
        write_indent(out, cur + 6);
        write!(out, "cf_acc_row[jj] = ")?;
        write_top_loop_expr_for_dst(
            out,
            &mac_expr,
            g.acc_dtype,
            LoopDialect::Rust,
            &dtypes,
            None,
        )?;
        writeln!(out, ";")?;
        write_indent(out, cur + 5);
        writeln!(out, "}}")?;
        write_indent(out, cur + 4);
        writeln!(out, "}}")?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;

        // Epilogue & store pass
        write_indent(out, cur + 2);
        writeln!(out, "for ii in 0..i_len {{")?;
        write_indent(out, cur + 3);
        writeln!(out, "let i = i_tile + ii;")?;
        write_indent(out, cur + 3);
        writeln!(
            out,
            "let cf_acc_row = &cf_acc_tile[ii * {tn}..ii * {tn} + j_len];"
        )?;
        if g.vectorized {
            write_indent(out, cur + 3);
            writeln!(out, "// [vectorize]")?;
        }
        write_indent(out, cur + 3);
        writeln!(out, "for jj in 0..j_len {{")?;
        write_indent(out, cur + 4);
        writeln!(out, "let j = j_tile + jj;")?;
        write_indent(out, cur + 4);
        writeln!(
            out,
            "let cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + i * {n} + j")
            } else {
                format!("i * {n} + j")
            }
        )?;
        write_indent(out, cur + 4);
        writeln!(out, "let cf_acc: {acc_ty} = cf_acc_row[jj];")?;
        write_dst_store(out, cur + 4)?;
        write_indent(out, cur + 3);
        writeln!(out, "}}")?;
        write_indent(out, cur + 2);
        writeln!(out, "}}")?;
        write_indent(out, cur + 1);
        writeln!(out, "}}")?;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    }

    if batch > 1 {
        cur -= 1;
        write_indent(out, cur);
        writeln!(out, "}}")?;
    }
    Ok(())
}

/// Emits a workgroup shared-memory tiled GEMM body for CUDA, HIP, MSL, or OpenCL.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gpu_c_tiled_gemm(
    out: &mut String,
    g: &TiledGemmStmt,
    dialect: LoopDialect,
    block_dim: u32,
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
) -> Result<()> {
    let m = g.m.max(1);
    let k = g.k.max(1);
    let n = g.n.max(1);
    let batch = g.batch.max(1);
    let wg = (block_dim as usize).max(1);
    let (tm, tn, tk) = resolve_gpu_gemm_tiles(g, block_dim, dialect);
    let tiles_m = m.div_ceil(tm);
    let tiles_n = n.div_ceil(tn);
    let tiles_per_batch = tiles_m * tiles_n;
    let total_tiles = batch * tiles_per_batch;
    let tm_tk = tm * tk;
    let tk_tn = tk * tn;
    let tm_tn = tm * tn;
    let elems_per_thread = tm_tn.div_ceil(wg).max(1);

    let (sh_qual, barrier, wg_id_expr, lid_expr) = match dialect {
        LoopDialect::Cuda | LoopDialect::Hip => (
            "__shared__",
            "__syncthreads();",
            "(int)blockIdx.x",
            "(int)threadIdx.x",
        ),
        LoopDialect::Msl => (
            "threadgroup",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "(int)wgid",
            "(int)lid",
        ),
        LoopDialect::OpenCl => (
            "__local",
            "barrier(CLK_LOCAL_MEM_FENCE);",
            "(int)get_group_id(0)",
            "(int)get_local_id(0)",
        ),
        _ => bail!("emit_gpu_c_tiled_gemm called with non-GPU-C dialect {dialect:?}"),
    };

    let acc_ty = target_type_name(g.acc_dtype, dialect);
    let zero = target_zero_lit(g.acc_dtype, dialect);
    let dst_dt = buf_dtypes.get(&g.dst).copied().unwrap_or(LoopDType::F32);
    let dtypes = dtypes_with_locals(
        buf_dtypes,
        g.acc_dtype,
        &["cf_acc", "cf_sh_lhs", "cf_sh_rhs"],
    );

    let lhs_idx = {
        let base = if g.lhs_transposed {
            IndexExpr::var("gc") * IndexExpr::u(m) + IndexExpr::var("gr")
        } else {
            IndexExpr::var("gr") * IndexExpr::u(k) + IndexExpr::var("gc")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_lhs") + base
        } else {
            base
        }
    };
    let rhs_idx = {
        let base = if g.packed_rhs {
            IndexExpr::var("gn") * IndexExpr::u(k) + IndexExpr::var("gk")
        } else {
            IndexExpr::var("gk") * IndexExpr::u(n) + IndexExpr::var("gn")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_rhs") + base
        } else {
            base
        }
    };
    let lhs_expr = build_lhs_load_expr(g, lhs_idx);
    let rhs_expr = build_rhs_load_expr(g, rhs_idx, IndexExpr::var("gn"));
    let ep_expr = build_epilogue_expr(
        g,
        LoopExpr::var("cf_acc"),
        IndexExpr::var("gn"),
        IndexExpr::var("cf_out_idx"),
    );

    write_indent(out, indent);
    writeln!(out, "{sh_qual} {acc_ty} cf_sh_lhs[{tm_tk}];")?;
    write_indent(out, indent);
    writeln!(out, "{sh_qual} {acc_ty} cf_sh_rhs[{tk_tn}];")?;
    write_indent(out, indent);
    writeln!(out, "const int cf_wg_id = {wg_id_expr};")?;
    write_indent(out, indent);
    writeln!(out, "if (cf_wg_id >= {total_tiles}) return;")?;
    write_indent(out, indent);
    writeln!(out, "const int cf_lid = {lid_expr};")?;
    if batch > 1 {
        write_indent(out, indent);
        writeln!(out, "const int cf_b = cf_wg_id / {tiles_per_batch};")?;
        write_indent(out, indent);
        writeln!(out, "const int cf_tile_idx = cf_wg_id % {tiles_per_batch};")?;
        write_indent(out, indent);
        writeln!(out, "const int cf_b_lhs = cf_b * {};", m * k)?;
        write_indent(out, indent);
        writeln!(out, "const int cf_b_rhs = cf_b * {};", k * n)?;
        write_indent(out, indent);
        writeln!(out, "const int cf_b_out = cf_b * {};", m * n)?;
    } else {
        write_indent(out, indent);
        writeln!(out, "const int cf_tile_idx = cf_wg_id;")?;
    }
    write_indent(out, indent);
    writeln!(
        out,
        "const int cf_tile_row = (cf_tile_idx / {tiles_n}) * {tm};"
    )?;
    write_indent(out, indent);
    writeln!(
        out,
        "const int cf_tile_col = (cf_tile_idx % {tiles_n}) * {tn};"
    )?;
    if elems_per_thread == 1 {
        write_indent(out, indent);
        writeln!(out, "{acc_ty} gemm_acc_0 = {zero};")?;
    } else {
        write_indent(out, indent);
        writeln!(out, "{acc_ty} cf_acc_reg[{elems_per_thread}];")?;
        write_indent(out, indent);
        writeln!(
            out,
            "for (int cf_e = 0; cf_e < {elems_per_thread}; ++cf_e) cf_acc_reg[cf_e] = {zero};"
        )?;
    }

    // Main K-tile loop
    write_indent(out, indent);
    writeln!(
        out,
        "for (int cf_k_base = 0; cf_k_base < {k}; cf_k_base += {tk}) {{"
    )?;
    // Cooperative LHS tile load
    write_indent(out, indent + 1);
    writeln!(
        out,
        "for (int cf_li = cf_lid; cf_li < {tm_tk}; cf_li += {wg}) {{"
    )?;
    write_indent(out, indent + 2);
    writeln!(out, "const int gr = cf_tile_row + cf_li / {tk};")?;
    write_indent(out, indent + 2);
    writeln!(out, "const int gc = cf_k_base + cf_li % {tk};")?;
    write_indent(out, indent + 2);
    writeln!(out, "if (gr < {m} && gc < {k}) {{")?;
    write_indent(out, indent + 3);
    write!(out, "cf_sh_lhs[cf_li] = ")?;
    write_top_loop_expr_for_dst(out, &lhs_expr, g.acc_dtype, dialect, &dtypes, None)?;
    writeln!(out, ";")?;
    write_indent(out, indent + 2);
    writeln!(out, "}} else {{")?;
    write_indent(out, indent + 3);
    writeln!(out, "cf_sh_lhs[cf_li] = {zero};")?;
    write_indent(out, indent + 2);
    writeln!(out, "}}")?;
    write_indent(out, indent + 1);
    writeln!(out, "}}")?;

    // Cooperative RHS tile load
    write_indent(out, indent + 1);
    writeln!(
        out,
        "for (int cf_ri = cf_lid; cf_ri < {tk_tn}; cf_ri += {wg}) {{"
    )?;
    write_indent(out, indent + 2);
    writeln!(out, "const int gk = cf_k_base + cf_ri / {tn};")?;
    write_indent(out, indent + 2);
    writeln!(out, "const int gn = cf_tile_col + cf_ri % {tn};")?;
    write_indent(out, indent + 2);
    writeln!(out, "if (gk < {k} && gn < {n}) {{")?;
    write_indent(out, indent + 3);
    write!(out, "cf_sh_rhs[cf_ri] = ")?;
    write_top_loop_expr_for_dst(out, &rhs_expr, g.acc_dtype, dialect, &dtypes, None)?;
    writeln!(out, ";")?;
    write_indent(out, indent + 2);
    writeln!(out, "}} else {{")?;
    write_indent(out, indent + 3);
    writeln!(out, "cf_sh_rhs[cf_ri] = {zero};")?;
    write_indent(out, indent + 2);
    writeln!(out, "}}")?;
    write_indent(out, indent + 1);
    writeln!(out, "}}")?;

    // Synchronize after tile loads
    write_indent(out, indent + 1);
    writeln!(out, "{barrier}")?;

    // Compute partial dot products from shared memory
    if elems_per_thread == 1 {
        write_indent(out, indent + 1);
        writeln!(out, "if (cf_lid < {tm_tn}) {{")?;
        write_indent(out, indent + 2);
        writeln!(out, "const int cf_tr = cf_lid / {tn};")?;
        write_indent(out, indent + 2);
        writeln!(out, "const int cf_tc = cf_lid % {tn};")?;
        if g.unroll > 1 && matches!(dialect, LoopDialect::Cuda) {
            write_indent(out, indent + 2);
            writeln!(out, "#pragma unroll {}", g.unroll)?;
        }
        write_indent(out, indent + 2);
        writeln!(out, "for (int cf_kp = 0; cf_kp < {tk}; ++cf_kp) {{")?;
        write_indent(out, indent + 3);
        writeln!(
            out,
            "gemm_acc_0 = gemm_acc_0 + cf_sh_lhs[cf_tr * {tk} + cf_kp] \
             * cf_sh_rhs[cf_kp * {tn} + cf_tc];"
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
    } else {
        write_indent(out, indent + 1);
        writeln!(
            out,
            "for (int cf_e = 0; cf_e < {elems_per_thread}; ++cf_e) {{"
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "const int cf_elem = cf_lid + cf_e * {wg};")?;
        write_indent(out, indent + 2);
        writeln!(out, "if (cf_elem < {tm_tn}) {{")?;
        write_indent(out, indent + 3);
        writeln!(out, "const int cf_tr = cf_elem / {tn};")?;
        write_indent(out, indent + 3);
        writeln!(out, "const int cf_tc = cf_elem % {tn};")?;
        write_indent(out, indent + 3);
        writeln!(out, "{acc_ty} cf_a_sum = cf_acc_reg[cf_e];")?;
        if g.unroll > 1 && matches!(dialect, LoopDialect::Cuda) {
            write_indent(out, indent + 3);
            writeln!(out, "#pragma unroll {}", g.unroll)?;
        }
        write_indent(out, indent + 3);
        writeln!(out, "for (int cf_kp = 0; cf_kp < {tk}; ++cf_kp) {{")?;
        write_indent(out, indent + 4);
        writeln!(
            out,
            "cf_a_sum = cf_a_sum + cf_sh_lhs[cf_tr * {tk} + cf_kp] \
             * cf_sh_rhs[cf_kp * {tn} + cf_tc];"
        )?;
        write_indent(out, indent + 3);
        writeln!(out, "}}")?;
        write_indent(out, indent + 3);
        writeln!(out, "cf_acc_reg[cf_e] = cf_a_sum;")?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
    }

    // Synchronize before next K-tile overwrites shared memory
    write_indent(out, indent + 1);
    writeln!(out, "{barrier}")?;
    write_indent(out, indent);
    writeln!(out, "}}")?;

    // Epilogue & store output elements
    if elems_per_thread == 1 {
        write_indent(out, indent);
        writeln!(out, "if (cf_lid < {tm_tn}) {{")?;
        write_indent(out, indent + 1);
        writeln!(out, "const int gr = cf_tile_row + cf_lid / {tn};")?;
        write_indent(out, indent + 1);
        writeln!(out, "const int gn = cf_tile_col + cf_lid % {tn};")?;
        write_indent(out, indent + 1);
        writeln!(out, "if (gr < {m} && gn < {n}) {{")?;
        write_indent(out, indent + 2);
        writeln!(
            out,
            "const int cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + gr * {n} + gn")
            } else {
                format!("gr * {n} + gn")
            }
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "const {acc_ty} cf_acc = gemm_acc_0;")?;
        write_indent(out, indent + 2);
        write!(out, "{}[cf_out_idx] = ", g.dst)?;
        write_top_loop_expr_for_dst(out, &ep_expr, dst_dt, dialect, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
        write_indent(out, indent);
        writeln!(out, "}}")?;
    } else {
        write_indent(out, indent);
        writeln!(
            out,
            "for (int cf_e = 0; cf_e < {elems_per_thread}; ++cf_e) {{"
        )?;
        write_indent(out, indent + 1);
        writeln!(out, "const int cf_elem = cf_lid + cf_e * {wg};")?;
        write_indent(out, indent + 1);
        writeln!(out, "if (cf_elem < {tm_tn}) {{")?;
        write_indent(out, indent + 2);
        writeln!(out, "const int gr = cf_tile_row + cf_elem / {tn};")?;
        write_indent(out, indent + 2);
        writeln!(out, "const int gn = cf_tile_col + cf_elem % {tn};")?;
        write_indent(out, indent + 2);
        writeln!(out, "if (gr < {m} && gn < {n}) {{")?;
        write_indent(out, indent + 3);
        writeln!(
            out,
            "const int cf_out_idx = {};",
            if batch > 1 {
                format!("cf_b_out + gr * {n} + gn")
            } else {
                format!("gr * {n} + gn")
            }
        )?;
        write_indent(out, indent + 3);
        writeln!(out, "const {acc_ty} cf_acc = cf_acc_reg[cf_e];")?;
        write_indent(out, indent + 3);
        write!(out, "{}[cf_out_idx] = ", g.dst)?;
        write_top_loop_expr_for_dst(out, &ep_expr, dst_dt, dialect, &dtypes, None)?;
        writeln!(out, ";")?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
        write_indent(out, indent);
        writeln!(out, "}}")?;
    }
    Ok(())
}

/// Emits module-scope `var<workgroup>` tile array declarations for a WGSL tiled GEMM stage.
pub(crate) fn emit_wgsl_tiled_gemm_shared_decls(
    out: &mut String,
    g: &TiledGemmStmt,
    wg_size: u32,
    sh_lhs_name: &str,
    sh_rhs_name: &str,
) -> Result<()> {
    let (tm, tn, tk) = resolve_gpu_gemm_tiles(g, wg_size, LoopDialect::Wgsl);
    let acc_ty = target_type_name(g.acc_dtype, LoopDialect::Wgsl);
    writeln!(
        out,
        "var<workgroup> {sh_lhs_name}: array<{acc_ty}, {}>;",
        tm * tk
    )?;
    writeln!(
        out,
        "var<workgroup> {sh_rhs_name}: array<{acc_ty}, {}>;",
        tk * tn
    )?;
    Ok(())
}

/// Emits a workgroup shared-memory tiled GEMM body for WebGPU WGSL with uniform barrier control
/// flow (`naga`-compatible).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wgsl_tiled_gemm(
    out: &mut String,
    g: &TiledGemmStmt,
    wg_size: u32,
    sh_lhs_name: &str,
    sh_rhs_name: &str,
    indent: usize,
    buf_dtypes: &IndexMap<String, LoopDType>,
    arena_offsets: Option<(&str, &HashMap<&str, usize>)>,
) -> Result<()> {
    let m = g.m.max(1);
    let k = g.k.max(1);
    let n = g.n.max(1);
    let batch = g.batch.max(1);
    let wg = (wg_size as usize).max(1);
    let (tm, tn, tk) = resolve_gpu_gemm_tiles(g, wg_size, LoopDialect::Wgsl);
    let tiles_m = m.div_ceil(tm);
    let tiles_n = n.div_ceil(tn);
    let tiles_per_batch = tiles_m * tiles_n;
    let total_tiles = batch * tiles_per_batch;
    let tm_tk = tm * tk;
    let tk_tn = tk * tn;
    let tm_tn = tm * tn;
    let elems_per_thread = tm_tn.div_ceil(wg).max(1);

    let acc_ty = target_type_name(g.acc_dtype, LoopDialect::Wgsl);
    let zero = target_zero_lit(g.acc_dtype, LoopDialect::Wgsl);
    let dst_dt = buf_dtypes.get(&g.dst).copied().unwrap_or(LoopDType::F32);
    let dtypes = dtypes_with_locals(buf_dtypes, g.acc_dtype, &["cf_acc"]);

    let lhs_idx = {
        let base = if g.lhs_transposed {
            IndexExpr::var("gc") * IndexExpr::u(m) + IndexExpr::var("gr")
        } else {
            IndexExpr::var("gr") * IndexExpr::u(k) + IndexExpr::var("gc")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_lhs") + base
        } else {
            base
        }
    };
    let rhs_idx = {
        let base = if g.packed_rhs {
            IndexExpr::var("gn") * IndexExpr::u(k) + IndexExpr::var("gk")
        } else {
            IndexExpr::var("gk") * IndexExpr::u(n) + IndexExpr::var("gn")
        };
        if batch > 1 {
            IndexExpr::var("cf_b_rhs") + base
        } else {
            base
        }
    };
    let lhs_expr = build_lhs_load_expr(g, lhs_idx);
    let rhs_expr = build_rhs_load_expr(g, rhs_idx, IndexExpr::var("gn"));
    let ep_expr = build_epilogue_expr(
        g,
        LoopExpr::var("cf_acc"),
        IndexExpr::var("gn"),
        IndexExpr::var("cf_out_idx"),
    );

    write_indent(out, indent);
    writeln!(out, "let cf_wg_id: u32 = wgid.x;")?;
    write_indent(out, indent);
    writeln!(out, "if (cf_wg_id >= {total_tiles}u) {{ return; }}")?;
    write_indent(out, indent);
    writeln!(out, "let cf_lid: u32 = lid.x;")?;
    if batch > 1 {
        write_indent(out, indent);
        writeln!(out, "let cf_b: u32 = cf_wg_id / {tiles_per_batch}u;")?;
        write_indent(out, indent);
        writeln!(out, "let cf_tile_idx: u32 = cf_wg_id % {tiles_per_batch}u;")?;
        write_indent(out, indent);
        writeln!(out, "let cf_b_lhs: u32 = cf_b * {}u;", m * k)?;
        write_indent(out, indent);
        writeln!(out, "let cf_b_rhs: u32 = cf_b * {}u;", k * n)?;
        write_indent(out, indent);
        writeln!(out, "let cf_b_out: u32 = cf_b * {}u;", m * n)?;
    } else {
        write_indent(out, indent);
        writeln!(out, "let cf_tile_idx: u32 = cf_wg_id;")?;
    }
    write_indent(out, indent);
    writeln!(
        out,
        "let cf_tile_row: u32 = (cf_tile_idx / {tiles_n}u) * {tm}u;"
    )?;
    write_indent(out, indent);
    writeln!(
        out,
        "let cf_tile_col: u32 = (cf_tile_idx % {tiles_n}u) * {tn}u;"
    )?;
    if elems_per_thread == 1 {
        write_indent(out, indent);
        writeln!(out, "var gemm_acc_0: {acc_ty} = {zero};")?;
    } else {
        write_indent(out, indent);
        writeln!(out, "var cf_acc_reg: array<{acc_ty}, {elems_per_thread}>;")?;
        write_indent(out, indent);
        writeln!(
            out,
            "for (var cf_e: u32 = 0u; cf_e < {elems_per_thread}u; cf_e = cf_e + 1u) \
             {{ cf_acc_reg[cf_e] = {zero}; }}"
        )?;
    }

    // Main K-tile loop (uniform control flow for workgroupBarrier)
    write_indent(out, indent);
    writeln!(
        out,
        "for (var cf_k_base: u32 = 0u; cf_k_base < {k}u; cf_k_base = cf_k_base + {tk}u) {{"
    )?;
    // Cooperative LHS tile load
    write_indent(out, indent + 1);
    writeln!(
        out,
        "for (var cf_li: u32 = cf_lid; cf_li < {tm_tk}u; cf_li = cf_li + {wg}u) {{"
    )?;
    write_indent(out, indent + 2);
    writeln!(out, "let gr: u32 = cf_tile_row + cf_li / {tk}u;")?;
    write_indent(out, indent + 2);
    writeln!(out, "let gc: u32 = cf_k_base + cf_li % {tk}u;")?;
    write_indent(out, indent + 2);
    writeln!(out, "if (gr < {m}u && gc < {k}u) {{")?;
    write_indent(out, indent + 3);
    write!(out, "{sh_lhs_name}[cf_li] = ")?;
    write_top_loop_expr_for_dst(
        out,
        &lhs_expr,
        g.acc_dtype,
        LoopDialect::Wgsl,
        &dtypes,
        arena_offsets,
    )?;
    writeln!(out, ";")?;
    write_indent(out, indent + 2);
    writeln!(out, "}} else {{")?;
    write_indent(out, indent + 3);
    writeln!(out, "{sh_lhs_name}[cf_li] = {zero};")?;
    write_indent(out, indent + 2);
    writeln!(out, "}}")?;
    write_indent(out, indent + 1);
    writeln!(out, "}}")?;

    // Cooperative RHS tile load
    write_indent(out, indent + 1);
    writeln!(
        out,
        "for (var cf_ri: u32 = cf_lid; cf_ri < {tk_tn}u; cf_ri = cf_ri + {wg}u) {{"
    )?;
    write_indent(out, indent + 2);
    writeln!(out, "let gk: u32 = cf_k_base + cf_ri / {tn}u;")?;
    write_indent(out, indent + 2);
    writeln!(out, "let gn: u32 = cf_tile_col + cf_ri % {tn}u;")?;
    write_indent(out, indent + 2);
    writeln!(out, "if (gk < {k}u && gn < {n}u) {{")?;
    write_indent(out, indent + 3);
    write!(out, "{sh_rhs_name}[cf_ri] = ")?;
    write_top_loop_expr_for_dst(
        out,
        &rhs_expr,
        g.acc_dtype,
        LoopDialect::Wgsl,
        &dtypes,
        arena_offsets,
    )?;
    writeln!(out, ";")?;
    write_indent(out, indent + 2);
    writeln!(out, "}} else {{")?;
    write_indent(out, indent + 3);
    writeln!(out, "{sh_rhs_name}[cf_ri] = {zero};")?;
    write_indent(out, indent + 2);
    writeln!(out, "}}")?;
    write_indent(out, indent + 1);
    writeln!(out, "}}")?;

    // Barrier after tile loads
    write_indent(out, indent + 1);
    writeln!(out, "workgroupBarrier();")?;

    // Compute partial dot products from shared memory
    if elems_per_thread == 1 {
        write_indent(out, indent + 1);
        writeln!(out, "if (cf_lid < {tm_tn}u) {{")?;
        write_indent(out, indent + 2);
        writeln!(out, "let cf_tr: u32 = cf_lid / {tn}u;")?;
        write_indent(out, indent + 2);
        writeln!(out, "let cf_tc: u32 = cf_lid % {tn}u;")?;
        write_indent(out, indent + 2);
        writeln!(
            out,
            "for (var cf_kp: u32 = 0u; cf_kp < {tk}u; cf_kp = cf_kp + 1u) {{"
        )?;
        write_indent(out, indent + 3);
        writeln!(
            out,
            "gemm_acc_0 = gemm_acc_0 + {sh_lhs_name}[cf_tr * {tk}u + cf_kp] \
             * {sh_rhs_name}[cf_kp * {tn}u + cf_tc];"
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
    } else {
        write_indent(out, indent + 1);
        writeln!(
            out,
            "for (var cf_e: u32 = 0u; cf_e < {elems_per_thread}u; cf_e = cf_e + 1u) {{"
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "let cf_elem: u32 = cf_lid + cf_e * {wg}u;")?;
        write_indent(out, indent + 2);
        writeln!(out, "if (cf_elem < {tm_tn}u) {{")?;
        write_indent(out, indent + 3);
        writeln!(out, "let cf_tr: u32 = cf_elem / {tn}u;")?;
        write_indent(out, indent + 3);
        writeln!(out, "let cf_tc: u32 = cf_elem % {tn}u;")?;
        write_indent(out, indent + 3);
        writeln!(out, "var cf_a_sum: {acc_ty} = cf_acc_reg[cf_e];")?;
        write_indent(out, indent + 3);
        writeln!(
            out,
            "for (var cf_kp: u32 = 0u; cf_kp < {tk}u; cf_kp = cf_kp + 1u) {{"
        )?;
        write_indent(out, indent + 4);
        writeln!(
            out,
            "cf_a_sum = cf_a_sum + {sh_lhs_name}[cf_tr * {tk}u + cf_kp] \
             * {sh_rhs_name}[cf_kp * {tn}u + cf_tc];"
        )?;
        write_indent(out, indent + 3);
        writeln!(out, "}}")?;
        write_indent(out, indent + 3);
        writeln!(out, "cf_acc_reg[cf_e] = cf_a_sum;")?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
    }

    // Barrier before next K-tile overwrites shared memory
    write_indent(out, indent + 1);
    writeln!(out, "workgroupBarrier();")?;
    write_indent(out, indent);
    writeln!(out, "}}")?;

    // Epilogue & store output elements
    if elems_per_thread == 1 {
        write_indent(out, indent);
        writeln!(out, "if (cf_lid < {tm_tn}u) {{")?;
        write_indent(out, indent + 1);
        writeln!(out, "let gr: u32 = cf_tile_row + cf_lid / {tn}u;")?;
        write_indent(out, indent + 1);
        writeln!(out, "let gn: u32 = cf_tile_col + cf_lid % {tn}u;")?;
        write_indent(out, indent + 1);
        writeln!(out, "if (gr < {m}u && gn < {n}u) {{")?;
        write_indent(out, indent + 2);
        writeln!(
            out,
            "let cf_out_idx: u32 = {};",
            if batch > 1 {
                format!("cf_b_out + gr * {n}u + gn")
            } else {
                format!("gr * {n}u + gn")
            }
        )?;
        write_indent(out, indent + 2);
        writeln!(out, "let cf_acc: {acc_ty} = gemm_acc_0;")?;
        write_indent(out, indent + 2);
        write_wgsl_buf_access(out, &g.dst, arena_offsets, |o| {
            o.push_str("cf_out_idx");
            Ok(())
        })?;
        out.push_str(" = ");
        write_top_loop_expr_for_dst(
            out,
            &ep_expr,
            dst_dt,
            LoopDialect::Wgsl,
            &dtypes,
            arena_offsets,
        )?;
        writeln!(out, ";")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
        write_indent(out, indent);
        writeln!(out, "}}")?;
    } else {
        write_indent(out, indent);
        writeln!(
            out,
            "for (var cf_e: u32 = 0u; cf_e < {elems_per_thread}u; cf_e = cf_e + 1u) {{"
        )?;
        write_indent(out, indent + 1);
        writeln!(out, "let cf_elem: u32 = cf_lid + cf_e * {wg}u;")?;
        write_indent(out, indent + 1);
        writeln!(out, "if (cf_elem < {tm_tn}u) {{")?;
        write_indent(out, indent + 2);
        writeln!(out, "let gr: u32 = cf_tile_row + cf_elem / {tn}u;")?;
        write_indent(out, indent + 2);
        writeln!(out, "let gn: u32 = cf_tile_col + cf_elem % {tn}u;")?;
        write_indent(out, indent + 2);
        writeln!(out, "if (gr < {m}u && gn < {n}u) {{")?;
        write_indent(out, indent + 3);
        writeln!(
            out,
            "let cf_out_idx: u32 = {};",
            if batch > 1 {
                format!("cf_b_out + gr * {n}u + gn")
            } else {
                format!("gr * {n}u + gn")
            }
        )?;
        write_indent(out, indent + 3);
        writeln!(out, "let cf_acc: {acc_ty} = cf_acc_reg[cf_e];")?;
        write_indent(out, indent + 3);
        write_wgsl_buf_access(out, &g.dst, arena_offsets, |o| {
            o.push_str("cf_out_idx");
            Ok(())
        })?;
        out.push_str(" = ");
        write_top_loop_expr_for_dst(
            out,
            &ep_expr,
            dst_dt,
            LoopDialect::Wgsl,
            &dtypes,
            arena_offsets,
        )?;
        writeln!(out, ";")?;
        write_indent(out, indent + 2);
        writeln!(out, "}}")?;
        write_indent(out, indent + 1);
        writeln!(out, "}}")?;
        write_indent(out, indent);
        writeln!(out, "}}")?;
    }
    Ok(())
}
