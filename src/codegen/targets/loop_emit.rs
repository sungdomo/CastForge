//! Shared Multi-Target LoopIR Statement & Expression Emitter (`loop_emit`).
//!
//! Renders typed [`IndexExpr`], [`LoopExpr`], [`LoopCond`], and [`LoopStmt`] nodes across C99,
//! CUDA, HIP, MSL, OpenCL, Rust, and WebGPU WGSL without intermediate C-string regex translation.

use crate::codegen::{
    STACK_ARENA_MAX_ELEMS, format_c_f32, format_rust_f32, format_wgsl_f32, sanitize_comment,
};
use crate::ir::{
    BinaryLoopOp, ConstFillValues, IndexExpr, LoopCond, LoopExpr, LoopStmt, UnaryLoopOp,
};
use anyhow::Result;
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

impl LoopDialect {
    pub fn is_c_family(self) -> bool {
        matches!(
            self,
            Self::C99 | Self::Cuda | Self::Hip | Self::Msl | Self::OpenCl
        )
    }
}

fn format_f32_lit(v: f32, dialect: LoopDialect) -> String {
    match dialect {
        LoopDialect::Rust => format_rust_f32(v),
        LoopDialect::Wgsl => format_wgsl_f32(v),
        _ => format_c_f32(v),
    }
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

fn render_signed_index(expr: &IndexExpr, dialect: LoopDialect) -> String {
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
            let idx = render_index_expr(index, dialect);
            match dialect {
                LoopDialect::Rust => format!("({buf}[{idx}] as isize)"),
                LoopDialect::Wgsl => format!("i32({buf}[{idx}])"),
                _ => format!("((int){buf}[{idx}])"),
            }
        }
        IndexExpr::Clamp { val, lo, hi } => {
            let v = render_signed_index(val, dialect);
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
            let la = render_signed_index(a, dialect);
            let rb = render_signed_index(b, dialect);
            format!("({la} {sym} {rb})")
        }
    }
}

fn render_unsigned_index(expr: &IndexExpr, dialect: LoopDialect) -> String {
    match expr {
        IndexExpr::Const(v) => match dialect {
            LoopDialect::Wgsl => format!("{v}u"),
            _ => format!("{v}"),
        },
        IndexExpr::Var(v) => v.clone(),
        IndexExpr::LoadToInt { .. } | IndexExpr::Sub(..) | IndexExpr::Clamp { .. } => {
            let signed = render_signed_index(expr, dialect);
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
            let la = render_unsigned_index(a, dialect);
            let rb = render_unsigned_index(b, dialect);
            format!("({la} {sym} {rb})")
        }
    }
}

/// Renders an [`IndexExpr`] for buffer subscripting in `dialect`.
pub fn render_index_expr(expr: &IndexExpr, dialect: LoopDialect) -> String {
    let raw = if index_needs_signed(expr) {
        let signed = render_signed_index(expr, dialect);
        match dialect {
            LoopDialect::Rust => format!("({signed} as usize)"),
            LoopDialect::Wgsl => format!("u32({signed})"),
            _ => signed,
        }
    } else {
        render_unsigned_index(expr, dialect)
    };
    unwrap_outer_parens(&raw).to_string()
}

fn render_bool_expr(expr: &LoopExpr, dialect: LoopDialect) -> String {
    match expr {
        LoopExpr::Compare { op, lhs, rhs } => {
            let l = render_loop_expr(lhs, dialect);
            let r = render_loop_expr(rhs, dialect);
            format!("({l} {} {r})", op.symbol())
        }
        LoopExpr::IsNan(arg) => {
            let a = render_loop_expr(arg, dialect);
            match dialect {
                LoopDialect::Rust => format!("({a}).is_nan()"),
                LoopDialect::Wgsl => format!("({a} != {a})"),
                _ => format!("isnan({a})"),
            }
        }
        other => {
            let v = render_loop_expr(other, dialect);
            let zero = format_f32_lit(0.0, dialect);
            format!("(({v}) != {zero})")
        }
    }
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

/// Renders a typed [`LoopExpr`] as a standalone statement RHS without redundant outer parens.
pub fn render_top_loop_expr(expr: &LoopExpr, dialect: LoopDialect) -> String {
    unwrap_outer_parens(&render_loop_expr(expr, dialect)).to_string()
}

/// Renders a typed [`LoopExpr`] in the target `dialect`.
pub fn render_loop_expr(expr: &LoopExpr, dialect: LoopDialect) -> String {
    match expr {
        LoopExpr::ConstF32(v) => format_f32_lit(*v, dialect),
        LoopExpr::Var(v) => v.clone(),
        LoopExpr::IndexAsF32(idx) => {
            let rendered = if index_needs_signed(idx) {
                render_signed_index(idx, dialect)
            } else {
                render_unsigned_index(idx, dialect)
            };
            match dialect {
                LoopDialect::Rust => format!("(({rendered}) as f32)"),
                LoopDialect::Wgsl => format!("f32({rendered})"),
                _ => format!("((float)({rendered}))"),
            }
        }
        LoopExpr::Load { buf, index } => {
            let idx = render_index_expr(index, dialect);
            format!("{buf}[{idx}]")
        }
        LoopExpr::Unary { op, arg } => {
            let a = render_loop_expr(arg, dialect);
            match (op, dialect) {
                (UnaryLoopOp::Neg, _) => format!("(-({a}))"),
                (UnaryLoopOp::Abs, LoopDialect::Rust) => format!("{}.abs()", paren_receiver(&a)),
                (UnaryLoopOp::Abs, LoopDialect::Wgsl) => format!("abs({a})"),
                (UnaryLoopOp::Abs, _) => format!("fabsf({a})"),
                (UnaryLoopOp::Exp, LoopDialect::Rust) => format!("{}.exp()", paren_receiver(&a)),
                (UnaryLoopOp::Exp, LoopDialect::Wgsl) => format!("exp({a})"),
                (UnaryLoopOp::Exp, _) => format!("expf({a})"),
                (UnaryLoopOp::Log, LoopDialect::Rust) => format!("{}.ln()", paren_receiver(&a)),
                (UnaryLoopOp::Log, LoopDialect::Wgsl) => format!("log({a})"),
                (UnaryLoopOp::Log, _) => format!("logf({a})"),
                (UnaryLoopOp::Tanh, LoopDialect::Rust) => format!("{}.tanh()", paren_receiver(&a)),
                (UnaryLoopOp::Tanh, LoopDialect::Wgsl) => format!("tanh({a})"),
                (UnaryLoopOp::Tanh, _) => format!("tanhf({a})"),
                (UnaryLoopOp::Sqrt, LoopDialect::Rust) => format!("{}.sqrt()", paren_receiver(&a)),
                (UnaryLoopOp::Sqrt, LoopDialect::Wgsl) => format!("sqrt({a})"),
                (UnaryLoopOp::Sqrt, _) => format!("sqrtf({a})"),
                (UnaryLoopOp::Rsqrt, LoopDialect::Rust) => {
                    format!("(1.0_f32 / {}.sqrt())", paren_receiver(&a))
                }
                (UnaryLoopOp::Rsqrt, LoopDialect::Wgsl) => format!("(1.0 / sqrt({a}))"),
                (UnaryLoopOp::Rsqrt, _) => format!("(1.0f / sqrtf({a}))"),
                (UnaryLoopOp::Sin, LoopDialect::Rust) => format!("{}.sin()", paren_receiver(&a)),
                (UnaryLoopOp::Sin, LoopDialect::Wgsl) => format!("sin({a})"),
                (UnaryLoopOp::Sin, _) => format!("sinf({a})"),
                (UnaryLoopOp::Cos, LoopDialect::Rust) => format!("{}.cos()", paren_receiver(&a)),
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
                (UnaryLoopOp::Ceil, LoopDialect::Rust) => format!("{}.ceil()", paren_receiver(&a)),
                (UnaryLoopOp::Ceil, LoopDialect::Wgsl) => format!("ceil({a})"),
                (UnaryLoopOp::Ceil, _) => format!("ceilf({a})"),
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
            }
        }
        LoopExpr::Binary { op, lhs, rhs } => {
            let l = render_loop_expr(lhs, dialect);
            let r = render_loop_expr(rhs, dialect);
            match (op, dialect) {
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
            }
        }
        LoopExpr::Compare { op, lhs, rhs } => {
            let l = render_loop_expr(lhs, dialect);
            let r = render_loop_expr(rhs, dialect);
            let sym = op.symbol();
            match dialect {
                LoopDialect::Rust => format!("(if {l} {sym} {r} {{ 1.0_f32 }} else {{ 0.0_f32 }})"),
                LoopDialect::Wgsl => format!("select(0.0, 1.0, {l} {sym} {r})"),
                _ => format!("(({l} {sym} {r}) ? 1.0f : 0.0f)"),
            }
        }
        LoopExpr::Select {
            cond,
            on_true,
            on_false,
        } => {
            let c = render_bool_expr(cond, dialect);
            let t = render_loop_expr(on_true, dialect);
            let f = render_loop_expr(on_false, dialect);
            match dialect {
                LoopDialect::Rust => format!("(if {c} {{ {t} }} else {{ {f} }})"),
                LoopDialect::Wgsl => format!("select({f}, {t}, {c})"),
                _ => format!("(({c}) ? ({t}) : ({f}))"),
            }
        }
        LoopExpr::IsNan(arg) => {
            let a = render_loop_expr(arg, dialect);
            match dialect {
                LoopDialect::Rust => {
                    format!("(if ({a}).is_nan() {{ 1.0_f32 }} else {{ 0.0_f32 }})")
                }
                LoopDialect::Wgsl => format!("select(0.0, 1.0, ({a} != {a}))"),
                _ => format!("(isnan({a}) ? 1.0f : 0.0f)"),
            }
        }
        LoopExpr::DequantI8 {
            val,
            scale,
            zero_point,
        } => {
            let v = render_loop_expr(val, dialect);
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

/// Renders a [`LoopCond`] boolean expression in `dialect`.
pub fn render_loop_cond(cond: &LoopCond, dialect: LoopDialect) -> String {
    match cond {
        LoopCond::InBounds { expr, lo, hi } => {
            let e = render_signed_index(expr, dialect);
            match dialect {
                LoopDialect::Wgsl => format!("(i32({lo}) <= {e} && {e} < i32({hi}))"),
                _ => format!("({lo} <= {e} && {e} < {hi})"),
            }
        }
        LoopCond::And(a, b) => {
            format!(
                "({} && {})",
                render_loop_cond(a, dialect),
                render_loop_cond(b, dialect)
            )
        }
        LoopCond::NonZero(expr) => render_bool_expr(expr, dialect),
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
    heap_allocs: Option<&mut Vec<String>>,
) -> Result<()> {
    let mut heap_allocs = heap_allocs;
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if name != ret_name => {
            let alloc_len = (*len).max(1);
            if matches!(dialect, LoopDialect::C99) && alloc_len > STACK_ARENA_MAX_ELEMS {
                writeln!(
                    out,
                    "{pad}float* {name} = (float*)calloc({alloc_len}u, sizeof(float));"
                )?;
                if let Some(track) = heap_allocs.as_deref_mut() {
                    track.push(name.clone());
                }
            } else {
                writeln!(out, "{pad}float {name}[{alloc_len}] = {{0}};")?;
            }
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => match values {
            ConstFillValues::Splat { value, len } => {
                let lit = format_c_f32(*value);
                writeln!(
                    out,
                    "{pad}for (int _ci = 0; _ci < {len}; ++_ci) {{ {dst}[_ci] = {lit}; }}"
                )?;
            }
            ConstFillValues::Dense(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let lit = format_c_f32(v);
                    writeln!(out, "{pad}{dst}[{i}] = {lit};")?;
                }
            }
        },
        LoopStmt::LetScalar { name, init } => {
            let init_s = render_top_loop_expr(init, dialect);
            writeln!(out, "{pad}float {name} = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let expr_s = render_top_loop_expr(expr, dialect);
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
                    emit_c_family_loop_stmt(
                        out,
                        inner,
                        ret_name,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        heap_allocs.as_deref_mut(),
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
                    emit_c_family_loop_stmt(
                        out,
                        inner,
                        ret_name,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        heap_allocs.as_deref_mut(),
                    )?;
                }
                writeln!(out, "{pad}}}")?;
            } else {
                writeln!(
                    out,
                    "{pad}for (int {var} = {lower}; {var} < {upper}; {var} += {st}) {{"
                )?;
                for inner in body {
                    emit_c_family_loop_stmt(
                        out,
                        inner,
                        ret_name,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        heap_allocs.as_deref_mut(),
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
            let c_str = render_loop_cond(cond, dialect);
            writeln!(out, "{pad}if ({c_str}) {{")?;
            for inner in then_body {
                emit_c_family_loop_stmt(
                    out,
                    inner,
                    ret_name,
                    dialect,
                    thread_var,
                    indent + 1,
                    false,
                    false,
                    heap_allocs.as_deref_mut(),
                )?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{")?;
                for inner in else_body {
                    emit_c_family_loop_stmt(
                        out,
                        inner,
                        ret_name,
                        dialect,
                        thread_var,
                        indent + 1,
                        false,
                        false,
                        heap_allocs.as_deref_mut(),
                    )?;
                }
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let idx_s = render_index_expr(index, dialect);
            let expr_s = render_top_loop_expr(expr, dialect);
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
    out: &mut String,
) -> Result<()> {
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if name != ret_name => {
            let alloc_len = (*len).max(1);
            if alloc_len > STACK_ARENA_MAX_ELEMS {
                writeln!(out, "{pad}let mut {name} = vec![0.0_f32; {alloc_len}];")?;
            } else {
                writeln!(out, "{pad}let mut {name} = [0.0_f32; {alloc_len}];")?;
            }
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => match values {
            ConstFillValues::Splat { value, len } => {
                let lit = format_rust_f32(*value);
                writeln!(out, "{pad}for _ci in 0..{len} {{ {dst}[_ci] = {lit}; }}")?;
            }
            ConstFillValues::Dense(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let lit = format_rust_f32(v);
                    writeln!(out, "{pad}{dst}[{i}] = {lit};")?;
                }
            }
        },
        LoopStmt::LetScalar { name, init } => {
            let init_s = render_top_loop_expr(init, LoopDialect::Rust);
            writeln!(out, "{pad}let mut {name}: f32 = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let expr_s = render_top_loop_expr(expr, LoopDialect::Rust);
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
                emit_rust_loop_stmt(inner, ret_name, indent + 1, out)?;
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_raw = render_loop_cond(cond, LoopDialect::Rust);
            let c_str = unwrap_outer_parens(&c_raw);
            writeln!(out, "{pad}if {c_str} {{")?;
            for inner in then_body {
                emit_rust_loop_stmt(inner, ret_name, indent + 1, out)?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{")?;
                for inner in else_body {
                    emit_rust_loop_stmt(inner, ret_name, indent + 1, out)?;
                }
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let r_index = render_index_expr(index, LoopDialect::Rust);
            let r_expr = render_top_loop_expr(expr, LoopDialect::Rust);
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
    out: &mut String,
) -> Result<()> {
    let pad = "    ".repeat(indent);
    match stmt {
        LoopStmt::Comment(c) => {
            let safe = sanitize_comment(c);
            writeln!(out, "{pad}// {safe}")?;
        }
        LoopStmt::Alloc { name, len } if name != ret_name => {
            writeln!(out, "{pad}var {name}: array<f32, {len}>;")?;
        }
        LoopStmt::Alloc { .. } => {}
        LoopStmt::ConstFill { dst, values } => match values {
            ConstFillValues::Splat { value, len } => {
                let lit = format_wgsl_f32(*value);
                writeln!(
                    out,
                    "{pad}for (var _ci: u32 = 0u; _ci < {len}u; _ci = _ci + 1u) \
                     {{ {dst}[_ci] = {lit}; }}"
                )?;
            }
            ConstFillValues::Dense(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let lit = format_wgsl_f32(v);
                    writeln!(out, "{pad}{dst}[{i}u] = {lit};")?;
                }
            }
        },
        LoopStmt::LetScalar { name, init } => {
            let init_s = render_top_loop_expr(init, LoopDialect::Wgsl);
            writeln!(out, "{pad}var {name}: f32 = {init_s};")?;
        }
        LoopStmt::SetScalar { name, expr } => {
            let expr_s = render_top_loop_expr(expr, LoopDialect::Wgsl);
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
                    emit_wgsl_loop_stmt(inner, ret_name, indent + 1, false, out)?;
                }
                writeln!(out, "{pad}}}")?;
            } else {
                writeln!(
                    out,
                    "{pad}for (var {var}: u32 = {lower}u; {var} < {upper}u; \
                     {var} = {var} + {st}u) {{"
                )?;
                for inner in body {
                    emit_wgsl_loop_stmt(inner, ret_name, indent + 1, false, out)?;
                }
                writeln!(out, "{pad}}}")?;
            }
        }
        LoopStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_str = render_loop_cond(cond, LoopDialect::Wgsl);
            writeln!(out, "{pad}if ({c_str}) {{")?;
            for inner in then_body {
                emit_wgsl_loop_stmt(inner, ret_name, indent + 1, false, out)?;
            }
            if !else_body.is_empty() {
                writeln!(out, "{pad}}} else {{")?;
                for inner in else_body {
                    emit_wgsl_loop_stmt(inner, ret_name, indent + 1, false, out)?;
                }
            }
            writeln!(out, "{pad}}}")?;
        }
        LoopStmt::Assign { dst, index, expr } => {
            let w_index = render_index_expr(index, LoopDialect::Wgsl);
            let w_expr = render_top_loop_expr(expr, LoopDialect::Wgsl);
            writeln!(out, "{pad}{dst}[{w_index}] = {w_expr};")?;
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
