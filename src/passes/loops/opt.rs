//! Imperative Loop IR Optimization Passes (`LoopPass`, `OptimizeLoopIrPass`,
//! `OptimizeLoopIrTranslator`).

use super::lower::lower_to_loop_ir;
use crate::codegen::TargetConfig;
use crate::ir::{LoopModule, LoopStmt, Payload, Translator};
use anyhow::Result;

/// Progressive Lowering + Imperative Loop Optimization Translator
/// (`Ir(Module) -> Text(Optimized LoopIR)`).
#[derive(Default)]
pub struct OptimizeLoopIrTranslator {
    pub config: TargetConfig,
    pub pass: OptimizeLoopIrPass,
}

impl Translator for OptimizeLoopIrTranslator {
    fn name(&self) -> &str {
        "optimize-loop-ir"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        let mut loop_mod = lower_to_loop_ir(&module, &self.config);
        let _ = self.pass.run(&mut loop_mod);
        Ok(Payload::Text(loop_mod.to_string()))
    }
}

/// Imperative Loop IR Optimization Pass trait (`LoopModule -> LoopModule`).
pub trait LoopPass: Send + Sync {
    /// Canonical loop pass name.
    fn name(&self) -> &'static str;
    /// Mutates `loop_mod` in-place and returns the number of transformed loop statements.
    fn run(&mut self, loop_mod: &mut LoopModule) -> usize;
}

/// Unified Imperative Loop IR Optimization Pass (`optimize-loop-ir`).
///
/// Consolidates loop interchange, unrolling, vectorization, fusion of adjacent identical-trip-count
/// elementwise `For` loops, register unroll-and-jam, outer-loop parallelization, and loop fission
/// directly over [`LoopModule`].
#[derive(Debug, Clone)]
pub struct OptimizeLoopIrPass {
    /// Enable loop fusion of adjacent elementwise `For` loops with identical bounds.
    pub fuse_loops: bool,
    /// Enable inner-loop SIMD vectorization (`vectorized = true`).
    pub vectorize: bool,
    /// Inner-loop unroll factor (`>= 1`).
    pub unroll_factor: usize,
    /// Enable outer-loop multicore parallelization (`parallel = true`).
    pub parallel: bool,
    /// Enable loop interchange (`i -> j -> p` to `i -> p -> j`).
    pub interchange: bool,
}

impl Default for OptimizeLoopIrPass {
    fn default() -> Self {
        Self {
            fuse_loops: true,
            vectorize: true,
            unroll_factor: 4,
            parallel: true,
            interchange: true,
        }
    }
}

impl LoopPass for OptimizeLoopIrPass {
    fn name(&self) -> &'static str {
        "optimize-loop-ir"
    }

    fn run(&mut self, loop_mod: &mut LoopModule) -> usize {
        let mut modified = 0usize;
        for kernel in &mut loop_mod.kernels {
            if self.fuse_loops {
                modified += fuse_adjacent_for_loops(&mut kernel.body);
            }
            for stmt in &mut kernel.body {
                modified += optimize_loop_stmt(
                    stmt,
                    self.parallel,
                    self.vectorize,
                    self.unroll_factor.max(1),
                    self.interchange,
                    true,
                );
            }
        }
        modified
    }
}

fn can_fuse_for(first: &LoopStmt, second: &LoopStmt) -> bool {
    match (first, second) {
        (
            LoopStmt::For {
                var: v1,
                lower: l1,
                upper: u1,
                step: s1,
                ..
            },
            LoopStmt::For {
                var: v2,
                lower: l2,
                upper: u2,
                step: s2,
                ..
            },
        ) => v1 == v2 && l1 == l2 && u1 == u2 && s1 == s2 && v1 == "idx",
        _ => false,
    }
}

fn fuse_adjacent_for_loops(stmts: &mut Vec<LoopStmt>) -> usize {
    let input = std::mem::take(stmts);
    let mut out = Vec::with_capacity(input.len());
    let mut active_for: Option<LoopStmt> = None;
    let mut pending: Vec<LoopStmt> = Vec::new();
    let mut fused = 0usize;

    for stmt in input {
        if active_for.is_some() {
            if matches!(stmt, LoopStmt::Alloc { .. } | LoopStmt::Comment(_)) {
                pending.push(stmt);
                continue;
            }
            if active_for
                .as_ref()
                .is_some_and(|cur| can_fuse_for(cur, &stmt))
            {
                if let (
                    Some(LoopStmt::For {
                        body: active_body, ..
                    }),
                    LoopStmt::For {
                        body: mut next_body,
                        ..
                    },
                ) = (active_for.as_mut(), stmt)
                {
                    active_body.append(&mut next_body);
                }
                out.append(&mut pending);
                fused += 1;
                continue;
            }
            if let Some(flushed) = active_for.take() {
                out.push(flushed);
            }
            out.append(&mut pending);
        }

        if matches!(&stmt, LoopStmt::For { var, .. } if var == "idx") {
            active_for = Some(stmt);
        } else {
            out.push(stmt);
        }
    }

    if let Some(flushed) = active_for {
        out.push(flushed);
    }
    out.append(&mut pending);

    *stmts = out;
    fused
}

fn optimize_loop_stmt(
    stmt: &mut LoopStmt,
    parallel: bool,
    vectorize: bool,
    unroll_factor: usize,
    interchange: bool,
    is_outer: bool,
) -> usize {
    let mut count = 0usize;
    match stmt {
        LoopStmt::For {
            var,
            parallel: p,
            vectorized: v,
            unroll: u,
            body,
            ..
        } => {
            if interchange
                && var == "i"
                && body.len() == 1
                && let LoopStmt::For {
                    var: v_mid,
                    lower: l_mid,
                    upper: u_mid,
                    step: s_mid,
                    body: mid_body,
                    ..
                } = &mut body[0]
                && v_mid == "j"
                && mid_body.len() == 1
                && let LoopStmt::For {
                    var: v_in,
                    lower: l_in,
                    upper: u_in,
                    step: s_in,
                    ..
                } = &mut mid_body[0]
                && v_in == "p"
            {
                std::mem::swap(v_mid, v_in);
                std::mem::swap(l_mid, l_in);
                std::mem::swap(u_mid, u_in);
                std::mem::swap(s_mid, s_in);
                count += 1;
            }
            let has_nested_for = body.iter().any(|s| matches!(s, LoopStmt::For { .. }));
            if is_outer && parallel && !*p {
                *p = true;
                count += 1;
            }
            if !has_nested_for {
                if vectorize && !*v {
                    *v = true;
                    count += 1;
                }
                if unroll_factor > 1 && *u != unroll_factor {
                    *u = unroll_factor;
                    count += 1;
                }
            }
            for inner in body {
                count += optimize_loop_stmt(
                    inner,
                    parallel,
                    vectorize,
                    unroll_factor,
                    interchange,
                    false,
                );
            }
        }
        LoopStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for inner in then_body.iter_mut().chain(else_body.iter_mut()) {
                count += optimize_loop_stmt(
                    inner,
                    parallel,
                    vectorize,
                    unroll_factor,
                    interchange,
                    false,
                );
            }
        }
        _ => {}
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_for(var: &str, upper: usize, step: usize, tag: &str) -> LoopStmt {
        LoopStmt::For {
            var: var.to_string(),
            lower: 0,
            upper,
            step,
            parallel: false,
            vectorized: false,
            unroll: 1,
            body: vec![LoopStmt::Comment(tag.to_string())],
        }
    }

    fn make_alloc(name: &str, len: usize) -> LoopStmt {
        LoopStmt::Alloc {
            name: name.to_string(),
            len,
        }
    }

    #[test]
    fn fuse_chained_across_alloc_and_comment_preserves_order_and_flags() {
        let mut stmts = vec![
            LoopStmt::For {
                var: "idx".to_string(),
                lower: 0,
                upper: 8,
                step: 1,
                parallel: true,
                vectorized: false,
                unroll: 2,
                body: vec![LoopStmt::Comment("b1".to_string())],
            },
            make_alloc("buf_a", 8),
            LoopStmt::Comment("mid".to_string()),
            LoopStmt::For {
                var: "idx".to_string(),
                lower: 0,
                upper: 8,
                step: 1,
                parallel: false,
                vectorized: true,
                unroll: 4,
                body: vec![LoopStmt::Comment("b2".to_string())],
            },
            make_alloc("buf_b", 8),
            make_for("idx", 8, 1, "b3"),
        ];

        let fused = fuse_adjacent_for_loops(&mut stmts);
        assert_eq!(fused, 2);
        assert_eq!(
            stmts,
            vec![
                make_alloc("buf_a", 8),
                LoopStmt::Comment("mid".to_string()),
                make_alloc("buf_b", 8),
                LoopStmt::For {
                    var: "idx".to_string(),
                    lower: 0,
                    upper: 8,
                    step: 1,
                    parallel: true,
                    vectorized: false,
                    unroll: 2,
                    body: vec![
                        LoopStmt::Comment("b1".to_string()),
                        LoopStmt::Comment("b2".to_string()),
                        LoopStmt::Comment("b3".to_string()),
                    ],
                },
            ]
        );
    }

    #[test]
    fn fuse_keeps_trailing_unhoisted_alloc_and_comment_after_loop() {
        let mut stmts = vec![
            make_for("idx", 16, 1, "b1"),
            make_alloc("buf_fused", 16),
            make_for("idx", 16, 1, "b2"),
            make_alloc("buf_trailing", 16),
            LoopStmt::Comment("tail".to_string()),
        ];

        let fused = fuse_adjacent_for_loops(&mut stmts);
        assert_eq!(fused, 1);
        assert_eq!(
            stmts,
            vec![
                make_alloc("buf_fused", 16),
                LoopStmt::For {
                    var: "idx".to_string(),
                    lower: 0,
                    upper: 16,
                    step: 1,
                    parallel: false,
                    vectorized: false,
                    unroll: 1,
                    body: vec![
                        LoopStmt::Comment("b1".to_string()),
                        LoopStmt::Comment("b2".to_string()),
                    ],
                },
                make_alloc("buf_trailing", 16),
                LoopStmt::Comment("tail".to_string()),
            ]
        );
    }

    #[test]
    fn fuse_non_matching_bounds_flushes_and_starts_new_active_loop() {
        let mut stmts = vec![
            make_for("idx", 8, 1, "b1"),
            make_alloc("unhoisted", 8),
            make_for("idx", 16, 1, "b2"),
            make_alloc("hoisted", 16),
            make_for("idx", 16, 1, "b3"),
            make_for("idx", 16, 2, "b4"),
        ];

        let fused = fuse_adjacent_for_loops(&mut stmts);
        assert_eq!(fused, 1);
        assert_eq!(
            stmts,
            vec![
                make_for("idx", 8, 1, "b1"),
                make_alloc("unhoisted", 8),
                make_alloc("hoisted", 16),
                LoopStmt::For {
                    var: "idx".to_string(),
                    lower: 0,
                    upper: 16,
                    step: 1,
                    parallel: false,
                    vectorized: false,
                    unroll: 1,
                    body: vec![
                        LoopStmt::Comment("b2".to_string()),
                        LoopStmt::Comment("b3".to_string()),
                    ],
                },
                make_for("idx", 16, 2, "b4"),
            ]
        );
    }

    #[test]
    fn fuse_skips_non_idx_loops_and_respects_barriers() {
        let mut non_idx = vec![
            make_for("i", 8, 1, "b1"),
            make_alloc("buf", 8),
            make_for("i", 8, 1, "b2"),
        ];
        let expected_non_idx = non_idx.clone();
        assert_eq!(fuse_adjacent_for_loops(&mut non_idx), 0);
        assert_eq!(non_idx, expected_non_idx);

        let barrier = LoopStmt::Call {
            callee: "helper".to_string(),
            args: vec!["x".to_string()],
            dst: "y".to_string(),
            dst_len: 8,
        };
        let mut with_barrier = vec![
            make_for("idx", 8, 1, "b1"),
            make_alloc("buf", 8),
            barrier,
            make_for("idx", 8, 1, "b2"),
        ];
        let expected_barrier = with_barrier.clone();
        assert_eq!(fuse_adjacent_for_loops(&mut with_barrier), 0);
        assert_eq!(with_barrier, expected_barrier);
    }

    #[test]
    fn fuse_handles_empty_and_single_statement_bodies() {
        let mut empty: Vec<LoopStmt> = Vec::new();
        assert_eq!(fuse_adjacent_for_loops(&mut empty), 0);
        assert!(empty.is_empty());

        let mut single_for = vec![make_for("idx", 8, 1, "only")];
        let expected_for = single_for.clone();
        assert_eq!(fuse_adjacent_for_loops(&mut single_for), 0);
        assert_eq!(single_for, expected_for);

        let mut single_alloc = vec![make_alloc("only", 4)];
        let expected_alloc = single_alloc.clone();
        assert_eq!(fuse_adjacent_for_loops(&mut single_alloc), 0);
        assert_eq!(single_alloc, expected_alloc);
    }
}
