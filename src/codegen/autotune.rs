//! Roofline-guided polyhedral & loop schedule auto-tuner (`autotune_module`).
//!
//! Searches over candidate [`TargetConfig`] schedules (loop order `MNK`/`MKN`/`NKM`, L1/L2 cache
//! tile sizes, `(mr x nr)` Unroll-and-Jam register micro-kernels, inner-loop unroll factors,
//! Split-K reduction factors, SIMD vectorization, OpenMP parallelism, and software prefetching)
//! and scores each candidate against a [`HardwareRoofline`] and the module's tensor shapes.

use crate::codegen::cost_model::{
    GemmLoopOrder, HardwareRoofline, TargetConfig, analyze_module_cost_with_roofline,
};
use crate::codegen::{
    CodegenTarget, NumericMismatchDetail, compare_output_tensors_with_tol, create_secure_temp_dir,
    evaluate_function, format_rust_f32, generate_code_with_config, generate_synthetic_inputs,
    run_command_with_timeout, sanitize_ident, tensor_len,
};
use crate::ir::{Dim, Module, OpId};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::process::Command;
use std::time::Duration;

/// Verification and measurement provenance for an [`AutotuneCandidate`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AutotuneCandidateStatus {
    /// Scored only by the analytical Roofline cost model (not empirically JIT-benchmarked).
    #[default]
    Analytical,
    /// Compiled, executed, and numerically verified via native JIT benchmarking.
    JitVerified,
    /// Native JIT compilation or execution failed.
    JitCompileFailed {
        /// Diagnostic error message from compilation or execution.
        reason: String,
    },
    /// Native JIT executed, but outputs failed numerical verification against the reference IR.
    JitNumericFailed {
        /// Diagnostic details of the numerical verification mismatch.
        reason: String,
    },
}

impl AutotuneCandidateStatus {
    /// Short fixed-width table label for this verification status.
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::Analytical => "analytical",
            Self::JitVerified => "jit-ok",
            Self::JitCompileFailed { .. } => "jit-err",
            Self::JitNumericFailed { .. } => "num-err",
        }
    }

    /// Returns `true` if this candidate was empirically timed and numerically verified via JIT.
    pub fn is_jit_verified(&self) -> bool {
        matches!(self, Self::JitVerified)
    }

    /// Returns the recorded failure reason, if JIT compilation or numerical verification failed.
    pub fn failure_reason(&self) -> Option<&str> {
        match self {
            Self::JitCompileFailed { reason } | Self::JitNumericFailed { reason } => {
                Some(reason.as_str())
            }
            Self::Analytical | Self::JitVerified => None,
        }
    }
}

/// A single evaluated schedule candidate from the auto-tuner search space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneCandidate {
    /// Human-readable schedule summary label.
    pub label: String,
    /// Candidate hardware & loop-transformation configuration.
    pub config: TargetConfig,
    /// Estimated effective memory traffic in bytes after cache/register blocking reuse.
    pub effective_memory_bytes: u64,
    /// Estimated effective compute throughput in GFLOP/s.
    pub effective_gflops: f64,
    /// Estimated execution latency in nanoseconds.
    pub estimated_latency_ns: f64,
    /// Speedup factor relative to the naive baseline schedule (`TargetConfig::default()`).
    pub speedup_over_baseline: f64,
    /// Verification and measurement provenance for this candidate.
    #[serde(default)]
    pub status: AutotuneCandidateStatus,
}

impl AutotuneCandidate {
    /// Formats the canonical `castforge codegen` CLI flags needed to reproduce this schedule.
    pub fn cli_flags(&self) -> String {
        let cfg = &self.config;
        let mut flags = vec![format!("--loop-order {}", cfg.loop_order.as_str())];
        if cfg.tile_m > 0 {
            flags.push(format!("--tile-size {}", cfg.tile_m));
        }
        if cfg.l2_tile_size > 0 {
            flags.push(format!("--l2-tile-size {}", cfg.l2_tile_size));
        }
        if cfg.reg_tile_m > 0 || cfg.reg_tile_n > 0 {
            if cfg.reg_tile_m == cfg.reg_tile_n {
                flags.push(format!("--reg-tile {}", cfg.reg_tile_m));
            } else {
                flags.push(format!("--reg-tile {}x{}", cfg.reg_tile_m, cfg.reg_tile_n));
            }
        }
        if cfg.unroll_factor > 1 {
            flags.push(format!("--unroll {}", cfg.unroll_factor));
        }
        if cfg.prefetch_distance > 0 {
            flags.push(format!("--prefetch {}", cfg.prefetch_distance));
        }
        if cfg.split_k > 1 {
            flags.push(format!("--split-k {}", cfg.split_k));
        }
        if cfg.parallel {
            flags.push("--parallel".to_string());
        }
        if cfg.collapse_loops {
            flags.push("--collapse-loops".to_string());
        }
        if cfg.vectorize {
            flags.push("--vectorize".to_string());
        }
        if cfg.double_buffer {
            flags.push("--double-buffer".to_string());
        }
        if cfg.loop_skew {
            flags.push("--loop-skew".to_string());
        }
        flags.join(" ")
    }
}

/// Complete auto-tuning report over a module for a target [`HardwareRoofline`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneReport {
    /// Target hardware Roofline model used for scoring.
    pub roofline: HardwareRoofline,
    /// Baseline (naive `TargetConfig::default()`) latency in nanoseconds.
    pub baseline_latency_ns: f64,
    /// Best-performing candidate schedule discovered.
    pub best: AutotuneCandidate,
    /// Top ranked candidate schedules sorted by ascending `estimated_latency_ns`.
    pub candidates: Vec<AutotuneCandidate>,
    /// Total number of schedule candidates evaluated.
    pub total_evaluated: usize,
}

impl AutotuneReport {
    /// Formats a human-readable table of the top auto-tuned schedules.
    pub fn summary_table(&self, top_k: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== CastForge Roofline-Guided Loop Schedule Auto-Tuner \
             ({:.0} GFLOP/s, {:.0} GB/s) ===",
            self.roofline.peak_gflops, self.roofline.peak_bandwidth_gbps
        );
        let _ = writeln!(
            out,
            "Evaluated Schedules: {} | Baseline Latency: {:.2} ns | Best Speedup: {:.2}x",
            self.total_evaluated, self.baseline_latency_ns, self.best.speedup_over_baseline
        );
        let _ = writeln!(
            out,
            "Recommended Schedule: {} ({})",
            self.best.label,
            self.best.cli_flags()
        );
        let header = format!(
            "{:<4} | {:<44} | {:>10} | {:>12} | {:>10} | {:>8} | {:<10}",
            "Rank",
            "Schedule Configuration",
            "Eff. Bytes",
            "Eff. GFLOP/s",
            "Est. (ns)",
            "Speedup",
            "Status"
        );
        let _ = writeln!(out, "{header}");
        let _ = writeln!(out, "{}", "-".repeat(header.len()));
        for (idx, cand) in self.candidates.iter().take(top_k).enumerate() {
            let _ = writeln!(
                out,
                "#{:<3} | {:<44} | {:>10} | {:>12.2} | {:>10.2} | {:>7.2}x | {:<10}",
                idx + 1,
                cand.label,
                cand.effective_memory_bytes,
                cand.effective_gflops,
                cand.estimated_latency_ns,
                cand.speedup_over_baseline,
                cand.status.short_label()
            );
        }
        out
    }
}

/// Searches the polyhedral/HPC loop schedule space for `module` under `roofline` and returns
/// the ranked [`AutotuneReport`].
pub fn autotune_module(module: &Module, roofline: &HardwareRoofline) -> AutotuneReport {
    let base_cost = analyze_module_cost_with_roofline(module, roofline);
    let (max_m, max_n, max_k) = dominant_gemm_dims(module);

    let baseline_cfg = TargetConfig::default();
    let baseline_cand = score_candidate(
        &baseline_cfg,
        &base_cost.total_flops,
        &base_cost.total_memory_traffic_bytes,
        (max_m, max_n, max_k),
        roofline,
        None,
    );
    let baseline_ns = baseline_cand.estimated_latency_ns.max(1e-6);

    let mut candidates = Vec::new();
    let orders = [GemmLoopOrder::Mnk, GemmLoopOrder::Mkn, GemmLoopOrder::Nkm];
    let l1_tiles = [0usize, 8, 16, 32];
    let l2_tiles = [0usize, 64];
    let reg_tiles = [(0usize, 0usize), (2, 2), (2, 4), (4, 4)];
    let unrolls = [1usize, 2, 4];
    let split_ks = [1usize, 2, 4];

    for &order in &orders {
        for &l1 in &l1_tiles {
            for &l2 in &l2_tiles {
                if l2 > 0 && l1 == 0 {
                    continue;
                }
                for &(mr, nr) in &reg_tiles {
                    // Register tiling is mutually exclusive with cache tiling and non-MNK orders
                    if mr > 0 && (l1 > 0 || l2 > 0 || order != GemmLoopOrder::Mnk) {
                        continue;
                    }
                    // Cache tiling uses its own tiled MNK schedule
                    if l1 > 0 && order != GemmLoopOrder::Mnk {
                        continue;
                    }
                    for &uf in &unrolls {
                        // K-unrolling only applies to non-tiled, non-register-tiled MNK
                        if uf > 1 && (mr > 0 || l1 > 0 || order != GemmLoopOrder::Mnk) {
                            continue;
                        }
                        for &sk in &split_ks {
                            // Split-K is mutually exclusive with register/cache tiling & unrolling
                            if sk > 1
                                && (mr > 0
                                    || l1 > 0
                                    || l2 > 0
                                    || uf > 1
                                    || order != GemmLoopOrder::Mnk)
                            {
                                continue;
                            }
                            for &vec_en in &[false, true] {
                                for &par_en in &[false, true] {
                                    let pf = if l1 >= 16 || mr >= 2 { 4 } else { 0 };
                                    let cfg = TargetConfig {
                                        tile_m: l1,
                                        tile_n: l1,
                                        tile_k: l1,
                                        simd_width: 8,
                                        wgsl_workgroup_size: 64,
                                        loop_order: order,
                                        unroll_factor: uf,
                                        vectorize: vec_en,
                                        reg_tile_m: mr,
                                        reg_tile_n: nr,
                                        collapse_loops: par_en,
                                        parallel: par_en,
                                        l2_tile_size: l2,
                                        prefetch_distance: pf,
                                        split_k: sk,
                                        loop_skew: false,
                                        double_buffer: l1 >= 16,
                                        simd_isa: crate::codegen::SimdIsa::Scalar,
                                    };
                                    let cand = score_candidate(
                                        &cfg,
                                        &base_cost.total_flops,
                                        &base_cost.total_memory_traffic_bytes,
                                        (max_m, max_n, max_k),
                                        roofline,
                                        Some(baseline_ns),
                                    );
                                    candidates.push(cand);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        a.estimated_latency_ns
            .partial_cmp(&b.estimated_latency_ns)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_evaluated = candidates.len();
    let best = candidates.first().cloned().unwrap_or(baseline_cand);
    candidates.truncate(15);

    AutotuneReport {
        roofline: *roofline,
        baseline_latency_ns: baseline_ns,
        best,
        candidates,
        total_evaluated,
    }
}

fn score_candidate(
    cfg: &TargetConfig,
    total_flops: &u64,
    base_bytes: &u64,
    (m, n, k): (usize, usize, usize),
    roofline: &HardwareRoofline,
    baseline_ns: Option<f64>,
) -> AutotuneCandidate {
    let flops = (*total_flops).max(1) as f64;
    let raw_bytes = (*base_bytes).max(1) as f64;

    // 1. Model memory traffic reduction from register blocking (mr x nr), L1 tiling, and L2 tiling
    let mut mem_factor = 1.0_f64;
    if cfg.is_register_tiled() {
        let mr = cfg.reg_tile_m.min(m.max(2)) as f64;
        let nr = cfg.reg_tile_n.min(n.max(2)) as f64;
        // Register blocking reduces A+B reloads from 2*mr*nr to (mr + nr)
        let reg_reuse = (mr + nr) / (2.0 * mr * nr);
        mem_factor *= reg_reuse.clamp(0.25, 1.0);
    }
    if cfg.is_tiled() {
        let l1_fit = if cfg.tile_m <= 32 { 0.72 } else { 0.85 };
        mem_factor *= l1_fit;
    }
    if cfg.l2_tile_size > 0 {
        mem_factor *= 0.88;
    }
    if cfg.prefetch_distance > 0 {
        mem_factor *= 0.93;
    }

    // 2. Model compute throughput utilization (SIMD, loop order stride, unrolling, parallelism)
    let mut compute_util = 0.22_f64;
    match cfg.loop_order {
        GemmLoopOrder::Mkn => compute_util *= 1.35, // Unit-stride row-streaming
        GemmLoopOrder::Mnk => compute_util *= 1.0,
        GemmLoopOrder::Nkm => compute_util *= 0.95,
    }
    if cfg.vectorize {
        compute_util *= 1.85;
    }
    if cfg.unroll_factor > 1 {
        let uf_gain = match cfg.unroll_factor {
            2 => 1.18,
            4 => 1.28,
            _ => 1.22,
        };
        compute_util *= uf_gain;
    }
    if cfg.is_register_tiled() {
        compute_util *= 1.32;
    }
    if cfg.parallel {
        let par_ways = m.max(n).clamp(1, 4) as f64;
        compute_util *= 1.0 + 0.35 * (par_ways - 1.0);
    }
    if cfg.split_k > 1 {
        if m <= 2 && k >= cfg.split_k * 2 {
            compute_util *= 1.25;
        } else if k < cfg.split_k * 2 {
            compute_util *= 0.85;
        }
    }
    compute_util = compute_util.clamp(0.10, 1.0);

    let effective_memory_bytes = ((raw_bytes * mem_factor).round() as u64).max(1);
    let eff_peak_gflops = (roofline.peak_gflops * compute_util).max(1.0);
    let compute_ns = flops / eff_peak_gflops;
    let mem_ns = (effective_memory_bytes as f64) / roofline.peak_bandwidth_gbps.max(1.0);
    let estimated_latency_ns = compute_ns.max(mem_ns).max(0.01);
    let effective_gflops = flops / estimated_latency_ns;
    let speedup_over_baseline = match baseline_ns {
        Some(b) if b > 0.0 => b / estimated_latency_ns,
        _ => 1.0,
    };

    let order_str = match cfg.loop_order {
        GemmLoopOrder::Mnk => "MNK",
        GemmLoopOrder::Mkn => "MKN",
        GemmLoopOrder::Nkm => "NKM",
    };
    let label = format!(
        "ord={order_str} L1={} L2={} reg={}x{} uf={} sk={} vec={} par={}",
        cfg.tile_m,
        cfg.l2_tile_size,
        cfg.reg_tile_m,
        cfg.reg_tile_n,
        cfg.unroll_factor,
        cfg.split_k,
        u8::from(cfg.vectorize),
        u8::from(cfg.parallel)
    );

    AutotuneCandidate {
        label,
        config: *cfg,
        effective_memory_bytes,
        effective_gflops,
        estimated_latency_ns,
        speedup_over_baseline,
        status: AutotuneCandidateStatus::Analytical,
    }
}

fn dominant_gemm_dims(module: &Module) -> (usize, usize, usize) {
    let mut best = (4usize, 4usize, 4usize);
    let mut best_vol = 0usize;
    let mut found_gemm = false;
    for op_id in module.live_ops() {
        let op = &module.ops[op_id];
        if op.operands.len() >= 2 && !op.results.is_empty() {
            let is_gemm = matches!(
                op.name.name.as_str(),
                "dot_general"
                    | "fused_matmul_bias"
                    | "fused_matmul_epilogue"
                    | "fused_qmatmul"
                    | "fused_gated_mlp"
                    | "fused_moe"
                    | "scaled_dot_product_attention"
                    | "fused_attention"
            );
            if found_gemm && !is_gemm {
                continue;
            }
            let lhs_d = static_shape(module, op.operands[0]);
            let out_d = static_shape(module, op.results[0]);
            if lhs_d.len() >= 2 && out_d.len() >= 2 {
                let n = *out_d.last().unwrap_or(&1);
                let m = out_d[..out_d.len() - 1]
                    .iter()
                    .copied()
                    .product::<usize>()
                    .max(1);
                let k = *lhs_d.last().unwrap_or(&1);
                let vol = m * n * k;
                if (is_gemm && !found_gemm) || vol > best_vol {
                    found_gemm = found_gemm || is_gemm;
                    best_vol = vol;
                    best = (m, n, k);
                }
            }
        }
    }
    best
}

fn static_shape(module: &Module, val_id: crate::ir::ValueId) -> Vec<usize> {
    module.values[val_id]
        .ty
        .as_tensor()
        .map(|t| {
            t.shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n > 0 => *n as usize,
                    _ => 1,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Stamps the schedule parameters of `config` (`loop_tile_m`, `loop_order`, `loop_unroll`,
/// `simd_vectorize`, etc.) directly onto all compute operations in `module`.
pub fn apply_schedule_to_module(module: &mut Module, config: &TargetConfig) {
    use crate::ir::Attribute;
    let live = module.live_ops();
    for op_id in live {
        let op = &mut module.ops[op_id];
        if op.is_op("builtin", "module")
            || op.is_op("func", "func")
            || op.is_op("func", "return")
            || op.is_op("stablehlo", "constant")
        {
            continue;
        }
        if config.tile_m > 0 {
            op.attributes.insert(
                "loop_tile_m".to_string(),
                Attribute::Int(config.tile_m as i64),
            );
            op.attributes.insert(
                "loop_tile_n".to_string(),
                Attribute::Int(config.tile_n as i64),
            );
            op.attributes.insert(
                "loop_tile_k".to_string(),
                Attribute::Int(config.tile_k as i64),
            );
        }
        if config.l2_tile_size > 0 {
            op.attributes.insert(
                "loop_l2_tile".to_string(),
                Attribute::Int(config.l2_tile_size as i64),
            );
        }
        if config.reg_tile_m > 1 && config.reg_tile_n > 1 {
            op.attributes.insert(
                "loop_reg_m".to_string(),
                Attribute::Int(config.reg_tile_m as i64),
            );
            op.attributes.insert(
                "loop_reg_n".to_string(),
                Attribute::Int(config.reg_tile_n as i64),
            );
        }
        op.attributes.insert(
            "loop_order".to_string(),
            Attribute::String(config.loop_order.as_str().to_string()),
        );
        if config.unroll_factor > 1 {
            op.attributes.insert(
                "loop_unroll".to_string(),
                Attribute::Int(config.unroll_factor as i64),
            );
        }
        if config.prefetch_distance > 0 {
            op.attributes.insert(
                "loop_prefetch".to_string(),
                Attribute::Int(config.prefetch_distance as i64),
            );
        }
        if config.split_k > 1 {
            op.attributes.insert(
                "loop_split_k".to_string(),
                Attribute::Int(config.split_k as i64),
            );
        }
        if config.double_buffer {
            op.attributes
                .insert("loop_double_buffer".to_string(), Attribute::Bool(true));
        }
        if config.vectorize {
            op.attributes
                .insert("simd_vectorize".to_string(), Attribute::Bool(true));
            op.attributes.insert(
                "simd_width".to_string(),
                Attribute::Int(config.simd_width as i64),
            );
        }
        if config.parallel {
            op.attributes
                .insert("loop_parallel".to_string(), Attribute::Bool(true));
        }
    }
}

/// Pipeable Auto-Tuning Schedule Translator (`Ir(Module) -> Ir(Module)`).
///
/// Evaluates the Roofline-guided polyhedral schedule search space (`autotune_module`) and
/// stamps the winning [`TargetConfig`] attributes directly onto the IR so downstream
/// `codegen-*` translators automatically emit the optimal schedule.
#[derive(Default)]
pub struct AutotuneScheduleTranslator {
    /// Target hardware Roofline model used for schedule scoring.
    pub roofline: HardwareRoofline,
}

impl crate::ir::Translator for AutotuneScheduleTranslator {
    fn name(&self) -> &str {
        "autotune-schedule"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let mut module = input.into_ir()?;
        let report = autotune_module(&module, &self.roofline);
        apply_schedule_to_module(&mut module, &report.best.config);
        Ok(crate::ir::Payload::from_ir(module))
    }
}

/// Configuration options for [`jit_execute_and_benchmark_with_options`].
#[derive(Debug, Clone)]
pub struct JitBenchmarkOptions {
    /// Target `func.func` operation to benchmark (defaults to the first function in the module).
    pub func: Option<OpId>,
    /// Optional explicit input tensors overriding deterministic synthetic inputs.
    pub inputs: Option<Vec<Vec<f32>>>,
    /// Number of warmup iterations before timing (clamped to at least 1).
    pub warmup: usize,
    /// Number of timed benchmark iterations (clamped to at least 1).
    pub iterations: usize,
    /// Absolute tolerance used when verifying JIT outputs against the reference interpreter.
    pub atol: f32,
    /// Relative tolerance used when verifying JIT outputs against the reference interpreter.
    pub rtol: f32,
}

impl Default for JitBenchmarkOptions {
    fn default() -> Self {
        Self {
            func: None,
            inputs: None,
            warmup: 3,
            iterations: 20,
            atol: 1e-3,
            rtol: 0.0,
        }
    }
}

/// Result of compiling and benchmarking a generated kernel on the native host CPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JitBenchmarkResult {
    /// Codegen target compiled (`Rust` or `C`).
    pub target: CodegenTarget,
    /// Loop schedule configuration used.
    pub config: TargetConfig,
    /// Average wall-clock execution latency in nanoseconds across `iterations`.
    pub avg_latency_ns: f64,
    /// Minimum wall-clock execution latency in nanoseconds across `iterations`.
    pub min_latency_ns: f64,
    /// Number of timed benchmark iterations executed.
    pub iterations: usize,
    /// Output tensor elements produced by the compiled native binary.
    pub outputs: Vec<f32>,
    /// Whether the native binary outputs matched the reference IR interpreter within tolerance.
    pub numerics_verified: bool,
    /// Maximum absolute difference between native binary output and reference interpreter.
    pub max_abs_diff: f32,
    /// Maximum relative difference between native binary output and reference interpreter.
    #[serde(default)]
    pub max_rel_diff: f32,
    /// Absolute tolerance applied during numerical verification.
    #[serde(default)]
    pub atol: f32,
    /// Relative tolerance applied during numerical verification.
    #[serde(default)]
    pub rtol: f32,
    /// Pinpoint details for the worst finite difference or first non-finite mismatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_mismatch: Option<NumericMismatchDetail>,
    /// Formatted root-cause diagnostic when `numerics_verified` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_detail: Option<String>,
}

impl JitBenchmarkResult {
    /// Returns a formatted diagnostic describing the root cause of a numerical verification
    /// failure, including exact coordinates and any non-finite classification when available.
    pub fn format_failure(&self) -> String {
        if let Some(detail) = &self.failure_detail {
            return detail.clone();
        }
        if let Some(m) = self.worst_mismatch {
            if let Some(kind) = m.non_finite_kind {
                return format!(
                    "Numerical verification failed: non-finite {kind} mismatch at \
                     output[{}][{}] (expected={}, actual={}, abs_diff={:.6e})",
                    m.output_index, m.element_index, m.expected, m.actual, m.abs_diff
                );
            }
            return format!(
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
            );
        }
        format!(
            "Numerical verification failed: max_abs_diff {:.6e} (atol {:.2e}, rtol {:.2e})",
            self.max_abs_diff, self.atol, self.rtol
        )
    }
}

/// Strictly parses comma-separated 8-digit IEEE-754 hexadecimal bit patterns emitted after
/// `OUTPUTS:` by a native JIT benchmark binary.
fn parse_jit_outputs_hex(rest: &str, expected_len: usize) -> Result<Vec<f32>> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        bail!("JIT output element count mismatch: expected {expected_len}, got 0");
    }

    let mut outputs = Vec::with_capacity(expected_len);
    for (idx, raw_tok) in trimmed.split(',').enumerate() {
        let tok = raw_tok.trim();
        if tok.len() != 8 || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!(
                "Malformed JIT output hex token at index {idx}: `{tok}` \
                 (expected 8 hexadecimal digits)"
            );
        }
        let bits = u32::from_str_radix(tok, 16).map_err(|e| {
            anyhow!("Failed to parse JIT output hex token `{tok}` at index {idx}: {e}")
        })?;
        outputs.push(f32::from_bits(bits));
    }

    if outputs.len() != expected_len {
        bail!(
            "JIT output element count mismatch: expected {expected_len}, got {}",
            outputs.len()
        );
    }
    Ok(outputs)
}

/// Compiles the generated Rust or C99 code for `module` into a native binary, executes it with
/// synthetic inputs, verifies numerical equivalence against [`evaluate_function`], and measures
/// real hardware execution latency.
pub fn jit_execute_and_benchmark(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    warmup: usize,
    iterations: usize,
) -> Result<JitBenchmarkResult> {
    jit_execute_and_benchmark_with_options(
        module,
        target,
        config,
        &JitBenchmarkOptions {
            warmup,
            iterations,
            ..JitBenchmarkOptions::default()
        },
    )
}

/// Compiles the generated Rust or C99 code for `module` into a native binary using `options`
/// (target function, explicit or synthetic inputs, warmup/timed iterations, and `atol`/`rtol`),
/// verifies numerical equivalence via [`compare_output_tensors_with_tol`], and measures real
/// hardware execution latency.
pub fn jit_execute_and_benchmark_with_options(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
) -> Result<JitBenchmarkResult> {
    if !options.atol.is_finite() || options.atol < 0.0 {
        bail!(
            "Invalid absolute tolerance `atol`: {} (must be finite and >= 0)",
            options.atol
        );
    }
    if !options.rtol.is_finite() || options.rtol < 0.0 {
        bail!(
            "Invalid relative tolerance `rtol`: {} (must be finite and >= 0)",
            options.rtol
        );
    }

    let funcs = module.functions();
    let fn_op_id = match options.func {
        Some(id) => {
            if !funcs.contains(&id) {
                bail!("Target function OpId not found in module for JIT execution");
            }
            id
        }
        None => *funcs
            .first()
            .ok_or_else(|| anyhow!("Module contains no functions for JIT execution"))?,
    };
    let fn_op = &module.ops[fn_op_id];
    let fn_name = sanitize_ident(
        fn_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("forward"),
    );
    let region_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow!("Function `@{fn_name}` has no body region for JIT execution"))?;
    let block_id = *module.regions[region_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow!("Function `@{fn_name}` has no entry block for JIT execution"))?;
    let block = &module.blocks[block_id];

    let Some(ret_op_id) = block
        .ops
        .iter()
        .copied()
        .find(|&op_id| module.ops[op_id].is_op("func", "return"))
    else {
        bail!(
            "Function `@{fn_name}` has no `func.return` terminator; \
             native JIT benchmarking currently verifies single-output functions only"
        );
    };
    let ret_op = &module.ops[ret_op_id];
    if ret_op.operands.len() != 1 {
        bail!(
            "Native JIT benchmarking currently verifies single-output functions only, \
             but `@{fn_name}` returns {} value(s)",
            ret_op.operands.len()
        );
    }
    let ret_len = tensor_len(module, ret_op.operands[0]);

    let bench_inputs = match &options.inputs {
        Some(explicit) => {
            if explicit.len() != block.arguments.len() {
                bail!(
                    "Input tensor count mismatch for `@{fn_name}`: expected {}, got {}",
                    block.arguments.len(),
                    explicit.len()
                );
            }
            for (idx, (&arg_id, vals)) in block.arguments.iter().zip(explicit.iter()).enumerate() {
                let expected_elems = tensor_len(module, arg_id);
                if vals.len() != expected_elems {
                    bail!(
                        "Input[{idx}] element count mismatch for `@{fn_name}`: \
                         expected {expected_elems}, got {}",
                        vals.len()
                    );
                }
            }
            explicit.clone()
        }
        None => generate_synthetic_inputs(module, Some(fn_op_id))?,
    };
    let ref_outputs_all = evaluate_function(module, fn_op_id, &bench_inputs)?;

    let mut code = generate_code_with_config(module, target, config)?;
    let call_fn = if fn_name == "main" {
        code = code
            .replace("pub fn main(", "pub fn castforge_entry(")
            .replace("void main(", "void castforge_entry(");
        "castforge_entry".to_string()
    } else {
        fn_name
    };
    let iters = options.iterations.max(1);
    let warm = options.warmup.max(1);

    let tmp_dir = create_secure_temp_dir("castforge_jit")?;
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _tmp_guard = TempDirGuard(tmp_dir.clone());
    let bin_path = tmp_dir.join("kernel_bench");

    match target {
        CodegenTarget::Rust => {
            writeln!(code, "\npub fn main() {{")?;
            let mut call_args = Vec::new();
            for (idx, &arg_id) in block.arguments.iter().enumerate() {
                let len = tensor_len(module, arg_id);
                let vals = bench_inputs
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| vec![0.1; len]);
                let lit = vals
                    .iter()
                    .take(len)
                    .map(|v| format_rust_f32(*v))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(code, "    let arg_{idx}: [f32; {len}] = [{lit}];")?;
                call_args.push(format!("std::hint::black_box(&arg_{idx})"));
            }
            let call_expr = format!("{call_fn}({})", call_args.join(", "));
            writeln!(code, "    for _ in 0..{warm} {{")?;
            writeln!(code, "        std::hint::black_box({call_expr});")?;
            writeln!(code, "    }}")?;
            writeln!(code, "    let mut min_ns = f64::MAX;")?;
            writeln!(code, "    let mut total_ns = 0.0_f64;")?;
            writeln!(code, "    let mut last_out = [0.0_f32; {ret_len}];")?;
            writeln!(code, "    for _ in 0..{iters} {{")?;
            writeln!(code, "        let t0 = std::time::Instant::now();")?;
            writeln!(
                code,
                "        last_out = std::hint::black_box({call_expr});"
            )?;
            writeln!(
                code,
                "        let dt = t0.elapsed().as_secs_f64() * 1e9_f64;"
            )?;
            writeln!(code, "        if dt < min_ns {{ min_ns = dt; }}")?;
            writeln!(code, "        total_ns += dt;")?;
            writeln!(code, "    }}")?;
            writeln!(
                code,
                "    println!(\"LATENCY_NS:{{:.3}}:{{:.3}}\", total_ns / {iters}.0, min_ns);"
            )?;
            writeln!(code, "    print!(\"OUTPUTS:\");")?;
            writeln!(code, "    for (i, v) in last_out.iter().enumerate() {{")?;
            writeln!(code, "        if i > 0 {{ print!(\",\"); }}")?;
            writeln!(code, "        print!(\"{{:08x}}\", v.to_bits());")?;
            writeln!(code, "    }}")?;
            writeln!(code, "    println!();")?;
            writeln!(code, "}}")?;

            let src_path = tmp_dir.join("kernel_bench.rs");
            fs::write(&src_path, &code)?;
            let mut cmd = Command::new("rustc");
            cmd.arg("-C")
                .arg("opt-level=3")
                .arg("-C")
                .arg("target-cpu=native")
                .arg("-A")
                .arg("warnings")
                .arg(&src_path)
                .arg("-o")
                .arg(&bin_path);
            let status = run_command_with_timeout(&mut cmd, Duration::from_secs(30), "rustc JIT")?;
            if !status.status.success() {
                let stderr = String::from_utf8_lossy(&status.stderr);
                bail!("rustc JIT compilation failed: {stderr}");
            }
        }
        CodegenTarget::C => {
            let mut full_c = String::from(
                "#define _POSIX_C_SOURCE 199309L\n\
                 #include <stdint.h>\n\
                 #include <stdio.h>\n\
                 #include <string.h>\n\
                 #include <time.h>\n",
            );
            full_c.push_str(&code);
            writeln!(full_c, "\nint main(void) {{")?;
            let mut call_args = Vec::new();
            for (idx, &arg_id) in block.arguments.iter().enumerate() {
                let len = tensor_len(module, arg_id);
                let vals = bench_inputs
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| vec![0.1; len]);
                let lit = vals
                    .iter()
                    .take(len)
                    .map(|v| crate::codegen::format_c_f32(*v))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(full_c, "    float arg_{idx}[{len}] = {{{lit}}};")?;
                call_args.push(format!("arg_{idx}"));
            }
            writeln!(full_c, "    float out_buf[{ret_len}] = {{0}};")?;
            call_args.push("out_buf".to_string());
            let call_stmt = format!("{call_fn}({});", call_args.join(", "));
            writeln!(full_c, "    for (int w = 0; w < {warm}; ++w) {{")?;
            writeln!(full_c, "        {call_stmt}")?;
            writeln!(full_c, "    }}")?;
            writeln!(full_c, "    double min_ns = 1e18, total_ns = 0.0;")?;
            writeln!(full_c, "    for (int it = 0; it < {iters}; ++it) {{")?;
            writeln!(full_c, "        struct timespec t0, t1;")?;
            writeln!(full_c, "        clock_gettime(CLOCK_MONOTONIC, &t0);")?;
            writeln!(full_c, "        {call_stmt}")?;
            writeln!(full_c, "        clock_gettime(CLOCK_MONOTONIC, &t1);")?;
            writeln!(
                full_c,
                "        double dt = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + \
                 (double)(t1.tv_nsec - t0.tv_nsec);"
            )?;
            writeln!(full_c, "        if (dt < min_ns) min_ns = dt;")?;
            writeln!(full_c, "        total_ns += dt;")?;
            writeln!(full_c, "    }}")?;
            writeln!(
                full_c,
                "    printf(\"LATENCY_NS:%.3f:%.3f\\n\", total_ns / {iters}.0, min_ns);"
            )?;
            writeln!(full_c, "    printf(\"OUTPUTS:\");")?;
            writeln!(full_c, "    for (int i = 0; i < {ret_len}; ++i) {{")?;
            writeln!(full_c, "        if (i > 0) printf(\",\");")?;
            writeln!(full_c, "        uint32_t bits = 0;")?;
            writeln!(full_c, "        memcpy(&bits, &out_buf[i], sizeof(bits));")?;
            writeln!(full_c, "        printf(\"%08x\", (unsigned int)bits);")?;
            writeln!(full_c, "    }}")?;
            writeln!(full_c, "    printf(\"\\n\");")?;
            writeln!(full_c, "    return 0;")?;
            writeln!(full_c, "}}")?;

            let src_path = tmp_dir.join("kernel_bench.c");
            fs::write(&src_path, &full_c)?;
            let run_cc = |use_omp: bool| -> Result<std::process::Output> {
                let mut cmd = Command::new("cc");
                cmd.arg("-std=c99").arg("-O3").arg("-march=native");
                if use_omp {
                    cmd.arg("-fopenmp");
                }
                cmd.arg(&src_path).arg("-o").arg(&bin_path).arg("-lm");
                run_command_with_timeout(&mut cmd, Duration::from_secs(30), "cc JIT")
            };
            let mut status = run_cc(config.parallel)?;
            if !status.status.success() && config.parallel {
                status = run_cc(false)?;
            }
            if !status.status.success() {
                let stderr = String::from_utf8_lossy(&status.stderr);
                bail!("cc JIT compilation failed: {stderr}");
            }
        }
        CodegenTarget::Wgsl
        | CodegenTarget::Cuda
        | CodegenTarget::Msl
        | CodegenTarget::Hip
        | CodegenTarget::OpenCl => {
            bail!("Native CPU JIT execution supports Rust and C99 targets");
        }
    }

    let mut run_cmd = Command::new(&bin_path);
    let run_out =
        run_command_with_timeout(&mut run_cmd, Duration::from_secs(30), "compiled JIT binary")?;
    if !run_out.status.success() {
        bail!("Compiled JIT binary exited with non-zero status");
    }

    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let mut avg_latency_ns = 1.0_f64;
    let mut min_latency_ns = 1.0_f64;
    let mut parsed_outputs: Option<Vec<f32>> = None;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("LATENCY_NS:") {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() >= 2 {
                avg_latency_ns = parts[0].parse::<f64>().unwrap_or(1.0).max(0.1);
                min_latency_ns = parts[1].parse::<f64>().unwrap_or(1.0).max(0.1);
            }
        } else if let Some(rest) = line.strip_prefix("OUTPUTS:") {
            parsed_outputs = Some(parse_jit_outputs_hex(rest, ret_len)?);
        }
    }
    let outputs = parsed_outputs
        .ok_or_else(|| anyhow!("Compiled JIT binary stdout did not contain an `OUTPUTS:` line"))?;

    let report = compare_output_tensors_with_tol(
        &ref_outputs_all,
        std::slice::from_ref(&outputs),
        options.atol,
        options.rtol,
    )?;
    let failure_detail = if report.passed {
        None
    } else {
        Some(report.format_failure())
    };

    Ok(JitBenchmarkResult {
        target,
        config: *config,
        avg_latency_ns,
        min_latency_ns,
        iterations: iters,
        outputs,
        numerics_verified: report.passed,
        max_abs_diff: report.max_abs_diff,
        max_rel_diff: report.max_rel_diff,
        atol: report.atol,
        rtol: report.rtol,
        worst_mismatch: report.worst_mismatch,
        failure_detail,
    })
}

/// Runs Roofline analytical schedule search followed by hardware-in-the-loop native JIT
/// compilation and empirical timing of the top `top_k_empirically` candidate schedules.
///
/// Returns an error if every tested candidate fails JIT compilation or numerical verification.
/// To permit falling back to analytical estimates when all JIT candidates fail, use
/// [`autotune_module_jit_with_fallback`].
pub fn autotune_module_jit(
    module: &Module,
    roofline: &HardwareRoofline,
    top_k_empirically: usize,
) -> Result<AutotuneReport> {
    autotune_module_jit_with_fallback(module, roofline, top_k_empirically, false)
}

/// Runs Roofline analytical schedule search followed by hardware-in-the-loop native JIT
/// compilation and empirical timing of the top `top_k_empirically` candidate schedules,
/// with optional analytical fallback if all tested candidates fail.
pub fn autotune_module_jit_with_fallback(
    module: &Module,
    roofline: &HardwareRoofline,
    top_k_empirically: usize,
    allow_analytical_fallback: bool,
) -> Result<AutotuneReport> {
    autotune_module_jit_with_runner(
        module,
        roofline,
        top_k_empirically,
        allow_analytical_fallback,
        |cfg| jit_execute_and_benchmark(module, CodegenTarget::Rust, cfg, 3, 15),
    )
}

fn autotune_module_jit_with_runner<F>(
    module: &Module,
    roofline: &HardwareRoofline,
    top_k_empirically: usize,
    allow_analytical_fallback: bool,
    mut runner: F,
) -> Result<AutotuneReport>
where
    F: FnMut(&TargetConfig) -> Result<JitBenchmarkResult>,
{
    let mut report = autotune_module(module, roofline);
    let base_cost = analyze_module_cost_with_roofline(module, roofline);
    let flops = base_cost.total_flops.max(1) as f64;

    let base_ns = match runner(&TargetConfig::default()) {
        Ok(bench) if bench.numerics_verified => {
            let measured = bench.min_latency_ns.max(0.1);
            report.baseline_latency_ns = measured;
            measured
        }
        Ok(bench) if !allow_analytical_fallback => {
            bail!(
                "Baseline JIT {}: pass --allow-analytical-fallback to accept analytical estimates",
                bench.format_failure()
            );
        }
        Err(err) if !allow_analytical_fallback => return Err(err),
        Ok(_) | Err(_) => {
            // Keep analytical baseline latency when fallback is explicitly allowed.
            report.baseline_latency_ns.max(0.1)
        }
    };

    let k_count = top_k_empirically.max(1).min(report.candidates.len());
    let mut verified_count = 0usize;
    for cand in report.candidates.iter_mut().take(k_count) {
        match runner(&cand.config) {
            Ok(bench) if bench.numerics_verified => {
                let measured_ns = bench.min_latency_ns.max(0.1);
                cand.estimated_latency_ns = measured_ns;
                cand.effective_gflops = flops / measured_ns;
                cand.speedup_over_baseline = base_ns / measured_ns;
                cand.status = AutotuneCandidateStatus::JitVerified;
                verified_count += 1;
            }
            Ok(bench) => {
                cand.status = AutotuneCandidateStatus::JitNumericFailed {
                    reason: bench.format_failure(),
                };
            }
            Err(err) => {
                cand.status = AutotuneCandidateStatus::JitCompileFailed {
                    reason: err.to_string(),
                };
            }
        }
    }

    if k_count > 0 && verified_count == 0 && !allow_analytical_fallback {
        let mut details = String::new();
        for (idx, cand) in report.candidates.iter().take(k_count).enumerate() {
            let reason = cand.status.failure_reason().unwrap_or("unknown failure");
            let _ = write!(
                details,
                "\n  #{} [{}] {}: {}",
                idx + 1,
                cand.status.short_label(),
                cand.label,
                reason
            );
        }
        bail!(
            "All {k_count} JIT autotune candidates failed compilation or numerical verification \
             (pass --allow-analytical-fallback to accept analytical estimates):{details}"
        );
    }

    let mut ranked: Vec<AutotuneCandidate> = report.candidates.drain(..k_count).collect();
    ranked.sort_by(|a, b| {
        b.status
            .is_jit_verified()
            .cmp(&a.status.is_jit_verified())
            .then_with(|| {
                a.estimated_latency_ns
                    .partial_cmp(&b.estimated_latency_ns)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let mut tail = report.candidates;
    report.candidates = ranked;
    report.candidates.append(&mut tail);
    if let Some(first) = report.candidates.first().cloned() {
        report.best = first;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    const SAMPLE_MATMUL: &str = concat!(
        "module @m {\n",
        "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %c = stablehlo.dot_general %a, %b : ",
        "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    func.return %c : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );

    fn fake_bench(
        cfg: &TargetConfig,
        min_latency_ns: f64,
        numerics_verified: bool,
        max_abs_diff: f32,
    ) -> JitBenchmarkResult {
        JitBenchmarkResult {
            target: CodegenTarget::Rust,
            config: *cfg,
            avg_latency_ns: min_latency_ns + 1.0,
            min_latency_ns,
            iterations: 5,
            outputs: vec![0.0; 16],
            numerics_verified,
            max_abs_diff,
            max_rel_diff: 0.0,
            atol: 1e-3,
            rtol: 0.0,
            worst_mismatch: None,
            failure_detail: None,
        }
    }

    #[test]
    fn test_autotune_jit_records_failures_and_ranks_verified_first() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let mut call_idx = 0usize;

        let report = autotune_module_jit_with_runner(&module, &roofline, 3, false, |cfg| {
            let idx = call_idx;
            call_idx += 1;
            match idx {
                0 => Ok(fake_bench(cfg, 100.0, true, 0.0)), // baseline
                1 => Err(anyhow!("rustc failed on candidate 1")),
                2 => Ok(fake_bench(cfg, 20.0, false, 2.5e-2)),
                _ => Ok(fake_bench(cfg, 25.0, true, 1e-6)),
            }
        })
        .expect("at least one candidate verified");

        assert_eq!(report.best.status, AutotuneCandidateStatus::JitVerified);
        assert_eq!(
            report.candidates[0].status,
            AutotuneCandidateStatus::JitVerified
        );
        assert!(matches!(
            report.candidates[1].status,
            AutotuneCandidateStatus::JitCompileFailed { .. }
                | AutotuneCandidateStatus::JitNumericFailed { .. }
        ));
        assert!(matches!(
            report.candidates[2].status,
            AutotuneCandidateStatus::JitCompileFailed { .. }
                | AutotuneCandidateStatus::JitNumericFailed { .. }
        ));
        let compile_failed = report
            .candidates
            .iter()
            .find(|c| matches!(c.status, AutotuneCandidateStatus::JitCompileFailed { .. }))
            .expect("compile failure recorded");
        assert!(
            compile_failed
                .status
                .failure_reason()
                .expect("reason")
                .contains("rustc failed on candidate 1")
        );
        let numeric_failed = report
            .candidates
            .iter()
            .find(|c| matches!(c.status, AutotuneCandidateStatus::JitNumericFailed { .. }))
            .expect("numeric failure recorded");
        assert!(
            numeric_failed
                .status
                .failure_reason()
                .expect("reason")
                .contains("2.500000e-2")
        );
        assert_eq!(
            report.candidates[3].status,
            AutotuneCandidateStatus::Analytical
        );
    }

    #[test]
    fn test_autotune_jit_errors_when_all_top_k_fail_unless_fallback_enabled() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();

        let mut call_idx = 0usize;
        let err = autotune_module_jit_with_runner(&module, &roofline, 2, false, |cfg| {
            let idx = call_idx;
            call_idx += 1;
            match idx {
                0 => Ok(fake_bench(cfg, 100.0, true, 0.0)),
                1 => Err(anyhow!("compile failure")),
                _ => Ok(fake_bench(cfg, 10.0, false, f32::INFINITY)),
            }
        })
        .expect_err("all failed must return error");
        let msg = err.to_string();
        assert!(
            msg.contains("All 2 JIT autotune candidates failed"),
            "{msg}"
        );
        assert!(msg.contains("compile failure"), "{msg}");
        assert!(msg.contains("num-err"), "{msg}");

        let mut fb_idx = 0usize;
        let fb_report = autotune_module_jit_with_runner(&module, &roofline, 2, true, |cfg| {
            let idx = fb_idx;
            fb_idx += 1;
            match idx {
                0 => Ok(fake_bench(cfg, 100.0, true, 0.0)),
                1 => Err(anyhow!("compile failure")),
                _ => Ok(fake_bench(cfg, 10.0, false, 0.5)),
            }
        })
        .expect("fallback should succeed");
        assert!(matches!(
            fb_report.candidates[0].status,
            AutotuneCandidateStatus::JitCompileFailed { .. }
                | AutotuneCandidateStatus::JitNumericFailed { .. }
        ));
    }

    #[test]
    fn test_autotune_candidate_legacy_json_defaults_status_to_analytical() {
        let legacy_json = serde_json::json!({
            "label": "ord=MNK L1=0 L2=0 reg=2x4 uf=1 sk=1 vec=1 par=0",
            "config": TargetConfig::default(),
            "effective_memory_bytes": 128,
            "effective_gflops": 10.0,
            "estimated_latency_ns": 1.0,
            "speedup_over_baseline": 2.0
        });
        let cand: AutotuneCandidate =
            serde_json::from_value(legacy_json).expect("deserialize legacy candidate");
        assert_eq!(cand.status, AutotuneCandidateStatus::Analytical);
    }

    #[test]
    fn test_summary_table_flags_status_and_divider_alignment() {
        let cfg = TargetConfig {
            loop_order: GemmLoopOrder::Mkn,
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            l2_tile_size: 64,
            reg_tile_m: 2,
            reg_tile_n: 4,
            unroll_factor: 4,
            prefetch_distance: 4,
            split_k: 2,
            parallel: true,
            collapse_loops: true,
            vectorize: true,
            double_buffer: true,
            ..TargetConfig::default()
        };

        let cand = AutotuneCandidate {
            label: "ord=MKN L1=16 L2=64 reg=2x4 uf=4 sk=2 vec=1 par=1".to_string(),
            config: cfg,
            effective_memory_bytes: 256,
            effective_gflops: 120.0,
            estimated_latency_ns: 4.5,
            speedup_over_baseline: 3.2,
            status: AutotuneCandidateStatus::JitVerified,
        };
        let flags = cand.cli_flags();
        for expected in [
            "--loop-order mkn",
            "--tile-size 16",
            "--l2-tile-size 64",
            "--reg-tile 2x4",
            "--unroll 4",
            "--prefetch 4",
            "--split-k 2",
            "--parallel",
            "--collapse-loops",
            "--vectorize",
            "--double-buffer",
        ] {
            assert!(
                flags.contains(expected),
                "missing `{expected}` in `{flags}`"
            );
        }

        let report = AutotuneReport {
            roofline: HardwareRoofline::default(),
            baseline_latency_ns: 14.4,
            best: cand.clone(),
            candidates: vec![cand],
            total_evaluated: 1,
        };
        let table = report.summary_table(5);
        let lines: Vec<&str> = table.lines().collect();
        let header_line = lines[3];
        let divider_line = lines[4];
        assert_eq!(header_line.len(), divider_line.len());
        assert!(divider_line.chars().all(|c| c == '-'));
        assert!(lines[2].contains("--loop-order mkn"));
        assert!(lines[2].contains("--reg-tile 2x4"));
        assert!(lines[5].contains("jit-ok"));
    }

    #[test]
    fn test_parse_jit_outputs_hex_roundtrip_and_errors() {
        let samples = [
            0.0_f32,
            -0.0_f32,
            1.25_f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x0000_0001), // subnormal
        ];
        let encoded = samples
            .iter()
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect::<Vec<_>>()
            .join(",");
        let parsed = parse_jit_outputs_hex(&encoded, samples.len()).expect("roundtrip hex");
        assert_eq!(parsed.len(), samples.len());
        for (expected, actual) in samples.iter().zip(parsed.iter()) {
            assert_eq!(expected.to_bits(), actual.to_bits());
        }

        let err_malformed = parse_jit_outputs_hex("3f800000,not_hex!", 2)
            .expect_err("malformed hex token must fail");
        assert!(
            err_malformed
                .to_string()
                .contains("Malformed JIT output hex token at index 1"),
            "{err_malformed}"
        );

        let err_empty_tok =
            parse_jit_outputs_hex("3f800000,,3f800000", 3).expect_err("empty token must fail");
        assert!(
            err_empty_tok
                .to_string()
                .contains("Malformed JIT output hex token at index 1"),
            "{err_empty_tok}"
        );

        let err_count =
            parse_jit_outputs_hex("3f800000,40000000", 3).expect_err("count mismatch must fail");
        assert!(
            err_count.to_string().contains("expected 3, got 2"),
            "{err_count}"
        );
    }

    #[test]
    fn test_jit_divide_by_zero_matches_interpreter_rust_and_c() {
        let mlir = r#"
module @div_zero {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %out = stablehlo.divide %a, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse divide module");
        let cfg = TargetConfig::default();

        // Pure +/-inf case: interpreter and native JIT both produce +inf and -inf and pass.
        let inf_inputs = vec![vec![1.0, -1.0, 6.0, -8.0], vec![0.0, 0.0, 2.0, 4.0]];
        let inf_opts = JitBenchmarkOptions {
            inputs: Some(inf_inputs.clone()),
            warmup: 1,
            iterations: 2,
            atol: 0.0,
            rtol: 0.0,
            ..JitBenchmarkOptions::default()
        };
        let ref_inf = crate::codegen::evaluate_module(&module, &inf_inputs).expect("ref inf");
        for tgt in [CodegenTarget::Rust, CodegenTarget::C] {
            let bench = jit_execute_and_benchmark_with_options(&module, tgt, &cfg, &inf_opts)
                .expect("jit inf bench");
            assert!(
                bench.numerics_verified,
                "{tgt:?}: {:?}",
                bench.failure_detail
            );
            assert_eq!(bench.outputs.len(), ref_inf[0].len());
            for (r, j) in ref_inf[0].iter().zip(bench.outputs.iter()) {
                assert_eq!(r.to_bits(), j.to_bits(), "{tgt:?}");
            }
        }

        // NaN case (0.0 / 0.0): interpreter and native JIT both produce NaN.
        let nan_inputs = vec![vec![1.0, -1.0, 0.0, 6.0], vec![0.0, 0.0, 0.0, 2.0]];
        let nan_opts = JitBenchmarkOptions {
            inputs: Some(nan_inputs.clone()),
            warmup: 1,
            iterations: 2,
            ..JitBenchmarkOptions::default()
        };
        let ref_nan = crate::codegen::evaluate_module(&module, &nan_inputs).expect("ref nan");
        assert!(ref_nan[0][2].is_nan());
        for tgt in [CodegenTarget::Rust, CodegenTarget::C] {
            let bench = jit_execute_and_benchmark_with_options(&module, tgt, &cfg, &nan_opts)
                .expect("jit nan bench");
            assert!(bench.outputs[0].is_infinite() && bench.outputs[0].is_sign_positive());
            assert!(bench.outputs[1].is_infinite() && bench.outputs[1].is_sign_negative());
            assert!(bench.outputs[2].is_nan(), "{tgt:?} expected NaN");
            assert_eq!(bench.outputs[3], 3.0);
            assert!(!bench.numerics_verified);
            let detail = bench.worst_mismatch.expect("nan mismatch detail");
            assert_eq!(detail.output_index, 0);
            assert_eq!(detail.element_index, 2);
            assert_eq!(
                detail.non_finite_kind,
                Some(crate::codegen::NonFiniteKind::Nan)
            );
        }
    }

    #[test]
    fn test_jit_rejects_multi_output_and_zero_output_functions() {
        let multi_mlir = r#"
module @multi_out {
  func.func @forward(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
    %a = stablehlo.negate %x : tensor<2xf32>
    %b = stablehlo.abs %x : tensor<2xf32>
    func.return %a, %b : tensor<2xf32>, tensor<2xf32>
  }
}
"#;
        let multi_mod = parse_mlir(multi_mlir).expect("parse multi output");
        let err = jit_execute_and_benchmark_with_options(
            &multi_mod,
            CodegenTarget::Rust,
            &TargetConfig::default(),
            &JitBenchmarkOptions::default(),
        )
        .expect_err("multi-output must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("single-output functions only"), "{msg}");
        assert!(msg.contains("returns 2 value(s)"), "{msg}");

        let zero_mlir = r#"
module @zero_out {
  func.func @forward(%x: tensor<2xf32>) {
    func.return
  }
}
"#;
        let zero_mod = parse_mlir(zero_mlir).expect("parse zero output");
        let err_zero = jit_execute_and_benchmark_with_options(
            &zero_mod,
            CodegenTarget::Rust,
            &TargetConfig::default(),
            &JitBenchmarkOptions::default(),
        )
        .expect_err("zero-output must be rejected");
        assert!(
            err_zero.to_string().contains("returns 0 value(s)"),
            "{err_zero}"
        );
    }

    #[test]
    fn test_jit_options_custom_func_inputs_and_tolerances() {
        let mlir = r#"
module @two_funcs {
  func.func @first(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.negate %x : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
  func.func @second(%x: tensor<2xf32>, %y: tensor<2xf32>) -> tensor<2xf32> {
    %z = stablehlo.add %x, %y : tensor<2xf32>
    func.return %z : tensor<2xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse two funcs");
        let second_fn = module.functions()[1];
        let opts = JitBenchmarkOptions {
            func: Some(second_fn),
            inputs: Some(vec![vec![1.5, -2.5], vec![3.0, 4.5]]),
            warmup: 1,
            iterations: 2,
            atol: 1e-6,
            rtol: 1e-5,
        };
        let bench = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Rust,
            &TargetConfig::default(),
            &opts,
        )
        .expect("benchmark second func");
        assert!(bench.numerics_verified);
        assert_eq!(bench.outputs, vec![4.5, 2.0]);
        assert_eq!(bench.atol, 1e-6);
        assert_eq!(bench.rtol, 1e-5);
    }
}
