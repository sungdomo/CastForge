//! Roofline-guided polyhedral & loop schedule auto-tuner (`autotune_module`).
//!
//! Searches over candidate [`TargetConfig`] schedules (loop order `MNK`/`MKN`/`NKM`, L1/L2 cache
//! tile sizes, `(mr x nr)` Unroll-and-Jam register micro-kernels, inner-loop unroll factors,
//! Split-K reduction factors, SIMD vectorization, OpenMP parallelism, and software prefetching)
//! and scores each candidate against a [`HardwareRoofline`] and the module's tensor shapes.

use crate::codegen::config::ArchProfileSpec;
use crate::codegen::cost_model::{
    GemmLoopOrder, HardwareRoofline, SimdIsa, TargetConfig, analyze_module_cost_with_roofline,
};
use crate::codegen::{
    CodegenTarget, NumericMismatchDetail, compare_output_tensors_with_tol,
    compute_module_structural_hash, create_secure_temp_dir, evaluate_function,
    generate_code_with_config, generate_synthetic_inputs, run_command_with_timeout, sanitize_ident,
    tensor_len,
};
use crate::ir::{Dim, Module, OpId};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
        if cfg.simd_isa != SimdIsa::Scalar {
            flags.push(format!("--simd-isa {}", cfg.simd_isa.as_str()));
        }
        if cfg.wgsl_workgroup_size != 64 {
            flags.push(format!("--workgroup-size {}", cfg.wgsl_workgroup_size));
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

/// Configurable loop-schedule search space for [`autotune_module_with_search_space`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutotuneSearchSpace {
    /// GEMM loop permutation orders to evaluate.
    pub loop_orders: Vec<GemmLoopOrder>,
    /// L1 cache tile sizes (`0` disables L1 cache tiling).
    pub l1_tiles: Vec<usize>,
    /// L2 cache tile sizes (`0` disables hierarchical L2->L1 cache tiling).
    pub l2_tiles: Vec<usize>,
    /// Register micro-kernel `(mr, nr)` pairs (`(0, 0)` disables register tiling).
    pub reg_tiles: Vec<(usize, usize)>,
    /// Inner-loop K-unroll factors (`1` disables unrolling).
    pub unroll_factors: Vec<usize>,
    /// Split-K reduction partitioning factors (`1` disables Split-K).
    pub split_k_values: Vec<usize>,
    /// Hardware SIMD ISA propagated to evaluated candidate schedules.
    pub simd_isa: SimdIsa,
    /// Target SIMD vector width in `f32` lanes propagated to evaluated candidate schedules.
    pub simd_width: usize,
    /// Maximum number of top-ranked candidates retained in [`AutotuneReport::candidates`].
    pub max_candidates: usize,
}

impl Default for AutotuneSearchSpace {
    fn default() -> Self {
        Self {
            loop_orders: vec![GemmLoopOrder::Mnk, GemmLoopOrder::Mkn, GemmLoopOrder::Nkm],
            l1_tiles: vec![0, 8, 16, 32],
            l2_tiles: vec![0, 64],
            reg_tiles: vec![(0, 0), (2, 2), (2, 4), (4, 4)],
            unroll_factors: vec![1, 2, 4],
            split_k_values: vec![1, 2, 4],
            simd_isa: SimdIsa::Scalar,
            simd_width: 8,
            max_candidates: 15,
        }
    }
}

fn is_valid_schedule_combo(
    order: GemmLoopOrder,
    l1: usize,
    l2: usize,
    mr: usize,
    uf: usize,
    sk: usize,
) -> bool {
    if l2 > 0 && l1 == 0 {
        return false;
    }
    // Register tiling is mutually exclusive with cache tiling and non-MNK orders.
    if mr > 0 && (l1 > 0 || l2 > 0 || order != GemmLoopOrder::Mnk) {
        return false;
    }
    // Cache tiling uses its own tiled MNK schedule.
    if l1 > 0 && order != GemmLoopOrder::Mnk {
        return false;
    }
    // K-unrolling only applies to non-tiled, non-register-tiled MNK.
    if uf > 1 && (mr > 0 || l1 > 0 || order != GemmLoopOrder::Mnk) {
        return false;
    }
    // Split-K is mutually exclusive with register/cache tiling & unrolling.
    if sk > 1 && (mr > 0 || l1 > 0 || l2 > 0 || uf > 1 || order != GemmLoopOrder::Mnk) {
        return false;
    }
    true
}

impl AutotuneSearchSpace {
    /// Builds a default search space with `simd_isa` and `simd_width` populated from an
    /// architecture profile entry in `config/targets.toml`.
    pub fn from_arch_profile(profile: &ArchProfileSpec) -> Self {
        Self {
            simd_isa: SimdIsa::parse(&profile.simd_isa),
            simd_width: profile.simd_lanes.max(1),
            ..Self::default()
        }
    }

    /// Validates that all search-space lists are non-empty and all bounds are valid.
    pub fn validate(&self) -> Result<()> {
        if self.loop_orders.is_empty() {
            bail!("Invalid autotune search space: loop_orders must not be empty");
        }
        if self.l1_tiles.is_empty() {
            bail!("Invalid autotune search space: l1_tiles must not be empty");
        }
        if self.l2_tiles.is_empty() {
            bail!("Invalid autotune search space: l2_tiles must not be empty");
        }
        if self.reg_tiles.is_empty() {
            bail!("Invalid autotune search space: reg_tiles must not be empty");
        }
        if self.unroll_factors.is_empty() {
            bail!("Invalid autotune search space: unroll_factors must not be empty");
        }
        if let Some(&bad) = self.unroll_factors.iter().find(|&&uf| uf == 0) {
            bail!("Invalid autotune unroll factor `{bad}`: must be >= 1");
        }
        if self.split_k_values.is_empty() {
            bail!("Invalid autotune search space: split_k_values must not be empty");
        }
        if let Some(&bad) = self.split_k_values.iter().find(|&&sk| sk == 0) {
            bail!("Invalid autotune split-K value `{bad}`: must be >= 1");
        }
        if self.simd_width == 0 {
            bail!("Invalid autotune simd_width `0`: must be >= 1");
        }
        if self.max_candidates == 0 {
            bail!("Invalid autotune max_candidates `0`: must be >= 1");
        }
        let has_valid = self.loop_orders.iter().any(|&order| {
            self.l1_tiles.iter().any(|&l1| {
                self.l2_tiles.iter().any(|&l2| {
                    self.reg_tiles.iter().any(|&(mr, _)| {
                        self.unroll_factors.iter().any(|&uf| {
                            self.split_k_values
                                .iter()
                                .any(|&sk| is_valid_schedule_combo(order, l1, l2, mr, uf, sk))
                        })
                    })
                })
            })
        });
        if !has_valid {
            bail!(
                "Invalid autotune search space: no valid schedule combination satisfies \
                 mutual-exclusion constraints"
            );
        }
        Ok(())
    }
}

/// Searches the polyhedral/HPC loop schedule space for `module` under `roofline` and returns
/// the ranked [`AutotuneReport`].
pub fn autotune_module(module: &Module, roofline: &HardwareRoofline) -> AutotuneReport {
    autotune_module_with_search_space(module, roofline, &AutotuneSearchSpace::default())
}

/// Searches a custom [`AutotuneSearchSpace`] for `module` under `roofline` and returns
/// the ranked [`AutotuneReport`].
pub fn autotune_module_with_search_space(
    module: &Module,
    roofline: &HardwareRoofline,
    search_space: &AutotuneSearchSpace,
) -> AutotuneReport {
    let base_cost = analyze_module_cost_with_roofline(module, roofline);
    let (max_m, max_n, max_k) = dominant_gemm_dims(module);

    let baseline_cfg = TargetConfig::default();
    let baseline_cand = score_candidate(
        &baseline_cfg,
        base_cost.total_flops,
        base_cost.total_memory_traffic_bytes,
        (max_m, max_n, max_k),
        roofline,
        None,
    );
    let baseline_ns = baseline_cand.estimated_latency_ns.max(1e-6);

    let mut candidates = Vec::new();
    let simd_width = search_space.simd_width.max(1);

    for &order in &search_space.loop_orders {
        for &l1 in &search_space.l1_tiles {
            for &l2 in &search_space.l2_tiles {
                for &(mr, nr) in &search_space.reg_tiles {
                    for &uf in &search_space.unroll_factors {
                        for &sk in &search_space.split_k_values {
                            if !is_valid_schedule_combo(order, l1, l2, mr, uf, sk) {
                                continue;
                            }
                            for &vec_en in &[false, true] {
                                for &par_en in &[false, true] {
                                    let pf = if l1 >= 16 || mr >= 2 { 4 } else { 0 };
                                    let cfg = TargetConfig {
                                        tile_m: l1,
                                        tile_n: l1,
                                        tile_k: l1,
                                        simd_width,
                                        wgsl_workgroup_size: 64,
                                        loop_order: order,
                                        unroll_factor: uf,
                                        vectorize: vec_en,
                                        reg_tile_m: mr,
                                        reg_tile_n: nr,
                                        collapse_loops: par_en,
                                        parallel: par_en,
                                        intra_op_num_threads: None,
                                        l2_tile_size: l2,
                                        prefetch_distance: pf,
                                        split_k: sk,
                                        loop_skew: false,
                                        double_buffer: l1 >= 16,
                                        simd_isa: search_space.simd_isa,
                                        profile_ops: false,
                                        ..TargetConfig::default()
                                    };
                                    let cand = score_candidate(
                                        &cfg,
                                        base_cost.total_flops,
                                        base_cost.total_memory_traffic_bytes,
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
    candidates.truncate(search_space.max_candidates);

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
    total_flops: u64,
    base_bytes: u64,
    (m, n, k): (usize, usize, usize),
    roofline: &HardwareRoofline,
    baseline_ns: Option<f64>,
) -> AutotuneCandidate {
    let flops = total_flops.max(1) as f64;
    let raw_bytes = base_bytes.max(1) as f64;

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
        if config.simd_isa != SimdIsa::Scalar {
            op.attributes.insert(
                "simd_isa".to_string(),
                Attribute::String(config.simd_isa.as_str().to_string()),
            );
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

/// Current schema version for JSONL [`TuningRecord`] entries.
///
/// Version 2 reflects direct binary structural hashing of IR types and attributes in
/// [`compute_module_structural_hash`], which produces different 64-bit `workload_hash` values than
/// version 1 (stringified type/attribute hashing).
pub const TUNING_RECORD_SCHEMA_VERSION: u32 = 2;

const SCHEDULE_ATTR_KEYS: &[&str] = &[
    "loop_tile_m",
    "loop_tile_n",
    "loop_tile_k",
    "loop_l2_tile",
    "loop_reg_m",
    "loop_reg_n",
    "loop_order",
    "loop_collapse",
    "loop_skew",
    "loop_unroll",
    "loop_prefetch",
    "loop_split_k",
    "loop_double_buffer",
    "simd_vectorize",
    "simd_width",
    "simd_isa",
    "loop_parallel",
];

/// Computes a deterministic 16-character lowercase hex workload hash for `module`, ignoring any
/// schedule attributes stamped by [`apply_schedule_to_module`] so clean and schedule-stamped IR
/// produce identical database keys.
pub fn compute_workload_hash(module: &Module) -> String {
    let has_schedule_attrs = module.live_ops().into_iter().any(|op_id| {
        let attrs = &module.ops[op_id].attributes;
        SCHEDULE_ATTR_KEYS.iter().any(|k| attrs.contains_key(*k))
    });
    let hash = if has_schedule_attrs {
        let mut clean = module.clone();
        for op_id in clean.live_ops() {
            let attrs = &mut clean.ops[op_id].attributes;
            for key in SCHEDULE_ATTR_KEYS {
                attrs.shift_remove(*key);
            }
        }
        compute_module_structural_hash(&clean)
    } else {
        compute_module_structural_hash(module)
    };
    format!("{hash:016x}")
}

fn current_unix_timestamp_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A single persistent tuning measurement serialized as one JSON object per line (JSONL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuningRecord {
    /// Schema version for forward/backward compatibility (v2 uses direct binary structural
    /// hashing and is not hash-compatible with v1 stringified hashes).
    pub schema_version: u32,
    /// Deterministic structural hash of the module (from [`compute_module_structural_hash`],
    /// computed via direct binary field hashing in schema v2).
    pub workload_hash: String,
    /// Codegen target measured (`Rust`, `C`, etc.).
    pub target: CodegenTarget,
    /// Hardware Roofline parameters used during tuning.
    pub roofline: HardwareRoofline,
    /// Evaluated loop/hardware schedule configuration.
    pub config: TargetConfig,
    /// Minimum measured execution latency in nanoseconds (`None` if JIT execution failed).
    pub min_latency_ns: Option<f64>,
    /// Average measured execution latency in nanoseconds (`None` if JIT execution failed).
    pub avg_latency_ns: Option<f64>,
    /// Verification and measurement provenance for this record.
    pub status: AutotuneCandidateStatus,
    /// Unix timestamp in seconds when this record was written.
    pub recorded_at_unix_s: u64,
}

/// Append-only JSONL tuning record database for resumable empirical JIT autotuning and
/// decoupled schedule reuse across CastForge CLI workflows.
#[derive(Debug, Clone, Default)]
pub struct TuningDatabase {
    records: Vec<TuningRecord>,
}

impl TuningDatabase {
    /// Creates an empty in-memory [`TuningDatabase`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns all records currently loaded in this database.
    pub fn records(&self) -> &[TuningRecord] {
        &self.records
    }

    /// Parses a JSONL string into a [`TuningDatabase`], rejecting malformed lines or unsupported
    /// schema versions with a 1-based line-numbered error message.
    pub fn parse_jsonl(input: &str, source_name: &str) -> Result<Self> {
        let mut records = Vec::new();
        for (idx, raw_line) in input.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let line_no = idx + 1;
            let record: TuningRecord = serde_json::from_str(trimmed).map_err(|err| {
                anyhow!("Malformed tuning record in {source_name} at line {line_no}: {err}")
            })?;
            if record.schema_version != TUNING_RECORD_SCHEMA_VERSION {
                bail!(
                    "Unsupported tuning record schema_version {} in {source_name} at line \
                     {line_no} (expected {TUNING_RECORD_SCHEMA_VERSION})",
                    record.schema_version
                );
            }
            records.push(record);
        }
        Ok(Self { records })
    }

    /// Loads an existing JSONL tuning database from `path`, returning an error if the file
    /// cannot be read or contains any malformed line.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("Failed to read tuning database {}", path.display()))?;
        Self::parse_jsonl(&content, &path.display().to_string())
    }

    /// Loads a JSONL tuning database from `path`, or returns an empty database if the file does
    /// not yet exist.
    pub fn load_or_create_empty(path: &Path) -> Result<Self> {
        match fs::read_to_string(path) {
            Ok(content) => Self::parse_jsonl(&content, &path.display().to_string()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(err) => Err(err)
                .with_context(|| format!("Failed to read tuning database {}", path.display())),
        }
    }

    /// Appends a single [`TuningRecord`] as one JSONL line to `path` and flushes immediately so
    /// interrupted tuning runs preserve all completed measurements.
    pub fn append_record_to_path(path: &Path, record: &TuningRecord) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Failed to create parent directory {} for tuning database",
                    parent.display()
                )
            })?;
        }
        let line = serde_json::to_string(record)
            .context("Failed to serialize TuningRecord to JSONL line")?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("Failed to open tuning database {}", path.display()))?;
        writeln!(file, "{line}")
            .with_context(|| format!("Failed to write tuning record to {}", path.display()))?;
        file.flush()
            .with_context(|| format!("Failed to flush tuning database {}", path.display()))?;
        Ok(())
    }

    /// Pushes a record into the in-memory database.
    pub fn push(&mut self, record: TuningRecord) {
        self.records.push(record);
    }

    /// Finds the most recently recorded entry matching
    /// `(workload_hash, target, roofline, config)`.
    pub fn find_cached(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
        roofline: &HardwareRoofline,
        config: &TargetConfig,
    ) -> Option<&TuningRecord> {
        self.records.iter().rev().find(|r| {
            r.workload_hash == workload_hash
                && r.target == target
                && r.roofline.matches(roofline)
                && r.config == *config
        })
    }

    /// Returns the `JitVerified` record with the lowest finite `min_latency_ns` matching
    /// `(workload_hash, target, roofline)`.
    pub fn best_verified_record(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
        roofline: &HardwareRoofline,
    ) -> Option<&TuningRecord> {
        self.records
            .iter()
            .filter(|r| {
                r.workload_hash == workload_hash
                    && r.target == target
                    && r.roofline.matches(roofline)
                    && r.status.is_jit_verified()
                    && r.min_latency_ns.is_some_and(f64::is_finite)
            })
            .min_by(|a, b| {
                let la = a.min_latency_ns.unwrap_or(f64::INFINITY);
                let lb = b.min_latency_ns.unwrap_or(f64::INFINITY);
                la.total_cmp(&lb)
            })
    }

    /// Returns the [`TargetConfig`] of the fastest `JitVerified` record matching
    /// `(workload_hash, target, roofline)`.
    pub fn best_verified_config(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
        roofline: &HardwareRoofline,
    ) -> Option<TargetConfig> {
        self.best_verified_record(workload_hash, target, roofline)
            .map(|r| r.config)
    }

    /// Looks up the fastest `JitVerified` [`TargetConfig`] for `module`, `target`, and `roofline`,
    /// returning a descriptive error naming the missing workload hash, target, and roofline on a
    /// cache miss.
    pub fn lookup_best_verified_for_module(
        &self,
        module: &Module,
        target: CodegenTarget,
        roofline: &HardwareRoofline,
    ) -> Result<TargetConfig> {
        let workload_hash = compute_workload_hash(module);
        self.best_verified_config(&workload_hash, target, roofline)
            .ok_or_else(|| {
                anyhow!(
                    "No JitVerified tuning record found for workload_hash={workload_hash}, \
                     target={}, roofline=({:.1} GFLOP/s, {:.1} GB/s)",
                    target.as_str(),
                    roofline.peak_gflops,
                    roofline.peak_bandwidth_gbps,
                )
            })
    }
}

/// Pipeable Auto-Tuning Schedule Translator (`Ir(Module) -> Ir(Module)`).
///
/// Evaluates the Roofline-guided polyhedral schedule search space (`autotune_module`)—or loads
/// the best `JitVerified` schedule from [`Self::tuning_records`] when configured—and stamps the
/// winning [`TargetConfig`] attributes directly onto the IR so downstream `codegen-*` translators
/// automatically emit the optimal schedule.
#[derive(Default)]
pub struct AutotuneScheduleTranslator {
    /// Target hardware Roofline model used for analytical schedule scoring.
    pub roofline: HardwareRoofline,
    /// Optional JSONL tuning database path to load a saved verified schedule from.
    pub tuning_records: Option<PathBuf>,
    /// Target codegen backend used when looking up records in [`Self::tuning_records`].
    pub target: Option<CodegenTarget>,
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

    fn translate(&mut self, input: crate::ir::Payload) -> Result<crate::ir::Payload> {
        let mut module = input.into_ir()?;
        let config = if let Some(ref records_path) = self.tuning_records {
            let db = TuningDatabase::load_from_path(records_path)?;
            let target = self.target.ok_or_else(|| {
                anyhow!(
                    "autotune-schedule with tuning_records={} requires a target \
                     (set target=<target> or pipe into a downstream codegen-* stage)",
                    records_path.display()
                )
            })?;
            db.lookup_best_verified_for_module(&module, target, &self.roofline)?
        } else {
            let report = autotune_module(&module, &self.roofline);
            report.best.config
        };
        apply_schedule_to_module(&mut module, &config);
        Ok(crate::ir::Payload::from_ir(module))
    }
}

/// Maximum allowed `--min-time` duration in seconds for a single repetition.
const MAX_BENCH_MIN_TIME_SECS: f64 = 3600.0;
/// Maximum allowed aggregate `--min-time * repetitions` duration in seconds.
const MAX_BENCH_TOTAL_SECS: f64 = 86_400.0;

/// Configuration options for [`jit_execute_and_benchmark_with_options`].
#[derive(Debug, Clone)]
pub struct JitBenchmarkOptions {
    /// Target `func.func` operation to benchmark (defaults to the first function in the module).
    pub func: Option<OpId>,
    /// Optional explicit input tensors overriding deterministic synthetic inputs.
    pub inputs: Option<Vec<Vec<f32>>>,
    /// Number of warmup iterations executed before each timed repetition.
    pub warmup: usize,
    /// Minimum (or fixed, when `min_time_secs` is `None`) timed iterations per repetition.
    pub iterations: usize,
    /// Optional minimum wall-clock duration in seconds per timed repetition.
    pub min_time_secs: Option<f64>,
    /// Number of independent benchmark repetitions (must be >= 1).
    pub repetitions: usize,
    /// Skip reference IR interpreter evaluation and numerical verification.
    pub skip_verify: bool,
    /// Absolute tolerance used when verifying JIT outputs against the reference interpreter.
    pub atol: f32,
    /// Relative tolerance used when verifying JIT outputs against the reference interpreter.
    pub rtol: f32,
    /// Optional persistent disk cache directory (falls back to `CASTFORGE_CACHE_DIR`).
    pub cache_dir: Option<PathBuf>,
    /// Disable persistent disk caching for this run (ignores `cache_dir` and
    /// `CASTFORGE_CACHE_DIR`).
    pub no_cache: bool,
    /// Device selection and CPU-fallback policy when benchmarking the `wgsl` target.
    pub wgpu_device: crate::codegen::WgpuDeviceOptions,
}

impl Default for JitBenchmarkOptions {
    fn default() -> Self {
        Self {
            func: None,
            inputs: None,
            warmup: 3,
            iterations: 20,
            min_time_secs: None,
            repetitions: 1,
            skip_verify: false,
            atol: 1e-3,
            rtol: 0.0,
            cache_dir: None,
            no_cache: false,
            wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
        }
    }
}

/// Timing statistics for a single independent benchmark repetition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JitRepetitionResult {
    /// Zero-based repetition index.
    pub repetition: usize,
    /// Number of timed iterations executed in this repetition.
    pub iterations: usize,
    /// Minimum iteration latency in nanoseconds.
    pub min_latency_ns: f64,
    /// Maximum iteration latency in nanoseconds.
    pub max_latency_ns: f64,
    /// Arithmetic mean iteration latency in nanoseconds.
    pub avg_latency_ns: f64,
    /// 50th percentile (median) iteration latency in nanoseconds.
    pub p50_latency_ns: f64,
    /// 90th percentile iteration latency in nanoseconds.
    pub p90_latency_ns: f64,
    /// 95th percentile iteration latency in nanoseconds.
    pub p95_latency_ns: f64,
    /// 99th percentile iteration latency in nanoseconds.
    pub p99_latency_ns: f64,
    /// Sample standard deviation of iteration latency in nanoseconds.
    pub stddev_ns: f64,
    /// Throughput in inferences per second (`1e9 / avg_latency_ns`).
    pub throughput_ips: f64,
}

/// Aggregate statistics computed across independent benchmark repetitions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JitRepetitionAggregates {
    /// Number of repetitions executed.
    pub repetitions: usize,
    /// Arithmetic mean of per-repetition mean latencies in nanoseconds.
    pub mean_avg_latency_ns: f64,
    /// Median of per-repetition mean latencies in nanoseconds.
    pub median_avg_latency_ns: f64,
    /// Standard deviation of per-repetition mean latencies in nanoseconds.
    pub stddev_avg_latency_ns: f64,
    /// Arithmetic mean of per-repetition p50 latencies in nanoseconds.
    pub mean_p50_latency_ns: f64,
    /// Median of per-repetition p50 latencies in nanoseconds.
    pub median_p50_latency_ns: f64,
    /// Standard deviation of per-repetition p50 latencies in nanoseconds.
    pub stddev_p50_latency_ns: f64,
    /// Arithmetic mean of per-repetition p99 latencies in nanoseconds.
    pub mean_p99_latency_ns: f64,
    /// Median of per-repetition p99 latencies in nanoseconds.
    pub median_p99_latency_ns: f64,
    /// Standard deviation of per-repetition p99 latencies in nanoseconds.
    pub stddev_p99_latency_ns: f64,
    /// Arithmetic mean of per-repetition throughput (inferences/sec).
    pub mean_throughput_ips: f64,
    /// Median of per-repetition throughput (inferences/sec).
    pub median_throughput_ips: f64,
    /// Standard deviation of per-repetition throughput (inferences/sec).
    pub stddev_throughput_ips: f64,
}
/// Reason numerical verification did not run for a [`JitBenchmarkResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationSkipReason {
    /// User explicitly requested `--skip-verify`.
    SkipVerifyFlag,
    /// Precompiled AOT artifact benchmark has no MLIR reference module to verify against.
    PrecompiledArtifact,
}

/// Result of compiling and benchmarking a generated kernel on the native host CPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JitBenchmarkResult {
    /// Codegen target compiled (`Rust` or `C`).
    pub target: CodegenTarget,
    /// Loop schedule configuration used.
    pub config: TargetConfig,
    /// Sanitized name of the benchmarked function.
    pub function_name: String,
    /// Average wall-clock execution latency in nanoseconds across all timed iterations.
    pub avg_latency_ns: f64,
    /// Minimum wall-clock execution latency in nanoseconds across all timed iterations.
    pub min_latency_ns: f64,
    /// Maximum wall-clock execution latency in nanoseconds across all timed iterations.
    pub max_latency_ns: f64,
    /// 50th percentile (median) latency in nanoseconds across all timed iterations.
    pub p50_latency_ns: f64,
    /// 90th percentile latency in nanoseconds across all timed iterations.
    pub p90_latency_ns: f64,
    /// 95th percentile latency in nanoseconds across all timed iterations.
    pub p95_latency_ns: f64,
    /// 99th percentile latency in nanoseconds across all timed iterations.
    pub p99_latency_ns: f64,
    /// Sample standard deviation of latency in nanoseconds across all timed iterations.
    pub stddev_ns: f64,
    /// Overall throughput in inferences per second (`1e9 / avg_latency_ns`).
    pub throughput_ips: f64,
    /// Total number of timed benchmark iterations executed across all repetitions.
    pub iterations: usize,
    /// Per-repetition latency and throughput summaries.
    pub repetition_results: Vec<JitRepetitionResult>,
    /// Mean, median, and standard deviation aggregated across repetitions.
    pub repetition_aggregates: JitRepetitionAggregates,
    /// Output tensor elements produced by the compiled native binary.
    pub outputs: Vec<f32>,
    /// All output tensors produced by the benchmarked function (populated for multi-output
    /// targets such as WGSL; omitted when empty for backward compatibility).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub all_outputs: Vec<Vec<f32>>,
    /// Whether reference interpreter verification was skipped or unavailable.
    pub verification_skipped: bool,
    /// Specific reason verification did not run when `verification_skipped` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_skip_reason: Option<VerificationSkipReason>,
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
    /// Optional per-operator runtime timings populated when `config.profile_ops` is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_profiles: Option<Vec<crate::codegen::OpProfileRecord>>,
    /// Whether the benchmarked native binary was effectively built and linked with OpenMP.
    #[serde(default)]
    pub openmp_enabled: bool,
    /// Effective intra-op thread count used for the benchmarked native binary (`None` = OpenMP
    /// runtime default when OpenMP is enabled, or `Some(1)` when single-threaded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intra_op_num_threads: Option<usize>,
    /// Canonical URI of the resolved `wgpu` adapter when benchmarking the `wgsl` target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_uri: Option<String>,
    /// Human-readable adapter name when benchmarking the `wgsl` target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_name: Option<String>,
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

#[derive(Debug, Clone, Copy)]
struct LatencySummary {
    min_ns: f64,
    max_ns: f64,
    mean_ns: f64,
    p50_ns: f64,
    p90_ns: f64,
    p95_ns: f64,
    p99_ns: f64,
    stddev_ns: f64,
    throughput_ips: f64,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn mean_median_stddev(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = percentile_sorted(&sorted, 50.0);
    let stddev = if values.len() <= 1 {
        0.0
    } else {
        let var = values
            .iter()
            .map(|v| {
                let d = *v - mean;
                d * d
            })
            .sum::<f64>()
            / (values.len() - 1) as f64;
        var.sqrt()
    };
    (mean, median, stddev)
}

fn compute_latency_stats(samples: &[f64]) -> LatencySummary {
    if samples.is_empty() {
        return LatencySummary {
            min_ns: 0.0,
            max_ns: 0.0,
            mean_ns: 0.0,
            p50_ns: 0.0,
            p90_ns: 0.0,
            p95_ns: 0.0,
            p99_ns: 0.0,
            stddev_ns: 0.0,
            throughput_ips: 0.0,
        };
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_ns = sorted[0];
    let max_ns = sorted[sorted.len() - 1];
    let (mean_ns, p50_ns, stddev_ns) = mean_median_stddev(&sorted);
    let p90_ns = percentile_sorted(&sorted, 90.0);
    let p95_ns = percentile_sorted(&sorted, 95.0);
    let p99_ns = percentile_sorted(&sorted, 99.0);
    let throughput_ips = if mean_ns > 0.0 { 1e9 / mean_ns } else { 0.0 };
    LatencySummary {
        min_ns,
        max_ns,
        mean_ns,
        p50_ns,
        p90_ns,
        p95_ns,
        p99_ns,
        stddev_ns,
        throughput_ips,
    }
}

fn compute_repetition_aggregates(reps: &[JitRepetitionResult]) -> JitRepetitionAggregates {
    let avgs: Vec<f64> = reps.iter().map(|r| r.avg_latency_ns).collect();
    let p50s: Vec<f64> = reps.iter().map(|r| r.p50_latency_ns).collect();
    let p99s: Vec<f64> = reps.iter().map(|r| r.p99_latency_ns).collect();
    let ips: Vec<f64> = reps.iter().map(|r| r.throughput_ips).collect();
    let (mean_avg_latency_ns, median_avg_latency_ns, stddev_avg_latency_ns) =
        mean_median_stddev(&avgs);
    let (mean_p50_latency_ns, median_p50_latency_ns, stddev_p50_latency_ns) =
        mean_median_stddev(&p50s);
    let (mean_p99_latency_ns, median_p99_latency_ns, stddev_p99_latency_ns) =
        mean_median_stddev(&p99s);
    let (mean_throughput_ips, median_throughput_ips, stddev_throughput_ips) =
        mean_median_stddev(&ips);
    JitRepetitionAggregates {
        repetitions: reps.len(),
        mean_avg_latency_ns,
        median_avg_latency_ns,
        stddev_avg_latency_ns,
        mean_p50_latency_ns,
        median_p50_latency_ns,
        stddev_p50_latency_ns,
        mean_p99_latency_ns,
        median_p99_latency_ns,
        stddev_p99_latency_ns,
        mean_throughput_ips,
        median_throughput_ips,
        stddev_throughput_ips,
    }
}

fn write_inputs_binary(path: &Path, inputs: &[Vec<f32>]) -> Result<()> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    for tensor in inputs {
        for &v in tensor {
            writer.write_all(&v.to_ne_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn read_samples_binary(path: &Path, expected_reps: usize) -> Result<Vec<Vec<f64>>> {
    let file = fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut reps = Vec::with_capacity(expected_reps);
    let mut u64_buf = [0u8; 8];
    let mut f64_buf = [0u8; 8];
    for rep_idx in 0..expected_reps {
        reader
            .read_exact(&mut u64_buf)
            .map_err(|e| anyhow!("Failed to read sample count for repetition {rep_idx}: {e}"))?;
        let count = usize::try_from(u64::from_ne_bytes(u64_buf))
            .map_err(|_| anyhow!("Sample count overflow in repetition {rep_idx}"))?;
        if count == 0 {
            bail!("Compiled JIT binary recorded zero samples for repetition {rep_idx}");
        }
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            reader.read_exact(&mut f64_buf).map_err(|e| {
                anyhow!("Failed to read sample value for repetition {rep_idx}: {e}")
            })?;
            let raw = f64::from_ne_bytes(f64_buf);
            let clamped = if raw.is_finite() { raw.max(0.1) } else { 0.1 };
            samples.push(clamped);
        }
        reps.push(samples);
    }
    Ok(reps)
}

fn read_outputs_binary(path: &Path, expected_len: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    let expected_bytes = expected_len
        .checked_mul(4)
        .ok_or_else(|| anyhow!("Output buffer byte size overflow"))?;
    if bytes.len() != expected_bytes {
        bail!(
            "Compiled JIT binary output size mismatch: expected {} bytes ({expected_len} f32s), \
             got {} bytes",
            expected_bytes,
            bytes.len()
        );
    }
    let mut out = Vec::with_capacity(expected_len);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_ne_bytes(chunk));
    }
    Ok(out)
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

/// RAII guard that removes a temporary JIT build directory on drop.
struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SharedInputsFile {
    _tmp_guard: TempDirGuard,
    inputs_path: PathBuf,
}

/// Session-scoped shared evaluation context reused across the baseline and all candidate
/// schedules in a single [`autotune_module_jit_with_options`] run.
///
/// All fields initialize lazily on first use so warm `TuningDatabase` hits avoid synthetic input
/// generation, temporary `inputs.bin` writes, module digest hashing, and reference CPU
/// evaluation. Safe to share across parallel compile worker threads (`Sync`).
struct AutotuneEvalContext {
    eval_inputs: OnceLock<Result<Arc<Vec<Vec<f32>>>, String>>,
    inputs_file: OnceLock<Result<SharedInputsFile, String>>,
    module_digest: OnceLock<crate::codegen::ModuleArtifactDigest>,
    ref_outputs: OnceLock<Result<Vec<Vec<f32>>, String>>,
    #[cfg(test)]
    eval_count: AtomicUsize,
    #[cfg(test)]
    input_gen_count: AtomicUsize,
    #[cfg(test)]
    input_write_count: AtomicUsize,
    #[cfg(test)]
    digest_count: AtomicUsize,
}

impl AutotuneEvalContext {
    fn new() -> Self {
        Self {
            eval_inputs: OnceLock::new(),
            inputs_file: OnceLock::new(),
            module_digest: OnceLock::new(),
            ref_outputs: OnceLock::new(),
            #[cfg(test)]
            eval_count: AtomicUsize::new(0),
            #[cfg(test)]
            input_gen_count: AtomicUsize::new(0),
            #[cfg(test)]
            input_write_count: AtomicUsize::new(0),
            #[cfg(test)]
            digest_count: AtomicUsize::new(0),
        }
    }

    fn get_or_try_init_once<T, F>(cell: &OnceLock<Result<T, String>>, f: F) -> Result<&T>
    where
        F: FnOnce() -> Result<T>,
    {
        match cell.get_or_init(|| f().map_err(|e| format!("{e:#}"))) {
            Ok(val) => Ok(val),
            Err(msg) => bail!("{msg}"),
        }
    }

    fn get_or_init_inputs(
        &self,
        module: &Module,
        fn_op_id: OpId,
        custom: Option<&[Vec<f32>]>,
    ) -> Result<Arc<Vec<Vec<f32>>>> {
        let inputs = Self::get_or_try_init_once(&self.eval_inputs, || match custom {
            Some(vals) => Ok(Arc::new(vals.to_vec())),
            None => {
                #[cfg(test)]
                self.input_gen_count.fetch_add(1, Ordering::SeqCst);
                generate_synthetic_inputs(module, Some(fn_op_id)).map(Arc::new)
            }
        })?;
        Ok(Arc::clone(inputs))
    }

    fn get_or_write_inputs_path(&self, eval_inputs: &[Vec<f32>]) -> Result<&Path> {
        let shared = Self::get_or_try_init_once(&self.inputs_file, || {
            let tmp_dir = create_secure_temp_dir("castforge_jit_inputs")?;
            let tmp_guard = TempDirGuard(tmp_dir.clone());
            let inputs_path = tmp_dir.join("inputs.bin");
            #[cfg(test)]
            self.input_write_count.fetch_add(1, Ordering::SeqCst);
            write_inputs_binary(&inputs_path, eval_inputs)?;
            Ok(SharedInputsFile {
                _tmp_guard: tmp_guard,
                inputs_path,
            })
        })?;
        Ok(&shared.inputs_path)
    }

    fn get_or_init_module_digest(&self, module: &Module) -> &crate::codegen::ModuleArtifactDigest {
        self.module_digest.get_or_init(|| {
            #[cfg(test)]
            self.digest_count.fetch_add(1, Ordering::SeqCst);
            crate::codegen::ModuleArtifactDigest::new("jit-bench", module)
        })
    }

    fn get_or_eval_reference(
        &self,
        module: &Module,
        fn_op_id: OpId,
        eval_inputs: &[Vec<f32>],
    ) -> Result<&[Vec<f32>]> {
        let outputs = Self::get_or_try_init_once(&self.ref_outputs, || {
            #[cfg(test)]
            self.eval_count.fetch_add(1, Ordering::SeqCst);
            evaluate_function(module, fn_op_id, eval_inputs)
        })?;
        Ok(outputs.as_slice())
    }

    #[cfg(test)]
    fn eval_count(&self) -> usize {
        self.eval_count.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    fn input_gen_count(&self) -> usize {
        self.input_gen_count.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    fn input_write_count(&self) -> usize {
        self.input_write_count.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    fn digest_count(&self) -> usize {
        self.digest_count.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone)]
struct JitCacheEntry {
    cache_root: PathBuf,
    cache_dir_override: Option<PathBuf>,
    key: String,
}

/// Compiled native JIT benchmark binary ready for serial execution and numerical verification.
///
/// Owns its temporary directory via an RAII guard so files are cleaned up automatically on drop.
pub struct CompiledJitBinary {
    tmp_guard: TempDirGuard,
    target: CodegenTarget,
    config: TargetConfig,
    openmp_enabled: bool,
    fn_op_id: OpId,
    fn_name: String,
    ret_len: usize,
    eval_inputs: Arc<Vec<Vec<f32>>>,
    bin_path: PathBuf,
    inputs_path: PathBuf,
    samples_path: PathBuf,
    outputs_path: PathBuf,
    warmup: usize,
    iterations: usize,
    min_time_secs: Option<f64>,
    reps: usize,
    exec_timeout: Duration,
    skip_verify: bool,
    atol: f32,
    rtol: f32,
    cached_entry: Option<JitCacheEntry>,
}

impl CompiledJitBinary {
    /// Returns the path to the temporary directory holding this compiled artifact.
    pub fn temp_dir(&self) -> &Path {
        &self.tmp_guard.0
    }
}

fn validate_jit_benchmark_options(options: &JitBenchmarkOptions) -> Result<()> {
    if options.iterations == 0 {
        bail!("Invalid iterations `0`: must be >= 1");
    }
    if options.repetitions == 0 {
        bail!("Invalid repetitions `0`: must be >= 1");
    }
    if let Some(min_time) = options.min_time_secs {
        if !min_time.is_finite() || min_time <= 0.0 || min_time > MAX_BENCH_MIN_TIME_SECS {
            bail!(
                "Invalid min_time `{min_time}`: must be finite, > 0, and <= \
                 {MAX_BENCH_MIN_TIME_SECS}"
            );
        }
        let total = min_time * (options.repetitions as f64);
        if !total.is_finite() || total > MAX_BENCH_TOTAL_SECS {
            bail!(
                "Invalid min_time `{min_time}` with repetitions `{}`: \
                 total duration exceeds {MAX_BENCH_TOTAL_SECS}s",
                options.repetitions
            );
        }
    }
    if !options.atol.is_finite() || options.atol < 0.0 {
        bail!("Invalid atol `{}`: must be finite and >= 0", options.atol);
    }
    if !options.rtol.is_finite() || options.rtol < 0.0 {
        bail!("Invalid rtol `{}`: must be finite and >= 0", options.rtol);
    }
    Ok(())
}

struct RepetitionSampleSummary {
    overall: LatencySummary,
    total_iterations: usize,
    repetition_results: Vec<JitRepetitionResult>,
    repetition_aggregates: JitRepetitionAggregates,
}

fn aggregate_repetition_samples(rep_samples: &[Vec<f64>]) -> RepetitionSampleSummary {
    let mut all_samples = Vec::new();
    let mut repetition_results = Vec::with_capacity(rep_samples.len());
    for (rep_idx, samples) in rep_samples.iter().enumerate() {
        let stats = compute_latency_stats(samples);
        repetition_results.push(JitRepetitionResult {
            repetition: rep_idx,
            iterations: samples.len(),
            min_latency_ns: stats.min_ns,
            max_latency_ns: stats.max_ns,
            avg_latency_ns: stats.mean_ns,
            p50_latency_ns: stats.p50_ns,
            p90_latency_ns: stats.p90_ns,
            p95_latency_ns: stats.p95_ns,
            p99_latency_ns: stats.p99_ns,
            stddev_ns: stats.stddev_ns,
            throughput_ips: stats.throughput_ips,
        });
        all_samples.extend_from_slice(samples);
    }
    let overall = compute_latency_stats(&all_samples);
    let repetition_aggregates = compute_repetition_aggregates(&repetition_results);
    RepetitionSampleSummary {
        overall,
        total_iterations: all_samples.len(),
        repetition_results,
        repetition_aggregates,
    }
}

struct JitVerificationConfig {
    skip_verify: bool,
    atol: f32,
    rtol: f32,
}

struct JitVerificationOutcome {
    verification_skipped: bool,
    verification_skip_reason: Option<VerificationSkipReason>,
    numerics_verified: bool,
    max_abs_diff: f32,
    max_rel_diff: f32,
    worst_mismatch: Option<NumericMismatchDetail>,
    failure_detail: Option<String>,
}

fn verify_jit_benchmark_outputs(
    module: &Module,
    fn_op_id: OpId,
    eval_inputs: &[Vec<f32>],
    outputs: &[Vec<f32>],
    verify: &JitVerificationConfig,
    eval_ctx: Option<&AutotuneEvalContext>,
) -> Result<JitVerificationOutcome> {
    if verify.skip_verify {
        return Ok(JitVerificationOutcome {
            verification_skipped: true,
            verification_skip_reason: Some(VerificationSkipReason::SkipVerifyFlag),
            numerics_verified: false,
            max_abs_diff: 0.0_f32,
            max_rel_diff: 0.0_f32,
            worst_mismatch: None,
            failure_detail: None,
        });
    }

    let ref_outputs_owned;
    let ref_outputs_all: &[Vec<f32>] = match eval_ctx {
        Some(ctx) => ctx.get_or_eval_reference(module, fn_op_id, eval_inputs)?,
        None => {
            ref_outputs_owned = evaluate_function(module, fn_op_id, eval_inputs)?;
            &ref_outputs_owned
        }
    };
    let report =
        compare_output_tensors_with_tol(ref_outputs_all, outputs, verify.atol, verify.rtol)?;
    Ok(JitVerificationOutcome {
        verification_skipped: false,
        verification_skip_reason: None,
        numerics_verified: report.passed,
        max_abs_diff: report.max_abs_diff,
        max_rel_diff: report.max_rel_diff,
        worst_mismatch: report.worst_mismatch,
        failure_detail: (!report.passed).then(|| report.format_failure()),
    })
}

/// Compiles the generated Rust or C99 code for `module` into a native benchmark binary without
/// executing it, returning a [`CompiledJitBinary`] suitable for serial hardware timing.
///
/// Safe to invoke concurrently across worker threads for independent candidate schedules.
pub fn compile_jit_benchmark(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
) -> Result<CompiledJitBinary> {
    compile_jit_benchmark_with_context(module, target, config, options, None)
}

fn compile_jit_benchmark_with_context(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
    eval_ctx: Option<&AutotuneEvalContext>,
) -> Result<CompiledJitBinary> {
    compile_jit_benchmark_inner(module, target, config, options, eval_ctx, false)
}

fn jit_compiler_flags(target: CodegenTarget) -> &'static str {
    match target {
        CodegenTarget::Rust => "--edition=2024,opt-level=3,target-cpu=native",
        CodegenTarget::C => "-std=c99,-O3,-march=native",
        _ => "",
    }
}

#[expect(clippy::too_many_arguments)]
fn jit_cache_key_with_compiler_version(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    openmp_enabled: bool,
    compiler_flags: &str,
    compiler_version: &str,
    call_fn: &str,
    arg_lens_str: &str,
    ret_len_str: &str,
    warm_str: &str,
    iters_str: &str,
    reps_str: &str,
    min_time_bits: &str,
    eval_ctx: Option<&AutotuneEvalContext>,
) -> String {
    let extra_fields = [
        ("target", target.as_str()),
        ("compiler_flags", compiler_flags),
        ("compiler_version", compiler_version),
        ("call_fn", call_fn),
        ("arg_lens", arg_lens_str),
        ("ret_len", ret_len_str),
        ("warmup", warm_str),
        ("iters", iters_str),
        ("reps", reps_str),
        ("min_time_bits", min_time_bits),
    ];
    match eval_ctx {
        Some(ctx) => ctx
            .get_or_init_module_digest(module)
            .finalize_key_with_openmp(config, openmp_enabled, &extra_fields),
        None => crate::codegen::compute_artifact_cache_key_with_openmp(
            "jit-bench",
            module,
            config,
            openmp_enabled,
            &extra_fields,
        ),
    }
}

fn compile_jit_benchmark_inner(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
    eval_ctx: Option<&AutotuneEvalContext>,
    skip_cache_read: bool,
) -> Result<CompiledJitBinary> {
    validate_jit_benchmark_options(options)?;

    match target {
        CodegenTarget::Rust | CodegenTarget::C => {}
        CodegenTarget::Wgsl => {
            bail!(
                "WGSL benchmarks execute via `jit_execute_and_benchmark_with_options`, not \
                 `compile_jit_benchmark`"
            );
        }
        CodegenTarget::Cuda | CodegenTarget::Msl | CodegenTarget::Hip | CodegenTarget::OpenCl => {
            return Err(crate::codegen::wgpu_runtime::emit_only_gpu_target_error(
                target.as_str(),
            ));
        }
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

    let arg_lens: Vec<usize> = block
        .arguments
        .iter()
        .map(|&arg_id| tensor_len(module, arg_id))
        .collect();

    if let Some(custom) = &options.inputs {
        if custom.len() != arg_lens.len() {
            bail!(
                "Input tensor count mismatch for `@{fn_name}`: expected {}, got {}",
                arg_lens.len(),
                custom.len()
            );
        }
        for (idx, (vals, &expected_len)) in custom.iter().zip(arg_lens.iter()).enumerate() {
            if vals.len() != expected_len {
                bail!(
                    "Input[{idx}] element count mismatch for `@{fn_name}`: \
                     expected {expected_len}, got {}",
                    vals.len()
                );
            }
        }
    }
    let eval_inputs = match eval_ctx {
        Some(ctx) => ctx.get_or_init_inputs(module, fn_op_id, options.inputs.as_deref())?,
        None => Arc::new(match &options.inputs {
            Some(custom) => custom.clone(),
            None => generate_synthetic_inputs(module, Some(fn_op_id))?,
        }),
    };

    let call_fn = if fn_name == "main" {
        "castforge_entry".to_string()
    } else {
        fn_name.clone()
    };
    let iters = options.iterations;
    let warm = options.warmup;
    let reps = options.repetitions;
    let min_time_ns = options.min_time_secs.map(|s| s * 1e9_f64).unwrap_or(0.0);
    if !min_time_ns.is_finite() {
        bail!("Invalid min_time: nanosecond conversion overflowed");
    }

    let expected_secs = options.min_time_secs.unwrap_or(0.0) * (reps as f64);
    let timeout_secs = (expected_secs * 2.0 + 30.0).max(30.0);
    let exec_timeout = Duration::try_from_secs_f64(timeout_secs)
        .map_err(|e| anyhow!("Invalid benchmark execution timeout `{timeout_secs}`: {e}"))?;

    let tmp_dir = create_secure_temp_dir("castforge_jit")?;
    let tmp_guard = TempDirGuard(tmp_dir.clone());
    let inputs_path = match eval_ctx {
        Some(ctx) => ctx.get_or_write_inputs_path(&eval_inputs)?.to_path_buf(),
        None => {
            let path = tmp_dir.join("inputs.bin");
            write_inputs_binary(&path, &eval_inputs)?;
            path
        }
    };
    let samples_path = tmp_dir.join("samples.bin");
    let outputs_path = tmp_dir.join("outputs.bin");

    let requested_omp = target == CodegenTarget::C && config.uses_openmp_parallel();
    let arg_lens_str = arg_lens
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let ret_len_str = ret_len.to_string();
    let warm_str = warm.to_string();
    let iters_str = iters.to_string();
    let reps_str = reps.to_string();
    let min_time_bits = min_time_ns.to_bits().to_string();
    let compiler_flags = jit_compiler_flags(target);
    let compiler_bin = match target {
        CodegenTarget::Rust => Some("rustc"),
        CodegenTarget::C => Some("cc"),
        _ => None,
    };
    let resolved_cache = if options.no_cache {
        None
    } else {
        crate::codegen::resolve_cache_dir_detailed(options.cache_dir.as_deref())
            .map(|r| (crate::codegen::DiskArtifactCache::new(r.path), r.explicit))
    };
    let compiler_version = match (compiler_bin, &resolved_cache) {
        (Some(bin), Some((cache, _))) => cache.resolve_compiler_version(bin),
        (Some(bin), None) => crate::codegen::compiler_version_fingerprint(bin),
        (None, _) => String::new(),
    };
    let jit_cache_key = |openmp_enabled: bool| -> String {
        jit_cache_key_with_compiler_version(
            module,
            target,
            config,
            openmp_enabled,
            compiler_flags,
            &compiler_version,
            &call_fn,
            &arg_lens_str,
            &ret_len_str,
            &warm_str,
            &iters_str,
            &reps_str,
            &min_time_bits,
            eval_ctx,
        )
    };
    let cache_lookup =
        resolved_cache.map(|(cache, explicit)| (cache, explicit, jit_cache_key(requested_omp)));
    let mut cache_usable = true;

    let cached_hit = if !skip_cache_read && let Some((cache, explicit, key)) = &cache_lookup {
        let candidate_path = cache.artifact_path(key, "bench");
        let existed_before =
            fs::symlink_metadata(&candidate_path).is_ok_and(|m| m.file_type().is_file());
        match cache.get_bytes(key, "bench") {
            Ok(Some(cached_bytes)) => {
                let staged_path = tmp_dir.join("kernel_bench");
                write_private_executable(&staged_path, &cached_bytes).with_context(|| {
                    format!(
                        "Failed to stage verified JIT benchmark binary `{}`",
                        staged_path.display()
                    )
                })?;
                Some((
                    staged_path,
                    requested_omp,
                    JitCacheEntry {
                        cache_root: cache.root().to_path_buf(),
                        cache_dir_override: options.cache_dir.clone(),
                        key: key.clone(),
                    },
                ))
            }
            Ok(None) => {
                if existed_before {
                    crate::diagnostics::warn_eprintln!(
                        "warning: cached JIT benchmark binary `{}` failed integrity verification; \
                         evicted entry and recompiling from source",
                        candidate_path.display()
                    );
                }
                None
            }
            Err(err) => {
                if *explicit {
                    return Err(err);
                }
                crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
                cache_usable = false;
                None
            }
        }
    } else {
        None
    };

    let (exec_bin_path, effective_openmp, cached_entry) =
        if let Some((path, omp, entry)) = cached_hit {
            (path, omp, Some(entry))
        } else {
            let mut code = generate_code_with_config(module, target, config)?;
            if fn_name == "main" {
                code = code
                    .replace("pub fn main(", "pub fn castforge_entry(")
                    .replace("void main(", "void castforge_entry(")
                    .replace("    main(", "    castforge_entry(");
            }
            let bin_path = tmp_dir.join("kernel_bench");
            let mut effective_openmp = requested_omp;
            match target {
                CodegenTarget::Rust => {
                    emit_rust_bench_harness(
                        &mut code,
                        &call_fn,
                        &arg_lens,
                        ret_len,
                        warm,
                        iters,
                        reps,
                        min_time_ns,
                        config.profile_ops,
                    )?;

                    let src_path = tmp_dir.join("kernel_bench.rs");
                    fs::write(&src_path, &code)?;
                    let mut cmd = Command::new("rustc");
                    cmd.arg("--edition")
                        .arg("2024")
                        .arg("-C")
                        .arg("opt-level=3")
                        .arg("-C")
                        .arg("target-cpu=native")
                        .arg("-A")
                        .arg("warnings")
                        .arg(&src_path)
                        .arg("-o")
                        .arg(&bin_path);
                    let status =
                        run_command_with_timeout(&mut cmd, Duration::from_secs(30), "rustc JIT")?;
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
                     #include <stdlib.h>\n\
                     #include <time.h>\n",
                    );
                    full_c.push_str(&code);
                    emit_c_bench_harness(
                        &mut full_c,
                        &call_fn,
                        &arg_lens,
                        ret_len,
                        warm,
                        iters,
                        reps,
                        min_time_ns,
                        config.profile_ops,
                    )?;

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
                    let use_omp = config.uses_openmp_parallel();
                    effective_openmp = use_omp;
                    let mut status = run_cc(use_omp)?;
                    if !status.status.success() && use_omp {
                        let omp_stderr = String::from_utf8_lossy(&status.stderr);
                        let cc_desc = "cc -std=c99 -O3 -march=native";
                        if config.requires_openmp_parallel() {
                            bail!(
                                "{}",
                                crate::codegen::targets::format_openmp_explicit_error(
                                    cc_desc,
                                    status.status,
                                    &omp_stderr,
                                )
                            );
                        }
                        crate::diagnostics::warn_eprintln!(
                            "{}",
                            crate::codegen::targets::format_openmp_fallback_warning(
                                cc_desc,
                                status.status,
                                &omp_stderr,
                            )
                        );
                        effective_openmp = false;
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
            if cache_usable && let Some((cache, explicit, key)) = &cache_lookup {
                let store_key = if effective_openmp == requested_omp {
                    key.clone()
                } else {
                    jit_cache_key(effective_openmp)
                };
                let bin_bytes = fs::read(&bin_path)
                    .context("Failed to read compiled JIT benchmark binary for caching")?;
                match cache.put_atomic(&store_key, "bench", &bin_bytes, true) {
                    Ok(_) => {
                        if let Some(bin) = compiler_bin {
                            cache.record_compiler_version(bin, &compiler_version);
                        }
                    }
                    Err(err) => {
                        if *explicit {
                            return Err(err);
                        }
                        crate::codegen::warn_implicit_cache_fallback_once(cache.root(), &err);
                    }
                }
            }
            (bin_path, effective_openmp, None)
        };

    Ok(CompiledJitBinary {
        tmp_guard,
        target,
        config: *config,
        openmp_enabled: effective_openmp,
        fn_op_id,
        fn_name,
        ret_len,
        eval_inputs,
        bin_path: exec_bin_path,
        inputs_path,
        samples_path,
        outputs_path,
        warmup: warm,
        iterations: iters,
        min_time_secs: options.min_time_secs,
        reps,
        exec_timeout,
        skip_verify: options.skip_verify,
        atol: options.atol,
        rtol: options.rtol,
        cached_entry,
    })
}

fn write_private_executable(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o700);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Executes a pre-compiled [`CompiledJitBinary`], collects latency statistics, and optionally
/// verifies numerical equivalence against [`evaluate_function`].
///
/// Consumes `compiled` so its temporary directory is cleaned up immediately on completion.
pub fn execute_compiled_jit_benchmark(
    module: &Module,
    compiled: CompiledJitBinary,
) -> Result<JitBenchmarkResult> {
    execute_compiled_jit_benchmark_with_context(module, compiled, None)
}

fn execute_compiled_jit_benchmark_with_context(
    module: &Module,
    compiled: CompiledJitBinary,
    eval_ctx: Option<&AutotuneEvalContext>,
) -> Result<JitBenchmarkResult> {
    let mut run_cmd = Command::new(&compiled.bin_path);
    run_cmd
        .arg(&compiled.inputs_path)
        .arg(&compiled.samples_path)
        .arg(&compiled.outputs_path);
    if compiled.openmp_enabled
        && let Some(threads) = compiled.config.intra_op_num_threads
    {
        run_cmd.env("OMP_NUM_THREADS", threads.to_string());
    }
    let exec_result =
        run_command_with_timeout(&mut run_cmd, compiled.exec_timeout, "compiled JIT binary")
            .and_then(|run_out| {
                if !run_out.status.success() {
                    let stderr = String::from_utf8_lossy(&run_out.stderr);
                    bail!("Compiled JIT binary exited with non-zero status: {stderr}");
                }
                Ok(run_out)
            });

    let run_out = match exec_result {
        Ok(out) => out,
        Err(first_err) => {
            if let Some(cache_entry) = &compiled.cached_entry {
                let cache = crate::codegen::DiskArtifactCache::new(&cache_entry.cache_root);
                let _ = cache.evict(&cache_entry.key, "bench");
                crate::diagnostics::warn_eprintln!(
                    "warning: cached JIT benchmark binary `{}` failed to execute ({first_err}); \
                     evicting entry and recompiling once from source",
                    compiled.bin_path.display()
                );
                let recompile_opts = JitBenchmarkOptions {
                    func: Some(compiled.fn_op_id),
                    inputs: Some((*compiled.eval_inputs).clone()),
                    warmup: compiled.warmup,
                    iterations: compiled.iterations,
                    min_time_secs: compiled.min_time_secs,
                    repetitions: compiled.reps,
                    skip_verify: compiled.skip_verify,
                    atol: compiled.atol,
                    rtol: compiled.rtol,
                    cache_dir: cache_entry.cache_dir_override.clone(),
                    no_cache: false,
                    wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
                };
                let fresh = compile_jit_benchmark_inner(
                    module,
                    compiled.target,
                    &compiled.config,
                    &recompile_opts,
                    eval_ctx,
                    true,
                )?;
                return execute_compiled_jit_benchmark_with_context(module, fresh, eval_ctx);
            }
            return Err(first_err);
        }
    };

    let rep_samples = read_samples_binary(&compiled.samples_path, compiled.reps)?;
    let outputs = read_outputs_binary(&compiled.outputs_path, compiled.ret_len)?;
    let op_profiles = compiled
        .config
        .profile_ops
        .then(|| parse_jit_op_profiles(module, &run_out.stdout));

    let summary = aggregate_repetition_samples(&rep_samples);
    let verification = verify_jit_benchmark_outputs(
        module,
        compiled.fn_op_id,
        &compiled.eval_inputs,
        std::slice::from_ref(&outputs),
        &JitVerificationConfig {
            skip_verify: compiled.skip_verify,
            atol: compiled.atol,
            rtol: compiled.rtol,
        },
        eval_ctx,
    )?;

    Ok(JitBenchmarkResult {
        target: compiled.target,
        config: compiled.config,
        function_name: compiled.fn_name,
        avg_latency_ns: summary.overall.mean_ns,
        min_latency_ns: summary.overall.min_ns,
        max_latency_ns: summary.overall.max_ns,
        p50_latency_ns: summary.overall.p50_ns,
        p90_latency_ns: summary.overall.p90_ns,
        p95_latency_ns: summary.overall.p95_ns,
        p99_latency_ns: summary.overall.p99_ns,
        stddev_ns: summary.overall.stddev_ns,
        throughput_ips: summary.overall.throughput_ips,
        iterations: summary.total_iterations,
        repetition_results: summary.repetition_results,
        repetition_aggregates: summary.repetition_aggregates,
        outputs,
        all_outputs: Vec::new(),
        verification_skipped: verification.verification_skipped,
        verification_skip_reason: verification.verification_skip_reason,
        numerics_verified: verification.numerics_verified,
        max_abs_diff: verification.max_abs_diff,
        max_rel_diff: verification.max_rel_diff,
        atol: compiled.atol,
        rtol: compiled.rtol,
        worst_mismatch: verification.worst_mismatch,
        failure_detail: verification.failure_detail,
        op_profiles,
        openmp_enabled: compiled.openmp_enabled,
        intra_op_num_threads: if compiled.openmp_enabled {
            compiled.config.intra_op_num_threads
        } else {
            Some(1)
        },
        device_uri: None,
        adapter_name: None,
    })
}

/// Compiles the generated Rust or C99 code for `module` into a native binary and benchmarks it
/// according to [`JitBenchmarkOptions`], collecting per-iteration nanosecond timings, percentiles,
/// standard deviation, throughput, and optional numerical verification against the reference IR
/// interpreter.
pub fn jit_execute_and_benchmark_with_options(
    module: &Module,
    target: CodegenTarget,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
) -> Result<JitBenchmarkResult> {
    match target {
        CodegenTarget::Rust | CodegenTarget::C => {
            let compiled = compile_jit_benchmark(module, target, config, options)?;
            execute_compiled_jit_benchmark(module, compiled)
        }
        CodegenTarget::Wgsl => benchmark_wgsl_jit_result(module, config, options),
        CodegenTarget::Cuda | CodegenTarget::Msl | CodegenTarget::Hip | CodegenTarget::OpenCl => {
            Err(crate::codegen::wgpu_runtime::emit_only_gpu_target_error(
                target.as_str(),
            ))
        }
    }
}

fn benchmark_wgsl_jit_result(
    module: &Module,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
) -> Result<JitBenchmarkResult> {
    benchmark_wgsl_jit_result_with_context(module, config, options, None)
}

fn benchmark_wgsl_jit_result_with_context(
    module: &Module,
    config: &TargetConfig,
    options: &JitBenchmarkOptions,
    eval_ctx: Option<&AutotuneEvalContext>,
) -> Result<JitBenchmarkResult> {
    validate_jit_benchmark_options(options)?;

    let funcs = module.functions();
    let fn_op_id = match options.func {
        Some(id) => {
            if !funcs.contains(&id) {
                bail!("Target function OpId not found in module for WGSL execution");
            }
            id
        }
        None => *funcs
            .first()
            .ok_or_else(|| anyhow!("Module contains no functions for WGSL execution"))?,
    };
    let fn_name = module.ops[fn_op_id]
        .attributes
        .get("sym_name")
        .and_then(|a| a.as_str())
        .unwrap_or("forward")
        .to_string();
    let eval_inputs = match eval_ctx {
        Some(ctx) => ctx.get_or_init_inputs(module, fn_op_id, options.inputs.as_deref())?,
        None => Arc::new(match &options.inputs {
            Some(custom) => custom.clone(),
            None => generate_synthetic_inputs(module, Some(fn_op_id))?,
        }),
    };
    let min_time_ns = options.min_time_secs.map(|s| s * 1e9_f64).unwrap_or(0.0);
    if !min_time_ns.is_finite() {
        bail!("Invalid min_time: nanosecond conversion overflowed");
    }

    let (rep_samples, all_outputs, op_profiles, device_info) =
        crate::codegen::wgpu_runtime::benchmark_wgsl_module_with_device(
            module,
            config,
            Some(&fn_name),
            &eval_inputs,
            options.warmup,
            options.iterations,
            options.repetitions,
            min_time_ns,
            config.profile_ops,
            &options.wgpu_device,
        )?;

    let primary_output = all_outputs.first().cloned().unwrap_or_default();
    let mut result = build_benchmark_result_from_samples(
        fn_name,
        &rep_samples,
        primary_output,
        options.atol,
        options.rtol,
    );
    result.all_outputs = all_outputs;
    result.target = CodegenTarget::Wgsl;
    result.config = *config;
    result.op_profiles = op_profiles;
    result.device_uri = Some(device_info.uri);
    result.adapter_name = Some(device_info.name);
    let verification = verify_jit_benchmark_outputs(
        module,
        fn_op_id,
        &eval_inputs,
        &result.all_outputs,
        &JitVerificationConfig {
            skip_verify: options.skip_verify,
            atol: options.atol,
            rtol: options.rtol,
        },
        eval_ctx,
    )?;
    result.verification_skipped = verification.verification_skipped;
    result.verification_skip_reason = verification.verification_skip_reason;
    result.numerics_verified = verification.numerics_verified;
    result.max_abs_diff = verification.max_abs_diff;
    result.max_rel_diff = verification.max_rel_diff;
    result.worst_mismatch = verification.worst_mismatch;
    result.failure_detail = verification.failure_detail;
    Ok(result)
}

/// Builds a [`JitBenchmarkResult`] from externally measured per-repetition nanosecond sample
/// lists (used when benchmarking precompiled AOT `.so` artifacts without invoking a compiler).
pub fn build_benchmark_result_from_samples(
    function_name: String,
    rep_samples: &[Vec<f64>],
    outputs: Vec<f32>,
    atol: f32,
    rtol: f32,
) -> JitBenchmarkResult {
    let summary = aggregate_repetition_samples(rep_samples);
    JitBenchmarkResult {
        target: CodegenTarget::C,
        config: TargetConfig::default(),
        function_name,
        avg_latency_ns: summary.overall.mean_ns,
        min_latency_ns: summary.overall.min_ns,
        max_latency_ns: summary.overall.max_ns,
        p50_latency_ns: summary.overall.p50_ns,
        p90_latency_ns: summary.overall.p90_ns,
        p95_latency_ns: summary.overall.p95_ns,
        p99_latency_ns: summary.overall.p99_ns,
        stddev_ns: summary.overall.stddev_ns,
        throughput_ips: summary.overall.throughput_ips,
        iterations: summary.total_iterations,
        repetition_results: summary.repetition_results,
        repetition_aggregates: summary.repetition_aggregates,
        outputs,
        all_outputs: Vec::new(),
        verification_skipped: true,
        verification_skip_reason: Some(VerificationSkipReason::PrecompiledArtifact),
        numerics_verified: false,
        max_abs_diff: 0.0,
        max_rel_diff: 0.0,
        atol,
        rtol,
        worst_mismatch: None,
        failure_detail: None,
        op_profiles: None,
        openmp_enabled: false,
        intra_op_num_threads: Some(1),
        device_uri: None,
        adapter_name: None,
    }
}

fn parse_jit_op_profiles(module: &Module, stdout: &[u8]) -> Vec<crate::codegen::OpProfileRecord> {
    let prof_metas = crate::codegen::collect_module_profiled_ops(module);
    let stdout = String::from_utf8_lossy(stdout);
    let mut raw_op_profiles: Vec<crate::codegen::OpProfileRecord> = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("OP_PROF:") {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() >= 5
                && let (Ok(idx), Ok(calls), Ok(min_ns), Ok(avg_ns), Ok(total_ns)) = (
                    parts[0].parse::<usize>(),
                    parts[1].parse::<u64>(),
                    parts[2].parse::<f64>(),
                    parts[3].parse::<f64>(),
                    parts[4].parse::<f64>(),
                )
                && let Some(meta) = prof_metas.get(idx)
            {
                raw_op_profiles.push(crate::codegen::OpProfileRecord {
                    op_index: meta.op_index,
                    result_name: meta.result_name.clone(),
                    op_name: meta.op_name.clone(),
                    dialect: meta.dialect.clone(),
                    shape: meta.shape.clone(),
                    dtype: meta.dtype.clone(),
                    calls,
                    min_ns: min_ns.max(0.0),
                    avg_ns: avg_ns.max(0.0),
                    total_ns: total_ns.max(0.0),
                    pct_total: 0.0,
                    timing_source: None,
                });
            }
        }
    }
    crate::codegen::finalize_op_profile_records(&mut raw_op_profiles);
    raw_op_profiles
}

#[expect(clippy::too_many_arguments)]
fn emit_rust_bench_harness(
    code: &mut String,
    call_fn: &str,
    arg_lens: &[usize],
    ret_len: usize,
    warm: usize,
    iters: usize,
    reps: usize,
    min_time_ns: f64,
    profile_ops: bool,
) -> Result<()> {
    writeln!(
        code,
        "\nfn cf_read_f32_vec(file: &mut std::fs::File, len: usize) -> Vec<f32> {{"
    )?;
    writeln!(code, "    use std::io::Read;")?;
    writeln!(code, "    let mut bytes = vec![0u8; len * 4];")?;
    writeln!(code, "    if let Err(e) = file.read_exact(&mut bytes) {{")?;
    writeln!(code, "        eprintln!(\"failed to read inputs: {{e}}\");")?;
    writeln!(code, "        std::process::exit(1);")?;
    writeln!(code, "    }}")?;
    writeln!(code, "    let mut out = Vec::with_capacity(len);")?;
    writeln!(code, "    for &chunk in bytes.as_chunks::<4>().0 {{")?;
    writeln!(code, "        out.push(f32::from_ne_bytes(chunk));")?;
    writeln!(code, "    }}")?;
    writeln!(code, "    out")?;
    writeln!(code, "}}")?;
    writeln!(code, "\npub fn main() {{")?;
    writeln!(code, "    use std::io::Write;")?;
    writeln!(
        code,
        "    let args: Vec<String> = std::env::args().collect();"
    )?;
    writeln!(code, "    if args.len() < 4 {{")?;
    writeln!(code, "        eprintln!(\"missing benchmark I/O paths\");")?;
    writeln!(code, "        std::process::exit(1);")?;
    writeln!(code, "    }}")?;
    let mut call_args = Vec::with_capacity(arg_lens.len());
    if !arg_lens.is_empty() {
        writeln!(
            code,
            "    let mut in_file = match std::fs::File::open(&args[1]) {{"
        )?;
        writeln!(code, "        Ok(f) => f,")?;
        writeln!(code, "        Err(e) => {{")?;
        writeln!(
            code,
            "            eprintln!(\"failed to open inputs: {{e}}\");"
        )?;
        writeln!(code, "            std::process::exit(1);")?;
        writeln!(code, "        }}")?;
        writeln!(code, "    }};")?;
        for (idx, &len) in arg_lens.iter().enumerate() {
            writeln!(
                code,
                "    let arg_{idx}: Box<[f32; {len}]> = match cf_read_f32_vec(&mut in_file, {len})"
            )?;
            writeln!(code, "        .into_boxed_slice()")?;
            writeln!(code, "        .try_into()")?;
            writeln!(code, "    {{")?;
            writeln!(code, "        Ok(b) => b,")?;
            writeln!(code, "        Err(_) => std::process::exit(1),")?;
            writeln!(code, "    }};")?;
            call_args.push(format!("std::hint::black_box(&*arg_{idx})"));
        }
    }
    let call_expr = format!("{call_fn}({})", call_args.join(", "));
    writeln!(
        code,
        "    let sample_file = match std::fs::File::create(&args[2]) {{"
    )?;
    writeln!(code, "        Ok(f) => f,")?;
    writeln!(code, "        Err(e) => {{")?;
    writeln!(
        code,
        "            eprintln!(\"failed to create samples: {{e}}\");"
    )?;
    writeln!(code, "            std::process::exit(1);")?;
    writeln!(code, "        }}")?;
    writeln!(code, "    }};")?;
    writeln!(
        code,
        "    let mut sample_w = std::io::BufWriter::new(sample_file);"
    )?;
    writeln!(code, "    let mut captured_out: Vec<f32> = Vec::new();")?;
    writeln!(code, "    let min_time_ns: f64 = {min_time_ns:.6}_f64;")?;
    if profile_ops {
        writeln!(code, "    castforge_prof_reset(false);")?;
    }
    writeln!(code, "    for rep in 0..{reps}usize {{")?;
    writeln!(code, "        for _ in 0..{warm}usize {{")?;
    writeln!(code, "            std::hint::black_box({call_expr});")?;
    writeln!(code, "        }}")?;
    if profile_ops {
        writeln!(
            code,
            "        if rep == 0 {{ castforge_prof_reset(true); }}"
        )?;
    }
    writeln!(
        code,
        "        let mut samples: Vec<f64> = Vec::with_capacity({iters});"
    )?;
    writeln!(code, "        let rep_start = std::time::Instant::now();")?;
    writeln!(code, "        loop {{")?;
    writeln!(code, "            let t0 = std::time::Instant::now();")?;
    writeln!(
        code,
        "            let out = std::hint::black_box({call_expr});"
    )?;
    writeln!(
        code,
        "            let dt = t0.elapsed().as_secs_f64() * 1e9_f64;"
    )?;
    writeln!(code, "            samples.push(dt);")?;
    writeln!(
        code,
        "            if rep == 0 && captured_out.is_empty() {{"
    )?;
    writeln!(
        code,
        "                captured_out.extend_from_slice(&out);"
    )?;
    writeln!(code, "            }}")?;
    writeln!(
        code,
        "            let elapsed_ns = rep_start.elapsed().as_secs_f64() * 1e9_f64;"
    )?;
    writeln!(
        code,
        "            if samples.len() >= {iters}usize && \
         (min_time_ns <= 0.0 || elapsed_ns >= min_time_ns) {{"
    )?;
    writeln!(code, "                break;")?;
    writeln!(code, "            }}")?;
    writeln!(code, "        }}")?;
    if profile_ops {
        writeln!(code, "        if rep == 0 {{")?;
        writeln!(code, "            castforge_prof_dump();")?;
        writeln!(code, "            castforge_prof_reset(false);")?;
        writeln!(code, "        }}")?;
    }
    writeln!(
        code,
        "        if sample_w.write_all(&(samples.len() as u64).to_ne_bytes()).is_err() {{"
    )?;
    writeln!(code, "            std::process::exit(1);")?;
    writeln!(code, "        }}")?;
    writeln!(code, "        for s in &samples {{")?;
    writeln!(
        code,
        "            if sample_w.write_all(&s.to_ne_bytes()).is_err() {{"
    )?;
    writeln!(code, "                std::process::exit(1);")?;
    writeln!(code, "            }}")?;
    writeln!(code, "        }}")?;
    writeln!(code, "    }}")?;
    writeln!(
        code,
        "    if sample_w.flush().is_err() {{ std::process::exit(1); }}"
    )?;
    writeln!(
        code,
        "    let out_file = match std::fs::File::create(&args[3]) {{"
    )?;
    writeln!(code, "        Ok(f) => f,")?;
    writeln!(code, "        Err(_) => std::process::exit(1),")?;
    writeln!(code, "    }};")?;
    writeln!(
        code,
        "    let mut out_w = std::io::BufWriter::new(out_file);"
    )?;
    writeln!(code, "    if captured_out.len() != {ret_len}usize {{")?;
    writeln!(
        code,
        "        captured_out.resize({ret_len}usize, 0.0_f32);"
    )?;
    writeln!(code, "    }}")?;
    writeln!(code, "    for v in &captured_out {{")?;
    writeln!(
        code,
        "        if out_w.write_all(&v.to_ne_bytes()).is_err() {{"
    )?;
    writeln!(code, "            std::process::exit(1);")?;
    writeln!(code, "        }}")?;
    writeln!(code, "    }}")?;
    writeln!(
        code,
        "    if out_w.flush().is_err() {{ std::process::exit(1); }}"
    )?;
    writeln!(code, "}}")?;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn emit_c_bench_harness(
    full_c: &mut String,
    call_fn: &str,
    arg_lens: &[usize],
    ret_len: usize,
    warm: usize,
    iters: usize,
    reps: usize,
    min_time_ns: f64,
    profile_ops: bool,
) -> Result<()> {
    writeln!(
        full_c,
        "\nstatic double cf_elapsed_ns(struct timespec a, struct timespec b) {{"
    )?;
    writeln!(
        full_c,
        "    return (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);"
    )?;
    writeln!(full_c, "}}")?;
    writeln!(full_c, "\nint main(int argc, char** argv) {{")?;
    writeln!(full_c, "    if (argc < 4) return 1;")?;
    let mut call_args = Vec::with_capacity(arg_lens.len() + 1);
    if !arg_lens.is_empty() {
        writeln!(full_c, "    FILE* in_fp = fopen(argv[1], \"rb\");")?;
        writeln!(full_c, "    if (!in_fp) return 1;")?;
        for (idx, &len) in arg_lens.iter().enumerate() {
            let alloc_len = len.max(1);
            writeln!(
                full_c,
                "    float* arg_{idx} = (float*)malloc((size_t){alloc_len}u * sizeof(float));"
            )?;
            writeln!(full_c, "    if (!arg_{idx}) {{ fclose(in_fp); return 1; }}")?;
            if len > 0 {
                writeln!(
                    full_c,
                    "    if (fread(arg_{idx}, sizeof(float), (size_t){len}u, in_fp) != \
                     (size_t){len}u) {{"
                )?;
                writeln!(full_c, "        fclose(in_fp); return 1;")?;
                writeln!(full_c, "    }}")?;
            }
            call_args.push(format!("arg_{idx}"));
        }
        writeln!(full_c, "    fclose(in_fp);")?;
    }
    let out_alloc_len = ret_len.max(1);
    writeln!(
        full_c,
        "    float* out_buf = (float*)calloc((size_t){out_alloc_len}u, sizeof(float));"
    )?;
    writeln!(full_c, "    if (!out_buf) return 1;")?;
    call_args.push("out_buf".to_string());
    let call_stmt = format!("{call_fn}({});", call_args.join(", "));

    writeln!(full_c, "    FILE* sample_fp = fopen(argv[2], \"wb\");")?;
    writeln!(full_c, "    if (!sample_fp) return 1;")?;
    writeln!(full_c, "    const double min_time_ns = {min_time_ns:.6};")?;
    writeln!(
        full_c,
        "    size_t cap = (size_t){iters}u > 64u ? (size_t){iters}u : 64u;"
    )?;
    writeln!(
        full_c,
        "    double* samples = (double*)malloc(cap * sizeof(double));"
    )?;
    writeln!(
        full_c,
        "    if (!samples) {{ fclose(sample_fp); return 1; }}"
    )?;
    if profile_ops {
        writeln!(full_c, "    castforge_prof_reset(0);")?;
    }
    writeln!(
        full_c,
        "    for (size_t rep = 0; rep < (size_t){reps}u; ++rep) {{"
    )?;
    writeln!(
        full_c,
        "        for (size_t w = 0; w < (size_t){warm}u; ++w) {{"
    )?;
    writeln!(full_c, "            {call_stmt}")?;
    writeln!(full_c, "        }}")?;
    if profile_ops {
        writeln!(full_c, "        if (rep == 0u) castforge_prof_reset(1);")?;
    }
    writeln!(full_c, "        size_t count = 0;")?;
    writeln!(full_c, "        struct timespec rep_start;")?;
    writeln!(
        full_c,
        "        clock_gettime(CLOCK_MONOTONIC, &rep_start);"
    )?;
    writeln!(full_c, "        for (;;) {{")?;
    writeln!(full_c, "            struct timespec t0, t1;")?;
    writeln!(full_c, "            clock_gettime(CLOCK_MONOTONIC, &t0);")?;
    writeln!(full_c, "            {call_stmt}")?;
    writeln!(full_c, "            clock_gettime(CLOCK_MONOTONIC, &t1);")?;
    writeln!(full_c, "            if (count == cap) {{")?;
    writeln!(full_c, "                size_t new_cap = cap * 2u;")?;
    writeln!(
        full_c,
        "                double* tmp = (double*)realloc(samples, new_cap * sizeof(double));"
    )?;
    writeln!(
        full_c,
        "                if (!tmp) {{ free(samples); fclose(sample_fp); return 1; }}"
    )?;
    writeln!(full_c, "                samples = tmp;")?;
    writeln!(full_c, "                cap = new_cap;")?;
    writeln!(full_c, "            }}")?;
    writeln!(
        full_c,
        "            samples[count++] = cf_elapsed_ns(t0, t1);"
    )?;
    writeln!(
        full_c,
        "            double elapsed_ns = cf_elapsed_ns(rep_start, t1);"
    )?;
    writeln!(
        full_c,
        "            if (count >= (size_t){iters}u && \
         (min_time_ns <= 0.0 || elapsed_ns >= min_time_ns)) break;"
    )?;
    writeln!(full_c, "        }}")?;
    if profile_ops {
        writeln!(full_c, "        if (rep == 0u) {{")?;
        writeln!(full_c, "            castforge_prof_dump();")?;
        writeln!(full_c, "            castforge_prof_reset(0);")?;
        writeln!(full_c, "        }}")?;
    }
    writeln!(full_c, "        uint64_t n64 = (uint64_t)count;")?;
    writeln!(
        full_c,
        "        if (fwrite(&n64, sizeof(uint64_t), 1u, sample_fp) != 1u) return 1;"
    )?;
    writeln!(
        full_c,
        "        if (fwrite(samples, sizeof(double), count, sample_fp) != count) {{"
    )?;
    writeln!(full_c, "            return 1;")?;
    writeln!(full_c, "        }}")?;
    writeln!(full_c, "    }}")?;
    writeln!(full_c, "    free(samples);")?;
    writeln!(full_c, "    fclose(sample_fp);")?;
    writeln!(full_c, "    FILE* out_fp = fopen(argv[3], \"wb\");")?;
    writeln!(full_c, "    if (!out_fp) return 1;")?;
    if ret_len > 0 {
        writeln!(
            full_c,
            "    if (fwrite(out_buf, sizeof(float), (size_t){ret_len}u, out_fp) != \
             (size_t){ret_len}u) {{"
        )?;
        writeln!(full_c, "        fclose(out_fp); return 1;")?;
        writeln!(full_c, "    }}")?;
    }
    writeln!(full_c, "    fclose(out_fp);")?;
    for idx in 0..arg_lens.len() {
        writeln!(full_c, "    free(arg_{idx});")?;
    }
    writeln!(full_c, "    free(out_buf);")?;
    writeln!(full_c, "    return 0;")?;
    writeln!(full_c, "}}")?;
    Ok(())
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
    autotune_module_jit_with_fallback(
        module,
        roofline,
        top_k_empirically,
        false,
        CodegenTarget::Rust,
        None,
    )
}

/// Configuration options for [`autotune_module_jit_with_options`].
#[derive(Debug, Clone)]
pub struct JitAutotuneOptions<'a> {
    /// Number of top analytical candidates to empirically benchmark.
    pub top_k_empirically: usize,
    /// Permit falling back to analytical estimates when all JIT candidates fail.
    pub allow_analytical_fallback: bool,
    /// Native CPU JIT target (`CodegenTarget::Rust` or `CodegenTarget::C`).
    pub target: CodegenTarget,
    /// Optional persistent JSONL tuning database path for caching and resuming measurements.
    pub tuning_db_path: Option<&'a Path>,
    /// Reuse cached `JitCompileFailed` tuning database entries instead of retrying them.
    pub cache_compile_failures: bool,
    /// Number of parallel worker threads used to compile uncached JIT candidates (`>= 1`).
    pub jobs: usize,
    /// Optional custom schedule search space (defaults to [`AutotuneSearchSpace::default`]).
    pub search_space: Option<&'a AutotuneSearchSpace>,
    /// Optional persistent disk cache directory (falls back to `CASTFORGE_CACHE_DIR` or platform
    /// default cache directory).
    pub cache_dir: Option<PathBuf>,
    /// Disable persistent disk caching for this run (ignores `cache_dir`, `CASTFORGE_CACHE_DIR`,
    /// and platform defaults).
    pub no_cache: bool,
    /// Device selection and CPU-fallback policy when auto-tuning the `wgsl` target.
    pub wgpu_device: crate::codegen::WgpuDeviceOptions,
}

impl Default for JitAutotuneOptions<'_> {
    fn default() -> Self {
        Self {
            top_k_empirically: 5,
            allow_analytical_fallback: false,
            target: CodegenTarget::Rust,
            tuning_db_path: None,
            cache_compile_failures: false,
            jobs: 1,
            search_space: None,
            cache_dir: None,
            no_cache: false,
            wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
        }
    }
}

/// Runs Roofline analytical schedule search followed by hardware-in-the-loop native JIT
/// compilation and empirical timing of the top `top_k_empirically` candidate schedules for
/// `target` (`CodegenTarget::Rust` or `CodegenTarget::C`), with optional analytical fallback
/// and optional persistent JSONL tuning database caching/resume at `tuning_db_path`.
pub fn autotune_module_jit_with_fallback(
    module: &Module,
    roofline: &HardwareRoofline,
    top_k_empirically: usize,
    allow_analytical_fallback: bool,
    target: CodegenTarget,
    tuning_db_path: Option<&Path>,
) -> Result<AutotuneReport> {
    let options = JitAutotuneOptions {
        top_k_empirically,
        allow_analytical_fallback,
        target,
        tuning_db_path,
        ..JitAutotuneOptions::default()
    };
    autotune_module_jit_with_options(module, roofline, &options)
}

/// Runs Roofline analytical schedule search followed by hardware-in-the-loop native JIT
/// compilation and empirical timing according to [`JitAutotuneOptions`].
pub fn autotune_module_jit_with_options(
    module: &Module,
    roofline: &HardwareRoofline,
    options: &JitAutotuneOptions<'_>,
) -> Result<AutotuneReport> {
    let bench_opts = JitBenchmarkOptions {
        warmup: 3,
        iterations: 15,
        cache_dir: options.cache_dir.clone(),
        no_cache: options.no_cache,
        wgpu_device: options.wgpu_device.clone(),
        ..JitBenchmarkOptions::default()
    };
    let eval_ctx = AutotuneEvalContext::new();
    autotune_module_jit_with_context(module, roofline, options, &bench_opts, &eval_ctx)
}

fn autotune_module_jit_with_context(
    module: &Module,
    roofline: &HardwareRoofline,
    options: &JitAutotuneOptions<'_>,
    bench_opts: &JitBenchmarkOptions,
    eval_ctx: &AutotuneEvalContext,
) -> Result<AutotuneReport> {
    match options.target {
        CodegenTarget::Rust | CodegenTarget::C | CodegenTarget::Wgsl => {}
        CodegenTarget::Cuda | CodegenTarget::Msl | CodegenTarget::Hip | CodegenTarget::OpenCl => {
            return Err(crate::codegen::wgpu_runtime::emit_only_gpu_target_error(
                options.target.as_str(),
            ));
        }
    }
    let default_dev = crate::codegen::WgpuDeviceOptions::default();
    let merge_dev = bench_opts.wgpu_device == default_dev && options.wgpu_device != default_dev;
    let merge_cache_dir = bench_opts.cache_dir.is_none() && options.cache_dir.is_some();
    let merge_no_cache = !bench_opts.no_cache && options.no_cache;
    let merged_bench_opts;
    let effective_bench_opts = if merge_dev || merge_cache_dir || merge_no_cache {
        merged_bench_opts = JitBenchmarkOptions {
            wgpu_device: if merge_dev {
                options.wgpu_device.clone()
            } else {
                bench_opts.wgpu_device.clone()
            },
            cache_dir: if merge_cache_dir {
                options.cache_dir.clone()
            } else {
                bench_opts.cache_dir.clone()
            },
            no_cache: bench_opts.no_cache || options.no_cache,
            ..bench_opts.clone()
        };
        &merged_bench_opts
    } else {
        bench_opts
    };
    if options.target == CodegenTarget::Wgsl {
        let mut wgsl_opts = options.clone();
        wgsl_opts.jobs = 1;
        return autotune_module_jit_with_phases(
            module,
            roofline,
            &wgsl_opts,
            |_cfg| Ok(()),
            |cfg, ()| {
                benchmark_wgsl_jit_result_with_context(
                    module,
                    cfg,
                    effective_bench_opts,
                    Some(eval_ctx),
                )
            },
        );
    }
    autotune_module_jit_with_phases(
        module,
        roofline,
        options,
        |cfg| {
            compile_jit_benchmark_with_context(
                module,
                options.target,
                cfg,
                effective_bench_opts,
                Some(eval_ctx),
            )
        },
        |_cfg, compiled| {
            execute_compiled_jit_benchmark_with_context(module, compiled, Some(eval_ctx))
        },
    )
}

struct JitCacheContext<'a> {
    tuning_db_path: Option<&'a Path>,
    workload_hash: &'a str,
    target: CodegenTarget,
    roofline: &'a HardwareRoofline,
    cache_compile_failures: bool,
}

fn find_usable_cached(
    db: &TuningDatabase,
    ctx: &JitCacheContext<'_>,
    config: &TargetConfig,
) -> Option<(AutotuneCandidateStatus, Option<f64>)> {
    let cached = db.find_cached(ctx.workload_hash, ctx.target, ctx.roofline, config)?;
    let skip_compile_failure = !ctx.cache_compile_failures
        && matches!(
            cached.status,
            AutotuneCandidateStatus::JitCompileFailed { .. }
        );
    (!skip_compile_failure).then(|| (cached.status.clone(), cached.min_latency_ns))
}

fn record_measurement(
    db: &mut TuningDatabase,
    ctx: &JitCacheContext<'_>,
    config: &TargetConfig,
    outcome: Result<JitBenchmarkResult>,
) -> Result<(AutotuneCandidateStatus, Option<f64>)> {
    let (status, min_latency_ns, avg_latency_ns) = match outcome {
        Ok(bench) if bench.numerics_verified => (
            AutotuneCandidateStatus::JitVerified,
            Some(bench.min_latency_ns.max(0.1)),
            Some(bench.avg_latency_ns.max(0.1)),
        ),
        Ok(bench) => (
            AutotuneCandidateStatus::JitNumericFailed {
                reason: bench.format_failure(),
            },
            Some(bench.min_latency_ns.max(0.1)),
            Some(bench.avg_latency_ns.max(0.1)),
        ),
        Err(err) => (
            AutotuneCandidateStatus::JitCompileFailed {
                reason: err.to_string(),
            },
            None,
            None,
        ),
    };

    let record = TuningRecord {
        schema_version: TUNING_RECORD_SCHEMA_VERSION,
        workload_hash: ctx.workload_hash.to_string(),
        target: ctx.target,
        roofline: *ctx.roofline,
        config: *config,
        min_latency_ns,
        avg_latency_ns,
        status: status.clone(),
        recorded_at_unix_s: current_unix_timestamp_s(),
    };
    if let Some(db_path) = ctx.tuning_db_path {
        TuningDatabase::append_record_to_path(db_path, &record)?;
    }
    db.push(record);
    Ok((status, min_latency_ns))
}

fn measure_or_load_cached_phases<A, B, E>(
    db: &mut TuningDatabase,
    ctx: &JitCacheContext<'_>,
    config: &TargetConfig,
    builder: &B,
    executor: &mut E,
) -> Result<(AutotuneCandidateStatus, Option<f64>)>
where
    B: Fn(&TargetConfig) -> Result<A>,
    E: FnMut(&TargetConfig, A) -> Result<JitBenchmarkResult>,
{
    if let Some(cached) = find_usable_cached(db, ctx, config) {
        return Ok(cached);
    }
    let outcome = match builder(config) {
        Ok(artifact) => executor(config, artifact),
        Err(err) => Err(err),
    };
    record_measurement(db, ctx, config, outcome)
}

fn build_wgsl_autotune_report(
    module: &Module,
    roofline: &HardwareRoofline,
    base_cost: &crate::codegen::ModuleCostReport,
) -> AutotuneReport {
    let (max_m, max_n, max_k) = dominant_gemm_dims(module);
    let baseline_cfg = TargetConfig::default();
    let baseline_cand = score_candidate(
        &baseline_cfg,
        base_cost.total_flops,
        base_cost.total_memory_traffic_bytes,
        (max_m, max_n, max_k),
        roofline,
        None,
    );
    let baseline_ns = baseline_cand.estimated_latency_ns.max(1e-6);

    let wg_sizes: [u32; 5] = [64, 32, 128, 256, 16];
    let mut candidates = Vec::with_capacity(wg_sizes.len());
    for wg in wg_sizes {
        let cfg = TargetConfig {
            wgsl_workgroup_size: wg,
            ..TargetConfig::default()
        };
        let mut cand = score_candidate(
            &cfg,
            base_cost.total_flops,
            base_cost.total_memory_traffic_bytes,
            (max_m, max_n, max_k),
            roofline,
            Some(baseline_ns),
        );
        cand.label = format!("wgsl_workgroup_size={wg}");
        candidates.push(cand);
    }

    let total_evaluated = candidates.len();
    let best = candidates.first().cloned().unwrap_or(baseline_cand);
    AutotuneReport {
        roofline: *roofline,
        baseline_latency_ns: baseline_ns,
        best,
        candidates,
        total_evaluated,
    }
}

fn autotune_module_jit_with_phases<A, B, E>(
    module: &Module,
    roofline: &HardwareRoofline,
    options: &JitAutotuneOptions<'_>,
    builder: B,
    mut executor: E,
) -> Result<AutotuneReport>
where
    A: Send,
    B: Fn(&TargetConfig) -> Result<A> + Sync,
    E: FnMut(&TargetConfig, A) -> Result<JitBenchmarkResult>,
{
    if options.jobs == 0 {
        bail!("Invalid jobs `0`: worker count must be >= 1");
    }
    let default_space = AutotuneSearchSpace::default();
    let search_space = options.search_space.unwrap_or(&default_space);
    search_space.validate()?;

    let workload_hash = compute_workload_hash(module);
    let mut db = match options.tuning_db_path {
        Some(path) => TuningDatabase::load_or_create_empty(path)?,
        None => TuningDatabase::new(),
    };
    let cache_ctx = JitCacheContext {
        tuning_db_path: options.tuning_db_path,
        workload_hash: &workload_hash,
        target: options.target,
        roofline,
        cache_compile_failures: options.cache_compile_failures,
    };

    let base_cost = analyze_module_cost_with_roofline(module, roofline);
    let flops = base_cost.total_flops.max(1) as f64;
    let mut report = if options.target == CodegenTarget::Wgsl {
        build_wgsl_autotune_report(module, roofline, &base_cost)
    } else {
        autotune_module_with_search_space(module, roofline, search_space)
    };

    let baseline_cfg = TargetConfig::default();
    let (base_status, base_min_ns) =
        measure_or_load_cached_phases(&mut db, &cache_ctx, &baseline_cfg, &builder, &mut executor)?;
    let base_ns = match (base_status, base_min_ns) {
        (AutotuneCandidateStatus::JitVerified, Some(min_ns)) => {
            let measured = min_ns.max(0.1);
            report.baseline_latency_ns = measured;
            measured
        }
        (AutotuneCandidateStatus::JitNumericFailed { reason }, _)
            if !options.allow_analytical_fallback =>
        {
            bail!(
                "Baseline JIT {reason}; pass --allow-analytical-fallback to accept analytical \
                 estimates"
            );
        }
        (AutotuneCandidateStatus::JitCompileFailed { reason }, _)
            if !options.allow_analytical_fallback =>
        {
            bail!("{reason}");
        }
        _ => {
            // Keep analytical baseline latency when fallback is explicitly allowed.
            report.baseline_latency_ns.max(0.1)
        }
    };

    let k_count = options
        .top_k_empirically
        .max(1)
        .min(report.candidates.len());

    // Phase 1: Check persistent TuningDatabase before dispatching any compile workers.
    // Deduplicate identical uncached TargetConfigs so duplicate API inputs compile/record once.
    let mut cached_results: Vec<Option<(AutotuneCandidateStatus, Option<f64>)>> =
        vec![None; k_count];
    let mut dup_of: Vec<Option<usize>> = vec![None; k_count];
    let mut uncached_jobs: Vec<(usize, TargetConfig)> = Vec::new();
    for (idx, cand) in report.candidates.iter().take(k_count).enumerate() {
        if let Some(hit) = find_usable_cached(&db, &cache_ctx, &cand.config) {
            cached_results[idx] = Some(hit);
        } else if let Some(&(prev_idx, _)) = uncached_jobs.iter().find(|(_, c)| *c == cand.config) {
            dup_of[idx] = Some(prev_idx);
        } else {
            uncached_jobs.push((idx, cand.config));
        }
    }

    // Phase 2: Compile all uncached candidates across a bounded `std::thread::scope` worker pool.
    let mut built_artifacts: Vec<Option<Result<A>>> = (0..k_count).map(|_| None).collect();
    let worker_count = options.jobs.min(uncached_jobs.len());
    if worker_count <= 1 {
        for &(cand_idx, cfg) in &uncached_jobs {
            built_artifacts[cand_idx] = Some(builder(&cfg));
        }
    } else {
        let next_job = AtomicUsize::new(0);
        let (tx, rx) = mpsc::channel::<(usize, Result<A>)>();
        std::thread::scope(|scope| {
            let jobs_ref = &uncached_jobs;
            let next_ref = &next_job;
            let builder_ref = &builder;
            for _ in 0..worker_count {
                let worker_tx = tx.clone();
                scope.spawn(move || {
                    loop {
                        let job_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if job_idx >= jobs_ref.len() {
                            break;
                        }
                        let (cand_idx, cfg) = jobs_ref[job_idx];
                        let built = builder_ref(&cfg);
                        if worker_tx.send((cand_idx, built)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for (cand_idx, built) in rx {
                built_artifacts[cand_idx] = Some(built);
            }
        });
    }

    // Phase 3: Execute and verify each compiled binary strictly serially in deterministic order.
    let mut measured_results: Vec<Option<(AutotuneCandidateStatus, Option<f64>)>> =
        vec![None; k_count];
    let mut verified_count = 0usize;
    for idx in 0..k_count {
        let (status, min_ns) = if let Some(hit) = cached_results[idx].take() {
            hit
        } else if let Some(prev_idx) = dup_of[idx] {
            measured_results[prev_idx].clone().unwrap_or_else(|| {
                (
                    AutotuneCandidateStatus::JitCompileFailed {
                        reason: format!("Missing deduplicated result for candidate #{prev_idx}"),
                    },
                    None,
                )
            })
        } else {
            let cfg = report.candidates[idx].config;
            let built = built_artifacts[idx].take().unwrap_or_else(|| {
                Err(anyhow!(
                    "Missing compiled JIT artifact for candidate #{idx}"
                ))
            });
            let outcome = match built {
                Ok(artifact) => executor(&cfg, artifact),
                Err(err) => Err(err),
            };
            let measured = record_measurement(&mut db, &cache_ctx, &cfg, outcome)?;
            measured_results[idx] = Some(measured.clone());
            measured
        };
        let cand = &mut report.candidates[idx];
        match (status, min_ns) {
            (AutotuneCandidateStatus::JitVerified, Some(min_latency)) => {
                let measured_ns = min_latency.max(0.1);
                cand.estimated_latency_ns = measured_ns;
                cand.effective_gflops = flops / measured_ns;
                cand.speedup_over_baseline = base_ns / measured_ns;
                cand.status = AutotuneCandidateStatus::JitVerified;
                verified_count += 1;
            }
            (other_status, _) => {
                cand.status = other_status;
            }
        }
    }

    if k_count > 0 && verified_count == 0 && !options.allow_analytical_fallback {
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

    fn measure_or_load_cached<F>(
        db: &mut TuningDatabase,
        ctx: &JitCacheContext<'_>,
        config: &TargetConfig,
        runner: &mut F,
    ) -> Result<(AutotuneCandidateStatus, Option<f64>)>
    where
        F: FnMut(&TargetConfig) -> Result<JitBenchmarkResult>,
    {
        measure_or_load_cached_phases(db, ctx, config, &|_| Ok(()), &mut |cfg, ()| runner(cfg))
    }

    fn autotune_module_jit_with_runner<F>(
        module: &Module,
        roofline: &HardwareRoofline,
        options: &JitAutotuneOptions<'_>,
        mut runner: F,
    ) -> Result<AutotuneReport>
    where
        F: FnMut(&TargetConfig) -> Result<JitBenchmarkResult>,
    {
        autotune_module_jit_with_phases(
            module,
            roofline,
            options,
            |_| Ok(()),
            |cfg, ()| runner(cfg),
        )
    }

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
        let avg_latency_ns = min_latency_ns + 1.0;
        let throughput_ips = 1e9 / avg_latency_ns;
        let rep = JitRepetitionResult {
            repetition: 0,
            iterations: 5,
            min_latency_ns,
            max_latency_ns: min_latency_ns + 2.0,
            avg_latency_ns,
            p50_latency_ns: avg_latency_ns,
            p90_latency_ns: min_latency_ns + 1.8,
            p95_latency_ns: min_latency_ns + 1.9,
            p99_latency_ns: min_latency_ns + 2.0,
            stddev_ns: 0.5,
            throughput_ips,
        };
        let repetition_aggregates = compute_repetition_aggregates(std::slice::from_ref(&rep));
        JitBenchmarkResult {
            target: CodegenTarget::Rust,
            config: *cfg,
            function_name: "forward".to_string(),
            avg_latency_ns,
            min_latency_ns,
            max_latency_ns: rep.max_latency_ns,
            p50_latency_ns: rep.p50_latency_ns,
            p90_latency_ns: rep.p90_latency_ns,
            p95_latency_ns: rep.p95_latency_ns,
            p99_latency_ns: rep.p99_latency_ns,
            stddev_ns: rep.stddev_ns,
            throughput_ips,
            iterations: 5,
            repetition_results: vec![rep],
            repetition_aggregates,
            outputs: vec![0.0; 16],
            all_outputs: Vec::new(),
            verification_skipped: false,
            verification_skip_reason: None,
            numerics_verified,
            max_abs_diff,
            max_rel_diff: 0.0,
            atol: 1e-3,
            rtol: 0.0,
            worst_mismatch: None,
            failure_detail: None,
            op_profiles: None,
            openmp_enabled: false,
            intra_op_num_threads: Some(1),
            device_uri: None,
            adapter_name: None,
        }
    }

    #[test]
    fn test_autotune_jit_records_failures_and_ranks_verified_first() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let mut call_idx = 0usize;

        let report = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 3,
                allow_analytical_fallback: false,
                target: CodegenTarget::Rust,
                tuning_db_path: None,
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                let idx = call_idx;
                call_idx += 1;
                match idx {
                    0 => Ok(fake_bench(cfg, 100.0, true, 0.0)), // baseline
                    1 => Err(anyhow!("rustc failed on candidate 1")),
                    2 => Ok(fake_bench(cfg, 20.0, false, 2.5e-2)),
                    _ => Ok(fake_bench(cfg, 25.0, true, 1e-6)),
                }
            },
        )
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
        let err = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                allow_analytical_fallback: false,
                target: CodegenTarget::Rust,
                tuning_db_path: None,
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                let idx = call_idx;
                call_idx += 1;
                match idx {
                    0 => Ok(fake_bench(cfg, 100.0, true, 0.0)),
                    1 => Err(anyhow!("compile failure")),
                    _ => Ok(fake_bench(cfg, 10.0, false, f32::INFINITY)),
                }
            },
        )
        .expect_err("all failed must return error");
        let msg = err.to_string();
        assert!(
            msg.contains("All 2 JIT autotune candidates failed"),
            "{msg}"
        );
        assert!(msg.contains("compile failure"), "{msg}");
        assert!(msg.contains("num-err"), "{msg}");

        let mut fb_idx = 0usize;
        let fb_report = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                allow_analytical_fallback: true,
                target: CodegenTarget::Rust,
                tuning_db_path: None,
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                let idx = fb_idx;
                fb_idx += 1;
                match idx {
                    0 => Ok(fake_bench(cfg, 100.0, true, 0.0)),
                    1 => Err(anyhow!("compile failure")),
                    _ => Ok(fake_bench(cfg, 10.0, false, 0.5)),
                }
            },
        )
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
            ..JitBenchmarkOptions::default()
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

    fn temp_tuning_db_path(tag: &str) -> PathBuf {
        let dir = create_secure_temp_dir(tag).expect("create secure temp dir");
        dir.join("tuning_records.jsonl")
    }

    #[test]
    fn test_tuning_db_roundtrip_best_selection_and_malformed_rejection() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let clean_hash = compute_workload_hash(&module);

        // Stamping schedule attributes must not change compute_workload_hash.
        let mut stamped = module.clone();
        let tiled_cfg = TargetConfig {
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            loop_order: GemmLoopOrder::Mkn,
            vectorize: true,
            ..TargetConfig::default()
        };
        apply_schedule_to_module(&mut stamped, &tiled_cfg);
        assert_eq!(clean_hash, compute_workload_hash(&stamped));

        let db_path = temp_tuning_db_path("castforge_tdb_rt");
        let slow_cfg = TargetConfig::default();
        let fast_cfg = TargetConfig {
            loop_order: GemmLoopOrder::Mkn,
            vectorize: true,
            ..TargetConfig::default()
        };
        let failed_cfg = TargetConfig {
            loop_order: GemmLoopOrder::Nkm,
            ..TargetConfig::default()
        };
        let records = [
            TuningRecord {
                schema_version: TUNING_RECORD_SCHEMA_VERSION,
                workload_hash: clean_hash.clone(),
                target: CodegenTarget::Rust,
                roofline: HardwareRoofline::default(),
                config: slow_cfg,
                min_latency_ns: Some(90.0),
                avg_latency_ns: Some(95.0),
                status: AutotuneCandidateStatus::JitVerified,
                recorded_at_unix_s: 1_700_000_001,
            },
            TuningRecord {
                schema_version: TUNING_RECORD_SCHEMA_VERSION,
                workload_hash: clean_hash.clone(),
                target: CodegenTarget::Rust,
                roofline: HardwareRoofline::default(),
                config: failed_cfg,
                min_latency_ns: Some(1.0),
                avg_latency_ns: Some(1.0),
                status: AutotuneCandidateStatus::JitNumericFailed {
                    reason: "bad numerics".to_string(),
                },
                recorded_at_unix_s: 1_700_000_002,
            },
            TuningRecord {
                schema_version: TUNING_RECORD_SCHEMA_VERSION,
                workload_hash: clean_hash.clone(),
                target: CodegenTarget::Rust,
                roofline: HardwareRoofline::default(),
                config: fast_cfg,
                min_latency_ns: Some(25.0),
                avg_latency_ns: Some(28.0),
                status: AutotuneCandidateStatus::JitVerified,
                recorded_at_unix_s: 1_700_000_003,
            },
            TuningRecord {
                schema_version: TUNING_RECORD_SCHEMA_VERSION,
                workload_hash: clean_hash.clone(),
                target: CodegenTarget::C,
                roofline: HardwareRoofline::default(),
                config: tiled_cfg,
                min_latency_ns: Some(10.0),
                avg_latency_ns: Some(12.0),
                status: AutotuneCandidateStatus::JitVerified,
                recorded_at_unix_s: 1_700_000_004,
            },
        ];
        for rec in &records {
            TuningDatabase::append_record_to_path(&db_path, rec).expect("append record");
        }

        let loaded = TuningDatabase::load_from_path(&db_path).expect("load db");
        assert_eq!(loaded.records().len(), 4);
        let default_rf = HardwareRoofline::default();
        assert_eq!(
            loaded
                .lookup_best_verified_for_module(&module, CodegenTarget::Rust, &default_rf)
                .expect("best rust"),
            fast_cfg
        );
        assert_eq!(
            loaded
                .lookup_best_verified_for_module(&module, CodegenTarget::C, &default_rf)
                .expect("best c"),
            tiled_cfg
        );
        let miss = loaded
            .lookup_best_verified_for_module(&module, CodegenTarget::Wgsl, &default_rf)
            .expect_err("wgsl miss");
        let miss_msg = miss.to_string();
        assert!(miss_msg.contains(&clean_hash), "{miss_msg}");
        assert!(miss_msg.contains("wgsl"), "{miss_msg}");
        assert!(miss_msg.contains("1000.0 GFLOP/s"), "{miss_msg}");

        // Malformed line produces a 1-based line-numbered error.
        let valid_line = serde_json::to_string(&records[0]).expect("serialize");
        let bad_jsonl = format!("{valid_line}\n{{not-valid-json\n");
        let err = TuningDatabase::parse_jsonl(&bad_jsonl, "broken.jsonl")
            .expect_err("malformed line must fail");
        let err_msg = err.to_string();
        assert!(err_msg.contains("broken.jsonl"), "{err_msg}");
        assert!(err_msg.contains("line 2"), "{err_msg}");

        // Unsupported schema_version is rejected with line number.
        let mut bad_ver = records[0].clone();
        bad_ver.schema_version = 99;
        let bad_ver_line = serde_json::to_string(&bad_ver).expect("serialize bad ver");
        let err_ver = TuningDatabase::parse_jsonl(&bad_ver_line, "ver.jsonl")
            .expect_err("unsupported schema_version must fail");
        assert!(err_ver.to_string().contains("line 1"));
        assert!(err_ver.to_string().contains("schema_version 99"));

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_autotune_jit_tuning_db_resume_and_top_k_expansion() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let db_path = temp_tuning_db_path("castforge_tdb_resume");

        // Run 1: top_k = 2 -> benchmarks baseline + 2 candidates (3 runner calls).
        let mut run1_calls = 0usize;
        let report1 = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                allow_analytical_fallback: false,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                let idx = run1_calls;
                run1_calls += 1;
                let lat = match idx {
                    0 => 100.0, // baseline
                    1 => 40.0,
                    _ => 20.0,
                };
                Ok(JitBenchmarkResult {
                    target: CodegenTarget::C,
                    ..fake_bench(cfg, lat, true, 1e-6)
                })
            },
        )
        .expect("run1 succeeds");
        assert_eq!(run1_calls, 3);
        let db_after_run1 = TuningDatabase::load_from_path(&db_path).expect("load after run1");
        assert_eq!(db_after_run1.records().len(), 3);

        // Run 2: same top_k = 2 -> 0 runner calls, identical ranked report.
        let mut run2_calls = 0usize;
        let report2 = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                allow_analytical_fallback: false,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |_cfg| {
                run2_calls += 1;
                bail!("runner must not be invoked on full cache hit")
            },
        )
        .expect("run2 succeeds from cache");
        assert_eq!(run2_calls, 0);
        assert_eq!(report1.baseline_latency_ns, report2.baseline_latency_ns);
        assert_eq!(report1.best.config, report2.best.config);
        assert_eq!(
            report1.best.estimated_latency_ns,
            report2.best.estimated_latency_ns
        );

        // Run 3: larger top_k = 4 -> benchmarks only the 2 newly added candidates.
        let mut run3_calls = 0usize;
        let report3 = autotune_module_jit_with_runner(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 4,
                allow_analytical_fallback: false,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                run3_calls += 1;
                let lat = if run3_calls == 1 { 15.0 } else { 50.0 };
                Ok(JitBenchmarkResult {
                    target: CodegenTarget::C,
                    ..fake_bench(cfg, lat, true, 1e-6)
                })
            },
        )
        .expect("run3 succeeds");
        assert_eq!(run3_calls, 2);
        assert_eq!(report3.best.estimated_latency_ns, 15.0);
        let db_after_run3 = TuningDatabase::load_from_path(&db_path).expect("load after run3");
        assert_eq!(db_after_run3.records().len(), 5);

        // AutotuneScheduleTranslator loads the best C schedule from the DB.
        let mut translator = AutotuneScheduleTranslator {
            roofline,
            tuning_records: Some(db_path.clone()),
            target: Some(CodegenTarget::C),
        };
        use crate::ir::Translator;
        let out = translator
            .translate(crate::ir::Payload::from_ir(module))
            .expect("translator lookup");
        let stamped_mod = out.into_ir().expect("ir payload");
        let expected_order = report3.best.config.loop_order.as_str();
        let has_order = stamped_mod.live_ops().into_iter().any(|op_id| {
            stamped_mod.ops[op_id]
                .attributes
                .get("loop_order")
                .and_then(|a| a.as_str())
                == Some(expected_order)
        });
        assert!(has_order, "expected stamped loop_order={expected_order}");

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_measure_or_load_cached_retries_compile_failures_by_default() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let workload_hash = compute_workload_hash(&module);
        let db_path = temp_tuning_db_path("castforge_tdb_retry_compile");

        let compile_fail_cfg = TargetConfig {
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            ..TargetConfig::default()
        };
        let numeric_fail_cfg = TargetConfig {
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            ..TargetConfig::default()
        };

        let mut db = TuningDatabase::new();
        let default_ctx = JitCacheContext {
            tuning_db_path: Some(&db_path),
            workload_hash: &workload_hash,
            target: CodegenTarget::C,
            roofline: &roofline,
            cache_compile_failures: false,
        };

        // Initial run: compile failure and numeric failure are recorded.
        let (st_c1, lat_c1) =
            measure_or_load_cached(&mut db, &default_ctx, &compile_fail_cfg, &mut |_| {
                Err(anyhow!("missing cc binary"))
            })
            .expect("compile failure recorded");
        assert!(matches!(
            st_c1,
            AutotuneCandidateStatus::JitCompileFailed { .. }
        ));
        assert!(lat_c1.is_none());

        let (st_n1, _) =
            measure_or_load_cached(&mut db, &default_ctx, &numeric_fail_cfg, &mut |cfg| {
                Ok(JitBenchmarkResult {
                    target: CodegenTarget::C,
                    ..fake_bench(cfg, 18.0, false, 1e-1)
                })
            })
            .expect("numeric failure recorded");
        assert!(matches!(
            st_n1,
            AutotuneCandidateStatus::JitNumericFailed { .. }
        ));

        // With cache_compile_failures=true, JitCompileFailed is replayed without invoking runner.
        let cached_ctx = JitCacheContext {
            cache_compile_failures: true,
            ..default_ctx
        };
        let mut cached_calls = 0usize;
        let (st_cached, _) =
            measure_or_load_cached(&mut db, &cached_ctx, &compile_fail_cfg, &mut |_| {
                cached_calls += 1;
                bail!("runner must not be called when cache_compile_failures=true")
            })
            .expect("cached compile failure replayed");
        assert_eq!(cached_calls, 0);
        assert!(matches!(
            st_cached,
            AutotuneCandidateStatus::JitCompileFailed { .. }
        ));

        // With default cache_compile_failures=false:
        // - JitNumericFailed is still reused from cache (0 runner calls).
        let mut numeric_retry_calls = 0usize;
        let (st_n2, _) =
            measure_or_load_cached(&mut db, &default_ctx, &numeric_fail_cfg, &mut |_| {
                numeric_retry_calls += 1;
                bail!("JitNumericFailed should remain cached")
            })
            .expect("cached numeric failure replayed");
        assert_eq!(numeric_retry_calls, 0);
        assert!(matches!(
            st_n2,
            AutotuneCandidateStatus::JitNumericFailed { .. }
        ));

        // - JitCompileFailed is retried and the newly verified result is appended to JSONL.
        let mut retry_calls = 0usize;
        let (st_c2, lat_c2) =
            measure_or_load_cached(&mut db, &default_ctx, &compile_fail_cfg, &mut |cfg| {
                retry_calls += 1;
                Ok(JitBenchmarkResult {
                    target: CodegenTarget::C,
                    ..fake_bench(cfg, 12.0, true, 0.0)
                })
            })
            .expect("retried compile failure succeeds");
        assert_eq!(retry_calls, 1);
        assert_eq!(st_c2, AutotuneCandidateStatus::JitVerified);
        assert_eq!(lat_c2, Some(12.0));

        // Subsequent lookup reuses the newly appended JitVerified record (0 runner calls).
        let mut db2 = TuningDatabase::load_from_path(&db_path).expect("reload db");
        assert_eq!(db2.records().len(), 3);
        let mut after_calls = 0usize;
        let (st_c3, lat_c3) =
            measure_or_load_cached(&mut db2, &default_ctx, &compile_fail_cfg, &mut |_| {
                after_calls += 1;
                bail!("verified record must be cached")
            })
            .expect("verified record replayed");
        assert_eq!(after_calls, 0);
        assert_eq!(st_c3, AutotuneCandidateStatus::JitVerified);
        assert_eq!(lat_c3, Some(12.0));

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_tuning_db_isolates_roofline_profiles_and_handles_nan() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let hash = compute_workload_hash(&module);
        let avx512_rf = HardwareRoofline::for_arch("x86_64-avx512");
        let neon_rf = HardwareRoofline::for_arch("aarch64-neon");
        let nan_rf = HardwareRoofline {
            peak_gflops: f64::NAN,
            peak_bandwidth_gbps: 100.0,
        };

        let neon_cfg = TargetConfig {
            loop_order: GemmLoopOrder::Nkm,
            ..TargetConfig::default()
        };
        let avx512_cfg = TargetConfig {
            loop_order: GemmLoopOrder::Mkn,
            ..TargetConfig::default()
        };

        let mut db = TuningDatabase::new();
        db.push(TuningRecord {
            schema_version: TUNING_RECORD_SCHEMA_VERSION,
            workload_hash: hash.clone(),
            target: CodegenTarget::C,
            roofline: neon_rf,
            config: neon_cfg,
            min_latency_ns: Some(5.0),
            avg_latency_ns: Some(6.0),
            status: AutotuneCandidateStatus::JitVerified,
            recorded_at_unix_s: 1_700_000_001,
        });

        // Lookup for x86_64-avx512 misses when only aarch64-neon exists.
        assert!(
            db.find_cached(&hash, CodegenTarget::C, &avx512_rf, &neon_cfg)
                .is_none()
        );
        assert!(
            db.best_verified_record(&hash, CodegenTarget::C, &avx512_rf)
                .is_none()
        );
        assert!(
            db.best_verified_config(&hash, CodegenTarget::C, &avx512_rf)
                .is_none()
        );
        let err = db
            .lookup_best_verified_for_module(&module, CodegenTarget::C, &avx512_rf)
            .expect_err("different roofline must miss");
        assert!(err.to_string().contains("2048.0 GFLOP/s"), "{err}");

        // NaN rooflines never match and never panic.
        assert!(
            db.find_cached(&hash, CodegenTarget::C, &nan_rf, &neon_cfg)
                .is_none()
        );
        assert!(
            db.best_verified_record(&hash, CodegenTarget::C, &nan_rf)
                .is_none()
        );

        // Adding an x86_64-avx512 record isolates each profile cleanly.
        db.push(TuningRecord {
            schema_version: TUNING_RECORD_SCHEMA_VERSION,
            workload_hash: hash.clone(),
            target: CodegenTarget::C,
            roofline: avx512_rf,
            config: avx512_cfg,
            min_latency_ns: Some(15.0),
            avg_latency_ns: Some(16.0),
            status: AutotuneCandidateStatus::JitVerified,
            recorded_at_unix_s: 1_700_000_002,
        });
        assert_eq!(
            db.best_verified_config(&hash, CodegenTarget::C, &neon_rf),
            Some(neon_cfg)
        );
        assert_eq!(
            db.best_verified_config(&hash, CodegenTarget::C, &avx512_rf),
            Some(avx512_cfg)
        );
        assert!(
            db.find_cached(&hash, CodegenTarget::C, &avx512_rf, &avx512_cfg)
                .is_some()
        );
        assert!(
            db.find_cached(&hash, CodegenTarget::C, &neon_rf, &avx512_cfg)
                .is_none()
        );

        // AutotuneScheduleTranslator requires an explicit target when tuning_records is set.
        let db_path = temp_tuning_db_path("castforge_tdb_translator_target");
        for rec in db.records() {
            TuningDatabase::append_record_to_path(&db_path, rec).expect("write rec");
        }
        use crate::ir::Translator;
        let mut missing_target = AutotuneScheduleTranslator {
            roofline: avx512_rf,
            tuning_records: Some(db_path.clone()),
            target: None,
        };
        let target_err = missing_target
            .translate(crate::ir::Payload::from_ir(module))
            .expect_err("missing target must fail");
        assert!(
            target_err.to_string().contains("requires a target"),
            "{target_err}"
        );

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_percentile_and_latency_stats_math() {
        let empty = compute_latency_stats(&[]);
        assert_eq!(empty.min_ns, 0.0);
        assert_eq!(empty.throughput_ips, 0.0);

        let single = compute_latency_stats(&[42.0]);
        assert_eq!(single.min_ns, 42.0);
        assert_eq!(single.max_ns, 42.0);
        assert_eq!(single.mean_ns, 42.0);
        assert_eq!(single.p50_ns, 42.0);
        assert_eq!(single.p90_ns, 42.0);
        assert_eq!(single.p95_ns, 42.0);
        assert_eq!(single.p99_ns, 42.0);
        assert_eq!(single.stddev_ns, 0.0);
        assert!((single.throughput_ips - 1e9 / 42.0).abs() < 1e-3);

        let samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let stats = compute_latency_stats(&samples);
        assert_eq!(stats.min_ns, 1.0);
        assert_eq!(stats.max_ns, 100.0);
        assert!((stats.mean_ns - 50.5).abs() < 1e-9);
        assert!((stats.p50_ns - 50.5).abs() < 1e-9);
        assert!((stats.p90_ns - 90.1).abs() < 1e-9);
        assert!((stats.p95_ns - 95.05).abs() < 1e-9);
        assert!((stats.p99_ns - 99.01).abs() < 1e-9);
        assert!(stats.stddev_ns > 28.0 && stats.stddev_ns < 30.0);
        assert!((stats.throughput_ips - 1e9 / 50.5).abs() < 1e-2);
        assert!(stats.min_ns <= stats.p50_ns);
        assert!(stats.p50_ns <= stats.p90_ns);
        assert!(stats.p90_ns <= stats.p95_ns);
        assert!(stats.p95_ns <= stats.p99_ns);
        assert!(stats.p99_ns <= stats.max_ns);

        let reps = vec![
            JitRepetitionResult {
                repetition: 0,
                iterations: 10,
                min_latency_ns: 90.0,
                max_latency_ns: 110.0,
                avg_latency_ns: 100.0,
                p50_latency_ns: 100.0,
                p90_latency_ns: 108.0,
                p95_latency_ns: 109.0,
                p99_latency_ns: 110.0,
                stddev_ns: 5.0,
                throughput_ips: 1e7,
            },
            JitRepetitionResult {
                repetition: 1,
                iterations: 10,
                min_latency_ns: 190.0,
                max_latency_ns: 210.0,
                avg_latency_ns: 200.0,
                p50_latency_ns: 200.0,
                p90_latency_ns: 208.0,
                p95_latency_ns: 209.0,
                p99_latency_ns: 210.0,
                stddev_ns: 5.0,
                throughput_ips: 5e6,
            },
            JitRepetitionResult {
                repetition: 2,
                iterations: 10,
                min_latency_ns: 290.0,
                max_latency_ns: 310.0,
                avg_latency_ns: 300.0,
                p50_latency_ns: 300.0,
                p90_latency_ns: 308.0,
                p95_latency_ns: 309.0,
                p99_latency_ns: 310.0,
                stddev_ns: 5.0,
                throughput_ips: 1e9 / 300.0,
            },
        ];
        let agg = compute_repetition_aggregates(&reps);
        assert_eq!(agg.repetitions, 3);
        assert!((agg.mean_avg_latency_ns - 200.0).abs() < 1e-9);
        assert!((agg.median_avg_latency_ns - 200.0).abs() < 1e-9);
        assert!((agg.stddev_avg_latency_ns - 100.0).abs() < 1e-9);
        assert!((agg.mean_p50_latency_ns - 200.0).abs() < 1e-9);
        assert!((agg.mean_p99_latency_ns - 210.0).abs() < 1e-9);
        assert!(agg.stddev_throughput_ips > 0.0);
    }

    #[test]
    fn test_jit_benchmark_options_validation() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let cfg = TargetConfig::default();

        let err_iters = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Rust,
            &cfg,
            &JitBenchmarkOptions {
                iterations: 0,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect_err("iterations=0 must fail");
        assert!(err_iters.to_string().contains("Invalid iterations"));

        let err_reps = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Rust,
            &cfg,
            &JitBenchmarkOptions {
                repetitions: 0,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect_err("repetitions=0 must fail");
        assert!(err_reps.to_string().contains("Invalid repetitions"));

        let err_time = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Rust,
            &cfg,
            &JitBenchmarkOptions {
                min_time_secs: Some(-0.5),
                ..JitBenchmarkOptions::default()
            },
        )
        .expect_err("negative min_time must fail");
        assert!(err_time.to_string().contains("Invalid min_time"));

        for extreme in [1e20_f64, 1e308_f64, f64::INFINITY, f64::NAN] {
            let err_ext = jit_execute_and_benchmark_with_options(
                &module,
                CodegenTarget::Rust,
                &cfg,
                &JitBenchmarkOptions {
                    min_time_secs: Some(extreme),
                    ..JitBenchmarkOptions::default()
                },
            )
            .expect_err("extreme/non-finite min_time must fail cleanly without panic");
            assert!(
                err_ext.to_string().contains("Invalid min_time"),
                "unexpected error for {extreme}: {err_ext}"
            );
        }

        let err_atol = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Rust,
            &cfg,
            &JitBenchmarkOptions {
                atol: -1e-4,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect_err("negative atol must fail");
        assert!(err_atol.to_string().contains("Invalid atol"));
    }

    #[test]
    fn test_jit_benchmark_large_heap_inputs_rust_and_c() {
        // Two 2,500,000-element f32 tensors = 20 MB total input (> 8 MB default thread stack).
        let large_src = concat!(
            "module @large_dot {\n",
            "  func.func @forward(%a: tensor<1x2500000xf32>, %b: tensor<2500000x1xf32>)",
            " -> tensor<1x1xf32> {\n",
            "    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : ",
            "(tensor<1x2500000xf32>, tensor<2500000x1xf32>) -> tensor<1x1xf32>\n",
            "    func.return %c : tensor<1x1xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(large_src).expect("parse large_dot");
        let cfg = TargetConfig::default();
        let inputs = vec![vec![1.0_f32; 2_500_000], vec![2.0_f32; 2_500_000]];
        let opts = JitBenchmarkOptions {
            func: None,
            inputs: Some(inputs),
            warmup: 1,
            iterations: 2,
            min_time_secs: None,
            repetitions: 1,
            skip_verify: true,
            atol: 1e-3,
            rtol: 0.0,
            cache_dir: None,
            no_cache: false,
            wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
        };
        for target in [CodegenTarget::Rust, CodegenTarget::C] {
            let res = jit_execute_and_benchmark_with_options(&module, target, &cfg, &opts)
                .expect("large heap-backed JIT benchmark");
            assert!(res.verification_skipped);
            assert!(!res.numerics_verified);
            assert_eq!(res.iterations, 2);
            assert_eq!(res.outputs.len(), 1);
            assert!(
                (res.outputs[0] - 5_000_000.0).abs() < 1.0,
                "{target:?} output={}",
                res.outputs[0]
            );
            assert!(res.min_latency_ns <= res.p50_latency_ns);
            assert!(res.p50_latency_ns <= res.p99_latency_ns);
            assert!(res.p99_latency_ns <= res.max_latency_ns);
            assert!(res.throughput_ips > 0.0);
        }
    }

    #[test]
    fn test_autotune_parallel_compile_and_serial_execution_determinism() {
        use std::sync::Barrier;

        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();

        // Reject jobs = 0 cleanly.
        let err_zero = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                jobs: 0,
                ..JitAutotuneOptions::default()
            },
            |_| Ok(()),
            |cfg, ()| Ok(fake_bench(cfg, 10.0, true, 0.0)),
        )
        .expect_err("jobs=0 must fail");
        assert!(err_zero.to_string().contains("Invalid jobs `0`"));

        let latency_for = |cfg: &TargetConfig| -> f64 {
            let base = 50.0
                + (cfg.tile_m as f64)
                + (cfg.reg_tile_m as f64) * 3.0
                + (cfg.reg_tile_n as f64) * 2.0
                + (cfg.unroll_factor as f64) * 1.5;
            if cfg.vectorize { base * 0.5 } else { base }
        };

        let serial_report = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 4,
                jobs: 1,
                ..JitAutotuneOptions::default()
            },
            |cfg| Ok(*cfg),
            |cfg, built_cfg| {
                assert_eq!(*cfg, built_cfg);
                Ok(fake_bench(cfg, latency_for(cfg), true, 1e-6))
            },
        )
        .expect("serial run succeeds");

        let active_builders = AtomicUsize::new(0);
        let max_concurrent_builders = AtomicUsize::new(0);
        let active_executors = AtomicUsize::new(0);
        let baseline_done = AtomicUsize::new(0);
        let barrier = Barrier::new(2);
        let barrier_entries = AtomicUsize::new(0);

        let parallel_report = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 4,
                jobs: 4,
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                let in_flight = active_builders.fetch_add(1, Ordering::SeqCst) + 1;
                max_concurrent_builders.fetch_max(in_flight, Ordering::SeqCst);
                // Force at least two candidate worker threads to overlap in the compile phase.
                if baseline_done.load(Ordering::SeqCst) > 0
                    && barrier_entries.fetch_add(1, Ordering::SeqCst) < 2
                {
                    barrier.wait();
                }
                active_builders.fetch_sub(1, Ordering::SeqCst);
                Ok(*cfg)
            },
            |cfg, built_cfg| {
                assert_eq!(
                    active_builders.load(Ordering::SeqCst),
                    0,
                    "no compile workers may run during serial execution"
                );
                assert_eq!(
                    active_executors.fetch_add(1, Ordering::SeqCst),
                    0,
                    "benchmark execution must remain strictly serial"
                );
                assert_eq!(*cfg, built_cfg);
                baseline_done.fetch_add(1, Ordering::SeqCst);
                let res = fake_bench(cfg, latency_for(cfg), true, 1e-6);
                active_executors.fetch_sub(1, Ordering::SeqCst);
                Ok(res)
            },
        )
        .expect("parallel run succeeds");

        assert!(
            max_concurrent_builders.load(Ordering::SeqCst) >= 2,
            "expected concurrent candidate compilation across worker pool"
        );
        assert_eq!(serial_report.best.config, parallel_report.best.config);
        assert_eq!(
            serial_report.candidates.len(),
            parallel_report.candidates.len()
        );
        for (a, b) in serial_report
            .candidates
            .iter()
            .zip(parallel_report.candidates.iter())
        {
            assert_eq!(a.config, b.config);
            assert_eq!(a.status, b.status);
            assert_eq!(a.estimated_latency_ns, b.estimated_latency_ns);
        }
    }

    #[test]
    fn test_autotune_parallel_compile_failure_and_temp_dir_cleanup() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let cfg = TargetConfig::default();
        let opts = JitBenchmarkOptions {
            warmup: 1,
            iterations: 2,
            ..JitBenchmarkOptions::default()
        };

        // 1. Split compile/execute removes temporary directory on completion.
        let compiled = compile_jit_benchmark(&module, CodegenTarget::C, &cfg, &opts)
            .expect("compile C JIT binary");
        let tmp_dir = compiled.temp_dir().to_path_buf();
        assert!(tmp_dir.exists(), "temp dir should exist while compiled");
        let res =
            execute_compiled_jit_benchmark(&module, compiled).expect("execute compiled binary");
        assert!(res.numerics_verified);
        assert!(
            !tmp_dir.exists(),
            "TempDirGuard must clean up temp dir after execution"
        );

        // 2. Parallel compile failure still cleans up artifacts and ranks verified candidates.
        let roofline = HardwareRoofline::default();
        let build_idx = AtomicUsize::new(0);
        let report = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 3,
                jobs: 3,
                ..JitAutotuneOptions::default()
            },
            |cand_cfg| {
                let n = build_idx.fetch_add(1, Ordering::SeqCst);
                let dir = create_secure_temp_dir("castforge_par_fail")?;
                let guard = TempDirGuard(dir.clone());
                if n == 2 {
                    bail!("simulated parallel compiler timeout");
                }
                Ok((*cand_cfg, guard, dir))
            },
            |cand_cfg, (built_cfg, guard, dir)| {
                assert_eq!(*cand_cfg, built_cfg);
                assert!(dir.exists());
                drop(guard);
                assert!(!dir.exists());
                Ok(fake_bench(cand_cfg, 12.0, true, 1e-6))
            },
        )
        .expect("at least one candidate verified");

        assert_eq!(report.best.status, AutotuneCandidateStatus::JitVerified);
        assert!(report.candidates.iter().any(|c| matches!(
            &c.status,
            AutotuneCandidateStatus::JitCompileFailed { reason }
                if reason.contains("simulated parallel compiler timeout")
        )));
    }

    #[test]
    fn test_autotune_search_space_bounds_and_arch_simd_propagation() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();

        // 1. Custom L1 tile sizes and expanded max_candidates cap.
        let custom_tiles = AutotuneSearchSpace {
            l1_tiles: vec![16, 64],
            max_candidates: 25,
            ..AutotuneSearchSpace::default()
        };
        let tile_report = autotune_module_with_search_space(&module, &roofline, &custom_tiles);
        assert!(!tile_report.candidates.is_empty());
        assert!(tile_report.candidates.len() <= 25);
        for cand in &tile_report.candidates {
            assert!(
                cand.config.tile_m == 16 || cand.config.tile_m == 64,
                "unexpected tile_m={}",
                cand.config.tile_m
            );
        }

        // 2. Default grid with max_candidates = 25 retains more than the default 15 cap.
        let wide_space = AutotuneSearchSpace {
            max_candidates: 25,
            ..AutotuneSearchSpace::default()
        };
        let wide_report = autotune_module_with_search_space(&module, &roofline, &wide_space);
        assert_eq!(wide_report.candidates.len(), 25);

        // 3. Architecture profile propagates simd_isa and simd_width into candidates & MLIR attrs.
        let avx2_profile = crate::codegen::config::target_catalog()
            .find_arch_profile("x86_64-avx2")
            .expect("x86_64-avx2 profile");
        let avx2_space = AutotuneSearchSpace::from_arch_profile(avx2_profile);
        assert_eq!(avx2_space.simd_isa, SimdIsa::Avx2);
        assert_eq!(avx2_space.simd_width, 8);
        let avx2_report = autotune_module_with_search_space(&module, &roofline, &avx2_space);
        assert_eq!(avx2_report.best.config.simd_isa, SimdIsa::Avx2);
        assert_eq!(avx2_report.best.config.simd_width, 8);
        assert!(avx2_report.best.cli_flags().contains("--simd-isa avx2"));

        let mut stamped = module.clone();
        apply_schedule_to_module(&mut stamped, &avx2_report.best.config);
        let dot_op = stamped
            .live_ops()
            .into_iter()
            .map(|id| &stamped.ops[id])
            .find(|op| op.name.name == "dot_general")
            .expect("dot_general op");
        assert_eq!(
            dot_op.attributes.get("simd_isa").and_then(|a| a.as_str()),
            Some("avx2")
        );
        assert_eq!(
            dot_op.attributes.get("simd_width"),
            Some(&crate::ir::Attribute::Int(8))
        );
        assert_eq!(
            compute_workload_hash(&module),
            compute_workload_hash(&stamped)
        );

        // 4. Scalar config omits simd_isa attribute.
        let mut scalar_stamped = module;
        apply_schedule_to_module(&mut scalar_stamped, &TargetConfig::default());
        let scalar_dot = scalar_stamped
            .live_ops()
            .into_iter()
            .map(|id| &scalar_stamped.ops[id])
            .find(|op| op.name.name == "dot_general")
            .expect("dot_general op");
        assert!(!scalar_dot.attributes.contains_key("simd_isa"));

        // 5. Search space validation rejects invalid bounds.
        assert!(
            AutotuneSearchSpace {
                l1_tiles: vec![],
                ..AutotuneSearchSpace::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AutotuneSearchSpace {
                unroll_factors: vec![0],
                ..AutotuneSearchSpace::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AutotuneSearchSpace {
                split_k_values: vec![0],
                ..AutotuneSearchSpace::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AutotuneSearchSpace {
                max_candidates: 0,
                ..AutotuneSearchSpace::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn test_autotune_parallel_tuning_db_skips_cached_and_separates_simd_isa() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let db_path = temp_tuning_db_path("castforge_tdb_simd_par");

        // Run 1: Scalar search space with jobs = 2 builds baseline + 2 candidates.
        let scalar_builds = AtomicUsize::new(0);
        let scalar_space = AutotuneSearchSpace::default();
        let _r1 = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                jobs: 2,
                search_space: Some(&scalar_space),
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                scalar_builds.fetch_add(1, Ordering::SeqCst);
                Ok(*cfg)
            },
            |cfg, _| Ok(fake_bench(cfg, 25.0, true, 1e-6)),
        )
        .expect("scalar run succeeds");
        assert_eq!(scalar_builds.load(Ordering::SeqCst), 3);

        // Run 2: Same Scalar search space skips all parallel compilations.
        let cached_builds = AtomicUsize::new(0);
        let _r2 = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                jobs: 2,
                search_space: Some(&scalar_space),
                ..JitAutotuneOptions::default()
            },
            |_cfg| {
                cached_builds.fetch_add(1, Ordering::SeqCst);
                bail!("cached candidates must not invoke compile workers")
            },
            |_cfg, _: ()| bail!("cached candidates must not invoke executor"),
        )
        .expect("cached scalar run succeeds");
        assert_eq!(cached_builds.load(Ordering::SeqCst), 0);

        // Run 3: AVX2 search space misses candidate cache (baseline is shared, 2 AVX2 built).
        let avx2_builds = AtomicUsize::new(0);
        let avx2_space = AutotuneSearchSpace {
            simd_isa: SimdIsa::Avx2,
            simd_width: 8,
            ..AutotuneSearchSpace::default()
        };
        let r3 = autotune_module_jit_with_phases(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 2,
                target: CodegenTarget::C,
                tuning_db_path: Some(&db_path),
                jobs: 2,
                search_space: Some(&avx2_space),
                ..JitAutotuneOptions::default()
            },
            |cfg| {
                avx2_builds.fetch_add(1, Ordering::SeqCst);
                Ok(*cfg)
            },
            |cfg, _| Ok(fake_bench(cfg, 18.0, true, 1e-6)),
        )
        .expect("avx2 run succeeds");
        assert_eq!(avx2_builds.load(Ordering::SeqCst), 2);
        assert_eq!(r3.best.config.simd_isa, SimdIsa::Avx2);

        let db = TuningDatabase::load_from_path(&db_path).expect("load db");
        assert_eq!(db.records().len(), 5);
        assert!(
            db.records()
                .iter()
                .any(|r| r.config.simd_isa == SimdIsa::Scalar)
        );
        assert!(
            db.records()
                .iter()
                .any(|r| r.config.simd_isa == SimdIsa::Avx2)
        );

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_autotune_eval_context_runs_setup_and_reference_once_and_zero_on_warm_db() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let roofline = HardwareRoofline::default();
        let db_path = temp_tuning_db_path("castforge_tdb_eval_ctx");
        let cache_dir = create_secure_temp_dir("castforge_cache_eval_ctx").expect("cache dir");
        let _cache_guard = TempDirGuard(cache_dir.clone());

        let bench_opts = JitBenchmarkOptions {
            warmup: 1,
            iterations: 2,
            cache_dir: Some(cache_dir),
            ..JitBenchmarkOptions::default()
        };
        let tune_opts = JitAutotuneOptions {
            top_k_empirically: 5,
            target: CodegenTarget::C,
            tuning_db_path: Some(&db_path),
            jobs: 2,
            ..JitAutotuneOptions::default()
        };

        let eval_ctx_cold = AutotuneEvalContext::new();
        let report_cold = autotune_module_jit_with_context(
            &module,
            &roofline,
            &tune_opts,
            &bench_opts,
            &eval_ctx_cold,
        )
        .expect("cold autotune run succeeds");

        assert_eq!(
            report_cold.best.status,
            AutotuneCandidateStatus::JitVerified
        );
        assert_eq!(
            eval_ctx_cold.eval_count(),
            1,
            "evaluate_function must run at most once across baseline + top_k_empirically=5"
        );
        assert_eq!(
            eval_ctx_cold.input_gen_count(),
            1,
            "generate_synthetic_inputs must run once per autotune session"
        );
        assert_eq!(
            eval_ctx_cold.input_write_count(),
            1,
            "write_inputs_binary must run once per autotune session"
        );
        assert_eq!(
            eval_ctx_cold.digest_count(),
            1,
            "module-level cache digest must run once per autotune session"
        );

        let eval_ctx_warm = AutotuneEvalContext::new();
        let report_warm = autotune_module_jit_with_context(
            &module,
            &roofline,
            &tune_opts,
            &bench_opts,
            &eval_ctx_warm,
        )
        .expect("warm autotune run succeeds");

        assert_eq!(
            report_warm.best.status,
            AutotuneCandidateStatus::JitVerified
        );
        assert_eq!(report_warm.best.config, report_cold.best.config);
        assert_eq!(
            eval_ctx_warm.eval_count(),
            0,
            "warm TuningDatabase must invoke evaluate_function zero times"
        );
        assert_eq!(
            eval_ctx_warm.input_gen_count(),
            0,
            "warm TuningDatabase must not generate synthetic inputs"
        );
        assert_eq!(
            eval_ctx_warm.input_write_count(),
            0,
            "warm TuningDatabase must not write inputs.bin"
        );
        assert_eq!(
            eval_ctx_warm.digest_count(),
            0,
            "warm TuningDatabase must not hash module"
        );

        if let Some(parent) = db_path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_autotune_eval_context_matches_standalone_numerics_rust_and_c() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let configs = [
            TargetConfig::default(),
            TargetConfig {
                tile_m: 2,
                tile_n: 2,
                tile_k: 2,
                ..TargetConfig::default()
            },
        ];
        let bench_opts = JitBenchmarkOptions {
            warmup: 1,
            iterations: 2,
            ..JitBenchmarkOptions::default()
        };

        for target in [CodegenTarget::C, CodegenTarget::Rust] {
            let eval_ctx = AutotuneEvalContext::new();
            for cfg in &configs {
                let compiled = compile_jit_benchmark_with_context(
                    &module,
                    target,
                    cfg,
                    &bench_opts,
                    Some(&eval_ctx),
                )
                .expect("compile with shared context");
                let shared_res =
                    execute_compiled_jit_benchmark_with_context(&module, compiled, Some(&eval_ctx))
                        .expect("execute with shared context");
                let standalone_res =
                    jit_execute_and_benchmark_with_options(&module, target, cfg, &bench_opts)
                        .expect("standalone execute");

                assert_eq!(
                    shared_res.numerics_verified,
                    standalone_res.numerics_verified
                );
                assert!(shared_res.numerics_verified);
                assert_eq!(shared_res.max_abs_diff, standalone_res.max_abs_diff);
                assert_eq!(shared_res.max_rel_diff, standalone_res.max_rel_diff);
                assert_eq!(shared_res.worst_mismatch, standalone_res.worst_mismatch);
            }
            assert_eq!(eval_ctx.eval_count(), 1);
            assert_eq!(eval_ctx.input_gen_count(), 1);
            assert_eq!(eval_ctx.input_write_count(), 1);
        }
    }

    #[test]
    fn test_autotune_eval_context_wgsl_reuses_inputs_and_reference_lazily() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let fn_op_id = *module.functions().first().expect("entry function");
        let eval_ctx = AutotuneEvalContext::new();

        let inputs_a = eval_ctx
            .get_or_init_inputs(&module, fn_op_id, None)
            .expect("first inputs");
        let inputs_b = eval_ctx
            .get_or_init_inputs(&module, fn_op_id, None)
            .expect("second inputs");
        assert!(Arc::ptr_eq(&inputs_a, &inputs_b));
        assert_eq!(eval_ctx.input_gen_count(), 1);
        assert_eq!(eval_ctx.input_write_count(), 0);
        assert_eq!(eval_ctx.eval_count(), 0);

        let ref_a = eval_ctx
            .get_or_eval_reference(&module, fn_op_id, &inputs_a)
            .expect("first reference eval");
        let ref_b = eval_ctx
            .get_or_eval_reference(&module, fn_op_id, &inputs_b)
            .expect("second reference eval");
        assert_eq!(ref_a, ref_b);
        assert_eq!(eval_ctx.eval_count(), 1);
    }

    #[test]
    fn test_jit_cache_key_changes_with_compiler_version() {
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let cfg = TargetConfig::default();
        let k_c1 = jit_cache_key_with_compiler_version(
            &module,
            CodegenTarget::C,
            &cfg,
            false,
            "-std=c99,-O3,-march=native",
            "cc (Debian 12.2.0) 12.2.0",
            "matmul",
            "16,16",
            "16",
            "1",
            "3",
            "1",
            "0",
            None,
        );
        let k_c2 = jit_cache_key_with_compiler_version(
            &module,
            CodegenTarget::C,
            &cfg,
            false,
            "-std=c99,-O3,-march=native",
            "cc (Debian 13.2.0) 13.2.0",
            "matmul",
            "16,16",
            "16",
            "1",
            "3",
            "1",
            "0",
            None,
        );
        assert_ne!(
            k_c1, k_c2,
            "C compiler version change must produce distinct jit_cache_key"
        );

        let rust_flags = jit_compiler_flags(CodegenTarget::Rust);
        assert!(
            rust_flags.contains("--edition=2024"),
            "Rust JIT compiler_flags must include --edition=2024"
        );
        let k_rs_legacy = jit_cache_key_with_compiler_version(
            &module,
            CodegenTarget::Rust,
            &cfg,
            false,
            "opt-level=3,target-cpu=native",
            "rustc 1.85.0",
            "matmul",
            "16,16",
            "16",
            "1",
            "3",
            "1",
            "0",
            None,
        );
        let k_rs1 = jit_cache_key_with_compiler_version(
            &module,
            CodegenTarget::Rust,
            &cfg,
            false,
            rust_flags,
            "rustc 1.85.0",
            "matmul",
            "16,16",
            "16",
            "1",
            "3",
            "1",
            "0",
            None,
        );
        assert_ne!(
            k_rs_legacy, k_rs1,
            "Edition 2024 compiler_flags must invalidate cached Edition 2015 .bench keys"
        );
        let k_rs2 = jit_cache_key_with_compiler_version(
            &module,
            CodegenTarget::Rust,
            &cfg,
            false,
            rust_flags,
            "rustc 1.86.0",
            "matmul",
            "16,16",
            "16",
            "1",
            "3",
            "1",
            "0",
            None,
        );
        assert_ne!(
            k_rs1, k_rs2,
            "rustc version change must produce distinct jit_cache_key"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_cached_jit_benchmark_stages_in_private_temp_dir_and_rejects_symlink() {
        use std::os::unix::fs::PermissionsExt;

        let dir = create_secure_temp_dir("castforge_jit_stage").expect("temp dir");
        let cache_dir = dir.join("cache");
        let module = parse_mlir(SAMPLE_MATMUL).expect("parse sample matmul");
        let cfg = TargetConfig::default();
        let opts = JitBenchmarkOptions {
            warmup: 1,
            iterations: 2,
            repetitions: 1,
            cache_dir: Some(cache_dir.clone()),
            ..JitBenchmarkOptions::default()
        };

        // Cold compile: bin_path must reside in private 0o700 tmp_dir, never inside cache_dir.
        let cold = compile_jit_benchmark_with_context(&module, CodegenTarget::C, &cfg, &opts, None)
            .expect("cold jit compile");
        assert!(cold.cached_entry.is_none());
        assert!(cold.bin_path.starts_with(&cold.tmp_guard.0));
        assert!(!cold.bin_path.starts_with(&cache_dir));
        assert_eq!(
            fs::metadata(&cold.tmp_guard.0)
                .expect("stat cold tmp_dir")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let cold_res = execute_compiled_jit_benchmark(&module, cold).expect("exec cold");
        assert!(cold_res.numerics_verified);

        // Warm cache hit: verified bytes must be staged into private 0o700 tmp_dir with 0o700 mode.
        let warm = compile_jit_benchmark_with_context(&module, CodegenTarget::C, &cfg, &opts, None)
            .expect("warm jit compile");
        assert!(warm.cached_entry.is_some());
        assert!(warm.bin_path.starts_with(&warm.tmp_guard.0));
        assert!(!warm.bin_path.starts_with(&cache_dir));
        assert_eq!(
            fs::metadata(&warm.tmp_guard.0)
                .expect("stat warm tmp_dir")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&warm.bin_path)
                .expect("stat staged bench")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let warm_res = execute_compiled_jit_benchmark(&module, warm).expect("exec warm");
        assert!(warm_res.numerics_verified);
        assert_eq!(warm_res.outputs, cold_res.outputs);

        // Replacing cached .bench with a symlink must be rejected.
        let cached_bench = fs::read_dir(&cache_dir)
            .expect("read cache dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("bench"))
            .expect("cached .bench must exist");
        let external = dir.join("external.bench");
        fs::rename(&cached_bench, &external).expect("move cached bench");
        std::os::unix::fs::symlink(&external, &cached_bench).expect("symlink cached bench");

        let Err(sym_err) =
            compile_jit_benchmark_with_context(&module, CodegenTarget::C, &cfg, &opts, None)
        else {
            panic!("symlinked cached .bench must be rejected");
        };
        assert!(
            sym_err.to_string().contains("non-regular or symlinked"),
            "expected symlink rejection, got: {sym_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
