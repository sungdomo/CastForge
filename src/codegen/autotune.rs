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
    CodegenTarget, NumericMismatchDetail, compare_output_tensors_with_tol,
    compute_module_structural_hash, create_secure_temp_dir, evaluate_function, format_rust_f32,
    generate_code_with_config, generate_synthetic_inputs, run_command_with_timeout, sanitize_ident,
    tensor_len,
};
use crate::ir::{Dim, Module, OpId};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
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

/// Current schema version for JSONL [`TuningRecord`] entries.
pub const TUNING_RECORD_SCHEMA_VERSION: u32 = 1;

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
    /// Schema version for forward/backward compatibility.
    pub schema_version: u32,
    /// Deterministic structural hash of the module (from [`compute_module_structural_hash`]).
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

    /// Finds the most recently recorded entry matching `(workload_hash, target, config)`.
    pub fn find_cached(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
        config: &TargetConfig,
    ) -> Option<&TuningRecord> {
        self.records
            .iter()
            .rev()
            .find(|r| r.workload_hash == workload_hash && r.target == target && r.config == *config)
    }

    /// Returns the `JitVerified` record with the lowest finite `min_latency_ns` matching
    /// `(workload_hash, target)`.
    pub fn best_verified_record(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
    ) -> Option<&TuningRecord> {
        self.records
            .iter()
            .filter(|r| {
                r.workload_hash == workload_hash
                    && r.target == target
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
    /// `(workload_hash, target)`.
    pub fn best_verified_config(
        &self,
        workload_hash: &str,
        target: CodegenTarget,
    ) -> Option<TargetConfig> {
        self.best_verified_record(workload_hash, target)
            .map(|r| r.config)
    }

    /// Looks up the fastest `JitVerified` [`TargetConfig`] for `module` and `target`, returning
    /// a descriptive error naming the missing workload hash and target on a cache miss.
    pub fn lookup_best_verified_for_module(
        &self,
        module: &Module,
        target: CodegenTarget,
    ) -> Result<TargetConfig> {
        let workload_hash = compute_workload_hash(module);
        self.best_verified_config(&workload_hash, target)
            .ok_or_else(|| {
                anyhow!(
                    "No JitVerified tuning record found for workload_hash={workload_hash} \
                     and target={}",
                    target.as_str()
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

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let mut module = input.into_ir()?;
        let config = if let Some(ref records_path) = self.tuning_records {
            let db = TuningDatabase::load_from_path(records_path)?;
            let target = self.target.unwrap_or(CodegenTarget::Rust);
            db.lookup_best_verified_for_module(&module, target)?
        } else {
            let report = autotune_module(&module, &self.roofline);
            report.best.config
        };
        apply_schedule_to_module(&mut module, &config);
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
    autotune_module_jit_with_fallback(
        module,
        roofline,
        top_k_empirically,
        false,
        CodegenTarget::Rust,
        None,
    )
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
    if !matches!(target, CodegenTarget::Rust | CodegenTarget::C) {
        bail!("Native CPU JIT execution supports Rust and C99 targets");
    }
    autotune_module_jit_with_runner(
        module,
        roofline,
        top_k_empirically,
        allow_analytical_fallback,
        target,
        tuning_db_path,
        |cfg| jit_execute_and_benchmark(module, target, cfg, 3, 15),
    )
}

fn measure_or_load_cached<F>(
    db: &mut TuningDatabase,
    tuning_db_path: Option<&Path>,
    workload_hash: &str,
    target: CodegenTarget,
    roofline: &HardwareRoofline,
    config: &TargetConfig,
    runner: &mut F,
) -> Result<(AutotuneCandidateStatus, Option<f64>)>
where
    F: FnMut(&TargetConfig) -> Result<JitBenchmarkResult>,
{
    if let Some(cached) = db.find_cached(workload_hash, target, config) {
        return Ok((cached.status.clone(), cached.min_latency_ns));
    }

    let (status, min_latency_ns, avg_latency_ns) = match runner(config) {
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
        workload_hash: workload_hash.to_string(),
        target,
        roofline: *roofline,
        config: *config,
        min_latency_ns,
        avg_latency_ns,
        status: status.clone(),
        recorded_at_unix_s: current_unix_timestamp_s(),
    };
    if let Some(db_path) = tuning_db_path {
        TuningDatabase::append_record_to_path(db_path, &record)?;
    }
    db.push(record);
    Ok((status, min_latency_ns))
}

fn autotune_module_jit_with_runner<F>(
    module: &Module,
    roofline: &HardwareRoofline,
    top_k_empirically: usize,
    allow_analytical_fallback: bool,
    target: CodegenTarget,
    tuning_db_path: Option<&Path>,
    mut runner: F,
) -> Result<AutotuneReport>
where
    F: FnMut(&TargetConfig) -> Result<JitBenchmarkResult>,
{
    let workload_hash = compute_workload_hash(module);
    let mut db = match tuning_db_path {
        Some(path) => TuningDatabase::load_or_create_empty(path)?,
        None => TuningDatabase::new(),
    };

    let mut report = autotune_module(module, roofline);
    let base_cost = analyze_module_cost_with_roofline(module, roofline);
    let flops = base_cost.total_flops.max(1) as f64;

    let baseline_cfg = TargetConfig::default();
    let (base_status, base_min_ns) = measure_or_load_cached(
        &mut db,
        tuning_db_path,
        &workload_hash,
        target,
        roofline,
        &baseline_cfg,
        &mut runner,
    )?;
    let base_ns = match (base_status, base_min_ns) {
        (AutotuneCandidateStatus::JitVerified, Some(min_ns)) => {
            let measured = min_ns.max(0.1);
            report.baseline_latency_ns = measured;
            measured
        }
        (AutotuneCandidateStatus::JitNumericFailed { reason }, _) if !allow_analytical_fallback => {
            bail!(
                "Baseline JIT {reason}; pass --allow-analytical-fallback to accept analytical \
                 estimates"
            );
        }
        (AutotuneCandidateStatus::JitCompileFailed { reason }, _) if !allow_analytical_fallback => {
            bail!("{reason}");
        }
        _ => {
            // Keep analytical baseline latency when fallback is explicitly allowed.
            report.baseline_latency_ns.max(0.1)
        }
    };

    let k_count = top_k_empirically.max(1).min(report.candidates.len());
    let mut verified_count = 0usize;
    for cand in report.candidates.iter_mut().take(k_count) {
        let (status, min_ns) = measure_or_load_cached(
            &mut db,
            tuning_db_path,
            &workload_hash,
            target,
            roofline,
            &cand.config,
            &mut runner,
        )?;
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

        let report = autotune_module_jit_with_runner(
            &module,
            &roofline,
            3,
            false,
            CodegenTarget::Rust,
            None,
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
            2,
            false,
            CodegenTarget::Rust,
            None,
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
            2,
            true,
            CodegenTarget::Rust,
            None,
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
        assert_eq!(
            loaded
                .lookup_best_verified_for_module(&module, CodegenTarget::Rust)
                .expect("best rust"),
            fast_cfg
        );
        assert_eq!(
            loaded
                .lookup_best_verified_for_module(&module, CodegenTarget::C)
                .expect("best c"),
            tiled_cfg
        );
        let miss = loaded
            .lookup_best_verified_for_module(&module, CodegenTarget::Wgsl)
            .expect_err("wgsl miss");
        let miss_msg = miss.to_string();
        assert!(miss_msg.contains(&clean_hash), "{miss_msg}");
        assert!(miss_msg.contains("wgsl"), "{miss_msg}");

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
            2,
            false,
            CodegenTarget::C,
            Some(&db_path),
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
            2,
            false,
            CodegenTarget::C,
            Some(&db_path),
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
            4,
            false,
            CodegenTarget::C,
            Some(&db_path),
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
}
