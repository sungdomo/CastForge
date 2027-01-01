//! Baseline comparison, pass-delta computation, formatting, and regression gates for
//! `castforge bench`.

use crate::cli::args::BenchCompareMetric;
use crate::cli::output::status_eprintln;
use crate::codegen::{JitBenchmarkResult, TargetConfig, VerificationSkipReason};
use anyhow::{Context, Result};
use serde::Serialize;
use std::fmt::Write as _;
use std::path::Path;

/// Comparison mode for `castforge bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BenchComparisonMode {
    /// Comparing against a saved `JitBenchmarkResult` JSON file (`--baseline`).
    Baseline,
    /// Comparing unoptimized IR against `-p/--passes` optimized IR (`--compare-passes`).
    ComparePasses,
}

/// Signed percentage delta and speedup ratio for a single benchmark metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct BenchMetricDelta {
    /// Baseline measurement.
    pub baseline: f64,
    /// Candidate measurement.
    pub candidate: f64,
    /// Signed percentage change `((candidate - baseline) / baseline) * 100.0`, or `None` when
    /// `baseline == 0.0` and `candidate != 0.0`.
    pub delta_pct: Option<f64>,
    /// Speedup ratio (`baseline / candidate` for latencies, `candidate / baseline` for
    /// throughput), or `None` when the denominator is `0.0` and the numerator is non-zero.
    pub speedup: Option<f64>,
}

/// Regression gate evaluation summary when `--max-regression` is configured.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct BenchRegressionGate {
    /// Latency metric selected by `--compare-metric`.
    pub metric: BenchCompareMetric,
    /// Maximum allowed latency regression percentage.
    pub max_regression_pct: f64,
    /// Observed signed latency delta percentage for `metric`, or `None` if unbounded (`+inf`).
    pub observed_delta_pct: Option<f64>,
    /// Whether the candidate satisfied `observed_delta_pct <= max_regression_pct`.
    pub passed: bool,
}

/// Full comparison summary between a baseline and candidate `JitBenchmarkResult`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct BenchComparisonSummary {
    /// Comparison mode (`baseline` or `compare_passes`).
    pub mode: BenchComparisonMode,
    /// Human-readable baseline label (file path or `"unoptimized"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_source: Option<String>,
    /// Pass pipeline specification when `mode == BenchComparisonMode::ComparePasses`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passes: Option<String>,
    /// Metric selected by `--compare-metric`.
    pub compare_metric: BenchCompareMetric,
    /// Comparison for `avg_latency_ns`.
    pub avg_latency_ns: BenchMetricDelta,
    /// Comparison for `p50_latency_ns`.
    pub p50_latency_ns: BenchMetricDelta,
    /// Comparison for `p95_latency_ns`.
    pub p95_latency_ns: BenchMetricDelta,
    /// Comparison for `p99_latency_ns`.
    pub p99_latency_ns: BenchMetricDelta,
    /// Comparison for `throughput_ips`.
    pub throughput_ips: BenchMetricDelta,
    /// Optional regression gate evaluation when `--max-regression` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regression_gate: Option<BenchRegressionGate>,
    /// Metadata mismatch warnings collected across target, function, threading, and device.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metadata_warnings: Vec<String>,
}

/// Structured JSON payload emitted by `castforge bench --json` in comparison mode.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct BenchComparisonJsonOutput<'a> {
    /// Reference baseline result.
    pub baseline: &'a JitBenchmarkResult,
    /// Candidate benchmark result.
    pub candidate: &'a JitBenchmarkResult,
    /// Computed metric deltas, warnings, and regression gate outcome.
    pub comparison: &'a BenchComparisonSummary,
}

/// Loads and validates a saved benchmark JSON file for `--baseline`.
///
/// Accepts either a flat [`JitBenchmarkResult`] JSON object (from `castforge bench --json`) or a
/// wrapped `{baseline, candidate, comparison}` comparison JSON envelope (from
/// `castforge bench --baseline ... --json` or `--compare-passes --json`), extracting `candidate`
/// when an envelope is present.
pub(crate) fn load_bench_baseline(path: &Path) -> Result<JitBenchmarkResult> {
    let raw = std::fs::read_to_string(path).with_context(|| {
        format!(
            "Failed to read benchmark baseline file `{}`",
            path.display()
        )
    })?;
    let expected_formats = "expected a flat `JitBenchmarkResult` JSON object (from \
         `castforge bench --json`) or a `{baseline, candidate, comparison}` comparison JSON \
         object (from `castforge bench --baseline ... --json` or `--compare-passes --json`)";
    let value: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            anyhow::bail!(
                "Failed to parse benchmark baseline JSON `{}`: invalid JSON ({err}); \
                 {expected_formats}",
                path.display()
            );
        }
    };
    let result: JitBenchmarkResult = match value {
        serde_json::Value::Object(mut map)
            if map.contains_key("baseline")
                && map.contains_key("candidate")
                && map.contains_key("comparison") =>
        {
            let Some(candidate) = map.remove("candidate") else {
                anyhow::bail!(
                    "Failed to parse benchmark baseline JSON `{}`: {expected_formats}",
                    path.display()
                );
            };
            serde_json::from_value(candidate).map_err(|_| {
                anyhow::anyhow!(
                    "Failed to parse benchmark baseline JSON `{}`: comparison envelope \
                     `candidate` is not a valid `JitBenchmarkResult`; {expected_formats}",
                    path.display()
                )
            })?
        }
        other => serde_json::from_value(other).map_err(|_| {
            anyhow::anyhow!(
                "Failed to parse benchmark baseline JSON `{}`: {expected_formats}",
                path.display()
            )
        })?,
    };
    let checks = [
        ("avg_latency_ns", result.avg_latency_ns),
        ("p50_latency_ns", result.p50_latency_ns),
        ("p95_latency_ns", result.p95_latency_ns),
        ("p99_latency_ns", result.p99_latency_ns),
        ("throughput_ips", result.throughput_ips),
    ];
    for (field, value) in checks {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!(
                "Invalid benchmark baseline `{}`: `{field}` must be finite and >= 0.0 (got \
                 {value})",
                path.display()
            );
        }
    }
    Ok(result)
}

/// Collects human-readable warnings when baseline and candidate execution metadata differ.
pub(crate) fn collect_bench_metadata_warnings(
    baseline: &JitBenchmarkResult,
    candidate: &JitBenchmarkResult,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if baseline.target != candidate.target {
        warnings.push(format!(
            "target differs (baseline={}, candidate={})",
            baseline.target.as_str(),
            candidate.target.as_str()
        ));
    }
    if baseline.function_name != candidate.function_name {
        warnings.push(format!(
            "function_name differs (baseline={}, candidate={})",
            baseline.function_name, candidate.function_name
        ));
    }
    if baseline.openmp_enabled != candidate.openmp_enabled {
        warnings.push(format!(
            "openmp_enabled differs (baseline={}, candidate={})",
            baseline.openmp_enabled, candidate.openmp_enabled
        ));
    }
    if baseline.intra_op_num_threads != candidate.intra_op_num_threads {
        warnings.push(format!(
            "intra_op_num_threads differs (baseline={}, candidate={})",
            format_opt_usize(baseline.intra_op_num_threads),
            format_opt_usize(candidate.intra_op_num_threads)
        ));
    }
    if baseline.device_uri != candidate.device_uri {
        warnings.push(format!(
            "device_uri differs (baseline={}, candidate={})",
            format_opt_str(baseline.device_uri.as_deref()),
            format_opt_str(candidate.device_uri.as_deref())
        ));
    }
    if baseline.adapter_name != candidate.adapter_name {
        warnings.push(format!(
            "adapter_name differs (baseline={}, candidate={})",
            format_opt_str(baseline.adapter_name.as_deref()),
            format_opt_str(candidate.adapter_name.as_deref())
        ));
    }
    if baseline.iterations != candidate.iterations {
        warnings.push(format!(
            "iterations differs (baseline={}, candidate={})",
            baseline.iterations, candidate.iterations
        ));
    }
    if baseline.repetition_aggregates.repetitions != candidate.repetition_aggregates.repetitions {
        warnings.push(format!(
            "repetitions differs (baseline={}, candidate={})",
            baseline.repetition_aggregates.repetitions, candidate.repetition_aggregates.repetitions
        ));
    }
    if baseline.config != candidate.config {
        let diffs = diff_target_config(&baseline.config, &candidate.config);
        warnings.push(format!("config differs ({})", diffs.join(", ")));
    }
    warnings
}

fn diff_target_config(baseline: &TargetConfig, candidate: &TargetConfig) -> Vec<String> {
    let mut diffs = Vec::new();
    if baseline.tile_m != candidate.tile_m {
        diffs.push(format!("tile_m={}->{}", baseline.tile_m, candidate.tile_m));
    }
    if baseline.tile_n != candidate.tile_n {
        diffs.push(format!("tile_n={}->{}", baseline.tile_n, candidate.tile_n));
    }
    if baseline.tile_k != candidate.tile_k {
        diffs.push(format!("tile_k={}->{}", baseline.tile_k, candidate.tile_k));
    }
    if baseline.simd_width != candidate.simd_width {
        diffs.push(format!(
            "simd_width={}->{}",
            baseline.simd_width, candidate.simd_width
        ));
    }
    if baseline.wgsl_workgroup_size != candidate.wgsl_workgroup_size {
        diffs.push(format!(
            "wgsl_workgroup_size={}->{}",
            baseline.wgsl_workgroup_size, candidate.wgsl_workgroup_size
        ));
    }
    if baseline.loop_order != candidate.loop_order {
        diffs.push(format!(
            "loop_order={:?}->{:?}",
            baseline.loop_order, candidate.loop_order
        ));
    }
    if baseline.unroll_factor != candidate.unroll_factor {
        diffs.push(format!(
            "unroll_factor={}->{}",
            baseline.unroll_factor, candidate.unroll_factor
        ));
    }
    if baseline.vectorize != candidate.vectorize {
        diffs.push(format!(
            "vectorize={}->{}",
            baseline.vectorize, candidate.vectorize
        ));
    }
    if baseline.reg_tile_m != candidate.reg_tile_m {
        diffs.push(format!(
            "reg_tile_m={}->{}",
            baseline.reg_tile_m, candidate.reg_tile_m
        ));
    }
    if baseline.reg_tile_n != candidate.reg_tile_n {
        diffs.push(format!(
            "reg_tile_n={}->{}",
            baseline.reg_tile_n, candidate.reg_tile_n
        ));
    }
    if baseline.collapse_loops != candidate.collapse_loops {
        diffs.push(format!(
            "collapse_loops={}->{}",
            baseline.collapse_loops, candidate.collapse_loops
        ));
    }
    if baseline.parallel != candidate.parallel {
        diffs.push(format!(
            "parallel={}->{}",
            baseline.parallel, candidate.parallel
        ));
    }
    if baseline.intra_op_num_threads != candidate.intra_op_num_threads {
        diffs.push(format!(
            "intra_op_num_threads={}->{}",
            format_opt_usize(baseline.intra_op_num_threads),
            format_opt_usize(candidate.intra_op_num_threads)
        ));
    }
    if baseline.l2_tile_size != candidate.l2_tile_size {
        diffs.push(format!(
            "l2_tile_size={}->{}",
            baseline.l2_tile_size, candidate.l2_tile_size
        ));
    }
    if baseline.prefetch_distance != candidate.prefetch_distance {
        diffs.push(format!(
            "prefetch_distance={}->{}",
            baseline.prefetch_distance, candidate.prefetch_distance
        ));
    }
    if baseline.split_k != candidate.split_k {
        diffs.push(format!(
            "split_k={}->{}",
            baseline.split_k, candidate.split_k
        ));
    }
    if baseline.loop_skew != candidate.loop_skew {
        diffs.push(format!(
            "loop_skew={}->{}",
            baseline.loop_skew, candidate.loop_skew
        ));
    }
    if baseline.double_buffer != candidate.double_buffer {
        diffs.push(format!(
            "double_buffer={}->{}",
            baseline.double_buffer, candidate.double_buffer
        ));
    }
    if baseline.simd_isa != candidate.simd_isa {
        diffs.push(format!(
            "simd_isa={:?}->{:?}",
            baseline.simd_isa, candidate.simd_isa
        ));
    }
    if baseline.profile_ops != candidate.profile_ops {
        diffs.push(format!(
            "profile_ops={}->{}",
            baseline.profile_ops, candidate.profile_ops
        ));
    }
    if baseline.dense_const_fast_threshold != candidate.dense_const_fast_threshold {
        diffs.push(format!(
            "dense_const_fast_threshold={}->{}",
            baseline.dense_const_fast_threshold, candidate.dense_const_fast_threshold
        ));
    }
    diffs
}

fn format_opt_usize(v: Option<usize>) -> String {
    v.map_or_else(|| "none".to_string(), |n| n.to_string())
}

fn format_opt_str(v: Option<&str>) -> &str {
    v.unwrap_or("none")
}

fn compute_delta_pct(baseline: f64, candidate: f64) -> Option<f64> {
    if baseline > 0.0 {
        Some(((candidate - baseline) / baseline) * 100.0)
    } else if candidate == 0.0 {
        Some(0.0)
    } else {
        None
    }
}

fn compute_latency_delta(baseline: f64, candidate: f64) -> BenchMetricDelta {
    let delta_pct = compute_delta_pct(baseline, candidate);
    let speedup = if candidate > 0.0 {
        Some(baseline / candidate)
    } else if baseline == 0.0 {
        Some(1.0)
    } else {
        None
    };
    BenchMetricDelta {
        baseline,
        candidate,
        delta_pct,
        speedup,
    }
}

fn compute_throughput_delta(baseline: f64, candidate: f64) -> BenchMetricDelta {
    let delta_pct = compute_delta_pct(baseline, candidate);
    let speedup = if baseline > 0.0 {
        Some(candidate / baseline)
    } else if candidate == 0.0 {
        Some(1.0)
    } else {
        None
    };
    BenchMetricDelta {
        baseline,
        candidate,
        delta_pct,
        speedup,
    }
}

/// Builds a [`BenchComparisonSummary`] comparing `baseline` against `candidate`.
pub(crate) fn build_bench_comparison(
    baseline: &JitBenchmarkResult,
    candidate: &JitBenchmarkResult,
    mode: BenchComparisonMode,
    baseline_source: Option<String>,
    passes: Option<String>,
    compare_metric: BenchCompareMetric,
    max_regression: Option<f64>,
) -> BenchComparisonSummary {
    let avg_latency_ns = compute_latency_delta(baseline.avg_latency_ns, candidate.avg_latency_ns);
    let p50_latency_ns = compute_latency_delta(baseline.p50_latency_ns, candidate.p50_latency_ns);
    let p95_latency_ns = compute_latency_delta(baseline.p95_latency_ns, candidate.p95_latency_ns);
    let p99_latency_ns = compute_latency_delta(baseline.p99_latency_ns, candidate.p99_latency_ns);
    let throughput_ips =
        compute_throughput_delta(baseline.throughput_ips, candidate.throughput_ips);

    let selected_delta = match compare_metric {
        BenchCompareMetric::P50 => p50_latency_ns.delta_pct,
        BenchCompareMetric::Mean => avg_latency_ns.delta_pct,
        BenchCompareMetric::P95 => p95_latency_ns.delta_pct,
        BenchCompareMetric::P99 => p99_latency_ns.delta_pct,
    };

    let regression_gate = max_regression.map(|max_regression_pct| {
        let passed = selected_delta.is_some_and(|delta| delta <= max_regression_pct);
        BenchRegressionGate {
            metric: compare_metric,
            max_regression_pct,
            observed_delta_pct: selected_delta,
            passed,
        }
    });

    let metadata_warnings = collect_bench_metadata_warnings(baseline, candidate);

    BenchComparisonSummary {
        mode,
        baseline_source,
        passes,
        compare_metric,
        avg_latency_ns,
        p50_latency_ns,
        p95_latency_ns,
        p99_latency_ns,
        throughput_ips,
        regression_gate,
        metadata_warnings,
    }
}

/// Emits any metadata mismatch warnings to `stderr`.
pub(crate) fn emit_metadata_warnings(comparison: &BenchComparisonSummary) {
    for warning in &comparison.metadata_warnings {
        status_eprintln!("Warning: benchmark baseline metadata mismatch: {warning}");
    }
}

/// Returns an error if `--max-regression` was configured and the regression gate failed.
pub(crate) fn enforce_regression_gate(comparison: &BenchComparisonSummary) -> Result<()> {
    let Some(gate) = &comparison.regression_gate else {
        return Ok(());
    };
    if gate.passed {
        return Ok(());
    }
    let observed = match gate.observed_delta_pct {
        Some(delta) => format!("{delta:+.2}%"),
        None => "+inf%".to_string(),
    };
    anyhow::bail!(
        "Benchmark regression gate failed: {} ({}) regressed by {} (max allowed: +{:.2}%)",
        gate.metric.as_str(),
        gate.metric.result_field(),
        observed,
        gate.max_regression_pct
    );
}

fn format_delta_pct_cell(delta: Option<f64>) -> String {
    match delta {
        Some(v) => format!("{v:+.2}%"),
        None => "n/a".to_string(),
    }
}

fn format_speedup_cell(speedup: Option<f64>) -> String {
    match speedup {
        Some(v) => format!("{v:.2}x"),
        None => "inf".to_string(),
    }
}

/// Formats the human-readable baseline / pass comparison section appended to
/// `format_bench_human`.
pub(crate) fn format_bench_comparison_human(comparison: &BenchComparisonSummary) -> String {
    let mut out = String::new();
    match comparison.mode {
        BenchComparisonMode::Baseline => {
            let src = comparison.baseline_source.as_deref().unwrap_or("baseline");
            let _ = writeln!(out, "=== Baseline Comparison ({src}) ===");
        }
        BenchComparisonMode::ComparePasses => {
            let passes = comparison.passes.as_deref().unwrap_or("");
            let _ = writeln!(out, "=== Pass Comparison (unoptimized vs -p {passes}) ===");
        }
    }
    let _ = writeln!(
        out,
        "{:<15} | {:>12} | {:>12} | {:>10} | {:>8}",
        "Metric", "Baseline", "Candidate", "Delta (%)", "Speedup"
    );
    let rows = [
        ("avg_latency_ns", &comparison.avg_latency_ns),
        ("p50_latency_ns", &comparison.p50_latency_ns),
        ("p95_latency_ns", &comparison.p95_latency_ns),
        ("p99_latency_ns", &comparison.p99_latency_ns),
        ("throughput_ips", &comparison.throughput_ips),
    ];
    for (name, delta) in rows {
        let _ = writeln!(
            out,
            "{name:<15} | {:>12.2} | {:>12.2} | {:>10} | {:>8}",
            delta.baseline,
            delta.candidate,
            format_delta_pct_cell(delta.delta_pct),
            format_speedup_cell(delta.speedup),
        );
    }
    if let Some(gate) = &comparison.regression_gate {
        let status = if gate.passed { "PASSED" } else { "FAILED" };
        let observed = match gate.observed_delta_pct {
            Some(v) => format!("{v:+.2}%"),
            None => "+inf%".to_string(),
        };
        let _ = writeln!(
            out,
            "Regression Gate: {status} (metric={} [{}], observed={observed}, \
             max_regression=+{:.2}%)",
            gate.metric.as_str(),
            gate.metric.result_field(),
            gate.max_regression_pct
        );
    }
    out
}

/// Formats the structured `{baseline, candidate, comparison}` JSON output.
pub(crate) fn format_bench_comparison_json(
    baseline: &JitBenchmarkResult,
    candidate: &JitBenchmarkResult,
    comparison: &BenchComparisonSummary,
) -> Result<String> {
    let payload = BenchComparisonJsonOutput {
        baseline,
        candidate,
        comparison,
    };
    Ok(format!("{}\n", serde_json::to_string_pretty(&payload)?))
}

fn csv_escape_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn format_opt_csv_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v:.3}"),
        None => String::new(),
    }
}

/// Formats comparison rows (`baseline`, `delta_pct`, `speedup`) in the existing 16-column
/// `castforge bench --csv` schema so they can be appended directly to `format_bench_csv`.
pub(crate) fn format_bench_comparison_csv_rows(
    baseline: &JitBenchmarkResult,
    candidate: &JitBenchmarkResult,
    comparison: &BenchComparisonSummary,
) -> String {
    let mut out = String::new();
    let base_target = baseline.target.as_str();
    let base_func = csv_escape_field(&baseline.function_name);
    let base_verified = if baseline.verification_skipped {
        match baseline.verification_skip_reason {
            Some(VerificationSkipReason::PrecompiledArtifact) => "unavailable",
            _ => "skipped",
        }
    } else if baseline.numerics_verified {
        "true"
    } else {
        "false"
    };
    let _ = writeln!(
        out,
        "baseline,{base_target},{base_func},all,{},{:.3},{:.3},{:.3},\
         {:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{base_verified},{:.6e}",
        baseline.iterations,
        baseline.min_latency_ns,
        baseline.max_latency_ns,
        baseline.avg_latency_ns,
        baseline.p50_latency_ns,
        baseline.p90_latency_ns,
        baseline.p95_latency_ns,
        baseline.p99_latency_ns,
        baseline.stddev_ns,
        baseline.throughput_ips,
        baseline.max_abs_diff
    );
    let cand_target = candidate.target.as_str();
    let cand_func = csv_escape_field(&candidate.function_name);
    let _ = writeln!(
        out,
        "delta_pct,{cand_target},{cand_func},all,,,,{},{},,{},{},,{},,",
        format_opt_csv_f64(comparison.avg_latency_ns.delta_pct),
        format_opt_csv_f64(comparison.p50_latency_ns.delta_pct),
        format_opt_csv_f64(comparison.p95_latency_ns.delta_pct),
        format_opt_csv_f64(comparison.p99_latency_ns.delta_pct),
        format_opt_csv_f64(comparison.throughput_ips.delta_pct),
    );
    let _ = writeln!(
        out,
        "speedup,{cand_target},{cand_func},all,,,,{},{},,{},{},,{},,",
        format_opt_csv_f64(comparison.avg_latency_ns.speedup),
        format_opt_csv_f64(comparison.p50_latency_ns.speedup),
        format_opt_csv_f64(comparison.p95_latency_ns.speedup),
        format_opt_csv_f64(comparison.p99_latency_ns.speedup),
        format_opt_csv_f64(comparison.throughput_ips.speedup),
    );
    if let Some(gate) = &comparison.regression_gate {
        let status = if gate.passed { "passed" } else { "failed" };
        let metric = gate.metric.as_str();
        let observed = format_opt_csv_f64(gate.observed_delta_pct);
        let (mean_col, p50_col, p95_col, p99_col) = match gate.metric {
            BenchCompareMetric::Mean => (observed.as_str(), "", "", ""),
            BenchCompareMetric::P50 => ("", observed.as_str(), "", ""),
            BenchCompareMetric::P95 => ("", "", observed.as_str(), ""),
            BenchCompareMetric::P99 => ("", "", "", observed.as_str()),
        };
        let _ = writeln!(
            out,
            "regression_gate,{cand_target},{cand_func},{metric},,,,\
             {mean_col},{p50_col},,{p95_col},{p99_col},,,{status},{:.3}",
            gate.max_regression_pct
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::{CodegenTarget, JitRepetitionAggregates, JitRepetitionResult, SimdIsa};

    fn sample_bench_result(
        target: CodegenTarget,
        function_name: &str,
        avg_ns: f64,
        p50_ns: f64,
        p95_ns: f64,
        p99_ns: f64,
    ) -> JitBenchmarkResult {
        let throughput_ips = if avg_ns > 0.0 { 1e9 / avg_ns } else { 0.0 };
        JitBenchmarkResult {
            target,
            config: TargetConfig::default(),
            function_name: function_name.to_string(),
            avg_latency_ns: avg_ns,
            min_latency_ns: p50_ns * 0.9,
            max_latency_ns: p99_ns * 1.1,
            p50_latency_ns: p50_ns,
            p90_latency_ns: p95_ns * 0.95,
            p95_latency_ns: p95_ns,
            p99_latency_ns: p99_ns,
            stddev_ns: 2.0,
            throughput_ips,
            iterations: 20,
            repetition_results: vec![JitRepetitionResult {
                repetition: 0,
                iterations: 20,
                avg_latency_ns: avg_ns,
                min_latency_ns: p50_ns * 0.9,
                max_latency_ns: p99_ns * 1.1,
                p50_latency_ns: p50_ns,
                p90_latency_ns: p95_ns * 0.95,
                p95_latency_ns: p95_ns,
                p99_latency_ns: p99_ns,
                stddev_ns: 2.0,
                throughput_ips,
            }],
            repetition_aggregates: JitRepetitionAggregates {
                repetitions: 1,
                mean_avg_latency_ns: avg_ns,
                median_avg_latency_ns: avg_ns,
                stddev_avg_latency_ns: 0.0,
                mean_p50_latency_ns: p50_ns,
                median_p50_latency_ns: p50_ns,
                stddev_p50_latency_ns: 0.0,
                mean_p99_latency_ns: p99_ns,
                median_p99_latency_ns: p99_ns,
                stddev_p99_latency_ns: 0.0,
                mean_throughput_ips: throughput_ips,
                median_throughput_ips: throughput_ips,
                stddev_throughput_ips: 0.0,
            },
            outputs: vec![1.0, 2.0],
            all_outputs: Vec::new(),
            verification_skipped: false,
            verification_skip_reason: None,
            numerics_verified: true,
            max_abs_diff: 0.0,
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
    fn test_delta_math_and_speedup_ratios() {
        let base = sample_bench_result(CodegenTarget::Rust, "main", 100.0, 100.0, 120.0, 160.0);
        let cand = sample_bench_result(CodegenTarget::Rust, "main", 80.0, 110.0, 100.0, 80.0);

        let summary = build_bench_comparison(
            &base,
            &cand,
            BenchComparisonMode::Baseline,
            Some("base.json".to_string()),
            None,
            BenchCompareMetric::P50,
            Some(5.0),
        );

        assert!((summary.avg_latency_ns.delta_pct.expect("avg delta") - (-20.0)).abs() < 1e-9);
        assert!((summary.avg_latency_ns.speedup.expect("avg speedup") - 1.25).abs() < 1e-9);

        assert!((summary.p50_latency_ns.delta_pct.expect("p50 delta") - 10.0).abs() < 1e-9);
        assert!(
            (summary.p50_latency_ns.speedup.expect("p50 speedup") - (100.0 / 110.0)).abs() < 1e-9
        );

        assert!((summary.p99_latency_ns.delta_pct.expect("p99 delta") - (-50.0)).abs() < 1e-9);
        assert!((summary.p99_latency_ns.speedup.expect("p99 speedup") - 2.0).abs() < 1e-9);

        // Throughput doubled when avg latency halved; here avg went 100 -> 80 (+25% throughput).
        assert!((summary.throughput_ips.delta_pct.expect("tps delta") - 25.0).abs() < 1e-9);
        assert!((summary.throughput_ips.speedup.expect("tps speedup") - 1.25).abs() < 1e-9);

        let gate = summary.regression_gate.as_ref().expect("regression gate");
        assert!(!gate.passed);
        let err = enforce_regression_gate(&summary).expect_err("expected gate failure");
        let msg = err.to_string();
        assert!(msg.contains("p50"), "error should mention metric: {msg}");
        assert!(msg.contains("+10.00%"), "error should mention delta: {msg}");
        assert!(
            msg.contains("+5.00%"),
            "error should mention threshold: {msg}"
        );
    }

    #[test]
    fn test_metadata_mismatch_warnings_cover_all_five_fields() {
        let mut base = sample_bench_result(CodegenTarget::Rust, "fn_a", 100.0, 100.0, 110.0, 120.0);
        base.openmp_enabled = false;
        base.intra_op_num_threads = Some(1);
        base.device_uri = Some("vulkan://0".to_string());

        let mut cand = sample_bench_result(CodegenTarget::C, "fn_b", 95.0, 95.0, 105.0, 115.0);
        cand.openmp_enabled = true;
        cand.intra_op_num_threads = Some(4);
        cand.device_uri = Some("cpu://0".to_string());

        let warnings = collect_bench_metadata_warnings(&base, &cand);
        assert_eq!(warnings.len(), 5, "expected 5 warnings, got: {warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("target")));
        assert!(warnings.iter().any(|w| w.contains("function_name")));
        assert!(warnings.iter().any(|w| w.contains("openmp_enabled")));
        assert!(warnings.iter().any(|w| w.contains("intra_op_num_threads")));
        assert!(warnings.iter().any(|w| w.contains("device_uri")));
    }

    #[test]
    fn test_load_bench_baseline_valid_missing_and_invalid() {
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let valid_path = tmp_dir.join(format!("castforge_valid_baseline_{pid}.json"));
        let invalid_path = tmp_dir.join(format!("castforge_invalid_baseline_{pid}.json"));
        let missing_path = tmp_dir.join(format!("castforge_missing_baseline_{pid}.json"));

        let sample = sample_bench_result(CodegenTarget::Rust, "main", 50.0, 50.0, 60.0, 70.0);
        let json = serde_json::to_string_pretty(&sample).expect("serialize sample");
        std::fs::write(&valid_path, json).expect("write valid baseline");
        std::fs::write(&invalid_path, "{ not valid json").expect("write invalid baseline");
        let _ = std::fs::remove_file(&missing_path);

        let loaded = load_bench_baseline(&valid_path).expect("load valid baseline");
        assert_eq!(loaded.function_name, "main");
        assert!((loaded.p50_latency_ns - 50.0).abs() < 1e-9);

        let missing_err = load_bench_baseline(&missing_path)
            .expect_err("missing baseline must fail")
            .to_string();
        assert!(missing_err.contains("Failed to read benchmark baseline file"));

        let invalid_err = load_bench_baseline(&invalid_path)
            .expect_err("invalid json must fail")
            .to_string();
        assert!(invalid_err.contains("Failed to parse benchmark baseline JSON"));

        let _ = std::fs::remove_file(&valid_path);
        let _ = std::fs::remove_file(&invalid_path);
    }

    #[test]
    fn test_comparison_formatters_human_json_and_csv() {
        let base = sample_bench_result(CodegenTarget::Rust, "main", 100.0, 100.0, 120.0, 140.0);
        let cand = sample_bench_result(CodegenTarget::Rust, "main", 80.0, 80.0, 96.0, 112.0);

        let summary = build_bench_comparison(
            &base,
            &cand,
            BenchComparisonMode::ComparePasses,
            Some("unoptimized".to_string()),
            Some("O2".to_string()),
            BenchCompareMetric::Mean,
            Some(5.0),
        );

        let human = format_bench_comparison_human(&summary);
        assert!(human.contains("Pass Comparison"));
        assert!(human.contains("-20.00%"));
        assert!(human.contains("1.25x"));
        assert!(human.contains("Regression Gate: PASSED"));

        let json_str =
            format_bench_comparison_json(&base, &cand, &summary).expect("format comparison json");
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("parse comparison json");
        assert!(parsed.get("baseline").is_some());
        assert!(parsed.get("candidate").is_some());
        assert!(parsed.get("comparison").is_some());
        assert_eq!(parsed["comparison"]["mode"], "compare_passes");
        assert_eq!(parsed["comparison"]["compare_metric"], "mean");
        assert_eq!(parsed["comparison"]["regression_gate"]["passed"], true);

        let csv_rows = format_bench_comparison_csv_rows(&base, &cand, &summary);
        let lines: Vec<&str> = csv_rows.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].starts_with("baseline,"));
        assert!(lines[1].starts_with("delta_pct,"));
        assert!(lines[2].starts_with("speedup,"));
        assert!(lines[3].starts_with("regression_gate,"));
        let gate_cols: Vec<&str> = lines[3].split(',').collect();
        assert_eq!(gate_cols[3], "mean");
        assert_eq!(gate_cols[7], "-20.000");
        assert_eq!(gate_cols[14], "passed");
        assert_eq!(gate_cols[15], "5.000");
        for line in lines {
            assert_eq!(
                line.split(',').count(),
                16,
                "each CSV comparison row must have 16 columns: {line}"
            );
        }
    }

    #[test]
    fn test_load_bench_baseline_accepts_wrapped_comparison_json_and_actionable_errors() {
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let wrapped_path = tmp_dir.join(format!("castforge_wrapped_baseline_{pid}.json"));
        let bad_cand_path = tmp_dir.join(format!("castforge_bad_cand_baseline_{pid}.json"));
        let unrelated_path = tmp_dir.join(format!("castforge_unrelated_baseline_{pid}.json"));

        let base = sample_bench_result(CodegenTarget::Rust, "main", 100.0, 100.0, 120.0, 140.0);
        let cand = sample_bench_result(CodegenTarget::Rust, "main", 75.0, 72.0, 90.0, 110.0);
        let summary = build_bench_comparison(
            &base,
            &cand,
            BenchComparisonMode::Baseline,
            Some("prev.json".to_string()),
            None,
            BenchCompareMetric::P50,
            None,
        );
        let wrapped_json =
            format_bench_comparison_json(&base, &cand, &summary).expect("format wrapped json");
        std::fs::write(&wrapped_path, wrapped_json).expect("write wrapped baseline");

        let loaded = load_bench_baseline(&wrapped_path).expect("load wrapped baseline");
        assert!((loaded.avg_latency_ns - 75.0).abs() < 1e-9);
        assert!((loaded.p50_latency_ns - 72.0).abs() < 1e-9);

        // Wrapped comparison JSON with negative latency in candidate must still fail validation.
        let mut neg_cand = cand;
        neg_cand.p50_latency_ns = -1.0;
        let bad_cand_json =
            format_bench_comparison_json(&base, &neg_cand, &summary).expect("format bad cand json");
        std::fs::write(&bad_cand_path, bad_cand_json).expect("write bad cand baseline");
        let neg_err = load_bench_baseline(&bad_cand_path)
            .expect_err("negative candidate latency must fail")
            .to_string();
        assert!(neg_err.contains("p50_latency_ns"));

        // Unrelated JSON object must return actionable format guidance instead of raw serde error.
        std::fs::write(&unrelated_path, r#"{"foo": "bar"}"#).expect("write unrelated json");
        let unrelated_err = load_bench_baseline(&unrelated_path)
            .expect_err("unrelated json must fail")
            .to_string();
        assert!(
            unrelated_err.contains("JitBenchmarkResult")
                && unrelated_err.contains("{baseline, candidate, comparison}"),
            "expected actionable format error, got: {unrelated_err}"
        );
        assert!(
            !unrelated_err.contains("missing field"),
            "error should not expose raw serde missing-field error: {unrelated_err}"
        );

        let _ = std::fs::remove_file(&wrapped_path);
        let _ = std::fs::remove_file(&bad_cand_path);
        let _ = std::fs::remove_file(&unrelated_path);
    }

    #[test]
    fn test_metadata_mismatch_warnings_cover_adapter_sampling_and_config() {
        let mut base = sample_bench_result(CodegenTarget::Wgsl, "main", 100.0, 100.0, 110.0, 120.0);
        base.adapter_name = Some("NVIDIA RTX 4090".to_string());
        base.iterations = 20;
        base.repetition_aggregates.repetitions = 1;

        let mut cand = sample_bench_result(CodegenTarget::Wgsl, "main", 90.0, 90.0, 100.0, 110.0);
        cand.adapter_name = Some("llvmpipe".to_string());
        cand.iterations = 50;
        cand.repetition_aggregates.repetitions = 5;
        cand.config.tile_m = 64;
        cand.config.unroll_factor = 4;
        cand.config.simd_isa = SimdIsa::Avx2;

        let warnings = collect_bench_metadata_warnings(&base, &cand);
        assert_eq!(warnings.len(), 4, "expected 4 warnings, got: {warnings:?}");
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("adapter_name") && w.contains("llvmpipe")),
            "missing adapter_name warning: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("iterations") && w.contains("20") && w.contains("50")),
            "missing iterations warning: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("repetitions") && w.contains("1") && w.contains("5")),
            "missing repetitions warning: {warnings:?}"
        );
        let cfg_warn = warnings
            .iter()
            .find(|w| w.starts_with("config differs"))
            .expect("missing config warning");
        assert!(cfg_warn.contains("tile_m="), "missing tile_m: {cfg_warn}");
        assert!(
            cfg_warn.contains("unroll_factor="),
            "missing unroll_factor: {cfg_warn}"
        );
        assert!(
            cfg_warn.contains("simd_isa="),
            "missing simd_isa: {cfg_warn}"
        );
    }

    #[test]
    fn test_comparison_csv_regression_gate_omitted_without_threshold_and_records_failure() {
        let base = sample_bench_result(CodegenTarget::Rust, "main", 100.0, 100.0, 120.0, 140.0);
        let cand = sample_bench_result(CodegenTarget::Rust, "main", 110.0, 125.0, 130.0, 150.0);

        let no_gate = build_bench_comparison(
            &base,
            &cand,
            BenchComparisonMode::Baseline,
            Some("base.json".to_string()),
            None,
            BenchCompareMetric::P50,
            None,
        );
        let no_gate_csv = format_bench_comparison_csv_rows(&base, &cand, &no_gate);
        let no_gate_lines: Vec<&str> = no_gate_csv.lines().collect();
        assert_eq!(no_gate_lines.len(), 3);
        assert!(
            !no_gate_lines
                .iter()
                .any(|l| l.starts_with("regression_gate,"))
        );

        let failed_gate = build_bench_comparison(
            &base,
            &cand,
            BenchComparisonMode::Baseline,
            Some("base.json".to_string()),
            None,
            BenchCompareMetric::P50,
            Some(5.0),
        );
        let failed_csv = format_bench_comparison_csv_rows(&base, &cand, &failed_gate);
        let failed_lines: Vec<&str> = failed_csv.lines().collect();
        assert_eq!(failed_lines.len(), 4);
        assert!(failed_lines[3].starts_with("regression_gate,"));
        let cols: Vec<&str> = failed_lines[3].split(',').collect();
        assert_eq!(cols.len(), 16);
        assert_eq!(cols[3], "p50");
        assert_eq!(cols[8], "25.000");
        assert_eq!(cols[14], "failed");
        assert_eq!(cols[15], "5.000");
    }
}
