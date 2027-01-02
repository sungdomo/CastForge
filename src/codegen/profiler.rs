//! Per-operator runtime profiling data structures, interpreter collector ([`OpProfiler`]),
//! deterministic ASCII latency table formatting, and Chrome Trace Event Format export.

use super::table_format::{format_result_cell, format_scaled_ns, write_seven_col_table};
use crate::ir::{Attribute, Dim, Module, OpId, Operation};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

/// Sub-microsecond threshold (in nanoseconds) below which monotonic timer overhead is significant.
const SUB_MICROSECOND_NS: f64 = 1_000.0;

/// Timing source provenance indicating GPU hardware/driver timestamp queries (`TIMESTAMP_QUERY`).
pub const TIMING_SOURCE_GPU_TIMESTAMP: &str = "gpu_timestamp";

/// Timing source provenance indicating serialized per-stage host synchronization fallback.
pub const TIMING_SOURCE_HOST_SYNC_FALLBACK: &str = "host_sync_fallback";

/// Static IR metadata extracted for a profiled operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpProfileMeta {
    /// Deterministic sequential index of the operation in execution/IR order.
    pub op_index: usize,
    /// Formatted SSA result name (e.g., `"%0"`, `"%hidden"`, or `"()"`).
    pub result_name: String,
    /// Full operator name (e.g., `"stablehlo.dot_general"` or `"castforge.rms_norm"`).
    pub op_name: String,
    /// Operator dialect (e.g., `"stablehlo"`, `"castforge"`, `"func"`).
    pub dialect: String,
    /// Result tensor shape formatted as `"DxD..."` (empty for non-tensor results).
    pub shape: String,
    /// Result tensor element dtype (empty for non-tensor results).
    pub dtype: String,
}

/// Aggregated wall-clock runtime profile record for a single IR operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpProfileRecord {
    /// Deterministic sequential index of the operation in execution/IR order.
    pub op_index: usize,
    /// Formatted SSA result name (e.g., `"%0"`, `"%hidden"`, or `"()"`).
    pub result_name: String,
    /// Full operator name (e.g., `"stablehlo.dot_general"` or `"castforge.rms_norm"`).
    pub op_name: String,
    /// Operator dialect (e.g., `"stablehlo"`, `"castforge"`, `"func"`).
    pub dialect: String,
    /// Result tensor shape formatted as `"DxD..."`.
    pub shape: String,
    /// Result tensor element dtype (e.g., `"f32"`).
    pub dtype: String,
    /// Number of timed executions of this operation.
    pub calls: u64,
    /// Minimum observed execution latency in nanoseconds.
    pub min_ns: f64,
    /// Mean execution latency in nanoseconds (`total_ns / calls`).
    pub avg_ns: f64,
    /// Total accumulated execution latency in nanoseconds across all calls.
    pub total_ns: f64,
    /// Percentage share of total profiled operator time (`0.0..=100.0`).
    pub pct_total: f64,
    /// Optional timing source provenance (e.g., `"gpu_timestamp"` or `"host_sync_fallback"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_source: Option<String>,
}

/// Returns a stable, unique non-zero numeric thread ID for the calling thread.
pub fn current_trace_tid() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static THREAD_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }
    THREAD_TID.with(|&id| id)
}

/// Single Chrome Trace Event Format complete (`"X"`) span in microseconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSpan {
    /// Event display name (operator name).
    pub name: String,
    /// Event category (dialect or target).
    pub cat: String,
    /// Start timestamp in microseconds relative to trace origin.
    pub ts_us: f64,
    /// Duration in microseconds.
    pub dur_us: f64,
    /// Formatted SSA result name.
    pub result_name: String,
    /// Result tensor shape string.
    pub shape: String,
    /// Result tensor element dtype string.
    pub dtype: String,
    /// Execution call count associated with this operator.
    pub calls: u64,
    /// Optional timing source provenance (e.g., `"gpu_timestamp"` or `"host_sync_fallback"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_source: Option<String>,
    /// Optional OS process ID (`pid`) recorded when the span was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Optional stable numeric thread ID (`tid`) recorded when the span was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tid: Option<u64>,
}

/// Returns `true` if `op` is a non-metadata compute operation eligible for per-op timing.
///
/// Skips `func.return`, `stablehlo.return`, and `stablehlo.constant`. Also skips `func.call`
/// wrappers targeting an internal function in `module` to avoid double-counting callee ops.
pub(crate) fn is_profiled_op(module: &Module, op: &Operation) -> bool {
    if op.is_op("func", "return")
        || op.is_op("stablehlo", "return")
        || op.is_op("stablehlo", "constant")
    {
        return false;
    }
    if op.is_op("func", "call") {
        let callee_sym = match op.attributes.get("callee") {
            Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => s.trim_start_matches('@'),
            _ => "",
        };
        let is_internal = module.functions().into_iter().any(|fid| {
            module.ops[fid]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                == Some(callee_sym)
        });
        if is_internal {
            return false;
        }
    }
    true
}

/// Returns `true` if `op` should be instrumented in Rust/C99 codegen loops.
pub(crate) fn is_profiled_codegen_op(module: &Module, op: &Operation) -> bool {
    !op.results.is_empty() && is_profiled_op(module, op)
}

/// Extracts formatted [`OpProfileMeta`] for `op_id` at sequential index `op_index`.
pub(crate) fn op_profile_metadata(module: &Module, op_id: OpId, op_index: usize) -> OpProfileMeta {
    let op = &module.ops[op_id];
    let (op_name, dialect) = if op.name.name == "composite" {
        if let Some(Attribute::String(comp_name)) = op.attributes.get("name") {
            let d = comp_name
                .split_once('.')
                .map(|(lhs, _)| lhs.to_string())
                .unwrap_or_else(|| op.name.dialect.clone());
            (comp_name.clone(), d)
        } else {
            (op.name.full_name(), op.name.dialect.clone())
        }
    } else if op.is_op("func", "call") {
        let callee = match op.attributes.get("callee") {
            Some(Attribute::SymbolRef(s)) | Some(Attribute::String(s)) => {
                s.trim_start_matches('@').to_string()
            }
            _ => "callee".to_string(),
        };
        (format!("func.call(@{callee})"), "func".to_string())
    } else {
        (op.name.full_name(), op.name.dialect.clone())
    };

    let (result_name, shape, dtype) = if let Some(&res_val) = op.results.first() {
        let raw_ssa = module.values[res_val].ssa_name.as_deref().unwrap_or("()");
        let res_fmt = format_result_cell(raw_ssa);
        let (sh, dt) = if let Some(t) = module.values[res_val].ty.as_tensor() {
            let sh_str = if t.shape.is_empty() {
                "scalar".to_string()
            } else {
                t.shape
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => n.to_string(),
                        Dim::Dynamic => "?".to_string(),
                        Dim::Symbolic(s) => s.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join("x")
            };
            (sh_str, t.dtype.to_string())
        } else {
            (String::new(), String::new())
        };
        (res_fmt, sh, dt)
    } else {
        ("()".to_string(), String::new(), String::new())
    };

    OpProfileMeta {
        op_index,
        result_name,
        op_name,
        dialect,
        shape,
        dtype,
    }
}

/// Collects metadata for every instrumented operation in `module` in deterministic codegen order.
pub(crate) fn collect_module_profiled_ops(module: &Module) -> Vec<OpProfileMeta> {
    let mut out = Vec::new();
    for fn_op_id in module.functions() {
        let fn_op = &module.ops[fn_op_id];
        let Some(&reg_id) = fn_op.regions.first() else {
            continue;
        };
        let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        for &op_id in &module.blocks[blk_id].ops {
            let op = &module.ops[op_id];
            if is_profiled_codegen_op(module, op) {
                let idx = out.len();
                out.push(op_profile_metadata(module, op_id, idx));
            }
        }
    }
    out
}

/// Sorts `records` by `total_ns` descending (tie-breaking deterministically by `op_index`)
/// and populates `pct_total`.
pub fn finalize_op_profile_records(records: &mut [OpProfileRecord]) {
    let total_op_ns: f64 = records.iter().map(|r| r.total_ns).sum();
    for rec in records.iter_mut() {
        rec.pct_total = if total_op_ns > 0.0 {
            (rec.total_ns / total_op_ns) * 100.0
        } else {
            0.0
        };
    }
    records.sort_by(|a, b| {
        b.total_ns
            .total_cmp(&a.total_ns)
            .then_with(|| a.op_index.cmp(&b.op_index))
    });
}

/// Accumulator for a single `OpId` inside [`OpProfiler`].
struct OpAccum {
    meta: OpProfileMeta,
    calls: u64,
    min_ns: f64,
    total_ns: f64,
}

/// Opt-in per-operator runtime profiler for the reference IR interpreter (`eval.rs`).
pub struct OpProfiler {
    origin: Instant,
    op_to_slot: HashMap<OpId, usize>,
    accums: Vec<OpAccum>,
    spans: Vec<(OpId, TraceSpan)>,
}

impl Default for OpProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl OpProfiler {
    /// Creates a new [`OpProfiler`] anchored at the current monotonic timestamp.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            op_to_slot: HashMap::new(),
            accums: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Records a single execution of `op_id` starting at `op_start` and lasting `elapsed_ns`.
    pub fn record(&mut self, module: &Module, op_id: OpId, op_start: Instant, elapsed_ns: f64) {
        let dur_ns = elapsed_ns.max(0.0);
        let slot = if let Some(&existing) = self.op_to_slot.get(&op_id) {
            existing
        } else {
            let idx = self.accums.len();
            let meta = op_profile_metadata(module, op_id, idx);
            self.op_to_slot.insert(op_id, idx);
            self.accums.push(OpAccum {
                meta,
                calls: 0,
                min_ns: f64::MAX,
                total_ns: 0.0,
            });
            idx
        };

        let acc = &mut self.accums[slot];
        acc.calls += 1;
        acc.total_ns += dur_ns;
        if dur_ns < acc.min_ns {
            acc.min_ns = dur_ns;
        }

        let ts_us = op_start
            .saturating_duration_since(self.origin)
            .as_secs_f64()
            * 1e6;
        let span = TraceSpan {
            name: acc.meta.op_name.clone(),
            cat: acc.meta.dialect.clone(),
            ts_us,
            dur_us: dur_ns / 1e3,
            result_name: acc.meta.result_name.clone(),
            shape: acc.meta.shape.clone(),
            dtype: acc.meta.dtype.clone(),
            calls: 1,
            timing_source: None,
            pid: Some(std::process::id()),
            tid: Some(current_trace_tid()),
        };
        self.spans.push((op_id, span));
    }

    /// Builds aggregated [`OpProfileRecord`] entries sorted by `total_ns` descending.
    pub fn build_records(&self) -> Vec<OpProfileRecord> {
        let mut records: Vec<OpProfileRecord> = self
            .accums
            .iter()
            .filter(|a| a.calls > 0)
            .map(|a| {
                let avg_ns = a.total_ns / (a.calls as f64);
                let min_ns = if a.min_ns.is_finite() && a.min_ns < f64::MAX {
                    a.min_ns
                } else {
                    0.0
                };
                OpProfileRecord {
                    op_index: a.meta.op_index,
                    result_name: a.meta.result_name.clone(),
                    op_name: a.meta.op_name.clone(),
                    dialect: a.meta.dialect.clone(),
                    shape: a.meta.shape.clone(),
                    dtype: a.meta.dtype.clone(),
                    calls: a.calls,
                    min_ns,
                    avg_ns,
                    total_ns: a.total_ns,
                    pct_total: 0.0,
                    timing_source: None,
                }
            })
            .collect();
        finalize_op_profile_records(&mut records);
        records
    }

    /// Returns chronological [`TraceSpan`] events for Chrome Trace export, annotating each span
    /// with its operator's total call count.
    pub fn trace_spans(&self) -> Vec<TraceSpan> {
        self.spans
            .iter()
            .map(|(op_id, span)| {
                let mut s = span.clone();
                if let Some(&slot) = self.op_to_slot.get(op_id) {
                    s.calls = self.accums[slot].calls;
                }
                s
            })
            .collect()
    }
}

/// Builds chronological [`TraceSpan`] entries from aggregated JIT [`OpProfileRecord`]s
/// (ordered by `op_index`, using each op's average latency per iteration).
pub fn trace_spans_from_records(records: &[OpProfileRecord], target: &str) -> Vec<TraceSpan> {
    let mut ordered: Vec<&OpProfileRecord> = records.iter().collect();
    ordered.sort_by_key(|r| r.op_index);

    let mut cursor_us = 0.0_f64;
    let mut spans = Vec::with_capacity(ordered.len());
    for rec in ordered {
        let dur_us = (rec.avg_ns / 1e3).max(0.0);
        let cat = if rec.dialect.is_empty() {
            target.to_string()
        } else {
            format!("{},{target}", rec.dialect)
        };
        spans.push(TraceSpan {
            name: rec.op_name.clone(),
            cat,
            ts_us: cursor_us,
            dur_us,
            result_name: rec.result_name.clone(),
            shape: rec.shape.clone(),
            dtype: rec.dtype.clone(),
            calls: rec.calls,
            timing_source: rec.timing_source.clone(),
            pid: None,
            tid: None,
        });
        cursor_us += dur_us;
    }
    spans
}

/// Renders a deterministic ASCII table of per-operator runtime timings sorted by `total_ns`
/// descending.
///
/// When `whole_fn_avg_ns` is provided (from `castforge bench`), reports the summed per-op average
/// latency alongside whole-function average latency. Emits a transparency footnote whenever any
/// profiled operation runs in under 1 microsecond.
pub fn format_op_profile_table(
    records: &[OpProfileRecord],
    whole_fn_avg_ns: Option<f64>,
) -> String {
    let mut sorted = records.to_vec();
    finalize_op_profile_records(&mut sorted);

    let headers = [
        "Result",
        "Operation",
        "Calls",
        "Min",
        "Avg",
        "Total",
        "Share",
    ];
    let rows: Vec<[String; 7]> = sorted
        .iter()
        .map(|op| {
            [
                format_result_cell(&op.result_name),
                op.op_name.clone(),
                op.calls.to_string(),
                format_scaled_ns(op.min_ns),
                format_scaled_ns(op.avg_ns),
                format_scaled_ns(op.total_ns),
                format!("{:.1}%", op.pct_total),
            ]
        })
        .collect();

    let mut out = String::new();
    let _ = writeln!(out, "=== Per-Operator Runtime Profile ===");
    write_seven_col_table(
        &mut out,
        headers,
        &rows,
        "(no timed non-metadata operations recorded)",
    );

    let sum_total_ns: f64 = sorted.iter().map(|r| r.total_ns).sum();
    let sum_avg_ns: f64 = sorted.iter().map(|r| r.avg_ns).sum();
    if let Some(fn_ns) = whole_fn_avg_ns {
        let _ = writeln!(
            out,
            "Sum of Ops (avg/iter): {} | Sum of Ops (total): {} | Whole Function (avg): {}",
            format_scaled_ns(sum_avg_ns),
            format_scaled_ns(sum_total_ns),
            format_scaled_ns(fn_ns),
        );
    } else {
        let _ = writeln!(
            out,
            "Sum of Ops (total): {} across {} ops",
            format_scaled_ns(sum_total_ns),
            sorted.len(),
        );
    }

    let has_host_sync_fallback = sorted
        .iter()
        .any(|r| r.timing_source.as_deref() == Some(TIMING_SOURCE_HOST_SYNC_FALLBACK));
    let has_gpu_timestamp = sorted
        .iter()
        .any(|r| r.timing_source.as_deref() == Some(TIMING_SOURCE_GPU_TIMESTAMP));
    if has_host_sync_fallback {
        let _ = writeln!(
            out,
            "Timing source: {TIMING_SOURCE_HOST_SYNC_FALLBACK} \
             (serialized per-stage host synchronization)"
        );
        let _ = writeln!(
            out,
            "Note: GPU timestamp queries were unavailable; stage timings used \
             {TIMING_SOURCE_HOST_SYNC_FALLBACK} and include host submission/poll overhead."
        );
    } else if has_gpu_timestamp {
        let _ = writeln!(
            out,
            "Timing source: {TIMING_SOURCE_GPU_TIMESTAMP} (WebGPU TIMESTAMP_QUERY)"
        );
    }

    let has_sub_us = sorted.iter().any(|r| r.avg_ns < SUB_MICROSECOND_NS);
    if has_sub_us {
        let _ = writeln!(
            out,
            "Note: Sub-microsecond ops (< 1.00 us) may reflect monotonic timer overhead; \
             treat fine-grained timings as approximate."
        );
    }
    out
}

/// Serializes `spans` into Perfetto / `chrome://tracing` Chrome Trace Event Format JSON.
pub fn serialize_chrome_trace_json(spans: &[TraceSpan], target: &str) -> Result<String> {
    serialize_chrome_trace_json_with_metadata(spans, target, None)
}

/// Serializes `spans` into Perfetto / `chrome://tracing` Chrome Trace Event Format JSON,
/// optionally attaching a top-level `"otherData"` metadata object (e.g., span truncation stats).
pub fn serialize_chrome_trace_json_with_metadata(
    spans: &[TraceSpan],
    target: &str,
    other_data: Option<&serde_json::Value>,
) -> Result<String> {
    let events: Vec<serde_json::Value> = spans
        .iter()
        .map(|s| {
            let cat = if s.cat.is_empty() {
                target.to_string()
            } else {
                s.cat.clone()
            };
            let mut args = serde_json::json!({
                "result": s.result_name,
                "shape": s.shape,
                "dtype": s.dtype,
                "calls": s.calls,
            });
            if let (Some(src), Some(obj)) = (s.timing_source.as_deref(), args.as_object_mut()) {
                obj.insert("timing_source".to_string(), serde_json::json!(src));
            }
            serde_json::json!({
                "name": s.name,
                "cat": cat,
                "ph": "X",
                "ts": s.ts_us,
                "dur": s.dur_us,
                "pid": s.pid.unwrap_or(1),
                "tid": s.tid.unwrap_or(1),
                "args": args,
            })
        })
        .collect();
    let mut doc = serde_json::Map::new();
    doc.insert("traceEvents".to_string(), serde_json::Value::Array(events));
    doc.insert("displayTimeUnit".to_string(), serde_json::json!("ns"));
    if let Some(meta) = other_data {
        doc.insert("otherData".to_string(), meta.clone());
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(doc))
        .context("Failed to serialize Chrome Trace JSON")
}

/// Writes Chrome Trace Event Format JSON for `spans` to `path`.
pub fn write_chrome_trace(path: &Path, spans: &[TraceSpan], target: &str) -> Result<()> {
    write_chrome_trace_with_metadata(path, spans, target, None)
}

/// Writes Chrome Trace Event Format JSON for `spans` and optional `"otherData"` metadata to `path`.
pub fn write_chrome_trace_with_metadata(
    path: &Path,
    spans: &[TraceSpan],
    target: &str,
    other_data: Option<&serde_json::Value>,
) -> Result<()> {
    let json = serialize_chrome_trace_json_with_metadata(spans, target, other_data)?;
    std::fs::write(path, format!("{json}\n"))
        .with_context(|| format!("Failed to write Chrome Trace JSON to {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_records() -> Vec<OpProfileRecord> {
        vec![
            OpProfileRecord {
                op_index: 0,
                result_name: "%0".to_string(),
                op_name: "stablehlo.add".to_string(),
                dialect: "stablehlo".to_string(),
                shape: "4x4".to_string(),
                dtype: "f32".to_string(),
                calls: 10,
                min_ns: 120.0,
                avg_ns: 150.0,
                total_ns: 1_500.0,
                pct_total: 0.0,
                timing_source: None,
            },
            OpProfileRecord {
                op_index: 1,
                result_name: "%1".to_string(),
                op_name: "stablehlo.dot_general".to_string(),
                dialect: "stablehlo".to_string(),
                shape: "4x4".to_string(),
                dtype: "f32".to_string(),
                calls: 10,
                min_ns: 800.0,
                avg_ns: 850.0,
                total_ns: 8_500.0,
                pct_total: 0.0,
                timing_source: None,
            },
        ]
    }

    #[test]
    fn test_format_table_sorts_descending_and_warns_sub_us() {
        let recs = sample_records();
        let table = format_op_profile_table(&recs, Some(1_100.0));
        let dot_pos = table.find("stablehlo.dot_general");
        let add_pos = table.find("stablehlo.add");
        assert!(dot_pos.is_some() && add_pos.is_some());
        assert!(dot_pos < add_pos, "dot_general should rank before add");
        assert!(table.contains("85.0%"));
        assert!(table.contains("15.0%"));
        assert!(table.contains("Whole Function (avg):"));
        assert!(table.contains("Sub-microsecond ops"));
    }

    #[test]
    fn test_serialize_chrome_trace_schema() {
        let mut recs = sample_records();
        finalize_op_profile_records(&mut recs);
        let spans = trace_spans_from_records(&recs, "rust");
        let json_str = serialize_chrome_trace_json(&spans, "rust").expect("serialize trace");
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("parse chrome trace json");
        let events = parsed
            .get("traceEvents")
            .and_then(|v| v.as_array())
            .expect("traceEvents array");
        assert_eq!(events.len(), 2);
        // Ordered chronologically by op_index (add then dot_general)
        assert_eq!(events[0]["name"], "stablehlo.add");
        assert_eq!(events[0]["ph"], "X");
        assert_eq!(events[0]["pid"], 1);
        assert_eq!(events[0]["tid"], 1);
        assert_eq!(events[0]["cat"], "stablehlo,rust");
        assert_eq!(events[0]["args"]["result"], "%0");
        assert_eq!(events[0]["args"]["shape"], "4x4");
        assert_eq!(events[0]["args"]["dtype"], "f32");
        assert_eq!(events[0]["args"]["calls"], 10);
        assert!(events[0]["args"].get("timing_source").is_none());
        assert_eq!(events[1]["name"], "stablehlo.dot_general");
    }

    #[test]
    fn test_timing_source_table_and_chrome_trace_provenance() {
        let mut gpu_recs = sample_records();
        for rec in &mut gpu_recs {
            rec.timing_source = Some(TIMING_SOURCE_GPU_TIMESTAMP.to_string());
        }
        let gpu_table = format_op_profile_table(&gpu_recs, None);
        assert!(gpu_table.contains("Timing source: gpu_timestamp"));
        assert!(!gpu_table.contains("host_sync_fallback"));

        let gpu_spans = trace_spans_from_records(&gpu_recs, "wgsl");
        let gpu_json: serde_json::Value = serde_json::from_str(
            &serialize_chrome_trace_json(&gpu_spans, "wgsl").expect("serialize gpu trace"),
        )
        .expect("parse gpu trace");
        assert_eq!(
            gpu_json["traceEvents"][0]["args"]["timing_source"],
            TIMING_SOURCE_GPU_TIMESTAMP
        );

        let mut fb_recs = sample_records();
        for rec in &mut fb_recs {
            rec.timing_source = Some(TIMING_SOURCE_HOST_SYNC_FALLBACK.to_string());
        }
        let fb_table = format_op_profile_table(&fb_recs, None);
        assert!(fb_table.contains("Timing source: host_sync_fallback"));
        assert!(fb_table.contains("GPU timestamp queries were unavailable"));

        let fb_spans = trace_spans_from_records(&fb_recs, "wgsl");
        let fb_json: serde_json::Value = serde_json::from_str(
            &serialize_chrome_trace_json(&fb_spans, "wgsl").expect("serialize fallback trace"),
        )
        .expect("parse fallback trace");
        assert_eq!(
            fb_json["traceEvents"][0]["args"]["timing_source"],
            TIMING_SOURCE_HOST_SYNC_FALLBACK
        );
    }

    #[test]
    fn test_serialize_chrome_trace_pid_tid_and_other_data() {
        let main_tid = current_trace_tid();
        assert_eq!(main_tid, current_trace_tid());
        let worker_tid = std::thread::spawn(current_trace_tid)
            .join()
            .expect("worker thread");
        assert_ne!(main_tid, worker_tid);

        let spans = vec![
            TraceSpan {
                name: "op_a".to_string(),
                cat: "compiled".to_string(),
                ts_us: 1.0,
                dur_us: 2.0,
                result_name: "%0".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: Some(4242),
                tid: Some(worker_tid),
            },
            TraceSpan {
                name: "op_b".to_string(),
                cat: "compiled".to_string(),
                ts_us: 3.0,
                dur_us: 1.0,
                result_name: "%1".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: None,
                tid: None,
            },
        ];
        let meta = serde_json::json!({
            "truncated": true,
            "dropped_spans": 5,
            "max_spans": 2,
        });
        let raw = serialize_chrome_trace_json_with_metadata(&spans, "compiled", Some(&meta))
            .expect("serialize with metadata");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
        assert_eq!(parsed["traceEvents"][0]["pid"], 4242);
        assert_eq!(parsed["traceEvents"][0]["tid"], worker_tid);
        assert_eq!(parsed["traceEvents"][1]["pid"], 1);
        assert_eq!(parsed["traceEvents"][1]["tid"], 1);
        assert_eq!(parsed["otherData"]["truncated"], true);
        assert_eq!(parsed["otherData"]["dropped_spans"], 5);
        assert_eq!(parsed["otherData"]["max_spans"], 2);
    }
}
