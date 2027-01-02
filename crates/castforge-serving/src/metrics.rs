//! Lock-free, zero-dependency atomic metrics collector for Prometheus exposition (`GET /metrics`)
//! and KServe v2 model statistics (`GET /v2/models/<name>[/versions/<ver>]/stats`).

use crate::protocol::{InferenceStats, ModelStatistics, ModelStatisticsResponse, StatDuration};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// Canonical Prometheus text exposition format `Content-Type` header value (version 0.0.4).
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Fixed latency histogram upper bounds in nanoseconds and their Prometheus `le` label strings.
const LATENCY_BUCKETS: &[(u64, &str)] = &[
    (500_000, "0.0005"),
    (1_000_000, "0.001"),
    (2_500_000, "0.0025"),
    (5_000_000, "0.005"),
    (10_000_000, "0.01"),
    (25_000_000, "0.025"),
    (50_000_000, "0.05"),
    (100_000_000, "0.1"),
    (250_000_000, "0.25"),
    (500_000_000, "0.5"),
    (1_000_000_000, "1"),
    (2_500_000_000, "2.5"),
    (5_000_000_000, "5"),
    (10_000_000_000, "10"),
];

const NUM_FINITE_BUCKETS: usize = LATENCY_BUCKETS.len();

fn duration_to_nanos_u64(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn escape_prometheus_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

#[derive(Default)]
struct AtomicStatDuration {
    count: AtomicU64,
    ns: AtomicU64,
}

impl AtomicStatDuration {
    fn record(&self, duration: Duration) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.ns
            .fetch_add(duration_to_nanos_u64(duration), Ordering::Relaxed);
    }

    fn snapshot(&self) -> StatDuration {
        StatDuration {
            count: self.count.load(Ordering::Relaxed),
            ns: self.ns.load(Ordering::Relaxed),
        }
    }
}

struct LatencyHistogram {
    /// Non-cumulative per-bucket counts: `0..NUM_FINITE_BUCKETS` map to `LATENCY_BUCKETS`,
    /// and index `NUM_FINITE_BUCKETS` counts observations exceeding the largest finite bound.
    buckets: [AtomicU64; NUM_FINITE_BUCKETS + 1],
    sum_nanos: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_nanos: AtomicU64::new(0),
        }
    }
}

impl LatencyHistogram {
    fn observe(&self, duration: Duration) {
        let nanos = duration_to_nanos_u64(duration);
        let idx = LATENCY_BUCKETS
            .iter()
            .position(|&(bound_ns, _)| nanos <= bound_ns)
            .unwrap_or(NUM_FINITE_BUCKETS);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    fn write_prometheus_series(
        &self,
        out: &mut String,
        name: &str,
        escaped_model: &str,
        escaped_version: &str,
    ) {
        let mut cumulative = 0u64;
        for (idx, &(_, le_label)) in LATENCY_BUCKETS.iter().enumerate() {
            cumulative = cumulative.saturating_add(self.buckets[idx].load(Ordering::Relaxed));
            let _ = writeln!(
                out,
                "{name}_bucket{{model=\"{escaped_model}\",version=\"{escaped_version}\",\
                 le=\"{le_label}\"}} {cumulative}"
            );
        }
        cumulative =
            cumulative.saturating_add(self.buckets[NUM_FINITE_BUCKETS].load(Ordering::Relaxed));
        let _ = writeln!(
            out,
            "{name}_bucket{{model=\"{escaped_model}\",version=\"{escaped_version}\",\
             le=\"+Inf\"}} {cumulative}"
        );
        let sum_secs = self.sum_nanos.load(Ordering::Relaxed) as f64 / 1_000_000_000.0;
        let _ = writeln!(
            out,
            "{name}_sum{{model=\"{escaped_model}\",version=\"{escaped_version}\"}} {sum_secs:.9}"
        );
        let _ = writeln!(
            out,
            "{name}_count{{model=\"{escaped_model}\",version=\"{escaped_version}\"}} {cumulative}"
        );
    }
}

/// Per-`(model, version)` atomic counters, histograms, and KServe v2 duration stats.
#[derive(Default)]
struct ModelMetrics {
    inference_success_total: AtomicU64,
    inference_client_error_total: AtomicU64,
    inference_server_error_total: AtomicU64,
    inference_count_total: AtomicU64,
    execution_count_total: AtomicU64,
    request_duration: LatencyHistogram,
    queue_duration: LatencyHistogram,
    compute_duration: LatencyHistogram,
    stat_success: AtomicStatDuration,
    stat_fail: AtomicStatDuration,
    stat_queue: AtomicStatDuration,
    stat_compute_input: AtomicStatDuration,
    stat_compute_infer: AtomicStatDuration,
    stat_compute_output: AtomicStatDuration,
}

impl ModelMetrics {
    fn snapshot(&self, model: &str, version: &str) -> ModelStatistics {
        let success = self.stat_success.snapshot();
        ModelStatistics {
            name: model.to_string(),
            version: version.to_string(),
            inference_count: self.inference_count_total.load(Ordering::Relaxed),
            execution_count: self.execution_count_total.load(Ordering::Relaxed),
            inference_stats: InferenceStats {
                success,
                fail: self.stat_fail.snapshot(),
                queue: self.stat_queue.snapshot(),
                compute_input: self.stat_compute_input.snapshot(),
                compute_infer: self.stat_compute_infer.snapshot(),
                compute_output: self.stat_compute_output.snapshot(),
            },
        }
    }
}

/// Owned RAII guard that increments `active_requests` on creation and decrements it on drop.
pub(crate) struct ActiveRequestGuard {
    metrics: Arc<ServingMetrics>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Multi-model atomic metrics collector shared across HTTP server threads.
///
/// Entries are keyed by registry-resolved `(model_name, version)` pairs so untrusted URL paths
/// cannot grow metric cardinality unboundedly.
pub struct ServingMetrics {
    models: RwLock<BTreeMap<(String, String), Arc<ModelMetrics>>>,
    overload_rejections_total: AtomicU64,
    active_requests: AtomicUsize,
    queued_connections: Arc<AtomicUsize>,
}

impl ServingMetrics {
    /// Creates a new multi-model collector sharing the server's `queued_connections` gauge.
    pub fn new(queued_connections: Arc<AtomicUsize>) -> Self {
        Self {
            models: RwLock::new(BTreeMap::new()),
            overload_rejections_total: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            queued_connections,
        }
    }

    fn get_or_create_model(&self, model: &str, version: &str) -> Option<Arc<ModelMetrics>> {
        if let Ok(guard) = self.models.read()
            && let Some(entry) = guard.get(&(model.to_string(), version.to_string()))
        {
            return Some(Arc::clone(entry));
        }
        let mut guard = self.models.write().ok()?;
        let entry = guard
            .entry((model.to_string(), version.to_string()))
            .or_insert_with(|| Arc::new(ModelMetrics::default()));
        Some(Arc::clone(entry))
    }

    /// Marks a request as active until the returned guard is dropped.
    pub(crate) fn enter_active_request(self: &Arc<Self>) -> ActiveRequestGuard {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        ActiveRequestGuard {
            metrics: Arc::clone(self),
        }
    }

    /// Records a 503 overload rejection caused by worker queue saturation.
    pub fn record_overload_rejection(&self) {
        self.overload_rejections_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Records a successful inference request for a registry-resolved `(model, version)`.
    #[expect(clippy::too_many_arguments)]
    pub fn record_inference_success(
        &self,
        model: &str,
        version: &str,
        queue_wait: Duration,
        compute_input: Duration,
        compute_infer: Duration,
        compute_output: Duration,
        total: Duration,
    ) {
        self.record_inference_success_with_counts(
            model,
            version,
            1,
            1,
            queue_wait,
            compute_input,
            compute_infer,
            compute_output,
            total,
        );
    }

    /// Records a successful inference request with explicit KServe v2 `inference_count` and
    /// `execution_count` increments (used by dynamic batching).
    #[expect(clippy::too_many_arguments)]
    pub fn record_inference_success_with_counts(
        &self,
        model: &str,
        version: &str,
        inference_count_delta: u64,
        execution_count_delta: u64,
        queue_wait: Duration,
        compute_input: Duration,
        compute_infer: Duration,
        compute_output: Duration,
        total: Duration,
    ) {
        let Some(entry) = self.get_or_create_model(model, version) else {
            return;
        };
        entry
            .inference_success_total
            .fetch_add(1, Ordering::Relaxed);
        entry
            .inference_count_total
            .fetch_add(inference_count_delta, Ordering::Relaxed);
        entry
            .execution_count_total
            .fetch_add(execution_count_delta, Ordering::Relaxed);
        entry.request_duration.observe(total);
        entry.queue_duration.observe(queue_wait);
        entry.compute_duration.observe(compute_infer);
        entry.stat_success.record(total);
        entry.stat_queue.record(queue_wait);
        entry.stat_compute_input.record(compute_input);
        entry.stat_compute_infer.record(compute_infer);
        entry.stat_compute_output.record(compute_output);
    }

    /// Records a failed inference request (`is_server_error` distinguishes 5xx vs 4xx).
    #[expect(clippy::too_many_arguments)]
    pub fn record_inference_failure(
        &self,
        model: &str,
        version: &str,
        is_server_error: bool,
        queue_wait: Duration,
        compute_input: Option<Duration>,
        compute_infer: Option<Duration>,
        total: Duration,
    ) {
        let Some(entry) = self.get_or_create_model(model, version) else {
            return;
        };
        if is_server_error {
            entry
                .inference_server_error_total
                .fetch_add(1, Ordering::Relaxed);
        } else {
            entry
                .inference_client_error_total
                .fetch_add(1, Ordering::Relaxed);
        }
        entry.request_duration.observe(total);
        entry.queue_duration.observe(queue_wait);
        entry.stat_fail.record(total);
        entry.stat_queue.record(queue_wait);
        if let Some(dur) = compute_input {
            entry.stat_compute_input.record(dur);
        }
        if let Some(dur) = compute_infer {
            entry.compute_duration.observe(dur);
            entry.stat_compute_infer.record(dur);
        }
    }

    /// Builds a KServe v2 [`ModelStatisticsResponse`] for a registry-resolved `model` and
    /// optional `version`.
    pub fn kserve_model_stats(
        &self,
        model: &str,
        requested_version: Option<&str>,
    ) -> ModelStatisticsResponse {
        let ver = requested_version.unwrap_or("");
        let snapshot = self
            .models
            .read()
            .ok()
            .and_then(|guard| guard.get(&(model.to_string(), ver.to_string())).cloned())
            .map_or_else(
                || ModelMetrics::default().snapshot(model, ver),
                |entry| entry.snapshot(model, ver),
            );
        ModelStatisticsResponse {
            model_stats: vec![snapshot],
        }
    }

    /// Builds a KServe v2 [`ModelStatisticsResponse`] for `model` across all provided loaded
    /// `versions`, preserving their order and synthesizing zeroed snapshots when no traffic entry
    /// exists.
    pub fn kserve_model_versions_stats(
        &self,
        model: &str,
        versions: &[String],
    ) -> ModelStatisticsResponse {
        let guard = self.models.read().ok();
        let model_stats = versions
            .iter()
            .map(|ver| {
                guard
                    .as_ref()
                    .and_then(|map| map.get(&(model.to_string(), ver.clone())))
                    .map_or_else(
                        || ModelMetrics::default().snapshot(model, ver),
                        |entry| entry.snapshot(model, ver),
                    )
            })
            .collect();
        ModelStatisticsResponse { model_stats }
    }

    /// Builds a KServe v2 [`ModelStatisticsResponse`] across all provided loaded
    /// `(model, versions)` pairs (such as from [`crate::ModelRegistry::loaded_summary`]),
    /// preserving their deterministic order, synthesizing zeroed snapshots for idle versions, and
    /// omitting unloaded models.
    pub fn kserve_loaded_models_stats(
        &self,
        loaded_models: &[(String, Vec<String>)],
    ) -> ModelStatisticsResponse {
        let guard = self.models.read().ok();
        let mut model_stats = Vec::new();
        for (model, versions) in loaded_models {
            for ver in versions {
                let snapshot = guard
                    .as_ref()
                    .and_then(|map| map.get(&(model.clone(), ver.clone())))
                    .map_or_else(
                        || ModelMetrics::default().snapshot(model, ver),
                        |entry| entry.snapshot(model, ver),
                    );
                model_stats.push(snapshot);
            }
        }
        ModelStatisticsResponse { model_stats }
    }

    /// Builds a KServe v2 [`ModelStatisticsResponse`] across all recorded `(model, version)`
    /// entries for `GET /v2/models/stats`.
    pub fn kserve_all_models_stats(&self) -> ModelStatisticsResponse {
        let mut model_stats = Vec::new();
        if let Ok(guard) = self.models.read() {
            for ((name, ver), entry) in guard.iter() {
                model_stats.push(entry.snapshot(name, ver));
            }
        }
        ModelStatisticsResponse { model_stats }
    }

    /// Renders all counters, gauges, and latency histograms in Prometheus text exposition format
    /// (version 0.0.4), emitting one `# HELP` and `# TYPE` header per metric family.
    pub fn render_prometheus(&self) -> String {
        let overload = self.overload_rejections_total.load(Ordering::Relaxed);
        let active = self.active_requests.load(Ordering::Acquire);
        let queued = self.queued_connections.load(Ordering::Acquire);
        let snapshot: Vec<(String, String, Arc<ModelMetrics>)> = self
            .models
            .read()
            .map(|guard| {
                guard
                    .iter()
                    .map(|((m, v), entry)| {
                        (
                            escape_prometheus_label(m),
                            escape_prometheus_label(v),
                            Arc::clone(entry),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut out = String::with_capacity(4096);

        let _ = writeln!(
            out,
            "# HELP castforge_inference_requests_total Total KServe v2 inference requests."
        );
        let _ = writeln!(out, "# TYPE castforge_inference_requests_total counter");
        for (model, ver, entry) in &snapshot {
            let success = entry.inference_success_total.load(Ordering::Relaxed);
            let client_err = entry.inference_client_error_total.load(Ordering::Relaxed);
            let server_err = entry.inference_server_error_total.load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "castforge_inference_requests_total{{model=\"{model}\",version=\"{ver}\",\
                 status=\"success\"}} {success}"
            );
            let _ = writeln!(
                out,
                "castforge_inference_requests_total{{model=\"{model}\",version=\"{ver}\",\
                 status=\"client_error\"}} {client_err}"
            );
            let _ = writeln!(
                out,
                "castforge_inference_requests_total{{model=\"{model}\",version=\"{ver}\",\
                 status=\"server_error\"}} {server_err}"
            );
        }

        let _ = writeln!(
            out,
            "# HELP castforge_overload_rejections_total Total connections rejected with HTTP 503."
        );
        let _ = writeln!(out, "# TYPE castforge_overload_rejections_total counter");
        let _ = writeln!(out, "castforge_overload_rejections_total {overload}");

        let _ = writeln!(
            out,
            "# HELP castforge_requests_active Current number of active in-flight HTTP requests."
        );
        let _ = writeln!(out, "# TYPE castforge_requests_active gauge");
        let _ = writeln!(out, "castforge_requests_active {active}");

        let _ = writeln!(
            out,
            "# HELP castforge_connections_queued Current number of connections queued for workers."
        );
        let _ = writeln!(out, "# TYPE castforge_connections_queued gauge");
        let _ = writeln!(out, "castforge_connections_queued {queued}");

        let _ = writeln!(
            out,
            "# HELP castforge_inference_request_duration_seconds \
             End-to-end KServe v2 inference request duration in seconds."
        );
        let _ = writeln!(
            out,
            "# TYPE castforge_inference_request_duration_seconds histogram"
        );
        for (model, ver, entry) in &snapshot {
            entry.request_duration.write_prometheus_series(
                &mut out,
                "castforge_inference_request_duration_seconds",
                model,
                ver,
            );
        }

        let _ = writeln!(
            out,
            "# HELP castforge_inference_queue_duration_seconds \
             Worker queue wait duration before inference handling in seconds."
        );
        let _ = writeln!(
            out,
            "# TYPE castforge_inference_queue_duration_seconds histogram"
        );
        for (model, ver, entry) in &snapshot {
            entry.queue_duration.write_prometheus_series(
                &mut out,
                "castforge_inference_queue_duration_seconds",
                model,
                ver,
            );
        }

        let _ = writeln!(
            out,
            "# HELP castforge_inference_compute_duration_seconds \
             Model backend inference execution duration in seconds."
        );
        let _ = writeln!(
            out,
            "# TYPE castforge_inference_compute_duration_seconds histogram"
        );
        for (model, ver, entry) in &snapshot {
            entry.compute_duration.write_prometheus_series(
                &mut out,
                "castforge_inference_compute_duration_seconds",
                model,
                ver,
            );
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape_prometheus_label() {
        assert_eq!(escape_prometheus_label("simple_model"), "simple_model");
        assert_eq!(escape_prometheus_label("a\\b\"c\nd"), "a\\\\b\\\"c\\nd");
    }

    #[test]
    fn test_metrics_counters_gauges_histograms_and_kserve_stats() {
        let queued = Arc::new(AtomicUsize::new(3));
        let metrics = Arc::new(ServingMetrics::new(Arc::clone(&queued)));

        {
            let _guard = metrics.enter_active_request();
            let active_text = metrics.render_prometheus();
            assert!(active_text.contains("castforge_requests_active 1\n"));
            assert!(active_text.contains("castforge_connections_queued 3\n"));
        }

        metrics.record_inference_success(
            "add_vec",
            "1",
            Duration::from_micros(200),
            Duration::from_micros(300),
            Duration::from_millis(2),
            Duration::from_micros(100),
            Duration::from_millis(3),
        );
        metrics.record_inference_failure(
            "add_vec",
            "1",
            false,
            Duration::from_micros(50),
            None,
            None,
            Duration::from_micros(400),
        );
        metrics.record_inference_failure(
            "add_vec",
            "1",
            true,
            Duration::from_micros(100),
            Some(Duration::from_micros(200)),
            Some(Duration::from_secs(12)),
            Duration::from_secs(12),
        );
        metrics.record_inference_success(
            "mul_vec",
            "2",
            Duration::from_micros(10),
            Duration::from_micros(20),
            Duration::from_micros(30),
            Duration::from_micros(40),
            Duration::from_micros(100),
        );
        metrics.record_overload_rejection();
        queued.store(0, Ordering::Release);

        let stats = metrics.kserve_model_stats("add_vec", Some("1"));
        assert_eq!(stats.model_stats.len(), 1);
        let entry = &stats.model_stats[0];
        assert_eq!(entry.name, "add_vec");
        assert_eq!(entry.version, "1");
        assert_eq!(entry.inference_count, 1);
        assert_eq!(entry.execution_count, 1);
        assert_eq!(entry.inference_stats.success.count, 1);
        assert_eq!(entry.inference_stats.success.ns, 3_000_000);
        assert_eq!(entry.inference_stats.fail.count, 2);
        assert_eq!(entry.inference_stats.queue.count, 3);
        assert_eq!(entry.inference_stats.compute_input.count, 2);
        assert_eq!(entry.inference_stats.compute_infer.count, 2);
        assert_eq!(entry.inference_stats.compute_output.count, 1);

        let all_stats = metrics.kserve_all_models_stats();
        assert_eq!(all_stats.model_stats.len(), 2);
        assert_eq!(all_stats.model_stats[0].name, "add_vec");
        assert_eq!(all_stats.model_stats[1].name, "mul_vec");

        let prom = metrics.render_prometheus();
        assert_eq!(
            prom.matches("# HELP castforge_inference_requests_total ")
                .count(),
            1
        );
        assert_eq!(
            prom.matches("# TYPE castforge_inference_request_duration_seconds histogram")
                .count(),
            1
        );
        assert!(prom.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"success\"} 1\n"
        ));
        assert!(prom.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"client_error\"} 1\n"
        ));
        assert!(prom.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"server_error\"} 1\n"
        ));
        assert!(prom.contains("castforge_overload_rejections_total 1\n"));
        assert!(prom.contains("castforge_requests_active 0\n"));
        assert!(prom.contains("castforge_connections_queued 0\n"));
        assert!(prom.contains(
            "castforge_inference_request_duration_seconds_bucket{\
             model=\"add_vec\",version=\"1\",le=\"0.0005\"} 1\n"
        ));
        assert!(prom.contains(
            "castforge_inference_request_duration_seconds_bucket{\
             model=\"add_vec\",version=\"1\",le=\"0.005\"} 2\n"
        ));
        assert!(prom.contains(
            "castforge_inference_request_duration_seconds_bucket{\
             model=\"add_vec\",version=\"1\",le=\"+Inf\"} 3\n"
        ));
        assert!(prom.contains(
            "castforge_inference_request_duration_seconds_count{\
             model=\"add_vec\",version=\"1\"} 3\n"
        ));
        assert!(prom.contains(
            "castforge_inference_compute_duration_seconds_count{\
             model=\"add_vec\",version=\"1\"} 2\n"
        ));
    }

    #[test]
    fn test_kserve_model_versions_and_loaded_models_stats_synthesize_zeroes() {
        let queued = Arc::new(AtomicUsize::new(0));
        let metrics = ServingMetrics::new(queued);

        metrics.record_inference_success(
            "canary",
            "1",
            Duration::from_micros(10),
            Duration::from_micros(20),
            Duration::from_micros(30),
            Duration::from_micros(40),
            Duration::from_micros(100),
        );
        metrics.record_inference_success(
            "unloaded_model",
            "1",
            Duration::from_micros(5),
            Duration::from_micros(5),
            Duration::from_micros(5),
            Duration::from_micros(5),
            Duration::from_micros(20),
        );

        let versions = vec!["1".to_string(), "2".to_string(), "10".to_string()];
        let per_model = metrics.kserve_model_versions_stats("canary", &versions);
        assert_eq!(per_model.model_stats.len(), 3);
        assert_eq!(per_model.model_stats[0].version, "1");
        assert_eq!(per_model.model_stats[0].inference_count, 1);
        assert_eq!(per_model.model_stats[1].version, "2");
        assert_eq!(per_model.model_stats[1].inference_count, 0);
        assert_eq!(per_model.model_stats[2].version, "10");
        assert_eq!(per_model.model_stats[2].inference_count, 0);

        let loaded = vec![
            ("alpha".to_string(), vec!["1".to_string()]),
            ("canary".to_string(), vec!["1".to_string(), "2".to_string()]),
        ];
        let all_loaded = metrics.kserve_loaded_models_stats(&loaded);
        assert_eq!(all_loaded.model_stats.len(), 3);
        assert_eq!(all_loaded.model_stats[0].name, "alpha");
        assert_eq!(all_loaded.model_stats[0].version, "1");
        assert_eq!(all_loaded.model_stats[0].inference_count, 0);
        assert_eq!(all_loaded.model_stats[1].name, "canary");
        assert_eq!(all_loaded.model_stats[1].version, "1");
        assert_eq!(all_loaded.model_stats[1].inference_count, 1);
        assert_eq!(all_loaded.model_stats[2].name, "canary");
        assert_eq!(all_loaded.model_stats[2].version, "2");
        assert_eq!(all_loaded.model_stats[2].inference_count, 0);
    }
}
