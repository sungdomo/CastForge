//! Zero-dependency W3C Trace Context propagation, request correlation IDs, and structured HTTP
//! access logging for `castforge-serving`.

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::hash_map::RandomState;
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Maximum accepted byte length for an incoming `X-Request-Id` header value.
pub const MAX_REQUEST_ID_LEN: usize = 128;

/// Maximum accepted byte length for an incoming `tracestate` header value (W3C Trace Context
/// recommendation).
pub const MAX_TRACESTATE_LEN: usize = 512;

const TRACEPARENT_LEN: usize = 55;
const DEFAULT_TRACE_FLAGS: &str = "01";

static ID_SEED: OnceLock<[u8; 32]> = OnceLock::new();
static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn process_seed() -> &'static [u8; 32] {
    ID_SEED.get_or_init(|| {
        let mut hasher = Sha256::new();
        let now_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        hasher.update(now_nanos.to_le_bytes());
        hasher.update(std::process::id().to_le_bytes());
        // `RandomState::new()` draws OS entropy via std's random source without unsafe code.
        for i in 0u64..4 {
            let state = RandomState::new();
            let mut h = state.build_hasher();
            h.write_u64(i);
            hasher.update(h.finish().to_le_bytes());
        }
        let elapsed = Instant::now().elapsed().as_nanos();
        hasher.update(elapsed.to_le_bytes());
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    })
}

fn next_random_bytes(domain: &[u8]) -> [u8; 32] {
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(process_seed());
    hasher.update(domain);
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn generate_non_zero_hex<const N: usize>(domain: &[u8]) -> String {
    let raw = next_random_bytes(domain);
    let mut slice = [0u8; N];
    slice.copy_from_slice(&raw[..N]);
    if slice.iter().all(|&b| b == 0) {
        slice[N - 1] = 1;
    }
    encode_lower_hex(&slice)
}

/// Generates a unique 128-bit W3C trace ID (32 lowercase hex characters, never all-zero).
pub fn generate_trace_id() -> String {
    generate_non_zero_hex::<16>(b"trace-id")
}

/// Generates a unique 64-bit W3C span ID (16 lowercase hex characters, never all-zero).
pub fn generate_span_id() -> String {
    generate_non_zero_hex::<8>(b"span-id")
}

/// Generates a unique UUID-v4-formatted request correlation ID.
pub fn generate_request_id() -> String {
    let raw = next_random_bytes(b"request-id");
    let mut b = [0u8; 16];
    b.copy_from_slice(&raw[..16]);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{}-{}-{}-{}-{}",
        encode_lower_hex(&b[0..4]),
        encode_lower_hex(&b[4..6]),
        encode_lower_hex(&b[6..8]),
        encode_lower_hex(&b[8..10]),
        encode_lower_hex(&b[10..16]),
    )
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_all_zero_ascii(s: &str) -> bool {
    s.bytes().all(|b| b == b'0')
}

/// Returns `true` when `val` is a valid `X-Request-Id` value: non-empty, bounded length, and
/// printable ASCII without control characters.
pub fn is_valid_request_id(val: &str) -> bool {
    !val.is_empty()
        && val.len() <= MAX_REQUEST_ID_LEN
        && val.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Returns `true` when `val` is a valid `tracestate` header value: non-empty, bounded length, and
/// printable ASCII without control characters.
pub fn is_valid_tracestate(val: &str) -> bool {
    !val.is_empty()
        && val.len() <= MAX_TRACESTATE_LEN
        && val.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Parsed W3C Trace Context version `00` fields from an incoming `traceparent` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTraceParent {
    /// 32 lowercase hex characters (non-zero).
    pub trace_id: String,
    /// 16 lowercase hex characters (non-zero).
    pub parent_id: String,
    /// 2 lowercase hex characters.
    pub trace_flags: String,
}

/// Validates and parses an incoming W3C `traceparent` header (version `00` format).
pub fn parse_traceparent(raw: &str) -> Option<ParsedTraceParent> {
    if raw.len() != TRACEPARENT_LEN {
        return None;
    }
    let mut parts = raw.split('-');
    let version = parts.next()?;
    let trace_id = parts.next()?;
    let parent_id = parts.next()?;
    let trace_flags = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if version != "00" || trace_id.len() != 32 || parent_id.len() != 16 || trace_flags.len() != 2 {
        return None;
    }
    if !is_lower_hex(trace_id)
        || !is_lower_hex(parent_id)
        || !is_lower_hex(trace_flags)
        || is_all_zero_ascii(trace_id)
        || is_all_zero_ascii(parent_id)
    {
        return None;
    }
    Some(ParsedTraceParent {
        trace_id: trace_id.to_string(),
        parent_id: parent_id.to_string(),
        trace_flags: trace_flags.to_string(),
    })
}

/// Active W3C Trace Context for a single HTTP request handled by CastForge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    /// 32 lowercase hex trace identifier (inherited from valid `traceparent` or freshly generated).
    pub trace_id: String,
    /// 16 lowercase hex span identifier generated for this server request.
    pub span_id: String,
    /// Optional 16 lowercase hex parent span identifier from a valid incoming `traceparent`.
    pub parent_span_id: Option<String>,
    /// 2 lowercase hex W3C trace flags.
    pub trace_flags: String,
    /// Optional `tracestate` preserved only when both incoming `traceparent` and `tracestate` were
    /// valid.
    pub tracestate: Option<String>,
}

impl TraceContext {
    /// Generates a fresh root trace context with a new trace ID and span ID.
    pub fn generate() -> Self {
        Self {
            trace_id: generate_trace_id(),
            span_id: generate_span_id(),
            parent_span_id: None,
            trace_flags: DEFAULT_TRACE_FLAGS.to_string(),
            tracestate: None,
        }
    }

    /// Constructs a trace context from optional incoming `traceparent` and `tracestate` headers.
    ///
    /// When `traceparent` is missing or invalid, a fresh trace context is generated and any
    /// incoming `tracestate` is discarded per the W3C Trace Context specification.
    pub fn from_incoming(traceparent: Option<&str>, tracestate: Option<&str>) -> Self {
        if let Some(parsed) = traceparent.and_then(parse_traceparent) {
            let valid_state = tracestate
                .filter(|s| is_valid_tracestate(s))
                .map(str::to_owned);
            Self {
                trace_id: parsed.trace_id,
                span_id: generate_span_id(),
                parent_span_id: Some(parsed.parent_id),
                trace_flags: parsed.trace_flags,
                tracestate: valid_state,
            }
        } else {
            Self::generate()
        }
    }

    /// Formats the outgoing W3C `traceparent` header value for this server span.
    pub fn traceparent_header(&self) -> String {
        format!("00-{}-{}-{}", self.trace_id, self.span_id, self.trace_flags)
    }
}

/// Per-request correlation context carrying `X-Request-Id` and W3C [`TraceContext`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestContext {
    /// Validated incoming `X-Request-Id` or a freshly generated unique ID.
    pub request_id: String,
    /// Active W3C Trace Context for this request.
    pub trace: TraceContext,
}

impl RequestContext {
    /// Generates a fresh correlation context with new `request_id`, `trace_id`, and `span_id`.
    pub fn generate() -> Self {
        Self {
            request_id: generate_request_id(),
            trace: TraceContext::generate(),
        }
    }

    /// Builds a [`RequestContext`] from optional raw incoming correlation headers, falling back to
    /// freshly generated IDs for any missing or malformed values.
    pub fn from_headers(
        request_id: Option<&str>,
        traceparent: Option<&str>,
        tracestate: Option<&str>,
    ) -> Self {
        let resolved_request_id = request_id
            .filter(|val| is_valid_request_id(val))
            .map_or_else(generate_request_id, str::to_owned);
        let trace = TraceContext::from_incoming(traceparent, tracestate);
        Self {
            request_id: resolved_request_id,
            trace,
        }
    }

    /// Formats the outgoing HTTP response correlation headers (`X-Request-Id`, `traceparent`, and
    /// optional `tracestate`), each terminated by `\r\n`.
    pub fn format_response_headers(&self) -> String {
        let traceparent = self.trace.traceparent_header();
        let mut out = String::with_capacity(128);
        let _ = write!(
            out,
            "X-Request-Id: {}\r\ntraceparent: {traceparent}\r\n",
            self.request_id
        );
        if let Some(ref tracestate) = self.trace.tracestate {
            let _ = write!(out, "tracestate: {tracestate}\r\n");
        }
        out
    }
}

/// Output format for structured HTTP access logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessLogFormat {
    /// Human-readable single-line `key=value` log entries.
    #[default]
    Text,
    /// Structured single-line JSON log entries.
    Json,
}

impl AccessLogFormat {
    /// Returns the canonical lowercase CLI name (`"text"` or `"json"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
        }
    }
}

/// Returns `true` for health/readiness/liveness and Prometheus scrape paths that are omitted from
/// access logs unless `--access-log-health` is enabled.
pub fn is_health_or_metrics_path(path: &str) -> bool {
    path == "/health" || path == "/metrics" || path.starts_with("/v2/health/")
}

/// Structured per-request access log record emitted after writing an HTTP response.
#[derive(Debug, Clone, Serialize)]
pub struct AccessLogRecord {
    /// UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
    pub timestamp: String,
    /// HTTP request method (e.g. `GET`, `POST`, or `-` for pre-header parse failures).
    pub method: String,
    /// HTTP route path without query string (or `-` for pre-header parse failures).
    pub path: String,
    /// HTTP response status code.
    pub status: u16,
    /// HTTP response body size in bytes (`0` for 204 responses).
    pub response_bytes: usize,
    /// End-to-end request latency in milliseconds.
    pub latency_ms: f64,
    /// Optional worker/batch queue wait duration in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_wait_ms: Option<f64>,
    /// Optional model inference execution duration in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_ms: Option<f64>,
    /// Request correlation ID (`X-Request-Id`).
    pub request_id: String,
    /// W3C trace ID (32 lowercase hex characters).
    pub trace_id: String,
    /// W3C server span ID (16 lowercase hex characters).
    pub span_id: String,
    /// Optional resolved model name for model routes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional resolved model version for model routes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

impl AccessLogRecord {
    /// Formats this record as a single log line (without trailing newline) in `format`.
    pub fn format_line(&self, format: AccessLogFormat) -> String {
        match format {
            AccessLogFormat::Text => self.format_text_line(),
            AccessLogFormat::Json => serde_json::to_string(self).unwrap_or_else(|_| {
                format!(
                    "{{\"timestamp\":\"{}\",\"status\":{},\"request_id\":\"{}\"}}",
                    self.timestamp,
                    self.status,
                    sanitize_text_token(&self.request_id)
                )
            }),
        }
    }

    fn format_text_line(&self) -> String {
        let mut line = String::with_capacity(192);
        let _ = write!(
            line,
            "{} {} {} status={} bytes={} latency_ms={:.3}",
            self.timestamp,
            sanitize_text_token(&self.method),
            sanitize_text_token(&self.path),
            self.status,
            self.response_bytes,
            self.latency_ms,
        );
        if let Some(queue_wait_ms) = self.queue_wait_ms {
            let _ = write!(line, " queue_wait_ms={queue_wait_ms:.3}");
        }
        if let Some(inference_ms) = self.inference_ms {
            let _ = write!(line, " inference_ms={inference_ms:.3}");
        }
        let _ = write!(
            line,
            " request_id={} trace_id={} span_id={}",
            sanitize_text_token(&self.request_id),
            sanitize_text_token(&self.trace_id),
            sanitize_text_token(&self.span_id),
        );
        if let Some(ref model) = self.model {
            let _ = write!(line, " model={}", sanitize_text_token(model));
        }
        if let Some(ref version) = self.version {
            let _ = write!(line, " version={}", sanitize_text_token(version));
        }
        line
    }
}

/// Converts a [`Duration`] to milliseconds rounded to 3 decimal places.
pub fn duration_to_ms(dur: Duration) -> f64 {
    let raw = dur.as_secs_f64() * 1000.0;
    (raw * 1000.0).round() / 1000.0
}

/// Formats `time` as a UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`) without external crates.
pub fn format_utc_iso8601(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();

    let days_since_epoch = i64::try_from(total_secs / 86_400).unwrap_or(0);
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    let (year, month, day) = civil_from_days(days_since_epoch);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Howard Hinnant's Gregorian civil-from-days algorithm (days since 1970-01-01).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Sanitizes a string token for single-line text access logs, neutralizing CR, LF, NUL, ANSI
/// escapes, other control characters, and whitespace so attacker-controlled values cannot forge
/// additional log lines or fields.
pub fn sanitize_text_token(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_control() {
            match ch {
                '\r' => out.push_str("\\r"),
                '\n' => out.push_str("\\n"),
                '\t' => out.push_str("\\t"),
                _ => {
                    let _ = write!(out, "\\u{{{:x}}}", ch as u32);
                }
            }
        } else if ch.is_whitespace() {
            out.push_str("%20");
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() { "-".to_string() } else { out }
}

/// Sink destination for [`AccessLogger`].
#[derive(Clone)]
pub(crate) enum AccessLogSink {
    Stderr,
    Writer(Arc<Mutex<dyn Write + Send>>),
}

/// Thread-safe structured HTTP access logger writing one atomic line per completed request.
#[derive(Clone)]
pub(crate) struct AccessLogger {
    format: AccessLogFormat,
    log_health: bool,
    sink: AccessLogSink,
}

impl AccessLogger {
    pub(crate) fn new(
        format: AccessLogFormat,
        log_health: bool,
        custom_writer: Option<Arc<Mutex<dyn Write + Send>>>,
    ) -> Self {
        let sink = match custom_writer {
            Some(w) => AccessLogSink::Writer(w),
            None => AccessLogSink::Stderr,
        };
        Self {
            format,
            log_health,
            sink,
        }
    }

    pub(crate) fn should_log_path(&self, path: &str) -> bool {
        self.log_health || !is_health_or_metrics_path(path)
    }

    pub(crate) fn log(&self, record: &AccessLogRecord) {
        if !self.should_log_path(&record.path) {
            return;
        }
        let mut line = record.format_line(self.format);
        line.push('\n');
        self.write_atomic(line.as_bytes());
    }

    fn write_atomic(&self, bytes: &[u8]) {
        match &self.sink {
            AccessLogSink::Stderr => {
                let stderr = io::stderr();
                let mut handle = stderr.lock();
                let _ = handle.write_all(bytes);
            }
            AccessLogSink::Writer(writer) => {
                if let Ok(mut guard) = writer.lock() {
                    let _ = guard.write_all(bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn test_parse_traceparent_valid_and_invalid() {
        let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let parsed = parse_traceparent(valid).expect("valid traceparent");
        assert_eq!(parsed.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(parsed.parent_id, "00f067aa0ba902b7");
        assert_eq!(parsed.trace_flags, "01");

        let invalid_cases = [
            "",
            // Wrong version
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            // All-zero trace_id
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            // All-zero parent_id
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            // Uppercase hex rejected per W3C spec
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00F067AA0BA902B7-01",
            // Wrong lengths / extra parts
            "00-4bf92f3577b34da6-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            // Non-hex
            "00-4bf92f3577b34da6a3ce929d0e0e473g-00f067aa0ba902b7-01",
        ];
        for bad in invalid_cases {
            assert!(
                parse_traceparent(bad).is_none(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn test_request_context_propagation_and_fallback() {
        let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ts = "congo=t61rcWkgMzE,rojo=00f067aa0ba902b7";
        let ctx = RequestContext::from_headers(Some("req-abc-123"), Some(tp), Some(ts));
        assert_eq!(ctx.request_id, "req-abc-123");
        assert_eq!(ctx.trace.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(
            ctx.trace.parent_span_id.as_deref(),
            Some("00f067aa0ba902b7")
        );
        assert_ne!(ctx.trace.span_id, "00f067aa0ba902b7");
        assert_eq!(ctx.trace.trace_flags, "01");
        assert_eq!(ctx.trace.tracestate.as_deref(), Some(ts));
        assert!(parse_traceparent(&ctx.trace.traceparent_header()).is_some());

        // Malformed X-Request-Id (newline / control char / too long) falls back to generated ID.
        let long_id = "a".repeat(MAX_REQUEST_ID_LEN + 1);
        for bad_id in ["", "bad\nid", "bad\rid", "bad\x00id", long_id.as_str()] {
            let fallback = RequestContext::from_headers(Some(bad_id), None, Some(ts));
            assert_ne!(fallback.request_id, bad_id);
            assert!(is_valid_request_id(&fallback.request_id));
            // Without valid traceparent, tracestate must be dropped.
            assert!(fallback.trace.tracestate.is_none());
            assert!(parse_traceparent(&fallback.trace.traceparent_header()).is_some());
        }
    }

    #[test]
    fn test_format_utc_iso8601_known_dates() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2024-02-29T23:59:59.999Z = 1709251199s + 999ms
        let leap = UNIX_EPOCH + Duration::new(1_709_251_199, 999_000_000);
        assert_eq!(format_utc_iso8601(leap), "2024-02-29T23:59:59.999Z");
        // 2026-01-01T00:00:00.000Z = 1767225600s
        let y2026 = UNIX_EPOCH + Duration::from_secs(1_767_225_600);
        assert_eq!(format_utc_iso8601(y2026), "2026-01-01T00:00:00.000Z");
    }

    #[test]
    fn test_access_log_formatting_and_sanitization() {
        let rec = AccessLogRecord {
            timestamp: "2026-01-01T00:00:00.123Z".to_string(),
            method: "POST".to_string(),
            path: "/v2/models/foo\r\ninjected/infer".to_string(),
            status: 200,
            response_bytes: 42,
            latency_ms: 1.5,
            queue_wait_ms: Some(0.25),
            inference_ms: Some(0.75),
            request_id: "req-1".to_string(),
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4736".to_string(),
            span_id: "00f067aa0ba902b7".to_string(),
            model: Some("foo".to_string()),
            version: Some("1".to_string()),
        };

        let text = rec.format_line(AccessLogFormat::Text);
        assert!(!text.contains('\n') && !text.contains('\r'));
        assert!(text.contains("/v2/models/foo\\r\\ninjected/infer"));
        assert!(text.contains("status=200"));
        assert!(text.contains("bytes=42"));
        assert!(text.contains("request_id=req-1"));
        assert!(text.contains("trace_id=4bf92f3577b34da6a3ce929d0e0e4736"));
        assert!(text.contains("span_id=00f067aa0ba902b7"));
        assert!(text.contains("model=foo"));
        assert!(text.contains("version=1"));

        let json_line = rec.format_line(AccessLogFormat::Json);
        assert!(!json_line.contains('\n') && !json_line.contains('\r'));
        let parsed: Value = serde_json::from_str(&json_line).expect("valid JSON access log");
        assert_eq!(parsed["status"], 200);
        assert_eq!(parsed["response_bytes"], 42);
        assert_eq!(parsed["request_id"], "req-1");
        assert_eq!(parsed["trace_id"], "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(parsed["span_id"], "00f067aa0ba902b7");
        assert_eq!(parsed["model"], "foo");
        assert_eq!(parsed["version"], "1");
    }

    #[test]
    fn test_health_and_metrics_path_filtering() {
        assert!(is_health_or_metrics_path("/health"));
        assert!(is_health_or_metrics_path("/metrics"));
        assert!(is_health_or_metrics_path("/v2/health/live"));
        assert!(is_health_or_metrics_path("/v2/health/ready"));
        assert!(!is_health_or_metrics_path("/v2"));
        assert!(!is_health_or_metrics_path("/v2/models/foo/infer"));
    }
}
