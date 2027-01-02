//! Minimal pure-Rust HTTP/1.1 KServe Open Inference Protocol v2 server with a bounded worker
//! thread pool, request body caps, header read timeouts, and graceful shutdown.

use crate::access_log::{
    AccessLogFormat, AccessLogRecord, AccessLogger, MAX_TRACESTATE_LEN, RequestContext,
    duration_to_ms, format_utc_iso8601,
};
use crate::batcher::{
    BatchCoordinatorConfig, BatchCoordinatorShared, BatchExecutionWork, BatchSubmitError,
    BatchSubmitter, CompletedBatchItem, OutputBuffer, run_batch_coordinator, run_batch_executor,
};
use crate::metrics::{ActiveRequestGuard, PROMETHEUS_CONTENT_TYPE, ServingMetrics};
use crate::protocol::{
    CASTFORGE_PLATFORM, ErrorResponse, HealthLiveResponse, HealthReadyResponse,
    KSERVE_DATATYPE_FP32, KSERVE_EXT_BINARY_DATA, KSERVE_EXT_MODEL_CONFIGURATION,
    KSERVE_EXT_MODEL_REPOSITORY, KSERVE_EXT_STATISTICS, KServeDataType, LegacyHealthResponse,
    ModelConfigDynamicBatching, ModelConfigResponse, ModelMetadataResponse, RepositoryIndexRequest,
    SelectedOutputSpec, ServerMetadataResponse, StreamingInferenceRequest,
    StreamingInferenceResponse, StreamingResponseOutput, StreamingTensorData,
    validate_and_extract_streaming_inputs_with_batching,
};
use crate::registry::{ModelControlMode, ModelRegistry, decode_and_validate_http_model_name};
use crate::security::ApiKeyVerifier;
use crate::{ServingError, ServingResult};
use flate2::Compression;
use flate2::read::{GzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};
use mio::net::TcpStream as MioTcpStream;
use mio::{Events, Interest, Poll, Token, Waker};
use serde::Serialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io::{ErrorKind, IoSlice, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(windows)]
use std::os::windows::io::OwnedSocket;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};
use zeroize::Zeroize;

/// Default maximum HTTP request body size (`16 MiB`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum HTTP request header block size (`64 KiB`).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 64 * 1024;

/// Default read timeout for receiving HTTP headers and body bytes.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Default write timeout for flushing HTTP responses.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(5);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(5);
const WAKEUP_CONNECT_TIMEOUT: Duration = Duration::from_millis(50);
const OVERLOAD_WRITE_TIMEOUT: Duration = Duration::from_millis(50);
const OVERLOAD_DRAIN_MAX_BYTES: usize = 64 * 1024;
const OVERLOAD_DRAIN_TIMEOUT: Duration = Duration::from_millis(10);
const OVERLOAD_DRAIN_POLL_SLICE: Duration = Duration::from_millis(1);
/// Default HTTP/1.1 keep-alive idle timeout (`5s`).
pub const DEFAULT_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum requests served per keep-alive HTTP/1.1 connection.
pub const DEFAULT_MAX_KEEP_ALIVE_REQUESTS: usize = 1000;

const DEFAULT_IDLE_CONNECTIONS_PER_WORKER: usize = 16;
const IDLE_WAKE_TOKEN: Token = Token(0);
const IDLE_POLL_EVENTS_CAPACITY: usize = 128;
const IDLE_PROBE_BUF_BYTES: usize = 4096;
const SHUTDOWN_ACCEPT_WAIT: Duration = Duration::from_secs(2);
const METRICS_WORKER_COUNT: usize = 4;
const METRICS_QUEUE_CAPACITY: usize = 16;
const METRICS_MAX_READ_TIMEOUT: Duration = Duration::from_secs(5);
const METRICS_MAX_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const METRICS_MAX_BODY_BYTES: usize = 0;

fn metrics_socket_timeouts(
    read_timeout: Duration,
    write_timeout: Duration,
) -> (Duration, Duration) {
    (
        read_timeout.min(METRICS_MAX_READ_TIMEOUT),
        write_timeout.min(METRICS_MAX_WRITE_TIMEOUT),
    )
}
const CORS_ALLOW_METHODS: &str = "GET, POST, OPTIONS";
const CORS_ALLOW_HEADERS: &str = "Content-Type, Content-Encoding, Authorization, X-API-Key, \
     Inference-Header-Content-Length, X-Request-Id, traceparent, tracestate";
const CORS_EXPOSE_HEADERS: &str =
    "Inference-Header-Content-Length, Retry-After, X-Request-Id, traceparent, tracestate";
const SOCKET_READ_BUF_BYTES: usize = 16 * 1024;
const TIMEOUT_REFRESH_THRESHOLD: Duration = Duration::from_millis(50);
const COMPACT_THRESHOLD_BYTES: usize = 64 * 1024;
const MIN_COMPRESSION_BYTES: usize = 1024;
const MAX_INITIAL_BODY_ALLOC: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 1024;

fn format_bind_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn hosts_match(a: &str, b: &str) -> bool {
    let norm_a = a
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| a.trim());
    let norm_b = b
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| b.trim());
    if let (Ok(ip_a), Ok(ip_b)) = (norm_a.parse::<IpAddr>(), norm_b.parse::<IpAddr>()) {
        return ip_a == ip_b;
    }
    norm_a.eq_ignore_ascii_case(norm_b)
}

/// Stateless inference backend shared across HTTP worker threads via [`Arc`].
pub trait InferenceBackend: Send + Sync + 'static {
    /// Returns static KServe v2 metadata for the served model.
    fn metadata(&self) -> &ModelMetadataResponse;

    /// Executes legacy single-output `f32` inference on inputs ordered to match
    /// `self.metadata().inputs`.
    ///
    /// Single-output `FP32` backends may implement this method and inherit the default
    /// [`Self::infer`] implementation. Multi-output or typed backends should override
    /// [`Self::infer`] directly.
    #[deprecated(note = "implement InferenceBackend::infer directly instead")]
    fn infer_f32(&self, _inputs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        Err("backend does not implement legacy single-output f32 inference".to_string())
    }

    /// Executes typed multi-output inference on little-endian raw byte buffers ordered to match
    /// `self.metadata().inputs`, returning little-endian raw byte buffers ordered to match
    /// `self.metadata().outputs`.
    fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
        let meta = self.metadata();
        if meta.outputs.len() != 1 || meta.outputs[0].datatype != KSERVE_DATATYPE_FP32 {
            return Err(
                "default InferenceBackend::infer only supports single-output FP32 models"
                    .to_string(),
            );
        }
        if inputs.len() != meta.inputs.len() {
            return Err(format!(
                "default InferenceBackend::infer expected {} input(s), got {}",
                meta.inputs.len(),
                inputs.len()
            ));
        }
        let mut f32_inputs = Vec::with_capacity(inputs.len());
        for (buf, spec) in inputs.iter().zip(meta.inputs.iter()) {
            if spec.datatype != KSERVE_DATATYPE_FP32 {
                return Err(format!(
                    "default InferenceBackend::infer only supports FP32 inputs, got `{}`",
                    spec.datatype
                ));
            }
            if !buf.len().is_multiple_of(4) {
                return Err("FP32 input buffer length is not a multiple of 4 bytes".to_string());
            }
            let vals: Vec<f32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            f32_inputs.push(vals);
        }
        #[allow(deprecated)]
        let out_f32 = self.infer_f32(&f32_inputs)?;
        let mut out_bytes = Vec::with_capacity(out_f32.len() * 4);
        for v in out_f32 {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(vec![out_bytes])
    }

    /// Returns `true` when this backend overrides [`Self::infer_batch`] with native batched
    /// execution rather than relying on the default sequential per-item loop.
    ///
    /// When `false` (the default), the dynamic batch coordinator executes coalesced items
    /// individually so a later item's failure never discards earlier item outputs. Backends that
    /// override [`Self::infer_batch`] should also return `true` here so coalesced requests run in
    /// one combined [`Self::infer_batch`] call (with automatic per-item isolation on error or
    /// panic).
    fn supports_native_batching(&self) -> bool {
        false
    }

    /// Executes typed multi-output inference on concatenated little-endian raw byte buffers along
    /// axis 0 for a combined dynamic batch of size `batch_size`.
    ///
    /// Backends that support native batched execution should override this method and
    /// [`Self::supports_native_batching`]. The default implementation delegates directly to
    /// [`Self::infer`] when `batch_size == 1`, and otherwise splits each input evenly into
    /// `batch_size` single-item chunks, invokes [`Self::infer`] per item, and concatenates each
    /// output tensor along axis 0.
    fn infer_batch(&self, inputs: &[Vec<u8>], batch_size: usize) -> Result<Vec<Vec<u8>>, String> {
        if batch_size == 0 {
            return Err("infer_batch requires batch_size >= 1".to_string());
        }
        if batch_size == 1 {
            return self.infer(inputs);
        }
        let meta = self.metadata();
        if inputs.len() != meta.inputs.len() {
            return Err(format!(
                "default InferenceBackend::infer_batch expected {} input(s), got {}",
                meta.inputs.len(),
                inputs.len()
            ));
        }
        let mut per_sample_input_bytes = Vec::with_capacity(inputs.len());
        for (buf, spec) in inputs.iter().zip(meta.inputs.iter()) {
            if !buf.len().is_multiple_of(batch_size) {
                return Err(format!(
                    "input `{}` buffer length {} is not divisible by batch_size {batch_size}",
                    spec.name,
                    buf.len()
                ));
            }
            per_sample_input_bytes.push(buf.len() / batch_size);
        }

        let mut combined_outputs: Vec<Vec<u8>> = Vec::new();
        let mut expected_lens: Vec<usize> = Vec::new();
        for item_idx in 0..batch_size {
            let mut single_inputs = Vec::with_capacity(inputs.len());
            for (input_idx, buf) in inputs.iter().enumerate() {
                let stride = per_sample_input_bytes[input_idx];
                let start = item_idx.saturating_mul(stride);
                let end = start.saturating_add(stride);
                single_inputs.push(buf[start..end].to_vec());
            }
            let item_outputs = self.infer(&single_inputs)?;
            if item_idx == 0 {
                expected_lens = item_outputs.iter().map(Vec::len).collect();
                combined_outputs = Vec::with_capacity(item_outputs.len());
                for first in item_outputs {
                    let cap = first
                        .len()
                        .checked_mul(batch_size)
                        .ok_or_else(|| "combined batch output byte length overflow".to_string())?;
                    let mut combined = Vec::with_capacity(cap);
                    combined.extend_from_slice(&first);
                    combined_outputs.push(combined);
                }
            } else {
                if item_outputs.len() != combined_outputs.len() {
                    return Err(format!(
                        "backend returned inconsistent output count across batch items: expected \
                         {}, got {}",
                        combined_outputs.len(),
                        item_outputs.len()
                    ));
                }
                for (out_idx, (combined, part)) in combined_outputs
                    .iter_mut()
                    .zip(item_outputs.iter())
                    .enumerate()
                {
                    if part.len() != expected_lens[out_idx] {
                        return Err(format!(
                            "backend returned inconsistent output byte length for output {out_idx} \
                             at batch item {item_idx}: expected {}, got {}",
                            expected_lens[out_idx],
                            part.len()
                        ));
                    }
                    combined.extend_from_slice(part);
                }
            }
        }
        Ok(combined_outputs)
    }
}

/// Configuration for [`HttpServer`].
#[derive(Debug, Clone)]
pub struct HttpServerConfig {
    /// Bind host address (default: `"127.0.0.1"`).
    pub host: String,
    /// Bind TCP port (default: `8080`; `0` requests an OS-assigned ephemeral port).
    pub port: u16,
    /// Number of worker threads in the bounded pool (must be `>= 1`).
    pub workers: usize,
    /// Maximum accepted HTTP request body size in bytes (must be `>= 1`).
    pub max_body_bytes: usize,
    /// Maximum accepted HTTP request header size in bytes (must be `>= 1024`).
    pub max_header_bytes: usize,
    /// Maximum number of queued connections waiting for a worker thread (must be `>= 1`).
    pub max_queue_size: usize,
    /// Per-socket read timeout for HTTP headers and body.
    pub read_timeout: Duration,
    /// Per-socket write timeout for HTTP responses.
    pub write_timeout: Duration,
    /// Optional HTTP/1.1 keep-alive idle timeout (`None` or `Duration::ZERO` disables keep-alive).
    pub keep_alive_timeout: Option<Duration>,
    /// Maximum requests served per keep-alive connection (`0` disables keep-alive).
    pub max_keep_alive_requests: usize,
    /// Maximum number of idle keep-alive sockets parked off worker threads (`0` disables
    /// keep-alive parking).
    pub max_idle_connections: usize,
    /// Optional `Access-Control-Allow-Origin` header value (`None` disables CORS).
    pub cors_allow_origin: Option<String>,
    /// Optional constant-time API key verifier protecting `/v2/models/*` routes.
    pub api_key_verifier: Option<Arc<ApiKeyVerifier>>,
    /// Whether to expose Prometheus `GET /metrics` and KServe v2 `GET /v2/models/*/stats`
    /// endpoints (default: `true`).
    pub metrics_enabled: bool,
    /// Optional bind host address for the dedicated Prometheus `GET /metrics` listener
    /// (defaults to `host` when `metrics_port` is `Some`; requires `metrics_port` to be `Some`).
    pub metrics_host: Option<String>,
    /// Optional dedicated TCP port for Prometheus `GET /metrics` scraping (`None` serves
    /// `/metrics` on the primary inference listener when `metrics_enabled` is `true`; `0`
    /// requests an OS-assigned ephemeral port).
    pub metrics_port: Option<u16>,
    /// Optional maximum combined batch size for opt-in dynamic request batching (`None` disables
    /// dynamic batching).
    pub max_batch_size: Option<usize>,
    /// Optional maximum queue delay window before dispatching a partial batch when dynamic
    /// batching is enabled (`None` defaults to `Duration::ZERO` when `max_batch_size` is `Some`).
    pub max_batch_delay: Option<Duration>,
    /// Optional preferred batch sizes that trigger immediate dispatch when reached (`1..=max`).
    pub preferred_batch_sizes: Vec<usize>,
    /// Optional bounded queue capacity for pending dynamic-batch requests (`None` defaults to
    /// `max_queue_size` when dynamic batching is enabled).
    pub max_batch_queue_size: Option<usize>,
    /// Whether to emit one structured access log line per completed HTTP request (default:
    /// `true`).
    pub access_log_enabled: bool,
    /// Output format for structured HTTP access logs (`text` or `json`, default: `text`).
    pub access_log_format: AccessLogFormat,
    /// Whether to include `/v2/health/*`, `/health`, and `/metrics` probe requests in access logs
    /// (default: `false`).
    pub access_log_health: bool,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        let workers = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            workers,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_queue_size: workers.saturating_mul(4).max(16),
            read_timeout: DEFAULT_READ_TIMEOUT,
            write_timeout: DEFAULT_WRITE_TIMEOUT,
            keep_alive_timeout: Some(DEFAULT_KEEP_ALIVE_TIMEOUT),
            max_keep_alive_requests: DEFAULT_MAX_KEEP_ALIVE_REQUESTS,
            max_idle_connections: workers
                .saturating_mul(DEFAULT_IDLE_CONNECTIONS_PER_WORKER)
                .max(16),
            cors_allow_origin: None,
            api_key_verifier: None,
            metrics_enabled: true,
            metrics_host: None,
            metrics_port: None,
            max_batch_size: None,
            max_batch_delay: None,
            preferred_batch_sizes: Vec::new(),
            max_batch_queue_size: None,
            access_log_enabled: true,
            access_log_format: AccessLogFormat::Text,
            access_log_health: false,
        }
    }
}

impl HttpServerConfig {
    /// Validates configuration invariants before binding a socket.
    pub fn validate(&self) -> ServingResult<()> {
        if self.host.trim().is_empty() {
            return Err(ServingError::invalid_arg("server host must not be empty"));
        }
        if self.workers == 0 {
            return Err(ServingError::invalid_arg("worker count must be >= 1"));
        }
        if self.max_body_bytes == 0 {
            return Err(ServingError::invalid_arg("max_body_bytes must be >= 1"));
        }
        if self.max_header_bytes < 1024 {
            return Err(ServingError::invalid_arg(
                "max_header_bytes must be >= 1024",
            ));
        }
        if self.max_queue_size == 0 {
            return Err(ServingError::invalid_arg("max_queue_size must be >= 1"));
        }
        if let Some(ref origin) = self.cors_allow_origin {
            if origin.trim().is_empty() {
                return Err(ServingError::invalid_arg(
                    "cors_allow_origin must not be empty or whitespace-only",
                ));
            }
            if origin.bytes().any(|b| b.is_ascii_control()) {
                return Err(ServingError::invalid_arg(
                    "cors_allow_origin must not contain ASCII control characters",
                ));
            }
        }
        if let Some(ref verifier) = self.api_key_verifier
            && !verifier.enabled()
        {
            return Err(ServingError::invalid_arg(
                "api_key_verifier must be enabled with at least one key when provided",
            ));
        }
        if !self.metrics_enabled && (self.metrics_port.is_some() || self.metrics_host.is_some()) {
            return Err(ServingError::invalid_arg(
                "metrics_port and metrics_host cannot be set when metrics_enabled is false",
            ));
        }
        if self.metrics_host.is_some() && self.metrics_port.is_none() {
            return Err(ServingError::invalid_arg(
                "metrics_host requires metrics_port to be set",
            ));
        }
        if let Some(ref metrics_host) = self.metrics_host
            && metrics_host.trim().is_empty()
        {
            return Err(ServingError::invalid_arg("metrics_host must not be empty"));
        }
        if let Some(metrics_port) = self.metrics_port {
            let primary_host = self.host.trim();
            let effective_metrics_host =
                self.metrics_host.as_deref().map_or(primary_host, str::trim);
            if self.port != 0
                && metrics_port == self.port
                && hosts_match(primary_host, effective_metrics_host)
            {
                return Err(ServingError::invalid_arg(format!(
                    "dedicated metrics listener address `{}` must differ from inference \
                     listener address `{}`",
                    format_bind_addr(effective_metrics_host, metrics_port),
                    format_bind_addr(primary_host, self.port),
                )));
            }
        }
        match self.max_batch_size {
            None => {
                if self.max_batch_delay.is_some() {
                    return Err(ServingError::invalid_arg(
                        "max_batch_delay requires max_batch_size to be set",
                    ));
                }
                if !self.preferred_batch_sizes.is_empty() {
                    return Err(ServingError::invalid_arg(
                        "preferred_batch_sizes requires max_batch_size to be set",
                    ));
                }
                if self.max_batch_queue_size.is_some() {
                    return Err(ServingError::invalid_arg(
                        "max_batch_queue_size requires max_batch_size to be set",
                    ));
                }
            }
            Some(0) => {
                return Err(ServingError::invalid_arg("max_batch_size must be >= 1"));
            }
            Some(max_batch) => {
                for &pref in &self.preferred_batch_sizes {
                    if pref == 0 || pref > max_batch {
                        return Err(ServingError::invalid_arg(format!(
                            "preferred_batch_size {pref} must be between 1 and max_batch_size \
                             ({max_batch})"
                        )));
                    }
                }
                if self.max_batch_queue_size == Some(0) {
                    return Err(ServingError::invalid_arg(
                        "max_batch_queue_size must be >= 1",
                    ));
                }
            }
        }
        Ok(())
    }

    fn batch_coordinator_config(&self) -> Option<BatchCoordinatorConfig> {
        let max_batch_size = self.max_batch_size?;
        let mut preferred_batch_sizes = self.preferred_batch_sizes.clone();
        preferred_batch_sizes.sort_unstable();
        preferred_batch_sizes.dedup();
        Some(BatchCoordinatorConfig {
            max_batch_size,
            max_batch_delay: self.max_batch_delay.unwrap_or(Duration::ZERO),
            preferred_batch_sizes,
            max_queue_size: self.max_batch_queue_size.unwrap_or(self.max_queue_size),
        })
    }
}

/// Pure-Rust HTTP/1.1 KServe Open Inference Protocol v2 server.
pub struct HttpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    metrics_listener: Option<TcpListener>,
    metrics_local_addr: Option<SocketAddr>,
    config: HttpServerConfig,
    registry: Arc<ModelRegistry>,
    access_log_writer: Option<Arc<Mutex<dyn Write + Send>>>,
}

impl HttpServer {
    /// Validates `config`, binds the TCP listener, and prepares a single-model server to accept
    /// requests.
    pub fn bind(
        config: HttpServerConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> ServingResult<Self> {
        let registry = Arc::new(ModelRegistry::from_single_backend(backend));
        Self::bind_registry(config, registry)
    }

    /// Validates `config`, binds the TCP listener, and prepares a multi-model server backed by
    /// `registry` to accept requests.
    pub fn bind_registry(
        config: HttpServerConfig,
        registry: Arc<ModelRegistry>,
    ) -> ServingResult<Self> {
        config.validate()?;
        if let Some(batch_cfg) = config.batch_coordinator_config() {
            let Some(backend) = registry.single_backend() else {
                return Err(ServingError::invalid_arg(
                    "dynamic batching (max_batch_size) is only supported in single-model mode \
                     and cannot be used with a multi-model repository",
                ));
            };
            let _ =
                BatchCoordinatorShared::<ParkedBatchRequest>::new(batch_cfg, backend.metadata())?;
        }
        let bind_addr = format_bind_addr(&config.host, config.port);
        let listener = TcpListener::bind(&bind_addr).map_err(|e| {
            ServingError::protocol(format!(
                "failed to bind HTTP listener on `{bind_addr}`: {e}"
            ))
        })?;
        let local_addr = listener.local_addr().map_err(|e| {
            ServingError::protocol(format!("failed to query bound local address: {e}"))
        })?;
        let (metrics_listener, metrics_local_addr) = if let Some(metrics_port) = config.metrics_port
        {
            let metrics_host = config
                .metrics_host
                .as_deref()
                .map_or_else(|| config.host.trim(), str::trim);
            let metrics_bind_addr = format_bind_addr(metrics_host, metrics_port);
            let m_listener = TcpListener::bind(&metrics_bind_addr).map_err(|e| {
                ServingError::protocol(format!(
                    "failed to bind metrics HTTP listener on `{metrics_bind_addr}`: {e}"
                ))
            })?;
            let m_local_addr = m_listener.local_addr().map_err(|e| {
                ServingError::protocol(format!("failed to query bound metrics local address: {e}"))
            })?;
            (Some(m_listener), Some(m_local_addr))
        } else {
            (None, None)
        };
        Ok(Self {
            listener,
            local_addr,
            metrics_listener,
            metrics_local_addr,
            config,
            registry,
            access_log_writer: None,
        })
    }

    /// Overrides the access log destination writer (defaults to locked `stderr`).
    pub fn with_access_log_writer(mut self, writer: Arc<Mutex<dyn Write + Send>>) -> Self {
        self.access_log_writer = Some(writer);
        self
    }

    /// Returns the actual bound local socket address (useful when binding port `0`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the actual bound local socket address of the dedicated Prometheus `/metrics`
    /// listener, if configured (useful when binding port `0`).
    pub fn metrics_local_addr(&self) -> Option<SocketAddr> {
        self.metrics_local_addr
    }

    /// Runs the accept loop and bounded worker pool until `shutdown` becomes `true`, then stops
    /// accepting new connections and waits for all active requests to finish before returning.
    pub fn serve(&self, shutdown: Arc<AtomicBool>) -> ServingResult<()> {
        self.serve_until(|| shutdown.load(Ordering::Acquire))
    }

    /// Runs the accept loop and bounded worker pool until `should_stop()` returns `true`, then
    /// stops accepting new connections and waits for all active requests to finish.
    pub fn serve_until<F>(&self, should_stop: F) -> ServingResult<()>
    where
        F: Fn() -> bool,
    {
        if should_stop() {
            return Ok(());
        }

        let ready = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let accept_exited = Arc::new(AtomicBool::new(false));
        let metrics_accept_exited = Arc::new(AtomicBool::new(false));
        let queued_count = Arc::new(AtomicUsize::new(0));
        let metrics = self
            .config
            .metrics_enabled
            .then(|| Arc::new(ServingMetrics::new(Arc::clone(&queued_count))));
        let serve_metrics_on_primary = self.metrics_listener.is_none();
        let access_logger = self.config.access_log_enabled.then(|| {
            AccessLogger::new(
                self.config.access_log_format,
                self.config.access_log_health,
                self.access_log_writer.clone(),
            )
        });
        let queue_pressure_threshold = (self.config.max_queue_size / 2).max(1);
        let max_idle_connections = self.config.max_idle_connections;
        let overload_queue_size = self.config.max_queue_size.clamp(16, 256);
        let keep_alive_timeout = self.config.keep_alive_timeout.filter(|d| !d.is_zero());
        let max_keep_alive_requests = self.config.max_keep_alive_requests;
        let cors_allow_origin = self
            .config
            .cors_allow_origin
            .as_deref()
            .map(str::trim)
            .map(str::to_owned);
        let api_key_verifier = self.config.api_key_verifier.clone();

        let (tx, rx) = mpsc::sync_channel::<ActiveConnection>(self.config.max_queue_size);
        let shared_tx = Arc::new(Mutex::new(Some(tx)));
        let shared_rx = Arc::new(Mutex::new(rx));
        let (overload_tx, overload_rx) = mpsc::sync_channel::<TcpStream>(overload_queue_size);
        let shared_overload_tx = Arc::new(Mutex::new(Some(overload_tx)));
        let (idle_raw_tx, idle_rx) = mpsc::channel::<ParkedConnection>();
        let idle_poll = Poll::new().map_err(|e| {
            ServingError::resource_limit(format!("failed to create idle socket poller: {e}"))
        })?;
        let idle_waker = Arc::new(Waker::new(idle_poll.registry(), IDLE_WAKE_TOKEN).map_err(
            |e| ServingError::resource_limit(format!("failed to create idle socket waker: {e}")),
        )?);
        let idle_tx = IdleParkerSender {
            tx: idle_raw_tx,
            waker: Arc::clone(&idle_waker),
        };
        let (accept_done_tx, accept_done_rx) = mpsc::channel::<()>();

        let accept_listener = self.listener.try_clone().map_err(|e| {
            ServingError::protocol(format!(
                "failed to clone HTTP listener for accept loop: {e}"
            ))
        })?;
        let accept_stop = Arc::clone(&stop);
        let accept_done = Arc::clone(&accept_exited);
        let accept_tx_slot = Arc::clone(&shared_tx);
        let accept_queued_count = Arc::clone(&queued_count);
        let accept_overload_slot = Arc::clone(&shared_overload_tx);
        let accept_metrics = metrics.clone();

        let _accept_handle = thread::Builder::new()
            .name("castforge-http-accept".to_string())
            .spawn(move || {
                loop {
                    if accept_stop.load(Ordering::Acquire) {
                        break;
                    }
                    match accept_listener.accept() {
                        Ok((stream, _peer)) => {
                            if accept_stop.load(Ordering::Acquire) {
                                drop(stream);
                                break;
                            }
                            match try_enqueue_work(
                                &accept_tx_slot,
                                &accept_queued_count,
                                ActiveConnection::new(stream),
                            ) {
                                Ok(()) => {}
                                Err(TrySendError::Full(rejected)) => {
                                    route_to_overload(
                                        &accept_overload_slot,
                                        rejected.stream,
                                        accept_metrics.as_deref(),
                                    );
                                }
                                Err(TrySendError::Disconnected(_)) => break,
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => {}
                        Err(_) => {
                            if accept_stop.load(Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(ACCEPT_ERROR_BACKOFF);
                        }
                    }
                }
                if let Ok(mut guard) = accept_tx_slot.lock() {
                    let _ = guard.take();
                }
                if let Ok(mut guard) = accept_overload_slot.lock() {
                    let _ = guard.take();
                }
                accept_done.store(true, Ordering::Release);
                let _ = accept_done_tx.send(());
            })
            .map_err(|e| {
                ServingError::resource_limit(format!("failed to spawn HTTP accept thread: {e}"))
            })?;

        let batch_backend = self.registry.single_backend();
        let batch_shared = match self.config.batch_coordinator_config() {
            Some(batch_cfg) => {
                let backend = batch_backend.as_ref().ok_or_else(|| {
                    ServingError::invalid_arg(
                        "dynamic batching (max_batch_size) is only supported in single-model mode",
                    )
                })?;
                Some(BatchCoordinatorShared::<ParkedBatchRequest>::new(
                    batch_cfg,
                    backend.metadata(),
                )?)
            }
            None => None,
        };

        let metrics_runtime = if let (Some(metrics_listener), Some(metrics_arc)) =
            (self.metrics_listener.as_ref(), metrics.as_ref())
        {
            let (metrics_tx, metrics_rx) = mpsc::sync_channel::<TcpStream>(METRICS_QUEUE_CAPACITY);
            let shared_metrics_tx = Arc::new(Mutex::new(Some(metrics_tx)));
            let shared_metrics_rx = Arc::new(Mutex::new(metrics_rx));
            let (metrics_accept_done_tx, metrics_accept_done_rx) = mpsc::channel::<()>();
            let metrics_accept_listener = metrics_listener.try_clone().map_err(|e| {
                ServingError::protocol(format!(
                    "failed to clone metrics HTTP listener for accept loop: {e}"
                ))
            })?;
            let metrics_accept_stop = Arc::clone(&stop);
            let metrics_accept_done = Arc::clone(&metrics_accept_exited);
            let metrics_accept_tx_slot = Arc::clone(&shared_metrics_tx);

            let _metrics_accept_handle = thread::Builder::new()
                .name("castforge-http-metrics-accept".to_string())
                .spawn(move || {
                    loop {
                        if metrics_accept_stop.load(Ordering::Acquire) {
                            break;
                        }
                        match metrics_accept_listener.accept() {
                            Ok((stream, _peer)) => {
                                if metrics_accept_stop.load(Ordering::Acquire) {
                                    drop(stream);
                                    break;
                                }
                                let sent = {
                                    let Ok(guard) = metrics_accept_tx_slot.lock() else {
                                        break;
                                    };
                                    let Some(sender) = guard.as_ref() else {
                                        break;
                                    };
                                    sender.try_send(stream)
                                };
                                match sent {
                                    Ok(()) => {}
                                    Err(TrySendError::Full(rejected)) => {
                                        let _ = rejected.shutdown(Shutdown::Write);
                                    }
                                    Err(TrySendError::Disconnected(_)) => break,
                                }
                            }
                            Err(e) if e.kind() == ErrorKind::Interrupted => {}
                            Err(_) => {
                                if metrics_accept_stop.load(Ordering::Acquire) {
                                    break;
                                }
                                thread::sleep(ACCEPT_ERROR_BACKOFF);
                            }
                        }
                    }
                    if let Ok(mut guard) = metrics_accept_tx_slot.lock() {
                        let _ = guard.take();
                    }
                    metrics_accept_done.store(true, Ordering::Release);
                    let _ = metrics_accept_done_tx.send(());
                })
                .map_err(|e| {
                    ServingError::resource_limit(format!(
                        "failed to spawn HTTP metrics accept thread: {e}"
                    ))
                })?;

            Some((
                shared_metrics_tx,
                shared_metrics_rx,
                metrics_accept_done_rx,
                Arc::clone(metrics_arc),
            ))
        } else {
            metrics_accept_exited.store(true, Ordering::Release);
            None
        };

        thread::scope(|scope| {
            struct ScopeShutdownGuard<'a> {
                ready: &'a AtomicBool,
                stop: &'a AtomicBool,
                idle_waker: &'a Waker,
                shared_tx: &'a Mutex<Option<mpsc::SyncSender<ActiveConnection>>>,
                shared_overload_tx: &'a Mutex<Option<mpsc::SyncSender<TcpStream>>>,
                shared_metrics_tx: Option<&'a Mutex<Option<mpsc::SyncSender<TcpStream>>>>,
                batch_shared: Option<&'a Arc<BatchCoordinatorShared<ParkedBatchRequest>>>,
                metrics_local_addr: Option<SocketAddr>,
                metrics_accept_exited: &'a AtomicBool,
            }
            impl Drop for ScopeShutdownGuard<'_> {
                fn drop(&mut self) {
                    self.ready.store(false, Ordering::Release);
                    self.stop.store(true, Ordering::Release);
                    let _ = self.idle_waker.wake();
                    if let Ok(mut guard) = self.shared_tx.lock() {
                        guard.take();
                    }
                    if let Ok(mut guard) = self.shared_overload_tx.lock() {
                        guard.take();
                    }
                    if let Some(metrics_tx) = self.shared_metrics_tx
                        && let Ok(mut guard) = metrics_tx.lock()
                    {
                        guard.take();
                    }
                    if let Some(batch) = self.batch_shared {
                        batch.begin_drain();
                    }
                    if let Some(metrics_addr) = self.metrics_local_addr
                        && !self.metrics_accept_exited.load(Ordering::Acquire)
                    {
                        wake_listener(metrics_addr, self.metrics_accept_exited);
                    }
                }
            }
            let _shutdown_guard = ScopeShutdownGuard {
                ready: &ready,
                stop: &stop,
                idle_waker: idle_waker.as_ref(),
                shared_tx: &shared_tx,
                shared_overload_tx: &shared_overload_tx,
                shared_metrics_tx: metrics_runtime.as_ref().map(|(tx, ..)| tx.as_ref()),
                batch_shared: batch_shared.as_ref(),
                metrics_local_addr: self.metrics_local_addr,
                metrics_accept_exited: &metrics_accept_exited,
            };

            let setup_batch_submitter = batch_shared
                .as_ref()
                .map(BatchCoordinatorShared::new_submitter);
            if let Some(ref batch) = batch_shared {
                let reply_cap = batch.max_queue_size().max(batch.max_batch_size());
                let (batch_resp_tx, batch_resp_rx) =
                    mpsc::sync_channel::<CompletedBatchItem<ParkedBatchRequest>>(reply_cap);
                let shared_batch_resp_rx = Arc::new(Mutex::new(batch_resp_rx));
                let resp_workers = self.config.workers.max(2).min(reply_cap.max(1));

                for resp_id in 0..resp_workers {
                    let resp_rx = Arc::clone(&shared_batch_resp_rx);
                    let resp_idle_tx = idle_tx.clone();
                    let resp_tx_slot = Arc::clone(&shared_tx);
                    let resp_queued_count = Arc::clone(&queued_count);
                    let resp_overload_slot = Arc::clone(&shared_overload_tx);
                    let resp_ready = Arc::clone(&ready);
                    let resp_metrics = metrics.clone();
                    let resp_access_logger = access_logger.clone();
                    let resp_cors = cors_allow_origin.clone();
                    let resp_write_timeout = self.config.write_timeout;
                    let resp_read_timeout = self.config.read_timeout;
                    thread::Builder::new()
                        .name(format!("castforge-http-batch-resp-{resp_id}"))
                        .spawn_scoped(scope, move || {
                            run_batch_response_writer(
                                &resp_rx,
                                &resp_ready,
                                resp_cors.as_deref(),
                                resp_metrics.as_deref(),
                                resp_access_logger.as_ref(),
                                resp_read_timeout,
                                resp_write_timeout,
                                keep_alive_timeout,
                                max_keep_alive_requests,
                                max_idle_connections,
                                &resp_idle_tx,
                                &resp_tx_slot,
                                &resp_queued_count,
                                &resp_overload_slot,
                                queue_pressure_threshold,
                            );
                        })
                        .map_err(|e| {
                            ServingError::resource_limit(format!(
                                "failed to spawn HTTP batch response writer thread: {e}"
                            ))
                        })?;
                }

                let batch_backend = batch_backend.as_ref().map(Arc::clone).ok_or_else(|| {
                    ServingError::invalid_state("single backend missing for batch coordinator")
                })?;
                let supports_native_batching = batch_backend.supports_native_batching();
                let (batch_exec_tx, batch_exec_rx) =
                    mpsc::sync_channel::<BatchExecutionWork<ParkedBatchRequest>>(0);
                let shared_batch_exec_rx = Arc::new(Mutex::new(batch_exec_rx));

                for exec_id in 0..self.config.workers {
                    let exec_batch = Arc::clone(batch);
                    let exec_backend = Arc::clone(&batch_backend);
                    let exec_rx = Arc::clone(&shared_batch_exec_rx);
                    let exec_resp_tx = batch_resp_tx.clone();
                    thread::Builder::new()
                        .name(format!("castforge-http-batch-exec-{exec_id}"))
                        .spawn_scoped(scope, move || {
                            run_batch_executor(
                                &exec_batch,
                                exec_backend.as_ref(),
                                &exec_rx,
                                exec_resp_tx,
                            );
                        })
                        .map_err(|e| {
                            ServingError::resource_limit(format!(
                                "failed to spawn HTTP batch execution worker {exec_id}: {e}"
                            ))
                        })?;
                }

                let batch_for_thread = Arc::clone(batch);
                thread::Builder::new()
                    .name("castforge-http-batch".to_string())
                    .spawn_scoped(scope, move || {
                        run_batch_coordinator(
                            &batch_for_thread,
                            supports_native_batching,
                            batch_exec_tx,
                            batch_resp_tx,
                        );
                    })
                    .map_err(|e| {
                        ServingError::resource_limit(format!(
                            "failed to spawn HTTP batch coordinator thread: {e}"
                        ))
                    })?;
            }

            let idle_stop = Arc::clone(&stop);
            let idle_tx_slot = Arc::clone(&shared_tx);
            let idle_queued_count = Arc::clone(&queued_count);
            let idle_overload_slot = Arc::clone(&shared_overload_tx);
            let idle_metrics = metrics.clone();
            thread::Builder::new()
                .name("castforge-http-idle".to_string())
                .spawn_scoped(scope, move || {
                    run_idle_parker(
                        idle_poll,
                        idle_rx,
                        &idle_stop,
                        &idle_tx_slot,
                        &idle_queued_count,
                        &idle_overload_slot,
                        idle_metrics.as_deref(),
                        max_idle_connections,
                    );
                })
                .map_err(|e| {
                    ServingError::resource_limit(format!(
                        "failed to spawn HTTP idle parker thread: {e}"
                    ))
                })?;

            for idx in 0..self.config.workers {
                let rx_clone = Arc::clone(&shared_rx);
                let worker_queued_count = Arc::clone(&queued_count);
                let worker_idle_tx = idle_tx.clone();
                let registry = Arc::clone(&self.registry);
                let ready_flag = Arc::clone(&ready);
                let max_body_bytes = self.config.max_body_bytes;
                let max_header_bytes = self.config.max_header_bytes;
                let read_timeout = self.config.read_timeout;
                let write_timeout = self.config.write_timeout;
                let verifier = api_key_verifier.clone();
                let cors = cors_allow_origin.clone();
                let worker_metrics = metrics.clone();
                let worker_access_logger = access_logger.clone();
                let worker_batch_submitter = batch_shared
                    .as_ref()
                    .map(BatchCoordinatorShared::new_submitter);

                thread::Builder::new()
                    .name(format!("castforge-http-{idx}"))
                    .spawn_scoped(scope, move || {
                        loop {
                            let (conn, queue_wait) = {
                                let Ok(guard) = rx_clone.lock() else {
                                    break;
                                };
                                match guard.recv() {
                                    Ok(c) => {
                                        worker_queued_count.fetch_sub(1, Ordering::AcqRel);
                                        let wait = c.enqueued_at.elapsed();
                                        (c, wait)
                                    }
                                    Err(_) => break,
                                }
                            };
                            handle_connection(
                                conn,
                                queue_wait,
                                registry.as_ref(),
                                worker_batch_submitter.as_ref(),
                                &ready_flag,
                                verifier.as_deref(),
                                cors.as_deref(),
                                worker_metrics.as_ref(),
                                serve_metrics_on_primary,
                                worker_access_logger.as_ref(),
                                max_body_bytes,
                                max_header_bytes,
                                read_timeout,
                                write_timeout,
                                keep_alive_timeout,
                                max_keep_alive_requests,
                                max_idle_connections,
                                &worker_idle_tx,
                                &worker_queued_count,
                                queue_pressure_threshold,
                            );
                        }
                    })
                    .map_err(|e| {
                        ServingError::resource_limit(format!(
                            "failed to spawn HTTP worker {idx}: {e}"
                        ))
                    })?;
            }
            drop(setup_batch_submitter);
            drop(idle_tx);

            let overload_cors = cors_allow_origin.clone();
            let overload_access_logger = access_logger.clone();
            let overload_stop = Arc::clone(&stop);
            thread::Builder::new()
                .name("castforge-http-overload".to_string())
                .spawn_scoped(scope, move || {
                    for stream in overload_rx {
                        if overload_stop.load(Ordering::Acquire) {
                            let _ = stream.shutdown(Shutdown::Write);
                            continue;
                        }
                        send_overload_response(
                            stream,
                            overload_cors.as_deref(),
                            overload_access_logger.as_ref(),
                            &overload_stop,
                        );
                    }
                })
                .map_err(|e| {
                    ServingError::resource_limit(format!(
                        "failed to spawn HTTP overload responder: {e}"
                    ))
                })?;

            if let Some((_, ref shared_metrics_rx, _, ref metrics_arc)) = metrics_runtime {
                let max_header_bytes = self.config.max_header_bytes;
                let (metrics_read_timeout, metrics_write_timeout) =
                    metrics_socket_timeouts(self.config.read_timeout, self.config.write_timeout);

                for idx in 0..METRICS_WORKER_COUNT {
                    let rx_clone = Arc::clone(shared_metrics_rx);
                    let worker_metrics = Arc::clone(metrics_arc);
                    let worker_access_logger = access_logger.clone();
                    let worker_stop = Arc::clone(&stop);
                    thread::Builder::new()
                        .name(format!("castforge-http-metrics-{idx}"))
                        .spawn_scoped(scope, move || {
                            loop {
                                let stream = {
                                    let Ok(guard) = rx_clone.lock() else {
                                        break;
                                    };
                                    match guard.recv() {
                                        Ok(s) => s,
                                        Err(_) => break,
                                    }
                                };
                                if worker_stop.load(Ordering::Acquire) {
                                    let _ = stream.shutdown(Shutdown::Write);
                                    continue;
                                }
                                handle_metrics_connection(
                                    stream,
                                    worker_metrics.as_ref(),
                                    worker_access_logger.as_ref(),
                                    max_header_bytes,
                                    metrics_read_timeout,
                                    metrics_write_timeout,
                                );
                            }
                        })
                        .map_err(|e| {
                            ServingError::resource_limit(format!(
                                "failed to spawn HTTP metrics worker {idx}: {e}"
                            ))
                        })?;
                }
            }

            while !should_stop() && !accept_exited.load(Ordering::Acquire) {
                thread::sleep(SHUTDOWN_POLL_INTERVAL);
            }
            ready.store(false, Ordering::Release);
            stop.store(true, Ordering::Release);
            let _ = idle_waker.wake();

            // Always close worker & overload channel senders so workers drain and exit even if
            // self-connect wakeup is blocked by local firewall policy.
            if let Ok(mut guard) = shared_tx.lock() {
                let _ = guard.take();
            }
            if let Ok(mut guard) = shared_overload_tx.lock() {
                let _ = guard.take();
            }
            if let Some((ref shared_metrics_tx, ..)) = metrics_runtime
                && let Ok(mut guard) = shared_metrics_tx.lock()
            {
                let _ = guard.take();
            }
            if let Some(ref batch) = batch_shared {
                batch.begin_drain();
            }
            wake_listener(self.local_addr, &accept_exited);
            if let Some(metrics_addr) = self.metrics_local_addr {
                wake_listener(metrics_addr, &metrics_accept_exited);
            }
            let _ = accept_done_rx.recv_timeout(SHUTDOWN_ACCEPT_WAIT);
            if let Some((_, _, ref metrics_accept_done_rx, _)) = metrics_runtime {
                let _ = metrics_accept_done_rx.recv_timeout(SHUTDOWN_ACCEPT_WAIT);
            }
            Ok(())
        })
    }
}

fn wake_addr_for(local_addr: SocketAddr) -> SocketAddr {
    match local_addr {
        SocketAddr::V4(v4) if v4.ip().is_unspecified() => {
            SocketAddr::from((Ipv4Addr::LOCALHOST, v4.port()))
        }
        SocketAddr::V6(v6) if v6.ip().is_unspecified() => {
            SocketAddr::from((Ipv6Addr::LOCALHOST, v6.port()))
        }
        other => other,
    }
}

fn wake_listener(local_addr: SocketAddr, accept_exited: &AtomicBool) {
    let wake_addr = wake_addr_for(local_addr);
    let wake_deadline = Instant::now() + Duration::from_secs(2);
    while !accept_exited.load(Ordering::Acquire) && Instant::now() < wake_deadline {
        let _ = TcpStream::connect_timeout(&wake_addr, WAKEUP_CONNECT_TIMEOUT);
        if accept_exited.load(Ordering::Acquire) {
            break;
        }
        thread::sleep(SHUTDOWN_POLL_INTERVAL);
    }
}

fn try_enqueue_work(
    tx_slot: &Mutex<Option<mpsc::SyncSender<ActiveConnection>>>,
    queued_count: &AtomicUsize,
    conn: ActiveConnection,
) -> Result<(), TrySendError<ActiveConnection>> {
    let Ok(guard) = tx_slot.lock() else {
        return Err(TrySendError::Disconnected(conn));
    };
    let Some(sender) = guard.as_ref() else {
        return Err(TrySendError::Disconnected(conn));
    };
    queued_count.fetch_add(1, Ordering::AcqRel);
    match sender.try_send(conn) {
        Ok(()) => Ok(()),
        Err(err) => {
            queued_count.fetch_sub(1, Ordering::AcqRel);
            Err(err)
        }
    }
}

fn route_to_overload(
    overload_slot: &Mutex<Option<mpsc::SyncSender<TcpStream>>>,
    stream: TcpStream,
    metrics: Option<&ServingMetrics>,
) {
    if let Some(m) = metrics {
        m.record_overload_rejection();
    }
    if let Ok(guard) = overload_slot.lock()
        && let Some(overload_sender) = guard.as_ref()
    {
        if let Err(TrySendError::Full(rejected) | TrySendError::Disconnected(rejected)) =
            overload_sender.try_send(stream)
        {
            let _ = rejected.shutdown(Shutdown::Write);
        }
        return;
    }
    let _ = stream.shutdown(Shutdown::Write);
}

#[derive(Clone)]
struct IdleParkerSender {
    tx: mpsc::Sender<ParkedConnection>,
    waker: Arc<Waker>,
}

impl IdleParkerSender {
    fn send(&self, conn: ParkedConnection) -> Result<(), mpsc::SendError<ParkedConnection>> {
        self.tx.send(conn)?;
        let _ = self.waker.wake();
        Ok(())
    }
}

#[cfg(unix)]
fn mio_stream_into_std(stream: MioTcpStream) -> TcpStream {
    TcpStream::from(OwnedFd::from(stream))
}

#[cfg(windows)]
fn mio_stream_into_std(stream: MioTcpStream) -> TcpStream {
    TcpStream::from(OwnedSocket::from(stream))
}

struct RegisteredIdleConn {
    stream: MioTcpStream,
    requests_served: usize,
    idle_deadline: Instant,
}

#[cfg(test)]
#[derive(Default)]
struct IdleParkerObserver {
    poll_returns: AtomicUsize,
    socket_reads: AtomicUsize,
}

struct IdleParkerState {
    parked: HashMap<Token, RegisteredIdleConn>,
    fifo_order: VecDeque<Token>,
    deadlines: BinaryHeap<Reverse<(Instant, Token)>>,
    next_token: usize,
}

impl IdleParkerState {
    fn new() -> Self {
        Self {
            parked: HashMap::new(),
            fifo_order: VecDeque::new(),
            deadlines: BinaryHeap::new(),
            next_token: 1,
        }
    }

    fn alloc_token(&mut self) -> Token {
        loop {
            let raw = self.next_token;
            self.next_token = self.next_token.wrapping_add(1);
            if raw == IDLE_WAKE_TOKEN.0 {
                continue;
            }
            let token = Token(raw);
            if !self.parked.contains_key(&token) {
                return token;
            }
        }
    }

    fn evict_oldest(&mut self, poll: &Poll) {
        while let Some(oldest_token) = self.fifo_order.pop_front() {
            if let Some(mut oldest) = self.parked.remove(&oldest_token) {
                let _ = poll.registry().deregister(&mut oldest.stream);
                let _ = oldest.stream.shutdown(Shutdown::Write);
                break;
            }
        }
    }

    fn compact_queues_if_needed(&mut self) {
        let threshold = self.parked.len().saturating_mul(2).max(64);
        if self.fifo_order.len() > threshold {
            self.fifo_order.retain(|tok| self.parked.contains_key(tok));
        }
        if self.deadlines.len() > threshold {
            self.deadlines.retain(|Reverse((deadline, tok))| {
                self.parked
                    .get(tok)
                    .is_some_and(|entry| entry.idle_deadline == *deadline)
            });
        }
    }

    fn park_connection(
        &mut self,
        poll: &Poll,
        conn: ParkedConnection,
        max_idle_connections: usize,
        now: Instant,
    ) {
        if max_idle_connections == 0 || now >= conn.idle_deadline {
            let _ = conn.stream.shutdown(Shutdown::Write);
            return;
        }
        if conn.stream.set_nonblocking(true).is_err() {
            let _ = conn.stream.shutdown(Shutdown::Write);
            return;
        }
        let mut mio_stream = MioTcpStream::from_std(conn.stream);
        let token = self.alloc_token();
        if poll
            .registry()
            .register(&mut mio_stream, token, Interest::READABLE)
            .is_err()
        {
            let _ = mio_stream.shutdown(Shutdown::Write);
            return;
        }
        while self.parked.len() >= max_idle_connections {
            self.evict_oldest(poll);
        }
        self.parked.insert(
            token,
            RegisteredIdleConn {
                stream: mio_stream,
                requests_served: conn.requests_served,
                idle_deadline: conn.idle_deadline,
            },
        );
        self.fifo_order.push_back(token);
        self.deadlines.push(Reverse((conn.idle_deadline, token)));
        self.compact_queues_if_needed();
    }

    fn sweep_expired_and_next_timeout(&mut self, poll: &Poll, now: Instant) -> Option<Duration> {
        while let Some(&Reverse((deadline, token))) = self.deadlines.peek() {
            let Some(entry) = self.parked.get(&token) else {
                self.deadlines.pop();
                continue;
            };
            if entry.idle_deadline != deadline {
                self.deadlines.pop();
                continue;
            }
            if now >= deadline {
                self.deadlines.pop();
                if let Some(mut expired) = self.parked.remove(&token) {
                    let _ = poll.registry().deregister(&mut expired.stream);
                    let _ = expired.stream.shutdown(Shutdown::Write);
                }
                continue;
            }
            return Some(deadline.saturating_duration_since(now));
        }
        None
    }

    fn shutdown_all(&mut self, poll: &Poll) {
        for (_, mut entry) in self.parked.drain() {
            let _ = poll.registry().deregister(&mut entry.stream);
            let _ = entry.stream.shutdown(Shutdown::Write);
        }
        self.fifo_order.clear();
        self.deadlines.clear();
    }
}

#[expect(clippy::too_many_arguments)]
fn run_idle_parker(
    poll: Poll,
    idle_rx: mpsc::Receiver<ParkedConnection>,
    stop: &AtomicBool,
    tx_slot: &Mutex<Option<mpsc::SyncSender<ActiveConnection>>>,
    queued_count: &AtomicUsize,
    overload_slot: &Mutex<Option<mpsc::SyncSender<TcpStream>>>,
    metrics: Option<&ServingMetrics>,
    max_idle_connections: usize,
) {
    run_idle_parker_inner(
        poll,
        idle_rx,
        stop,
        tx_slot,
        queued_count,
        overload_slot,
        metrics,
        max_idle_connections,
        #[cfg(test)]
        None,
    );
}

#[expect(clippy::too_many_arguments)]
fn run_idle_parker_inner(
    mut poll: Poll,
    idle_rx: mpsc::Receiver<ParkedConnection>,
    stop: &AtomicBool,
    tx_slot: &Mutex<Option<mpsc::SyncSender<ActiveConnection>>>,
    queued_count: &AtomicUsize,
    overload_slot: &Mutex<Option<mpsc::SyncSender<TcpStream>>>,
    metrics: Option<&ServingMetrics>,
    max_idle_connections: usize,
    #[cfg(test)] observer: Option<&IdleParkerObserver>,
) {
    let mut state = IdleParkerState::new();
    let mut events = Events::with_capacity(IDLE_POLL_EVENTS_CAPACITY);
    let mut probe = [0u8; IDLE_PROBE_BUF_BYTES];

    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }

        let now = Instant::now();
        let mut disconnected = false;
        loop {
            match idle_rx.try_recv() {
                Ok(conn) => state.park_connection(&poll, conn, max_idle_connections, now),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected || stop.load(Ordering::Acquire) {
            break;
        }

        let timeout = state.sweep_expired_and_next_timeout(&poll, Instant::now());
        if stop.load(Ordering::Acquire) {
            break;
        }

        match poll.poll(&mut events, timeout) {
            Ok(()) =>
            {
                #[cfg(test)]
                if let Some(obs) = observer {
                    obs.poll_returns.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }

        if stop.load(Ordering::Acquire) {
            break;
        }

        for event in &events {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let token = event.token();
            if token == IDLE_WAKE_TOKEN {
                continue;
            }
            let Some(entry) = state.parked.get_mut(&token) else {
                continue;
            };
            if Instant::now() >= entry.idle_deadline {
                if let Some(mut expired) = state.parked.remove(&token) {
                    let _ = poll.registry().deregister(&mut expired.stream);
                    let _ = expired.stream.shutdown(Shutdown::Write);
                }
                continue;
            }
            let read_result = loop {
                #[cfg(test)]
                if let Some(obs) = observer {
                    obs.socket_reads.fetch_add(1, Ordering::Relaxed);
                }
                match entry.stream.read(&mut probe) {
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    other => break other,
                }
            };
            match read_result {
                Ok(0) => {
                    if let Some(mut closed) = state.parked.remove(&token) {
                        let _ = poll.registry().deregister(&mut closed.stream);
                        let _ = closed.stream.shutdown(Shutdown::Write);
                    }
                }
                Ok(n) => {
                    if let Some(mut ready_conn) = state.parked.remove(&token) {
                        let _ = poll.registry().deregister(&mut ready_conn.stream);
                        let std_stream = mio_stream_into_std(ready_conn.stream);
                        if std_stream.set_nonblocking(false).is_err() {
                            let _ = std_stream.shutdown(Shutdown::Write);
                            continue;
                        }
                        let mut conn_buf = ConnBuf::new();
                        conn_buf.extend_from_slice(&probe[..n]);
                        let active = ActiveConnection {
                            stream: std_stream,
                            conn_buf,
                            requests_served: ready_conn.requests_served,
                            enqueued_at: Instant::now(),
                        };
                        match try_enqueue_work(tx_slot, queued_count, active) {
                            Ok(()) => {}
                            Err(TrySendError::Full(rejected)) => {
                                route_to_overload(overload_slot, rejected.stream, metrics);
                            }
                            Err(TrySendError::Disconnected(rejected)) => {
                                let _ = rejected.stream.shutdown(Shutdown::Write);
                            }
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(_) => {
                    if let Some(mut errored) = state.parked.remove(&token) {
                        let _ = poll.registry().deregister(&mut errored.stream);
                        let _ = errored.stream.shutdown(Shutdown::Write);
                    }
                }
            }
        }
    }

    state.shutdown_all(&poll);
    while let Ok(conn) = idle_rx.try_recv() {
        let _ = conn.stream.shutdown(Shutdown::Write);
    }
}

fn drain_unread_nonblocking(stream: &mut TcpStream, stop: &AtomicBool) {
    if stream.set_nonblocking(true).is_err() {
        return;
    }
    let mut discard = [0u8; 4096];
    let mut drained = 0usize;
    let deadline = Instant::now() + OVERLOAD_DRAIN_TIMEOUT;

    while drained < OVERLOAD_DRAIN_MAX_BYTES && !stop.load(Ordering::Acquire) {
        match stream.read(&mut discard) {
            Ok(0) => break,
            Ok(n) => {
                drained = drained.saturating_add(n);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(remaining.min(OVERLOAD_DRAIN_POLL_SLICE));
            }
            Err(_) => break,
        }
    }
}

fn send_overload_response(
    mut stream: TcpStream,
    cors_allow_origin: Option<&str>,
    access_logger: Option<&AccessLogger>,
    stop: &AtomicBool,
) {
    let req_start = Instant::now();
    let correlation = RequestContext::generate();
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(OVERLOAD_WRITE_TIMEOUT));
    let mut resp = HttpResponse::json(
        503,
        "Service Unavailable",
        &ErrorResponse::new("server overloaded: worker queue is at capacity"),
    );
    resp.retry_after_secs = Some(1);
    let write_res = write_response(
        &mut stream,
        &resp,
        None,
        cors_allow_origin,
        None,
        &correlation,
    );
    let write_ok = write_res.is_ok();
    let response_bytes = write_res.unwrap_or_else(|_| resp.content_length().unwrap_or(0));
    if let Some(logger) = access_logger {
        logger.log(&AccessLogRecord {
            timestamp: format_utc_iso8601(SystemTime::now()),
            method: "-".to_string(),
            path: "-".to_string(),
            status: resp.status,
            response_bytes,
            latency_ms: duration_to_ms(req_start.elapsed()),
            queue_wait_ms: None,
            inference_ms: None,
            request_id: correlation.request_id.clone(),
            trace_id: correlation.trace.trace_id.clone(),
            span_id: correlation.trace.span_id.clone(),
            model: None,
            version: None,
        });
    }
    let _ = stream.shutdown(Shutdown::Write);
    if write_ok && !stop.load(Ordering::Acquire) {
        drain_unread_nonblocking(&mut stream, stop);
    }
}

enum AuthCredentials {
    Missing,
    Token(String),
    Invalid(&'static str),
}

impl Drop for AuthCredentials {
    fn drop(&mut self) {
        if let Self::Token(tok) = self {
            tok.zeroize();
        }
    }
}

struct SecretHeader(Option<Result<String, &'static str>>);

impl SecretHeader {
    fn set(&mut self, next: Result<String, &'static str>) {
        if let Some(Ok(mut prev)) = self.0.replace(next) {
            prev.zeroize();
        }
    }

    fn take(&mut self) -> Option<Result<String, &'static str>> {
        self.0.take()
    }

    fn is_some(&self) -> bool {
        self.0.is_some()
    }
}

impl Drop for SecretHeader {
    fn drop(&mut self) {
        if let Some(Ok(mut tok)) = self.0.take() {
            tok.zeroize();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentEncoding {
    Identity,
    Gzip,
    Deflate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResponseEncoding {
    Gzip,
    Deflate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NegotiatedEncoding {
    Identity,
    Gzip,
    Deflate,
    NotAcceptable,
}

#[derive(Default)]
struct AcceptEncodingPrefs {
    gzip_q: Option<u16>,
    deflate_q: Option<u16>,
    identity_q: Option<u16>,
    wildcard_q: Option<u16>,
}

impl AcceptEncodingPrefs {
    fn select(self) -> NegotiatedEncoding {
        let eff_gzip = self.gzip_q.or(self.wildcard_q).unwrap_or(0);
        let eff_deflate = self.deflate_q.or(self.wildcard_q).unwrap_or(0);
        let best_compressed = eff_gzip.max(eff_deflate);

        if let Some(id_q) = self.identity_q {
            if id_q == 0 && best_compressed == 0 {
                return NegotiatedEncoding::NotAcceptable;
            }
            if id_q >= best_compressed {
                return NegotiatedEncoding::Identity;
            }
        } else if let Some(wild_q) = self.wildcard_q {
            if wild_q == 0 && best_compressed == 0 {
                return NegotiatedEncoding::NotAcceptable;
            }
            if wild_q > best_compressed {
                return NegotiatedEncoding::Identity;
            }
        } else if best_compressed == 0 {
            return NegotiatedEncoding::Identity;
        }

        if eff_gzip >= eff_deflate {
            NegotiatedEncoding::Gzip
        } else {
            NegotiatedEncoding::Deflate
        }
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    auth: AuthCredentials,
    body: Vec<u8>,
    inference_header_content_length: Option<usize>,
    keep_alive: bool,
    response_encoding: Option<ResponseEncoding>,
    request_context: RequestContext,
}

struct BinaryResponsePayload {
    header_len: usize,
    segments: Vec<OutputBuffer>,
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    allow: Option<&'static str>,
    retry_after_secs: Option<u16>,
    www_authenticate: Option<&'static str>,
    is_preflight: bool,
    body: Vec<u8>,
    binary_payload: Option<Box<BinaryResponsePayload>>,
}

impl HttpResponse {
    fn binary_segments(&self) -> &[OutputBuffer] {
        self.binary_payload
            .as_deref()
            .map_or(&[], |payload| payload.segments.as_slice())
    }

    fn inference_header_content_length(&self) -> Option<usize> {
        self.binary_payload
            .as_deref()
            .map(|payload| payload.header_len)
    }

    fn content_length(&self) -> Option<usize> {
        let mut total = self.body.len();
        for seg in self.binary_segments() {
            total = total.checked_add(seg.len())?;
        }
        Some(total)
    }

    fn json<T: Serialize>(status: u16, reason: &'static str, payload: &T) -> Self {
        let body = serde_json::to_vec(payload)
            .unwrap_or_else(|_| b"{\"error\":\"failed to serialize JSON response\"}".to_vec());
        Self {
            status,
            reason,
            content_type: "application/json",
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: false,
            body,
            binary_payload: None,
        }
    }

    fn binary_inference<T: Serialize>(
        status: u16,
        reason: &'static str,
        payload: &T,
        binary_segments: Vec<OutputBuffer>,
    ) -> Self {
        let body = match serde_json::to_vec(payload) {
            Ok(b) => b,
            Err(e) => return Self::error(500, "Internal Server Error", e.to_string()),
        };
        let header_len = body.len();
        let mut total_len = header_len;
        for seg in &binary_segments {
            let Some(next) = total_len.checked_add(seg.len()) else {
                return Self::error(
                    500,
                    "Internal Server Error",
                    "binary inference response content length overflow",
                );
            };
            total_len = next;
        }
        Self {
            status,
            reason,
            content_type: "application/octet-stream",
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: false,
            body,
            binary_payload: Some(Box::new(BinaryResponsePayload {
                header_len,
                segments: binary_segments,
            })),
        }
    }

    fn text(status: u16, reason: &'static str, content_type: &'static str, body: String) -> Self {
        Self {
            status,
            reason,
            content_type,
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: false,
            body: body.into_bytes(),
            binary_payload: None,
        }
    }

    fn cors_preflight() -> Self {
        Self {
            status: 204,
            reason: "No Content",
            content_type: "",
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: true,
            body: Vec::new(),
            binary_payload: None,
        }
    }

    fn error(status: u16, reason: &'static str, message: impl Into<String>) -> Self {
        Self::json(status, reason, &ErrorResponse::new(message))
    }

    fn method_not_allowed(allow: &'static str, message: impl Into<String>) -> Self {
        let mut resp = Self::error(405, "Method Not Allowed", message);
        resp.allow = Some(allow);
        resp
    }

    fn unauthorized(message: impl Into<String>) -> Self {
        let mut resp = Self::error(401, "Unauthorized", message);
        resp.www_authenticate = Some("Bearer");
        resp
    }
}

enum ReadRequestError {
    BadRequest(String),
    Unauthorized(String),
    NotAcceptable(String),
    HeadersTooLarge(String),
    LengthRequired(String),
    PayloadTooLarge(String),
    UnsupportedMediaType(String),
    Timeout,
    Closed,
}

struct ReadRequestFailure {
    error: ReadRequestError,
    context: RequestContext,
    method: Option<String>,
    path: Option<String>,
}

impl ReadRequestFailure {
    fn without_headers(error: ReadRequestError) -> Box<Self> {
        Box::new(Self {
            error,
            context: RequestContext::generate(),
            method: None,
            path: None,
        })
    }

    fn with_headers(
        error: ReadRequestError,
        context: RequestContext,
        method: String,
        path: String,
    ) -> Box<Self> {
        Box::new(Self {
            error,
            context,
            method: Some(method),
            path: Some(path),
        })
    }
}

struct ConnBuf {
    buf: Vec<u8>,
    cursor: usize,
}

impl ConnBuf {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cursor: 0,
        }
    }

    fn unread(&self) -> &[u8] {
        &self.buf[self.cursor..]
    }

    fn unread_len(&self) -> usize {
        self.buf.len() - self.cursor
    }

    fn is_empty(&self) -> bool {
        self.cursor >= self.buf.len()
    }

    fn extend_from_slice(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
    }

    fn consume(&mut self, n: usize) {
        self.cursor = self.cursor.saturating_add(n);
        if self.cursor >= self.buf.len() {
            self.buf.clear();
            self.cursor = 0;
        } else if self.cursor >= COMPACT_THRESHOLD_BYTES && self.cursor * 2 >= self.buf.len() {
            let remaining = self.buf.len() - self.cursor;
            self.buf.copy_within(self.cursor.., 0);
            self.buf.truncate(remaining);
            self.cursor = 0;
        }
    }
}

struct ActiveConnection {
    stream: TcpStream,
    conn_buf: ConnBuf,
    requests_served: usize,
    enqueued_at: Instant,
}

impl ActiveConnection {
    fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            conn_buf: ConnBuf::new(),
            requests_served: 0,
            enqueued_at: Instant::now(),
        }
    }
}

struct ParkedConnection {
    stream: TcpStream,
    requests_served: usize,
    idle_deadline: Instant,
}

struct ParkedBatchRequest {
    stream: TcpStream,
    conn_buf: Option<ConnBuf>,
    requests_served: usize,
    req_keep_alive: bool,
    response_encoding: Option<ResponseEncoding>,
    request_context: RequestContext,
    method: String,
    path: String,
    request_start: Instant,
    backend: Arc<dyn InferenceBackend>,
    resolved_model_name: String,
    requested_version: Option<String>,
    request_id: Option<String>,
    selected_specs: Vec<SelectedOutputSpec>,
    request_batch_size: usize,
    infer_start: Instant,
    compute_input_dur: Duration,
    queue_wait: Duration,
    active_guard: Option<ActiveRequestGuard>,
}

#[derive(Default)]
struct AccessLogMeta {
    model: Option<String>,
    version: Option<String>,
    queue_wait: Option<Duration>,
    inference_dur: Option<Duration>,
}

enum DispatchOutcome {
    Response {
        response: HttpResponse,
        log_meta: AccessLogMeta,
    },
    /// Validated inference request was handed off to the dynamic batch coordinator along with
    /// ownership of the client socket.
    HandedOff,
}

impl DispatchOutcome {
    fn response(response: HttpResponse) -> Self {
        Self::Response {
            response,
            log_meta: AccessLogMeta::default(),
        }
    }

    fn response_with_meta(response: HttpResponse, log_meta: AccessLogMeta) -> Self {
        Self::Response { response, log_meta }
    }
}

#[expect(clippy::too_many_arguments)]
fn run_batch_response_writer(
    batch_resp_rx: &Mutex<mpsc::Receiver<CompletedBatchItem<ParkedBatchRequest>>>,
    ready: &AtomicBool,
    cors_allow_origin: Option<&str>,
    metrics: Option<&ServingMetrics>,
    access_logger: Option<&AccessLogger>,
    read_timeout: Duration,
    write_timeout: Duration,
    keep_alive_timeout: Option<Duration>,
    max_keep_alive_requests: usize,
    max_idle_connections: usize,
    idle_tx: &IdleParkerSender,
    tx_slot: &Mutex<Option<mpsc::SyncSender<ActiveConnection>>>,
    queued_count: &AtomicUsize,
    overload_slot: &Mutex<Option<mpsc::SyncSender<TcpStream>>>,
    queue_pressure_threshold: usize,
) {
    let keep_alive_enabled =
        keep_alive_timeout.is_some() && max_keep_alive_requests > 0 && max_idle_connections > 0;
    let idle_timeout = keep_alive_timeout
        .map(|t| read_timeout.min(t))
        .unwrap_or(Duration::ZERO);

    loop {
        let completed = {
            let Ok(guard) = batch_resp_rx.lock() else {
                break;
            };
            match guard.recv() {
                Ok(item) => item,
                Err(_) => break,
            }
        };
        let mut parked = completed.context;
        let metadata = parked.backend.metadata();
        let metric_model = parked.resolved_model_name.as_str();
        let metric_version = parked
            .requested_version
            .as_deref()
            .or_else(|| metadata.versions.first().map(String::as_str))
            .unwrap_or("");

        let (response, force_close, total_queue_wait, infer_dur) = match completed.reply {
            Ok(outcome) => {
                let total_wait = parked.queue_wait.saturating_add(outcome.batch_wait);
                let infer_dur = outcome.compute_infer;
                let resp = finalize_infer_response(
                    outcome.outputs,
                    metadata,
                    Some(metric_model),
                    parked.requested_version.as_deref(),
                    parked.request_id.as_deref(),
                    &parked.selected_specs,
                    parked.request_batch_size,
                    true,
                    metrics,
                    parked.infer_start,
                    parked.queue_wait,
                    outcome.batch_wait,
                    parked.compute_input_dur,
                    outcome.compute_infer,
                    outcome.execution_count_delta,
                );
                (resp, false, total_wait, Some(infer_dur))
            }
            Err(failure) if failure.shutting_down => {
                let total_wait = parked.queue_wait.saturating_add(failure.batch_wait);
                if let Some(m) = metrics {
                    m.record_inference_failure(
                        metric_model,
                        metric_version,
                        true,
                        total_wait,
                        Some(parked.compute_input_dur),
                        None,
                        parked
                            .queue_wait
                            .saturating_add(parked.infer_start.elapsed()),
                    );
                }
                let mut resp = HttpResponse::error(503, "Service Unavailable", failure.message);
                resp.retry_after_secs = Some(1);
                (resp, true, total_wait, None)
            }
            Err(failure) => {
                let total_wait = parked.queue_wait.saturating_add(failure.batch_wait);
                if let Some(m) = metrics {
                    m.record_inference_failure(
                        metric_model,
                        metric_version,
                        true,
                        total_wait,
                        Some(parked.compute_input_dur),
                        Some(failure.compute_infer),
                        parked
                            .queue_wait
                            .saturating_add(parked.infer_start.elapsed()),
                    );
                }
                (
                    HttpResponse::error(500, "Internal Server Error", failure.message),
                    false,
                    total_wait,
                    Some(failure.compute_infer),
                )
            }
        };

        let under_queue_pressure = queued_count.load(Ordering::Acquire) >= queue_pressure_threshold;
        let keep_alive = !force_close
            && keep_alive_enabled
            && parked.req_keep_alive
            && parked.requests_served < max_keep_alive_requests
            && ready.load(Ordering::Acquire)
            && !under_queue_pressure;

        let keep_alive_header = keep_alive.then(|| KeepAliveHeader {
            timeout_secs: idle_timeout.as_secs().max(1),
            max_requests: max_keep_alive_requests.saturating_sub(parked.requests_served),
        });

        let _ = parked.stream.set_write_timeout(Some(write_timeout));
        let write_res = write_response(
            &mut parked.stream,
            &response,
            keep_alive_header,
            cors_allow_origin,
            parked.response_encoding,
            &parked.request_context,
        );
        let write_ok = write_res.is_ok();
        let response_bytes = write_res.unwrap_or_else(|_| response.content_length().unwrap_or(0));

        if let Some(logger) = access_logger {
            let model_version = (!metric_version.is_empty()).then(|| metric_version.to_string());
            logger.log(&AccessLogRecord {
                timestamp: format_utc_iso8601(SystemTime::now()),
                method: parked.method.clone(),
                path: parked.path.clone(),
                status: response.status,
                response_bytes,
                latency_ms: duration_to_ms(parked.request_start.elapsed()),
                queue_wait_ms: Some(duration_to_ms(total_queue_wait)),
                inference_ms: infer_dur.map(duration_to_ms),
                request_id: parked.request_context.request_id.clone(),
                trace_id: parked.request_context.trace.trace_id.clone(),
                span_id: parked.request_context.trace.span_id.clone(),
                model: Some(parked.resolved_model_name.clone()),
                version: model_version,
            });
        }

        drop(parked.active_guard.take());

        if !write_ok || !keep_alive {
            let _ = parked.stream.shutdown(Shutdown::Write);
            continue;
        }

        if let Some(conn_buf) = parked.conn_buf
            && !conn_buf.is_empty()
        {
            let active = ActiveConnection {
                stream: parked.stream,
                conn_buf,
                requests_served: parked.requests_served,
                enqueued_at: Instant::now(),
            };
            match try_enqueue_work(tx_slot, queued_count, active) {
                Ok(()) => {}
                Err(TrySendError::Full(rejected)) => {
                    route_to_overload(overload_slot, rejected.stream, metrics);
                }
                Err(TrySendError::Disconnected(rejected)) => {
                    let _ = rejected.stream.shutdown(Shutdown::Write);
                }
            }
            continue;
        }

        let idle_conn = ParkedConnection {
            stream: parked.stream,
            requests_served: parked.requests_served,
            idle_deadline: Instant::now() + idle_timeout,
        };
        if let Err(mpsc::SendError(failed)) = idle_tx.send(idle_conn) {
            let _ = failed.stream.shutdown(Shutdown::Write);
        }
    }
}

#[derive(Clone, Copy)]
struct KeepAliveHeader {
    timeout_secs: u64,
    max_requests: usize,
}

#[derive(Default)]
struct ReadTimeoutState {
    last_applied: Option<Duration>,
}

#[expect(clippy::too_many_arguments)]
fn handle_connection(
    conn: ActiveConnection,
    queue_wait: Duration,
    registry: &ModelRegistry,
    batch_submitter: Option<&BatchSubmitter<ParkedBatchRequest>>,
    ready: &AtomicBool,
    api_key_verifier: Option<&ApiKeyVerifier>,
    cors_allow_origin: Option<&str>,
    metrics: Option<&Arc<ServingMetrics>>,
    serve_metrics_endpoint: bool,
    access_logger: Option<&AccessLogger>,
    max_body_bytes: usize,
    max_header_bytes: usize,
    read_timeout: Duration,
    write_timeout: Duration,
    keep_alive_timeout: Option<Duration>,
    max_keep_alive_requests: usize,
    max_idle_connections: usize,
    idle_tx: &IdleParkerSender,
    queued_count: &AtomicUsize,
    queue_pressure_threshold: usize,
) {
    let _ = conn.stream.set_nonblocking(false);
    let _ = conn.stream.set_nodelay(true);
    let _ = conn.stream.set_write_timeout(Some(write_timeout));

    let keep_alive_enabled =
        keep_alive_timeout.is_some() && max_keep_alive_requests > 0 && max_idle_connections > 0;
    let idle_timeout = keep_alive_timeout
        .map(|t| read_timeout.min(t))
        .unwrap_or(Duration::ZERO);
    let mut timeout_state = ReadTimeoutState::default();
    let mut pending_queue_wait = queue_wait;
    let mut conn_slot = Some(conn);

    loop {
        let Some(active_conn) = conn_slot.as_mut() else {
            return;
        };
        let request_start = Instant::now();
        let (response, keep_alive, response_encoding, req_ctx, method, path, log_meta) =
            match read_http_request(
                &mut active_conn.stream,
                &mut active_conn.conn_buf,
                api_key_verifier,
                cors_allow_origin.is_some(),
                max_header_bytes,
                max_body_bytes,
                read_timeout,
                &mut timeout_state,
            ) {
                Ok(req) => {
                    active_conn.requests_served += 1;
                    let req_queue_wait = std::mem::replace(&mut pending_queue_wait, Duration::ZERO);
                    let mut active_guard = metrics.map(ServingMetrics::enter_active_request);
                    let (resp, meta) = match dispatch_request(
                        &req,
                        request_start,
                        &mut conn_slot,
                        &mut active_guard,
                        registry,
                        batch_submitter,
                        ready,
                        api_key_verifier,
                        cors_allow_origin,
                        metrics.map(Arc::as_ref),
                        serve_metrics_endpoint,
                        req_queue_wait,
                    ) {
                        DispatchOutcome::Response { response, log_meta } => (response, log_meta),
                        DispatchOutcome::HandedOff => return,
                    };
                    let requests_served = conn_slot
                        .as_ref()
                        .map_or(max_keep_alive_requests, |c| c.requests_served);
                    let under_queue_pressure =
                        queued_count.load(Ordering::Acquire) >= queue_pressure_threshold;
                    let keep = keep_alive_enabled
                        && req.keep_alive
                        && requests_served < max_keep_alive_requests
                        && ready.load(Ordering::Acquire)
                        && !under_queue_pressure;
                    (
                        resp,
                        keep,
                        req.response_encoding,
                        req.request_context,
                        req.method,
                        req.path,
                        meta,
                    )
                }
                Err(failure) => {
                    let failure = *failure;
                    let resp = match failure.error {
                        ReadRequestError::Closed => break,
                        ReadRequestError::Unauthorized(msg) => HttpResponse::unauthorized(msg),
                        ReadRequestError::NotAcceptable(msg) => {
                            HttpResponse::error(406, "Not Acceptable", msg)
                        }
                        ReadRequestError::Timeout => HttpResponse::error(
                            408,
                            "Request Timeout",
                            "request timed out while reading",
                        ),
                        ReadRequestError::HeadersTooLarge(msg) => {
                            HttpResponse::error(431, "Request Header Fields Too Large", msg)
                        }
                        ReadRequestError::LengthRequired(msg) => {
                            HttpResponse::error(411, "Length Required", msg)
                        }
                        ReadRequestError::PayloadTooLarge(msg) => {
                            HttpResponse::error(413, "Payload Too Large", msg)
                        }
                        ReadRequestError::UnsupportedMediaType(msg) => {
                            HttpResponse::error(415, "Unsupported Media Type", msg)
                        }
                        ReadRequestError::BadRequest(msg) => {
                            HttpResponse::error(400, "Bad Request", msg)
                        }
                    };
                    (
                        resp,
                        false,
                        None,
                        failure.context,
                        failure.method.unwrap_or_else(|| "-".to_string()),
                        failure.path.unwrap_or_else(|| "-".to_string()),
                        AccessLogMeta::default(),
                    )
                }
            };

        let Some(active_conn) = conn_slot.as_mut() else {
            return;
        };
        let keep_alive_header = keep_alive.then(|| KeepAliveHeader {
            timeout_secs: idle_timeout.as_secs().max(1),
            max_requests: max_keep_alive_requests.saturating_sub(active_conn.requests_served),
        });

        let write_res = write_response(
            &mut active_conn.stream,
            &response,
            keep_alive_header,
            cors_allow_origin,
            response_encoding,
            &req_ctx,
        );
        let write_failed = write_res.is_err();
        let response_bytes = write_res.unwrap_or_else(|_| response.content_length().unwrap_or(0));

        if let Some(logger) = access_logger {
            logger.log(&AccessLogRecord {
                timestamp: format_utc_iso8601(SystemTime::now()),
                method,
                path,
                status: response.status,
                response_bytes,
                latency_ms: duration_to_ms(request_start.elapsed()),
                queue_wait_ms: log_meta.queue_wait.map(duration_to_ms),
                inference_ms: log_meta.inference_dur.map(duration_to_ms),
                request_id: req_ctx.request_id,
                trace_id: req_ctx.trace.trace_id,
                span_id: req_ctx.trace.span_id,
                model: log_meta.model,
                version: log_meta.version,
            });
        }

        if write_failed || !keep_alive {
            break;
        }

        if !active_conn.conn_buf.is_empty() {
            continue;
        }
        let Some(conn) = conn_slot.take() else {
            return;
        };
        // Release potentially large (up to max_body_bytes) read buffer before parking.
        drop(conn.conn_buf);

        let parked = ParkedConnection {
            stream: conn.stream,
            requests_served: conn.requests_served,
            idle_deadline: Instant::now() + idle_timeout,
        };
        if let Err(mpsc::SendError(failed)) = idle_tx.send(parked) {
            let _ = failed.stream.shutdown(Shutdown::Write);
        }
        return;
    }

    if let Some(conn) = conn_slot {
        let _ = conn.stream.shutdown(Shutdown::Write);
    }
}

fn handle_metrics_connection(
    mut stream: TcpStream,
    metrics: &ServingMetrics,
    access_logger: Option<&AccessLogger>,
    max_header_bytes: usize,
    read_timeout: Duration,
    write_timeout: Duration,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(write_timeout));

    let mut conn_buf = ConnBuf::new();
    let mut timeout_state = ReadTimeoutState::default();
    let request_start = Instant::now();
    let (response, response_encoding, req_ctx, method, path) = match read_http_request(
        &mut stream,
        &mut conn_buf,
        None,
        false,
        max_header_bytes,
        METRICS_MAX_BODY_BYTES,
        read_timeout,
        &mut timeout_state,
    ) {
        Ok(req) => {
            let resp = if req.path == "/metrics" {
                if req.method == "GET" {
                    HttpResponse::text(
                        200,
                        "OK",
                        PROMETHEUS_CONTENT_TYPE,
                        metrics.render_prometheus(),
                    )
                } else {
                    HttpResponse::method_not_allowed("GET", "expected GET for /metrics")
                }
            } else {
                HttpResponse::error(404, "Not Found", format!("unknown endpoint `{}`", req.path))
            };
            (
                resp,
                req.response_encoding,
                req.request_context,
                req.method,
                req.path,
            )
        }
        Err(failure) => {
            let failure = *failure;
            let resp = match failure.error {
                ReadRequestError::Closed => {
                    let _ = stream.shutdown(Shutdown::Write);
                    return;
                }
                ReadRequestError::Unauthorized(msg) => HttpResponse::unauthorized(msg),
                ReadRequestError::NotAcceptable(msg) => {
                    HttpResponse::error(406, "Not Acceptable", msg)
                }
                ReadRequestError::Timeout => {
                    HttpResponse::error(408, "Request Timeout", "request timed out while reading")
                }
                ReadRequestError::HeadersTooLarge(msg) => {
                    HttpResponse::error(431, "Request Header Fields Too Large", msg)
                }
                ReadRequestError::LengthRequired(msg) => {
                    HttpResponse::error(411, "Length Required", msg)
                }
                ReadRequestError::PayloadTooLarge(msg) => {
                    HttpResponse::error(413, "Payload Too Large", msg)
                }
                ReadRequestError::UnsupportedMediaType(msg) => {
                    HttpResponse::error(415, "Unsupported Media Type", msg)
                }
                ReadRequestError::BadRequest(msg) => HttpResponse::error(400, "Bad Request", msg),
            };
            (
                resp,
                None,
                failure.context,
                failure.method.unwrap_or_else(|| "-".to_string()),
                failure.path.unwrap_or_else(|| "-".to_string()),
            )
        }
    };

    let write_res = write_response(
        &mut stream,
        &response,
        None,
        None,
        response_encoding,
        &req_ctx,
    );
    let response_bytes = write_res.unwrap_or_else(|_| response.content_length().unwrap_or(0));

    if let Some(logger) = access_logger {
        logger.log(&AccessLogRecord {
            timestamp: format_utc_iso8601(SystemTime::now()),
            method,
            path,
            status: response.status,
            response_bytes,
            latency_ms: duration_to_ms(request_start.elapsed()),
            queue_wait_ms: None,
            inference_ms: None,
            request_id: req_ctx.request_id,
            trace_id: req_ctx.trace.trace_id,
            span_id: req_ctx.trace.span_id,
            model: None,
            version: None,
        });
    }

    let _ = stream.shutdown(Shutdown::Write);
}

enum ModelRoute<'a> {
    Metadata {
        model: &'a str,
        version: Option<&'a str>,
    },
    Config {
        model: &'a str,
        version: Option<&'a str>,
    },
    Ready {
        model: &'a str,
        version: Option<&'a str>,
    },
    Infer {
        model: &'a str,
        version: Option<&'a str>,
    },
    Stats {
        model: &'a str,
        version: Option<&'a str>,
    },
}

fn parse_model_route(rest: &str) -> Option<ModelRoute<'_>> {
    let segments: Vec<&str> = rest.split('/').collect();
    match segments.as_slice() {
        [model] if !model.is_empty() => Some(ModelRoute::Metadata {
            model,
            version: None,
        }),
        [model, "config"] if !model.is_empty() => Some(ModelRoute::Config {
            model,
            version: None,
        }),
        [model, "ready"] if !model.is_empty() => Some(ModelRoute::Ready {
            model,
            version: None,
        }),
        [model, "infer"] if !model.is_empty() => Some(ModelRoute::Infer {
            model,
            version: None,
        }),
        [model, "stats"] if !model.is_empty() => Some(ModelRoute::Stats {
            model,
            version: None,
        }),
        [model, "versions", ver] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Metadata {
                model,
                version: Some(ver),
            })
        }
        [model, "versions", ver, "config"] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Config {
                model,
                version: Some(ver),
            })
        }
        [model, "versions", ver, "ready"] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Ready {
                model,
                version: Some(ver),
            })
        }
        [model, "versions", ver, "infer"] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Infer {
                model,
                version: Some(ver),
            })
        }
        [model, "versions", ver, "stats"] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Stats {
                model,
                version: Some(ver),
            })
        }
        _ => None,
    }
}

enum RepositoryRoute<'a> {
    Index,
    Load { model: &'a str },
    Unload { model: &'a str },
}

fn parse_repository_route(rest: &str) -> Option<RepositoryRoute<'_>> {
    if rest == "index" {
        return Some(RepositoryRoute::Index);
    }
    let mut parts = rest.split('/');
    let first = parts.next()?;
    let model = parts.next()?;
    let action = parts.next()?;
    if parts.next().is_some() || first != "models" || model.is_empty() {
        return None;
    }
    match action {
        "load" => Some(RepositoryRoute::Load { model }),
        "unload" => Some(RepositoryRoute::Unload { model }),
        _ => None,
    }
}

fn decode_http_model_name(raw_model: &str) -> Result<String, HttpResponse> {
    decode_and_validate_http_model_name(raw_model)
        .map_err(|err| HttpResponse::error(400, "Bad Request", err.message()))
}

fn missing_model_or_version_response(
    registry: &ModelRegistry,
    model_name: &str,
    version: Option<&str>,
) -> HttpResponse {
    if let Some(ver) = version
        && registry.resolve(model_name, None).is_some()
    {
        return HttpResponse::error(
            404,
            "Not Found",
            format!("version `{ver}` not found for model `{model_name}`"),
        );
    }
    HttpResponse::error(404, "Not Found", format!("model `{model_name}` not found"))
}

fn resolve_model_and_version(
    registry: &ModelRegistry,
    model_name: &str,
    version: Option<&str>,
) -> Result<(String, Arc<dyn InferenceBackend>), HttpResponse> {
    registry
        .resolve(model_name, version)
        .ok_or_else(|| missing_model_or_version_response(registry, model_name, version))
}

fn check_auth(
    req: &ParsedRequest,
    api_key_verifier: Option<&ApiKeyVerifier>,
) -> Result<(), HttpResponse> {
    let Some(verifier) = api_key_verifier else {
        return Ok(());
    };
    match &req.auth {
        AuthCredentials::Token(token) if verifier.verify_token(Some(token.as_str())) => Ok(()),
        AuthCredentials::Missing => Err(HttpResponse::unauthorized(
            "missing API key: supply Authorization: Bearer <token> or X-API-Key",
        )),
        AuthCredentials::Invalid(reason) => Err(HttpResponse::unauthorized(*reason)),
        AuthCredentials::Token(_) => Err(HttpResponse::unauthorized("invalid API key")),
    }
}

fn is_server_ready(ready: &AtomicBool, registry: &ModelRegistry) -> bool {
    ready.load(Ordering::Acquire)
        && (matches!(
            registry.control_mode(),
            ModelControlMode::Explicit | ModelControlMode::Poll
        ) || registry.has_loaded_models())
}

#[expect(clippy::too_many_arguments)]
fn dispatch_request(
    req: &ParsedRequest,
    request_start: Instant,
    conn_slot: &mut Option<ActiveConnection>,
    active_guard: &mut Option<ActiveRequestGuard>,
    registry: &ModelRegistry,
    batch_submitter: Option<&BatchSubmitter<ParkedBatchRequest>>,
    ready: &AtomicBool,
    api_key_verifier: Option<&ApiKeyVerifier>,
    cors_allow_origin: Option<&str>,
    metrics: Option<&ServingMetrics>,
    serve_metrics_endpoint: bool,
    queue_wait: Duration,
) -> DispatchOutcome {
    let path = req.path.as_str();
    let method = req.method.as_str();

    if method == "OPTIONS" && cors_allow_origin.is_some() {
        return DispatchOutcome::response(HttpResponse::cors_preflight());
    }

    if serve_metrics_endpoint
        && path == "/metrics"
        && let Some(metrics) = metrics
    {
        if method != "GET" {
            return DispatchOutcome::response(HttpResponse::method_not_allowed(
                "GET",
                "expected GET for /metrics",
            ));
        }
        return DispatchOutcome::response(HttpResponse::text(
            200,
            "OK",
            PROMETHEUS_CONTENT_TYPE,
            metrics.render_prometheus(),
        ));
    }

    if path == "/health" {
        if method != "GET" {
            return DispatchOutcome::response(HttpResponse::method_not_allowed(
                "GET",
                "expected GET for /health",
            ));
        }
        return DispatchOutcome::response(if is_server_ready(ready, registry) {
            HttpResponse::json(
                200,
                "OK",
                &LegacyHealthResponse {
                    status: "ok".to_string(),
                },
            )
        } else {
            HttpResponse::json(
                503,
                "Service Unavailable",
                &LegacyHealthResponse {
                    status: "unavailable".to_string(),
                },
            )
        });
    }

    if path == "/v2" {
        if method != "GET" {
            return DispatchOutcome::response(HttpResponse::method_not_allowed(
                "GET",
                "expected GET for /v2",
            ));
        }
        let mut extensions = vec![
            KSERVE_EXT_BINARY_DATA.to_string(),
            KSERVE_EXT_MODEL_CONFIGURATION.to_string(),
        ];
        if metrics.is_some() {
            extensions.push(KSERVE_EXT_STATISTICS.to_string());
        }
        if registry.has_repository() {
            extensions.push(KSERVE_EXT_MODEL_REPOSITORY.to_string());
        }
        return DispatchOutcome::response(HttpResponse::json(
            200,
            "OK",
            &ServerMetadataResponse {
                name: CASTFORGE_PLATFORM.to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                extensions,
            },
        ));
    }

    if path == "/v2/health/live" {
        if method != "GET" {
            return DispatchOutcome::response(HttpResponse::method_not_allowed(
                "GET",
                "expected GET for /v2/health/live",
            ));
        }
        return DispatchOutcome::response(HttpResponse::json(
            200,
            "OK",
            &HealthLiveResponse { live: true },
        ));
    }

    if path == "/v2/health/ready" {
        if method != "GET" {
            return DispatchOutcome::response(HttpResponse::method_not_allowed(
                "GET",
                "expected GET for /v2/health/ready",
            ));
        }
        return DispatchOutcome::response(if is_server_ready(ready, registry) {
            HttpResponse::json(200, "OK", &HealthReadyResponse { ready: true })
        } else {
            HttpResponse::json(
                503,
                "Service Unavailable",
                &HealthReadyResponse { ready: false },
            )
        });
    }

    if let Some(rest) = path.strip_prefix("/v2/repository/") {
        if !registry.has_repository() {
            return DispatchOutcome::response(HttpResponse::error(
                404,
                "Not Found",
                format!("route `{path}` not found"),
            ));
        }
        if let Err(resp) = check_auth(req, api_key_verifier) {
            return DispatchOutcome::response(resp);
        }
        if let Some(route) = parse_repository_route(rest) {
            let resp = match route {
                RepositoryRoute::Index => {
                    if method != "POST" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "POST",
                            "expected POST for /v2/repository/index",
                        ));
                    }
                    handle_repository_index(&req.body, registry)
                }
                RepositoryRoute::Load { model } => {
                    if method != "POST" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "POST",
                            "expected POST for /v2/repository/models/<model_name>/load",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    match registry.load_decoded_model(&model_name) {
                        Ok(()) => HttpResponse::json(200, "OK", &Map::<String, Value>::new()),
                        Err(ServingError::NotFound(msg)) => {
                            HttpResponse::error(404, "Not Found", msg)
                        }
                        Err(ServingError::InvalidState(msg)) => {
                            HttpResponse::error(500, "Internal Server Error", msg)
                        }
                        Err(e) => HttpResponse::error(400, "Bad Request", e.message()),
                    }
                }
                RepositoryRoute::Unload { model } => {
                    if method != "POST" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "POST",
                            "expected POST for /v2/repository/models/<model_name>/unload",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    match registry.unload_decoded_model(&model_name) {
                        Ok(()) => HttpResponse::json(200, "OK", &Map::<String, Value>::new()),
                        Err(ServingError::NotFound(msg)) => {
                            HttpResponse::error(404, "Not Found", msg)
                        }
                        Err(ServingError::InvalidState(msg)) => {
                            HttpResponse::error(500, "Internal Server Error", msg)
                        }
                        Err(e) => HttpResponse::error(400, "Bad Request", e.message()),
                    }
                }
            };
            return DispatchOutcome::response(resp);
        }
    }

    if let Some(rest) = path.strip_prefix("/v2/models/") {
        if let Err(resp) = check_auth(req, api_key_verifier) {
            return DispatchOutcome::response(resp);
        }
        if rest == "stats" && registry.resolve("stats", None).is_none() {
            let Some(metrics) = metrics else {
                return DispatchOutcome::response(HttpResponse::error(
                    404,
                    "Not Found",
                    format!("route `{path}` not found"),
                ));
            };
            if method != "GET" {
                return DispatchOutcome::response(HttpResponse::method_not_allowed(
                    "GET",
                    "expected GET for /v2/models/stats",
                ));
            }
            let loaded = registry.loaded_summary();
            return DispatchOutcome::response(HttpResponse::json(
                200,
                "OK",
                &metrics.kserve_loaded_models_stats(&loaded),
            ));
        }
        if let Some(route) = parse_model_route(rest) {
            return match route {
                ModelRoute::Infer { model, version } => {
                    if method != "POST" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "POST",
                            "expected POST for /v2/models/<model_name>/infer",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    let (resolved_version, backend) =
                        match resolve_model_and_version(registry, &model_name, version) {
                            Ok(resolved) => resolved,
                            Err(resp) => {
                                return DispatchOutcome::response_with_meta(
                                    resp,
                                    AccessLogMeta {
                                        model: Some(model_name),
                                        version: version.map(str::to_owned),
                                        ..AccessLogMeta::default()
                                    },
                                );
                            }
                        };
                    handle_infer_with_batching(
                        &req.body,
                        req.inference_header_content_length,
                        req.keep_alive,
                        req.response_encoding,
                        &req.request_context,
                        method,
                        path,
                        request_start,
                        conn_slot,
                        active_guard,
                        &backend,
                        batch_submitter,
                        Some(&model_name),
                        (!resolved_version.is_empty()).then_some(resolved_version.as_str()),
                        metrics,
                        queue_wait,
                    )
                }
                ModelRoute::Stats { model, version } => {
                    let Some(metrics) = metrics else {
                        return DispatchOutcome::response(HttpResponse::error(
                            404,
                            "Not Found",
                            format!("route `{path}` not found"),
                        ));
                    };
                    if method != "GET" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "GET",
                            "expected GET for /v2/models/<model_name>/stats",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    let (stats, log_version) = match version {
                        Some(ver) => {
                            let (resolved_version, _) =
                                match resolve_model_and_version(registry, &model_name, Some(ver)) {
                                    Ok(resolved) => resolved,
                                    Err(resp) => return DispatchOutcome::response(resp),
                                };
                            let stats =
                                metrics.kserve_model_stats(&model_name, Some(&resolved_version));
                            let log_version =
                                (!resolved_version.is_empty()).then_some(resolved_version);
                            (stats, log_version)
                        }
                        None => {
                            let Some(versions) = registry.loaded_versions(&model_name) else {
                                return DispatchOutcome::response(
                                    missing_model_or_version_response(registry, &model_name, None),
                                );
                            };
                            (
                                metrics.kserve_model_versions_stats(&model_name, &versions),
                                None,
                            )
                        }
                    };
                    let resp = HttpResponse::json(200, "OK", &stats);
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: Some(model_name),
                            version: log_version,
                            ..AccessLogMeta::default()
                        },
                    )
                }
                ModelRoute::Ready { model, version } => {
                    if method != "GET" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "GET",
                            "expected GET for /v2/models/<model_name>/ready",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    let (resolved_version, _) =
                        match resolve_model_and_version(registry, &model_name, version) {
                            Ok(resolved) => resolved,
                            Err(resp) => return DispatchOutcome::response(resp),
                        };
                    let resp = if ready.load(Ordering::Acquire) {
                        HttpResponse::json(200, "OK", &HealthReadyResponse { ready: true })
                    } else {
                        HttpResponse::json(
                            503,
                            "Service Unavailable",
                            &HealthReadyResponse { ready: false },
                        )
                    };
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: Some(model_name),
                            version: (!resolved_version.is_empty()).then_some(resolved_version),
                            ..AccessLogMeta::default()
                        },
                    )
                }
                ModelRoute::Metadata { model, version } => {
                    if method != "GET" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "GET",
                            "expected GET for /v2/models/<model_name>",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    let Some(metadata) = registry.model_metadata(&model_name, version) else {
                        return DispatchOutcome::response(missing_model_or_version_response(
                            registry,
                            &model_name,
                            version,
                        ));
                    };
                    let resp = HttpResponse::json(200, "OK", &metadata);
                    let ver = version
                        .map(str::to_owned)
                        .or_else(|| metadata.versions.first().cloned());
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: Some(model_name),
                            version: ver,
                            ..AccessLogMeta::default()
                        },
                    )
                }
                ModelRoute::Config { model, version } => {
                    if method != "GET" {
                        return DispatchOutcome::response(HttpResponse::method_not_allowed(
                            "GET",
                            "expected GET for /v2/models/<model_name>/config",
                        ));
                    }
                    let model_name = match decode_http_model_name(model) {
                        Ok(name) => name,
                        Err(resp) => return DispatchOutcome::response(resp),
                    };
                    let Some(metadata) = registry.model_metadata(&model_name, version) else {
                        return DispatchOutcome::response(missing_model_or_version_response(
                            registry,
                            &model_name,
                            version,
                        ));
                    };
                    let supports_native_batching = registry
                        .resolve(&model_name, version)
                        .is_some_and(|(_, backend)| backend.supports_native_batching());
                    let model_config = build_model_config_response(
                        &metadata,
                        batch_submitter.map(BatchSubmitter::config),
                        supports_native_batching,
                    );
                    let resp = HttpResponse::json(200, "OK", &model_config);
                    let ver = version
                        .map(str::to_owned)
                        .or_else(|| metadata.versions.first().cloned());
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: Some(model_name),
                            version: ver,
                            ..AccessLogMeta::default()
                        },
                    )
                }
            };
        }
    }

    DispatchOutcome::response(HttpResponse::error(
        404,
        "Not Found",
        format!("route `{path}` not found"),
    ))
}

fn build_model_config_response(
    metadata: &ModelMetadataResponse,
    batch_config: Option<&BatchCoordinatorConfig>,
    supports_native_batching: bool,
) -> ModelConfigResponse {
    match batch_config {
        Some(cfg) => {
            let max_batch_size = u64::try_from(cfg.max_batch_size).unwrap_or(u64::MAX);
            let (preferred_batch_size, max_queue_delay_microseconds) = if supports_native_batching {
                let preferred = cfg
                    .preferred_batch_sizes
                    .iter()
                    .map(|&n| u64::try_from(n).unwrap_or(u64::MAX))
                    .collect();
                let delay_us = u64::try_from(cfg.max_batch_delay.as_micros()).unwrap_or(u64::MAX);
                (preferred, delay_us)
            } else {
                (Vec::new(), 0)
            };
            ModelConfigResponse::from_metadata(
                metadata,
                max_batch_size,
                Some(ModelConfigDynamicBatching {
                    preferred_batch_size,
                    max_queue_delay_microseconds,
                }),
            )
        }
        None => ModelConfigResponse::from_metadata(metadata, 0, None),
    }
}

fn handle_repository_index(body: &[u8], registry: &ModelRegistry) -> HttpResponse {
    let ready_only = if body.iter().all(u8::is_ascii_whitespace) {
        false
    } else {
        let req: RepositoryIndexRequest = match serde_json::from_slice(body) {
            Ok(parsed) => parsed,
            Err(e) => {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    format!("invalid repository index JSON payload: {e}"),
                );
            }
        };
        req.ready.unwrap_or(false)
    };

    match registry.repository_index(ready_only) {
        Ok(entries) => HttpResponse::json(200, "OK", &entries),
        Err(e) => HttpResponse::error(500, "Internal Server Error", e.message()),
    }
}

struct InferFailureRecorder<'a> {
    metrics: Option<&'a ServingMetrics>,
    metric_model: &'a str,
    metric_version: &'a str,
    queue_wait: Duration,
    infer_start: Instant,
}

impl<'a> InferFailureRecorder<'a> {
    fn new(
        metadata: &'a ModelMetadataResponse,
        resolved_model_name: Option<&'a str>,
        requested_version: Option<&'a str>,
        metrics: Option<&'a ServingMetrics>,
        queue_wait: Duration,
        infer_start: Instant,
    ) -> Self {
        let metric_model = resolved_model_name.unwrap_or(&metadata.name);
        let metric_version = requested_version
            .or_else(|| metadata.versions.first().map(String::as_str))
            .unwrap_or("");
        Self {
            metrics,
            metric_model,
            metric_version,
            queue_wait,
            infer_start,
        }
    }

    fn record(
        &self,
        is_server_error: bool,
        compute_input: Option<Duration>,
        compute_infer: Option<Duration>,
    ) {
        if let Some(m) = self.metrics {
            m.record_inference_failure(
                self.metric_model,
                self.metric_version,
                is_server_error,
                self.queue_wait,
                compute_input,
                compute_infer,
                self.queue_wait.saturating_add(self.infer_start.elapsed()),
            );
        }
    }
}

struct PreparedInferRequest<'a> {
    infer_start: Instant,
    compute_input_dur: Duration,
    request_id: Option<String>,
    ordered_inputs: Vec<Vec<u8>>,
    selected_specs: Vec<SelectedOutputSpec>,
    request_batch_size: usize,
    failure_recorder: InferFailureRecorder<'a>,
}

#[expect(clippy::too_many_arguments)]
fn prepare_infer_request<'a>(
    body: &[u8],
    inference_header_content_length: Option<usize>,
    metadata: &'a ModelMetadataResponse,
    resolved_model_name: Option<&'a str>,
    requested_version: Option<&'a str>,
    metrics: Option<&'a ServingMetrics>,
    queue_wait: Duration,
    max_batch_size: Option<usize>,
) -> Result<PreparedInferRequest<'a>, HttpResponse> {
    let infer_start = Instant::now();
    let failure_recorder = InferFailureRecorder::new(
        metadata,
        resolved_model_name,
        requested_version,
        metrics,
        queue_wait,
        infer_start,
    );

    let (json_body, binary_payload) = match inference_header_content_length {
        Some(header_len) => {
            if header_len > body.len() {
                failure_recorder.record(false, None, None);
                return Err(HttpResponse::error(
                    400,
                    "Bad Request",
                    format!(
                        "Inference-Header-Content-Length ({header_len}) exceeds request body \
                         length ({})",
                        body.len()
                    ),
                ));
            }
            (&body[..header_len], Some(&body[header_len..]))
        }
        None => (body, None),
    };

    let mut request: StreamingInferenceRequest<'_> = match serde_json::from_slice(json_body) {
        Ok(req) => req,
        Err(e) => {
            failure_recorder.record(false, None, None);
            return Err(HttpResponse::error(
                400,
                "Bad Request",
                format!("invalid JSON payload: {e}"),
            ));
        }
    };
    let request_id = request.id.take();
    let (ordered_inputs, selected_specs, request_batch_size) =
        match validate_and_extract_streaming_inputs_with_batching(
            request,
            metadata,
            binary_payload,
            max_batch_size,
        ) {
            Ok(extracted) => extracted,
            Err(e) => {
                failure_recorder.record(false, None, None);
                return Err(HttpResponse::error(400, "Bad Request", e.message()));
            }
        };
    let compute_input_dur = infer_start.elapsed();

    if metadata.outputs.is_empty() {
        failure_recorder.record(true, Some(compute_input_dur), None);
        return Err(HttpResponse::error(
            500,
            "Internal Server Error",
            "served model has no output tensor metadata",
        ));
    }

    Ok(PreparedInferRequest {
        infer_start,
        compute_input_dur,
        request_id,
        ordered_inputs,
        selected_specs,
        request_batch_size,
        failure_recorder,
    })
}

fn handle_infer_sync(
    body: &[u8],
    inference_header_content_length: Option<usize>,
    backend: &dyn InferenceBackend,
    resolved_model_name: Option<&str>,
    requested_version: Option<&str>,
    metrics: Option<&ServingMetrics>,
    queue_wait: Duration,
) -> (HttpResponse, Option<Duration>) {
    let metadata = backend.metadata();
    let prepared = match prepare_infer_request(
        body,
        inference_header_content_length,
        metadata,
        resolved_model_name,
        requested_version,
        metrics,
        queue_wait,
        None,
    ) {
        Ok(prepared) => prepared,
        Err(resp) => return (resp, None),
    };

    let compute_start = Instant::now();
    let raw_outputs = match backend.infer(&prepared.ordered_inputs) {
        Ok(out) => out,
        Err(e) => {
            let compute_infer_dur = compute_start.elapsed();
            prepared.failure_recorder.record(
                true,
                Some(prepared.compute_input_dur),
                Some(compute_infer_dur),
            );
            return (
                HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!("inference execution failed: {e}"),
                ),
                Some(compute_infer_dur),
            );
        }
    };
    let compute_infer_dur = compute_start.elapsed();
    let raw_outputs: Vec<OutputBuffer> = raw_outputs.into_iter().map(OutputBuffer::Owned).collect();
    let resp = finalize_infer_response(
        raw_outputs,
        metadata,
        resolved_model_name,
        requested_version,
        prepared.request_id.as_deref(),
        &prepared.selected_specs,
        prepared.request_batch_size,
        false,
        metrics,
        prepared.infer_start,
        queue_wait,
        Duration::ZERO,
        prepared.compute_input_dur,
        compute_infer_dur,
        1,
    );
    (resp, Some(compute_infer_dur))
}

#[expect(clippy::too_many_arguments)]
fn handle_infer_with_batching(
    body: &[u8],
    inference_header_content_length: Option<usize>,
    req_keep_alive: bool,
    response_encoding: Option<ResponseEncoding>,
    request_context: &RequestContext,
    method: &str,
    path: &str,
    request_start: Instant,
    conn_slot: &mut Option<ActiveConnection>,
    active_guard: &mut Option<ActiveRequestGuard>,
    backend: &Arc<dyn InferenceBackend>,
    batch_submitter: Option<&BatchSubmitter<ParkedBatchRequest>>,
    resolved_model_name: Option<&str>,
    requested_version: Option<&str>,
    metrics: Option<&ServingMetrics>,
    queue_wait: Duration,
) -> DispatchOutcome {
    let metadata = backend.metadata();
    let log_model = Some(resolved_model_name.unwrap_or(&metadata.name).to_string());
    let log_version = requested_version
        .or_else(|| metadata.versions.first().map(String::as_str))
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    let Some(submitter) = batch_submitter else {
        let (resp, infer_dur) = handle_infer_sync(
            body,
            inference_header_content_length,
            backend.as_ref(),
            resolved_model_name,
            requested_version,
            metrics,
            queue_wait,
        );
        return DispatchOutcome::response_with_meta(
            resp,
            AccessLogMeta {
                model: log_model,
                version: log_version,
                queue_wait: Some(queue_wait),
                inference_dur: infer_dur,
            },
        );
    };

    let prepared = match prepare_infer_request(
        body,
        inference_header_content_length,
        metadata,
        resolved_model_name,
        requested_version,
        metrics,
        queue_wait,
        Some(submitter.max_batch_size()),
    ) {
        Ok(prepared) => prepared,
        Err(resp) => {
            return DispatchOutcome::response_with_meta(
                resp,
                AccessLogMeta {
                    model: log_model,
                    version: log_version,
                    queue_wait: Some(queue_wait),
                    inference_dur: None,
                },
            );
        }
    };

    let Some(conn) = conn_slot.take() else {
        prepared
            .failure_recorder
            .record(true, Some(prepared.compute_input_dur), None);
        return DispatchOutcome::response_with_meta(
            HttpResponse::error(
                500,
                "Internal Server Error",
                "missing connection state for dynamic batch handoff",
            ),
            AccessLogMeta {
                model: log_model,
                version: log_version,
                queue_wait: Some(queue_wait),
                inference_dur: None,
            },
        );
    };
    // Release potentially large (up to max_body_bytes) read buffer when no pipelined bytes remain.
    let conn_buf = if conn.conn_buf.is_empty() {
        drop(conn.conn_buf);
        None
    } else {
        Some(conn.conn_buf)
    };
    let parked = ParkedBatchRequest {
        stream: conn.stream,
        conn_buf,
        requests_served: conn.requests_served,
        req_keep_alive,
        response_encoding,
        request_context: request_context.clone(),
        method: method.to_string(),
        path: path.to_string(),
        request_start,
        backend: Arc::clone(backend),
        resolved_model_name: prepared.failure_recorder.metric_model.to_string(),
        requested_version: requested_version.map(str::to_owned),
        request_id: prepared.request_id,
        selected_specs: prepared.selected_specs,
        request_batch_size: prepared.request_batch_size,
        infer_start: prepared.infer_start,
        compute_input_dur: prepared.compute_input_dur,
        queue_wait,
        active_guard: active_guard.take(),
    };

    match submitter.try_submit(prepared.ordered_inputs, prepared.request_batch_size, parked) {
        Ok(()) => DispatchOutcome::HandedOff,
        Err((err, mut reclaimed)) => {
            *active_guard = reclaimed.active_guard.take();
            *conn_slot = Some(ActiveConnection {
                stream: reclaimed.stream,
                conn_buf: reclaimed.conn_buf.unwrap_or_else(ConnBuf::new),
                requests_served: reclaimed.requests_served,
                enqueued_at: Instant::now(),
            });
            match err {
                BatchSubmitError::QueueFull => {
                    if let Some(m) = metrics {
                        m.record_overload_rejection();
                    }
                    prepared
                        .failure_recorder
                        .record(true, Some(prepared.compute_input_dur), None);
                    let mut resp = HttpResponse::error(
                        503,
                        "Service Unavailable",
                        "dynamic batch queue is full; retry later",
                    );
                    resp.retry_after_secs = Some(1);
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: log_model,
                            version: log_version,
                            queue_wait: Some(queue_wait),
                            inference_dur: None,
                        },
                    )
                }
                BatchSubmitError::ShuttingDown => {
                    prepared
                        .failure_recorder
                        .record(true, Some(prepared.compute_input_dur), None);
                    let mut resp = HttpResponse::error(
                        503,
                        "Service Unavailable",
                        "server is shutting down; retry later",
                    );
                    resp.retry_after_secs = Some(1);
                    DispatchOutcome::response_with_meta(
                        resp,
                        AccessLogMeta {
                            model: log_model,
                            version: log_version,
                            queue_wait: Some(queue_wait),
                            inference_dur: None,
                        },
                    )
                }
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn finalize_infer_response(
    raw_outputs: Vec<OutputBuffer>,
    metadata: &ModelMetadataResponse,
    resolved_model_name: Option<&str>,
    requested_version: Option<&str>,
    request_id: Option<&str>,
    selected_specs: &[SelectedOutputSpec],
    request_batch_size: usize,
    batched: bool,
    metrics: Option<&ServingMetrics>,
    infer_start: Instant,
    queue_wait: Duration,
    batch_wait: Duration,
    compute_input_dur: Duration,
    compute_infer_dur: Duration,
    execution_count_delta: u64,
) -> HttpResponse {
    let metric_model = resolved_model_name.unwrap_or(&metadata.name);
    let metric_version = requested_version
        .or_else(|| metadata.versions.first().map(String::as_str))
        .unwrap_or("");
    let total_queue_wait = queue_wait.saturating_add(batch_wait);
    let record_fail = || {
        if let Some(m) = metrics {
            m.record_inference_failure(
                metric_model,
                metric_version,
                true,
                total_queue_wait,
                Some(compute_input_dur),
                Some(compute_infer_dur),
                queue_wait.saturating_add(infer_start.elapsed()),
            );
        }
    };

    if raw_outputs.len() != metadata.outputs.len() {
        record_fail();
        return HttpResponse::error(
            500,
            "Internal Server Error",
            format!(
                "backend returned {} output(s), expected {}",
                raw_outputs.len(),
                metadata.outputs.len()
            ),
        );
    }

    let output_start = Instant::now();
    let mut raw_outputs = raw_outputs;
    let binary_count = selected_specs.iter().filter(|spec| spec.binary).count();
    let mut binary_segments = Vec::with_capacity(binary_count);
    let mut taken_mask = 0u64;
    let mut taken_extra: Vec<bool> = Vec::new();
    for selected in selected_specs {
        if selected.binary {
            let already_taken = if selected.index < 64 {
                let bit = 1u64 << selected.index;
                let was_set = (taken_mask & bit) != 0;
                taken_mask |= bit;
                was_set
            } else {
                if taken_extra.is_empty() {
                    taken_extra.resize(raw_outputs.len(), false);
                }
                let slot = taken_extra.get_mut(selected.index);
                match slot {
                    Some(flag) => {
                        let was_set = *flag;
                        *flag = true;
                        was_set
                    }
                    None => true,
                }
            };
            let Some(slot) = (!already_taken)
                .then(|| raw_outputs.get_mut(selected.index))
                .flatten()
            else {
                record_fail();
                let output_label = metadata
                    .outputs
                    .get(selected.index)
                    .map(|out| format!("`{}`", out.name))
                    .unwrap_or_else(|| format!("index {}", selected.index));
                return HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!("output {output_label} selected more than once or out of range"),
                );
            };
            binary_segments.push(std::mem::replace(slot, OutputBuffer::Owned(Vec::new())));
        }
    }

    let mut outputs = Vec::with_capacity(selected_specs.len());
    let mut binary_cursor = 0usize;
    let has_binary_output = !binary_segments.is_empty();
    let mut total_json_elems = 0usize;

    for selected in selected_specs {
        let Some(out_spec) = metadata.outputs.get(selected.index) else {
            record_fail();
            return HttpResponse::error(
                500,
                "Internal Server Error",
                format!("output index {} out of range", selected.index),
            );
        };
        let dtype = match KServeDataType::parse(&out_spec.datatype) {
            Ok(d) => d,
            Err(e) => {
                record_fail();
                return HttpResponse::error(500, "Internal Server Error", e.message());
            }
        };
        let (expected_elems, output_shape) = if batched {
            let elems = match out_spec.num_elements_for_batch(request_batch_size) {
                Ok(n) => n,
                Err(e) => {
                    record_fail();
                    return HttpResponse::error(500, "Internal Server Error", e.message());
                }
            };
            let shape = match out_spec.shape_for_batch(request_batch_size) {
                Ok(s) => Cow::Owned(s),
                Err(e) => {
                    record_fail();
                    return HttpResponse::error(500, "Internal Server Error", e.message());
                }
            };
            (elems, shape)
        } else {
            let elems = match out_spec.num_elements() {
                Ok(n) => n,
                Err(e) => {
                    record_fail();
                    return HttpResponse::error(500, "Internal Server Error", e.message());
                }
            };
            (elems, Cow::Borrowed(out_spec.shape.as_slice()))
        };
        if selected.binary {
            let Some(raw_bytes) = binary_segments
                .get(binary_cursor)
                .map(OutputBuffer::as_slice)
            else {
                record_fail();
                return HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!("missing binary output buffer for `{}`", out_spec.name),
                );
            };
            binary_cursor += 1;
            let Some(expected_bytes) = expected_elems.checked_mul(dtype.byte_size()) else {
                record_fail();
                return HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!(
                        "output `{}` byte length overflow for {expected_elems} element(s)",
                        out_spec.name
                    ),
                );
            };
            if raw_bytes.len() != expected_bytes {
                record_fail();
                return HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!(
                        "output `{}` byte length mismatch: expected {expected_bytes} byte(s), \
                         got {}",
                        out_spec.name,
                        raw_bytes.len()
                    ),
                );
            }
            let mut params = Map::new();
            params.insert("binary_data_size".to_string(), Value::from(raw_bytes.len()));
            outputs.push(StreamingResponseOutput {
                name: &out_spec.name,
                shape: output_shape,
                datatype: &out_spec.datatype,
                parameters: Some(params),
                data: None,
            });
        } else {
            let Some(raw_bytes) = raw_outputs.get(selected.index).map(OutputBuffer::as_slice)
            else {
                record_fail();
                return HttpResponse::error(
                    500,
                    "Internal Server Error",
                    format!("missing JSON output buffer for `{}`", out_spec.name),
                );
            };
            let data =
                match StreamingTensorData::new(dtype, raw_bytes, &out_spec.name, expected_elems) {
                    Ok(d) => d,
                    Err(e) => {
                        record_fail();
                        return HttpResponse::error(500, "Internal Server Error", e.message());
                    }
                };
            total_json_elems = total_json_elems.saturating_add(expected_elems);
            outputs.push(StreamingResponseOutput {
                name: &out_spec.name,
                shape: output_shape,
                datatype: &out_spec.datatype,
                parameters: None,
                data: Some(data),
            });
        }
    }

    let response = StreamingInferenceResponse {
        model_name: resolved_model_name.unwrap_or(&metadata.name),
        model_version: requested_version.or_else(|| metadata.versions.first().map(String::as_str)),
        id: request_id,
        parameters: None,
        outputs,
    };
    let http_resp = if has_binary_output {
        HttpResponse::binary_inference(200, "OK", &response, binary_segments)
    } else {
        let estimated_cap = total_json_elems
            .saturating_mul(8)
            .min(8 * 1024 * 1024)
            .saturating_add(256);
        let mut response_body = Vec::with_capacity(estimated_cap);
        match serde_json::to_writer(&mut response_body, &response) {
            Ok(()) => HttpResponse {
                status: 200,
                reason: "OK",
                content_type: "application/json",
                allow: None,
                retry_after_secs: None,
                www_authenticate: None,
                is_preflight: false,
                body: response_body,
                binary_payload: None,
            },
            Err(e) => HttpResponse::error(500, "Internal Server Error", e.to_string()),
        }
    };
    let compute_output_dur = output_start.elapsed();
    if http_resp.status == 200 {
        if let Some(m) = metrics {
            m.record_inference_success_with_counts(
                metric_model,
                metric_version,
                request_batch_size as u64,
                execution_count_delta,
                total_queue_wait,
                compute_input_dur,
                compute_infer_dur,
                compute_output_dur,
                total_queue_wait
                    .saturating_add(compute_input_dur)
                    .saturating_add(compute_infer_dur)
                    .saturating_add(compute_output_dur),
            );
        }
    } else {
        record_fail();
    }
    http_resp
}

#[expect(clippy::too_many_arguments)]
fn read_http_request(
    stream: &mut TcpStream,
    conn_buf: &mut ConnBuf,
    api_key_verifier: Option<&ApiKeyVerifier>,
    cors_enabled: bool,
    max_header_bytes: usize,
    max_body_bytes: usize,
    read_timeout: Duration,
    timeout_state: &mut ReadTimeoutState,
) -> Result<ParsedRequest, Box<ReadRequestFailure>> {
    let mut chunk = [0u8; SOCKET_READ_BUF_BYTES];

    let deadline = Instant::now() + read_timeout;
    let mut scan_from = 0usize;
    let header_end;

    loop {
        if let Some(rel) = find_header_end(&conn_buf.unread()[scan_from..]) {
            let pos = scan_from + rel;
            if pos > max_header_bytes {
                return Err(ReadRequestFailure::without_headers(
                    ReadRequestError::HeadersTooLarge(format!(
                        "request headers exceed limit of {max_header_bytes} bytes"
                    )),
                ));
            }
            header_end = pos;
            break;
        }
        if conn_buf.unread_len() >= max_header_bytes {
            return Err(ReadRequestFailure::without_headers(
                ReadRequestError::HeadersTooLarge(format!(
                    "request headers exceed limit of {max_header_bytes} bytes"
                )),
            ));
        }
        scan_from = conn_buf.unread_len().saturating_sub(3);
        let n = read_socket_chunk(stream, &mut chunk, deadline, timeout_state)
            .map_err(ReadRequestFailure::without_headers)?;
        if n == 0 {
            if conn_buf.is_empty() {
                return Err(ReadRequestFailure::without_headers(
                    ReadRequestError::Closed,
                ));
            }
            return Err(ReadRequestFailure::without_headers(
                ReadRequestError::BadRequest(
                    "unexpected EOF while reading HTTP headers".to_string(),
                ),
            ));
        }
        // Keep the full read chunk so body bytes arriving in the same packet past
        // `max_header_bytes` are not dropped when `\r\n\r\n` finishes within `max_header_bytes`.
        conn_buf.extend_from_slice(&chunk[..n]);
        if let Some(rel) = find_header_end(&conn_buf.unread()[scan_from..]) {
            let pos = scan_from + rel;
            if pos > max_header_bytes {
                return Err(ReadRequestFailure::without_headers(
                    ReadRequestError::HeadersTooLarge(format!(
                        "request headers exceed limit of {max_header_bytes} bytes"
                    )),
                ));
            }
            header_end = pos;
            break;
        }
        if conn_buf.unread_len() >= max_header_bytes {
            return Err(ReadRequestFailure::without_headers(
                ReadRequestError::HeadersTooLarge(format!(
                    "request headers exceed limit of {max_header_bytes} bytes"
                )),
            ));
        }
    }

    let (
        method,
        path,
        auth,
        content_length,
        inference_header_content_length,
        is_chunked,
        expect_continue,
        keep_alive,
        content_encoding_res,
        negotiated_encoding,
        request_context,
    ) = {
        let header_bytes = &conn_buf.unread()[..header_end];
        let header_str = std::str::from_utf8(header_bytes).map_err(|_| {
            ReadRequestFailure::without_headers(ReadRequestError::BadRequest(
                "HTTP headers must be valid UTF-8/ASCII".to_string(),
            ))
        })?;

        let mut lines = header_str.split("\r\n");
        let request_line = lines.next().ok_or_else(|| {
            ReadRequestFailure::without_headers(ReadRequestError::BadRequest(
                "empty HTTP request".to_string(),
            ))
        })?;
        let mut parts = request_line.split_whitespace();
        let method = parts
            .next()
            .ok_or_else(|| {
                ReadRequestFailure::without_headers(ReadRequestError::BadRequest(
                    "missing HTTP method".to_string(),
                ))
            })?
            .to_string();
        let target = parts.next().ok_or_else(|| {
            ReadRequestFailure::without_headers(ReadRequestError::BadRequest(
                "missing HTTP request target".to_string(),
            ))
        })?;
        let version = parts.next().ok_or_else(|| {
            ReadRequestFailure::without_headers(ReadRequestError::BadRequest(
                "missing HTTP version".to_string(),
            ))
        })?;
        if parts.next().is_some() {
            return Err(ReadRequestFailure::without_headers(
                ReadRequestError::BadRequest("malformed HTTP request line".to_string()),
            ));
        }
        if version != "HTTP/1.1" && version != "HTTP/1.0" {
            return Err(ReadRequestFailure::without_headers(
                ReadRequestError::BadRequest(format!("unsupported HTTP version `{version}`")),
            ));
        }
        let is_http_1_1 = version == "HTTP/1.1";
        let path = target.split('?').next().unwrap_or(target).to_string();

        let mut content_length: Option<usize> = None;
        let mut inference_header_content_length: Option<usize> = None;
        let mut is_chunked = false;
        let mut expect_continue = false;
        let mut connection_close = false;
        let mut connection_keep_alive = false;
        let mut auth_header = SecretHeader(None);
        let mut api_key_header = SecretHeader(None);
        let mut content_encoding_res: Result<Option<ContentEncoding>, String> = Ok(None);
        let mut accept_encoding = AcceptEncodingPrefs::default();
        let mut raw_request_id: Option<&str> = None;
        let mut raw_traceparent: Option<&str> = None;
        let mut duplicate_traceparent = false;
        let mut raw_tracestate: Option<String> = None;
        let mut tracestate_overflow = false;

        for line in lines {
            if line.is_empty() {
                continue;
            }
            let Some((name, raw_val)) = line.split_once(':') else {
                return Err(ReadRequestFailure::without_headers(
                    ReadRequestError::BadRequest("malformed HTTP header line".to_string()),
                ));
            };
            let val = raw_val.trim();
            if name.eq_ignore_ascii_case("content-length") {
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ReadRequestFailure::without_headers(
                        ReadRequestError::BadRequest(format!(
                            "invalid Content-Length header `{val}`"
                        )),
                    ));
                }
                let parsed: usize = val.parse().map_err(|_| {
                    ReadRequestFailure::without_headers(ReadRequestError::BadRequest(format!(
                        "invalid Content-Length header `{val}`"
                    )))
                })?;
                if let Some(prev) = content_length
                    && prev != parsed
                {
                    return Err(ReadRequestFailure::without_headers(
                        ReadRequestError::BadRequest(
                            "conflicting Content-Length headers".to_string(),
                        ),
                    ));
                }
                content_length = Some(parsed);
            } else if name.eq_ignore_ascii_case("inference-header-content-length") {
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ReadRequestFailure::without_headers(
                        ReadRequestError::BadRequest(format!(
                            "invalid Inference-Header-Content-Length header `{val}`"
                        )),
                    ));
                }
                let parsed: usize = val.parse().map_err(|_| {
                    ReadRequestFailure::without_headers(ReadRequestError::BadRequest(format!(
                        "invalid Inference-Header-Content-Length header `{val}`"
                    )))
                })?;
                if let Some(prev) = inference_header_content_length
                    && prev != parsed
                {
                    return Err(ReadRequestFailure::without_headers(
                        ReadRequestError::BadRequest(
                            "conflicting Inference-Header-Content-Length headers".to_string(),
                        ),
                    ));
                }
                inference_header_content_length = Some(parsed);
            } else if name.eq_ignore_ascii_case("authorization") {
                if auth_header.is_some() {
                    auth_header.set(Err("duplicate Authorization header"));
                } else {
                    auth_header.set(parse_bearer_token(val));
                }
            } else if name.eq_ignore_ascii_case("x-api-key") {
                if api_key_header.is_some() {
                    api_key_header.set(Err("duplicate X-API-Key header"));
                } else if val.is_empty() {
                    api_key_header.set(Err("empty X-API-Key header"));
                } else {
                    api_key_header.set(Ok(val.to_string()));
                }
            } else if name.eq_ignore_ascii_case("x-request-id") {
                if raw_request_id.is_none() {
                    raw_request_id = Some(val);
                }
            } else if name.eq_ignore_ascii_case("traceparent") {
                if raw_traceparent.is_some() {
                    duplicate_traceparent = true;
                } else {
                    raw_traceparent = Some(val);
                }
            } else if name.eq_ignore_ascii_case("tracestate") {
                if !val.is_empty() && !tracestate_overflow {
                    match raw_tracestate.as_mut() {
                        Some(existing) => {
                            if existing.len() + 1 + val.len() <= MAX_TRACESTATE_LEN {
                                existing.push(',');
                                existing.push_str(val);
                            } else {
                                tracestate_overflow = true;
                                raw_tracestate = None;
                            }
                        }
                        None => {
                            if val.len() <= MAX_TRACESTATE_LEN {
                                raw_tracestate = Some(val.to_string());
                            } else {
                                tracestate_overflow = true;
                            }
                        }
                    }
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if val.eq_ignore_ascii_case("chunked") {
                    is_chunked = true;
                } else {
                    return Err(ReadRequestFailure::without_headers(
                        ReadRequestError::BadRequest(format!(
                            "unsupported Transfer-Encoding `{val}`"
                        )),
                    ));
                }
            } else if name.eq_ignore_ascii_case("content-encoding") {
                if let Ok(slot) = &mut content_encoding_res
                    && let Err(msg) = parse_content_encoding_header(val, slot)
                {
                    content_encoding_res = Err(msg);
                }
            } else if name.eq_ignore_ascii_case("accept-encoding") {
                parse_accept_encoding_header(val, &mut accept_encoding);
            } else if name.eq_ignore_ascii_case("expect")
                && val.eq_ignore_ascii_case("100-continue")
            {
                expect_continue = true;
            } else if name.eq_ignore_ascii_case("connection") {
                for token in val.split(',').map(str::trim) {
                    if token.eq_ignore_ascii_case("close") {
                        connection_close = true;
                    } else if token.eq_ignore_ascii_case("keep-alive") {
                        connection_keep_alive = true;
                    }
                }
            }
        }

        let keep_alive = if connection_close {
            false
        } else if is_http_1_1 {
            true
        } else {
            connection_keep_alive
        };

        let auth = match (auth_header.take(), api_key_header.take()) {
            (None, None) => AuthCredentials::Missing,
            (Some(Ok(tok)), None) | (None, Some(Ok(tok))) => AuthCredentials::Token(tok),
            (Some(Err(reason)), opt) | (opt, Some(Err(reason))) => {
                if let Some(Ok(mut tok)) = opt {
                    tok.zeroize();
                }
                AuthCredentials::Invalid(reason)
            }
            (Some(Ok(mut t1)), Some(Ok(mut t2))) => {
                t1.zeroize();
                t2.zeroize();
                AuthCredentials::Invalid("conflicting Authorization and X-API-Key headers")
            }
        };

        let traceparent = if duplicate_traceparent {
            None
        } else {
            raw_traceparent
        };
        let request_context =
            RequestContext::from_headers(raw_request_id, traceparent, raw_tracestate.as_deref());

        (
            method,
            path,
            auth,
            content_length,
            inference_header_content_length,
            is_chunked,
            expect_continue,
            keep_alive,
            content_encoding_res,
            accept_encoding.select(),
            request_context,
        )
    };

    if !(method == "OPTIONS" && cors_enabled)
        && (path.starts_with("/v2/models/") || path.starts_with("/v2/repository/"))
        && let Some(verifier) = api_key_verifier
    {
        match &auth {
            AuthCredentials::Token(token) if verifier.verify_token(Some(token.as_str())) => {}
            AuthCredentials::Missing => {
                return Err(ReadRequestFailure::with_headers(
                    ReadRequestError::Unauthorized(
                        "missing API key: supply Authorization: Bearer <token> or X-API-Key"
                            .to_string(),
                    ),
                    request_context,
                    method,
                    path,
                ));
            }
            AuthCredentials::Invalid(reason) => {
                return Err(ReadRequestFailure::with_headers(
                    ReadRequestError::Unauthorized((*reason).to_string()),
                    request_context,
                    method,
                    path,
                ));
            }
            AuthCredentials::Token(_) => {
                return Err(ReadRequestFailure::with_headers(
                    ReadRequestError::Unauthorized("invalid API key".to_string()),
                    request_context,
                    method,
                    path,
                ));
            }
        }
    }

    let content_encoding = match content_encoding_res {
        Ok(enc) => enc.unwrap_or(ContentEncoding::Identity),
        Err(msg) => {
            return Err(ReadRequestFailure::with_headers(
                ReadRequestError::UnsupportedMediaType(msg),
                request_context,
                method,
                path,
            ));
        }
    };

    let response_encoding = match negotiated_encoding {
        NegotiatedEncoding::Identity => None,
        NegotiatedEncoding::Gzip => Some(ResponseEncoding::Gzip),
        NegotiatedEncoding::Deflate => Some(ResponseEncoding::Deflate),
        NegotiatedEncoding::NotAcceptable => {
            return Err(ReadRequestFailure::with_headers(
                ReadRequestError::NotAcceptable(
                    "Accept-Encoding rejects all supported content codings \
                     (supported: identity, gzip, deflate)"
                        .to_string(),
                ),
                request_context,
                method,
                path,
            ));
        }
    };

    if is_chunked && content_length.is_some() {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::BadRequest(
                "conflicting Content-Length and Transfer-Encoding headers".to_string(),
            ),
            request_context,
            method,
            path,
        ));
    }

    if let Some(len) = content_length
        && len > max_body_bytes
    {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::PayloadTooLarge(format!(
                "request body of {len} bytes exceeds limit of {max_body_bytes} bytes"
            )),
            request_context,
            method,
            path,
        ));
    }

    if let Some(hdr_len) = inference_header_content_length
        && hdr_len > max_body_bytes
    {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::PayloadTooLarge(format!(
                "Inference-Header-Content-Length ({hdr_len}) exceeds limit of {max_body_bytes} \
                 bytes"
            )),
            request_context,
            method,
            path,
        ));
    }

    if content_encoding == ContentEncoding::Identity
        && let Some(hdr_len) = inference_header_content_length
        && let Some(len) = content_length
        && hdr_len > len
    {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::BadRequest(format!(
                "Inference-Header-Content-Length ({hdr_len}) exceeds Content-Length ({len})"
            )),
            request_context,
            method,
            path,
        ));
    }

    if method == "POST" && !is_chunked && content_length.is_none() {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::LengthRequired(
                "POST requests require a Content-Length or Transfer-Encoding header".to_string(),
            ),
            request_context,
            method,
            path,
        ));
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    conn_buf.consume(header_end + 4);
    let raw_body_res = if is_chunked {
        read_chunked_body(stream, conn_buf, max_body_bytes, deadline, timeout_state)
    } else if let Some(len) = content_length {
        read_fixed_body(stream, conn_buf, len, deadline, timeout_state)
    } else {
        Ok(Vec::new())
    };
    let raw_body = match raw_body_res {
        Ok(b) => b,
        Err(err) => {
            return Err(ReadRequestFailure::with_headers(
                err,
                request_context,
                method,
                path,
            ));
        }
    };
    let body = match decompress_request_body(raw_body, content_encoding, max_body_bytes) {
        Ok(b) => b,
        Err(err) => {
            return Err(ReadRequestFailure::with_headers(
                err,
                request_context,
                method,
                path,
            ));
        }
    };

    if let Some(hdr_len) = inference_header_content_length
        && hdr_len > body.len()
    {
        return Err(ReadRequestFailure::with_headers(
            ReadRequestError::BadRequest(format!(
                "Inference-Header-Content-Length ({hdr_len}) exceeds request body length ({})",
                body.len()
            )),
            request_context,
            method,
            path,
        ));
    }

    Ok(ParsedRequest {
        method,
        path,
        auth,
        body,
        inference_header_content_length,
        keep_alive,
        response_encoding,
        request_context,
    })
}

fn parse_content_encoding_header(
    val: &str,
    slot: &mut Option<ContentEncoding>,
) -> Result<(), String> {
    let mut saw_any = false;
    for raw_token in val.split(',') {
        let token = raw_token.trim();
        if token.is_empty() {
            return Err(format!("invalid Content-Encoding header `{val}`"));
        }
        saw_any = true;
        if slot.is_some() {
            return Err(format!("stacked Content-Encoding `{val}` is not supported"));
        }
        let parsed = if token.eq_ignore_ascii_case("identity") {
            ContentEncoding::Identity
        } else if token.eq_ignore_ascii_case("gzip") || token.eq_ignore_ascii_case("x-gzip") {
            ContentEncoding::Gzip
        } else if token.eq_ignore_ascii_case("deflate") {
            ContentEncoding::Deflate
        } else {
            return Err(format!(
                "unsupported Content-Encoding `{token}` (supported: identity, gzip, deflate)"
            ));
        };
        *slot = Some(parsed);
    }
    if !saw_any {
        return Err("empty Content-Encoding header".to_string());
    }
    Ok(())
}

fn merge_q(slot: &mut Option<u16>, q: u16) {
    *slot = Some(slot.map_or(q, |prev| prev.max(q)));
}

fn parse_accept_encoding_header(val: &str, prefs: &mut AcceptEncodingPrefs) {
    for raw_item in val.split(',') {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let mut parts = item.split(';');
        let coding = parts.next().unwrap_or("").trim();
        if coding.is_empty() {
            continue;
        }
        let mut q = 1000u16;
        let mut valid = true;
        for raw_param in parts {
            let param = raw_param.trim();
            if param.is_empty() {
                continue;
            }
            let Some((k, v)) = param.split_once('=') else {
                valid = false;
                break;
            };
            if k.trim().eq_ignore_ascii_case("q") {
                match parse_qvalue(v.trim()) {
                    Some(parsed_q) => q = parsed_q,
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
        }
        if !valid {
            continue;
        }
        if coding.eq_ignore_ascii_case("gzip") || coding.eq_ignore_ascii_case("x-gzip") {
            merge_q(&mut prefs.gzip_q, q);
        } else if coding.eq_ignore_ascii_case("deflate") {
            merge_q(&mut prefs.deflate_q, q);
        } else if coding.eq_ignore_ascii_case("identity") {
            merge_q(&mut prefs.identity_q, q);
        } else if coding == "*" {
            merge_q(&mut prefs.wildcard_q, q);
        }
    }
}

fn parse_qvalue(val: &str) -> Option<u16> {
    if val.is_empty() {
        return None;
    }
    let (whole, frac) = match val.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (val, None),
    };
    match whole {
        "1" => {
            if let Some(f) = frac
                && (f.len() > 3 || !f.bytes().all(|b| b == b'0'))
            {
                return None;
            }
            Some(1000)
        }
        "0" => {
            let Some(f) = frac else {
                return Some(0);
            };
            if f.len() > 3 || !f.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut scaled = 0u16;
            let mut mult = 100u16;
            for b in f.bytes() {
                scaled += u16::from(b - b'0') * mult;
                mult /= 10;
            }
            Some(scaled)
        }
        _ => None,
    }
}

fn decompress_request_body(
    raw: Vec<u8>,
    encoding: ContentEncoding,
    max_body_bytes: usize,
) -> Result<Vec<u8>, ReadRequestError> {
    match encoding {
        ContentEncoding::Identity => Ok(raw),
        ContentEncoding::Gzip => {
            read_bounded_decompressed(GzDecoder::new(raw.as_slice()), max_body_bytes, "gzip")
        }
        ContentEncoding::Deflate => {
            read_bounded_decompressed(ZlibDecoder::new(raw.as_slice()), max_body_bytes, "deflate")
        }
    }
}

fn read_bounded_decompressed<R: Read>(
    decoder: R,
    max_body_bytes: usize,
    encoding_name: &str,
) -> Result<Vec<u8>, ReadRequestError> {
    let limit = (max_body_bytes as u64).saturating_add(1);
    let mut limited = decoder.take(limit);
    let mut out = Vec::with_capacity(max_body_bytes.min(MAX_INITIAL_BODY_ALLOC));
    limited.read_to_end(&mut out).map_err(|e| {
        ReadRequestError::BadRequest(format!("invalid {encoding_name} request body: {e}"))
    })?;
    if out.len() > max_body_bytes {
        return Err(ReadRequestError::PayloadTooLarge(format!(
            "decompressed {encoding_name} request body exceeds limit of {max_body_bytes} bytes"
        )));
    }
    Ok(out)
}

fn is_compression_eligible(
    resp: &HttpResponse,
    binary_segments: &[OutputBuffer],
    uncompressed_len: usize,
) -> bool {
    if resp.status == 204 || uncompressed_len < MIN_COMPRESSION_BYTES || !binary_segments.is_empty()
    {
        return false;
    }
    let media_type = resp
        .content_type
        .split(';')
        .next()
        .unwrap_or(resp.content_type)
        .trim();
    !media_type.eq_ignore_ascii_case("application/octet-stream")
}

fn compress_response_body(body: &[u8], encoding: ResponseEncoding) -> std::io::Result<Vec<u8>> {
    let initial_capacity = (body.len() / 2).clamp(256, MAX_INITIAL_BODY_ALLOC);
    match encoding {
        ResponseEncoding::Gzip => {
            let mut encoder =
                GzEncoder::new(Vec::with_capacity(initial_capacity), Compression::fast());
            encoder.write_all(body)?;
            encoder.finish()
        }
        ResponseEncoding::Deflate => {
            let mut encoder =
                ZlibEncoder::new(Vec::with_capacity(initial_capacity), Compression::fast());
            encoder.write_all(body)?;
            encoder.finish()
        }
    }
}

fn parse_bearer_token(val: &str) -> Result<String, &'static str> {
    let mut parts = val.split_whitespace();
    let Some(scheme) = parts.next() else {
        return Err("missing Authorization scheme");
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return Err("unsupported Authorization scheme");
    }
    let Some(token) = parts.next() else {
        return Err("missing Bearer token");
    };
    if parts.next().is_some() || token.is_empty() {
        return Err("malformed Bearer Authorization header");
    }
    Ok(token.to_string())
}

fn read_fixed_body(
    stream: &mut TcpStream,
    conn_buf: &mut ConnBuf,
    content_length: usize,
    deadline: Instant,
    timeout_state: &mut ReadTimeoutState,
) -> Result<Vec<u8>, ReadRequestError> {
    if conn_buf.unread_len() >= content_length {
        let body = conn_buf.unread()[..content_length].to_vec();
        conn_buf.consume(content_length);
        return Ok(body);
    }
    let mut body = Vec::with_capacity(content_length.min(MAX_INITIAL_BODY_ALLOC));
    body.extend_from_slice(conn_buf.unread());
    conn_buf.clear();
    let mut chunk = [0u8; SOCKET_READ_BUF_BYTES];
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = read_socket_chunk(stream, &mut chunk[..to_read], deadline, timeout_state)?;
        if n == 0 {
            return Err(ReadRequestError::BadRequest(
                "unexpected EOF while reading request body".to_string(),
            ));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Ok(body)
}

fn read_chunked_body(
    stream: &mut TcpStream,
    conn_buf: &mut ConnBuf,
    max_body_bytes: usize,
    deadline: Instant,
    timeout_state: &mut ReadTimeoutState,
) -> Result<Vec<u8>, ReadRequestError> {
    let max_wire_bytes = max_body_bytes
        .saturating_mul(2)
        .max(max_body_bytes.saturating_add(64 * 1024));
    let mut total_wire_bytes = conn_buf.unread_len();
    if total_wire_bytes > max_wire_bytes {
        return Err(ReadRequestError::PayloadTooLarge(format!(
            "chunked request framing exceeds limit of {max_wire_bytes} bytes"
        )));
    }
    let mut out = Vec::new();
    let mut scratch = [0u8; SOCKET_READ_BUF_BYTES];

    loop {
        let mut scan_from = 0usize;
        let line_end = loop {
            if let Some(rel) = find_crlf(&conn_buf.unread()[scan_from..]) {
                let pos = scan_from + rel;
                if pos > MAX_CHUNK_LINE_BYTES {
                    return Err(ReadRequestError::BadRequest(
                        "chunk size line exceeds limit".to_string(),
                    ));
                }
                break pos;
            }
            if conn_buf.unread_len() > MAX_CHUNK_LINE_BYTES {
                return Err(ReadRequestError::BadRequest(
                    "chunk size line exceeds limit".to_string(),
                ));
            }
            scan_from = conn_buf.unread_len().saturating_sub(1);
            let n = read_socket_chunk(stream, &mut scratch, deadline, timeout_state)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "unexpected EOF in chunked request body".to_string(),
                ));
            }
            total_wire_bytes = total_wire_bytes.saturating_add(n);
            if total_wire_bytes > max_wire_bytes {
                return Err(ReadRequestError::PayloadTooLarge(format!(
                    "chunked request framing exceeds limit of {max_wire_bytes} bytes"
                )));
            }
            conn_buf.extend_from_slice(&scratch[..n]);
        };

        let chunk_size = {
            let size_line = std::str::from_utf8(&conn_buf.unread()[..line_end]).map_err(|_| {
                ReadRequestError::BadRequest("invalid UTF-8 in chunk size line".to_string())
            })?;
            let size_hex = size_line.split(';').next().unwrap_or(size_line).trim();
            usize::from_str_radix(size_hex, 16).map_err(|_| {
                ReadRequestError::BadRequest(format!("invalid hex chunk size `{size_hex}`"))
            })?
        };
        let payload_start = line_end + 2;

        if chunk_size == 0 {
            let trailer_end = payload_start + 2;
            while conn_buf.unread_len() < trailer_end {
                let n = read_socket_chunk(stream, &mut scratch, deadline, timeout_state)?;
                if n == 0 {
                    return Err(ReadRequestError::BadRequest(
                        "unexpected EOF in terminating chunk trailer".to_string(),
                    ));
                }
                total_wire_bytes = total_wire_bytes.saturating_add(n);
                if total_wire_bytes > max_wire_bytes {
                    return Err(ReadRequestError::PayloadTooLarge(format!(
                        "chunked request framing exceeds limit of {max_wire_bytes} bytes"
                    )));
                }
                conn_buf.extend_from_slice(&scratch[..n]);
            }
            if &conn_buf.unread()[payload_start..trailer_end] != b"\r\n" {
                return Err(ReadRequestError::BadRequest(
                    "missing CRLF terminator after final zero-size chunk".to_string(),
                ));
            }
            conn_buf.consume(trailer_end);
            break;
        }
        if out.len().saturating_add(chunk_size) > max_body_bytes {
            return Err(ReadRequestError::PayloadTooLarge(format!(
                "chunked request body exceeds limit of {max_body_bytes} bytes"
            )));
        }

        let needed_end = payload_start
            .checked_add(chunk_size)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| {
                ReadRequestError::PayloadTooLarge("chunked request size overflow".to_string())
            })?;
        while conn_buf.unread_len() < needed_end {
            let n = read_socket_chunk(stream, &mut scratch, deadline, timeout_state)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "unexpected EOF while reading chunk data".to_string(),
                ));
            }
            total_wire_bytes = total_wire_bytes.saturating_add(n);
            if total_wire_bytes > max_wire_bytes {
                return Err(ReadRequestError::PayloadTooLarge(format!(
                    "chunked request framing exceeds limit of {max_wire_bytes} bytes"
                )));
            }
            conn_buf.extend_from_slice(&scratch[..n]);
        }

        let unread = conn_buf.unread();
        out.extend_from_slice(&unread[payload_start..payload_start + chunk_size]);
        if &unread[payload_start + chunk_size..needed_end] != b"\r\n" {
            return Err(ReadRequestError::BadRequest(
                "missing CRLF terminator after chunk payload".to_string(),
            ));
        }
        conn_buf.consume(needed_end);
    }

    Ok(out)
}

fn read_socket_chunk(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
    timeout_state: &mut ReadTimeoutState,
) -> Result<usize, ReadRequestError> {
    loop {
        let now = Instant::now();
        let Some(remaining) = deadline.checked_duration_since(now) else {
            return Err(ReadRequestError::Timeout);
        };
        if remaining.is_zero() {
            return Err(ReadRequestError::Timeout);
        }
        let should_update = match timeout_state.last_applied {
            None => true,
            Some(prev) => {
                prev.abs_diff(remaining) >= TIMEOUT_REFRESH_THRESHOLD
                    || (remaining < TIMEOUT_REFRESH_THRESHOLD && remaining < prev)
            }
        };
        if should_update {
            let _ = stream.set_read_timeout(Some(remaining));
            timeout_state.last_applied = Some(remaining);
        }
        match stream.read(dst) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if Instant::now() >= deadline {
                    return Err(ReadRequestError::Timeout);
                }
                timeout_state.last_applied = None;
            }
            Err(_) => return Err(ReadRequestError::Closed),
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

const MAX_IO_SLICES: usize = 32;

fn write_all_vectored<W: Write>(writer: &mut W, segments: &[&[u8]]) -> std::io::Result<()> {
    let mut seg_idx = 0usize;
    let mut seg_offset = 0usize;

    while seg_idx < segments.len() {
        while seg_idx < segments.len() && seg_offset >= segments[seg_idx].len() {
            seg_idx += 1;
            seg_offset = 0;
        }
        if seg_idx >= segments.len() {
            break;
        }

        let mut io_slices = [IoSlice::new(&[]); MAX_IO_SLICES];
        let mut count = 0usize;
        let mut scan_idx = seg_idx;
        let mut scan_offset = seg_offset;
        while scan_idx < segments.len() && count < MAX_IO_SLICES {
            let slice = segments[scan_idx].get(scan_offset..).unwrap_or(&[]);
            if !slice.is_empty() {
                io_slices[count] = IoSlice::new(slice);
                count += 1;
            }
            scan_idx += 1;
            scan_offset = 0;
        }
        if count == 0 {
            break;
        }

        match writer.write_vectored(&io_slices[..count]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole response via vectored I/O",
                ));
            }
            Ok(mut written) => {
                while written > 0 && seg_idx < segments.len() {
                    let rem = segments[seg_idx].len().saturating_sub(seg_offset);
                    if written < rem {
                        seg_offset = seg_offset.checked_add(written).ok_or_else(|| {
                            std::io::Error::new(
                                ErrorKind::InvalidData,
                                "vectored write offset overflow",
                            )
                        })?;
                        written = 0;
                    } else {
                        written -= rem;
                        seg_idx += 1;
                        seg_offset = 0;
                    }
                }
                if written > 0 {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidData,
                        "vectored write reported more bytes than remaining slices",
                    ));
                }
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }

    Ok(())
}

fn write_response(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    keep_alive: Option<KeepAliveHeader>,
    cors_allow_origin: Option<&str>,
    response_encoding: Option<ResponseEncoding>,
    correlation: &RequestContext,
) -> std::io::Result<usize> {
    write_response_to(
        stream,
        resp,
        keep_alive,
        cors_allow_origin,
        response_encoding,
        correlation,
    )
}

fn write_response_to<W: Write>(
    stream: &mut W,
    resp: &HttpResponse,
    keep_alive: Option<KeepAliveHeader>,
    cors_allow_origin: Option<&str>,
    response_encoding: Option<ResponseEncoding>,
    correlation: &RequestContext,
) -> std::io::Result<usize> {
    let binary_segments = resp.binary_segments();
    let uncompressed_len = if resp.status == 204 {
        0
    } else {
        resp.content_length().ok_or_else(|| {
            std::io::Error::new(ErrorKind::InvalidInput, "response Content-Length overflow")
        })?
    };
    let compression_eligible = is_compression_eligible(resp, binary_segments, uncompressed_len);
    let (compressed_body, content_encoding_header): (Option<Vec<u8>>, &str) =
        if compression_eligible {
            match response_encoding {
                Some(enc) => match compress_response_body(&resp.body, enc) {
                    Ok(compressed) if compressed.len() < uncompressed_len => (
                        Some(compressed),
                        match enc {
                            ResponseEncoding::Gzip => "Content-Encoding: gzip\r\n",
                            ResponseEncoding::Deflate => "Content-Encoding: deflate\r\n",
                        },
                    ),
                    Ok(_) | Err(_) => (None, ""),
                },
                None => (None, ""),
            }
        } else {
            (None, "")
        };
    let correlation_headers = correlation.format_response_headers();
    let allow_header = resp
        .allow
        .map(|methods| format!("Allow: {methods}\r\n"))
        .unwrap_or_default();
    let retry_after_header = resp
        .retry_after_secs
        .map(|secs| format!("Retry-After: {secs}\r\n"))
        .unwrap_or_default();
    let infer_header = resp
        .inference_header_content_length()
        .map(|len| format!("Inference-Header-Content-Length: {len}\r\n"))
        .unwrap_or_default();
    let www_auth_header = resp
        .www_authenticate
        .map(|challenge| format!("WWW-Authenticate: {challenge}\r\n"))
        .unwrap_or_default();
    let vary_origin = matches!(cors_allow_origin, Some(origin) if origin != "*");
    let vary_header = match (vary_origin, compression_eligible) {
        (true, true) => "Vary: Origin, Accept-Encoding\r\n",
        (true, false) => "Vary: Origin\r\n",
        (false, true) => "Vary: Accept-Encoding\r\n",
        (false, false) => "",
    };
    let cors_headers = match cors_allow_origin {
        Some(origin) => {
            if resp.is_preflight {
                format!(
                    "Access-Control-Allow-Origin: {origin}\r\n\
                     Access-Control-Allow-Methods: {CORS_ALLOW_METHODS}\r\n\
                     Access-Control-Allow-Headers: {CORS_ALLOW_HEADERS}\r\n"
                )
            } else {
                format!(
                    "Access-Control-Allow-Origin: {origin}\r\n\
                     Access-Control-Expose-Headers: {CORS_EXPOSE_HEADERS}\r\n"
                )
            }
        }
        None => String::new(),
    };
    let (connection, keep_alive_header) = match keep_alive {
        Some(ka) => (
            "keep-alive",
            format!(
                "Keep-Alive: timeout={}, max={}\r\n",
                ka.timeout_secs, ka.max_requests
            ),
        ),
        None => ("close", String::new()),
    };
    let (head, response_bytes) = if resp.status == 204 {
        // RFC 9110 §8.6: MUST NOT send Content-Length in a 204 No Content response.
        (
            format!(
                "HTTP/1.1 {} {}\r\n{correlation_headers}{allow_header}{retry_after_header}\
                 {cors_headers}{vary_header}Connection: {connection}\r\n{keep_alive_header}\r\n",
                resp.status, resp.reason
            ),
            0usize,
        )
    } else {
        let content_length = compressed_body.as_ref().map_or(uncompressed_len, Vec::len);
        (
            format!(
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n{content_encoding_header}{infer_header}\
                 Content-Length: {content_length}\r\n{correlation_headers}{allow_header}\
                 {retry_after_header}{www_auth_header}{cors_headers}{vary_header}\
                 Connection: {connection}\r\n{keep_alive_header}\r\n",
                resp.status, resp.reason, resp.content_type
            ),
            content_length,
        )
    };
    if resp.status == 204 {
        write_all_vectored(stream, &[head.as_bytes()])?;
    } else if let Some(compressed) = compressed_body.as_deref() {
        write_all_vectored(stream, &[head.as_bytes(), compressed])?;
    } else if binary_segments.is_empty() {
        write_all_vectored(stream, &[head.as_bytes(), &resp.body])?;
    } else if binary_segments.len() <= MAX_IO_SLICES - 2 {
        let mut stack_segments: [&[u8]; MAX_IO_SLICES] = [&[]; MAX_IO_SLICES];
        stack_segments[0] = head.as_bytes();
        stack_segments[1] = &resp.body;
        for (idx, seg) in binary_segments.iter().enumerate() {
            stack_segments[2 + idx] = seg.as_slice();
        }
        write_all_vectored(stream, &stack_segments[..2 + binary_segments.len()])?;
    } else {
        let mut segments = Vec::with_capacity(2 + binary_segments.len());
        segments.push(head.as_bytes());
        segments.push(resp.body.as_slice());
        for seg in binary_segments {
            segments.push(seg.as_slice());
        }
        write_all_vectored(stream, &segments)?;
    }
    stream.flush()?;
    Ok(response_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TensorMetadata;
    use serde_json::json;

    fn handle_infer(body: &[u8], backend: &dyn InferenceBackend) -> HttpResponse {
        handle_infer_sync(body, None, backend, None, None, None, Duration::ZERO).0
    }

    struct AddBackend {
        metadata: ModelMetadataResponse,
    }

    impl AddBackend {
        fn new() -> Self {
            Self {
                metadata: ModelMetadataResponse {
                    name: "add_vec".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![
                        TensorMetadata {
                            name: "a".to_string(),
                            datatype: KSERVE_DATATYPE_FP32.to_string(),
                            shape: vec![4],
                        },
                        TensorMetadata {
                            name: "b".to_string(),
                            datatype: KSERVE_DATATYPE_FP32.to_string(),
                            shape: vec![4],
                        },
                    ],
                    outputs: vec![TensorMetadata {
                        name: "out".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![4],
                    }],
                },
            }
        }
    }

    impl InferenceBackend for AddBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            let xs = inputs[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c));
            let ys = inputs[1]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c));
            let out: Vec<u8> = xs
                .zip(ys)
                .flat_map(|(x, y)| (x + y).to_le_bytes())
                .collect();
            Ok(vec![out])
        }
    }

    fn send_raw_http_bytes(addr: SocketAddr, raw: &[u8]) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
        stream.write_all(raw).expect("write request");
        stream.flush().expect("flush request");
        let mut resp = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        loop {
            let n = stream.read(&mut tmp).expect("read response");
            if n == 0 {
                break;
            }
            resp.extend_from_slice(&tmp[..n]);
            if expected_total.is_none()
                && let Some(sep) = find_header_end(&resp)
                && let Ok(head) = std::str::from_utf8(&resp[..sep])
                && let Some(cl) = header_value(head, "Content-Length")
                && let Ok(len) = cl.parse::<usize>()
            {
                expected_total = Some(sep + 4 + len);
            }
            if let Some(total) = expected_total
                && resp.len() >= total
            {
                break;
            }
        }
        let pos = find_header_end(&resp).expect("response headers");
        let head = std::str::from_utf8(&resp[..pos]).expect("utf8 head");
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        (status, head.to_string(), resp[pos + 4..].to_vec())
    }

    fn send_raw_http_with_headers(addr: SocketAddr, raw: &[u8]) -> (u16, String, Value) {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream.write_all(raw).expect("write request");
        stream.flush().expect("flush request");
        let _ = stream.shutdown(Shutdown::Write);
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).expect("read response");
        let pos = find_header_end(&resp).expect("response headers");
        let head = std::str::from_utf8(&resp[..pos]).expect("utf8 head");
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        let body: Value = serde_json::from_slice(&resp[pos + 4..]).expect("json response body");
        (status, head.to_string(), body)
    }

    fn send_raw_http(addr: SocketAddr, raw: &[u8]) -> (u16, Value) {
        let (status, _head, body) = send_raw_http_with_headers(addr, raw);
        (status, body)
    }

    fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
        head.lines().skip(1).find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }

    #[test]
    fn test_http_server_routes_errors_chunked_and_shutdown() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 512,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);

        let handle = thread::spawn(move || server.serve(shutdown_thread));

        // Health probes
        let (st, body) = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert_eq!(body["status"], "ok");

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["live"], true);

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["ready"], true);

        // Metadata
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["name"], "add_vec");
        assert_eq!(body["inputs"].as_array().map(Vec::len), Some(2));

        // Unknown model -> 404
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/nope HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 404);
        assert!(body["error"].as_str().is_some());

        // Method not allowed -> 405
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 405);

        // Valid inference
        let payload = serde_json::to_string(&json!({
            "id": "t-1",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [5.0, 6.0, 7.0, 8.0]}
            ]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\nContent-Length: \
             {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["id"], "t-1");
        assert_eq!(body["outputs"][0]["data"], json!([6.0, 8.0, 10.0, 12.0]));

        // Chunked inference
        let chunked = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{payload}\r\n0\r\n\r\n",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, chunked.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["outputs"][0]["data"], json!([6.0, 8.0, 10.0, 12.0]));

        // Invalid JSON -> 400
        let (st, body) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 5\r\n\r\n{bad!",
        );
        assert_eq!(st, 400);
        assert!(body["error"].as_str().is_some());

        // Oversized body -> 413
        let (st, body) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 4096\r\n\r\n",
        );
        assert_eq!(st, 413);
        assert!(body["error"].as_str().is_some());

        // Simultaneous Content-Length + Transfer-Encoding -> 400
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert_eq!(st, 400);

        // Leading '+' in Content-Length -> 400
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: +5\r\n\r\nhello",
        );
        assert_eq!(st, 400);

        // Non-exact Transfer-Encoding -> 400
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Transfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
        );
        assert_eq!(st, 400);

        // Graceful shutdown
        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_format_bind_addr_ipv4_and_ipv6() {
        assert_eq!(format_bind_addr("127.0.0.1", 8080), "127.0.0.1:8080");
        assert_eq!(format_bind_addr("::1", 8080), "[::1]:8080");
        assert_eq!(format_bind_addr("[::1]", 8080), "[::1]:8080");
    }

    #[test]
    fn test_header_boundary_preserves_body_and_chunked_wire_cap() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 2048,
            max_header_bytes: 1024,
            max_queue_size: 4,
            read_timeout: Duration::from_secs(2),
            write_timeout: Duration::from_secs(2),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Craft headers just under max_header_bytes so the body arrives in the same read packet.
        let payload = concat!(
            r#"{"inputs":[{"name":"a","shape":[4],"datatype":"FP32","data":[1,2,3,4]},"#,
            r#"{"name":"b","shape":[4],"datatype":"FP32","data":[10,20,30,40]}]}"#,
        );
        let base_head = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n",
            payload.len()
        );
        let pad_len = 1024usize.saturating_sub(base_head.len() + "X-Pad: \r\n\r\n".len());
        let raw_req = format!("{base_head}X-Pad: {}\r\n\r\n{payload}", "p".repeat(pad_len));
        let (st, body) = send_raw_http(addr, raw_req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));

        // Chunked framing amplification exceeding max_wire_bytes -> 413.
        let mut amp_stream = TcpStream::connect(addr).expect("connect for chunked amp");
        let _ = amp_stream.set_read_timeout(Some(Duration::from_secs(2)));
        amp_stream
            .write_all(
                b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                  Transfer-Encoding: chunked\r\n\r\n",
            )
            .expect("write amp headers");
        let ext = "e".repeat(512);
        let one_chunk = format!("1;{ext}\r\nx\r\n");
        for _ in 0..140 {
            if amp_stream.write_all(one_chunk.as_bytes()).is_err() {
                break;
            }
        }
        let _ = amp_stream.write_all(b"0\r\n\r\n");
        let _ = amp_stream.flush();
        let mut amp_resp = Vec::new();
        match amp_stream.read_to_end(&mut amp_resp) {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::ConnectionReset && !amp_resp.is_empty() => {}
            Err(e) => panic!("read amp response: {e}"),
        }
        let amp_head = String::from_utf8_lossy(&amp_resp);
        assert!(
            amp_head.starts_with("HTTP/1.1 413 "),
            "expected 413 for chunked amplification, got: {amp_head}"
        );

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_kserve_v2_server_metadata_versioned_routes_allow_and_411() {
        let mut backend = AddBackend::new();
        backend.metadata.versions = vec!["1".to_string(), "2".to_string()];

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(backend)).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // GET /v2 server metadata
        let (st, head, body) =
            send_raw_http_with_headers(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert!(header_value(&head, "Allow").is_none());
        assert_eq!(
            body,
            json!({
                "name": "castforge",
                "version": env!("CARGO_PKG_VERSION"),
                "extensions": [
                    KSERVE_EXT_BINARY_DATA,
                    KSERVE_EXT_MODEL_CONFIGURATION,
                    KSERVE_EXT_STATISTICS
                ]
            })
        );

        // Versioned model metadata
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["name"], "add_vec");
        assert_eq!(body["versions"], json!(["1", "2"]));

        // Versioned model readiness
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/1/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["ready"], true);

        // Versioned inference echoes requested version ("2")
        let payload = serde_json::to_string(&json!({
            "id": "ver-2",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        }))
        .expect("serialize");
        let req_v2 = format!(
            "POST /v2/models/add_vec/versions/2/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req_v2.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["model_name"], "add_vec");
        assert_eq!(body["model_version"], "2");
        assert_eq!(body["id"], "ver-2");
        assert_eq!(body["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));

        // Unversioned inference preserves default first version ("1")
        let req_unversioned = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req_unversioned.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["model_version"], "1");

        // Unknown version -> 404 naming the missing version
        for path in [
            "/v2/models/add_vec/versions/999",
            "/v2/models/add_vec/versions/999/ready",
        ] {
            let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, body) = send_raw_http(addr, req.as_bytes());
            assert_eq!(st, 404, "expected 404 for {path}");
            let msg = body["error"].as_str().expect("error string");
            assert!(
                msg.contains("999") && msg.contains("version"),
                "expected version-specific 404 for {path}, got: {msg}"
            );
        }
        let req_bad_ver_infer = format!(
            "POST /v2/models/add_vec/versions/999/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req_bad_ver_infer.as_bytes());
        assert_eq!(st, 404);
        let msg = body["error"].as_str().expect("error string");
        assert!(msg.contains("999") && msg.contains("version"));

        // Unknown model on versioned route -> 404 naming the missing model
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/unknown/versions/1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 404);
        let msg = body["error"].as_str().expect("error string");
        assert!(msg.contains("unknown") && msg.contains("model"));

        // Malformed model routes -> 404
        for bad_path in [
            "/v2/models/",
            "/v2/models/add_vec/versions/",
            "/v2/models/add_vec/versions/1/extra",
        ] {
            let req = format!("GET {bad_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, _) = send_raw_http(addr, req.as_bytes());
            assert_eq!(st, 404, "expected 404 for malformed path {bad_path}");
        }

        // 405 Method Not Allowed with Allow: GET on GET-only routes
        for get_path in [
            "/health",
            "/v2",
            "/v2/health/live",
            "/v2/health/ready",
            "/v2/models/add_vec",
            "/v2/models/add_vec/ready",
            "/v2/models/add_vec/versions/1",
            "/v2/models/add_vec/versions/1/ready",
        ] {
            let req =
                format!("POST {get_path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
            let (st, head, body) = send_raw_http_with_headers(addr, req.as_bytes());
            assert_eq!(st, 405, "expected 405 for POST {get_path}");
            assert_eq!(
                header_value(&head, "Allow"),
                Some("GET"),
                "expected Allow: GET on {get_path}, got headers:\n{head}"
            );
            assert!(body["error"].as_str().is_some());
        }

        // 405 Method Not Allowed with Allow: POST on POST-only routes
        for post_path in [
            "/v2/models/add_vec/infer",
            "/v2/models/add_vec/versions/1/infer",
        ] {
            let req = format!("GET {post_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, head, body) = send_raw_http_with_headers(addr, req.as_bytes());
            assert_eq!(st, 405, "expected 405 for GET {post_path}");
            assert_eq!(
                header_value(&head, "Allow"),
                Some("POST"),
                "expected Allow: POST on {post_path}, got headers:\n{head}"
            );
            assert!(body["error"].as_str().is_some());
        }

        // Frameless POST (no Content-Length or Transfer-Encoding) -> 411 Length Required
        for post_path in [
            "/v2/models/add_vec/infer",
            "/v2/models/add_vec/versions/1/infer",
        ] {
            let req = format!("POST {post_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, body) = send_raw_http(addr, req.as_bytes());
            assert_eq!(st, 411, "expected 411 for frameless POST {post_path}");
            assert!(
                body["error"].as_str().is_some(),
                "expected JSON error field for 411 on {post_path}"
            );
        }

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    struct MultiTypedBackend {
        metadata: ModelMetadataResponse,
        emit_nan: AtomicBool,
    }

    impl MultiTypedBackend {
        fn new() -> Self {
            Self {
                metadata: ModelMetadataResponse {
                    name: "i32_and_f64".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: "INT32".to_string(),
                        shape: vec![2],
                    }],
                    outputs: vec![
                        TensorMetadata {
                            name: "doubled".to_string(),
                            datatype: "INT32".to_string(),
                            shape: vec![2],
                        },
                        TensorMetadata {
                            name: "scaled".to_string(),
                            datatype: "FP64".to_string(),
                            shape: vec![2],
                        },
                    ],
                },
                emit_nan: AtomicBool::new(false),
            }
        }
    }

    impl InferenceBackend for MultiTypedBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            let xs: Vec<i32> = inputs[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            let doubled: Vec<u8> = xs.iter().flat_map(|&v| (v * 2).to_le_bytes()).collect();
            let scaled: Vec<u8> = if self.emit_nan.load(Ordering::Acquire) {
                vec![f64::NAN, 1.0]
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect()
            } else {
                xs.iter()
                    .flat_map(|&v| (f64::from(v) * 0.5).to_le_bytes())
                    .collect()
            };
            Ok(vec![doubled, scaled])
        }
    }

    #[test]
    fn test_http_server_multi_output_typed_and_non_finite_rejection() {
        let backend = Arc::new(MultiTypedBackend::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(shutdown_thread));

        // Metadata reports INT32 and FP64
        let (st, meta) = send_raw_http(
            addr,
            b"GET /v2/models/i32_and_f64 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(meta["inputs"][0]["datatype"], "INT32");
        assert_eq!(meta["outputs"][0]["datatype"], "INT32");
        assert_eq!(meta["outputs"][1]["datatype"], "FP64");

        // All outputs returned by default
        let payload = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3, -4]}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["outputs"].as_array().map(Vec::len), Some(2));
        assert_eq!(body["outputs"][0]["datatype"], "INT32");
        assert_eq!(body["outputs"][0]["data"], json!([6, -8]));
        assert_eq!(body["outputs"][1]["datatype"], "FP64");
        assert_eq!(body["outputs"][1]["data"], json!([1.5, -2.0]));

        // Filter to a single requested output
        let filtered_payload = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [5, 6]}],
            "outputs": [{"name": "scaled"}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{filtered_payload}",
            filtered_payload.len()
        );
        let (st, body) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["outputs"].as_array().map(Vec::len), Some(1));
        assert_eq!(body["outputs"][0]["name"], "scaled");
        assert_eq!(body["outputs"][0]["data"], json!([2.5, 3.0]));

        // Duplicate requested output -> 400 Bad Request
        let dup_payload = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [5, 6]}],
            "outputs": [{"name": "scaled"}, {"name": "scaled"}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{dup_payload}",
            dup_payload.len()
        );
        let (st, body) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 400);
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("duplicate output"))
        );

        // Out-of-range INT32 input -> 400
        let bad_payload = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3000000000i64, 1]}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{bad_payload}",
            bad_payload.len()
        );
        let (st, _) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 400);

        // Non-finite output -> 500
        backend.emit_nan.store(true, Ordering::Release);
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (st, body) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 500);
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("non-finite"))
        );

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    fn read_one_http_response(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (u16, String, Value) {
        let mut scratch = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_header_end(buf) {
                break pos;
            }
            let n = stream.read(&mut scratch).expect("read response headers");
            assert!(n > 0, "unexpected EOF waiting for response headers");
            buf.extend_from_slice(&scratch[..n]);
        };
        let head = std::str::from_utf8(&buf[..header_end])
            .expect("utf8 headers")
            .to_string();
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        let content_length: usize = header_value(&head, "Content-Length")
            .expect("Content-Length header")
            .parse()
            .expect("numeric Content-Length");
        let total_needed = header_end + 4 + content_length;
        while buf.len() < total_needed {
            let n = stream.read(&mut scratch).expect("read response body");
            assert!(n > 0, "unexpected EOF waiting for response body");
            buf.extend_from_slice(&scratch[..n]);
        }
        let body: Value =
            serde_json::from_slice(&buf[header_end + 4..total_needed]).expect("json body");
        buf.drain(..total_needed);
        (status, head, body)
    }

    #[test]
    fn test_http_keep_alive_reuse_close_http10_and_idle_timeout() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            read_timeout: Duration::from_millis(150),
            write_timeout: Duration::from_secs(2),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Multiple sequential HTTP/1.1 requests over one TCP socket, then Connection: close.
        let mut stream = TcpStream::connect(addr).expect("connect keep-alive");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        let mut rx_buf = Vec::new();

        stream
            .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write req 1");
        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["live"], true);
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        let payload = serde_json::to_string(&json!({
            "id": "ka-2",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [2.0, 3.0, 4.0, 5.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(infer_req.as_bytes()).expect("write req 2");
        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["id"], "ka-2");
        assert_eq!(body["outputs"][0]["data"], json!([3.0, 5.0, 7.0, 9.0]));
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        // Pipelined pair on the same socket, with the second requesting Connection: close.
        stream
            .write_all(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n\
                  GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .expect("write pipelined reqs");
        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["status"], "ok");
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["ready"], true);
        assert_eq!(header_value(&head, "Connection"), Some("close"));

        let mut eof_probe = [0u8; 16];
        let n = stream.read(&mut eof_probe).expect("read EOF after close");
        assert_eq!(n, 0, "expected clean EOF after Connection: close");

        // 2. HTTP/1.0 defaults to Connection: close.
        let mut s10 = TcpStream::connect(addr).expect("connect http/1.0");
        s10.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        s10.write_all(b"GET /v2/health/live HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .expect("write http/1.0");
        let mut buf10 = Vec::new();
        let (st, head, body) = read_one_http_response(&mut s10, &mut buf10);
        assert_eq!(st, 200);
        assert_eq!(body["live"], true);
        assert_eq!(header_value(&head, "Connection"), Some("close"));
        assert_eq!(s10.read(&mut eof_probe).expect("eof http/1.0"), 0);

        // 3. HTTP/1.0 with explicit Connection: keep-alive stays open.
        let mut s10_ka = TcpStream::connect(addr).expect("connect http/1.0 keep-alive");
        s10_ka
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        s10_ka
            .write_all(
                b"GET /v2/health/live HTTP/1.0\r\nHost: localhost\r\n\
                  Connection: keep-alive\r\n\r\n",
            )
            .expect("write http/1.0 ka");
        let mut buf10_ka = Vec::new();
        let (st, head, _) = read_one_http_response(&mut s10_ka, &mut buf10_ka);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
        s10_ka
            .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .expect("write second http/1.0");
        let (st, head, body) = read_one_http_response(&mut s10_ka, &mut buf10_ka);
        assert_eq!(st, 200);
        assert_eq!(body["status"], "ok");
        assert_eq!(header_value(&head, "Connection"), Some("close"));

        // 4. Idle keep-alive timeout closes silently without sending 408.
        let mut idle_stream = TcpStream::connect(addr).expect("connect idle");
        idle_stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        idle_stream
            .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write idle req");
        let mut idle_buf = Vec::new();
        let (st, _, _) = read_one_http_response(&mut idle_stream, &mut idle_buf);
        assert_eq!(st, 200);
        let n = idle_stream
            .read(&mut eof_probe)
            .expect("read clean EOF on idle timeout");
        assert_eq!(
            n, 0,
            "expected clean EOF on keep-alive idle timeout without 408 body"
        );

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    struct BlockingInferBackend {
        metadata: ModelMetadataResponse,
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
    }

    impl InferenceBackend for BlockingInferBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.entered.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            let xs = inputs[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c));
            let ys = inputs[1]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c));
            let out: Vec<u8> = xs
                .zip(ys)
                .flat_map(|(x, y)| (x + y).to_le_bytes())
                .collect();
            Ok(vec![out])
        }
    }

    #[test]
    fn test_overload_returns_503_without_stalling_accept_loop() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let backend = BlockingInferBackend {
            metadata: AddBackend::new().metadata,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            max_queue_size: 1,
            read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(5),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(backend)).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let server_handle = thread::spawn(move || server.serve(stop));

        let payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 1.0, 1.0, 1.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );

        // Occupy the single worker thread.
        let req1_bytes = infer_req.into_bytes();
        let h1 = thread::spawn(move || send_raw_http(addr, &req1_bytes));
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            entered.load(Ordering::Acquire),
            "first request should enter worker"
        );

        // Fill the single queue slot (`max_queue_size = 1`).
        let h2 = thread::spawn(move || {
            send_raw_http(
                addr,
                b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
        });
        thread::sleep(Duration::from_millis(20));

        // Additional connections exceed queue capacity and must receive 503 via offload helper.
        let (st, head, body) = send_raw_http_with_headers(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 503);
        assert_eq!(header_value(&head, "Connection"), Some("close"));
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("overloaded"))
        );

        // Release worker; both active and queued requests must succeed.
        release.store(true, Ordering::Release);
        let (st1, body1) = h1.join().expect("join req1");
        assert_eq!(st1, 200);
        assert_eq!(body1["outputs"][0]["data"], json!([2.0, 3.0, 4.0, 5.0]));

        let (st2, body2) = h2.join().expect("join req2");
        assert_eq!(st2, 200);
        assert_eq!(body2["live"], true);

        shutdown.store(true, Ordering::Release);
        server_handle
            .join()
            .expect("join server")
            .expect("clean server exit");
    }

    #[test]
    fn test_multi_chunk_body_cursor_compaction_and_keep_alive_followup() {
        // Directly verify ConnBuf cursor advancement and threshold compaction.
        let mut cb = ConnBuf::new();
        cb.extend_from_slice(&vec![b'a'; COMPACT_THRESHOLD_BYTES + 1024]);
        cb.consume(COMPACT_THRESHOLD_BYTES);
        assert_eq!(cb.cursor, 0, "expected compaction after threshold");
        assert_eq!(cb.unread_len(), 1024);
        cb.consume(1024);
        assert!(cb.is_empty());
        assert_eq!(cb.cursor, 0);

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 256 * 1024,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Build a large JSON payload padded with whitespace (> COMPACT_THRESHOLD_BYTES) split
        // across many small chunks so cursor compaction is exercised end-to-end.
        let core_payload = serde_json::to_string(&json!({
            "id": "multi-chunk",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("serialize");
        let padded_payload = format!(
            "{}{core_payload}",
            " ".repeat(COMPACT_THRESHOLD_BYTES + 4096)
        );
        let mut raw = Vec::new();
        raw.extend_from_slice(
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Transfer-Encoding: chunked\r\n\r\n",
        );
        for piece in padded_payload.as_bytes().chunks(512) {
            raw.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
            raw.extend_from_slice(piece);
            raw.extend_from_slice(b"\r\n");
        }
        raw.extend_from_slice(b"0\r\n\r\n");

        let mut stream = TcpStream::connect(addr).expect("connect chunked");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream.write_all(&raw).expect("write multi-chunk request");

        let mut rx_buf = Vec::new();
        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["id"], "multi-chunk");
        assert_eq!(body["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        // Follow up on the same keep-alive socket after chunked body.
        stream
            .write_all(
                b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .expect("write followup");
        let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(body["live"], true);
        assert_eq!(header_value(&head, "Connection"), Some("close"));

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server")
            .expect("clean server exit");
    }

    #[test]
    fn test_blocking_accept_wakes_immediately_on_idle_shutdown() {
        assert_eq!(
            wake_addr_for(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 8080))),
            SocketAddr::from((Ipv4Addr::LOCALHOST, 8080))
        );
        assert_eq!(
            wake_addr_for(SocketAddr::from((Ipv6Addr::UNSPECIFIED, 8080))),
            SocketAddr::from((Ipv6Addr::LOCALHOST, 8080))
        );
        assert_eq!(
            wake_addr_for(SocketAddr::from((Ipv4Addr::LOCALHOST, 9000))),
            SocketAddr::from((Ipv4Addr::LOCALHOST, 9000))
        );

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Let the accept thread enter blocking accept with zero client traffic.
        thread::sleep(Duration::from_millis(30));
        let start = Instant::now();
        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join idle server")
            .expect("clean idle exit");
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "idle blocking accept should wake promptly on shutdown, took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_handle_infer_filters_outputs_before_decoding_and_skips_unselected() {
        use std::sync::atomic::AtomicUsize;

        struct CountingMultiBackend {
            inner: MultiTypedBackend,
            infer_calls: AtomicUsize,
        }

        impl InferenceBackend for CountingMultiBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                self.inner.metadata()
            }

            fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
                self.infer_calls.fetch_add(1, Ordering::AcqRel);
                self.inner.infer(inputs)
            }
        }

        let backend = CountingMultiBackend {
            inner: MultiTypedBackend::new(),
            infer_calls: AtomicUsize::new(0),
        };
        // Make output 1 ("scaled") emit NaN so any attempt to decode/serialize it fails with 500.
        backend.inner.emit_nan.store(true, Ordering::Release);

        // Unknown output rejected with 400 before running inference or decoding outputs.
        let unknown_req = serde_json::to_vec(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3, -4]}],
            "outputs": [{"name": "does_not_exist"}]
        }))
        .expect("serialize");
        let resp = handle_infer(&unknown_req, &backend);
        assert_eq!(resp.status, 400);
        assert_eq!(backend.infer_calls.load(Ordering::Acquire), 0);
        let body: Value = serde_json::from_slice(&resp.body).expect("json error");
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("unknown output"))
        );

        // Duplicate output rejected with 400 before running inference or decoding outputs.
        let dup_req = serde_json::to_vec(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3, -4]}],
            "outputs": [{"name": "doubled"}, {"name": "doubled"}]
        }))
        .expect("serialize");
        let resp = handle_infer(&dup_req, &backend);
        assert_eq!(resp.status, 400);
        assert_eq!(backend.infer_calls.load(Ordering::Acquire), 0);
        let body: Value = serde_json::from_slice(&resp.body).expect("json error");
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("duplicate output"))
        );

        // Requesting only "doubled" skips decoding/serializing the NaN "scaled" output -> 200 OK.
        let filtered_req = serde_json::to_vec(&json!({
            "id": "skip-unselected",
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [[3], [-4]]}],
            "outputs": [{"name": "doubled"}]
        }))
        .expect("serialize");
        let resp = handle_infer(&filtered_req, &backend);
        assert_eq!(resp.status, 200);
        assert_eq!(backend.infer_calls.load(Ordering::Acquire), 1);
        let body: Value = serde_json::from_slice(&resp.body).expect("json ok");
        assert_eq!(body["id"], "skip-unselected");
        assert_eq!(body["outputs"].as_array().map(Vec::len), Some(1));
        assert_eq!(body["outputs"][0]["name"], "doubled");
        assert_eq!(body["outputs"][0]["data"], json!([6, -8]));

        // Requesting "scaled" (which has NaN) returns HTTP 500 with complete JSON error body.
        let nan_req = serde_json::to_vec(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3, -4]}],
            "outputs": [{"name": "scaled"}]
        }))
        .expect("serialize");
        let resp = handle_infer(&nan_req, &backend);
        assert_eq!(resp.status, 500);
        let body: Value = serde_json::from_slice(&resp.body).expect("valid json error");
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("non-finite"))
        );
    }

    #[test]
    fn test_http_server_binary_data_all_binary_mixed_chunked_and_limits() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 512,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // 1. All-binary FP32 request + binary_data_output: true
        let json_hdr = serde_json::to_vec(&json!({
            "id": "bin-1",
            "parameters": {"binary_data_output": true},
            "inputs": [
                {
                    "name": "a",
                    "shape": [4],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                },
                {
                    "name": "b",
                    "shape": [4],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                }
            ]
        }))
        .expect("serialize header");
        let total_len = json_hdr.len() + a_bytes.len() + b_bytes.len();
        let mut raw_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/octet-stream\r\n\
             Inference-Header-Content-Length: {}\r\n\
             Content-Length: {total_len}\r\n\r\n",
            json_hdr.len()
        )
        .into_bytes();
        raw_req.extend_from_slice(&json_hdr);
        raw_req.extend_from_slice(&a_bytes);
        raw_req.extend_from_slice(&b_bytes);

        let (st, head, raw_body) = send_raw_http_bytes(addr, &raw_req);
        assert_eq!(st, 200);
        assert_eq!(
            header_value(&head, "Content-Type"),
            Some("application/octet-stream")
        );
        let resp_hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
            .expect("response Inference-Header-Content-Length")
            .parse()
            .expect("numeric header len");
        let resp_content_len: usize = header_value(&head, "Content-Length")
            .expect("response Content-Length")
            .parse()
            .expect("numeric content len");
        assert_eq!(resp_content_len, raw_body.len());
        assert_eq!(raw_body.len(), resp_hdr_len + 16);

        let resp_meta: Value =
            serde_json::from_slice(&raw_body[..resp_hdr_len]).expect("parse response json header");
        assert_eq!(resp_meta["id"], "bin-1");
        assert!(resp_meta["outputs"][0].get("data").is_none());
        assert_eq!(
            resp_meta["outputs"][0]["parameters"]["binary_data_size"],
            16
        );
        let out_f32: Vec<f32> = raw_body[resp_hdr_len..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(out_f32, vec![6.0, 8.0, 10.0, 12.0]);

        // 2. Mixed JSON + binary inputs with case-insensitive & identical duplicate header,
        //    returning JSON output (no Inference-Header-Content-Length on response).
        let mixed_hdr = serde_json::to_vec(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {
                    "name": "b",
                    "shape": [4],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                }
            ]
        }))
        .expect("serialize mixed header");
        let mut mixed_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             inference-header-content-length: {}\r\n\
             Inference-Header-Content-Length: {}\r\n\
             Content-Length: {}\r\n\r\n",
            mixed_hdr.len(),
            mixed_hdr.len(),
            mixed_hdr.len() + b_bytes.len()
        )
        .into_bytes();
        mixed_req.extend_from_slice(&mixed_hdr);
        mixed_req.extend_from_slice(&b_bytes);
        let (st, head, body) = send_raw_http_with_headers(addr, &mixed_req);
        assert_eq!(st, 200);
        assert_eq!(
            header_value(&head, "Content-Type"),
            Some("application/json")
        );
        assert!(header_value(&head, "Inference-Header-Content-Length").is_none());
        assert_eq!(body["outputs"][0]["data"], json!([6.0, 8.0, 10.0, 12.0]));

        // 3. Chunked binary request (JSON header in chunk 1, binary inputs in chunks 2 & 3)
        let mut chunked_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Transfer-Encoding: chunked\r\n\
             Inference-Header-Content-Length: {}\r\n\r\n",
            json_hdr.len()
        )
        .into_bytes();
        for part in [&json_hdr[..], &a_bytes[..], &b_bytes[..]] {
            chunked_req.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            chunked_req.extend_from_slice(part);
            chunked_req.extend_from_slice(b"\r\n");
        }
        chunked_req.extend_from_slice(b"0\r\n\r\n");
        let (st, head, raw_body) = send_raw_http_bytes(addr, &chunked_req);
        assert_eq!(st, 200);
        let resp_hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
            .expect("chunked binary response header len")
            .parse()
            .expect("parse");
        let out_f32: Vec<f32> = raw_body[resp_hdr_len..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(out_f32, vec![6.0, 8.0, 10.0, 12.0]);

        // 4. Combined JSON header + binary payload exceeding max_body_bytes (512) -> 413
        let oversized_fixed = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Inference-Header-Content-Length: {}\r\n\
             Content-Length: 600\r\n\r\n",
            json_hdr.len()
        );
        let (st, _) = send_raw_http(addr, oversized_fixed.as_bytes());
        assert_eq!(st, 413);

        let big_pad = vec![0u8; 400];
        let mut oversized_chunked = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Transfer-Encoding: chunked\r\n\
             Inference-Header-Content-Length: {}\r\n\r\n",
            json_hdr.len()
        )
        .into_bytes();
        oversized_chunked.extend_from_slice(format!("{:x}\r\n", json_hdr.len()).as_bytes());
        oversized_chunked.extend_from_slice(&json_hdr);
        oversized_chunked.extend_from_slice(b"\r\n");
        oversized_chunked.extend_from_slice(format!("{:x}\r\n", big_pad.len()).as_bytes());
        oversized_chunked.extend_from_slice(&big_pad);
        oversized_chunked.extend_from_slice(b"\r\n0\r\n\r\n");
        let (st, _) = send_raw_http(addr, &oversized_chunked);
        assert_eq!(st, 413);

        // Chunked request with Inference-Header-Content-Length > max_body_bytes and
        // Expect: 100-continue must return 413 immediately without sending 100 Continue.
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(2))).ok();
        s.write_all(
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Transfer-Encoding: chunked\r\n\
              Expect: 100-continue\r\n\
              Inference-Header-Content-Length: 9999\r\n\r\n",
        )
        .expect("write");
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).expect("read");
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            !resp_str.contains("100 Continue"),
            "must not send 100 Continue when Inference-Header-Content-Length exceeds limit"
        );
        assert!(resp_str.starts_with("HTTP/1.1 413 "), "got: {resp_str}");

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_http_server_binary_data_per_output_flags_and_invalid_framing() {
        let backend = Arc::new(MultiTypedBackend::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, backend).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Per-output `binary_data: true` on `scaled` only -> mixed JSON + binary outputs
        let mixed_out_req = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [3, -4]}],
            "outputs": [
                {"name": "doubled"},
                {"name": "scaled", "parameters": {"binary_data": true}}
            ]
        }))
        .expect("serialize");
        let raw_req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{mixed_out_req}",
            mixed_out_req.len()
        );
        let (st, head, raw_body) = send_raw_http_bytes(addr, raw_req.as_bytes());
        assert_eq!(st, 200);
        let hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
            .expect("header len")
            .parse()
            .expect("parse");
        let meta: Value = serde_json::from_slice(&raw_body[..hdr_len]).expect("json header");
        assert_eq!(meta["outputs"][0]["name"], "doubled");
        assert_eq!(meta["outputs"][0]["data"], json!([6, -8]));
        assert!(meta["outputs"][0].get("parameters").is_none());
        assert_eq!(meta["outputs"][1]["name"], "scaled");
        assert!(meta["outputs"][1].get("data").is_none());
        assert_eq!(meta["outputs"][1]["parameters"]["binary_data_size"], 16);
        let scaled_vals: Vec<f64> = raw_body[hdr_len..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert_eq!(scaled_vals, vec![1.5, -2.0]);

        // 2. Request-level `binary_data_output: true` overridden by per-output `binary_data: false`
        let override_req = serde_json::to_string(&json!({
            "parameters": {"binary_data_output": true},
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [5, 6]}],
            "outputs": [
                {"name": "doubled", "parameters": {"binary_data": false}},
                {"name": "scaled"}
            ]
        }))
        .expect("serialize");
        let raw_req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{override_req}",
            override_req.len()
        );
        let (st, head, raw_body) = send_raw_http_bytes(addr, raw_req.as_bytes());
        assert_eq!(st, 200);
        let hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
            .expect("header len")
            .parse()
            .expect("parse");
        let meta: Value = serde_json::from_slice(&raw_body[..hdr_len]).expect("json header");
        assert_eq!(meta["outputs"][0]["data"], json!([10, 12]));
        assert!(meta["outputs"][1].get("data").is_none());
        assert_eq!(raw_body.len() - hdr_len, 16);

        // 3. Invalid framing edge cases -> 400 Bad Request
        let bad_requests: &[&[u8]] = &[
            // Malformed Inference-Header-Content-Length values
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: -1\r\nContent-Length: 2\r\n\r\n{}",
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: +2\r\nContent-Length: 2\r\n\r\n{}",
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: abc\r\nContent-Length: 2\r\n\r\n{}",
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: \r\nContent-Length: 2\r\n\r\n{}",
            // Conflicting duplicate Inference-Header-Content-Length headers
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: 2\r\n\
              Inference-Header-Content-Length: 4\r\nContent-Length: 4\r\n\r\n{}xx",
            // Out-of-bounds Inference-Header-Content-Length > Content-Length
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Inference-Header-Content-Length: 10\r\nContent-Length: 2\r\n\r\n{}",
            // Out-of-bounds Inference-Header-Content-Length > chunked body length
            b"POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
              Transfer-Encoding: chunked\r\n\
              Inference-Header-Content-Length: 10\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        ];
        for raw in bad_requests {
            let (st, body) = send_raw_http(addr, raw);
            assert_eq!(st, 400, "expected 400 for malformed framing, got {body}");
            assert!(body["error"].as_str().is_some());
        }

        // Non-boolean binary_data_output -> 400
        let bad_flag = serde_json::to_string(&json!({
            "parameters": {"binary_data_output": "true"},
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [1, 2]}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{bad_flag}",
            bad_flag.len()
        );
        let (st, _) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 400);

        // Non-boolean per-output binary_data -> 400
        let bad_out_flag = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [1, 2]}],
            "outputs": [{"name": "scaled", "parameters": {"binary_data": 1}}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{bad_out_flag}",
            bad_out_flag.len()
        );
        let (st, _) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 400);

        // Inference-Header-Content-Length < body length with no binary inputs -> 400
        let json_body = serde_json::to_string(&json!({
            "inputs": [{"name": "x", "shape": [2], "datatype": "INT32", "data": [1, 2]}]
        }))
        .expect("serialize");
        let req = format!(
            "POST /v2/models/i32_and_f64/infer HTTP/1.1\r\nHost: localhost\r\n\
             Inference-Header-Content-Length: {}\r\n\
             Content-Length: {}\r\n\r\n{json_body}XXXX",
            json_body.len(),
            json_body.len() + 4
        );
        let (st, _) = send_raw_http(addr, req.as_bytes());
        assert_eq!(st, 400);

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_http_server_api_key_authentication() {
        // Fail-closed: disabled verifier must be rejected by HttpServerConfig::validate().
        let disabled = Arc::new(ApiKeyVerifier::new(Vec::<String>::new()).expect("empty verifier"));
        assert!(!disabled.enabled());
        let bad_cfg = HttpServerConfig {
            api_key_verifier: Some(disabled),
            ..HttpServerConfig::default()
        };
        assert!(bad_cfg.validate().is_err());

        let verifier =
            Arc::new(ApiKeyVerifier::new(["sk-primary-key", "sk-rotated-key"]).expect("verifier"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Unauthenticated Expect: 100-continue on /v2/models/* must return 401 without 100.
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(2))).ok();
        s.write_all(
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Expect: 100-continue\r\nContent-Length: 100\r\n\r\n",
        )
        .expect("write");
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).expect("read");
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            !resp_str.contains("100 Continue"),
            "must not send 100 Continue before verifying API key"
        );
        assert!(resp_str.starts_with("HTTP/1.1 401 "), "got: {resp_str}");

        // Health probes and /v2 remain reachable without authentication
        for probe in ["/health", "/v2", "/v2/health/live", "/v2/health/ready"] {
            let req = format!("GET {probe} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, _) = send_raw_http(addr, req.as_bytes());
            assert_eq!(
                st, 200,
                "probe {probe} should remain reachable without auth"
            );
        }

        let infer_payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [5.0, 6.0, 7.0, 8.0]}
            ]
        }))
        .expect("serialize infer payload");

        // Missing token on protected model routes -> 401 with WWW-Authenticate: Bearer
        for path in [
            "/v2/models/add_vec",
            "/v2/models/add_vec/ready",
            "/v2/models/add_vec/versions/1",
            "/v2/models/add_vec/versions/1/ready",
            "/v2/models/nonexistent",
        ] {
            let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, head, body) = send_raw_http_with_headers(addr, req.as_bytes());
            assert_eq!(st, 401, "expected 401 for unauthenticated GET {path}");
            assert_eq!(header_value(&head, "WWW-Authenticate"), Some("Bearer"));
            assert!(body["error"].as_str().is_some());
        }

        let unauth_infer = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{infer_payload}",
            infer_payload.len()
        );
        let (st, head, _) = send_raw_http_with_headers(addr, unauth_infer.as_bytes());
        assert_eq!(st, 401);
        assert_eq!(header_value(&head, "WWW-Authenticate"), Some("Bearer"));

        // Invalid token -> 401 without echoing token in body
        let bad_secret = "sk-wrong-secret-token";
        let bad_req = format!(
            "GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
             Authorization: Bearer {bad_secret}\r\n\r\n"
        );
        let (st, head, body) = send_raw_http_with_headers(addr, bad_req.as_bytes());
        assert_eq!(st, 401);
        assert_eq!(header_value(&head, "WWW-Authenticate"), Some("Bearer"));
        assert!(
            !body.to_string().contains(bad_secret),
            "401 body must never echo raw token"
        );

        // Duplicate, conflicting, and malformed auth headers -> 401
        let bad_header_cases = [
            "Authorization: Bearer sk-primary-key\r\nAuthorization: Bearer sk-primary-key\r\n",
            "X-API-Key: sk-primary-key\r\nX-API-Key: sk-primary-key\r\n",
            "Authorization: Bearer sk-primary-key\r\nX-API-Key: sk-primary-key\r\n",
            "Authorization: Basic dXNlcjpwYXNz\r\n",
            "Authorization: Bearer\r\n",
            "X-API-Key:   \r\n",
        ];
        for headers in bad_header_cases {
            let req =
                format!("GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n{headers}\r\n");
            let (st, head, _) = send_raw_http_with_headers(addr, req.as_bytes());
            assert_eq!(
                st, 401,
                "expected 401 for malformed/conflicting headers: {headers}"
            );
            assert_eq!(header_value(&head, "WWW-Authenticate"), Some("Bearer"));
        }

        // Valid Authorization: Bearer (including case-insensitive scheme and rotated key) -> 200
        for hdr in [
            "Authorization: Bearer sk-primary-key",
            "Authorization: bearer sk-rotated-key",
            "X-API-Key: sk-primary-key",
            "x-api-key: sk-rotated-key",
        ] {
            let meta_req =
                format!("GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n{hdr}\r\n\r\n");
            let (st, body) = send_raw_http(addr, meta_req.as_bytes());
            assert_eq!(st, 200, "expected 200 for metadata with `{hdr}`");
            assert_eq!(body["name"], "add_vec");

            let infer_req = format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n{hdr}\r\n\
                 Content-Length: {}\r\n\r\n{infer_payload}",
                infer_payload.len()
            );
            let (st, body) = send_raw_http(addr, infer_req.as_bytes());
            assert_eq!(st, 200, "expected 200 for infer with `{hdr}`");
            assert_eq!(body["outputs"][0]["data"], json!([6.0, 8.0, 10.0, 12.0]));
        }

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_cors_opt_in_preflight_vary_and_control_char_validation() {
        // Default config has CORS disabled (opt-in only).
        assert!(HttpServerConfig::default().cors_allow_origin.is_none());

        // Control characters and whitespace-only origins are rejected.
        for bad in [
            "",
            "   ",
            "https://a.example\r\nX: 1",
            "https://a.example\0",
        ] {
            let cfg = HttpServerConfig {
                cors_allow_origin: Some(bad.to_string()),
                ..HttpServerConfig::default()
            };
            assert!(cfg.validate().is_err(), "expected error for origin {bad:?}");
        }

        // Opt-in CORS with API key auth enabled: OPTIONS preflight bypasses auth and returns
        // 204 No Content without Content-Length, including Vary: Origin and required allow-headers.
        let verifier = Arc::new(ApiKeyVerifier::new(["sk-cors-test"]).expect("verifier"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            cors_allow_origin: Some("https://app.example.com".to_string()),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(2))).ok();
        s.write_all(
            b"OPTIONS /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Connection: close\r\n\r\n",
        )
        .expect("write");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read");
        assert!(
            resp.starts_with("HTTP/1.1 204 No Content\r\n"),
            "got: {resp}"
        );
        assert!(
            !resp.to_ascii_lowercase().contains("content-length:"),
            "RFC 9110 forbids Content-Length on 204: {resp}"
        );
        assert!(resp.contains("Access-Control-Allow-Origin: https://app.example.com\r\n"));
        assert!(resp.contains("Vary: Origin\r\n"));
        assert!(resp.contains("X-API-Key"));
        assert!(resp.contains("Inference-Header-Content-Length"));
        assert!(
            !resp
                .to_ascii_lowercase()
                .contains("access-control-expose-headers:"),
            "preflight must omit Access-Control-Expose-Headers: {resp}"
        );

        // Normal authenticated response carries ACAO, ACEH, and Vary: Origin.
        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: sk-cors-test\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Origin"),
            Some("https://app.example.com")
        );
        assert_eq!(
            header_value(&head, "Access-Control-Expose-Headers"),
            Some(CORS_EXPOSE_HEADERS)
        );
        assert_eq!(header_value(&head, "Vary"), Some("Origin"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_write_response_cors_expose_headers_unit() {
        fn capture_response(resp: &HttpResponse, cors_allow_origin: Option<&str>) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("local addr");
            let client = TcpStream::connect(addr).expect("connect loopback");
            let (mut server_stream, _) = listener.accept().expect("accept loopback");
            let ctx = RequestContext::generate();
            write_response(
                &mut server_stream,
                resp,
                None,
                cors_allow_origin,
                None,
                &ctx,
            )
            .expect("write response");
            drop(server_stream);
            let mut client = client;
            let mut raw = String::new();
            client.read_to_string(&mut raw).expect("read response");
            raw
        }

        let json_resp = HttpResponse::json(200, "OK", &json!({"ok": true}));

        // Specific origin on non-preflight emits ACAO, ACEH, and Vary: Origin.
        let raw_origin = capture_response(&json_resp, Some("https://app.example.com"));
        assert_eq!(
            header_value(&raw_origin, "Access-Control-Allow-Origin"),
            Some("https://app.example.com")
        );
        assert_eq!(
            header_value(&raw_origin, "Access-Control-Expose-Headers"),
            Some(CORS_EXPOSE_HEADERS)
        );
        assert_eq!(header_value(&raw_origin, "Vary"), Some("Origin"));

        // Wildcard origin on non-preflight emits ACAO and ACEH without Vary: Origin.
        let raw_star = capture_response(&json_resp, Some("*"));
        assert_eq!(
            header_value(&raw_star, "Access-Control-Allow-Origin"),
            Some("*")
        );
        assert_eq!(
            header_value(&raw_star, "Access-Control-Expose-Headers"),
            Some(CORS_EXPOSE_HEADERS)
        );
        assert!(header_value(&raw_star, "Vary").is_none());

        // Preflight response omits Access-Control-Expose-Headers and Content-Length.
        let preflight = HttpResponse::cors_preflight();
        let raw_preflight = capture_response(&preflight, Some("https://app.example.com"));
        assert!(raw_preflight.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(header_value(&raw_preflight, "Access-Control-Expose-Headers").is_none());
        assert!(header_value(&raw_preflight, "Content-Length").is_none());

        // Disabled CORS omits all CORS headers.
        let raw_none = capture_response(&json_resp, None);
        assert!(header_value(&raw_none, "Access-Control-Allow-Origin").is_none());
        assert!(header_value(&raw_none, "Access-Control-Expose-Headers").is_none());
    }

    #[test]
    fn test_cors_expose_headers_binary_inference_and_disabled_cors() {
        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let json_hdr = serde_json::to_vec(&json!({
            "id": "cors-bin-1",
            "parameters": {"binary_data_output": true},
            "inputs": [
                {
                    "name": "a",
                    "shape": [4],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                },
                {
                    "name": "b",
                    "shape": [4],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                }
            ]
        }))
        .expect("serialize header");
        let total_len = json_hdr.len() + a_bytes.len() + b_bytes.len();
        let mut raw_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/octet-stream\r\n\
             Inference-Header-Content-Length: {}\r\n\
             Content-Length: {total_len}\r\nConnection: close\r\n\r\n",
            json_hdr.len()
        )
        .into_bytes();
        raw_req.extend_from_slice(&json_hdr);
        raw_req.extend_from_slice(&a_bytes);
        raw_req.extend_from_slice(&b_bytes);

        // 1. CORS enabled: binary inference response returns both headers.
        let cors_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            cors_allow_origin: Some("https://app.example.com".to_string()),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(cors_cfg, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, head, raw_body) = send_raw_http_bytes(addr, &raw_req);
        assert_eq!(st, 200);
        let resp_hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
            .expect("response Inference-Header-Content-Length")
            .parse()
            .expect("numeric header len");
        assert_eq!(raw_body.len(), resp_hdr_len + 16);
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Origin"),
            Some("https://app.example.com")
        );
        assert_eq!(
            header_value(&head, "Access-Control-Expose-Headers"),
            Some(CORS_EXPOSE_HEADERS)
        );
        assert_eq!(header_value(&head, "Vary"), Some("Origin"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");

        // 2. CORS disabled: binary inference omits Access-Control-Expose-Headers and ACAO.
        let no_cors_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            cors_allow_origin: None,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(no_cors_cfg, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, head, _) = send_raw_http_bytes(addr, &raw_req);
        assert_eq!(st, 200);
        assert!(header_value(&head, "Inference-Header-Content-Length").is_some());
        assert!(header_value(&head, "Access-Control-Allow-Origin").is_none());
        assert!(header_value(&head, "Access-Control-Expose-Headers").is_none());

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_cors_expose_headers_on_503_overload_response() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let backend = BlockingInferBackend {
            metadata: AddBackend::new().metadata,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            max_queue_size: 1,
            read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(5),
            cors_allow_origin: Some("https://app.example.com".to_string()),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(backend)).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let server_handle = thread::spawn(move || server.serve(stop));

        let payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 1.0, 1.0, 1.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );

        let req1_bytes = infer_req.into_bytes();
        let h1 = thread::spawn(move || send_raw_http(addr, &req1_bytes));
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            entered.load(Ordering::Acquire),
            "first request should enter worker"
        );

        let h2 = thread::spawn(move || {
            send_raw_http(
                addr,
                b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
        });
        thread::sleep(Duration::from_millis(20));

        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 503);
        assert_eq!(header_value(&head, "Retry-After"), Some("1"));
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Origin"),
            Some("https://app.example.com")
        );
        assert_eq!(
            header_value(&head, "Access-Control-Expose-Headers"),
            Some(CORS_EXPOSE_HEADERS)
        );
        assert_eq!(header_value(&head, "Vary"), Some("Origin"));

        release.store(true, Ordering::Release);
        let (st1, _) = h1.join().expect("join req1");
        assert_eq!(st1, 200);
        let (st2, _) = h2.join().expect("join req2");
        assert_eq!(st2, 200);

        shutdown.store(true, Ordering::Release);
        server_handle
            .join()
            .expect("join server")
            .expect("clean server exit");
    }

    #[test]
    fn test_keep_alive_can_be_disabled_via_timeout_zero_or_max_requests_zero() {
        for (timeout, max_reqs) in [
            (Some(Duration::ZERO), 100),
            (None, 100),
            (Some(Duration::from_secs(5)), 0),
        ] {
            let config = HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 1,
                keep_alive_timeout: timeout,
                max_keep_alive_requests: max_reqs,
                ..HttpServerConfig::default()
            };
            let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
            let addr = server.local_addr();
            let shutdown = Arc::new(AtomicBool::new(false));
            let stop = Arc::clone(&shutdown);
            let handle = thread::spawn(move || server.serve(stop));

            let (st, head, _) = send_raw_http_with_headers(
                addr,
                b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            assert_eq!(st, 200);
            assert_eq!(header_value(&head, "Connection"), Some("close"));
            assert!(header_value(&head, "Keep-Alive").is_none());

            shutdown.store(true, Ordering::Release);
            handle.join().expect("join").expect("clean exit");
        }
    }

    #[test]
    #[allow(deprecated)]
    fn test_legacy_infer_f32_fallback_via_default_infer() {
        struct LegacyAddBackend {
            metadata: ModelMetadataResponse,
        }

        impl InferenceBackend for LegacyAddBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                &self.metadata
            }

            fn infer_f32(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
                Ok(inputs[0]
                    .iter()
                    .zip(inputs[1].iter())
                    .map(|(x, y)| x + y)
                    .collect())
            }
        }

        let backend = LegacyAddBackend {
            metadata: AddBackend::new().metadata,
        };
        let a: Vec<u8> = [1.0f32, 2.5, -3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let b: Vec<u8> = [0.5f32, -1.5, 3.0, 2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let outputs = backend.infer(&[a, b]).expect("default infer fallback");
        assert_eq!(outputs.len(), 1);
        let decoded: Vec<f32> = outputs[0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(decoded, vec![1.5, 1.0, 0.0, 6.0]);
    }

    #[test]
    fn test_handle_infer_key_order_independent_clean_domain_errors() {
        let int_backend = MultiTypedBackend::new();
        let fp_backend = AddBackend::new();

        let assert_identical_domain_400 =
            |backend: &dyn InferenceBackend,
             canonical: &[u8],
             reordered: &[u8],
             expected_substr: &str| {
                let resp_a = handle_infer(canonical, backend);
                let resp_b = handle_infer(reordered, backend);
                assert_eq!(resp_a.status, 400);
                assert_eq!(resp_b.status, 400);
                let body_a: Value = serde_json::from_slice(&resp_a.body).expect("json error a");
                let body_b: Value = serde_json::from_slice(&resp_b.body).expect("json error b");
                let err_a = body_a["error"].as_str().expect("error string a");
                let err_b = body_b["error"].as_str().expect("error string b");
                assert_eq!(err_a, err_b, "key order changed HTTP 400 error message");
                assert!(
                    !err_a.contains("invalid JSON payload"),
                    "domain error must not have invalid JSON payload prefix: {err_a}"
                );
                assert!(
                    !err_a.contains(" at line "),
                    "domain error must not have serde line/column suffix: {err_a}"
                );
                assert!(
                    err_a.contains(expected_substr),
                    "expected `{expected_substr}` in `{err_a}`"
                );
            };

        // 1. Client shape mismatch with extra elements returns `shape mismatch for input`
        //    instead of `invalid JSON payload: too many elements`.
        assert_identical_domain_400(
            &int_backend,
            br#"{"inputs":[{"name":"x","shape":[1],"datatype":"INT32","data":[1,2]}]}"#,
            br#"{"inputs":[{"data":[1,2],"datatype":"INT32","shape":[1],"name":"x"}]}"#,
            "shape mismatch for input `x`",
        );

        // 2. Mixed JSON `data` and `parameters.binary_data_size` with `parameters` after/before.
        assert_identical_domain_400(
            &int_backend,
            concat!(
                r#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","#,
                r#""data":[1,2],"parameters":{"binary_data_size":8}}]}"#,
            )
            .as_bytes(),
            concat!(
                r#"{"inputs":[{"parameters":{"binary_data_size":8},"data":[1,2],"#,
                r#""datatype":"INT32","shape":[2],"name":"x"}]}"#,
            )
            .as_bytes(),
            "cannot specify both JSON `data` and `parameters.binary_data_size`",
        );

        // 3. Out-of-range integer.
        assert_identical_domain_400(
            &int_backend,
            br#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","data":[1,3000000000]}]}"#,
            br#"{"inputs":[{"data":[1,3000000000],"name":"x","datatype":"INT32","shape":[2]}]}"#,
            "value `3000000000` out of range for `INT32` input `x`",
        );

        // 4. Non-finite / overflowing float (1e40 overflows f32).
        assert_identical_domain_400(
            &fp_backend,
            concat!(
                r#"{"inputs":[{"name":"a","shape":[4],"datatype":"FP32","#,
                r#""data":[1.0,2.0,3.0,1e40]},"#,
                r#"{"name":"b","shape":[4],"datatype":"FP32","data":[1.0,2.0,3.0,4.0]}]}"#,
            )
            .as_bytes(),
            concat!(
                r#"{"inputs":[{"data":[1.0,2.0,3.0,1e40],"datatype":"FP32","#,
                r#""shape":[4],"name":"a"},"#,
                r#"{"data":[1.0,2.0,3.0,4.0],"shape":[4],"name":"b","datatype":"FP32"}]}"#,
            )
            .as_bytes(),
            "non-finite f32 value",
        );

        // 5. Wrong scalar type.
        assert_identical_domain_400(
            &int_backend,
            br#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","data":[1,"bad"]}]}"#,
            br#"{"inputs":[{"data":[1,"bad"],"shape":[2],"name":"x","datatype":"INT32"}]}"#,
            "must contain only integers for `INT32`",
        );

        // 6. Element count mismatch (too few and too many).
        assert_identical_domain_400(
            &int_backend,
            br#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","data":[1]}]}"#,
            br#"{"inputs":[{"data":[1],"datatype":"INT32","name":"x","shape":[2]}]}"#,
            "element count mismatch for input `x`",
        );
        assert_identical_domain_400(
            &int_backend,
            br#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","data":[1,2,3]}]}"#,
            br#"{"inputs":[{"data":[1,2,3],"datatype":"INT32","name":"x","shape":[2]}]}"#,
            "too many elements for input `x`",
        );

        // 7. Malformed JSON syntax and missing required fields still return `invalid JSON payload`.
        for bad_json in [
            br#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT32","data":[1,2,]}"#.as_slice(),
            br#"{"inputs":[{"shape":[2],"datatype":"INT32","data":[1,2]}]}"#.as_slice(),
            br#"{"inputs":[{"name":"x","datatype":"INT32","data":[1,2]}]}"#.as_slice(),
            br#"{"inputs":[{"name":"x","shape":[2],"data":[1,2]}]}"#.as_slice(),
        ] {
            let resp = handle_infer(bad_json, &int_backend);
            assert_eq!(resp.status, 400);
            let body: Value = serde_json::from_slice(&resp.body).expect("json error");
            let err = body["error"].as_str().expect("error string");
            assert!(
                err.starts_with("invalid JSON payload: "),
                "expected invalid JSON payload prefix, got: {err}"
            );
        }
    }

    #[test]
    fn test_idle_keep_alive_sockets_do_not_starve_probes_or_inference() {
        let workers = 2usize;
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers,
            keep_alive_timeout: Some(Duration::from_secs(5)),
            max_keep_alive_requests: 10,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Open `workers * 2` keep-alive connections and leave them sitting idle.
        let mut idle_clients: Vec<(TcpStream, Vec<u8>)> = Vec::new();
        for _ in 0..(workers * 2) {
            let mut stream = TcpStream::connect(addr).expect("connect idle client");
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("set read timeout");
            stream
                .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write initial keep-alive request");
            let mut rx_buf = Vec::new();
            let (st, head, body) = read_one_http_response(&mut stream, &mut rx_buf);
            assert_eq!(st, 200);
            assert_eq!(body["live"], true);
            assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
            assert_eq!(header_value(&head, "Keep-Alive"), Some("timeout=5, max=9"));
            idle_clients.push((stream, rx_buf));
        }

        // Health probes and inference must respond promptly (< 50ms) while idle sockets stay open.
        for path in ["/health", "/v2/health/live", "/v2/health/ready"] {
            let start = Instant::now();
            let req =
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let (st, _) = send_raw_http(addr, req.as_bytes());
            let elapsed = start.elapsed();
            assert_eq!(st, 200, "probe {path} failed");
            assert!(
                elapsed < Duration::from_millis(500),
                "probe {path} took {elapsed:?}, expected < 500ms with idle keep-alive sockets"
            );
        }

        let payload = serde_json::to_string(&json!({
            "id": "unblocked-infer",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [4.0, 3.0, 2.0, 1.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let start = Instant::now();
        let (st, body) = send_raw_http(addr, infer_req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(body["outputs"][0]["data"], json!([5.0, 5.0, 5.0, 5.0]));
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "inference took {:?}, expected < 500ms",
            start.elapsed()
        );

        // Parked idle connections remain reusable and advertise decremented max budget.
        for (stream, rx_buf) in &mut idle_clients {
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write follow-up request");
            let (st, head, body) = read_one_http_response(stream, rx_buf);
            assert_eq!(st, 200);
            assert_eq!(body["status"], "ok");
            assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
            assert_eq!(header_value(&head, "Keep-Alive"), Some("timeout=5, max=8"));
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_keep_alive_header_budget_and_final_close() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            keep_alive_timeout: Some(Duration::from_secs(7)),
            max_keep_alive_requests: 3,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        let mut rx_buf = Vec::new();

        for expected_remaining in [2usize, 1] {
            stream
                .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write req");
            let (st, head, _) = read_one_http_response(&mut stream, &mut rx_buf);
            assert_eq!(st, 200);
            assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
            assert_eq!(
                header_value(&head, "Keep-Alive"),
                Some(format!("timeout=7, max={expected_remaining}").as_str())
            );
        }

        // Third (final) request closes the connection without a Keep-Alive header.
        stream
            .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write final req");
        let (st, head, _) = read_one_http_response(&mut stream, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Connection"), Some("close"));
        assert!(header_value(&head, "Keep-Alive").is_none());

        let mut eof = [0u8; 8];
        assert_eq!(stream.read(&mut eof).expect("read eof"), 0);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_idle_parker_evicts_oldest_connection_at_capacity() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            keep_alive_timeout: Some(Duration::from_secs(10)),
            max_keep_alive_requests: 10,
            max_idle_connections: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut clients: Vec<(TcpStream, Vec<u8>)> = Vec::new();
        for _ in 0..3 {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("set read timeout");
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write req");
            let mut rx_buf = Vec::new();
            let (st, head, _) = read_one_http_response(&mut stream, &mut rx_buf);
            assert_eq!(st, 200);
            assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
            clients.push((stream, rx_buf));
            // Give the idle parker a moment to register each socket in deterministic FIFO order.
            thread::sleep(Duration::from_millis(10));
        }

        // Oldest parked connection (index 0) must be closed cleanly.
        let mut eof = [0u8; 16];
        assert_eq!(
            clients[0].0.read(&mut eof).expect("read eof on evicted"),
            0,
            "oldest idle socket should be evicted cleanly at capacity"
        );

        // Newer parked connections (indices 1 and 2) remain usable.
        for (stream, rx_buf) in clients.iter_mut().skip(1) {
            stream
                .write_all(b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write followup");
            let (st, _, body) = read_one_http_response(stream, rx_buf);
            assert_eq!(st, 200);
            assert_eq!(body["ready"], true);
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_queue_pressure_downgrades_keep_alive_and_overload_drains_payload() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let backend = BlockingInferBackend {
            metadata: AddBackend::new().metadata,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            max_queue_size: 1,
            read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(5),
            keep_alive_timeout: Some(Duration::from_secs(10)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(backend)).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let server_handle = thread::spawn(move || server.serve(stop));

        // Park one idle keep-alive socket before saturating the worker and queue.
        let mut parked_stream = TcpStream::connect(addr).expect("connect parked");
        parked_stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set read timeout");
        parked_stream
            .write_all(b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write initial parked req");
        let mut parked_buf = Vec::new();
        let (st, head, _) = read_one_http_response(&mut parked_stream, &mut parked_buf);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
        thread::sleep(Duration::from_millis(10));

        // Occupy the single worker with a keep-alive inference request.
        let payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 1.0, 1.0, 1.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let h1 = thread::spawn(move || {
            let mut s = TcpStream::connect(addr).expect("connect worker req");
            s.set_read_timeout(Some(Duration::from_secs(5)))
                .expect("timeout");
            s.write_all(infer_req.as_bytes()).expect("write worker req");
            let mut buf = Vec::new();
            read_one_http_response(&mut s, &mut buf)
        });
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(entered.load(Ordering::Acquire));

        // Fill the single queue slot (`max_queue_size = 1`).
        let h2 = thread::spawn(move || {
            send_raw_http(
                addr,
                b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
        });
        thread::sleep(Duration::from_millis(20));

        // 1. New connection sending a POST payload (without closing write half) gets 503 +
        //    Retry-After: 1 and full JSON error body without ECONNRESET.
        let big_body = "x".repeat(16 * 1024);
        let overload_post = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{big_body}",
            big_body.len()
        );
        let mut s_overload = TcpStream::connect(addr).expect("connect overload");
        s_overload
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        s_overload
            .write_all(overload_post.as_bytes())
            .expect("write overload post");
        s_overload.flush().expect("flush overload post");
        let mut overload_resp = Vec::new();
        s_overload
            .read_to_end(&mut overload_resp)
            .expect("read 503 without ECONNRESET");
        let sep = find_header_end(&overload_resp).expect("503 header separator");
        let head = std::str::from_utf8(&overload_resp[..sep]).expect("utf8 503 head");
        assert!(head.starts_with("HTTP/1.1 503 "), "got: {head}");
        assert_eq!(header_value(head, "Retry-After"), Some("1"));
        assert_eq!(header_value(head, "Connection"), Some("close"));
        let body: Value =
            serde_json::from_slice(&overload_resp[sep + 4..]).expect("valid 503 json body");
        assert!(
            body["error"]
                .as_str()
                .is_some_and(|s| s.contains("overloaded"))
        );

        // 2. Waking a parked keep-alive socket while the queue is full also routes to 503.
        parked_stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("wake parked socket");
        let (st_parked, head_parked, body_parked) =
            read_one_http_response(&mut parked_stream, &mut parked_buf);
        assert_eq!(st_parked, 503);
        assert_eq!(header_value(&head_parked, "Retry-After"), Some("1"));
        assert_eq!(header_value(&head_parked, "Connection"), Some("close"));
        assert!(
            body_parked["error"]
                .as_str()
                .is_some_and(|s| s.contains("overloaded"))
        );

        // Release worker: its response must be downgraded to Connection: close under queue
        // pressure, and the queued request succeeds.
        release.store(true, Ordering::Release);
        let (st1, head1, body1) = h1.join().expect("join req1");
        assert_eq!(st1, 200);
        assert_eq!(header_value(&head1, "Connection"), Some("close"));
        assert!(header_value(&head1, "Keep-Alive").is_none());
        assert_eq!(body1["outputs"][0]["data"], json!([2.0, 3.0, 4.0, 5.0]));

        let (st2, body2) = h2.join().expect("join req2");
        assert_eq!(st2, 200);
        assert_eq!(body2["live"], true);

        shutdown.store(true, Ordering::Release);
        server_handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_graceful_shutdown_wakes_idle_parker_and_closes_parked_sockets() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            keep_alive_timeout: Some(Duration::from_secs(30)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut parked_clients = Vec::new();
        for _ in 0..4 {
            let mut s = TcpStream::connect(addr).expect("connect");
            s.set_read_timeout(Some(Duration::from_secs(2)))
                .expect("timeout");
            s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .expect("write");
            let mut rx_buf = Vec::new();
            let (st, head, _) = read_one_http_response(&mut s, &mut rx_buf);
            assert_eq!(st, 200);
            assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));
            parked_clients.push(s);
        }

        let start = Instant::now();
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "shutdown with parked sockets took {:?}, expected < 1s",
            start.elapsed()
        );

        let mut eof = [0u8; 8];
        for mut s in parked_clients {
            assert_eq!(
                s.read(&mut eof).expect("read eof on shutdown"),
                0,
                "parked socket should receive clean EOF on shutdown"
            );
        }
    }

    struct TaggedScaleBackend {
        meta: ModelMetadataResponse,
        scale: f32,
        delay: Option<Duration>,
    }

    impl TaggedScaleBackend {
        fn new(name: &str, version: &str, scale: f32) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: name.to_string(),
                    versions: vec![version.to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![2],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![2],
                    }],
                },
                scale,
                delay: None,
            }
        }

        fn with_delay(mut self, delay: Duration) -> Self {
            self.delay = Some(delay);
            self
        }
    }

    impl InferenceBackend for TaggedScaleBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            if let Some(d) = self.delay {
                thread::sleep(d);
            }
            let mut out = Vec::with_capacity(inputs[0].len());
            for &chunk in inputs[0].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk) * self.scale;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(vec![out])
        }
    }

    struct InMemoryRepoLoader {
        models: Mutex<HashMap<String, Vec<(String, f32)>>>,
    }

    impl InMemoryRepoLoader {
        fn new() -> Self {
            Self {
                models: Mutex::new(HashMap::new()),
            }
        }

        fn add(&self, name: &str, versions: Vec<(String, f32)>) {
            self.models
                .lock()
                .expect("lock models")
                .insert(name.to_string(), versions);
        }
    }

    impl crate::registry::ModelLoader for InMemoryRepoLoader {
        fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
            let guard = self.models.lock().expect("lock models");
            let mut out = Vec::new();
            for (name, versions) in guard.iter() {
                for (ver, _) in versions {
                    out.push((name.clone(), ver.clone()));
                }
            }
            Ok(out)
        }

        fn load_model(
            &self,
            model_name: &str,
        ) -> ServingResult<Vec<crate::registry::LoadedModelVersion>> {
            let guard = self.models.lock().expect("lock models");
            let Some(versions) = guard.get(model_name) else {
                return Err(ServingError::invalid_arg(format!(
                    "model `{model_name}` not found in repository"
                )));
            };
            Ok(versions
                .iter()
                .map(|(ver, scale)| crate::registry::LoadedModelVersion {
                    version: ver.clone(),
                    backend: Arc::new(TaggedScaleBackend::new(model_name, ver, *scale)),
                })
                .collect())
        }
    }

    fn send_raw_http_text(addr: SocketAddr, raw_request: &[u8]) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        stream.write_all(raw_request).expect("write");
        stream.flush().expect("flush");
        let _ = stream.shutdown(Shutdown::Write);
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).expect("read response");
        let sep = find_header_end(&buf).expect("header separator");
        let head = std::str::from_utf8(&buf[..sep])
            .expect("utf8 head")
            .to_string();
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("parse status");
        let body = std::str::from_utf8(&buf[sep + 4..])
            .expect("utf8 body")
            .to_string();
        (status, head, body)
    }

    struct ToggleFailBackend {
        metadata: ModelMetadataResponse,
        fail_next: AtomicBool,
    }

    impl ToggleFailBackend {
        fn new() -> Self {
            let mut inner = AddBackend::new();
            inner.metadata.versions = vec!["1".to_string(), "2".to_string()];
            Self {
                metadata: inner.metadata,
                fail_next: AtomicBool::new(false),
            }
        }
    }

    impl InferenceBackend for ToggleFailBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            if self.fail_next.swap(false, Ordering::AcqRel) {
                return Err("synthetic backend error".to_string());
            }
            AddBackend::new().infer(inputs)
        }
    }

    #[test]
    fn test_prometheus_metrics_and_kserve_v2_stats_endpoints() {
        let backend = Arc::new(ToggleFailBackend::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Non-GET on /metrics and /v2/models/<name>/stats returns 405 with Allow: GET.
        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"POST /metrics HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 405);
        assert_eq!(header_value(&head, "Allow"), Some("GET"));

        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"POST /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 405);
        assert_eq!(header_value(&head, "Allow"), Some("GET"));

        // 2. Unknown model and unknown version on stats return 404.
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/missing_model/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 404);
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/99/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 404);

        // 3. Execute 1 successful inference, 1 client error (400), and 1 server error (500).
        let ok_payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        }))
        .expect("serialize ok payload");
        let ok_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{ok_payload}",
            ok_payload.len()
        );
        let (st, _) = send_raw_http(addr, ok_req.as_bytes());
        assert_eq!(st, 200);

        let bad_req = "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                       Content-Length: 2\r\n\r\n{}";
        let (st, _) = send_raw_http(addr, bad_req.as_bytes());
        assert_eq!(st, 400);

        backend.fail_next.store(true, Ordering::Release);
        let (st, _) = send_raw_http(addr, ok_req.as_bytes());
        assert_eq!(st, 500);

        // 4. Verify Prometheus /metrics exposition format and counter/histogram values.
        let (st, head, text) = send_raw_http_text(
            addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(
            header_value(&head, "Content-Type"),
            Some(PROMETHEUS_CONTENT_TYPE)
        );
        assert!(text.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"success\"} 1\n"
        ));
        assert!(text.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"client_error\"} 1\n"
        ));
        assert!(text.contains(
            "castforge_inference_requests_total{model=\"add_vec\",version=\"1\",\
             status=\"server_error\"} 1\n"
        ));
        assert!(text.contains("castforge_overload_rejections_total 0\n"));
        assert!(text.contains("castforge_connections_queued 0\n"));
        assert!(text.contains(
            "castforge_inference_request_duration_seconds_count{\
             model=\"add_vec\",version=\"1\"} 3\n"
        ));
        assert!(text.contains(
            "castforge_inference_queue_duration_seconds_count{\
             model=\"add_vec\",version=\"1\"} 3\n"
        ));
        assert!(text.contains(
            "castforge_inference_compute_duration_seconds_count{\
             model=\"add_vec\",version=\"1\"} 2\n"
        ));

        // 5. Verify KServe v2 unversioned and versioned stats endpoints.
        let (st, stats_body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let entry = &stats_body["model_stats"][0];
        assert_eq!(entry["name"], "add_vec");
        assert_eq!(entry["version"], "1");
        assert_eq!(entry["inference_count"], 1);
        assert_eq!(entry["execution_count"], 1);
        assert_eq!(entry["inference_stats"]["success"]["count"], 1);
        assert_eq!(entry["inference_stats"]["fail"]["count"], 2);
        assert_eq!(entry["inference_stats"]["queue"]["count"], 3);
        assert_eq!(entry["inference_stats"]["compute_input"]["count"], 2);
        assert_eq!(entry["inference_stats"]["compute_infer"]["count"], 2);
        assert_eq!(entry["inference_stats"]["compute_output"]["count"], 1);

        let (st, v2_stats) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/2/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(v2_stats["model_stats"][0]["version"], "2");

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_bind_registry_multi_model_versions_repository_endpoints_and_auth() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        loader.add(
            "scaler",
            vec![("1".to_string(), 2.0), ("10".to_string(), 10.0)],
        );
        loader.add("extra", vec![("1".to_string(), 5.0)]);

        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn crate::registry::ModelLoader>,
        ));
        registry.load_model("scaler").expect("preload scaler");

        let verifier = Arc::new(ApiKeyVerifier::new(["repo-secret-key"]).expect("build verifier"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, registry).expect("bind_registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. GET /v2 advertises binary_data, model_configuration, statistics, and model_repository
        let (st, v2_meta) = send_raw_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert_eq!(
            v2_meta["extensions"],
            json!([
                KSERVE_EXT_BINARY_DATA,
                KSERVE_EXT_MODEL_CONFIGURATION,
                KSERVE_EXT_STATISTICS,
                KSERVE_EXT_MODEL_REPOSITORY
            ])
        );

        // 2. /v2/repository/* without API key returns 401 Unauthorized
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 401);
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/extra/load HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 401);

        // 3. Path traversal returns 400 Bad Request
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/..%2Fsecret/load HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 400);

        // 4. POST /v2/repository/index returns READY + UNAVAILABLE, and honors {"ready": true}
        let (st, idx_all) = send_raw_http(
            addr,
            b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(idx_all.as_array().map(Vec::len), Some(3));

        let ready_body = r#"{"ready":true}"#;
        let ready_req = format!(
            "POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\n\
             X-API-Key: repo-secret-key\r\nContent-Length: {}\r\n\r\n{ready_body}",
            ready_body.len()
        );
        let (st, idx_ready) = send_raw_http(addr, ready_req.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(idx_ready.as_array().map(Vec::len), Some(2));

        // 5. GET /v2/models/scaler lists dynamic versions ["1", "10"]
        let (st, meta) = send_raw_http(
            addr,
            b"GET /v2/models/scaler HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(meta["versions"], json!(["1", "10"]));

        // 6. Unversioned infer routes to highest numeric version ("10"); explicit "1" routes to 1
        let infer_body =
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"FP32","data":[1.0,2.0]}]}"#;
        let req_latest = format!(
            "POST /v2/models/scaler/infer HTTP/1.1\r\nHost: localhost\r\n\
             X-API-Key: repo-secret-key\r\nContent-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let (st, resp) = send_raw_http(addr, req_latest.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(resp["model_version"], "10");
        assert_eq!(resp["outputs"][0]["data"], json!([10.0, 20.0]));

        let req_v1 = format!(
            "POST /v2/models/scaler/versions/1/infer HTTP/1.1\r\nHost: localhost\r\n\
             X-API-Key: repo-secret-key\r\nContent-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let (st, resp) = send_raw_http(addr, req_v1.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(resp["model_version"], "1");
        assert_eq!(resp["outputs"][0]["data"], json!([2.0, 4.0]));

        // 7. Dynamic load & unload of "extra"
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/extra/load HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 200);

        let req_extra = format!(
            "POST /v2/models/extra/infer HTTP/1.1\r\nHost: localhost\r\n\
             X-API-Key: repo-secret-key\r\nContent-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let (st, resp) = send_raw_http(addr, req_extra.as_bytes());
        assert_eq!(st, 200);
        assert_eq!(resp["outputs"][0]["data"], json!([5.0, 10.0]));

        // Multi-model aggregate /v2/models/stats reports all 3 resolved (model, version) entries.
        let (st, all_stats) = send_raw_http(
            addr,
            b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(all_stats["model_stats"].as_array().map(Vec::len), Some(3));

        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/extra/unload HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 200);

        let (st, _) = send_raw_http(addr, req_extra.as_bytes());
        assert_eq!(st, 404);

        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/extra/unload HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: repo-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 404);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_metrics_unauthenticated_while_model_stats_enforces_api_key() {
        let verifier = Arc::new(ApiKeyVerifier::new(["sk-metrics-secret"]).expect("keys"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // GET /metrics works without API key.
        let (st, head, text) = send_raw_http_text(
            addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(
            header_value(&head, "Content-Type"),
            Some(PROMETHEUS_CONTENT_TYPE)
        );
        assert!(!text.contains("sk-metrics-secret"));

        // GET /v2/models/add_vec/stats requires API key.
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 401);

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\
              Authorization: Bearer sk-metrics-secret\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body["model_stats"][0]["name"], "add_vec");

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_metrics_disabled_hides_metrics_stats_and_statistics_extension() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            metrics_enabled: false,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, body) = send_raw_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert_eq!(
            body["extensions"],
            json!([KSERVE_EXT_BINARY_DATA, KSERVE_EXT_MODEL_CONFIGURATION])
        );

        let (st, _) = send_raw_http(addr, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 404);

        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 404);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_in_flight_inference_completes_during_concurrent_unload() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            loader,
        ));
        registry
            .register(
                "slow_model",
                "1",
                Arc::new(
                    TaggedScaleBackend::new("slow_model", "1", 3.0)
                        .with_delay(Duration::from_millis(80)),
                ),
            )
            .expect("register slow_model");

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, registry).expect("bind_registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let infer_body =
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"FP32","data":[2.0,4.0]}]}"#;
        let infer_req = format!(
            "POST /v2/models/slow_model/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let infer_thread = thread::spawn(move || send_raw_http(addr, infer_req.as_bytes()));

        thread::sleep(Duration::from_millis(20));
        let (unload_st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/slow_model/unload HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(unload_st, 200);

        let (infer_st, infer_resp) = infer_thread.join().expect("join infer");
        assert_eq!(infer_st, 200);
        assert_eq!(infer_resp["outputs"][0]["data"], json!([6.0, 12.0]));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_overload_rejection_increments_prometheus_counter() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));

        struct BlockingBackend {
            metadata: ModelMetadataResponse,
            entered: Arc<AtomicBool>,
            release: Arc<AtomicBool>,
        }
        impl InferenceBackend for BlockingBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                &self.metadata
            }
            fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(2));
                }
                AddBackend::new().infer(inputs)
            }
        }

        let backend = Arc::new(BlockingBackend {
            metadata: AddBackend::new().metadata,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            max_queue_size: 1,
            keep_alive_timeout: None,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, backend).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let server_handle = thread::spawn(move || server.serve(stop));

        let payload = serde_json::to_string(&json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 1.0, 1.0, 1.0]}
            ]
        }))
        .expect("serialize");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let h1 = thread::spawn(move || send_raw_http(addr, infer_req.as_bytes()));
        let deadline = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(entered.load(Ordering::Acquire));

        // Occupy the single queue slot.
        let h2 = thread::spawn(move || {
            send_raw_http(
                addr,
                b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
        });
        thread::sleep(Duration::from_millis(20));

        // 3rd connection overflows the queue -> 503.
        let (st3, _) = send_raw_http(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st3, 503);

        release.store(true, Ordering::Release);
        assert_eq!(h1.join().expect("join h1").0, 200);
        assert_eq!(h2.join().expect("join h2").0, 200);

        let (st, _, text) = send_raw_http_text(
            addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert!(
            text.contains("castforge_overload_rejections_total 1\n"),
            "expected overload rejection counter to be 1, got:\n{text}"
        );

        shutdown.store(true, Ordering::Release);
        server_handle.join().expect("join").expect("clean exit");
    }

    struct DynamicBatchTestBackend {
        meta: ModelMetadataResponse,
        batch_sizes: Mutex<Vec<usize>>,
        fail_next: AtomicBool,
        gate_entered: Option<Arc<AtomicBool>>,
        gate_entered_count: Option<Arc<AtomicUsize>>,
        gate_release: Option<Arc<AtomicBool>>,
    }

    impl DynamicBatchTestBackend {
        fn new(leading_dim: i64) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: "dyn_model".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![leading_dim, 2],
                    }],
                    outputs: vec![
                        TensorMetadata {
                            name: "y_double".to_string(),
                            datatype: KSERVE_DATATYPE_FP32.to_string(),
                            shape: vec![leading_dim, 2],
                        },
                        TensorMetadata {
                            name: "y_plus_one".to_string(),
                            datatype: KSERVE_DATATYPE_FP32.to_string(),
                            shape: vec![leading_dim, 2],
                        },
                    ],
                },
                batch_sizes: Mutex::new(Vec::new()),
                fail_next: AtomicBool::new(false),
                gate_entered: None,
                gate_entered_count: None,
                gate_release: None,
            }
        }

        fn recorded_batch_sizes(&self) -> Vec<usize> {
            self.batch_sizes.lock().expect("lock batch_sizes").clone()
        }
    }

    impl InferenceBackend for DynamicBatchTestBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn supports_native_batching(&self) -> bool {
            true
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.infer_batch(inputs, 1)
        }

        fn infer_batch(
            &self,
            inputs: &[Vec<u8>],
            batch_size: usize,
        ) -> Result<Vec<Vec<u8>>, String> {
            if let (Some(entered), Some(release)) = (&self.gate_entered, &self.gate_release) {
                entered.store(true, Ordering::Release);
                if let Some(count) = &self.gate_entered_count {
                    count.fetch_add(1, Ordering::AcqRel);
                }
                while !release.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(2));
                }
            }
            self.batch_sizes
                .lock()
                .expect("lock batch_sizes")
                .push(batch_size);
            if self.fail_next.load(Ordering::Acquire) {
                return Err("injected batch failure".to_string());
            }
            let x = &inputs[0];
            let mut out_double = Vec::with_capacity(x.len());
            let mut out_plus = Vec::with_capacity(x.len());
            for &chunk in x.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out_double.extend_from_slice(&(v * 2.0).to_le_bytes());
                out_plus.extend_from_slice(&(v + 1.0).to_le_bytes());
            }
            Ok(vec![out_double, out_plus])
        }
    }

    struct SingleOnlyBatchBackend {
        meta: ModelMetadataResponse,
        single_calls: AtomicUsize,
    }

    impl SingleOnlyBatchBackend {
        fn new() -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: "single_fallback".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![1, 2],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![1, 2],
                    }],
                },
                single_calls: AtomicUsize::new(0),
            }
        }
    }

    impl InferenceBackend for SingleOnlyBatchBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.single_calls.fetch_add(1, Ordering::AcqRel);
            let mut out = Vec::with_capacity(inputs[0].len());
            for &chunk in inputs[0].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&(v + 10.0).to_le_bytes());
            }
            Ok(vec![out])
        }
    }

    struct RankZeroBackend {
        meta: ModelMetadataResponse,
    }

    impl InferenceBackend for RankZeroBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            Ok(inputs.to_vec())
        }
    }

    fn post_json_infer(addr: SocketAddr, model: &str, body: &str) -> (u16, String, Value) {
        let req = format!(
            "POST /v2/models/{model}/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n\
             {body}",
            body.len()
        );
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        s.write_all(req.as_bytes()).expect("write");
        let mut buf = Vec::new();
        read_one_http_response(&mut s, &mut buf)
    }

    fn post_raw_infer(addr: SocketAddr, model: &str, body: &str) -> (u16, String, Vec<u8>) {
        let req = format!(
            "POST /v2/models/{model}/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n\
             {body}",
            body.len()
        );
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        s.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).expect("read response");
        let sep = find_header_end(&raw).expect("header sep");
        let head = std::str::from_utf8(&raw[..sep])
            .expect("utf8 head")
            .to_string();
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status code");
        (status, head, raw[sep + 4..].to_vec())
    }

    #[test]
    fn test_dynamic_batching_config_and_metadata_validation() {
        let mut cfg = HttpServerConfig {
            max_batch_size: Some(0),
            ..HttpServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg = HttpServerConfig {
            max_batch_delay: Some(Duration::from_micros(500)),
            ..HttpServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg = HttpServerConfig {
            preferred_batch_sizes: vec![2],
            ..HttpServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg = HttpServerConfig {
            max_batch_size: Some(4),
            preferred_batch_sizes: vec![2, 5],
            ..HttpServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg = HttpServerConfig {
            max_batch_size: Some(4),
            max_batch_queue_size: Some(0),
            ..HttpServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        let rank0 = Arc::new(RankZeroBackend {
            meta: ModelMetadataResponse {
                name: "scalar".to_string(),
                versions: vec!["1".to_string()],
                platform: CASTFORGE_PLATFORM.to_string(),
                inputs: vec![TensorMetadata {
                    name: "x".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![],
                }],
                outputs: vec![TensorMetadata {
                    name: "y".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![],
                }],
            },
        });
        let bad_bind_cfg = HttpServerConfig {
            port: 0,
            max_batch_size: Some(4),
            ..HttpServerConfig::default()
        };
        assert!(HttpServer::bind(bad_bind_cfg.clone(), rank0).is_err());

        for rank1_shape in [vec![1], vec![-1]] {
            let rank1 = Arc::new(RankZeroBackend {
                meta: ModelMetadataResponse {
                    name: "rank1_batched".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: rank1_shape.clone(),
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: rank1_shape,
                    }],
                },
            });
            let err = HttpServer::bind(bad_bind_cfg.clone(), rank1)
                .err()
                .expect("HttpServer::bind must reject rank-1 batched tensors");
            assert!(
                err.message().contains("rank >= 2"),
                "expected rank >= 2 error from HttpServer::bind, got: {}",
                err.message()
            );
        }
    }

    #[test]
    fn test_dynamic_batching_coalesces_concurrent_requests_json_and_binary() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 4,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(300)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut clients = Vec::new();
        for idx in 0..4usize {
            let b = Arc::clone(&barrier);
            clients.push(thread::spawn(move || {
                let v0 = (idx as f32) + 1.0;
                let v1 = (idx as f32) + 10.0;
                let binary_mode = idx % 2 == 1;
                let body = if binary_mode {
                    format!(
                        r#"{{"id":"req-{idx}","parameters":{{"binary_data_output":true}},
                           "inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                           "data":[{v0},{v1}]}}],
                           "outputs":[{{"name":"y_plus_one"}}]}}"#
                    )
                } else {
                    format!(
                        r#"{{"id":"req-{idx}",
                           "inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                           "data":[{v0},{v1}]}}],
                           "outputs":[{{"name":"y_double"}}]}}"#
                    )
                };
                b.wait();
                post_raw_infer(addr, "dyn_model", &body)
            }));
        }

        for (idx, client) in clients.into_iter().enumerate() {
            let (status, head, payload) = client.join().expect("join client");
            assert_eq!(status, 200);
            let v0 = (idx as f32) + 1.0;
            let v1 = (idx as f32) + 10.0;
            if idx % 2 == 1 {
                let header_len: usize = header_value(&head, "Inference-Header-Content-Length")
                    .expect("binary header len")
                    .parse()
                    .expect("parse header len");
                let json_hdr: Value =
                    serde_json::from_slice(&payload[..header_len]).expect("parse bin json hdr");
                assert_eq!(json_hdr["id"], format!("req-{idx}"));
                assert_eq!(json_hdr["outputs"].as_array().expect("outputs").len(), 1);
                assert_eq!(json_hdr["outputs"][0]["name"], "y_plus_one");
                assert_eq!(json_hdr["outputs"][0]["shape"], json!([1, 2]));
                let bin = &payload[header_len..];
                assert_eq!(bin.len(), 8);
                let out0 = f32::from_le_bytes([bin[0], bin[1], bin[2], bin[3]]);
                let out1 = f32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]);
                assert_eq!([out0, out1], [v0 + 1.0, v1 + 1.0]);
            } else {
                let parsed: Value = serde_json::from_slice(&payload).expect("parse json resp");
                assert_eq!(parsed["id"], format!("req-{idx}"));
                assert_eq!(parsed["outputs"].as_array().expect("outputs").len(), 1);
                assert_eq!(parsed["outputs"][0]["name"], "y_double");
                assert_eq!(parsed["outputs"][0]["shape"], json!([1, 2]));
                assert_eq!(parsed["outputs"][0]["data"], json!([v0 * 2.0, v1 * 2.0]));
            }
        }

        assert_eq!(backend.recorded_batch_sizes(), vec![4]);
        let (st, stats_json) = send_raw_http(
            addr,
            b"GET /v2/models/dyn_model/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(stats_json["model_stats"][0]["inference_count"], 4);
        assert_eq!(stats_json["model_stats"][0]["execution_count"], 1);
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_preferred_size_and_low_load_delay_flush() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 4,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_millis(250)),
            preferred_batch_sizes: vec![2],
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Preferred batch size 2 dispatches immediately without waiting 250ms.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let start = Instant::now();
        let mut handles = Vec::new();
        for idx in 0..2 {
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"id":"pref-{idx}","inputs":[{{"name":"x","shape":[1,2],
                       "datatype":"FP32","data":[{},{}]}}],"outputs":[{{"name":"y_double"}}]}}"#,
                    idx + 1,
                    idx + 2
                );
                b.wait();
                post_json_infer(addr, "dyn_model", &body)
            }));
        }
        for h in handles {
            let (st, _, resp) = h.join().expect("join");
            assert_eq!(st, 200);
            assert_eq!(resp["outputs"][0]["shape"], json!([1, 2]));
        }
        assert!(
            start.elapsed() < Duration::from_millis(200),
            "preferred batch size should dispatch before 250ms delay, took {:?}",
            start.elapsed()
        );
        assert_eq!(backend.recorded_batch_sizes(), vec![2]);

        // Single request under low load flushes after max_batch_delay and returns [1, 2].
        let single_body = r#"{"id":"solo","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
            "data":[3.0,4.0]}],"outputs":[{"name":"y_double"}]}"#;
        let (st, _, resp) = post_json_infer(addr, "dyn_model", single_body);
        assert_eq!(st, 200);
        assert_eq!(resp["id"], "solo");
        assert_eq!(resp["outputs"][0]["shape"], json!([1, 2]));
        assert_eq!(resp["outputs"][0]["data"], json!([6.0, 8.0]));
        assert_eq!(backend.recorded_batch_sizes(), vec![2, 1]);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_mixed_sizes_and_invalid_request_isolation() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 4,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(250)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Invalid requests return 400 immediately without blocking valid requests.
        let oversized = r#"{"inputs":[{"name":"x","shape":[5,2],"datatype":"FP32",
            "data":[1,2,3,4,5,6,7,8,9,10]}]}"#;
        let (st_big, _, err_big) = post_json_infer(addr, "dyn_model", oversized);
        assert_eq!(st_big, 400);
        assert!(
            err_big["error"]
                .as_str()
                .is_some_and(|s| s.contains("max_batch_size"))
        );

        let bad_tail = r#"{"inputs":[{"name":"x","shape":[1,3],"datatype":"FP32",
            "data":[1,2,3]}]}"#;
        let (st_tail, _, _) = post_json_infer(addr, "dyn_model", bad_tail);
        assert_eq!(st_tail, 400);

        // Batch 1 + Batch 3 coalesce into combined batch 4 and slice back cleanly.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let h1 = thread::spawn(move || {
            let body = r#"{"id":"b1","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                "data":[2.0,3.0]}],"outputs":[{"name":"y_double"}]}"#;
            b1.wait();
            post_json_infer(addr, "dyn_model", body)
        });
        let b3 = Arc::clone(&barrier);
        let h3 = thread::spawn(move || {
            let body = r#"{"id":"b3","inputs":[{"name":"x","shape":[3,2],"datatype":"FP32",
                "data":[4.0,5.0,6.0,7.0,8.0,9.0]}],"outputs":[{"name":"y_double"}]}"#;
            b3.wait();
            post_json_infer(addr, "dyn_model", body)
        });

        let (st1, _, resp1) = h1.join().expect("join b1");
        let (st3, _, resp3) = h3.join().expect("join b3");
        assert_eq!(st1, 200);
        assert_eq!(st3, 200);
        assert_eq!(resp1["outputs"][0]["shape"], json!([1, 2]));
        assert_eq!(resp1["outputs"][0]["data"], json!([4.0, 6.0]));
        assert_eq!(resp3["outputs"][0]["shape"], json!([3, 2]));
        assert_eq!(
            resp3["outputs"][0]["data"],
            json!([8.0, 10.0, 12.0, 14.0, 16.0, 18.0])
        );
        assert_eq!(backend.recorded_batch_sizes(), vec![4]);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_queue_overload_returns_503_with_retry_after() {
        let entered = Arc::new(AtomicBool::new(false));
        let entered_count = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let mut backend_inner = DynamicBatchTestBackend::new(-1);
        backend_inner.gate_entered = Some(Arc::clone(&entered));
        backend_inner.gate_entered_count = Some(Arc::clone(&entered_count));
        backend_inner.gate_release = Some(Arc::clone(&release));
        let backend = Arc::new(backend_inner);

        let workers = 2;
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::ZERO),
            max_batch_queue_size: Some(1),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[1.0,2.0]}],
            "outputs":[{"name":"y_double"}]}"#;
        // Saturate all execution workers so every worker blocks on the gate.
        let mut inflight = Vec::new();
        for _ in 0..workers {
            let prev = entered_count.load(Ordering::Acquire);
            inflight.push(thread::spawn(move || {
                post_json_infer(addr, "dyn_model", body)
            }));
            let deadline = Instant::now() + Duration::from_secs(2);
            while entered_count.load(Ordering::Acquire) <= prev && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
            }
            assert!(entered_count.load(Ordering::Acquire) > prev);
        }

        // Next request is popped by the coordinator and blocks on the bounded exec channel
        // handoff; the one after occupies the single slot in the coordinator queue.
        let h_handoff = thread::spawn(move || post_json_infer(addr, "dyn_model", body));
        thread::sleep(Duration::from_millis(30));
        let h_queued = thread::spawn(move || post_json_infer(addr, "dyn_model", body));
        thread::sleep(Duration::from_millis(30));

        // Additional request overflows the bounded batch queue and immediately receives 503.
        let (st3, head3, err3) = post_json_infer(addr, "dyn_model", body);
        assert_eq!(st3, 503);
        assert_eq!(header_value(&head3, "Retry-After"), Some("1"));
        assert!(
            err3["error"]
                .as_str()
                .is_some_and(|s| s.contains("batch queue is full"))
        );

        release.store(true, Ordering::Release);
        for h in inflight {
            assert_eq!(h.join().expect("join inflight").0, 200);
        }
        assert_eq!(h_handoff.join().expect("join handoff").0, 200);
        assert_eq!(h_queued.join().expect("join queued").0, 200);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_backend_error_returns_500_without_stalling_coordinator() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        backend.fail_next.store(true, Ordering::Release);
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(200)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut failed_clients = Vec::new();
        for _ in 0..2 {
            let b = Arc::clone(&barrier);
            failed_clients.push(thread::spawn(move || {
                let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                    "data":[1.0,2.0]}]}"#;
                b.wait();
                post_json_infer(addr, "dyn_model", body)
            }));
        }
        for c in failed_clients {
            let (st, _, resp) = c.join().expect("join failed");
            assert_eq!(st, 500);
            assert!(
                resp["error"]
                    .as_str()
                    .is_some_and(|s| s.contains("injected batch failure"))
            );
        }

        // Clear failure injection; subsequent request must still succeed.
        backend.fail_next.store(false, Ordering::Release);
        let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[5.0,6.0]}],
            "outputs":[{"name":"y_double"}]}"#;
        let (st_ok, _, resp_ok) = post_json_infer(addr, "dyn_model", body);
        assert_eq!(st_ok, 200);
        assert_eq!(resp_ok["outputs"][0]["data"], json!([10.0, 12.0]));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_graceful_shutdown_flushes_pending_batch() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_secs(5)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let c1 = thread::spawn(move || {
            let body = r#"{"id":"s1","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                "data":[1.0,2.0]}],"outputs":[{"name":"y_double"}]}"#;
            post_json_infer(addr, "dyn_model", body)
        });
        let c2 = thread::spawn(move || {
            let body = r#"{"id":"s2","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                "data":[3.0,4.0]}],"outputs":[{"name":"y_double"}]}"#;
            post_json_infer(addr, "dyn_model", body)
        });

        thread::sleep(Duration::from_millis(40));
        let shutdown_start = Instant::now();
        shutdown.store(true, Ordering::Release);

        let (st1, _, resp1) = c1.join().expect("join c1");
        let (st2, _, resp2) = c2.join().expect("join c2");
        handle.join().expect("join server").expect("clean exit");

        assert_eq!(st1, 200);
        assert_eq!(st2, 200);
        assert_eq!(resp1["outputs"][0]["data"], json!([2.0, 4.0]));
        assert_eq!(resp2["outputs"][0]["data"], json!([6.0, 8.0]));
        assert!(
            shutdown_start.elapsed() < Duration::from_secs(1),
            "shutdown should flush pending batch immediately, took {:?}",
            shutdown_start.elapsed()
        );
    }

    #[test]
    fn test_default_infer_batch_fallback_for_single_batch_backend() {
        let backend = Arc::new(SingleOnlyBatchBackend::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(200)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let h1 = thread::spawn(move || {
            let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                "data":[1.0,2.0]}]}"#;
            b1.wait();
            post_json_infer(addr, "single_fallback", body)
        });
        let b2 = Arc::clone(&barrier);
        let h2 = thread::spawn(move || {
            let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
                "data":[3.0,4.0]}]}"#;
            b2.wait();
            post_json_infer(addr, "single_fallback", body)
        });

        let (st1, _, resp1) = h1.join().expect("join h1");
        let (st2, _, resp2) = h2.join().expect("join h2");
        assert_eq!(st1, 200);
        assert_eq!(st2, 200);
        assert_eq!(resp1["outputs"][0]["data"], json!([11.0, 12.0]));
        assert_eq!(resp2["outputs"][0]["data"], json!([13.0, 14.0]));
        assert_eq!(backend.single_calls.load(Ordering::Acquire), 2);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_bind_registry_rejects_dynamic_batching_for_multi_model_mode() {
        let registry = Arc::new(ModelRegistry::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            ..HttpServerConfig::default()
        };
        let let_err = HttpServer::bind_registry(config, registry);
        let Err(err) = let_err else {
            panic!("expected bind_registry to reject max_batch_size");
        };
        assert!(
            err.message().contains("single-model mode"),
            "unexpected error: {}",
            err.message()
        );
    }

    #[test]
    fn test_dynamic_batching_coalesces_binary_inputs() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(300)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut clients = Vec::new();
        for idx in 0..2usize {
            let b = Arc::clone(&barrier);
            clients.push(thread::spawn(move || {
                let v0 = (idx as f32) + 3.0;
                let v1 = (idx as f32) + 7.0;
                let json_hdr = format!(
                    r#"{{"id":"bin-{idx}","inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32","#
                ) + r#""parameters":{"binary_data_size":8}}],"outputs":[{"name":"y_double"}]}"#;
                let mut req_body = json_hdr.as_bytes().to_vec();
                req_body.extend_from_slice(&v0.to_le_bytes());
                req_body.extend_from_slice(&v1.to_le_bytes());
                let raw_req = [
                    format!(
                        "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                         Content-Type: application/octet-stream\r\n\
                         Inference-Header-Content-Length: {}\r\n\
                         Content-Length: {}\r\n\r\n",
                        json_hdr.len(),
                        req_body.len()
                    )
                    .into_bytes(),
                    req_body,
                ]
                .concat();
                b.wait();
                send_raw_http(addr, &raw_req)
            }));
        }

        for (idx, client) in clients.into_iter().enumerate() {
            let (status, parsed) = client.join().expect("join client");
            assert_eq!(status, 200);
            let v0 = (idx as f32) + 3.0;
            let v1 = (idx as f32) + 7.0;
            assert_eq!(parsed["id"], format!("bin-{idx}"));
            assert_eq!(parsed["outputs"][0]["data"], json!([v0 * 2.0, v1 * 2.0]));
        }
        assert_eq!(backend.recorded_batch_sizes(), vec![2]);
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_percent_encoded_model_names_across_repository_and_serving_routes() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        let cases = [
            ("my%20model", "my model", 2.0f32, 3.0f32),
            ("a%2Bb", "a+b", 4.0f32, 5.0f32),
            ("v1%40prod", "v1@prod", 6.0f32, 7.0f32),
            ("mod%C3%A8le", "mod\u{00e8}le", 8.0f32, 9.0f32),
            ("add%2520ok", "add%20ok", 11.0f32, 12.0f32),
        ];
        for &(_, decoded, s1, s2) in &cases {
            loader.add(decoded, vec![("1".to_string(), s1), ("2".to_string(), s2)]);
        }
        // Also register "add ok" with distinct scales to prove "add%2520ok" is not double-decoded.
        loader.add(
            "add ok",
            vec![("1".to_string(), 99.0), ("2".to_string(), 100.0)],
        );

        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn crate::registry::ModelLoader>,
        ));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, registry).expect("bind_registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let infer_body =
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"FP32","data":[1.0,2.0]}]}"#;

        for &(encoded, decoded, s1, s2) in &cases {
            let load_req = format!(
                "POST /v2/repository/models/{encoded}/load HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Length: 0\r\n\r\n"
            );
            let (st, _) = send_raw_http(addr, load_req.as_bytes());
            assert_eq!(st, 200, "load failed for `{encoded}`");

            let meta_req = format!("GET /v2/models/{encoded} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, meta) = send_raw_http(addr, meta_req.as_bytes());
            assert_eq!(st, 200, "metadata failed for `{encoded}`");
            assert_eq!(meta["name"], decoded);
            assert_eq!(meta["versions"], json!(["1", "2"]));

            let meta_v1_req =
                format!("GET /v2/models/{encoded}/versions/1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, meta_v1) = send_raw_http(addr, meta_v1_req.as_bytes());
            assert_eq!(st, 200, "v1 metadata failed for `{encoded}`");
            assert_eq!(meta_v1["name"], decoded);

            let ready_req =
                format!("GET /v2/models/{encoded}/ready HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, ready_body) = send_raw_http(addr, ready_req.as_bytes());
            assert_eq!(st, 200, "ready failed for `{encoded}`");
            assert_eq!(ready_body["ready"], json!(true));

            let ready_v1_req = format!(
                "GET /v2/models/{encoded}/versions/1/ready HTTP/1.1\r\nHost: localhost\r\n\r\n"
            );
            let (st, ready_v1) = send_raw_http(addr, ready_v1_req.as_bytes());
            assert_eq!(st, 200, "v1 ready failed for `{encoded}`");
            assert_eq!(ready_v1["ready"], json!(true));

            let infer_req = format!(
                "POST /v2/models/{encoded}/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Length: {}\r\n\r\n{infer_body}",
                infer_body.len()
            );
            let (st, infer_resp) = send_raw_http(addr, infer_req.as_bytes());
            assert_eq!(st, 200, "infer failed for `{encoded}`");
            assert_eq!(infer_resp["model_name"], decoded);
            assert_eq!(infer_resp["model_version"], "2");
            assert_eq!(infer_resp["outputs"][0]["data"], json!([s2, s2 * 2.0]));

            let infer_v1_req = format!(
                "POST /v2/models/{encoded}/versions/1/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Length: {}\r\n\r\n{infer_body}",
                infer_body.len()
            );
            let (st, infer_v1_resp) = send_raw_http(addr, infer_v1_req.as_bytes());
            assert_eq!(st, 200, "v1 infer failed for `{encoded}`");
            assert_eq!(infer_v1_resp["model_name"], decoded);
            assert_eq!(infer_v1_resp["model_version"], "1");
            assert_eq!(infer_v1_resp["outputs"][0]["data"], json!([s1, s1 * 2.0]));

            let stats_req =
                format!("GET /v2/models/{encoded}/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, stats_resp) = send_raw_http(addr, stats_req.as_bytes());
            assert_eq!(st, 200, "stats failed for `{encoded}`");
            let model_stats = stats_resp["model_stats"]
                .as_array()
                .expect("model_stats array");
            assert_eq!(model_stats.len(), 2);
            assert_eq!(model_stats[0]["name"], decoded);
            assert_eq!(model_stats[0]["version"], "1");
            assert_eq!(model_stats[0]["inference_count"], json!(1));
            assert_eq!(model_stats[1]["name"], decoded);
            assert_eq!(model_stats[1]["version"], "2");
            assert_eq!(model_stats[1]["inference_count"], json!(1));

            let stats_v1_req = format!(
                "GET /v2/models/{encoded}/versions/1/stats HTTP/1.1\r\nHost: localhost\r\n\r\n"
            );
            let (st, stats_v1_resp) = send_raw_http(addr, stats_v1_req.as_bytes());
            assert_eq!(st, 200, "v1 stats failed for `{encoded}`");
            assert_eq!(stats_v1_resp["model_stats"][0]["name"], decoded);
            assert_eq!(stats_v1_resp["model_stats"][0]["version"], "1");
            assert_eq!(stats_v1_resp["model_stats"][0]["inference_count"], json!(1));
        }

        // Aggregate /v2/models/stats must record canonical decoded names, never raw encoded ones.
        let (st, all_stats) = send_raw_http(
            addr,
            b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let stat_names: Vec<&str> = all_stats["model_stats"]
            .as_array()
            .expect("model_stats array")
            .iter()
            .filter_map(|entry| entry["name"].as_str())
            .collect();
        for &(encoded, decoded, _, _) in &cases {
            assert!(
                stat_names.contains(&decoded),
                "expected decoded `{decoded}` in aggregate stats"
            );
            if encoded != decoded {
                assert!(
                    !stat_names.contains(&encoded),
                    "raw encoded `{encoded}` must not appear in aggregate stats"
                );
            }
        }

        for &(encoded, _, _, _) in &cases {
            let unload_req = format!(
                "POST /v2/repository/models/{encoded}/unload HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Length: 0\r\n\r\n"
            );
            let (st, _) = send_raw_http(addr, unload_req.as_bytes());
            assert_eq!(st, 200, "unload failed for `{encoded}`");

            let ready_req =
                format!("GET /v2/models/{encoded}/ready HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (st, _) = send_raw_http(addr, ready_req.as_bytes());
            assert_eq!(st, 404, "expected 404 after unload for `{encoded}`");
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_malformed_and_forbidden_encoded_model_names_return_400() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn crate::registry::ModelLoader>,
        ));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, registry).expect("bind_registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let bad_names = [
            "bad%2",
            "bad%ZZ",
            "%2e%2e",
            "..%2Fsecret",
            "foo%00bar",
            "%20lead",
        ];
        for bad in bad_names {
            let post_paths = [
                format!("/v2/repository/models/{bad}/load"),
                format!("/v2/repository/models/{bad}/unload"),
                format!("/v2/models/{bad}/infer"),
                format!("/v2/models/{bad}/versions/1/infer"),
            ];
            for path in post_paths {
                let req =
                    format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
                let (st, body) = send_raw_http(addr, req.as_bytes());
                assert_eq!(st, 400, "expected 400 for POST {path}, got {body}");
            }

            let get_paths = [
                format!("/v2/models/{bad}"),
                format!("/v2/models/{bad}/versions/1"),
                format!("/v2/models/{bad}/ready"),
                format!("/v2/models/{bad}/versions/1/ready"),
                format!("/v2/models/{bad}/stats"),
                format!("/v2/models/{bad}/versions/1/stats"),
            ];
            for path in get_paths {
                let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
                let (st, body) = send_raw_http(addr, req.as_bytes());
                assert_eq!(st, 400, "expected 400 for GET {path}, got {body}");
            }
        }

        // Preserve existing HTTP method validation order (405 before model-name decoding).
        let wrong_method_cases = [
            "GET /v2/models/bad%ZZ/infer HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "POST /v2/models/bad%ZZ/ready HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            "POST /v2/models/bad%ZZ/stats HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            "POST /v2/models/bad%ZZ HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            "GET /v2/repository/models/bad%ZZ/load HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "GET /v2/repository/models/bad%ZZ/unload HTTP/1.1\r\nHost: localhost\r\n\r\n",
        ];
        for req in wrong_method_cases {
            let (st, _) = send_raw_http(addr, req.as_bytes());
            assert_eq!(st, 405, "expected 405 for `{req}`");
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_readiness_probes_gate_on_loaded_models_in_none_mode() {
        let registry = Arc::new(ModelRegistry::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, Arc::clone(&registry))
            .expect("bind empty none-mode registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Empty registry in None mode: /health and /v2/health/ready return 503; /v2/health/live 200
        let (st, health) = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 503);
        assert_eq!(health["status"], "unavailable");

        let (st, ready) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 503);
        assert_eq!(ready["ready"], false);

        let (st, live) = send_raw_http(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(live["live"], true);

        // Once a model is registered, /health and /v2/health/ready flip to 200 OK
        registry
            .register("demo", "1", Arc::new(AddBackend::new()))
            .expect("register demo model");

        let (st, health) = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert_eq!(health["status"], "ok");

        let (st, ready) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(ready["ready"], true);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_readiness_probes_stay_ready_when_empty_in_explicit_mode() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            loader,
        ));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server =
            HttpServer::bind_registry(config, registry).expect("bind empty explicit-mode registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, health) = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert_eq!(health["status"], "ok");

        let (st, ready) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(ready["ready"], true);

        let (st, live) = send_raw_http(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(live["live"], true);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_readiness_probes_stay_ready_and_load_unload_rejected_in_poll_mode() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Poll,
            loader,
        ));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server =
            HttpServer::bind_registry(config, registry).expect("bind empty poll-mode registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, ready) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(ready["ready"], true);

        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/demo/load HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 400);

        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/demo/unload HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 400);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    struct SelectiveErrorOrPanicBackend {
        meta: ModelMetadataResponse,
        native_batch: bool,
        panic_on_negative: bool,
        single_calls: AtomicUsize,
    }

    impl SelectiveErrorOrPanicBackend {
        fn new(native_batch: bool, panic_on_negative: bool) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: "selective_model".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![-1, 2],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![-1, 2],
                    }],
                },
                native_batch,
                panic_on_negative,
                single_calls: AtomicUsize::new(0),
            }
        }

        fn run_values(&self, input: &[u8]) -> Result<Vec<Vec<u8>>, String> {
            let mut out = Vec::with_capacity(input.len());
            for &chunk in input.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if v < 0.0 {
                    if self.panic_on_negative {
                        panic!("selective panic on negative input");
                    }
                    return Err("selective error on negative input".to_string());
                }
                out.extend_from_slice(&(v * 3.0).to_le_bytes());
            }
            Ok(vec![out])
        }
    }

    impl InferenceBackend for SelectiveErrorOrPanicBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn supports_native_batching(&self) -> bool {
            self.native_batch
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.single_calls.fetch_add(1, Ordering::AcqRel);
            self.run_values(&inputs[0])
        }

        fn infer_batch(
            &self,
            inputs: &[Vec<u8>],
            batch_size: usize,
        ) -> Result<Vec<Vec<u8>>, String> {
            if !self.native_batch {
                if batch_size == 1 {
                    return self.infer(inputs);
                }
                return Err("sequential backend should not hit combined infer_batch".to_string());
            }
            self.run_values(&inputs[0])
        }
    }

    #[test]
    fn test_dynamic_batching_isolates_per_item_error_and_panic() {
        for (native_batch, panic_on_negative) in
            [(true, false), (true, true), (false, false), (false, true)]
        {
            let backend = Arc::new(SelectiveErrorOrPanicBackend::new(
                native_batch,
                panic_on_negative,
            ));
            let config = HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 2,
                max_batch_size: Some(2),
                max_batch_delay: Some(Duration::from_millis(200)),
                ..HttpServerConfig::default()
            };
            let server =
                HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
                    .expect("bind");
            let addr = server.local_addr();
            let shutdown = Arc::new(AtomicBool::new(false));
            let stop = Arc::clone(&shutdown);
            let handle = thread::spawn(move || server.serve(stop));

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_ok = Arc::clone(&barrier);
            let valid_client = thread::spawn(move || {
                let body = r#"{"id":"ok-item","parameters":{"binary_data_output":true},
                    "inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[2.5,4.0]}]}"#;
                b_ok.wait();
                post_raw_infer(addr, "selective_model", body)
            });
            let b_bad = Arc::clone(&barrier);
            let bad_client = thread::spawn(move || {
                let body = r#"{"id":"bad-item",
                    "inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[-1.0,2.0]}]}"#;
                b_bad.wait();
                post_json_infer(addr, "selective_model", body)
            });

            let (ok_status, ok_head, ok_payload) = valid_client.join().expect("join valid");
            let (bad_status, _, bad_resp) = bad_client.join().expect("join bad");

            assert_eq!(ok_status, 200, "valid item must succeed");
            let header_len: usize = header_value(&ok_head, "Inference-Header-Content-Length")
                .expect("binary header len")
                .parse()
                .expect("parse header len");
            let expected_bytes: Vec<u8> = [7.5f32, 12.0f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            assert_eq!(&ok_payload[header_len..], expected_bytes.as_slice());

            assert_eq!(bad_status, 500, "failing item must return 500");
            let err_text = bad_resp["error"].as_str().unwrap_or("");
            if panic_on_negative {
                assert!(
                    err_text.contains("selective panic on negative input"),
                    "unexpected error: {err_text}"
                );
            } else {
                assert!(
                    err_text.contains("selective error on negative input"),
                    "unexpected error: {err_text}"
                );
            }

            if !native_batch {
                // Sequential backend executed each item once without discarding/re-running valid.
                assert_eq!(backend.single_calls.load(Ordering::Acquire), 2);
            }

            shutdown.store(true, Ordering::Release);
            handle.join().expect("join server").expect("clean exit");
        }
    }

    #[test]
    fn test_dynamic_batching_probes_and_metrics_stay_responsive_during_batch_wait() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let mut backend_inner = DynamicBatchTestBackend::new(-1);
        backend_inner.gate_entered = Some(Arc::clone(&entered));
        backend_inner.gate_release = Some(Arc::clone(&release));
        let backend = Arc::new(backend_inner);

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(200)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Send 4 concurrent inference requests on workers=2, max_batch_size=4, delay=200ms.
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut clients = Vec::new();
        for idx in 0..4usize {
            let b = Arc::clone(&barrier);
            clients.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"id":"p-{idx}","inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                       "data":[{},{}]}}],"outputs":[{{"name":"y_double"}}]}}"#,
                    idx + 1,
                    idx + 2
                );
                b.wait();
                post_json_infer(addr, "dyn_model", &body)
            }));
        }

        // Wait until the batch enters the backend (all 4 requests are parked off HTTP workers).
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(entered.load(Ordering::Acquire));

        let probe_start = Instant::now();
        let (live_st, live_json) = send_raw_http(
            addr,
            b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let (ready_st, ready_json) = send_raw_http(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let (metrics_st, _, metrics_body) = send_raw_http_text(
            addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let probe_elapsed = probe_start.elapsed();

        assert_eq!(live_st, 200);
        assert_eq!(live_json["live"], true);
        assert_eq!(ready_st, 200);
        assert_eq!(ready_json["ready"], true);
        assert_eq!(metrics_st, 200);
        assert!(metrics_body.contains("castforge_requests_active"));
        assert!(
            probe_elapsed < Duration::from_millis(120),
            "probes and metrics must respond well before 200ms delay, took {probe_elapsed:?}"
        );

        release.store(true, Ordering::Release);
        for c in clients {
            let (st, _, _) = c.join().expect("join infer client");
            assert_eq!(st, 200);
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_fills_batch_larger_than_workers_immediately() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(250)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let start = Instant::now();
        let mut clients = Vec::new();
        for idx in 0..4usize {
            let b = Arc::clone(&barrier);
            clients.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"id":"w-{idx}","inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                       "data":[{},{}]}}],"outputs":[{{"name":"y_double"}}]}}"#,
                    (idx as f32) + 1.0,
                    (idx as f32) + 2.0
                );
                b.wait();
                post_json_infer(addr, "dyn_model", &body)
            }));
        }

        for (idx, client) in clients.into_iter().enumerate() {
            let (st, _, resp) = client.join().expect("join");
            assert_eq!(st, 200);
            let v0 = (idx as f32) + 1.0;
            let v1 = (idx as f32) + 2.0;
            assert_eq!(resp["outputs"][0]["data"], json!([v0 * 2.0, v1 * 2.0]));
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(180),
            "4 requests on workers=2, max_batch_size=4 should dispatch before 250ms, took \
             {elapsed:?}"
        );
        assert_eq!(backend.recorded_batch_sizes(), vec![4]);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_failure_and_503_metrics_attribution() {
        // Part A: Failed batched request attributes batch_wait to queue, not compute_infer.
        let fail_backend = Arc::new(DynamicBatchTestBackend::new(-1));
        fail_backend.fail_next.store(true, Ordering::Release);
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(80)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(
            config,
            Arc::clone(&fail_backend) as Arc<dyn InferenceBackend>,
        )
        .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[1.0,2.0]}]}"#;
        let (st, _, _) = post_json_infer(addr, "dyn_model", body);
        assert_eq!(st, 500);

        let (stats_st, stats_json) = send_raw_http(
            addr,
            b"GET /v2/models/dyn_model/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(stats_st, 200);
        let inf_stats = &stats_json["model_stats"][0]["inference_stats"];
        assert_eq!(inf_stats["fail"]["count"], 1);
        let queue_ns = inf_stats["queue"]["ns"].as_u64().expect("queue ns");
        let compute_ns = inf_stats["compute_infer"]["ns"]
            .as_u64()
            .expect("compute_infer ns");
        assert!(
            queue_ns >= 50_000_000,
            "expected batch_wait in queue stats (>=50ms), got {queue_ns}ns"
        );
        assert!(
            compute_ns < 40_000_000,
            "expected compute_infer without batch_wait (<40ms), got {compute_ns}ns"
        );
        let (m_st, _, m_text) =
            send_raw_http_text(addr, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(m_st, 200);
        assert!(
            m_text.contains(
                "castforge_inference_requests_total{model=\"dyn_model\",version=\"1\",\
                 status=\"server_error\"} 1"
            ),
            "missing server_error count in metrics:\n{m_text}"
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");

        // Part B: QueueFull 503 increments server_error and model fail stats.
        let entered = Arc::new(AtomicBool::new(false));
        let entered_count = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let mut gated_inner = DynamicBatchTestBackend::new(-1);
        gated_inner.gate_entered = Some(Arc::clone(&entered));
        gated_inner.gate_entered_count = Some(Arc::clone(&entered_count));
        gated_inner.gate_release = Some(Arc::clone(&release));
        let gated_backend = Arc::new(gated_inner);
        let qf_workers = 2;
        let qf_config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: qf_workers,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::ZERO),
            max_batch_queue_size: Some(1),
            ..HttpServerConfig::default()
        };
        let qf_server = HttpServer::bind(
            qf_config,
            Arc::clone(&gated_backend) as Arc<dyn InferenceBackend>,
        )
        .expect("bind");
        let qf_addr = qf_server.local_addr();
        let qf_shutdown = Arc::new(AtomicBool::new(false));
        let qf_stop = Arc::clone(&qf_shutdown);
        let qf_handle = thread::spawn(move || qf_server.serve(qf_stop));

        let mut qf_inflight = Vec::new();
        for _ in 0..qf_workers {
            let prev = entered_count.load(Ordering::Acquire);
            qf_inflight.push(thread::spawn(move || {
                post_json_infer(qf_addr, "dyn_model", body)
            }));
            let deadline = Instant::now() + Duration::from_secs(2);
            while entered_count.load(Ordering::Acquire) <= prev && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
            }
            assert!(entered_count.load(Ordering::Acquire) > prev);
        }

        let h_handoff = thread::spawn(move || post_json_infer(qf_addr, "dyn_model", body));
        thread::sleep(Duration::from_millis(30));
        let h_queued = thread::spawn(move || post_json_infer(qf_addr, "dyn_model", body));
        thread::sleep(Duration::from_millis(30));

        let (st503, head503, _) = post_json_infer(qf_addr, "dyn_model", body);
        assert_eq!(st503, 503);
        assert_eq!(header_value(&head503, "Retry-After"), Some("1"));

        let (qf_stats_st, qf_stats) = send_raw_http(
            qf_addr,
            b"GET /v2/models/dyn_model/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(qf_stats_st, 200);
        assert_eq!(
            qf_stats["model_stats"][0]["inference_stats"]["fail"]["count"],
            1
        );
        let (qf_m_st, _, qf_m_text) =
            send_raw_http_text(qf_addr, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(qf_m_st, 200);
        assert!(
            qf_m_text.contains(
                "castforge_inference_requests_total{model=\"dyn_model\",version=\"1\",\
                 status=\"server_error\"} 1"
            ),
            "QueueFull 503 must increment server_error:\n{qf_m_text}"
        );

        release.store(true, Ordering::Release);
        for h in qf_inflight {
            assert_eq!(h.join().expect("join inflight").0, 200);
        }
        assert_eq!(h_handoff.join().expect("join handoff").0, 200);
        assert_eq!(h_queued.join().expect("join queued").0, 200);
        qf_shutdown.store(true, Ordering::Release);
        qf_handle.join().expect("join server").expect("clean exit");

        // Part C: ShuttingDown 503 increments server_error and model fail stats.
        let closed_backend: Arc<dyn InferenceBackend> = Arc::new(DynamicBatchTestBackend::new(-1));
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 2,
            max_batch_delay: Duration::ZERO,
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 2,
        };
        let shared =
            BatchCoordinatorShared::<ParkedBatchRequest>::new(cfg, closed_backend.metadata())
                .expect("shared");
        let (exec_tx, _exec_rx) = mpsc::sync_channel::<BatchExecutionWork<ParkedBatchRequest>>(0);
        let (reply_tx, _reply_rx) = mpsc::sync_channel(2);
        // Coordinator exits immediately (0 submitters), marking `closed = true`.
        run_batch_coordinator(
            &shared,
            closed_backend.supports_native_batching(),
            exec_tx,
            reply_tx,
        );
        let closed_submitter = shared.new_submitter();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let local = listener.local_addr().expect("local_addr");
        let _client = TcpStream::connect(local).expect("connect");
        let (server_stream, _) = listener.accept().expect("accept");
        let mut conn_slot = Some(ActiveConnection::new(server_stream));
        let metrics = Arc::new(ServingMetrics::new(Arc::new(AtomicUsize::new(0))));
        let mut guard = Some(metrics.enter_active_request());
        let req_ctx = RequestContext::generate();
        let outcome = handle_infer_with_batching(
            body.as_bytes(),
            None,
            false,
            None,
            &req_ctx,
            "POST",
            "/v2/models/dyn_model/infer",
            Instant::now(),
            &mut conn_slot,
            &mut guard,
            &closed_backend,
            Some(&closed_submitter),
            Some("dyn_model"),
            Some("1"),
            Some(metrics.as_ref()),
            Duration::ZERO,
        );
        let DispatchOutcome::Response { response: resp, .. } = outcome else {
            panic!("closed coordinator must return immediate 503 response");
        };
        assert_eq!(resp.status, 503);
        assert_eq!(resp.retry_after_secs, Some(1));
        assert!(conn_slot.is_some(), "reclaimed connection must be restored");
        let stats = metrics.kserve_model_stats("dyn_model", Some("1"));
        assert_eq!(stats.model_stats[0].inference_stats.fail.count, 1);
        let prom = metrics.render_prometheus();
        assert!(
            prom.contains(
                "castforge_inference_requests_total{model=\"dyn_model\",version=\"1\",\
                 status=\"server_error\"} 1"
            ),
            "ShuttingDown 503 must increment server_error:\n{prom}"
        );
    }

    #[test]
    fn test_dynamic_batching_keep_alive_reuse_and_shutdown_drain() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_millis(20)),
            keep_alive_timeout: Some(Duration::from_secs(2)),
            max_keep_alive_requests: 10,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Reuse one keep-alive TCP socket across two sequential batched inference requests.
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let body = r#"{"id":"ka-1","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
            "data":[2.0,3.0]}],"outputs":[{"name":"y_double"}]}"#;
        let req1 = format!(
            "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut buf = Vec::new();
        stream.write_all(req1.as_bytes()).expect("write req1");
        let (st1, head1, resp1) = read_one_http_response(&mut stream, &mut buf);
        assert_eq!(st1, 200);
        assert_eq!(header_value(&head1, "Connection"), Some("keep-alive"));
        assert_eq!(resp1["outputs"][0]["data"], json!([4.0, 6.0]));

        let body2 = r#"{"id":"ka-2","inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
            "data":[5.0,6.0]}],"outputs":[{"name":"y_double"}]}"#;
        let req2 = format!(
            "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body2}",
            body2.len()
        );
        stream.write_all(req2.as_bytes()).expect("write req2");
        let (st2, _, resp2) = read_one_http_response(&mut stream, &mut buf);
        assert_eq!(st2, 200);
        assert_eq!(resp2["outputs"][0]["data"], json!([10.0, 12.0]));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");

        // Graceful shutdown with more parked batch requests (4) than workers (2) flushes cleanly.
        let drain_backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let drain_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_secs(5)),
            ..HttpServerConfig::default()
        };
        let drain_server = HttpServer::bind(
            drain_cfg,
            Arc::clone(&drain_backend) as Arc<dyn InferenceBackend>,
        )
        .expect("bind");
        let drain_addr = drain_server.local_addr();
        let drain_shutdown = Arc::new(AtomicBool::new(false));
        let drain_stop = Arc::clone(&drain_shutdown);
        let drain_handle = thread::spawn(move || drain_server.serve(drain_stop));

        let mut clients = Vec::new();
        for idx in 0..4usize {
            clients.push(thread::spawn(move || {
                let b = format!(
                    r#"{{"id":"d-{idx}","inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                       "data":[{},{}]}}],"outputs":[{{"name":"y_double"}}]}}"#,
                    idx + 1,
                    idx + 2
                );
                post_json_infer(drain_addr, "dyn_model", &b)
            }));
        }
        thread::sleep(Duration::from_millis(40));
        let drain_start = Instant::now();
        drain_shutdown.store(true, Ordering::Release);

        for c in clients {
            let (st, _, _) = c.join().expect("join drain client");
            assert!(
                st == 200 || st == 503,
                "expected 200 flush or 503 shutdown, got {st}"
            );
        }
        drain_handle
            .join()
            .expect("join drain server")
            .expect("clean exit");
        assert!(
            drain_start.elapsed() < Duration::from_secs(1),
            "shutdown drain should complete promptly, took {:?}",
            drain_start.elapsed()
        );
    }

    struct LargeResponseBackend {
        meta: ModelMetadataResponse,
        big_bytes: usize,
        call_idx: AtomicUsize,
    }

    impl LargeResponseBackend {
        fn new(big_bytes: usize) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: "large_resp".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![-1, 1],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: "UINT8".to_string(),
                        shape: vec![-1, big_bytes as i64],
                    }],
                },
                big_bytes,
                call_idx: AtomicUsize::new(0),
            }
        }
    }

    impl InferenceBackend for LargeResponseBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            let idx = self.call_idx.fetch_add(1, Ordering::AcqRel);
            let mut out = vec![0u8; self.big_bytes];
            out[0] = (idx & 0xff) as u8;
            Ok(vec![out])
        }
    }

    #[test]
    fn test_batch_response_writer_avoids_head_of_line_blocking() {
        // 8 MiB response exceeds loopback TCP send+recv buffers so a non-reading peer stalls
        // its writer thread until write_timeout (1000ms).
        let big_bytes = 8 * 1024 * 1024;
        let backend = Arc::new(LargeResponseBackend::new(big_bytes));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            write_timeout: Duration::from_millis(1000),
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(10)),
            max_queue_size: 8,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, backend).expect("bind server");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let payload = concat!(
            r#"{"inputs":[{"name":"x","shape":[1,1],"datatype":"FP32","data":[[1.0]]}],"#,
            r#""outputs":[{"name":"y","parameters":{"binary_data":true}}]}"#
        )
        .as_bytes();
        let req = format!(
            "POST /v2/models/large_resp/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );

        // Slow client sends a request and never reads, stalling one writer thread.
        let mut slow_stream = TcpStream::connect(addr).expect("connect slow");
        slow_stream.write_all(req.as_bytes()).expect("slow hdr");
        slow_stream.write_all(payload).expect("slow body");
        thread::sleep(Duration::from_millis(40));

        // Fast client must still complete promptly on a parallel response writer thread.
        let fast_start = Instant::now();
        let mut fast_stream = TcpStream::connect(addr).expect("connect fast");
        let _ = fast_stream.set_read_timeout(Some(Duration::from_secs(2)));
        fast_stream.write_all(req.as_bytes()).expect("fast hdr");
        fast_stream.write_all(payload).expect("fast body");
        let mut resp_bytes = Vec::new();
        fast_stream.read_to_end(&mut resp_bytes).expect("read fast");
        let fast_elapsed = fast_start.elapsed();

        let status_line = resp_bytes
            .split(|&b| b == b'\n')
            .next()
            .map(|l| String::from_utf8_lossy(l).into_owned())
            .unwrap_or_default();
        assert!(
            status_line.contains("200 OK"),
            "expected fast client 200 OK, got `{status_line}`"
        );
        assert!(
            fast_elapsed < Duration::from_millis(500),
            "fast client was head-of-line blocked by slow reader: took {fast_elapsed:?}"
        );

        drop(slow_stream);
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_write_all_vectored_handles_short_writes_interrupted_write_zero_and_many_slices() {
        struct ShortVectoredWriter {
            out: Vec<u8>,
            max_bytes_per_call: usize,
            interrupt_every: usize,
            calls: usize,
            max_slices_seen: usize,
        }

        impl Write for ShortVectoredWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let n = buf.len().min(self.max_bytes_per_call);
                self.out.extend_from_slice(&buf[..n]);
                Ok(n)
            }

            fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
                self.calls += 1;
                self.max_slices_seen = self.max_slices_seen.max(bufs.len());
                if self.interrupt_every > 0 && self.calls.is_multiple_of(self.interrupt_every) {
                    return Err(std::io::Error::new(
                        ErrorKind::Interrupted,
                        "simulated eintr",
                    ));
                }
                let mut remaining = self.max_bytes_per_call;
                let mut written = 0usize;
                for slice in bufs {
                    if remaining == 0 {
                        break;
                    }
                    let take = slice.len().min(remaining);
                    self.out.extend_from_slice(&slice[..take]);
                    written += take;
                    remaining -= take;
                }
                Ok(written)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // Build a binary response with > MAX_IO_SLICES segments including empty segments.
        let mut segments = Vec::new();
        let mut expected_binary = Vec::new();
        for idx in 0..40usize {
            if idx % 7 == 0 {
                segments.push(OutputBuffer::Owned(Vec::new()));
            } else {
                let data: Vec<u8> = (0..(idx % 11) + 1)
                    .map(|j| ((idx * 13 + j) & 0xff) as u8)
                    .collect();
                expected_binary.extend_from_slice(&data);
                if idx % 2 == 0 {
                    segments.push(OutputBuffer::Owned(data));
                } else {
                    let mut padded = vec![0xAAu8; 3];
                    let start = padded.len();
                    padded.extend_from_slice(&data);
                    let end = padded.len();
                    padded.extend_from_slice(&[0xBBu8; 2]);
                    let shared = Arc::new(padded);
                    segments.push(
                        OutputBuffer::from_shared_range(shared, start, end).expect("valid range"),
                    );
                }
            }
        }
        let header_payload = json!({"model_name": "many_seg", "outputs": []});
        let resp = HttpResponse::binary_inference(200, "OK", &header_payload, segments);
        assert_eq!(
            resp.content_length(),
            Some(resp.body.len() + expected_binary.len())
        );

        let mut writer = ShortVectoredWriter {
            out: Vec::new(),
            max_bytes_per_call: 7,
            interrupt_every: 3,
            calls: 0,
            max_slices_seen: 0,
        };
        let ctx = RequestContext::generate();
        write_response_to(&mut writer, &resp, None, None, None, &ctx).expect("vectored write");
        assert!(writer.calls > 10, "expected many short writes");
        assert!(
            writer.max_slices_seen <= MAX_IO_SLICES,
            "exceeded MAX_IO_SLICES: {}",
            writer.max_slices_seen
        );

        let hdr_end = find_header_end(&writer.out).expect("header end");
        let head_str = std::str::from_utf8(&writer.out[..hdr_end]).expect("utf8 head");
        let body = &writer.out[hdr_end + 4..];
        let ihcl: usize = header_value(head_str, "Inference-Header-Content-Length")
            .expect("ihcl")
            .parse()
            .expect("ihcl usize");
        let cl: usize = header_value(head_str, "Content-Length")
            .expect("cl")
            .parse()
            .expect("cl usize");
        assert_eq!(ihcl, resp.body.len());
        assert_eq!(cl, resp.body.len() + expected_binary.len());
        assert_eq!(body.len(), cl);
        assert_eq!(&body[..ihcl], resp.body.as_slice());
        assert_eq!(&body[ihcl..], expected_binary.as_slice());

        // Zero-byte write must return WriteZero rather than looping forever.
        struct ZeroWriter;
        impl Write for ZeroWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Ok(0)
            }
            fn write_vectored(&mut self, _bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
                Ok(0)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut zero_writer = ZeroWriter;
        let err = write_all_vectored(&mut zero_writer, &[b"hello", b"world"])
            .expect_err("zero write must fail");
        assert_eq!(err.kind(), ErrorKind::WriteZero);
    }

    #[test]
    fn test_vectored_binary_responses_byte_for_byte_matrix() {
        fn send_and_parse_binary(
            addr: SocketAddr,
            model: &str,
            req_json: &Value,
        ) -> (u16, String, Value, Vec<u8>) {
            let body = serde_json::to_vec(req_json).expect("serialize req");
            let raw_req = format!(
                "POST /v2/models/{model}/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("read timeout");
            stream.write_all(raw_req.as_bytes()).expect("write head");
            stream.write_all(&body).expect("write body");
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).expect("read resp");

            let hdr_end = find_header_end(&raw).expect("hdr end");
            let head = String::from_utf8(raw[..hdr_end].to_vec()).expect("utf8 head");
            let status: u16 = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|s| s.parse().ok())
                .expect("status");
            let payload = &raw[hdr_end + 4..];
            let cl: usize = header_value(&head, "Content-Length")
                .expect("cl")
                .parse()
                .expect("cl usize");
            assert_eq!(payload.len(), cl);
            let ihcl: usize = header_value(&head, "Inference-Header-Content-Length")
                .expect("ihcl")
                .parse()
                .expect("ihcl usize");
            let json_hdr: Value = serde_json::from_slice(&payload[..ihcl]).expect("json hdr");
            let bin = payload[ihcl..].to_vec();
            (status, head, json_hdr, bin)
        }

        struct MatrixBackend {
            meta: ModelMetadataResponse,
            out_a_bytes: usize,
            out_b_bytes: usize,
            batched: bool,
        }

        impl MatrixBackend {
            fn new(name: &str, out_a_bytes: usize, out_b_bytes: usize, batched: bool) -> Self {
                let shape_in = if batched { vec![-1, 1] } else { vec![1] };
                let shape_a = if batched {
                    vec![-1, out_a_bytes as i64]
                } else {
                    vec![out_a_bytes as i64]
                };
                let shape_b = if batched {
                    vec![-1, out_b_bytes as i64]
                } else {
                    vec![out_b_bytes as i64]
                };
                Self {
                    meta: ModelMetadataResponse {
                        name: name.to_string(),
                        versions: vec!["1".to_string()],
                        platform: CASTFORGE_PLATFORM.to_string(),
                        inputs: vec![TensorMetadata {
                            name: "seed".to_string(),
                            datatype: "UINT8".to_string(),
                            shape: shape_in,
                        }],
                        outputs: vec![
                            TensorMetadata {
                                name: "out_a".to_string(),
                                datatype: "UINT8".to_string(),
                                shape: shape_a,
                            },
                            TensorMetadata {
                                name: "out_b".to_string(),
                                datatype: "UINT8".to_string(),
                                shape: shape_b,
                            },
                        ],
                    },
                    out_a_bytes,
                    out_b_bytes,
                    batched,
                }
            }

            fn pattern(seed: u8, salt: u8, len: usize) -> Vec<u8> {
                (0..len)
                    .map(|i| seed.wrapping_add(salt).wrapping_add((i & 0xff) as u8))
                    .collect()
            }
        }

        impl InferenceBackend for MatrixBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                &self.meta
            }

            fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
                let seed = inputs[0][0];
                Ok(vec![
                    Self::pattern(seed, 1, self.out_a_bytes),
                    Self::pattern(seed, 100, self.out_b_bytes),
                ])
            }

            fn supports_native_batching(&self) -> bool {
                self.batched
            }

            fn infer_batch(
                &self,
                inputs: &[Vec<u8>],
                batch_size: usize,
            ) -> Result<Vec<Vec<u8>>, String> {
                let mut a = Vec::with_capacity(self.out_a_bytes * batch_size);
                let mut b = Vec::with_capacity(self.out_b_bytes * batch_size);
                for &seed in &inputs[0] {
                    a.extend_from_slice(&Self::pattern(seed, 1, self.out_a_bytes));
                    b.extend_from_slice(&Self::pattern(seed, 100, self.out_b_bytes));
                }
                Ok(vec![a, b])
            }
        }

        // 1. Direct small (< 16 KiB): single-output, multi-output, and mixed JSON + binary.
        let small_backend = Arc::new(MatrixBackend::new("small_m", 64, 4, false));
        let small_srv = HttpServer::bind(
            HttpServerConfig {
                port: 0,
                workers: 2,
                ..HttpServerConfig::default()
            },
            small_backend,
        )
        .expect("bind small");
        let small_addr = small_srv.local_addr();
        let small_stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&small_stop);
        let small_handle = thread::spawn(move || small_srv.serve(stop_flag));

        // Single-output small binary.
        let (st, _, hdr, bin) = send_and_parse_binary(
            small_addr,
            "small_m",
            &json!({
                "inputs": [{"name": "seed", "shape": [1], "datatype": "UINT8", "data": [7]}],
                "outputs": [{"name": "out_a", "parameters": {"binary_data": true}}]
            }),
        );
        assert_eq!(st, 200);
        assert_eq!(hdr["outputs"][0]["parameters"]["binary_data_size"], 64);
        assert_eq!(bin, MatrixBackend::pattern(7, 1, 64));

        // Multi-output small binary.
        let (st, _, hdr, bin) = send_and_parse_binary(
            small_addr,
            "small_m",
            &json!({
                "parameters": {"binary_data_output": true},
                "inputs": [{"name": "seed", "shape": [1], "datatype": "UINT8", "data": [11]}]
            }),
        );
        assert_eq!(st, 200);
        assert_eq!(hdr["outputs"][0]["parameters"]["binary_data_size"], 64);
        assert_eq!(hdr["outputs"][1]["parameters"]["binary_data_size"], 4);
        let mut expected_multi = MatrixBackend::pattern(11, 1, 64);
        expected_multi.extend_from_slice(&MatrixBackend::pattern(11, 100, 4));
        assert_eq!(bin, expected_multi);

        // Mixed JSON (out_b) + binary (out_a).
        let (st, _, hdr, bin) = send_and_parse_binary(
            small_addr,
            "small_m",
            &json!({
                "inputs": [{"name": "seed", "shape": [1], "datatype": "UINT8", "data": [5]}],
                "outputs": [
                    {"name": "out_b", "parameters": {"binary_data": false}},
                    {"name": "out_a", "parameters": {"binary_data": true}}
                ]
            }),
        );
        assert_eq!(st, 200);
        assert_eq!(hdr["outputs"][0]["name"], "out_b");
        assert_eq!(
            hdr["outputs"][0]["data"],
            json!(MatrixBackend::pattern(5, 100, 4))
        );
        assert_eq!(hdr["outputs"][1]["name"], "out_a");
        assert_eq!(hdr["outputs"][1]["parameters"]["binary_data_size"], 64);
        assert_eq!(bin, MatrixBackend::pattern(5, 1, 64));

        small_stop.store(true, Ordering::Release);
        small_handle.join().expect("join small").expect("clean");

        // 2. Direct large (> 16 KiB) binary response.
        let large_a = 40 * 1024;
        let large_b = 24 * 1024;
        let large_backend = Arc::new(MatrixBackend::new("large_m", large_a, large_b, false));
        let large_srv = HttpServer::bind(
            HttpServerConfig {
                port: 0,
                workers: 2,
                ..HttpServerConfig::default()
            },
            large_backend,
        )
        .expect("bind large");
        let large_addr = large_srv.local_addr();
        let large_stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&large_stop);
        let large_handle = thread::spawn(move || large_srv.serve(stop_flag));

        let (st, _, hdr, bin) = send_and_parse_binary(
            large_addr,
            "large_m",
            &json!({
                "parameters": {"binary_data_output": true},
                "inputs": [{"name": "seed", "shape": [1], "datatype": "UINT8", "data": [19]}]
            }),
        );
        assert_eq!(st, 200);
        assert_eq!(hdr["outputs"][0]["parameters"]["binary_data_size"], large_a);
        assert_eq!(hdr["outputs"][1]["parameters"]["binary_data_size"], large_b);
        let mut expected_large = MatrixBackend::pattern(19, 1, large_a);
        expected_large.extend_from_slice(&MatrixBackend::pattern(19, 100, large_b));
        assert_eq!(bin, expected_large);

        large_stop.store(true, Ordering::Release);
        large_handle.join().expect("join large").expect("clean");

        // 3. Coalesced dynamic batch binary response across 3 concurrent clients.
        let batch_backend = Arc::new(MatrixBackend::new("batch_m", 128, 32, true));
        let batch_srv = HttpServer::bind(
            HttpServerConfig {
                port: 0,
                workers: 4,
                max_batch_size: Some(3),
                max_batch_delay: Some(Duration::from_millis(100)),
                ..HttpServerConfig::default()
            },
            batch_backend,
        )
        .expect("bind batch");
        let batch_addr = batch_srv.local_addr();
        let batch_stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&batch_stop);
        let batch_handle = thread::spawn(move || batch_srv.serve(stop_flag));

        let seeds = [3u8, 17u8, 42u8];
        let mut clients = Vec::new();
        for seed in seeds {
            clients.push(thread::spawn(move || {
                let (st, _, hdr, bin) = send_and_parse_binary(
                    batch_addr,
                    "batch_m",
                    &json!({
                        "parameters": {"binary_data_output": true},
                        "inputs": [{
                            "name": "seed",
                            "shape": [1, 1],
                            "datatype": "UINT8",
                            "data": [[seed]]
                        }]
                    }),
                );
                (seed, st, hdr, bin)
            }));
        }
        for c in clients {
            let (seed, st, hdr, bin) = c.join().expect("join client");
            assert_eq!(st, 200);
            assert_eq!(hdr["outputs"][0]["parameters"]["binary_data_size"], 128);
            assert_eq!(hdr["outputs"][1]["parameters"]["binary_data_size"], 32);
            let mut expected = MatrixBackend::pattern(seed, 1, 128);
            expected.extend_from_slice(&MatrixBackend::pattern(seed, 100, 32));
            assert_eq!(bin, expected);
        }

        batch_stop.store(true, Ordering::Release);
        batch_handle.join().expect("join batch").expect("clean");
    }

    #[test]
    fn test_model_config_endpoint_unversioned_versioned_errors_and_auth() {
        let mut backend = AddBackend::new();
        backend.metadata.versions = vec!["1".to_string(), "2".to_string()];
        let verifier = Arc::new(ApiKeyVerifier::new(["cfg-secret-key"]).expect("verifier"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(backend)).expect("bind server");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. GET /v2 advertises model_configuration.
        let (st, v2_meta) = send_raw_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        assert!(
            v2_meta["extensions"]
                .as_array()
                .expect("extensions array")
                .iter()
                .any(|ext| ext == KSERVE_EXT_MODEL_CONFIGURATION)
        );

        // 2. API key enforcement on unversioned and versioned /config routes.
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 401);
        let (st, _) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/1/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 401);

        let expected_config = json!({
            "name": "add_vec",
            "platform": "castforge",
            "max_batch_size": 0,
            "input": [
                { "name": "a", "data_type": "TYPE_FP32", "dims": [4] },
                { "name": "b", "data_type": "TYPE_FP32", "dims": [4] }
            ],
            "output": [
                { "name": "out", "data_type": "TYPE_FP32", "dims": [4] }
            ]
        });

        // 3. Unversioned and versioned /config succeed with valid API key.
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/config HTTP/1.1\r\nHost: localhost\r\n\
              Authorization: Bearer cfg-secret-key\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body, expected_config);
        assert!(body.get("dynamic_batching").is_none());

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/2/config HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: cfg-secret-key\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(body, expected_config);

        // 4. Missing model or missing version returns 404 Not Found.
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/unknown_model/config HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: cfg-secret-key\r\n\r\n",
        );
        assert_eq!(st, 404);
        assert!(
            body["error"]
                .as_str()
                .expect("error msg")
                .contains("unknown_model")
        );

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/add_vec/versions/99/config HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: cfg-secret-key\r\n\r\n",
        );
        assert_eq!(st, 404);
        assert!(body["error"].as_str().expect("error msg").contains("99"));

        // 5. Non-GET requests return 405 Method Not Allowed with Allow: GET.
        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"POST /v2/models/add_vec/config HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: cfg-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 405);
        assert_eq!(header_value(&head, "Allow"), Some("GET"));

        let (st, head, _) = send_raw_http_with_headers(
            addr,
            b"POST /v2/models/add_vec/versions/1/config HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: cfg-secret-key\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 405);
        assert_eq!(header_value(&head, "Allow"), Some("GET"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_model_config_endpoint_with_dynamic_batching_and_delay_clamping() {
        let backend: Arc<dyn InferenceBackend> = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_millis(5)),
            preferred_batch_sizes: vec![4, 2, 8, 4],
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend)).expect("bind server");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/dyn_model/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(
            body,
            json!({
                "name": "dyn_model",
                "platform": "castforge",
                "max_batch_size": 8,
                "input": [
                    { "name": "x", "data_type": "TYPE_FP32", "dims": [2] }
                ],
                "output": [
                    { "name": "y_double", "data_type": "TYPE_FP32", "dims": [2] },
                    { "name": "y_plus_one", "data_type": "TYPE_FP32", "dims": [2] }
                ],
                "dynamic_batching": {
                    "preferred_batch_size": [2, 4, 8],
                    "max_queue_delay_microseconds": 5000
                }
            })
        );

        let (st, ver_body) = send_raw_http(
            addr,
            b"GET /v2/models/dyn_model/versions/1/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(ver_body, body);

        // Verify Duration::as_micros() clamping to u64::MAX for native backends.
        let clamped = build_model_config_response(
            backend.metadata(),
            Some(&BatchCoordinatorConfig {
                max_batch_size: 4,
                max_batch_delay: Duration::MAX,
                preferred_batch_sizes: vec![2],
                max_queue_size: 16,
            }),
            true,
        );
        assert_eq!(
            clamped
                .dynamic_batching
                .expect("dynamic_batching present")
                .max_queue_delay_microseconds,
            u64::MAX
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_model_config_and_immediate_dispatch_for_non_native_backend() {
        let backend = Arc::new(SingleOnlyBatchBackend::new());
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(8),
            max_batch_delay: Some(Duration::from_millis(200)),
            preferred_batch_sizes: vec![2, 4, 8],
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind server");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. /config reports effective 0 delay and empty preferred_batch_size.
        let (st, body) = send_raw_http(
            addr,
            b"GET /v2/models/single_fallback/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(
            body,
            json!({
                "name": "single_fallback",
                "platform": "castforge",
                "max_batch_size": 8,
                "input": [
                    { "name": "x", "data_type": "TYPE_FP32", "dims": [2] }
                ],
                "output": [
                    { "name": "y", "data_type": "TYPE_FP32", "dims": [2] }
                ],
                "dynamic_batching": {
                    "preferred_batch_size": [],
                    "max_queue_delay_microseconds": 0
                }
            })
        );

        let (st, ver_body) = send_raw_http(
            addr,
            b"GET /v2/models/single_fallback/versions/1/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert_eq!(ver_body, body);

        // 2. Single request under idle load completes immediately without waiting 200ms.
        let started = Instant::now();
        let infer_body = r#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32",
            "data":[1.0,2.0]}]}"#;
        let (infer_st, _, infer_resp) = post_json_infer(addr, "single_fallback", infer_body);
        let elapsed = started.elapsed();
        assert_eq!(infer_st, 200);
        assert_eq!(infer_resp["outputs"][0]["data"], json!([11.0, 12.0]));
        assert!(
            elapsed < Duration::from_millis(100),
            "single HTTP request to non-native backend should bypass 200ms delay, took {elapsed:?}"
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    struct EmptyOutputsTestBackend {
        meta: ModelMetadataResponse,
    }

    impl EmptyOutputsTestBackend {
        fn new() -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: "empty_out_model".to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![1, 2],
                    }],
                    outputs: Vec::new(),
                },
            }
        }
    }

    impl InferenceBackend for EmptyOutputsTestBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn test_infer_preparation_failures_match_across_sync_and_batched_handlers() {
        let normal_backend: Arc<dyn InferenceBackend> = Arc::new(DynamicBatchTestBackend::new(-1));
        let empty_out_backend: Arc<dyn InferenceBackend> = Arc::new(EmptyOutputsTestBackend::new());
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::ZERO,
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared =
            BatchCoordinatorShared::<ParkedBatchRequest>::new(cfg, normal_backend.metadata())
                .expect("shared");
        let submitter = shared.new_submitter();

        let valid_body =
            br#"{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[1.0,2.0]}]}"#;
        let bad_input_body =
            br#"{"inputs":[{"name":"wrong","shape":[1,2],"datatype":"FP32","data":[1.0,2.0]}]}"#;

        struct PrepFailureCase<'a> {
            name: &'a str,
            body: &'a [u8],
            header_len: Option<usize>,
            backend: Arc<dyn InferenceBackend>,
            model_name: &'a str,
            expected_status: u16,
            expected_prom_status: &'a str,
            expected_compute_input_count: u64,
        }

        let cases = [
            PrepFailureCase {
                name: "header_bounds",
                body: b"{}",
                header_len: Some(100),
                backend: Arc::clone(&normal_backend),
                model_name: "dyn_model",
                expected_status: 400,
                expected_prom_status: "client_error",
                expected_compute_input_count: 0,
            },
            PrepFailureCase {
                name: "invalid_json",
                body: b"{not valid json",
                header_len: None,
                backend: Arc::clone(&normal_backend),
                model_name: "dyn_model",
                expected_status: 400,
                expected_prom_status: "client_error",
                expected_compute_input_count: 0,
            },
            PrepFailureCase {
                name: "invalid_inputs",
                body: bad_input_body,
                header_len: None,
                backend: Arc::clone(&normal_backend),
                model_name: "dyn_model",
                expected_status: 400,
                expected_prom_status: "client_error",
                expected_compute_input_count: 0,
            },
            PrepFailureCase {
                name: "empty_outputs",
                body: valid_body,
                header_len: None,
                backend: Arc::clone(&empty_out_backend),
                model_name: "empty_out_model",
                expected_status: 500,
                expected_prom_status: "server_error",
                expected_compute_input_count: 1,
            },
        ];

        for PrepFailureCase {
            name,
            body,
            header_len,
            backend,
            model_name,
            expected_status,
            expected_prom_status,
            expected_compute_input_count,
        } in cases
        {
            let sync_metrics = Arc::new(ServingMetrics::new(Arc::new(AtomicUsize::new(0))));
            let (sync_resp, _) = handle_infer_sync(
                body,
                header_len,
                backend.as_ref(),
                Some(model_name),
                Some("1"),
                Some(sync_metrics.as_ref()),
                Duration::ZERO,
            );

            let batched_metrics = Arc::new(ServingMetrics::new(Arc::new(AtomicUsize::new(0))));
            let mut conn_slot = None;
            let mut active_guard = None;
            let req_ctx = RequestContext::generate();
            let DispatchOutcome::Response {
                response: batched_resp,
                ..
            } = handle_infer_with_batching(
                body,
                header_len,
                false,
                None,
                &req_ctx,
                "POST",
                "/v2/models/test/infer",
                Instant::now(),
                &mut conn_slot,
                &mut active_guard,
                &backend,
                Some(&submitter),
                Some(model_name),
                Some("1"),
                Some(batched_metrics.as_ref()),
                Duration::ZERO,
            )
            else {
                panic!("case `{name}` must return an immediate error response");
            };

            assert_eq!(
                sync_resp.status, expected_status,
                "case `{name}` sync status"
            );
            assert_eq!(
                batched_resp.status, expected_status,
                "case `{name}` batched status"
            );
            assert_eq!(
                sync_resp.body, batched_resp.body,
                "case `{name}` response bodies must match"
            );

            let expected_prom_line = format!(
                "castforge_inference_requests_total{{model=\"{model_name}\",version=\"1\",\
                 status=\"{expected_prom_status}\"}} 1"
            );
            for (label, metrics) in [("sync", &sync_metrics), ("batched", &batched_metrics)] {
                let stats = metrics.kserve_model_stats(model_name, Some("1"));
                let inf_stats = &stats.model_stats[0].inference_stats;
                assert_eq!(
                    inf_stats.fail.count, 1,
                    "case `{name}` ({label}) fail count"
                );
                assert_eq!(
                    inf_stats.compute_input.count, expected_compute_input_count,
                    "case `{name}` ({label}) compute_input count"
                );
                let prom = metrics.render_prometheus();
                assert!(
                    prom.contains(&expected_prom_line),
                    "case `{name}` ({label}) missing `{expected_prom_line}` in:\n{prom}"
                );
            }
        }
    }

    fn gzip_compress(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).expect("gzip write");
        enc.finish().expect("gzip finish")
    }

    fn deflate_compress(data: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).expect("deflate write");
        enc.finish().expect("deflate finish")
    }

    fn gunzip_bytes(data: &[u8]) -> Vec<u8> {
        let mut dec = GzDecoder::new(data);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).expect("gunzip decode");
        out
    }

    fn inflate_bytes(data: &[u8]) -> Vec<u8> {
        let mut dec = ZlibDecoder::new(data);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).expect("deflate decode");
        out
    }

    #[test]
    fn test_accept_encoding_negotiation_and_q_values() {
        let select = |headers: &[&str]| {
            let mut prefs = AcceptEncodingPrefs::default();
            for h in headers {
                parse_accept_encoding_header(h, &mut prefs);
            }
            prefs.select()
        };

        assert_eq!(select(&[]), NegotiatedEncoding::Identity);
        assert_eq!(select(&["identity"]), NegotiatedEncoding::Identity);
        assert_eq!(select(&["br"]), NegotiatedEncoding::Identity);
        assert_eq!(select(&["gzip"]), NegotiatedEncoding::Gzip);
        assert_eq!(select(&["x-gzip"]), NegotiatedEncoding::Gzip);
        assert_eq!(select(&["deflate"]), NegotiatedEncoding::Deflate);
        assert_eq!(select(&["gzip, deflate"]), NegotiatedEncoding::Gzip);
        assert_eq!(
            select(&["gzip;q=0.5, deflate;q=0.9"]),
            NegotiatedEncoding::Deflate
        );
        assert_eq!(
            select(&["gzip;q=0.9, deflate;q=0.5"]),
            NegotiatedEncoding::Gzip
        );
        assert_eq!(select(&["gzip;q=0"]), NegotiatedEncoding::Identity);
        assert_eq!(
            select(&["gzip;q=0.0, deflate;q=0"]),
            NegotiatedEncoding::Identity
        );
        assert_eq!(select(&["gzip;q=0, deflate"]), NegotiatedEncoding::Deflate);
        assert_eq!(select(&["gzip;q=0, *"]), NegotiatedEncoding::Deflate);
        assert_eq!(select(&["*"]), NegotiatedEncoding::Gzip);
        assert_eq!(select(&["*;q=0"]), NegotiatedEncoding::NotAcceptable);
        assert_eq!(
            select(&["identity;q=0, gzip;q=0, deflate;q=0"]),
            NegotiatedEncoding::NotAcceptable
        );
        assert_eq!(select(&["identity;q=0"]), NegotiatedEncoding::NotAcceptable);
        assert_eq!(
            select(&["identity;q=0, br"]),
            NegotiatedEncoding::NotAcceptable
        );
        assert_eq!(
            select(&["gzip;q=0", "deflate;q=0.8"]),
            NegotiatedEncoding::Deflate
        );

        // Explicit identity quality values and tie-breaking.
        assert_eq!(
            select(&["identity;q=1.0, gzip;q=0.1"]),
            NegotiatedEncoding::Identity
        );
        assert_eq!(
            select(&["identity;q=0.5, gzip;q=0.5"]),
            NegotiatedEncoding::Identity
        );
        assert_eq!(
            select(&["identity;q=0.5, gzip;q=0.8"]),
            NegotiatedEncoding::Gzip
        );
        assert_eq!(
            select(&["identity;q=0.5, gzip;q=0.8, deflate;q=0.8"]),
            NegotiatedEncoding::Gzip
        );
        assert_eq!(
            select(&["gzip;q=0.1, deflate;q=0.1, *;q=0.8"]),
            NegotiatedEncoding::Identity
        );
        assert_eq!(select(&["gzip;q=0.5, *;q=0"]), NegotiatedEncoding::Gzip);

        // Duplicate directives retain the highest valid quality value.
        let mut prefs = AcceptEncodingPrefs::default();
        parse_accept_encoding_header("gzip;q=0.8, x-gzip;q=0.1", &mut prefs);
        assert_eq!(prefs.gzip_q, Some(800));
        assert_eq!(prefs.select(), NegotiatedEncoding::Gzip);

        assert_eq!(
            select(&["gzip;q=0.8, x-gzip;q=0.1, deflate;q=0.5"]),
            NegotiatedEncoding::Gzip
        );
        assert_eq!(
            select(&["deflate;q=0.9, deflate;q=0.2, gzip;q=0.5"]),
            NegotiatedEncoding::Deflate
        );
        assert_eq!(
            select(&["identity;q=0.9, identity;q=0.1, gzip;q=0.5"]),
            NegotiatedEncoding::Identity
        );
        assert_eq!(
            select(&["*;q=0.8, *;q=0, gzip;q=0.1, deflate;q=0.1"]),
            NegotiatedEncoding::Identity
        );
    }

    #[test]
    fn test_http_gzip_and_deflate_json_inference_and_q0_opt_out() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let large_id = format!("comp-json-1-{}", "x".repeat(MIN_COMPRESSION_BYTES));
        let payload = serde_json::to_vec(&json!({
            "id": large_id,
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        }))
        .expect("serialize payload");

        // 1. Gzip request + gzip response.
        let gz_body = gzip_compress(&payload);
        let mut req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Encoding: gzip\r\n\
             Accept-Encoding: gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            gz_body.len()
        )
        .into_bytes();
        req.extend_from_slice(&gz_body);
        let (st, head, resp_body) = send_raw_http_bytes(addr, &req);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Content-Encoding"), Some("gzip"));
        assert_eq!(header_value(&head, "Vary"), Some("Accept-Encoding"));
        assert_eq!(
            header_value(&head, "Content-Length").and_then(|v| v.parse::<usize>().ok()),
            Some(resp_body.len())
        );
        let decoded: Value =
            serde_json::from_slice(&gunzip_bytes(&resp_body)).expect("decoded gzip json");
        assert_eq!(decoded["id"], large_id);
        assert_eq!(
            decoded["outputs"][0]["data"],
            json!([11.0, 22.0, 33.0, 44.0])
        );

        // 2. x-gzip request + deflate response (via q weighting).
        let mut req_xgz = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Encoding: x-gzip\r\n\
             Accept-Encoding: gzip;q=0.4, deflate;q=0.9\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            gz_body.len()
        )
        .into_bytes();
        req_xgz.extend_from_slice(&gz_body);
        let (st, head, resp_body) = send_raw_http_bytes(addr, &req_xgz);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Content-Encoding"), Some("deflate"));
        assert_eq!(header_value(&head, "Vary"), Some("Accept-Encoding"));
        let decoded: Value =
            serde_json::from_slice(&inflate_bytes(&resp_body)).expect("decoded deflate json");
        assert_eq!(
            decoded["outputs"][0]["data"],
            json!([11.0, 22.0, 33.0, 44.0])
        );

        // 3. Deflate request + q=0 opt-out (uncompressed response still emits Vary on eligible
        // responses per RFC 9110 §12.5.5).
        let def_body = deflate_compress(&payload);
        let mut req_def = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Encoding: deflate\r\n\
             Accept-Encoding: gzip;q=0, deflate;q=0\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            def_body.len()
        )
        .into_bytes();
        req_def.extend_from_slice(&def_body);
        let (st, head, resp_body) = send_raw_http_bytes(addr, &req_def);
        assert_eq!(st, 200);
        assert!(header_value(&head, "Content-Encoding").is_none());
        assert_eq!(header_value(&head, "Vary"), Some("Accept-Encoding"));
        let decoded: Value = serde_json::from_slice(&resp_body).expect("plain json");
        assert_eq!(
            decoded["outputs"][0]["data"],
            json!([11.0, 22.0, 33.0, 44.0])
        );

        // 4. Identity request encoding works identically to uncompressed and emits Vary on
        // eligible responses.
        let mut req_id = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Encoding: identity\r\n\
             Accept-Encoding: identity;q=1.0, gzip;q=0.1\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
        .into_bytes();
        req_id.extend_from_slice(&payload);
        let (st, head, resp_body) = send_raw_http_bytes(addr, &req_id);
        assert_eq!(st, 200);
        assert!(header_value(&head, "Content-Encoding").is_none());
        assert_eq!(header_value(&head, "Vary"), Some("Accept-Encoding"));
        let decoded: Value = serde_json::from_slice(&resp_body).expect("identity json");
        assert_eq!(
            decoded["outputs"][0]["data"],
            json!([11.0, 22.0, 33.0, 44.0])
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_http_compressed_binary_inference_preserves_uncompressed_header_length() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Add repetitive whitespace inside the JSON header and a padded request ID so both the
        // request header and response exceed MIN_COMPRESSION_BYTES while the compressed request
        // body is strictly smaller than `Inference-Header-Content-Length`.
        let pad = " ".repeat(256);
        let bin_id = format!("bin-comp-{}", "b".repeat(MIN_COMPRESSION_BYTES));
        let json_header = format!(
            "{{\"id\":\"{bin_id}\",\"inputs\":[\
             {{\"name\":\"a\",\"shape\":[4],\"datatype\":\"FP32\",\
               \"parameters\":{{\"binary_data_size\":16}}}},\
             {{\"name\":\"b\",\"shape\":[4],\"datatype\":\"FP32\",\
               \"parameters\":{{\"binary_data_size\":16}}}}\
             ],\"outputs\":[{{\"name\":\"out\",\"parameters\":{{\"binary_data\":true}}}}]{pad}}}"
        );
        let mut raw_body = json_header.as_bytes().to_vec();
        let hdr_len = raw_body.len();
        for v in [1.5f32, 2.5, 3.5, 4.5, 10.0, 20.0, 30.0, 40.0] {
            raw_body.extend_from_slice(&v.to_le_bytes());
        }

        for (req_enc, resp_enc, compressed) in [
            ("gzip", "gzip", gzip_compress(&raw_body)),
            ("deflate", "deflate", deflate_compress(&raw_body)),
        ] {
            assert!(
                compressed.len() < hdr_len,
                "expected compressed {req_enc} len ({}) < Inference-Header-Content-Length \
                 ({hdr_len})",
                compressed.len()
            );
            let mut req = format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Type: application/octet-stream\r\n\
                 Content-Encoding: {req_enc}\r\n\
                 Accept-Encoding: {resp_enc}\r\n\
                 Inference-Header-Content-Length: {hdr_len}\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                compressed.len()
            )
            .into_bytes();
            req.extend_from_slice(&compressed);

            let (st, head, resp_wire) = send_raw_http_bytes(addr, &req);
            assert_eq!(st, 200, "binary {req_enc} failed: {head}");
            assert!(header_value(&head, "Content-Encoding").is_none());
            assert!(header_value(&head, "Vary").is_none());
            let resp_hdr_len: usize = header_value(&head, "Inference-Header-Content-Length")
                .expect("Inference-Header-Content-Length header")
                .parse()
                .expect("numeric header length");

            assert_eq!(resp_wire.len(), resp_hdr_len + 16);
            let resp_meta: Value =
                serde_json::from_slice(&resp_wire[..resp_hdr_len]).expect("response json hdr");
            assert_eq!(resp_meta["id"], bin_id);
            assert_eq!(
                resp_meta["outputs"][0]["parameters"]["binary_data_size"],
                16
            );
            let out_floats: Vec<f32> = resp_wire[resp_hdr_len..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert_eq!(out_floats, vec![11.5, 22.5, 33.5, 44.5]);
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_http_compression_vary_merging_cors_and_empty_204_skip() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            cors_allow_origin: Some("https://app.example.com".to_string()),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Eligible (>= 1024 B) compressed and uncompressed responses with specific CORS origin
        // merge Vary: Origin, Accept-Encoding.
        let cors_id = format!("cors-vary-{}", "v".repeat(MIN_COMPRESSION_BYTES));
        let infer_body = serde_json::to_vec(&json!({
            "id": cors_id,
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        }))
        .expect("serialize cors infer body");
        let mut cors_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nAccept-Encoding: gzip\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            infer_body.len()
        )
        .into_bytes();
        cors_req.extend_from_slice(&infer_body);
        let (st, head, body) = send_raw_http_bytes(addr, &cors_req);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Content-Encoding"), Some("gzip"));
        assert_eq!(header_value(&head, "Vary"), Some("Origin, Accept-Encoding"));
        let decoded: Value = serde_json::from_slice(&gunzip_bytes(&body)).expect("decoded infer");
        assert_eq!(decoded["id"], cors_id);

        let mut cors_plain_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            infer_body.len()
        )
        .into_bytes();
        cors_plain_req.extend_from_slice(&infer_body);
        let (st, head, body) = send_raw_http_bytes(addr, &cors_plain_req);
        assert_eq!(st, 200);
        assert!(header_value(&head, "Content-Encoding").is_none());
        assert_eq!(header_value(&head, "Vary"), Some("Origin, Accept-Encoding"));
        let decoded: Value = serde_json::from_slice(&body).expect("plain infer");
        assert_eq!(decoded["id"], cors_id);

        // 1b. Small (< 1024 B) response with specific CORS origin skips compression and emits
        // Vary: Origin without Accept-Encoding.
        let (st, head, body) = send_raw_http_bytes(
            addr,
            b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
              Accept-Encoding: gzip\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 200);
        assert!(body.len() < MIN_COMPRESSION_BYTES);
        assert!(header_value(&head, "Content-Encoding").is_none());
        assert_eq!(header_value(&head, "Vary"), Some("Origin"));
        let meta: Value = serde_json::from_slice(&body).expect("plain metadata");
        assert_eq!(meta["name"], "add_vec");

        // 2. Preflight 204 skips compression, keeps Vary: Origin, and allows Content-Encoding.
        let (st, head, body) = send_raw_http_bytes(
            addr,
            b"OPTIONS /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Accept-Encoding: gzip\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 204);
        assert!(body.is_empty());
        assert!(header_value(&head, "Content-Encoding").is_none());
        assert!(header_value(&head, "Content-Length").is_none());
        assert_eq!(header_value(&head, "Vary"), Some("Origin"));
        let allow_headers =
            header_value(&head, "Access-Control-Allow-Headers").expect("allow headers");
        assert!(
            allow_headers.contains("Content-Encoding"),
            "CORS_ALLOW_HEADERS must include Content-Encoding: {allow_headers}"
        );

        // 3. Empty non-204 response skips compression and omits Content-Encoding / Vary.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let loop_addr = listener.local_addr().expect("local addr");
        let mut client = TcpStream::connect(loop_addr).expect("connect loopback");
        let (mut server_stream, _) = listener.accept().expect("accept loopback");
        let empty_resp = HttpResponse::text(200, "OK", "text/plain", String::new());
        let ctx = RequestContext::generate();
        write_response(
            &mut server_stream,
            &empty_resp,
            None,
            None,
            Some(ResponseEncoding::Gzip),
            &ctx,
        )
        .expect("write empty");
        drop(server_stream);
        let mut raw = String::new();
        client.read_to_string(&mut raw).expect("read empty");
        assert!(header_value(&raw, "Content-Encoding").is_none());
        assert!(header_value(&raw, "Vary").is_none());
        assert_eq!(header_value(&raw, "Content-Length"), Some("0"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_http_compression_errors_415_corrupt_400_and_zip_bomb_413() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 1024,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Unsupported Content-Encoding -> 415 Unsupported Media Type.
        let (st, body) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Encoding: br\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(st, 415);
        assert!(body["error"].as_str().is_some());

        // 2. Stacked Content-Encoding (comma-separated and duplicate header) -> 415.
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Encoding: gzip, deflate\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(st, 415);

        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
              Content-Encoding: gzip\r\nContent-Encoding: deflate\r\n\
              Content-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(st, 415);

        // 3. Corrupt gzip and deflate bodies -> 400 Bad Request.
        for enc in ["gzip", "deflate"] {
            let req = format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Encoding: {enc}\r\nContent-Length: 12\r\n\
                 Connection: close\r\n\r\nnot-valid-zz"
            );
            let (st, body) = send_raw_http(addr, req.as_bytes());
            assert_eq!(st, 400, "corrupt {enc} must return 400, got {body}");
        }

        // 4. Zip bomb (tiny compressed payload expanding past max_body_bytes=1024) -> 413.
        let huge = vec![b'A'; 64 * 1024];
        for (enc, bomb) in [
            ("gzip", gzip_compress(&huge)),
            ("deflate", deflate_compress(&huge)),
        ] {
            assert!(
                bomb.len() < 512,
                "compressed {enc} zip bomb should fit well within wire max_body_bytes"
            );
            let mut req = format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Encoding: {enc}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                bomb.len()
            )
            .into_bytes();
            req.extend_from_slice(&bomb);
            let (st, body) = send_raw_http(addr, &req);
            assert_eq!(st, 413, "{enc} zip bomb must return 413, got {body}");
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_with_gzip_and_deflate_compression() {
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 4,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(50)),
            max_queue_size: 8,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, backend).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mk_payload = |id: &str, v: f32| {
            serde_json::to_vec(&json!({
                "id": id,
                "inputs": [{
                    "name": "x",
                    "shape": [1, 2],
                    "datatype": "FP32",
                    "data": [[v, v + 1.0]]
                }]
            }))
            .expect("serialize batch payload")
        };

        let gz_id = format!("batch-gz-{}", "a".repeat(MIN_COMPRESSION_BYTES));
        let def_id = format!("batch-def-{}", "b".repeat(MIN_COMPRESSION_BYTES));
        let gz_payload = gzip_compress(&mk_payload(&gz_id, 3.0));
        let def_payload = deflate_compress(&mk_payload(&def_id, 5.0));

        let h1 = thread::spawn(move || {
            let mut req = format!(
                "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Encoding: gzip\r\nAccept-Encoding: gzip\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                gz_payload.len()
            )
            .into_bytes();
            req.extend_from_slice(&gz_payload);
            send_raw_http_bytes(addr, &req)
        });
        let h2 = thread::spawn(move || {
            let mut req = format!(
                "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Encoding: deflate\r\nAccept-Encoding: deflate\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                def_payload.len()
            )
            .into_bytes();
            req.extend_from_slice(&def_payload);
            send_raw_http_bytes(addr, &req)
        });

        let (st1, head1, body1) = h1.join().expect("join gz batch req");
        assert_eq!(st1, 200);
        assert_eq!(header_value(&head1, "Content-Encoding"), Some("gzip"));
        assert_eq!(header_value(&head1, "Vary"), Some("Accept-Encoding"));
        let v1: Value = serde_json::from_slice(&gunzip_bytes(&body1)).expect("decode batch gz");
        assert_eq!(v1["id"], gz_id);
        assert_eq!(v1["outputs"][0]["data"], json!([6.0, 8.0]));

        let (st2, head2, body2) = h2.join().expect("join def batch req");
        assert_eq!(st2, 200);
        assert_eq!(header_value(&head2, "Content-Encoding"), Some("deflate"));
        assert_eq!(header_value(&head2, "Vary"), Some("Accept-Encoding"));
        let v2: Value = serde_json::from_slice(&inflate_bytes(&body2)).expect("decode batch def");
        assert_eq!(v2["id"], def_id);
        assert_eq!(v2["outputs"][0]["data"], json!([10.0, 12.0]));

        // Also verify dynamic batching honors identity preference with Vary on >= 1024B bodies
        // and skips compression/Vary on sub-threshold bodies.
        let id_pref_id = format!("batch-id-{}", "i".repeat(MIN_COMPRESSION_BYTES));
        let id_pref_payload = mk_payload(&id_pref_id, 7.0);
        let small_payload = mk_payload("batch-sm", 2.0);
        let h3 = thread::spawn(move || {
            let mut req = format!(
                "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Accept-Encoding: identity;q=1.0, gzip;q=0.1\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                id_pref_payload.len()
            )
            .into_bytes();
            req.extend_from_slice(&id_pref_payload);
            send_raw_http_bytes(addr, &req)
        });
        let h4 = thread::spawn(move || {
            let mut req = format!(
                "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Accept-Encoding: gzip\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                small_payload.len()
            )
            .into_bytes();
            req.extend_from_slice(&small_payload);
            send_raw_http_bytes(addr, &req)
        });

        let (st3, head3, body3) = h3.join().expect("join id batch req");
        assert_eq!(st3, 200);
        assert!(header_value(&head3, "Content-Encoding").is_none());
        assert_eq!(header_value(&head3, "Vary"), Some("Accept-Encoding"));
        let v3: Value = serde_json::from_slice(&body3).expect("decode batch id");
        assert_eq!(v3["id"], id_pref_id);
        assert_eq!(v3["outputs"][0]["data"], json!([14.0, 16.0]));

        let (st4, head4, body4) = h4.join().expect("join small batch req");
        assert_eq!(st4, 200);
        assert!(header_value(&head4, "Content-Encoding").is_none());
        assert!(header_value(&head4, "Vary").is_none());
        let v4: Value = serde_json::from_slice(&body4).expect("decode batch small");
        assert_eq!(v4["id"], "batch-sm");
        assert_eq!(v4["outputs"][0]["data"], json!([4.0, 6.0]));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join").expect("clean exit");
    }

    #[test]
    fn test_idle_parker_wakes_only_on_readiness_with_zero_periodic_polling() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let poll = Poll::new().expect("create poll");
        let waker = Arc::new(Waker::new(poll.registry(), IDLE_WAKE_TOKEN).expect("create waker"));
        let (idle_raw_tx, idle_rx) = mpsc::channel::<ParkedConnection>();
        let idle_tx = IdleParkerSender {
            tx: idle_raw_tx,
            waker: Arc::clone(&waker),
        };
        let (work_tx, work_rx) = mpsc::sync_channel::<ActiveConnection>(8);
        let tx_slot = Arc::new(Mutex::new(Some(work_tx)));
        let queued_count = Arc::new(AtomicUsize::new(0));
        let overload_slot = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let observer = Arc::new(IdleParkerObserver::default());

        let t_stop = Arc::clone(&stop);
        let t_tx_slot = Arc::clone(&tx_slot);
        let t_queued = Arc::clone(&queued_count);
        let t_overload = Arc::clone(&overload_slot);
        let t_observer = Arc::clone(&observer);
        let parker = thread::spawn(move || {
            run_idle_parker_inner(
                poll,
                idle_rx,
                &t_stop,
                &t_tx_slot,
                &t_queued,
                &t_overload,
                None,
                16,
                Some(&t_observer),
            );
        });

        let mut clients = Vec::new();
        for _ in 0..4 {
            let client = TcpStream::connect(addr).expect("connect client");
            client
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("client read timeout");
            let (server_side, _) = listener.accept().expect("accept");
            idle_tx
                .send(ParkedConnection {
                    stream: server_side,
                    requests_served: 1,
                    idle_deadline: Instant::now() + Duration::from_secs(5),
                })
                .expect("send parked conn");
            clients.push(client);
        }

        // Let the parker register all 4 sockets and enter poll.poll().
        thread::sleep(Duration::from_millis(30));
        let polls_before = observer.poll_returns.load(Ordering::Relaxed);
        let reads_before = observer.socket_reads.load(Ordering::Relaxed);
        assert_eq!(
            reads_before, 0,
            "idle sockets must not be read before client traffic arrives"
        );

        // Hold all 4 sockets idle for 150ms; OS readiness polling must perform zero wakeups.
        thread::sleep(Duration::from_millis(150));
        assert_eq!(
            observer.poll_returns.load(Ordering::Relaxed),
            polls_before,
            "idle parker must not wake periodically while sockets are idle"
        );
        assert_eq!(
            observer.socket_reads.load(Ordering::Relaxed),
            0,
            "idle parker must issue zero read() calls while sockets are idle"
        );

        // Trigger readiness on only one socket and verify immediate dispatch with exactly 1 read.
        let payload = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
        clients[2].write_all(payload).expect("write ready socket");
        let active = work_rx
            .recv_timeout(Duration::from_millis(250))
            .expect("ready socket dispatched promptly");
        assert_eq!(active.requests_served, 1);
        assert_eq!(active.conn_buf.unread(), payload);
        assert_eq!(
            observer.socket_reads.load(Ordering::Relaxed),
            1,
            "only the single ready socket should be read"
        );
        drop(active);

        stop.store(true, Ordering::Release);
        let _ = waker.wake();
        parker.join().expect("join parker");

        // Remaining parked sockets must be shut down cleanly on exit.
        let mut eof = [0u8; 8];
        for idx in [0, 1, 3] {
            assert_eq!(
                clients[idx].read(&mut eof).expect("read eof on shutdown"),
                0,
                "parked client {idx} should see clean EOF on parker shutdown"
            );
        }
    }

    #[test]
    fn test_idle_parker_expires_earliest_deadline_without_periodic_polling() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let poll = Poll::new().expect("create poll");
        let waker = Arc::new(Waker::new(poll.registry(), IDLE_WAKE_TOKEN).expect("create waker"));
        let (idle_raw_tx, idle_rx) = mpsc::channel::<ParkedConnection>();
        let idle_tx = IdleParkerSender {
            tx: idle_raw_tx,
            waker: Arc::clone(&waker),
        };
        let (work_tx, _work_rx) = mpsc::sync_channel::<ActiveConnection>(4);
        let tx_slot = Arc::new(Mutex::new(Some(work_tx)));
        let queued_count = Arc::new(AtomicUsize::new(0));
        let overload_slot = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let observer = Arc::new(IdleParkerObserver::default());

        let t_stop = Arc::clone(&stop);
        let t_tx_slot = Arc::clone(&tx_slot);
        let t_queued = Arc::clone(&queued_count);
        let t_overload = Arc::clone(&overload_slot);
        let t_observer = Arc::clone(&observer);
        let parker = thread::spawn(move || {
            run_idle_parker_inner(
                poll,
                idle_rx,
                &t_stop,
                &t_tx_slot,
                &t_queued,
                &t_overload,
                None,
                16,
                Some(&t_observer),
            );
        });

        let mut long_client = TcpStream::connect(addr).expect("connect long");
        let (long_server, _) = listener.accept().expect("accept long");
        let mut short_client = TcpStream::connect(addr).expect("connect short");
        short_client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("short read timeout");
        let (short_server, _) = listener.accept().expect("accept short");

        let now = Instant::now();
        // Park the longer deadline first, then the shorter deadline.
        idle_tx
            .send(ParkedConnection {
                stream: long_server,
                requests_served: 1,
                idle_deadline: now + Duration::from_secs(10),
            })
            .expect("park long");
        idle_tx
            .send(ParkedConnection {
                stream: short_server,
                requests_served: 1,
                idle_deadline: now + Duration::from_millis(80),
            })
            .expect("park short");

        let mut eof = [0u8; 8];
        let expired_start = Instant::now();
        assert_eq!(
            short_client.read(&mut eof).expect("read expired eof"),
            0,
            "shorter-deadline socket must close cleanly at its idle deadline"
        );
        assert!(
            expired_start.elapsed() < Duration::from_secs(1),
            "expiration took too long: {:?}",
            expired_start.elapsed()
        );
        assert_eq!(
            observer.socket_reads.load(Ordering::Relaxed),
            0,
            "deadline expiration must not poll sockets with read()"
        );
        assert!(
            observer.poll_returns.load(Ordering::Relaxed) <= 5,
            "unexpected periodic poll wakeups: {}",
            observer.poll_returns.load(Ordering::Relaxed)
        );

        stop.store(true, Ordering::Release);
        let _ = waker.wake();
        parker.join().expect("join parker");

        long_client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("long read timeout");
        assert_eq!(
            long_client.read(&mut eof).expect("read long eof"),
            0,
            "long-deadline socket should close cleanly on shutdown"
        );
    }

    #[test]
    fn test_idle_parker_shutdown_wakes_immediately_with_long_keep_alive_timeout() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            keep_alive_timeout: Some(Duration::from_secs(60)),
            max_keep_alive_requests: 10,
            max_idle_connections: 8,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write");
        let mut rx_buf = Vec::new();
        let (st, head, _) = read_one_http_response(&mut client, &mut rx_buf);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        // Ensure socket is parked with the 60s timeout before triggering shutdown.
        thread::sleep(Duration::from_millis(20));
        let shutdown_start = Instant::now();
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
        assert!(
            shutdown_start.elapsed() < Duration::from_secs(1),
            "shutdown should wake idle parker immediately, took {:?}",
            shutdown_start.elapsed()
        );

        let mut eof = [0u8; 8];
        assert_eq!(client.read(&mut eof).expect("read eof"), 0);
    }

    struct ConcurrentBarrierBackend {
        meta: ModelMetadataResponse,
        native_batch: bool,
        barrier: Arc<std::sync::Barrier>,
        active: AtomicUsize,
        peak_active: AtomicUsize,
        batch_sizes: Mutex<Vec<usize>>,
    }

    impl ConcurrentBarrierBackend {
        fn new(name: &str, native_batch: bool, parties: usize) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: name.to_string(),
                    versions: vec!["1".to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![-1, 2],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![-1, 2],
                    }],
                },
                native_batch,
                barrier: Arc::new(std::sync::Barrier::new(parties)),
                active: AtomicUsize::new(0),
                peak_active: AtomicUsize::new(0),
                batch_sizes: Mutex::new(Vec::new()),
            }
        }

        fn scale_bytes(inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
            let mut out = Vec::with_capacity(inputs[0].len());
            for &chunk in inputs[0].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&(v * 2.0).to_le_bytes());
            }
            vec![out]
        }
    }

    impl InferenceBackend for ConcurrentBarrierBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn supports_native_batching(&self) -> bool {
            self.native_batch
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak_active.fetch_max(cur, Ordering::AcqRel);
            self.barrier.wait();
            self.active.fetch_sub(1, Ordering::AcqRel);
            Ok(Self::scale_bytes(inputs))
        }

        fn infer_batch(
            &self,
            inputs: &[Vec<u8>],
            batch_size: usize,
        ) -> Result<Vec<Vec<u8>>, String> {
            if !self.native_batch {
                return self.infer(inputs);
            }
            self.batch_sizes
                .lock()
                .expect("lock batch_sizes")
                .push(batch_size);
            let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak_active.fetch_max(cur, Ordering::AcqRel);
            self.barrier.wait();
            self.active.fetch_sub(1, Ordering::AcqRel);
            Ok(Self::scale_bytes(inputs))
        }
    }

    #[test]
    fn test_dynamic_batching_non_native_backend_executes_concurrently() {
        let backend = Arc::new(ConcurrentBarrierBackend::new("non_native_conc", false, 2));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(50)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let client_barrier = Arc::new(std::sync::Barrier::new(2));
        let mut clients = Vec::new();
        for idx in 0..2usize {
            let b = Arc::clone(&client_barrier);
            clients.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                       "data":[{},{}]}}]}}"#,
                    (idx as f32) + 1.0,
                    (idx as f32) + 2.0
                );
                b.wait();
                post_json_infer(addr, "non_native_conc", &body)
            }));
        }

        for (idx, client) in clients.into_iter().enumerate() {
            let (st, _, resp) = client.join().expect("join client");
            assert_eq!(st, 200);
            let v0 = (idx as f32) + 1.0;
            let v1 = (idx as f32) + 2.0;
            assert_eq!(resp["outputs"][0]["data"], json!([v0 * 2.0, v1 * 2.0]));
        }
        assert!(
            backend.peak_active.load(Ordering::Acquire) >= 2,
            "expected >= 2 concurrent infer calls"
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_dynamic_batching_native_backend_executes_batches_concurrently() {
        let backend = Arc::new(ConcurrentBarrierBackend::new("native_conc", true, 2));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(2),
            max_batch_delay: Some(Duration::from_millis(200)),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::clone(&backend) as Arc<dyn InferenceBackend>)
            .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let client_barrier = Arc::new(std::sync::Barrier::new(4));
        let mut clients = Vec::new();
        for idx in 0..4usize {
            let b = Arc::clone(&client_barrier);
            clients.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"inputs":[{{"name":"x","shape":[1,2],"datatype":"FP32",
                       "data":[{},{}]}}]}}"#,
                    (idx as f32) + 1.0,
                    (idx as f32) + 2.0
                );
                b.wait();
                post_json_infer(addr, "native_conc", &body)
            }));
        }

        for (idx, client) in clients.into_iter().enumerate() {
            let (st, _, resp) = client.join().expect("join client");
            assert_eq!(st, 200);
            let v0 = (idx as f32) + 1.0;
            let v1 = (idx as f32) + 2.0;
            assert_eq!(resp["outputs"][0]["data"], json!([v0 * 2.0, v1 * 2.0]));
        }
        assert!(
            backend.peak_active.load(Ordering::Acquire) >= 2,
            "expected >= 2 concurrent infer_batch calls"
        );
        let recorded = backend.batch_sizes.lock().expect("lock").clone();
        assert_eq!(recorded, vec![2, 2]);

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_http_compressed_binary_inference_response() {
        let server = HttpServer::bind(
            HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 2,
                ..HttpServerConfig::default()
            },
            Arc::new(AddBackend::new()),
        )
        .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let payload = serde_json::to_vec(&json!({
            "id": format!("bin-out-{}", "z".repeat(200)),
            "parameters": { "binary_data_output": true },
            "inputs": [
                { "name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0] },
                { "name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0] }
            ]
        }))
        .expect("serialize request");
        let mut expected_binary = Vec::with_capacity(16);
        for v in [11.0f32, 22.0, 33.0, 44.0] {
            expected_binary.extend_from_slice(&v.to_le_bytes());
        }

        for enc in ["gzip", "deflate"] {
            let mut req = format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\n\
                 Host: localhost\r\n\
                 Content-Type: application/json\r\n\
                 Accept-Encoding: {enc}\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                payload.len()
            )
            .into_bytes();
            req.extend_from_slice(&payload);

            let mut stream = TcpStream::connect(addr).expect("connect");
            stream.write_all(&req).expect("write");
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).expect("read");

            let hdr_end = find_header_end(&raw).expect("header end");
            let head_str = std::str::from_utf8(&raw[..hdr_end]).expect("utf8 head");
            assert!(
                head_str.starts_with("HTTP/1.1 200 OK\r\n"),
                "unexpected status for {enc}: {head_str}"
            );
            assert!(header_value(head_str, "Content-Encoding").is_none());
            assert!(header_value(head_str, "Vary").is_none());

            let wire_body = &raw[hdr_end + 4..];
            let cl: usize = header_value(head_str, "Content-Length")
                .expect("Content-Length")
                .parse()
                .expect("Content-Length usize");
            assert_eq!(wire_body.len(), cl);

            let ihcl: usize = header_value(head_str, "Inference-Header-Content-Length")
                .expect("Inference-Header-Content-Length")
                .parse()
                .expect("ihcl usize");

            assert_eq!(wire_body.len(), ihcl + expected_binary.len());
            let header_json: Value =
                serde_json::from_slice(&wire_body[..ihcl]).expect("parse raw json header");
            assert_eq!(header_json["model_name"], "add_vec");
            assert_eq!(header_json["outputs"][0]["name"], "out");
            assert_eq!(
                header_json["outputs"][0]["parameters"]["binary_data_size"],
                16
            );
            assert_eq!(&wire_body[ihcl..], expected_binary.as_slice());
        }

        // Verify multi-segment SharedSlice binary responses (>= 1024 B) skip compression and
        // write directly through the zero-copy vectored path even with Accept-Encoding set.
        let mut shared_buf = vec![0xAAu8; 1];
        let seg0_bytes: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        let seg1_bytes: Vec<u8> = (0..1024u32).map(|i| ((i + 7) % 251) as u8).collect();
        shared_buf.extend_from_slice(&seg0_bytes);
        shared_buf.extend_from_slice(&seg1_bytes);
        shared_buf.push(0xBBu8);
        let shared = Arc::new(shared_buf);
        let segs = vec![
            OutputBuffer::from_shared_range(Arc::clone(&shared), 1, 1025).expect("seg 0"),
            OutputBuffer::from_shared_range(Arc::clone(&shared), 1025, 2049).expect("seg 1"),
        ];
        let header_payload = json!({"model_name": "shared_cmp", "outputs": []});
        let resp = HttpResponse::binary_inference(200, "OK", &header_payload, segs);
        assert!(resp.content_length().expect("content_length") >= MIN_COMPRESSION_BYTES);

        struct VectoredSliceSpy {
            out: Vec<u8>,
            max_slices_seen: usize,
        }
        impl Write for VectoredSliceSpy {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.out.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
                self.max_slices_seen = self.max_slices_seen.max(bufs.len());
                let mut written = 0;
                for b in bufs {
                    self.out.extend_from_slice(b);
                    written += b.len();
                }
                Ok(written)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let ctx = RequestContext::generate();
        for enc in [ResponseEncoding::Gzip, ResponseEncoding::Deflate] {
            let mut spy = VectoredSliceSpy {
                out: Vec::new(),
                max_slices_seen: 0,
            };
            write_response_to(&mut spy, &resp, None, None, Some(enc), &ctx).expect("write");
            // Vectored path passes [head, resp.body, seg0, seg1] (4 slices) instead of
            // flattening into a single compressed heap buffer (2 slices).
            assert_eq!(spy.max_slices_seen, 4);
            let hdr_end = find_header_end(&spy.out).expect("header end");
            let head_str = std::str::from_utf8(&spy.out[..hdr_end]).expect("utf8 head");
            assert!(header_value(head_str, "Content-Encoding").is_none());
            assert!(header_value(head_str, "Vary").is_none());
            let ihcl: usize = header_value(head_str, "Inference-Header-Content-Length")
                .expect("ihcl")
                .parse()
                .expect("ihcl usize");
            let cl: usize = header_value(head_str, "Content-Length")
                .expect("cl")
                .parse()
                .expect("cl usize");
            let wire_body = &spy.out[hdr_end + 4..];
            assert_eq!(cl, resp.body.len() + 2048);
            assert_eq!(wire_body.len(), cl);
            assert_eq!(&wire_body[..ihcl], resp.body.as_slice());
            assert_eq!(&wire_body[ihcl..ihcl + 1024], seg0_bytes.as_slice());
            assert_eq!(&wire_body[ihcl + 1024..], seg1_bytes.as_slice());
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_http_compression_threshold_content_type_and_health_gating() {
        let ctx = RequestContext::generate();
        // 1. Threshold boundary: 1023 bytes skips compression, 1024 bytes compresses
        // for both application/json and text/plain across gzip and deflate.
        for content_type in [
            "application/json",
            "text/plain; version=0.0.4; charset=utf-8",
        ] {
            let small_body = "a".repeat(MIN_COMPRESSION_BYTES - 1);
            let small_resp = HttpResponse::text(200, "OK", content_type, small_body.clone());
            for enc in [ResponseEncoding::Gzip, ResponseEncoding::Deflate] {
                let mut wire = Vec::new();
                write_response_to(&mut wire, &small_resp, None, None, Some(enc), &ctx)
                    .expect("write");
                let hdr_end = find_header_end(&wire).expect("header end");
                let head_str = std::str::from_utf8(&wire[..hdr_end]).expect("utf8 head");
                assert!(header_value(head_str, "Content-Encoding").is_none());
                assert!(header_value(head_str, "Vary").is_none());
                assert_eq!(
                    header_value(head_str, "Content-Length"),
                    Some((MIN_COMPRESSION_BYTES - 1).to_string().as_str())
                );
                assert_eq!(&wire[hdr_end + 4..], small_body.as_bytes());
            }
            let large_body = "b".repeat(MIN_COMPRESSION_BYTES);
            let large_resp = HttpResponse::text(200, "OK", content_type, large_body.clone());
            for (enc, enc_name) in [
                (ResponseEncoding::Gzip, "gzip"),
                (ResponseEncoding::Deflate, "deflate"),
            ] {
                let mut wire = Vec::new();
                write_response_to(&mut wire, &large_resp, None, None, Some(enc), &ctx)
                    .expect("write");
                let hdr_end = find_header_end(&wire).expect("header end");
                let head_str = std::str::from_utf8(&wire[..hdr_end]).expect("utf8 head");
                assert_eq!(header_value(head_str, "Content-Encoding"), Some(enc_name));
                assert_eq!(header_value(head_str, "Vary"), Some("Accept-Encoding"));
                let wire_body = &wire[hdr_end + 4..];
                assert_eq!(
                    header_value(head_str, "Content-Length").and_then(|v| v.parse::<usize>().ok()),
                    Some(wire_body.len())
                );
                let decoded = match enc {
                    ResponseEncoding::Gzip => gunzip_bytes(wire_body),
                    ResponseEncoding::Deflate => inflate_bytes(wire_body),
                };
                assert_eq!(decoded, large_body.as_bytes());
            }

            // Eligible uncompressed response still emits Vary: Accept-Encoding (RFC 9110 §12.5.5).
            let mut wire = Vec::new();
            write_response_to(
                &mut wire,
                &large_resp,
                None,
                Some("https://app.example.com"),
                None,
                &ctx,
            )
            .expect("write uncompressed eligible");
            let hdr_end = find_header_end(&wire).expect("header end");
            let head_str = std::str::from_utf8(&wire[..hdr_end]).expect("utf8 head");
            assert!(header_value(head_str, "Content-Encoding").is_none());
            assert_eq!(
                header_value(head_str, "Vary"),
                Some("Origin, Accept-Encoding")
            );
            assert_eq!(&wire[hdr_end + 4..], large_body.as_bytes());
        }

        // 2. Incompressible >= 1024-byte text/plain payload skips compressed output (inflation
        // guard) while still emitting Vary: Accept-Encoding.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut random_bytes = Vec::with_capacity(MIN_COMPRESSION_BYTES);
        for _ in 0..MIN_COMPRESSION_BYTES {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            random_bytes.push((state >> 56) as u8);
        }
        let incompressible = HttpResponse {
            status: 200,
            reason: "OK",
            content_type: "text/plain",
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: false,
            body: random_bytes.clone(),
            binary_payload: None,
        };
        for enc in [ResponseEncoding::Gzip, ResponseEncoding::Deflate] {
            let mut wire = Vec::new();
            write_response_to(&mut wire, &incompressible, None, None, Some(enc), &ctx)
                .expect("write incompressible");
            let hdr_end = find_header_end(&wire).expect("header end");
            let head_str = std::str::from_utf8(&wire[..hdr_end]).expect("utf8 head");
            assert!(
                header_value(head_str, "Content-Encoding").is_none(),
                "incompressible body should not be inflated for {enc:?}"
            );
            assert_eq!(header_value(head_str, "Vary"), Some("Accept-Encoding"));
            assert_eq!(&wire[hdr_end + 4..], random_bytes.as_slice());
        }

        // 3. application/octet-stream skips compression even when >= 1024 bytes and
        // binary_segments is empty.
        let octet_body = "c".repeat(MIN_COMPRESSION_BYTES * 2);
        let octet_resp =
            HttpResponse::text(200, "OK", "application/octet-stream", octet_body.clone());
        for enc in [ResponseEncoding::Gzip, ResponseEncoding::Deflate] {
            let mut wire = Vec::new();
            write_response_to(&mut wire, &octet_resp, None, None, Some(enc), &ctx).expect("write");
            let hdr_end = find_header_end(&wire).expect("header end");
            let head_str = std::str::from_utf8(&wire[..hdr_end]).expect("utf8 head");
            assert!(header_value(head_str, "Content-Encoding").is_none());
            assert!(header_value(head_str, "Vary").is_none());
            assert_eq!(&wire[hdr_end + 4..], octet_body.as_bytes());
        }

        // 4. Health and readiness probes with Accept-Encoding: gzip skip compression.
        let server = HttpServer::bind(
            HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 2,
                ..HttpServerConfig::default()
            },
            Arc::new(AddBackend::new()),
        )
        .expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        for path in ["/v2/health/live", "/v2/health/ready"] {
            let req = format!(
                "GET {path} HTTP/1.1\r\nHost: localhost\r\n\
                 Accept-Encoding: gzip, deflate\r\nConnection: close\r\n\r\n"
            );
            let (st, head, body) = send_raw_http_bytes(addr, req.as_bytes());
            assert_eq!(st, 200, "health {path} failed: {head}");
            assert!(header_value(&head, "Content-Encoding").is_none());
            assert!(header_value(&head, "Vary").is_none());
            assert_eq!(
                header_value(&head, "Content-Length").and_then(|v| v.parse::<usize>().ok()),
                Some(body.len())
            );
            let parsed: Value = serde_json::from_slice(&body).expect("uncompressed health json");
            assert!(parsed.is_object());
        }

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[derive(Clone, Default)]
    struct SharedLogBuffer(Arc<Mutex<Vec<u8>>>);

    impl SharedLogBuffer {
        fn new() -> Self {
            Self(Arc::new(Mutex::new(Vec::new())))
        }

        fn writer(&self) -> Arc<Mutex<dyn Write + Send>> {
            Arc::new(Mutex::new(self.clone()))
        }

        fn text(&self) -> String {
            let guard = self.0.lock().expect("lock log buffer");
            String::from_utf8(guard.clone()).expect("utf8 access logs")
        }
    }

    impl Write for SharedLogBuffer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut guard = self
                .0
                .lock()
                .map_err(|_| std::io::Error::other("shared log buffer mutex poisoned"))?;
            guard.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_read_http_request_correlation_headers_and_malformed_fallback() {
        fn parse_raw(raw: &str) -> ParsedRequest {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("local addr");
            let mut client = TcpStream::connect(addr).expect("connect");
            let (mut server, _) = listener.accept().expect("accept");
            client.write_all(raw.as_bytes()).expect("write raw req");
            drop(client);
            let mut conn_buf = ConnBuf::new();
            let mut timeout_state = ReadTimeoutState::default();
            read_http_request(
                &mut server,
                &mut conn_buf,
                None,
                false,
                DEFAULT_MAX_HEADER_BYTES,
                DEFAULT_MAX_BODY_BYTES,
                Duration::from_secs(2),
                &mut timeout_state,
            )
            .ok()
            .expect("parsed request")
        }

        // Case-insensitive valid headers are extracted and preserved.
        let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let req = parse_raw(&format!(
            "GET /v2 HTTP/1.1\r\nHost: localhost\r\nx-ReQuEsT-iD: gw-req-42\r\n\
             TrAcEpArEnT: {tp}\r\nTrAcEsTaTe: vendor1=abc\r\n\r\n"
        ));
        assert_eq!(req.request_context.request_id, "gw-req-42");
        assert_eq!(
            req.request_context.trace.trace_id,
            "4bf92f3577b34da6a3ce929d0e0e4736"
        );
        assert_eq!(
            req.request_context.trace.parent_span_id.as_deref(),
            Some("00f067aa0ba902b7")
        );
        assert_ne!(req.request_context.trace.span_id, "00f067aa0ba902b7");
        assert_eq!(
            req.request_context.trace.tracestate.as_deref(),
            Some("vendor1=abc")
        );

        // Malformed traceparent & invalid X-Request-Id fall back to fresh generated values and
        // drop tracestate.
        let bad = parse_raw(
            "GET /v2 HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: \x07bad\r\n\
             traceparent: 00-00000000000000000000000000000000-00f067aa0ba902b7-01\r\n\
             tracestate: vendor1=should_drop\r\n\r\n",
        );
        assert_ne!(bad.request_context.request_id, "\x07bad");
        assert!(crate::access_log::is_valid_request_id(
            &bad.request_context.request_id
        ));
        assert!(
            crate::access_log::parse_traceparent(&bad.request_context.trace.traceparent_header())
                .is_some()
        );
        assert!(bad.request_context.trace.tracestate.is_none());
    }

    fn send_raw_request(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream
            .write_all(request.as_bytes())
            .expect("write raw request");
        stream.flush().expect("flush raw request");
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).expect("read raw response");
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn test_correlation_headers_and_json_access_logs_across_routes_and_errors() {
        let secret_key = "sk-super-secret-do-not-log-999";
        let log_buf = SharedLogBuffer::new();
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_body_bytes: 256,
            cors_allow_origin: Some("https://console.example.com".to_string()),
            api_key_verifier: Some(Arc::new(
                ApiKeyVerifier::new([secret_key]).expect("verifier"),
            )),
            access_log_enabled: true,
            access_log_format: AccessLogFormat::Json,
            access_log_health: false,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new()))
            .expect("bind server")
            .with_access_log_writer(log_buf.writer());
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(shutdown_srv));

        // 1. Health and metrics probes return correlation headers but are omitted from logs.
        for probe in ["/v2/health/live", "/v2/health/ready", "/health", "/metrics"] {
            let raw = send_raw_request(
                addr,
                &format!("GET {probe} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
            );
            assert!(
                raw.starts_with("HTTP/1.1 200 OK\r\n"),
                "probe {probe}: {raw}"
            );
            assert!(header_value(&raw, "X-Request-Id").is_some());
            let tp = header_value(&raw, "traceparent").expect("traceparent on probe");
            assert!(crate::access_log::parse_traceparent(tp).is_some());
        }

        // 2. 204 CORS preflight emits X-Request-Id, traceparent, and updated CORS allow headers.
        let preflight_tp = "00-11111111111111111111111111111111-2222222222222222-01";
        let preflight = send_raw_request(
            addr,
            &format!(
                "OPTIONS /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Origin: https://console.example.com\r\n\
                 X-Request-Id: req-preflight-1\r\n\
                 traceparent: {preflight_tp}\r\n\
                 tracestate: gw=preflight\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(preflight.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert_eq!(
            header_value(&preflight, "X-Request-Id"),
            Some("req-preflight-1")
        );
        let preflight_out_tp = header_value(&preflight, "traceparent").expect("204 traceparent");
        let parsed_pre = crate::access_log::parse_traceparent(preflight_out_tp).expect("valid tp");
        assert_eq!(parsed_pre.trace_id, "11111111111111111111111111111111");
        assert_eq!(header_value(&preflight, "tracestate"), Some("gw=preflight"));
        let allow_hdrs =
            header_value(&preflight, "Access-Control-Allow-Headers").expect("allow headers");
        assert!(allow_hdrs.contains("X-Request-Id"));
        assert!(allow_hdrs.contains("traceparent"));
        assert!(allow_hdrs.contains("tracestate"));

        // 3. Direct inference with valid API key + incoming traceparent echoes correlation headers
        //    and logs model/version/latency/trace without leaking the API key.
        let infer_body = json!({
            "id": "body-id-1",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        })
        .to_string();
        let infer_tp = "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01";
        let infer_resp = send_raw_request(
            addr,
            &format!(
                "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                 Authorization: Bearer {secret_key}\r\n\
                 X-Request-Id: req-infer-1\r\n\
                 traceparent: {infer_tp}\r\n\
                 tracestate: vendor=infer\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n{infer_body}",
                infer_body.len()
            ),
        );
        assert!(
            infer_resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "{infer_resp}"
        );
        assert_eq!(
            header_value(&infer_resp, "X-Request-Id"),
            Some("req-infer-1")
        );
        let infer_out_tp = header_value(&infer_resp, "traceparent").expect("infer traceparent");
        let parsed_inf = crate::access_log::parse_traceparent(infer_out_tp).expect("valid tp");
        assert_eq!(parsed_inf.trace_id, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        assert_eq!(
            header_value(&infer_resp, "tracestate"),
            Some("vendor=infer")
        );
        let expose_hdrs =
            header_value(&infer_resp, "Access-Control-Expose-Headers").expect("expose headers");
        assert!(expose_hdrs.contains("X-Request-Id"));
        assert!(expose_hdrs.contains("traceparent"));
        assert!(expose_hdrs.contains("tracestate"));

        // 4. Early ReadRequestError responses (401 Unauthorized, 411 Length Required, 413 Too
        //    Large) all include X-Request-Id and valid traceparent.
        let unauth = send_raw_request(
            addr,
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             X-API-Key: wrong-secret-token-xyz\r\n\
             X-Request-Id: req-unauth-1\r\n\
             Content-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert_eq!(header_value(&unauth, "X-Request-Id"), Some("req-unauth-1"));
        assert!(
            crate::access_log::parse_traceparent(
                header_value(&unauth, "traceparent").expect("401 traceparent")
            )
            .is_some()
        );

        let len_req = send_raw_request(
            addr,
            "POST /v2 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(len_req.starts_with("HTTP/1.1 411 Length Required\r\n"));
        assert!(header_value(&len_req, "X-Request-Id").is_some());
        assert!(
            crate::access_log::parse_traceparent(
                header_value(&len_req, "traceparent").expect("411 traceparent")
            )
            .is_some()
        );

        let too_large = send_raw_request(
            addr,
            "POST /v2 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9999\r\n\
             Connection: close\r\n\r\n",
        );
        assert!(too_large.starts_with("HTTP/1.1 413 Payload Too Large\r\n"));
        assert!(header_value(&too_large, "X-Request-Id").is_some());
        assert!(
            crate::access_log::parse_traceparent(
                header_value(&too_large, "traceparent").expect("413 traceparent")
            )
            .is_some()
        );

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");

        let logs = log_buf.text();
        assert!(!logs.contains(secret_key), "API key leaked into access log");
        assert!(
            !logs.contains("wrong-secret-token-xyz"),
            "invalid API key leaked into access log"
        );
        let records: Vec<Value> = logs
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid JSON access log line"))
            .collect();
        // Probes omitted: expect 5 logged requests (OPTIONS, infer 200, 401, 411, 413).
        assert_eq!(records.len(), 5, "unexpected log records: {logs}");
        assert!(
            records.iter().all(|r| {
                let p = r["path"].as_str().unwrap_or("");
                !crate::access_log::is_health_or_metrics_path(p)
            }),
            "health/metrics probes must be omitted when access_log_health=false: {logs}"
        );
        let infer_rec = records
            .iter()
            .find(|r| r["request_id"] == "req-infer-1")
            .expect("infer access log record");
        assert_eq!(infer_rec["method"], "POST");
        assert_eq!(infer_rec["path"], "/v2/models/add_vec/infer");
        assert_eq!(infer_rec["status"], 200);
        assert_eq!(infer_rec["trace_id"], "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        assert_eq!(infer_rec["span_id"], parsed_inf.parent_id);
        assert_eq!(infer_rec["model"], "add_vec");
        assert_eq!(infer_rec["version"], "1");
        assert!(infer_rec["latency_ms"].as_f64().is_some());
        assert!(infer_rec["queue_wait_ms"].as_f64().is_some());
        assert!(infer_rec["inference_ms"].as_f64().is_some());
    }

    #[test]
    fn test_text_access_logs_with_health_enabled_and_dynamic_batching_correlation() {
        let log_buf = SharedLogBuffer::new();
        let backend = Arc::new(DynamicBatchTestBackend::new(-1));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            max_batch_size: Some(4),
            max_batch_delay: Some(Duration::from_millis(25)),
            preferred_batch_sizes: vec![2],
            access_log_enabled: true,
            access_log_format: AccessLogFormat::Text,
            access_log_health: true,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, backend)
            .expect("bind batched server")
            .with_access_log_writer(log_buf.writer());
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(shutdown_srv));

        // 1. Health endpoint is logged when access_log_health = true.
        let health = send_raw_request(
            addr,
            "GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\
             X-Request-Id: req-health-1\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK\r\n"));

        // 2. Two concurrent dynamic-batched requests retain distinct correlation headers and logs.
        let req1 = thread::spawn(move || {
            let body = json!({
                "id": "b1",
                "inputs": [{"name": "x", "shape": [1, 2], "datatype": "FP32",
                            "data": [1.0, 2.0]}]
            })
            .to_string();
            send_raw_request(
                addr,
                &format!(
                    "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                     X-Request-Id: batch-req-1\r\n\
                     traceparent: 00-11111111111111111111111111111111-1111111111111111-01\r\n\
                     tracestate: batch=one\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                ),
            )
        });
        let req2 = thread::spawn(move || {
            let body = json!({
                "id": "b2",
                "inputs": [{"name": "x", "shape": [1, 2], "datatype": "FP32",
                            "data": [5.0, 6.0]}]
            })
            .to_string();
            send_raw_request(
                addr,
                &format!(
                    "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: localhost\r\n\
                     X-Request-Id: batch-req-2\r\n\
                     traceparent: 00-22222222222222222222222222222222-2222222222222222-01\r\n\
                     tracestate: batch=two\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                ),
            )
        });

        let r1 = req1.join().expect("join req1");
        let r2 = req2.join().expect("join req2");
        assert!(r1.starts_with("HTTP/1.1 200 OK\r\n"), "{r1}");
        assert!(r2.starts_with("HTTP/1.1 200 OK\r\n"), "{r2}");
        assert_eq!(header_value(&r1, "X-Request-Id"), Some("batch-req-1"));
        assert_eq!(header_value(&r2, "X-Request-Id"), Some("batch-req-2"));
        assert_eq!(header_value(&r1, "tracestate"), Some("batch=one"));
        assert_eq!(header_value(&r2, "tracestate"), Some("batch=two"));
        let tp1 =
            crate::access_log::parse_traceparent(header_value(&r1, "traceparent").expect("r1 tp"))
                .expect("valid r1 tp");
        let tp2 =
            crate::access_log::parse_traceparent(header_value(&r2, "traceparent").expect("r2 tp"))
                .expect("valid r2 tp");
        assert_eq!(tp1.trace_id, "11111111111111111111111111111111");
        assert_eq!(tp2.trace_id, "22222222222222222222222222222222");

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");

        let logs = log_buf.text();
        let lines: Vec<&str> = logs.lines().collect();
        assert_eq!(lines.len(), 3, "expected 3 text log lines, got:\n{logs}");
        assert!(
            lines.iter().any(|l| {
                l.contains("GET /v2/health/live") && l.contains("request_id=req-health-1")
            }),
            "expected health probe text log:\n{logs}"
        );
        assert!(
            lines.iter().any(|l| {
                l.contains("POST /v2/models/dyn_model/infer")
                    && l.contains("request_id=batch-req-1")
                    && l.contains("trace_id=11111111111111111111111111111111")
                    && l.contains("model=dyn_model")
            }),
            "expected batch-req-1 text log:\n{logs}"
        );
        assert!(
            lines.iter().any(|l| {
                l.contains("POST /v2/models/dyn_model/infer")
                    && l.contains("request_id=batch-req-2")
                    && l.contains("trace_id=22222222222222222222222222222222")
                    && l.contains("model=dyn_model")
            }),
            "expected batch-req-2 text log:\n{logs}"
        );
    }

    #[test]
    fn test_http_406_not_acceptable_and_401_auth_precedence() {
        let verifier = Arc::new(ApiKeyVerifier::new(["sk-406-test"]).expect("verifier"));
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            api_key_verifier: Some(verifier),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Unauthenticated protected route with *;q=0 still returns 401 Unauthorized first.
        let (st, head, body) = send_raw_http_bytes(
            addr,
            b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
              Accept-Encoding: *;q=0\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st, 401, "auth must take precedence over 406: {head}");
        assert_eq!(header_value(&head, "WWW-Authenticate"), Some("Bearer"));
        let err_json: Value = serde_json::from_slice(&body).expect("401 json");
        assert!(err_json["error"].as_str().is_some());

        // 2. Authenticated request with *;q=0 returns 406 listing identity, gzip, deflate.
        let (st, head, body) = send_raw_http_bytes(
            addr,
            b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
              X-API-Key: sk-406-test\r\nAccept-Encoding: *;q=0\r\n\
              Connection: close\r\n\r\n",
        );
        assert_eq!(st, 406, "expected 406 for *;q=0: {head}");
        assert!(header_value(&head, "Content-Encoding").is_none());
        let err_json: Value = serde_json::from_slice(&body).expect("406 json");
        let err_msg = err_json["error"].as_str().expect("error string");
        assert!(err_msg.contains("identity"), "missing identity: {err_msg}");
        assert!(err_msg.contains("gzip"), "missing gzip: {err_msg}");
        assert!(err_msg.contains("deflate"), "missing deflate: {err_msg}");

        // 3. Unprotected route with identity;q=0, gzip;q=0, deflate;q=0 returns 406.
        let (st, _head, body) = send_raw_http_bytes(
            addr,
            b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\
              Accept-Encoding: identity;q=0, gzip;q=0, deflate;q=0\r\n\
              Connection: close\r\n\r\n",
        );
        assert_eq!(st, 406);
        let err_json: Value = serde_json::from_slice(&body).expect("406 json");
        let err_msg = err_json["error"].as_str().expect("error string");
        assert!(err_msg.contains("identity"));
        assert!(err_msg.contains("gzip"));
        assert!(err_msg.contains("deflate"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_compression_threshold_boundary_and_inflation_guard() {
        let ctx = RequestContext::generate();
        // 1. Sub-threshold (1023 bytes) skips compression and omits Vary: Accept-Encoding.
        let below = HttpResponse::text(
            200,
            "OK",
            "text/plain",
            "a".repeat(MIN_COMPRESSION_BYTES - 1),
        );
        let mut wire = Vec::new();
        write_response_to(
            &mut wire,
            &below,
            None,
            None,
            Some(ResponseEncoding::Gzip),
            &ctx,
        )
        .expect("write below");
        let hdr_end = find_header_end(&wire).expect("hdr_end");
        let head = std::str::from_utf8(&wire[..hdr_end]).expect("utf8");
        assert!(header_value(head, "Content-Encoding").is_none());
        assert!(header_value(head, "Vary").is_none());
        assert_eq!(&wire[hdr_end + 4..], below.body.as_slice());

        // 2. Exact threshold (1024 bytes) compresses and emits Vary: Accept-Encoding.
        let at_threshold =
            HttpResponse::text(200, "OK", "text/plain", "a".repeat(MIN_COMPRESSION_BYTES));
        let mut wire = Vec::new();
        write_response_to(
            &mut wire,
            &at_threshold,
            None,
            None,
            Some(ResponseEncoding::Gzip),
            &ctx,
        )
        .expect("write at threshold");
        let hdr_end = find_header_end(&wire).expect("hdr_end");
        let head = std::str::from_utf8(&wire[..hdr_end]).expect("utf8");
        assert_eq!(header_value(head, "Content-Encoding"), Some("gzip"));
        assert_eq!(header_value(head, "Vary"), Some("Accept-Encoding"));
        assert!(wire[hdr_end + 4..].len() < MIN_COMPRESSION_BYTES);

        // 3. Uncompressed response at threshold still emits Vary: Accept-Encoding (and Origin).
        let mut wire = Vec::new();
        write_response_to(
            &mut wire,
            &at_threshold,
            None,
            Some("https://app.example.com"),
            None,
            &ctx,
        )
        .expect("write uncompressed at threshold");
        let hdr_end = find_header_end(&wire).expect("hdr_end");
        let head = std::str::from_utf8(&wire[..hdr_end]).expect("utf8");
        assert!(header_value(head, "Content-Encoding").is_none());
        assert_eq!(header_value(head, "Vary"), Some("Origin, Accept-Encoding"));

        // 4. Incompressible >= 1024-byte text/plain body skips compressed output (no payload
        // inflation) while still emitting Vary: Accept-Encoding.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut random_bytes = Vec::with_capacity(MIN_COMPRESSION_BYTES);
        for _ in 0..MIN_COMPRESSION_BYTES {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            random_bytes.push((state >> 56) as u8);
        }
        let incompressible = HttpResponse {
            status: 200,
            reason: "OK",
            content_type: "text/plain",
            allow: None,
            retry_after_secs: None,
            www_authenticate: None,
            is_preflight: false,
            body: random_bytes.clone(),
            binary_payload: None,
        };
        for enc in [ResponseEncoding::Gzip, ResponseEncoding::Deflate] {
            let mut wire = Vec::new();
            write_response_to(&mut wire, &incompressible, None, None, Some(enc), &ctx)
                .expect("write incompressible");
            let hdr_end = find_header_end(&wire).expect("hdr_end");
            let head = std::str::from_utf8(&wire[..hdr_end]).expect("utf8");
            assert!(
                header_value(head, "Content-Encoding").is_none(),
                "incompressible body should not be inflated for {enc:?}"
            );
            assert_eq!(header_value(head, "Vary"), Some("Accept-Encoding"));
            assert_eq!(&wire[hdr_end + 4..], random_bytes.as_slice());
        }
    }

    #[test]
    fn test_dedicated_metrics_config_validation() {
        // metrics_port with metrics_enabled = false is rejected.
        let disabled_port = HttpServerConfig {
            metrics_enabled: false,
            metrics_port: Some(8002),
            ..HttpServerConfig::default()
        };
        assert!(disabled_port.validate().is_err());

        // metrics_host with metrics_enabled = false is rejected.
        let disabled_host = HttpServerConfig {
            metrics_enabled: false,
            metrics_host: Some("127.0.0.1".to_string()),
            ..HttpServerConfig::default()
        };
        assert!(disabled_host.validate().is_err());

        // metrics_host without metrics_port is rejected.
        let host_without_port = HttpServerConfig {
            metrics_host: Some("127.0.0.1".to_string()),
            metrics_port: None,
            ..HttpServerConfig::default()
        };
        assert!(host_without_port.validate().is_err());

        // Empty or whitespace-only metrics_host is rejected.
        let empty_host = HttpServerConfig {
            metrics_host: Some("   ".to_string()),
            metrics_port: Some(8002),
            ..HttpServerConfig::default()
        };
        assert!(empty_host.validate().is_err());

        // Identical primary and metrics bind address (non-zero ports) is rejected.
        let same_addr = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8080,
            metrics_host: None,
            metrics_port: Some(8080),
            ..HttpServerConfig::default()
        };
        assert!(same_addr.validate().is_err());

        // Normalized IPv6 match on the same non-zero port is rejected.
        let same_ipv6 = HttpServerConfig {
            host: "::1".to_string(),
            port: 8080,
            metrics_host: Some("[::1]".to_string()),
            metrics_port: Some(8080),
            ..HttpServerConfig::default()
        };
        assert!(same_ipv6.validate().is_err());

        // Ephemeral port 0 on both listeners is accepted.
        let both_ephemeral = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            metrics_host: None,
            metrics_port: Some(0),
            ..HttpServerConfig::default()
        };
        assert!(both_ephemeral.validate().is_ok());

        // Same port on a different host is accepted.
        let diff_host = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8080,
            metrics_host: Some("127.0.0.2".to_string()),
            metrics_port: Some(8080),
            ..HttpServerConfig::default()
        };
        assert!(diff_host.validate().is_ok());

        // Different port on the same host is accepted.
        let diff_port = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8080,
            metrics_host: None,
            metrics_port: Some(8002),
            ..HttpServerConfig::default()
        };
        assert!(diff_port.validate().is_ok());
    }

    #[test]
    fn test_dedicated_metrics_listener_isolates_metrics_and_preserves_stats() {
        let server = HttpServer::bind(
            HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 2,
                metrics_enabled: true,
                metrics_host: Some("127.0.0.1".to_string()),
                metrics_port: Some(0),
                ..HttpServerConfig::default()
            },
            Arc::new(AddBackend::new()),
        )
        .expect("bind server with dedicated metrics listener");

        let primary_addr = server.local_addr();
        let metrics_addr = server
            .metrics_local_addr()
            .expect("dedicated metrics_local_addr must be Some");
        assert_ne!(primary_addr, metrics_addr);

        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let send_raw = |addr: SocketAddr, req: &str| -> (String, String) {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream.write_all(req.as_bytes()).expect("write request");
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).expect("read response");
            let hdr_end = find_header_end(&raw).expect("header end");
            let head = std::str::from_utf8(&raw[..hdr_end])
                .expect("utf8 head")
                .to_string();
            let body = std::str::from_utf8(&raw[hdr_end + 4..])
                .expect("utf8 body")
                .to_string();
            (head, body)
        };

        // Run one inference request on the primary listener so metrics counters increment.
        let infer_body = serde_json::to_string(&json!({
            "inputs": [
                { "name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0] },
                { "name": "b", "shape": [4], "datatype": "FP32", "data": [5.0, 6.0, 7.0, 8.0] }
            ]
        }))
        .expect("serialize infer body");
        let infer_req = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {infer_body}",
            infer_body.len()
        );
        let (infer_head, _) = send_raw(primary_addr, &infer_req);
        assert!(
            infer_head.starts_with("HTTP/1.1 200 OK\r\n"),
            "expected 200 on inference: {infer_head}"
        );

        // Primary listener must no longer serve /metrics.
        let (primary_metrics_head, _) = send_raw(
            primary_addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            primary_metrics_head.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "expected 404 for /metrics on primary port: {primary_metrics_head}"
        );

        // Primary listener must retain KSERVE_EXT_STATISTICS in /v2 and /v2/models/*/stats.
        let (v2_head, v2_body) = send_raw(
            primary_addr,
            "GET /v2 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(v2_head.starts_with("HTTP/1.1 200 OK\r\n"));
        let v2_json: Value = serde_json::from_str(&v2_body).expect("parse /v2 json");
        let exts = v2_json["extensions"].as_array().expect("extensions array");
        assert!(
            exts.iter()
                .any(|v| v.as_str() == Some(KSERVE_EXT_STATISTICS)),
            "expected statistics extension in /v2: {v2_body}"
        );

        let (stats_head, stats_body) = send_raw(
            primary_addr,
            "GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            stats_head.starts_with("HTTP/1.1 200 OK\r\n"),
            "expected 200 on /v2/models/add_vec/stats: {stats_head}"
        );
        let stats_json: Value = serde_json::from_str(&stats_body).expect("parse stats json");
        assert_eq!(
            stats_json["model_stats"][0]["inference_stats"]["success"]["count"],
            1
        );

        // Dedicated metrics listener must serve GET /metrics with Prometheus output.
        let (metrics_head, metrics_body) = send_raw(
            metrics_addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            metrics_head.starts_with("HTTP/1.1 200 OK\r\n"),
            "expected 200 on dedicated /metrics: {metrics_head}"
        );
        assert_eq!(
            header_value(&metrics_head, "Content-Type"),
            Some(PROMETHEUS_CONTENT_TYPE)
        );
        assert!(
            metrics_body.contains("castforge_inference_requests_total"),
            "expected inference metrics on dedicated listener: {metrics_body}"
        );
        assert!(
            metrics_body.contains("model=\"add_vec\""),
            "expected add_vec label on dedicated listener: {metrics_body}"
        );

        // Non-GET on dedicated /metrics must return 405 Method Not Allowed.
        let (post_metrics_head, _) = send_raw(
            metrics_addr,
            "POST /metrics HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\
             Connection: close\r\n\r\n",
        );
        assert!(
            post_metrics_head.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "expected 405 on POST /metrics: {post_metrics_head}"
        );
        assert_eq!(header_value(&post_metrics_head, "Allow"), Some("GET"));

        // Non-/metrics paths on dedicated listener must return 404 Not Found.
        for path in ["/health", "/v2", "/v2/models/add_vec/stats"] {
            let req =
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let (head, _) = send_raw(metrics_addr, &req);
            assert!(
                head.starts_with("HTTP/1.1 404 Not Found\r\n"),
                "expected 404 for {path} on dedicated metrics listener: {head}"
            );
        }

        // Clean shutdown must wake and exit both listeners.
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_metrics_socket_timeouts_clamped() {
        assert_eq!(
            metrics_socket_timeouts(Duration::from_secs(30), Duration::from_secs(30)),
            (METRICS_MAX_READ_TIMEOUT, METRICS_MAX_WRITE_TIMEOUT)
        );
        assert_eq!(
            metrics_socket_timeouts(Duration::from_secs(10), Duration::from_secs(60)),
            (METRICS_MAX_READ_TIMEOUT, METRICS_MAX_WRITE_TIMEOUT)
        );
        assert_eq!(
            metrics_socket_timeouts(Duration::from_millis(250), Duration::from_secs(2)),
            (Duration::from_millis(250), Duration::from_secs(2))
        );
        assert!(METRICS_MAX_READ_TIMEOUT <= Duration::from_secs(5));
        assert!(METRICS_MAX_WRITE_TIMEOUT <= Duration::from_secs(5));
    }

    #[test]
    fn test_dedicated_metrics_listener_resists_slowloris_and_caps_body() {
        let server = HttpServer::bind(
            HttpServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 2,
                read_timeout: Duration::from_secs(30),
                write_timeout: Duration::from_secs(30),
                max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                metrics_enabled: true,
                metrics_host: Some("127.0.0.1".to_string()),
                metrics_port: Some(0),
                ..HttpServerConfig::default()
            },
            Arc::new(AddBackend::new()),
        )
        .expect("bind server with dedicated metrics listener");

        let metrics_addr = server
            .metrics_local_addr()
            .expect("dedicated metrics_local_addr must be Some");
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Open a Slowloris connection that stalls mid-header without completing \r\n\r\n.
        let mut slowloris = TcpStream::connect(metrics_addr).expect("connect slowloris");
        slowloris
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: loc")
            .expect("write partial headers");
        slowloris.flush().expect("flush partial headers");

        // A concurrent scrape must succeed promptly instead of stalling behind the Slowloris peer.
        let scrape_start = Instant::now();
        let mut scraper = TcpStream::connect(metrics_addr).expect("connect scraper");
        scraper
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set scraper timeout");
        scraper
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("write scrape");
        let mut scrape_raw = Vec::new();
        scraper.read_to_end(&mut scrape_raw).expect("read scrape");
        let scrape_head = std::str::from_utf8(
            &scrape_raw[..find_header_end(&scrape_raw).expect("scrape header end")],
        )
        .expect("utf8 scrape head");
        assert!(
            scrape_head.starts_with("HTTP/1.1 200 OK\r\n"),
            "expected 200 OK while slowloris is open: {scrape_head}"
        );
        assert!(
            scrape_start.elapsed() < Duration::from_secs(2),
            "scrape should not stall behind Slowloris connection"
        );

        // Unauthenticated non-empty bodies on the metrics listener must be rejected with 413
        // instead of inheriting inference's 16 MiB body cap.
        for req in [
            "POST /metrics HTTP/1.1\r\nHost: localhost\r\nContent-Length: 16\r\n\
             Connection: close\r\n\r\n0123456789abcdef",
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\
             Connection: close\r\n\r\nx",
            "POST /metrics HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\
             Connection: close\r\n\r\n4\r\ntest\r\n0\r\n\r\n",
        ] {
            let mut client = TcpStream::connect(metrics_addr).expect("connect body-cap client");
            client
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("set client timeout");
            client.write_all(req.as_bytes()).expect("write request");
            let mut raw = Vec::new();
            client.read_to_end(&mut raw).expect("read 413 response");
            let head = std::str::from_utf8(&raw[..find_header_end(&raw).expect("header end")])
                .expect("utf8 head");
            assert!(
                head.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
                "expected 413 for metrics body request, got: {head}"
            );
        }

        // Release Slowloris peer and verify clean shutdown.
        drop(slowloris);
        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_unversioned_and_all_models_stats_include_older_and_zero_traffic_versions() {
        let loader = Arc::new(InMemoryRepoLoader::new());
        loader.add(
            "canary",
            vec![
                ("1".to_string(), 2.0),
                ("2".to_string(), 4.0),
                ("10".to_string(), 10.0),
            ],
        );
        loader.add("idle_model", vec![("1".to_string(), 1.0)]);

        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn crate::registry::ModelLoader>,
        ));
        registry.load_model("canary").expect("load canary");
        registry.load_model("idle_model").expect("load idle_model");

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config, registry).expect("bind_registry");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Right after startup (zero traffic), /v2/models/stats lists every loaded (model, ver).
        let (st, startup_all) = send_raw_http(
            addr,
            b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let startup_entries = startup_all["model_stats"]
            .as_array()
            .expect("model_stats array");
        assert_eq!(startup_entries.len(), 4);
        assert_eq!(startup_entries[0]["name"], "canary");
        assert_eq!(startup_entries[0]["version"], "1");
        assert_eq!(startup_entries[0]["inference_count"], 0);
        assert_eq!(startup_entries[1]["name"], "canary");
        assert_eq!(startup_entries[1]["version"], "2");
        assert_eq!(startup_entries[1]["inference_count"], 0);
        assert_eq!(startup_entries[2]["name"], "canary");
        assert_eq!(startup_entries[2]["version"], "10");
        assert_eq!(startup_entries[2]["inference_count"], 0);
        assert_eq!(startup_entries[3]["name"], "idle_model");
        assert_eq!(startup_entries[3]["version"], "1");
        assert_eq!(startup_entries[3]["inference_count"], 0);

        // 2. Send traffic only to older version 1 of `canary` and to `idle_model`.
        let infer_body =
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"FP32","data":[1.0,2.0]}]}"#;
        let req_v1 = format!(
            "POST /v2/models/canary/versions/1/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let (st, _) = send_raw_http(addr, req_v1.as_bytes());
        assert_eq!(st, 200);

        let req_idle = format!(
            "POST /v2/models/idle_model/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{infer_body}",
            infer_body.len()
        );
        let (st, _) = send_raw_http(addr, req_idle.as_bytes());
        assert_eq!(st, 200);

        // 3. Unversioned GET /v2/models/canary/stats returns all 3 loaded versions in numeric
        //    order, including traffic on older v1 and zero-traffic v2 and v10.
        let (st, canary_stats) = send_raw_http(
            addr,
            b"GET /v2/models/canary/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let canary_entries = canary_stats["model_stats"]
            .as_array()
            .expect("canary model_stats array");
        assert_eq!(canary_entries.len(), 3);
        assert_eq!(canary_entries[0]["version"], "1");
        assert_eq!(canary_entries[0]["inference_count"], 1);
        assert_eq!(canary_entries[1]["version"], "2");
        assert_eq!(canary_entries[1]["inference_count"], 0);
        assert_eq!(canary_entries[2]["version"], "10");
        assert_eq!(canary_entries[2]["inference_count"], 0);

        // 4. Versioned GET /v2/models/canary/versions/2/stats still returns only version 2.
        let (st, v2_only) = send_raw_http(
            addr,
            b"GET /v2/models/canary/versions/2/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let v2_entries = v2_only["model_stats"]
            .as_array()
            .expect("v2 model_stats array");
        assert_eq!(v2_entries.len(), 1);
        assert_eq!(v2_entries[0]["version"], "2");
        assert_eq!(v2_entries[0]["inference_count"], 0);

        // 5. Unloading `idle_model` removes it from GET /v2/models/stats despite prior traffic.
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/idle_model/unload HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 200);

        let (st, after_unload) = send_raw_http(
            addr,
            b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(st, 200);
        let after_entries = after_unload["model_stats"]
            .as_array()
            .expect("after unload model_stats array");
        assert_eq!(after_entries.len(), 3);
        assert!(after_entries.iter().all(|e| e["name"] == "canary"));

        shutdown.store(true, Ordering::Release);
        handle.join().expect("join server").expect("clean exit");
    }

    #[test]
    fn test_http_repository_index_surfaces_reload_failure_reasons_on_ready_entries() {
        use crate::registry::{
            ModelFingerprint, ModelLoadOutcome, ModelLoader, VersionFingerprint,
        };
        use std::collections::BTreeMap;

        type ReloadStateEntry = (
            ModelFingerprint,
            Result<(Vec<(String, f32)>, Vec<(String, String)>), String>,
        );

        struct ReloadableTestLoader {
            state: Mutex<HashMap<String, ReloadStateEntry>>,
        }

        impl ReloadableTestLoader {
            fn new() -> Self {
                Self {
                    state: Mutex::new(HashMap::new()),
                }
            }

            fn version_fp(version: &str, artifact_len: u64) -> VersionFingerprint {
                VersionFingerprint {
                    version: version.to_string(),
                    artifact_name: format!("lib{version}.so"),
                    artifact_len: Some(artifact_len),
                    artifact_modified: None,
                    sidecar_len: None,
                    sidecar_modified: None,
                    artifacts: Vec::new(),
                }
            }

            fn set_partial(
                &self,
                name: &str,
                fp: ModelFingerprint,
                loaded: Vec<(&str, f32)>,
                failed: Vec<(&str, &str)>,
            ) {
                self.state.lock().expect("lock state").insert(
                    name.to_string(),
                    (
                        fp,
                        Ok((
                            loaded
                                .into_iter()
                                .map(|(v, s)| (v.to_string(), s))
                                .collect(),
                            failed
                                .into_iter()
                                .map(|(v, r)| (v.to_string(), r.to_string()))
                                .collect(),
                        )),
                    ),
                );
            }

            fn set_model_err(&self, name: &str, fp: ModelFingerprint, err: &str) {
                self.state
                    .lock()
                    .expect("lock state")
                    .insert(name.to_string(), (fp, Err(err.to_string())));
            }
        }

        impl ModelLoader for ReloadableTestLoader {
            fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
                let guard = self.state.lock().expect("lock state");
                let mut out = Vec::new();
                for (name, (fp, _)) in guard.iter() {
                    for ver in &fp.versions {
                        out.push((name.clone(), ver.version.clone()));
                    }
                }
                Ok(out)
            }

            fn load_model(
                &self,
                model_name: &str,
            ) -> ServingResult<Vec<crate::registry::LoadedModelVersion>> {
                Ok(self.load_model_versions(model_name)?.loaded)
            }

            fn load_model_versions(&self, model_name: &str) -> ServingResult<ModelLoadOutcome> {
                let guard = self.state.lock().expect("lock state");
                let Some((_, result)) = guard.get(model_name) else {
                    return Err(ServingError::not_found(format!(
                        "model `{model_name}` not found"
                    )));
                };
                match result {
                    Ok((loaded, failed)) => {
                        let loaded_vers = loaded
                            .iter()
                            .map(|(ver, scale)| crate::registry::LoadedModelVersion {
                                version: ver.clone(),
                                backend: Arc::new(TaggedScaleBackend::new(model_name, ver, *scale)),
                            })
                            .collect();
                        let failed_versions: BTreeMap<String, String> =
                            failed.iter().cloned().collect();
                        Ok(ModelLoadOutcome {
                            loaded: loaded_vers,
                            failed_versions,
                        })
                    }
                    Err(msg) => Err(ServingError::invalid_arg(msg.clone())),
                }
            }

            fn discover_model_fingerprints(
                &self,
            ) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
                let guard = self.state.lock().expect("lock state");
                Ok(guard
                    .iter()
                    .map(|(name, (fp, _))| (name.clone(), fp.clone()))
                    .collect())
            }
        }

        let query_index = |addr: SocketAddr, ready_only: bool| -> Vec<Value> {
            let (st, body) = if ready_only {
                let payload = r#"{"ready":true}"#;
                let req = format!(
                    "POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\n\
                     Content-Length: {}\r\n\r\n{payload}",
                    payload.len()
                );
                send_raw_http(addr, req.as_bytes())
            } else {
                send_raw_http(
                    addr,
                    b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\n\
                      Content-Length: 0\r\n\r\n",
                )
            };
            assert_eq!(st, 200);
            body.as_array().expect("index JSON array").clone()
        };

        // --- Part 1: Explicit mode partial, zero-valid, model-level failures & recovery ---
        let exp_loader = Arc::new(ReloadableTestLoader::new());
        let fp_init = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 100),
                ReloadableTestLoader::version_fp("2", 200),
            ],
        };
        exp_loader.set_partial("scaler", fp_init, vec![("1", 1.0), ("2", 2.0)], vec![]);

        let exp_registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&exp_loader) as Arc<dyn ModelLoader>,
        ));
        exp_registry.load_model("scaler").expect("initial load");

        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind_registry(config.clone(), Arc::clone(&exp_registry))
            .expect("bind explicit server");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // Partial reload failure: v1 updates cleanly, v2 fails and is preserved.
        let fp_partial = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 150),
                ReloadableTestLoader::version_fp("2", 250),
            ],
        };
        exp_loader.set_partial(
            "scaler",
            fp_partial,
            vec![("1", 1.5)],
            vec![("2", "corrupt_so on v2")],
        );
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/scaler/load HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 400);

        for ready_only in [false, true] {
            let entries = query_index(addr, ready_only);
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0]["version"], "1");
            assert_eq!(entries[0]["state"], "READY");
            assert!(entries[0].get("reason").is_none());
            assert_eq!(entries[1]["version"], "2");
            assert_eq!(entries[1]["state"], "READY");
            let reason = entries[1]["reason"]
                .as_str()
                .expect("READY v2 must include serialized reason");
            assert!(reason.contains("reload failed"));
            assert!(reason.contains("preserving active version"));
            assert!(reason.contains("corrupt_so on v2"));
        }

        // Model-level reload error on active model surfaces on all preserved READY versions.
        let fp_model_err = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 160),
                ReloadableTestLoader::version_fp("2", 260),
            ],
        };
        exp_loader.set_model_err("scaler", fp_model_err, "repo_read_failed");
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/scaler/load HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 400);

        for ready_only in [false, true] {
            let entries = query_index(addr, ready_only);
            assert_eq!(entries.len(), 2);
            for entry in &entries {
                assert_eq!(entry["state"], "READY");
                let reason = entry["reason"]
                    .as_str()
                    .expect("preserved READY version must include model-level reason");
                assert!(reason.contains("reload failed"));
                assert!(reason.contains("repo_read_failed"));
            }
        }

        // Healthy reload clears reason to omitted in JSON.
        let fp_recovered = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 170),
                ReloadableTestLoader::version_fp("2", 270),
            ],
        };
        exp_loader.set_partial("scaler", fp_recovered, vec![("1", 1.5), ("2", 2.5)], vec![]);
        let (st, _) = send_raw_http(
            addr,
            b"POST /v2/repository/models/scaler/load HTTP/1.1\r\nHost: localhost\r\n\
              Content-Length: 0\r\n\r\n",
        );
        assert_eq!(st, 200);

        for ready_only in [false, true] {
            let entries = query_index(addr, ready_only);
            assert_eq!(entries.len(), 2);
            assert!(
                entries
                    .iter()
                    .all(|e| e["state"] == "READY" && e.get("reason").is_none())
            );
        }

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join explicit server")
            .expect("clean exit");

        // --- Part 2: Poll mode partial reload failure, cached tick, and rollback ---
        let poll_loader = Arc::new(ReloadableTestLoader::new());
        let fp_poll_init = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 100),
                ReloadableTestLoader::version_fp("2", 200),
            ],
        };
        poll_loader.set_partial(
            "scaler",
            fp_poll_init.clone(),
            vec![("1", 1.0), ("2", 2.0)],
            vec![],
        );

        let poll_registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&poll_loader) as Arc<dyn ModelLoader>,
        ));
        poll_registry.reconcile_repository().expect("initial poll");

        let poll_server = HttpServer::bind_registry(config, Arc::clone(&poll_registry))
            .expect("bind poll server");
        let poll_addr = poll_server.local_addr();
        let poll_shutdown = Arc::new(AtomicBool::new(false));
        let poll_stop = Arc::clone(&poll_shutdown);
        let poll_handle = thread::spawn(move || poll_server.serve(poll_stop));

        // Break v2 while keeping v1 healthy.
        let fp_poll_broken = ModelFingerprint {
            versions: vec![
                ReloadableTestLoader::version_fp("1", 100),
                ReloadableTestLoader::version_fp("2", 250),
            ],
        };
        poll_loader.set_partial(
            "scaler",
            fp_poll_broken,
            vec![("1", 1.0)],
            vec![("2", "bad_checksum on v2")],
        );
        let r_fail = poll_registry.reconcile_repository().expect("poll fail");
        assert_eq!(r_fail.failed.len(), 1);

        // Subsequent unchanged poll tick caches failed fingerprint but preserves index reason.
        let r_cached = poll_registry.reconcile_repository().expect("poll cached");
        assert_eq!(r_cached.unchanged, vec!["scaler"]);
        assert!(r_cached.failed.is_empty());

        for ready_only in [false, true] {
            let entries = query_index(poll_addr, ready_only);
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0]["version"], "1");
            assert_eq!(entries[0]["state"], "READY");
            assert!(entries[0].get("reason").is_none());
            assert_eq!(entries[1]["version"], "2");
            assert_eq!(entries[1]["state"], "READY");
            let reason = entries[1]["reason"]
                .as_str()
                .expect("preserved READY v2 must expose poll reload failure reason");
            assert!(reason.contains("reload failed"));
            assert!(reason.contains("bad_checksum on v2"));
        }

        // Rollback v2 to its prior healthy fingerprint clears reason on HTTP index.
        poll_loader.set_partial("scaler", fp_poll_init, vec![("1", 1.0), ("2", 2.0)], vec![]);
        let r_rollback = poll_registry.reconcile_repository().expect("poll rollback");
        assert_eq!(r_rollback.unchanged, vec!["scaler"]);
        for ready_only in [false, true] {
            let entries = query_index(poll_addr, ready_only);
            assert_eq!(entries.len(), 2);
            assert!(
                entries
                    .iter()
                    .all(|e| e["state"] == "READY" && e.get("reason").is_none())
            );
        }

        poll_shutdown.store(true, Ordering::Release);
        poll_handle
            .join()
            .expect("join poll server")
            .expect("clean exit");
    }
}
