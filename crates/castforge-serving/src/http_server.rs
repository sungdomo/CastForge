//! Minimal pure-Rust HTTP/1.1 KServe Open Inference Protocol v2 server with a bounded worker
//! thread pool, request body caps, header read timeouts, and graceful shutdown.

use crate::protocol::{
    CASTFORGE_PLATFORM, ErrorResponse, HealthLiveResponse, HealthReadyResponse, InferenceRequest,
    InferenceResponse, KSERVE_DATATYPE_FP32, KServeDataType, LegacyHealthResponse,
    ModelMetadataResponse, ResponseOutput, ServerMetadataResponse, validate_and_extract_inputs,
};
use crate::{ServingError, ServingResult};
use serde::Serialize;
use std::collections::HashSet;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Default maximum HTTP request body size (`16 MiB`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum HTTP request header block size (`64 KiB`).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 64 * 1024;

/// Default read timeout for receiving HTTP headers and body bytes.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Default write timeout for flushing HTTP responses.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Default idle timeout for persistent HTTP/1.1 keep-alive connections (`5s`).
pub const DEFAULT_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum number of HTTP requests served over a single keep-alive connection.
pub const DEFAULT_MAX_KEEP_ALIVE_REQUESTS: usize = 100;

/// Default `Access-Control-Allow-Origin` header value (`"*"`).
pub const DEFAULT_CORS_ALLOW_ORIGIN: &str = "*";

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(15);
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(50);
const OVERLOAD_WRITE_TIMEOUT: Duration = Duration::from_millis(50);
const MAX_INITIAL_BODY_ALLOC: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 1024;
const CORS_ALLOW_METHODS: &str = "GET, POST, OPTIONS";
const CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization";

fn format_bind_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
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
        let out_f32 = self.infer_f32(&f32_inputs)?;
        let mut out_bytes = Vec::with_capacity(out_f32.len() * 4);
        for v in out_f32 {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(vec![out_bytes])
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
    /// Idle timeout for persistent HTTP/1.1 keep-alive connections (`Duration::ZERO` disables
    /// keep-alive).
    pub keep_alive_timeout: Duration,
    /// Maximum number of requests served on a single persistent connection (must be `>= 1`).
    pub max_keep_alive_requests: usize,
    /// Optional `Access-Control-Allow-Origin` value (`Some("*")` by default; `None` disables CORS
    /// headers and `OPTIONS` preflight handling).
    pub cors_allow_origin: Option<String>,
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
            keep_alive_timeout: DEFAULT_KEEP_ALIVE_TIMEOUT,
            max_keep_alive_requests: DEFAULT_MAX_KEEP_ALIVE_REQUESTS,
            cors_allow_origin: Some(DEFAULT_CORS_ALLOW_ORIGIN.to_string()),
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
        if self.max_keep_alive_requests == 0 {
            return Err(ServingError::invalid_arg(
                "max_keep_alive_requests must be >= 1",
            ));
        }
        if let Some(origin) = &self.cors_allow_origin {
            if origin.trim().is_empty() {
                return Err(ServingError::invalid_arg(
                    "cors_allow_origin must not be empty when set",
                ));
            }
            if origin.contains(['\r', '\n']) {
                return Err(ServingError::invalid_arg(
                    "cors_allow_origin must not contain CR or LF characters",
                ));
            }
        }
        Ok(())
    }
}

/// Pure-Rust HTTP/1.1 KServe Open Inference Protocol v2 server.
pub struct HttpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    config: HttpServerConfig,
    backend: Arc<dyn InferenceBackend>,
}

impl HttpServer {
    /// Validates `config`, binds the TCP listener, and prepares the server to accept requests.
    pub fn bind(
        config: HttpServerConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> ServingResult<Self> {
        config.validate()?;
        let bind_addr = format_bind_addr(&config.host, config.port);
        let listener = TcpListener::bind(&bind_addr).map_err(|e| {
            ServingError::protocol(format!(
                "failed to bind HTTP listener on `{bind_addr}`: {e}"
            ))
        })?;
        let local_addr = listener.local_addr().map_err(|e| {
            ServingError::protocol(format!("failed to query bound local address: {e}"))
        })?;
        listener.set_nonblocking(true).map_err(|e| {
            ServingError::protocol(format!("failed to set non-blocking mode on listener: {e}"))
        })?;
        Ok(Self {
            listener,
            local_addr,
            config,
            backend,
        })
    }

    /// Returns the actual bound local socket address (useful when binding port `0`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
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
        let (tx, rx) = mpsc::sync_channel::<TcpStream>(self.config.max_queue_size);
        let shared_rx = Arc::new(Mutex::new(rx));
        let ready = Arc::new(AtomicBool::new(true));
        let conn_cfg = Arc::new(ConnectionConfig {
            max_body_bytes: self.config.max_body_bytes,
            max_header_bytes: self.config.max_header_bytes,
            read_timeout: self.config.read_timeout,
            write_timeout: self.config.write_timeout,
            keep_alive_timeout: self.config.keep_alive_timeout,
            max_keep_alive_requests: self.config.max_keep_alive_requests,
            cors_allow_origin: self.config.cors_allow_origin.clone(),
        });

        let mut workers = Vec::with_capacity(self.config.workers);
        for idx in 0..self.config.workers {
            let rx_clone = Arc::clone(&shared_rx);
            let backend = Arc::clone(&self.backend);
            let ready_flag = Arc::clone(&ready);
            let cfg_clone = Arc::clone(&conn_cfg);

            let handle = thread::Builder::new()
                .name(format!("castforge-http-{idx}"))
                .spawn(move || {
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
                        handle_connection(stream, backend.as_ref(), &ready_flag, &cfg_clone);
                    }
                })
                .map_err(|e| {
                    ServingError::resource_limit(format!("failed to spawn HTTP worker {idx}: {e}"))
                })?;
            workers.push(handle);
        }

        loop {
            if should_stop() {
                ready.store(false, Ordering::Release);
                break;
            }
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    if let Err(err) = tx.try_send(stream) {
                        match err {
                            TrySendError::Full(mut rejected) => {
                                let _ = rejected.set_nonblocking(false);
                                let _ = rejected.set_write_timeout(Some(OVERLOAD_WRITE_TIMEOUT));
                                let resp = HttpResponse::json(
                                    503,
                                    "Service Unavailable",
                                    &ErrorResponse::new(
                                        "server overloaded: worker queue is at capacity",
                                    ),
                                );
                                let _ = write_response(
                                    &mut rejected,
                                    &resp,
                                    false,
                                    self.config.cors_allow_origin.as_deref(),
                                );
                            }
                            TrySendError::Disconnected(_) => break,
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(ACCEPT_POLL_INTERVAL);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {
                    continue;
                }
                Err(_) => {
                    thread::sleep(ACCEPT_POLL_INTERVAL);
                }
            }
        }

        // Dropping the sender closes the channel so workers finish active/queued work and exit.
        drop(tx);
        for handle in workers {
            let _ = handle.join();
        }
        Ok(())
    }
}

struct ConnectionConfig {
    max_body_bytes: usize,
    max_header_bytes: usize,
    read_timeout: Duration,
    write_timeout: Duration,
    keep_alive_timeout: Duration,
    max_keep_alive_requests: usize,
    cors_allow_origin: Option<String>,
}

struct ParsedRequest {
    method: String,
    path: String,
    body: Vec<u8>,
    keep_alive: bool,
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    allow: Option<&'static str>,
    content_type: Option<&'static str>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn json<T: Serialize>(status: u16, reason: &'static str, payload: &T) -> Self {
        let body = serde_json::to_vec(payload)
            .unwrap_or_else(|_| b"{\"error\":\"failed to serialize JSON response\"}".to_vec());
        Self {
            status,
            reason,
            allow: None,
            content_type: Some("application/json"),
            body,
        }
    }

    fn no_content() -> Self {
        Self {
            status: 204,
            reason: "No Content",
            allow: None,
            content_type: None,
            body: Vec::new(),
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
}

enum ReadRequestError {
    BadRequest(String),
    HeadersTooLarge(String),
    LengthRequired(String),
    PayloadTooLarge(String),
    Timeout,
    IdleTimeout,
    Closed,
}

fn handle_connection(
    mut stream: TcpStream,
    backend: &dyn InferenceBackend,
    ready: &AtomicBool,
    cfg: &ConnectionConfig,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(cfg.read_timeout));
    let _ = stream.set_write_timeout(Some(cfg.write_timeout));

    let mut buf = Vec::with_capacity(1024);
    let mut requests_handled = 0usize;

    loop {
        let is_idle_wait = requests_handled > 0;
        if is_idle_wait && !ready.load(Ordering::Acquire) {
            break;
        }
        let req = match read_http_request(&mut stream, &mut buf, cfg, is_idle_wait, ready) {
            Ok(req) => req,
            Err(ReadRequestError::Closed | ReadRequestError::IdleTimeout) => break,
            Err(ReadRequestError::Timeout) => {
                let resp =
                    HttpResponse::error(408, "Request Timeout", "request timed out while reading");
                let _ = write_response(&mut stream, &resp, false, cfg.cors_allow_origin.as_deref());
                break;
            }
            Err(ReadRequestError::HeadersTooLarge(msg)) => {
                let resp = HttpResponse::error(431, "Request Header Fields Too Large", msg);
                let _ = write_response(&mut stream, &resp, false, cfg.cors_allow_origin.as_deref());
                break;
            }
            Err(ReadRequestError::LengthRequired(msg)) => {
                let resp = HttpResponse::error(411, "Length Required", msg);
                let _ = write_response(&mut stream, &resp, false, cfg.cors_allow_origin.as_deref());
                break;
            }
            Err(ReadRequestError::PayloadTooLarge(msg)) => {
                let resp = HttpResponse::error(413, "Payload Too Large", msg);
                let _ = write_response(&mut stream, &resp, false, cfg.cors_allow_origin.as_deref());
                break;
            }
            Err(ReadRequestError::BadRequest(msg)) => {
                let resp = HttpResponse::error(400, "Bad Request", msg);
                let _ = write_response(&mut stream, &resp, false, cfg.cors_allow_origin.as_deref());
                break;
            }
        };

        requests_handled += 1;
        let response = dispatch_request(&req, backend, ready, cfg.cors_allow_origin.is_some());

        let keep_alive = req.keep_alive
            && !cfg.keep_alive_timeout.is_zero()
            && requests_handled < cfg.max_keep_alive_requests
            && ready.load(Ordering::Acquire);

        if write_response(
            &mut stream,
            &response,
            keep_alive,
            cfg.cors_allow_origin.as_deref(),
        )
        .is_err()
        {
            break;
        }

        if !keep_alive {
            break;
        }
    }

    let _ = stream.shutdown(std::net::Shutdown::Write);
}

enum ModelRoute<'a> {
    Metadata {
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
}

fn parse_model_route(rest: &str) -> Option<ModelRoute<'_>> {
    let segments: Vec<&str> = rest.split('/').collect();
    match segments.as_slice() {
        [model] if !model.is_empty() => Some(ModelRoute::Metadata {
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
        [model, "versions", ver] if !model.is_empty() && !ver.is_empty() => {
            Some(ModelRoute::Metadata {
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
        _ => None,
    }
}

fn validate_model_and_version(
    metadata: &ModelMetadataResponse,
    model_name: &str,
    version: Option<&str>,
) -> Result<(), HttpResponse> {
    if model_name != metadata.name {
        return Err(HttpResponse::error(
            404,
            "Not Found",
            format!("model `{model_name}` not found"),
        ));
    }
    if let Some(ver) = version
        && !metadata.versions.iter().any(|v| v == ver)
    {
        return Err(HttpResponse::error(
            404,
            "Not Found",
            format!("version `{ver}` not found for model `{model_name}`"),
        ));
    }
    Ok(())
}

fn dispatch_request(
    req: &ParsedRequest,
    backend: &dyn InferenceBackend,
    ready: &AtomicBool,
    cors_enabled: bool,
) -> HttpResponse {
    let path = req.path.as_str();
    let method = req.method.as_str();
    let metadata = backend.metadata();

    if method == "OPTIONS" && cors_enabled {
        return HttpResponse::no_content();
    }

    if path == "/health" {
        if method != "GET" {
            return HttpResponse::method_not_allowed("GET", "expected GET for /health");
        }
        return if ready.load(Ordering::Acquire) {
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
        };
    }

    if path == "/v2" {
        if method != "GET" {
            return HttpResponse::method_not_allowed("GET", "expected GET for /v2");
        }
        return HttpResponse::json(
            200,
            "OK",
            &ServerMetadataResponse {
                name: CASTFORGE_PLATFORM.to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                extensions: Vec::new(),
            },
        );
    }

    if path == "/v2/health/live" {
        if method != "GET" {
            return HttpResponse::method_not_allowed("GET", "expected GET for /v2/health/live");
        }
        return HttpResponse::json(200, "OK", &HealthLiveResponse { live: true });
    }

    if path == "/v2/health/ready" {
        if method != "GET" {
            return HttpResponse::method_not_allowed("GET", "expected GET for /v2/health/ready");
        }
        let is_ready = ready.load(Ordering::Acquire);
        return if is_ready {
            HttpResponse::json(200, "OK", &HealthReadyResponse { ready: true })
        } else {
            HttpResponse::json(
                503,
                "Service Unavailable",
                &HealthReadyResponse { ready: false },
            )
        };
    }

    if let Some(rest) = path.strip_prefix("/v2/models/")
        && let Some(route) = parse_model_route(rest)
    {
        return match route {
            ModelRoute::Infer { model, version } => {
                if method != "POST" {
                    return HttpResponse::method_not_allowed(
                        "POST",
                        "expected POST for /v2/models/<model_name>/infer",
                    );
                }
                if let Err(resp) = validate_model_and_version(metadata, model, version) {
                    return resp;
                }
                handle_infer(&req.body, backend, version)
            }
            ModelRoute::Ready { model, version } => {
                if method != "GET" {
                    return HttpResponse::method_not_allowed(
                        "GET",
                        "expected GET for /v2/models/<model_name>/ready",
                    );
                }
                if let Err(resp) = validate_model_and_version(metadata, model, version) {
                    return resp;
                }
                if ready.load(Ordering::Acquire) {
                    HttpResponse::json(200, "OK", &HealthReadyResponse { ready: true })
                } else {
                    HttpResponse::json(
                        503,
                        "Service Unavailable",
                        &HealthReadyResponse { ready: false },
                    )
                }
            }
            ModelRoute::Metadata { model, version } => {
                if method != "GET" {
                    return HttpResponse::method_not_allowed(
                        "GET",
                        "expected GET for /v2/models/<model_name>",
                    );
                }
                if let Err(resp) = validate_model_and_version(metadata, model, version) {
                    return resp;
                }
                HttpResponse::json(200, "OK", metadata)
            }
        };
    }

    HttpResponse::error(404, "Not Found", format!("route `{path}` not found"))
}

fn handle_infer(
    body: &[u8],
    backend: &dyn InferenceBackend,
    requested_version: Option<&str>,
) -> HttpResponse {
    let request: InferenceRequest = match serde_json::from_slice(body) {
        Ok(req) => req,
        Err(e) => {
            return HttpResponse::error(400, "Bad Request", format!("invalid JSON payload: {e}"));
        }
    };

    let metadata = backend.metadata();
    let ordered_inputs = match validate_and_extract_inputs(&request, metadata) {
        Ok(inputs) => inputs,
        Err(e) => {
            return HttpResponse::error(400, "Bad Request", e.message());
        }
    };

    if metadata.outputs.is_empty() {
        return HttpResponse::error(
            500,
            "Internal Server Error",
            "served model has no output tensor metadata",
        );
    }

    let raw_outputs = match backend.infer(&ordered_inputs) {
        Ok(out) => out,
        Err(e) => {
            return HttpResponse::error(
                500,
                "Internal Server Error",
                format!("inference execution failed: {e}"),
            );
        }
    };

    if raw_outputs.len() != metadata.outputs.len() {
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

    let mut all_outputs = Vec::with_capacity(metadata.outputs.len());
    for (raw_bytes, out_spec) in raw_outputs.iter().zip(metadata.outputs.iter()) {
        let dtype = match KServeDataType::parse(&out_spec.datatype) {
            Ok(d) => d,
            Err(e) => {
                return HttpResponse::error(500, "Internal Server Error", e.message());
            }
        };
        let expected_elems = match out_spec.num_elements() {
            Ok(n) => n,
            Err(e) => {
                return HttpResponse::error(500, "Internal Server Error", e.message());
            }
        };
        let data = match dtype.decode_bytes_to_json(raw_bytes, &out_spec.name, expected_elems) {
            Ok(vals) => vals,
            Err(e) => {
                return HttpResponse::error(500, "Internal Server Error", e.message());
            }
        };
        all_outputs.push(ResponseOutput {
            name: out_spec.name.clone(),
            shape: out_spec.shape.clone(),
            datatype: out_spec.datatype.clone(),
            parameters: None,
            data,
        });
    }

    let outputs = if let Some(requested) = &request.outputs {
        let mut seen_outputs = HashSet::with_capacity(requested.len());
        let mut selected = Vec::with_capacity(requested.len());
        for req_out in requested {
            if !seen_outputs.insert(req_out.name.as_str()) {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    format!(
                        "duplicate output tensor `{}` in inference request",
                        req_out.name
                    ),
                );
            }
            let Some(matched) = all_outputs.iter().find(|o| o.name == req_out.name) else {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    format!(
                        "requested output `{}` not found on model `{}`",
                        req_out.name, metadata.name
                    ),
                );
            };
            selected.push(matched.clone());
        }
        selected
    } else {
        all_outputs
    };

    let response = InferenceResponse {
        model_name: metadata.name.clone(),
        model_version: requested_version
            .map(str::to_owned)
            .or_else(|| metadata.versions.first().cloned()),
        id: request.id,
        parameters: None,
        outputs,
    };
    HttpResponse::json(200, "OK", &response)
}

fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    cfg: &ConnectionConfig,
    is_idle_wait: bool,
    ready: &AtomicBool,
) -> Result<ParsedRequest, ReadRequestError> {
    let max_header_bytes = cfg.max_header_bytes;
    let max_body_bytes = cfg.max_body_bytes;
    let mut chunk = [0u8; 4096];

    if is_idle_wait && buf.is_empty() {
        let idle_deadline = Instant::now() + cfg.keep_alive_timeout;
        let n = read_socket_chunk_idle(stream, &mut chunk, idle_deadline, ready)?;
        if n == 0 {
            return Err(ReadRequestError::Closed);
        }
        buf.extend_from_slice(&chunk[..n]);
    }

    let deadline = Instant::now() + cfg.read_timeout;
    let mut scan_from = 0usize;
    let header_end;

    loop {
        if let Some(rel) = find_header_end(&buf[scan_from..]) {
            let pos = scan_from + rel;
            if pos > max_header_bytes {
                return Err(ReadRequestError::HeadersTooLarge(format!(
                    "request headers exceed limit of {max_header_bytes} bytes"
                )));
            }
            header_end = pos;
            break;
        }
        if buf.len() >= max_header_bytes {
            return Err(ReadRequestError::HeadersTooLarge(format!(
                "request headers exceed limit of {max_header_bytes} bytes"
            )));
        }
        scan_from = buf.len().saturating_sub(3);
        let n = read_socket_chunk(stream, &mut chunk, deadline)?;
        if n == 0 {
            if buf.is_empty() {
                return Err(ReadRequestError::Closed);
            }
            return Err(ReadRequestError::BadRequest(
                "unexpected EOF while reading HTTP headers".to_string(),
            ));
        }
        // Keep the full read chunk so body bytes (or pipelined requests) arriving in the same
        // packet past `max_header_bytes` are not dropped when `\r\n\r\n` finishes within limit.
        buf.extend_from_slice(&chunk[..n]);
    }

    let header_bytes = &buf[..header_end];
    let header_str = std::str::from_utf8(header_bytes).map_err(|_| {
        ReadRequestError::BadRequest("HTTP headers must be valid UTF-8/ASCII".to_string())
    })?;

    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("empty HTTP request".to_string()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP method".to_string()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP request target".to_string()))?;
    let version = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP version".to_string()))?;
    if parts.next().is_some() {
        return Err(ReadRequestError::BadRequest(
            "malformed HTTP request line".to_string(),
        ));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ReadRequestError::BadRequest(format!(
            "unsupported HTTP version `{version}`"
        )));
    }
    let is_http_1_1 = version == "HTTP/1.1";

    let path = target.split('?').next().unwrap_or(target).to_string();

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut connection_close = false;
    let mut connection_keep_alive = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, raw_val)) = line.split_once(':') else {
            return Err(ReadRequestError::BadRequest(
                "malformed HTTP header line".to_string(),
            ));
        };
        let val = raw_val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ReadRequestError::BadRequest(format!(
                    "invalid Content-Length header `{val}`"
                )));
            }
            let parsed: usize = val.parse().map_err(|_| {
                ReadRequestError::BadRequest(format!("invalid Content-Length header `{val}`"))
            })?;
            if let Some(prev) = content_length
                && prev != parsed
            {
                return Err(ReadRequestError::BadRequest(
                    "conflicting Content-Length headers".to_string(),
                ));
            }
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if val.eq_ignore_ascii_case("chunked") {
                is_chunked = true;
            } else {
                return Err(ReadRequestError::BadRequest(format!(
                    "unsupported Transfer-Encoding `{val}`"
                )));
            }
        } else if name.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue") {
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

    if is_chunked && content_length.is_some() {
        return Err(ReadRequestError::BadRequest(
            "conflicting Content-Length and Transfer-Encoding headers".to_string(),
        ));
    }

    if let Some(len) = content_length
        && len > max_body_bytes
    {
        return Err(ReadRequestError::PayloadTooLarge(format!(
            "request body of {len} bytes exceeds limit of {max_body_bytes} bytes"
        )));
    }

    if method == "POST" && !is_chunked && content_length.is_none() {
        return Err(ReadRequestError::LengthRequired(
            "POST requests require a Content-Length or Transfer-Encoding header".to_string(),
        ));
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let keep_alive = if connection_close {
        false
    } else if is_http_1_1 {
        true
    } else {
        connection_keep_alive
    };

    buf.drain(..header_end + 4);
    let body = if is_chunked {
        read_chunked_body(stream, buf, max_body_bytes, deadline)?
    } else if let Some(len) = content_length {
        read_fixed_body(stream, buf, len, deadline)?
    } else {
        Vec::new()
    };

    Ok(ParsedRequest {
        method,
        path,
        body,
        keep_alive,
    })
}

fn read_fixed_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    content_length: usize,
    deadline: Instant,
) -> Result<Vec<u8>, ReadRequestError> {
    if buf.len() >= content_length {
        return Ok(buf.drain(..content_length).collect());
    }
    let mut body = Vec::with_capacity(content_length.min(MAX_INITIAL_BODY_ALLOC));
    body.extend_from_slice(buf);
    buf.clear();
    let mut chunk = [0u8; 4096];
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = read_socket_chunk(stream, &mut chunk[..to_read], deadline)?;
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
    raw: &mut Vec<u8>,
    max_body_bytes: usize,
    deadline: Instant,
) -> Result<Vec<u8>, ReadRequestError> {
    let max_wire_bytes = max_body_bytes
        .saturating_mul(2)
        .max(max_body_bytes.saturating_add(64 * 1024));
    let mut total_wire_bytes = 0usize;
    let mut out = Vec::new();
    let mut scratch = [0u8; 4096];

    loop {
        let mut scan_from = 0usize;
        let line_end = loop {
            if let Some(rel) = find_crlf(&raw[scan_from..]) {
                break scan_from + rel;
            }
            if raw.len() > MAX_CHUNK_LINE_BYTES {
                return Err(ReadRequestError::BadRequest(
                    "chunk size line exceeds limit".to_string(),
                ));
            }
            scan_from = raw.len().saturating_sub(1);
            let n = read_socket_chunk(stream, &mut scratch, deadline)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "unexpected EOF in chunked request body".to_string(),
                ));
            }
            raw.extend_from_slice(&scratch[..n]);
        };

        let size_line = std::str::from_utf8(&raw[..line_end]).map_err(|_| {
            ReadRequestError::BadRequest("invalid UTF-8 in chunk size line".to_string())
        })?;
        let size_hex = size_line.split(';').next().unwrap_or(size_line).trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            ReadRequestError::BadRequest(format!("invalid hex chunk size `{size_hex}`"))
        })?;
        let payload_start = line_end + 2;

        if chunk_size == 0 {
            let trailer_end = payload_start + 2;
            total_wire_bytes = total_wire_bytes.saturating_add(trailer_end);
            if total_wire_bytes > max_wire_bytes {
                return Err(ReadRequestError::PayloadTooLarge(format!(
                    "chunked request framing exceeds limit of {max_wire_bytes} bytes"
                )));
            }
            while raw.len() < trailer_end {
                let n = read_socket_chunk(stream, &mut scratch, deadline)?;
                if n == 0 {
                    return Err(ReadRequestError::BadRequest(
                        "unexpected EOF in terminating chunk trailer".to_string(),
                    ));
                }
                raw.extend_from_slice(&scratch[..n]);
            }
            if &raw[payload_start..trailer_end] != b"\r\n" {
                return Err(ReadRequestError::BadRequest(
                    "missing CRLF terminator after final zero-size chunk".to_string(),
                ));
            }
            raw.drain(..trailer_end);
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
        total_wire_bytes = total_wire_bytes.saturating_add(needed_end);
        if total_wire_bytes > max_wire_bytes {
            return Err(ReadRequestError::PayloadTooLarge(format!(
                "chunked request framing exceeds limit of {max_wire_bytes} bytes"
            )));
        }
        while raw.len() < needed_end {
            let n = read_socket_chunk(stream, &mut scratch, deadline)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "unexpected EOF while reading chunk data".to_string(),
                ));
            }
            raw.extend_from_slice(&scratch[..n]);
        }

        out.extend_from_slice(&raw[payload_start..payload_start + chunk_size]);
        if &raw[payload_start + chunk_size..needed_end] != b"\r\n" {
            return Err(ReadRequestError::BadRequest(
                "missing CRLF terminator after chunk payload".to_string(),
            ));
        }
        raw.drain(..needed_end);
    }

    Ok(out)
}

fn read_socket_chunk_idle(
    stream: &mut TcpStream,
    dst: &mut [u8],
    idle_deadline: Instant,
    ready: &AtomicBool,
) -> Result<usize, ReadRequestError> {
    loop {
        if !ready.load(Ordering::Acquire) {
            return Err(ReadRequestError::Closed);
        }
        let now = Instant::now();
        if now >= idle_deadline {
            return Err(ReadRequestError::IdleTimeout);
        }
        let slice = (idle_deadline - now).min(IDLE_POLL_INTERVAL);
        let _ = stream.set_read_timeout(Some(slice));
        match stream.read(dst) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(_) => return Err(ReadRequestError::Closed),
        }
    }
}

fn read_socket_chunk(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
) -> Result<usize, ReadRequestError> {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(ReadRequestError::Timeout);
        }
        let _ = stream.set_read_timeout(Some(deadline - now));
        match stream.read(dst) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ReadRequestError::Timeout);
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

fn write_response(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    keep_alive: bool,
    cors_allow_origin: Option<&str>,
) -> std::io::Result<()> {
    let content_type_header = resp
        .content_type
        .map(|ct| format!("Content-Type: {ct}\r\n"))
        .unwrap_or_default();
    let allow_header = resp
        .allow
        .map(|methods| format!("Allow: {methods}\r\n"))
        .unwrap_or_default();
    let cors_headers = cors_allow_origin
        .map(|origin| {
            format!(
                "Access-Control-Allow-Origin: {origin}\r\n\
                 Access-Control-Allow-Methods: {CORS_ALLOW_METHODS}\r\n\
                 Access-Control-Allow-Headers: {CORS_ALLOW_HEADERS}\r\n"
            )
        })
        .unwrap_or_default();
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {} {}\r\n{content_type_header}Content-Length: {}\r\n\
         {allow_header}{cors_headers}Connection: {connection}\r\n\r\n",
        resp.status,
        resp.reason,
        resp.body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&resp.body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TensorMetadata;
    use serde_json::{Value, json};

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

        fn infer_f32(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
            Ok(inputs[0]
                .iter()
                .zip(inputs[1].iter())
                .map(|(x, y)| x + y)
                .collect())
        }
    }

    fn read_http_response_raw(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (u16, String, Vec<u8>) {
        let mut scratch = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_header_end(buf) {
                break pos;
            }
            let n = stream.read(&mut scratch).expect("read response headers");
            assert!(n > 0, "unexpected EOF while reading response headers");
            buf.extend_from_slice(&scratch[..n]);
        };
        let head = std::str::from_utf8(&buf[..header_end])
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
            .expect("numeric status");
        let content_length: usize = header_value(&head, "Content-Length")
            .expect("Content-Length header")
            .parse()
            .expect("numeric Content-Length");
        buf.drain(..header_end + 4);
        while buf.len() < content_length {
            let n = stream.read(&mut scratch).expect("read response body");
            assert!(n > 0, "unexpected EOF while reading response body");
            buf.extend_from_slice(&scratch[..n]);
        }
        let body: Vec<u8> = buf.drain(..content_length).collect();
        (status, head, body)
    }

    fn send_raw_http_with_headers(addr: SocketAddr, raw: &[u8]) -> (u16, String, Value) {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream.write_all(raw).expect("write request");
        stream.flush().expect("flush request");
        let mut buf = Vec::new();
        let (status, head, raw_body) = read_http_response_raw(&mut stream, &mut buf);
        let body: Value = serde_json::from_slice(&raw_body).expect("json response body");
        (status, head, body)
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
                "extensions": []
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

    #[test]
    fn test_http_server_config_validation_keep_alive_and_cors() {
        let bad_max = HttpServerConfig {
            max_keep_alive_requests: 0,
            ..HttpServerConfig::default()
        };
        assert!(bad_max.validate().is_err());

        let bad_empty_cors = HttpServerConfig {
            cors_allow_origin: Some("   ".to_string()),
            ..HttpServerConfig::default()
        };
        assert!(bad_empty_cors.validate().is_err());

        let bad_crlf_cors = HttpServerConfig {
            cors_allow_origin: Some("https://a.example\r\nX-Bad: 1".to_string()),
            ..HttpServerConfig::default()
        };
        assert!(bad_crlf_cors.validate().is_err());

        let valid_disabled = HttpServerConfig {
            keep_alive_timeout: Duration::ZERO,
            cors_allow_origin: None,
            ..HttpServerConfig::default()
        };
        assert!(valid_disabled.validate().is_ok());
    }

    #[test]
    fn test_http_keep_alive_reuse_pipelining_max_requests_and_http10() {
        let config = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            keep_alive_timeout: Duration::from_secs(2),
            max_keep_alive_requests: 3,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(config, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        // 1. Reuse one TCP socket across GET, fixed POST, and chunked POST until max_requests=3.
        let mut stream = TcpStream::connect(addr).expect("connect keep-alive");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = Vec::new();

        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write req 1");
        let (st1, head1, body1) = read_http_response_raw(&mut stream, &mut buf);
        assert_eq!(st1, 200);
        assert_eq!(header_value(&head1, "Connection"), Some("keep-alive"));
        let v1: Value = serde_json::from_slice(&body1).expect("json 1");
        assert_eq!(v1["status"], "ok");

        let payload = serde_json::to_string(&json!({
            "id": "ka-2",
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]}
            ]
        }))
        .expect("serialize");
        let req2 = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Content-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req2.as_bytes()).expect("write req 2");
        let (st2, head2, body2) = read_http_response_raw(&mut stream, &mut buf);
        assert_eq!(st2, 200);
        assert_eq!(header_value(&head2, "Connection"), Some("keep-alive"));
        let v2: Value = serde_json::from_slice(&body2).expect("json 2");
        assert_eq!(v2["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));

        // Third request hits max_keep_alive_requests (3) -> server sends Connection: close.
        let req3 = format!(
            "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
             Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{payload}\r\n0\r\n\r\n",
            payload.len()
        );
        stream.write_all(req3.as_bytes()).expect("write req 3");
        let (st3, head3, body3) = read_http_response_raw(&mut stream, &mut buf);
        assert_eq!(st3, 200);
        assert_eq!(header_value(&head3, "Connection"), Some("close"));
        let v3: Value = serde_json::from_slice(&body3).expect("json 3");
        assert_eq!(v3["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));
        let mut eof_probe = [0u8; 8];
        assert_eq!(stream.read(&mut eof_probe).expect("eof probe"), 0);

        // 2. Pipelined requests (fixed POST + GET in one write) preserve trailing buffer bytes.
        let mut pipe_stream = TcpStream::connect(addr).expect("connect pipelined");
        let _ = pipe_stream.set_read_timeout(Some(Duration::from_secs(2)));
        let pipelined = format!("{req2}GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n");
        pipe_stream
            .write_all(pipelined.as_bytes())
            .expect("write pipelined");
        let mut pbuf = Vec::new();
        let (pst1, phead1, pbody1) = read_http_response_raw(&mut pipe_stream, &mut pbuf);
        assert_eq!(pst1, 200);
        assert_eq!(header_value(&phead1, "Connection"), Some("keep-alive"));
        let pv1: Value = serde_json::from_slice(&pbody1).expect("pjson 1");
        assert_eq!(pv1["id"], "ka-2");

        let (pst2, phead2, pbody2) = read_http_response_raw(&mut pipe_stream, &mut pbuf);
        assert_eq!(pst2, 200);
        assert_eq!(header_value(&phead2, "Connection"), Some("keep-alive"));
        let pv2: Value = serde_json::from_slice(&pbody2).expect("pjson 2");
        assert_eq!(pv2["live"], true);
        drop(pipe_stream);

        // 3. HTTP/1.1 with Connection: close closes immediately.
        let mut close_stream = TcpStream::connect(addr).expect("connect close");
        let _ = close_stream.set_read_timeout(Some(Duration::from_secs(2)));
        close_stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("write close req");
        let mut cbuf = Vec::new();
        let (cst, chead, _) = read_http_response_raw(&mut close_stream, &mut cbuf);
        assert_eq!(cst, 200);
        assert_eq!(header_value(&chead, "Connection"), Some("close"));
        assert_eq!(close_stream.read(&mut eof_probe).expect("close eof"), 0);

        // 4. HTTP/1.0 defaults to close unless Connection: keep-alive is requested.
        let mut h10_close = TcpStream::connect(addr).expect("connect http10 close");
        let _ = h10_close.set_read_timeout(Some(Duration::from_secs(2)));
        h10_close
            .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .expect("write http10 close");
        let mut h10_buf = Vec::new();
        let (h10_st, h10_head, _) = read_http_response_raw(&mut h10_close, &mut h10_buf);
        assert_eq!(h10_st, 200);
        assert_eq!(header_value(&h10_head, "Connection"), Some("close"));
        assert_eq!(h10_close.read(&mut eof_probe).expect("h10 eof"), 0);

        let mut h10_ka = TcpStream::connect(addr).expect("connect http10 ka");
        let _ = h10_ka.set_read_timeout(Some(Duration::from_secs(2)));
        h10_ka
            .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .expect("write http10 ka 1");
        let mut h10_ka_buf = Vec::new();
        let (st_a, head_a, _) = read_http_response_raw(&mut h10_ka, &mut h10_ka_buf);
        assert_eq!(st_a, 200);
        assert_eq!(header_value(&head_a, "Connection"), Some("keep-alive"));
        h10_ka
            .write_all(b"GET /v2/health/live HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .expect("write http10 ka 2");
        let (st_b, head_b, _) = read_http_response_raw(&mut h10_ka, &mut h10_ka_buf);
        assert_eq!(st_b, 200);
        assert_eq!(header_value(&head_b, "Connection"), Some("close"));
        drop(h10_ka);

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join server thread")
            .expect("clean server exit");
    }

    #[test]
    fn test_http_keep_alive_idle_timeout_and_shutdown_closes_silently() {
        // 1. Short idle timeout closes socket cleanly with EOF and no 408 response.
        let short_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            keep_alive_timeout: Duration::from_millis(120),
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(short_cfg, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut stream = TcpStream::connect(addr).expect("connect idle");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write idle req");
        let mut buf = Vec::new();
        let (st, head, _) = read_http_response_raw(&mut stream, &mut buf);
        assert_eq!(st, 200);
        assert_eq!(header_value(&head, "Connection"), Some("keep-alive"));

        let mut trailing = Vec::new();
        stream.read_to_end(&mut trailing).expect("idle eof");
        assert!(
            trailing.is_empty(),
            "idle keep-alive timeout must close silently without 408, got: {:?}",
            String::from_utf8_lossy(&trailing)
        );

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join short idle server")
            .expect("clean exit");

        // 2. Server shutdown interrupts long idle keep-alive sockets promptly.
        let long_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            keep_alive_timeout: Duration::from_secs(10),
            ..HttpServerConfig::default()
        };
        let server2 = HttpServer::bind(long_cfg, Arc::new(AddBackend::new())).expect("bind 2");
        let addr2 = server2.local_addr();
        let shutdown2 = Arc::new(AtomicBool::new(false));
        let stop2 = Arc::clone(&shutdown2);
        let handle2 = thread::spawn(move || server2.serve(stop2));

        let mut held = TcpStream::connect(addr2).expect("connect long idle");
        let _ = held.set_read_timeout(Some(Duration::from_secs(2)));
        held.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write long idle req");
        let mut buf2 = Vec::new();
        let (st2, head2, _) = read_http_response_raw(&mut held, &mut buf2);
        assert_eq!(st2, 200);
        assert_eq!(header_value(&head2, "Connection"), Some("keep-alive"));

        let start = Instant::now();
        shutdown2.store(true, Ordering::Release);
        handle2
            .join()
            .expect("join long idle server")
            .expect("clean exit");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "shutdown should interrupt idle keep-alive promptly, took {:?}",
            start.elapsed()
        );
        let mut trailing2 = Vec::new();
        held.read_to_end(&mut trailing2).expect("shutdown eof");
        assert!(trailing2.is_empty());
    }

    #[test]
    fn test_http_cors_headers_and_options_preflight() {
        // 1. Default CORS (`*`): OPTIONS returns 204 with Content-Length: 0 and CORS headers.
        let default_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 2,
            ..HttpServerConfig::default()
        };
        let server = HttpServer::bind(default_cfg, Arc::new(AddBackend::new())).expect("bind");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.serve(stop));

        let mut stream = TcpStream::connect(addr).expect("connect options");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        stream
            .write_all(
                b"OPTIONS /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
                  Origin: https://browser.example\r\n\
                  Access-Control-Request-Method: POST\r\n\r\n",
            )
            .expect("write options");
        let mut buf = Vec::new();
        let (st, head, body) = read_http_response_raw(&mut stream, &mut buf);
        assert_eq!(st, 204);
        assert!(body.is_empty());
        assert_eq!(header_value(&head, "Content-Length"), Some("0"));
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Origin"),
            Some("*")
        );
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Methods"),
            Some("GET, POST, OPTIONS")
        );
        assert_eq!(
            header_value(&head, "Access-Control-Allow-Headers"),
            Some("Content-Type, Authorization")
        );
        drop(stream);

        let (get_st, get_head, _) =
            send_raw_http_with_headers(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(get_st, 200);
        assert_eq!(
            header_value(&get_head, "Access-Control-Allow-Origin"),
            Some("*")
        );

        shutdown.store(true, Ordering::Release);
        handle
            .join()
            .expect("join default cors server")
            .expect("clean exit");

        // 2. Custom CORS origin echoes the configured origin.
        let custom_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            cors_allow_origin: Some("https://app.example.com".to_string()),
            ..HttpServerConfig::default()
        };
        let server2 = HttpServer::bind(custom_cfg, Arc::new(AddBackend::new())).expect("bind 2");
        let addr2 = server2.local_addr();
        let shutdown2 = Arc::new(AtomicBool::new(false));
        let stop2 = Arc::clone(&shutdown2);
        let handle2 = thread::spawn(move || server2.serve(stop2));

        let (st2, head2, _) =
            send_raw_http_with_headers(addr2, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st2, 200);
        assert_eq!(
            header_value(&head2, "Access-Control-Allow-Origin"),
            Some("https://app.example.com")
        );

        shutdown2.store(true, Ordering::Release);
        handle2
            .join()
            .expect("join custom cors server")
            .expect("clean exit");

        // 3. Disabled CORS (`None`): omits CORS headers and rejects OPTIONS with 405.
        let disabled_cfg = HttpServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            workers: 1,
            cors_allow_origin: None,
            keep_alive_timeout: Duration::ZERO,
            ..HttpServerConfig::default()
        };
        let server3 = HttpServer::bind(disabled_cfg, Arc::new(AddBackend::new())).expect("bind 3");
        let addr3 = server3.local_addr();
        let shutdown3 = Arc::new(AtomicBool::new(false));
        let stop3 = Arc::clone(&shutdown3);
        let handle3 = thread::spawn(move || server3.serve(stop3));

        let (opt_st, opt_head, _) = send_raw_http_with_headers(
            addr3,
            b"OPTIONS /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(opt_st, 405);
        assert_eq!(header_value(&opt_head, "Connection"), Some("close"));
        assert!(header_value(&opt_head, "Access-Control-Allow-Origin").is_none());
        assert!(header_value(&opt_head, "Access-Control-Allow-Methods").is_none());
        assert!(header_value(&opt_head, "Access-Control-Allow-Headers").is_none());

        shutdown3.store(true, Ordering::Release);
        handle3
            .join()
            .expect("join disabled cors server")
            .expect("clean exit");
    }
}
