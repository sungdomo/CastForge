//! Opt-in `castforge serve` HTTP server runner backed by [`CastForgeSession`] and
//! `castforge-serving`.

use crate::ffi::{CastForgeDType, CastForgeSession};
use anyhow::{Context, Result};
use castforge_serving::{
    CASTFORGE_PLATFORM, HttpServer, HttpServerConfig, InferenceBackend, KServeDataType,
    ModelMetadataResponse, TensorMetadata,
};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CastForgeSession>();
};

static SIGNAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
mod unix_signals {
    use super::SIGNAL_SHUTDOWN;
    use std::ffi::c_int;
    use std::sync::atomic::Ordering;

    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;

    unsafe extern "C" {
        fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
    }

    extern "C" fn handle_shutdown_signal(_sig: c_int) {
        SIGNAL_SHUTDOWN.store(true, Ordering::SeqCst);
    }

    /// Registers async-signal-safe `SIGINT` and `SIGTERM` handlers that request graceful shutdown.
    pub(super) fn install_shutdown_handlers() {
        SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);
        // SAFETY: `handle_shutdown_signal` only performs an atomic store to a static `AtomicBool`,
        // which is async-signal-safe, and `SIGINT`/`SIGTERM` are standard POSIX signal numbers.
        unsafe {
            let _ = signal(SIGINT, handle_shutdown_signal);
            let _ = signal(SIGTERM, handle_shutdown_signal);
        }
    }
}

/// [`InferenceBackend`] adapter sharing a single compiled [`CastForgeSession`] across HTTP worker
/// threads.
pub struct SessionInferenceBackend {
    session: Arc<CastForgeSession>,
    metadata: ModelMetadataResponse,
}

fn castforge_dtype_to_kserve(dtype: CastForgeDType) -> Result<KServeDataType> {
    match dtype {
        CastForgeDType::I1 => Ok(KServeDataType::Bool),
        CastForgeDType::I8 => Ok(KServeDataType::Int8),
        CastForgeDType::I16 => Ok(KServeDataType::Int16),
        CastForgeDType::I32 => Ok(KServeDataType::Int32),
        CastForgeDType::I64 | CastForgeDType::Index => Ok(KServeDataType::Int64),
        CastForgeDType::U8 => Ok(KServeDataType::Uint8),
        CastForgeDType::U16 => Ok(KServeDataType::Uint16),
        CastForgeDType::U32 => Ok(KServeDataType::Uint32),
        CastForgeDType::U64 => Ok(KServeDataType::Uint64),
        CastForgeDType::F16 => Ok(KServeDataType::Fp16),
        CastForgeDType::BF16 => Ok(KServeDataType::Bf16),
        CastForgeDType::F32 => Ok(KServeDataType::Fp32),
        CastForgeDType::F64 => Ok(KServeDataType::Fp64),
        other => anyhow::bail!(
            "castforge serve does not support dtype `{}`",
            other.as_str()
        ),
    }
}

impl SessionInferenceBackend {
    /// Builds a KServe v2 backend adapter from a precompiled [`CastForgeSession`].
    pub fn new(session: Arc<CastForgeSession>) -> Result<Self> {
        let input_specs = session.input_specs().map_err(|e| anyhow::anyhow!("{e}"))?;
        let output_specs = session.output_specs().map_err(|e| anyhow::anyhow!("{e}"))?;
        if output_specs.is_empty() {
            anyhow::bail!("castforge serve requires at least 1 output tensor, got 0");
        }
        let mut inputs = Vec::with_capacity(input_specs.len());
        for spec in input_specs {
            let kserve_dtype = castforge_dtype_to_kserve(spec.dtype)
                .with_context(|| format!("Unsupported dtype for input `{}`", spec.name))?;
            inputs.push(TensorMetadata {
                name: spec.name,
                datatype: kserve_dtype.as_str().to_string(),
                shape: spec.shape,
            });
        }
        let mut outputs = Vec::with_capacity(output_specs.len());
        for spec in output_specs {
            let kserve_dtype = castforge_dtype_to_kserve(spec.dtype)
                .with_context(|| format!("Unsupported dtype for output `{}`", spec.name))?;
            outputs.push(TensorMetadata {
                name: spec.name,
                datatype: kserve_dtype.as_str().to_string(),
                shape: spec.shape,
            });
        }
        let metadata = ModelMetadataResponse {
            name: session.function_name().to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs,
            outputs,
        };
        Ok(Self { session, metadata })
    }
}

impl InferenceBackend for SessionInferenceBackend {
    fn metadata(&self) -> &ModelMetadataResponse {
        &self.metadata
    }

    fn infer_f32(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        self.session.run_f32(inputs)
    }

    fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
        self.session
            .run_typed(inputs)
            .map(|tensors| tensors.into_iter().map(|t| t.bytes).collect())
    }
}

/// Configuration options passed from `castforge serve` CLI arguments.
#[derive(Debug, Clone)]
pub struct ServeOptions<'a> {
    /// Path to the precompiled `.so` shared library artifact.
    pub model: &'a Path,
    /// Optional explicit path to the `.castforge.json` metadata sidecar.
    pub metadata: Option<&'a Path>,
    /// Bind host address (default `"127.0.0.1"`).
    pub host: &'a str,
    /// Bind TCP port (default `8080`).
    pub port: u16,
    /// Optional worker thread count (defaults to host available parallelism).
    pub workers: Option<usize>,
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Optional `Access-Control-Allow-Origin` header value (`None` disables CORS).
    pub cors_allow_origin: Option<&'a str>,
    /// HTTP/1.1 keep-alive idle timeout in seconds (`0` disables keep-alive).
    pub keep_alive_timeout_secs: u64,
}

/// Loads a precompiled `.so` artifact with SHA-256 sidecar verification, binds the KServe v2 HTTP
/// server, and serves requests until `SIGINT` or `SIGTERM` is received.
pub fn run_serve(opts: &ServeOptions<'_>) -> Result<()> {
    let session = CastForgeSession::from_precompiled_lib(opts.model, opts.metadata)
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| {
            format!(
                "Failed to load precompiled model artifact `{}`",
                opts.model.display()
            )
        })?;
    let session = Arc::new(session);
    let model_name = session.function_name().to_string();
    let backend = Arc::new(SessionInferenceBackend::new(session)?);

    let mut config = HttpServerConfig {
        host: opts.host.to_string(),
        port: opts.port,
        max_body_bytes: opts.max_body_bytes,
        keep_alive_timeout: Duration::from_secs(opts.keep_alive_timeout_secs),
        cors_allow_origin: opts.cors_allow_origin.map(str::to_owned),
        ..HttpServerConfig::default()
    };
    if let Some(workers) = opts.workers {
        config.workers = workers;
        config.max_queue_size = workers.saturating_mul(4).max(16);
    }

    let worker_count = config.workers;
    let server = HttpServer::bind(config, backend)
        .map_err(|e| anyhow::anyhow!("{e}"))
        .context("Failed to start CastForge HTTP inference server")?;
    let addr = server.local_addr();

    #[cfg(unix)]
    unix_signals::install_shutdown_handlers();
    #[cfg(not(unix))]
    SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);

    println!("CastForge serving model `{model_name}` on http://{addr} (workers: {worker_count})");
    let _ = std::io::stdout().flush();

    server
        .serve_until(|| SIGNAL_SHUTDOWN.load(Ordering::Acquire))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(())
}
