//! Opt-in `castforge serve` HTTP server runner backed by [`CastForgeSession`] and
//! `castforge-serving`.

use crate::ffi::{CastForgeDType, CastForgeSession};
use anyhow::{Context, Result};
use castforge_serving::{
    ApiKeyVerifier, CASTFORGE_PLATFORM, HttpServer, HttpServerConfig, InferenceBackend,
    KServeDataType, ModelMetadataResponse, TensorMetadata,
};
use std::io::Write;
use std::net::IpAddr;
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

/// Environment variable providing an accepted API key for `castforge serve`.
pub const API_KEY_ENV_VAR: &str = "CASTFORGE_API_KEY";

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
    /// HTTP/1.1 keep-alive idle timeout in seconds (`0` disables keep-alive).
    pub keep_alive_timeout_secs: u64,
    /// Maximum requests served per keep-alive connection (`0` disables keep-alive).
    pub max_keep_alive_requests: usize,
    /// Optional `Access-Control-Allow-Origin` header value (`None` disables CORS).
    pub cors_allow_origin: Option<&'a str>,
    /// Optional inline API keys accepted on protected `/v2/models/*` routes.
    pub api_keys: &'a [String],
    /// Optional path to a newline-delimited file of accepted API keys.
    pub api_key_file: Option<&'a Path>,
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| host.trim());
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn zeroize_string(s: &mut String) {
    // SAFETY: We write zeroes to every byte of `s`'s initialized buffer without leaving invalid
    // UTF-8 (`0x00` is valid ASCII/UTF-8), then emit a compiler fence so the stores are not
    // elided before drop.
    unsafe {
        for b in s.as_bytes_mut() {
            std::ptr::write_volatile(b, 0);
        }
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    s.clear();
}

struct SecretString(String);

impl Drop for SecretString {
    fn drop(&mut self) {
        zeroize_string(&mut self.0);
    }
}

struct SecretStrings(Vec<String>);

impl Drop for SecretStrings {
    fn drop(&mut self) {
        for s in &mut self.0 {
            zeroize_string(s);
        }
    }
}

fn build_api_key_verifier(
    cli_keys: &[String],
    api_key_file: Option<&Path>,
    env_api_key: Option<&str>,
) -> Result<Option<Arc<ApiKeyVerifier>>> {
    let mut keys = SecretStrings(Vec::new());
    keys.0.extend(cli_keys.iter().cloned());

    if let Some(env_key) = env_api_key {
        if env_key.is_empty() {
            anyhow::bail!("{API_KEY_ENV_VAR} is set but empty; provide a non-empty API key");
        }
        keys.0.push(env_key.to_string());
    }

    if let Some(path) = api_key_file {
        let contents = SecretString(
            std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read API key file `{}`", path.display()))?,
        );
        let mut file_key_count = 0usize;
        for line in contents.0.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            keys.0.push(trimmed.to_string());
            file_key_count += 1;
        }
        if file_key_count == 0 {
            anyhow::bail!("API key file `{}` contains no usable keys", path.display());
        }
    }

    if keys.0.is_empty() {
        return Ok(None);
    }

    let verifier = ApiKeyVerifier::new(keys.0.iter().map(String::as_str))
        .map_err(|e| anyhow::anyhow!("{e}"))
        .context("Failed to initialize API key verifier")?;
    Ok(Some(Arc::new(verifier)))
}

/// Loads a precompiled `.so` artifact with SHA-256 sidecar verification, binds the KServe v2 HTTP
/// server, and serves requests until `SIGINT` or `SIGTERM` is received.
pub fn run_serve(opts: &ServeOptions<'_>) -> Result<()> {
    let env_api_key = match std::env::var(API_KEY_ENV_VAR) {
        Ok(val) => Some(SecretString(val)),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            anyhow::bail!("{API_KEY_ENV_VAR} must contain valid UTF-8");
        }
    };
    let api_key_verifier = build_api_key_verifier(
        opts.api_keys,
        opts.api_key_file,
        env_api_key.as_ref().map(|s| s.0.as_str()),
    )?;

    if api_key_verifier.is_none() && !is_loopback_host(opts.host) {
        eprintln!(
            "Warning: binding CastForge HTTP server to non-loopback host `{}` without API key \
             authentication; set --api-key, --api-key-file, or {API_KEY_ENV_VAR} to protect \
             /v2/models/* endpoints.",
            opts.host
        );
    }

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

    let auth_enabled = api_key_verifier.is_some();
    let keep_alive_timeout = (opts.keep_alive_timeout_secs > 0)
        .then(|| Duration::from_secs(opts.keep_alive_timeout_secs));
    let mut config = HttpServerConfig {
        host: opts.host.to_string(),
        port: opts.port,
        max_body_bytes: opts.max_body_bytes,
        keep_alive_timeout,
        max_keep_alive_requests: opts.max_keep_alive_requests,
        cors_allow_origin: opts.cors_allow_origin.map(str::to_owned),
        api_key_verifier,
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

    let auth_state = if auth_enabled { "enabled" } else { "disabled" };
    println!(
        "CastForge serving model `{model_name}` on http://{addr} \
         (workers: {worker_count}, auth: {auth_state})"
    );
    let _ = std::io::stdout().flush();

    server
        .serve_until(|| SIGNAL_SHUTDOWN.load(Ordering::Acquire))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_loopback_host() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.1.1"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("::"));
        assert!(!is_loopback_host("192.168.1.10"));
    }

    #[test]
    fn test_build_api_key_verifier_sources_and_errors() {
        // No keys -> None
        let none = build_api_key_verifier(&[], None, None).expect("no keys");
        assert!(none.is_none());

        // Empty env var -> error
        assert!(build_api_key_verifier(&[], None, Some("")).is_err());

        // Env + CLI + file combined
        let dir =
            std::env::temp_dir().join(format!("castforge_api_key_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let key_file = dir.join("keys.txt");
        std::fs::write(&key_file, "# comment\n\nsk-from-file\n  sk-file-2  \n")
            .expect("write key file");

        let cli = vec!["sk-from-cli".to_string()];
        let verifier = build_api_key_verifier(&cli, Some(&key_file), Some("sk-from-env"))
            .expect("build verifier")
            .expect("verifier enabled");
        assert_eq!(verifier.key_count(), 4);
        assert!(verifier.verify_token(Some("sk-from-cli")));
        assert!(verifier.verify_token(Some("sk-from-env")));
        assert!(verifier.verify_token(Some("sk-from-file")));
        assert!(verifier.verify_token(Some("sk-file-2")));
        assert!(!verifier.verify_token(Some("sk-unknown")));

        // Empty key file -> error
        let empty_file = dir.join("empty.txt");
        std::fs::write(&empty_file, "# only comments\n\n").expect("write empty file");
        assert!(build_api_key_verifier(&[], Some(&empty_file), None).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
