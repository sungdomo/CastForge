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
        self.session.run_typed_bytes(inputs)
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

struct LabeledSecretKeys(Vec<(String, String)>);

impl Drop for LabeledSecretKeys {
    fn drop(&mut self) {
        for (_, secret) in &mut self.0 {
            zeroize_string(secret);
        }
    }
}

struct LoadedApiKeyAuth {
    verifier: Arc<ApiKeyVerifier>,
    sources: Vec<&'static str>,
}

fn load_api_key_auth(
    cli_keys: &[String],
    api_key_file: Option<&Path>,
    env_api_key: Option<&str>,
) -> Result<Option<LoadedApiKeyAuth>> {
    let mut keys = LabeledSecretKeys(Vec::new());
    let mut sources = Vec::new();

    if !cli_keys.is_empty() {
        sources.push("--api-key");
        let multiple_cli_keys = cli_keys.len() > 1;
        for (idx, key) in cli_keys.iter().enumerate() {
            let label = if multiple_cli_keys {
                format!("--api-key #{}", idx + 1)
            } else {
                "--api-key".to_string()
            };
            keys.0.push((label, key.clone()));
        }
    }

    if let Some(env_key) = env_api_key {
        sources.push(API_KEY_ENV_VAR);
        keys.0
            .push((API_KEY_ENV_VAR.to_string(), env_key.to_string()));
    }

    if let Some(path) = api_key_file {
        let contents = SecretString(
            std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read API key file `{}`", path.display()))?,
        );
        let mut file_key_count = 0usize;
        for (idx, line) in contents.0.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let label = format!("--api-key-file `{}` line {}", path.display(), idx + 1);
            keys.0.push((label, trimmed.to_string()));
            file_key_count += 1;
        }
        if file_key_count == 0 {
            anyhow::bail!("API key file `{}` contains no usable keys", path.display());
        }
        sources.push("--api-key-file");
    }

    if keys.0.is_empty() {
        return Ok(None);
    }

    let verifier = ApiKeyVerifier::from_labeled_keys(
        keys.0
            .iter()
            .map(|(label, secret)| (label.as_str(), secret.as_str())),
    )
    .map_err(|e| anyhow::anyhow!("{}", e.message()))?;

    Ok(Some(LoadedApiKeyAuth {
        verifier: Arc::new(verifier),
        sources,
    }))
}

#[cfg(test)]
fn build_api_key_verifier(
    cli_keys: &[String],
    api_key_file: Option<&Path>,
    env_api_key: Option<&str>,
) -> Result<Option<Arc<ApiKeyVerifier>>> {
    Ok(load_api_key_auth(cli_keys, api_key_file, env_api_key)?.map(|auth| auth.verifier))
}

fn format_startup_banner(
    model_name: &str,
    addr: std::net::SocketAddr,
    worker_count: usize,
    auth: Option<&LoadedApiKeyAuth>,
) -> String {
    match auth {
        Some(loaded) => {
            let key_count = loaded.verifier.key_count();
            let key_word = if key_count == 1 { "key" } else { "keys" };
            let source_list = loaded.sources.join(", ");
            format!(
                "CastForge serving model `{model_name}` on http://{addr} \
                 (workers: {worker_count}, auth: enabled; {key_count} {key_word} from \
                 {source_list})"
            )
        }
        None => format!(
            "CastForge serving model `{model_name}` on http://{addr} \
             (workers: {worker_count}, auth: disabled)"
        ),
    }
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
    let loaded_auth = load_api_key_auth(
        opts.api_keys,
        opts.api_key_file,
        env_api_key.as_ref().map(|s| s.0.as_str()),
    )?;

    if !opts.api_keys.is_empty() {
        eprintln!(
            "Warning: --api-key arguments can appear in process listings; prefer \
             --api-key-file or {API_KEY_ENV_VAR} in production."
        );
    }

    if loaded_auth.is_none() && !is_loopback_host(opts.host) {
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

    let api_key_verifier = loaded_auth.as_ref().map(|auth| Arc::clone(&auth.verifier));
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

    let banner = format_startup_banner(&model_name, addr, worker_count, loaded_auth.as_ref());
    println!("{banner}");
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

    #[test]
    fn test_build_api_key_verifier_source_aware_whitespace_errors() {
        let secret = "sk-secret-do-not-leak";

        // Single --api-key with leading/trailing/internal whitespace or empty.
        for bad in [
            format!(" {secret}"),
            format!("{secret} "),
            format!("{secret} extra"),
            "   ".to_string(),
        ] {
            let err = build_api_key_verifier(&[bad], None, None)
                .expect_err("whitespace --api-key must fail");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("--api-key") && msg.contains("whitespace"),
                "expected source-aware whitespace error for --api-key, got: {msg}"
            );
            assert!(
                !msg.contains("verifier API key") && !msg.contains(secret),
                "error must not contain verifier jargon or secret: {msg}"
            );
        }

        // Repeated --api-key reports 1-based index of failing flag.
        let repeated_err = build_api_key_verifier(
            &["sk-valid-first".to_string(), format!("{secret} ")],
            None,
            None,
        )
        .expect_err("second repeated --api-key with trailing space must fail");
        let repeated_msg = format!("{repeated_err:#}");
        assert!(
            repeated_msg.contains("--api-key #2") && repeated_msg.contains("whitespace"),
            "expected --api-key #2 error, got: {repeated_msg}"
        );
        assert!(!repeated_msg.contains("verifier API key") && !repeated_msg.contains(secret));

        // CASTFORGE_API_KEY with padding or whitespace-only.
        for bad_env in [
            format!(" {secret}"),
            format!("{secret} "),
            "   ".to_string(),
        ] {
            let err = build_api_key_verifier(&[], None, Some(&bad_env))
                .expect_err("whitespace env key must fail");
            let msg = format!("{err:#}");
            assert!(
                msg.contains(API_KEY_ENV_VAR) && msg.contains("whitespace"),
                "expected CASTFORGE_API_KEY whitespace error, got: {msg}"
            );
            assert!(!msg.contains("verifier API key") && !msg.contains(secret));
        }

        // --api-key-file trims outer whitespace on valid lines and reports path + 1-based line
        // number for internal whitespace.
        let dir = std::env::temp_dir().join(format!(
            "castforge_api_key_whitespace_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let key_file = dir.join("rotated.txt");
        std::fs::write(
            &key_file,
            format!("# rotated keys\n\n  sk-valid-indented  \n  {secret} broken  \n"),
        )
        .expect("write rotated key file");

        let file_err = build_api_key_verifier(&[], Some(&key_file), None)
            .expect_err("internal whitespace in key file must fail");
        let file_msg = format!("{file_err:#}");
        let expected_path = key_file.display().to_string();
        assert!(
            file_msg.contains("--api-key-file")
                && file_msg.contains(&expected_path)
                && file_msg.contains("line 4")
                && file_msg.contains("whitespace"),
            "expected file path and line 4 in error, got: {file_msg}"
        );
        assert!(!file_msg.contains("verifier API key") && !file_msg.contains(secret));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_startup_banner_with_and_without_auth() {
        let addr: std::net::SocketAddr = "127.0.0.1:8080".parse().expect("parse addr");

        let disabled = format_startup_banner("demo_model", addr, 2, None);
        assert_eq!(
            disabled,
            "CastForge serving model `demo_model` on http://127.0.0.1:8080 \
             (workers: 2, auth: disabled)"
        );

        let single_auth = load_api_key_auth(&[], None, Some("sk-env-secret"))
            .expect("load env auth")
            .expect("auth enabled");
        let single_banner = format_startup_banner("demo_model", addr, 1, Some(&single_auth));
        assert!(
            single_banner.contains("auth: enabled; 1 key from CASTFORGE_API_KEY"),
            "unexpected single-key banner: {single_banner}"
        );
        assert!(!single_banner.contains("sk-env-secret"));

        let multi_auth = load_api_key_auth(
            &["sk-cli-1".to_string(), "sk-cli-2".to_string()],
            None,
            Some("sk-env-secret"),
        )
        .expect("load multi auth")
        .expect("auth enabled");
        let multi_banner = format_startup_banner("demo_model", addr, 4, Some(&multi_auth));
        assert!(
            multi_banner.contains("auth: enabled; 3 keys from --api-key, CASTFORGE_API_KEY"),
            "unexpected multi-key banner: {multi_banner}"
        );
        assert!(!multi_banner.contains("sk-cli-1"));
        assert!(!multi_banner.contains("sk-env-secret"));
    }
}
