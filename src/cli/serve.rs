//! Opt-in `castforge serve` HTTP server runner backed by [`CastForgeSession`] and
//! `castforge-serving`.

use crate::cli::output::{status_eprintln, verbose_eprintln};
use crate::codegen::sidecar_path_for_lib;
use crate::ffi::{CastForgeDType, CastForgeSession, CompiledExecutionWorkspace};
use anyhow::{Context, Result};
use castforge_serving::{
    AccessLogFormat, ApiKeyVerifier, ArtifactFingerprint, CASTFORGE_PLATFORM, HttpServer,
    HttpServerConfig, InferenceBackend, KServeDataType, LoadedModelVersion, ModelControlMode,
    ModelFingerprint, ModelLoadOutcome, ModelLoader, ModelMetadataResponse, ModelRegistry,
    ModelVersionPolicy, ServingError, ServingResult, TensorMetadata, VersionFingerprint,
    validate_decoded_model_name, validate_version_dir_name,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CastForgeSession>();
    assert_send::<CompiledExecutionWorkspace>();
    assert_send_sync::<SessionInferenceBackend>();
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

const MAX_DEFAULT_WORKSPACE_POOL_CAPACITY: usize = 64;

fn default_workspace_pool_capacity() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, MAX_DEFAULT_WORKSPACE_POOL_CAPACITY)
}

fn lock_workspace_pool(
    pool: &Mutex<Vec<CompiledExecutionWorkspace>>,
) -> MutexGuard<'_, Vec<CompiledExecutionWorkspace>> {
    pool.lock().unwrap_or_else(PoisonError::into_inner)
}

struct PooledWorkspaceGuard<'a> {
    pool: &'a Mutex<Vec<CompiledExecutionWorkspace>>,
    capacity: usize,
    workspace: Option<CompiledExecutionWorkspace>,
}

impl Drop for PooledWorkspaceGuard<'_> {
    fn drop(&mut self) {
        let Some(workspace) = self.workspace.take() else {
            return;
        };
        if self.capacity == 0 || std::thread::panicking() {
            return;
        }
        let mut rejected = None;
        {
            let mut pool = lock_workspace_pool(self.pool);
            if pool.len() < self.capacity {
                pool.push(workspace);
            } else {
                rejected = Some(workspace);
            }
        }
        drop(rejected);
    }
}

/// [`InferenceBackend`] adapter sharing a single compiled [`CastForgeSession`] across HTTP worker
/// threads with a bounded pool of reusable [`CompiledExecutionWorkspace`] instances.
pub struct SessionInferenceBackend {
    session: Arc<CastForgeSession>,
    metadata: ModelMetadataResponse,
    workspace_pool: Mutex<Vec<CompiledExecutionWorkspace>>,
    workspace_pool_capacity: usize,
    created_workspaces: AtomicUsize,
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
    /// Builds a KServe v2 backend adapter from a precompiled [`CastForgeSession`] using its
    /// compiled function name and default version `"1"`.
    pub fn new(session: Arc<CastForgeSession>) -> Result<Self> {
        let name = session.function_name().to_string();
        Self::new_with_name_and_version(session, name, "1".to_string())
    }

    /// Builds a KServe v2 backend adapter with an explicit repository model name and version.
    pub fn new_with_name_and_version(
        session: Arc<CastForgeSession>,
        model_name: String,
        version: String,
    ) -> Result<Self> {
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
            name: model_name,
            versions: vec![version],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs,
            outputs,
        };
        let workspace_pool_capacity = default_workspace_pool_capacity();
        Ok(Self {
            session,
            metadata,
            workspace_pool: Mutex::new(Vec::with_capacity(workspace_pool_capacity)),
            workspace_pool_capacity,
            created_workspaces: AtomicUsize::new(0),
        })
    }

    /// Configures the maximum number of [`CompiledExecutionWorkspace`] instances retained in this
    /// backend's pool.
    pub fn with_workspace_pool_capacity(mut self, capacity: usize) -> Self {
        self.workspace_pool_capacity = capacity;
        let mut pool = lock_workspace_pool(&self.workspace_pool);
        if pool.len() > capacity {
            pool.truncate(capacity);
        }
        drop(pool);
        self
    }

    /// Returns the maximum number of workspaces retained in this backend's pool.
    pub fn workspace_pool_capacity(&self) -> usize {
        self.workspace_pool_capacity
    }

    /// Returns the number of idle workspaces currently stored in this backend's pool.
    pub fn pooled_workspace_count(&self) -> usize {
        lock_workspace_pool(&self.workspace_pool).len()
    }

    /// Returns the total number of workspaces created by this backend over its lifetime.
    pub fn created_workspace_count(&self) -> usize {
        self.created_workspaces.load(Ordering::Relaxed)
    }

    fn checkout_workspace(&self) -> Result<PooledWorkspaceGuard<'_>, String> {
        let existing = lock_workspace_pool(&self.workspace_pool).pop();
        let workspace = match existing {
            Some(ws) => ws,
            None => {
                let ws = self.session.create_compiled_workspace()?;
                self.created_workspaces.fetch_add(1, Ordering::Relaxed);
                ws
            }
        };
        Ok(PooledWorkspaceGuard {
            pool: &self.workspace_pool,
            capacity: self.workspace_pool_capacity,
            workspace: Some(workspace),
        })
    }
}

/// Filesystem-backed [`ModelLoader`] discovering `<repo_root>/<model>/<version>/*.so` artifacts
/// and verifying every `.castforge.json` sidecar via [`CastForgeSession::from_precompiled_lib`].
pub struct FilesystemModelLoader {
    repo_root: PathBuf,
    workspace_pool_capacity: usize,
    version_policy: ModelVersionPolicy,
}

impl FilesystemModelLoader {
    /// Canonicalizes and validates `repo_root` as an existing directory.
    pub fn new(repo_root: &Path) -> Result<Self> {
        let canonical = std::fs::canonicalize(repo_root).with_context(|| {
            format!(
                "Failed to resolve model repository directory `{}`",
                repo_root.display()
            )
        })?;
        if !canonical.is_dir() {
            anyhow::bail!(
                "Model repository path `{}` is not a directory",
                repo_root.display()
            );
        }
        Ok(Self {
            repo_root: canonical,
            workspace_pool_capacity: default_workspace_pool_capacity(),
            version_policy: ModelVersionPolicy::default(),
        })
    }

    /// Configures the per-model-version workspace pool capacity used for loaded backends.
    pub fn with_workspace_pool_capacity(mut self, capacity: usize) -> Self {
        self.workspace_pool_capacity = capacity;
        self
    }

    /// Configures the [`ModelVersionPolicy`] used to filter discovered version directories
    /// (defaults to `latest:1`).
    pub fn with_version_policy(mut self, policy: ModelVersionPolicy) -> Self {
        self.version_policy = policy;
        self
    }

    fn ensure_within_repo(&self, path: &Path) -> ServingResult<PathBuf> {
        let canonical = std::fs::canonicalize(path).map_err(|e| {
            eprintln!(
                "castforge-serve: failed to resolve repository path `{}`: {e}",
                path.display()
            );
            ServingError::invalid_arg("failed to resolve model repository entry")
        })?;
        if !canonical.starts_with(&self.repo_root) {
            eprintln!(
                "castforge-serve: path `{}` escapes model repository root `{}`",
                path.display(),
                self.repo_root.display()
            );
            return Err(ServingError::invalid_arg(
                "model entry escapes model repository root",
            ));
        }
        Ok(canonical)
    }

    fn list_top_level_model_names(&self) -> ServingResult<Vec<String>> {
        let entries = std::fs::read_dir(&self.repo_root).map_err(|e| {
            eprintln!(
                "castforge-serve: failed to read model repository `{}`: {e}",
                self.repo_root.display()
            );
            ServingError::protocol("failed to read model repository directory")
        })?;
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| {
                eprintln!("castforge-serve: failed to read repository entry: {e}");
                ServingError::protocol("failed to read repository entry")
            })?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if validate_decoded_model_name(&name).is_err() {
                continue;
            }
            let Ok(canonical) = self.ensure_within_repo(&entry.path()) else {
                continue;
            };
            if canonical.is_dir() {
                names.push(name);
            }
        }
        names.sort();
        Ok(names)
    }

    fn resolve_version_artifact(
        &self,
        validated: &str,
        ver_name: &str,
        entry_path: &Path,
    ) -> Result<Option<PathBuf>, (PathBuf, String)> {
        let ver_dir = self
            .ensure_within_repo(entry_path)
            .map_err(|err| (entry_path.to_path_buf(), err.message().to_string()))?;
        if !ver_dir.is_dir() {
            return Ok(None);
        }

        let mut so_files = Vec::new();
        let files = std::fs::read_dir(&ver_dir).map_err(|e| {
            eprintln!(
                "castforge-serve: failed to read version directory `{}`: {e}",
                ver_dir.display()
            );
            (
                ver_dir.clone(),
                format!("failed to read version directory `{validated}/{ver_name}`"),
            )
        })?;
        for f in files {
            let f = f.map_err(|e| {
                eprintln!(
                    "castforge-serve: failed to read artifact entry in `{}`: {e}",
                    ver_dir.display()
                );
                (
                    ver_dir.clone(),
                    format!("failed to read artifact entry in `{validated}/{ver_name}`"),
                )
            })?;
            let path = f.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("so") {
                let canonical_so = self
                    .ensure_within_repo(&path)
                    .map_err(|err| (path.clone(), err.message().to_string()))?;
                if canonical_so.is_file() {
                    let sidecar = sidecar_path_for_lib(&canonical_so);
                    if sidecar.exists() {
                        let _ = self
                            .ensure_within_repo(&sidecar)
                            .map_err(|err| (canonical_so.clone(), err.message().to_string()))?;
                    }
                    so_files.push(canonical_so);
                }
            }
        }
        if so_files.is_empty() {
            return Err((
                ver_dir,
                format!("version directory `{validated}/{ver_name}` contains no `.so` artifact"),
            ));
        }
        if so_files.len() > 1 {
            return Err((
                ver_dir,
                format!(
                    "version directory `{validated}/{ver_name}` contains multiple `.so` artifacts"
                ),
            ));
        }
        Ok(Some(so_files.remove(0)))
    }

    #[cfg(test)]
    fn discover_model_versions(&self, model_name: &str) -> ServingResult<Vec<(String, PathBuf)>> {
        let validated = validate_decoded_model_name(model_name)?;
        let selected = self.discover_selected_version_entries(validated)?;
        let mut versions = Vec::with_capacity(selected.len());
        for (ver_name, entry_path) in selected {
            match self.resolve_version_artifact(validated, &ver_name, &entry_path) {
                Ok(Some(so_path)) => versions.push((ver_name, so_path)),
                Ok(None) => {}
                Err((_, msg)) => return Err(ServingError::invalid_arg(msg)),
            }
        }
        Ok(versions)
    }

    fn discover_selected_version_entries(
        &self,
        validated: &str,
    ) -> ServingResult<Vec<(String, PathBuf)>> {
        let model_dir = self.repo_root.join(validated);
        if !model_dir.exists() {
            return Err(ServingError::not_found(format!(
                "model `{validated}` not found in repository"
            )));
        }
        let canonical_model_dir = self.ensure_within_repo(&model_dir)?;
        if !canonical_model_dir.is_dir() {
            return Err(ServingError::invalid_arg(format!(
                "model path `{validated}` is not a directory"
            )));
        }

        let entries = std::fs::read_dir(&canonical_model_dir).map_err(|e| {
            eprintln!(
                "castforge-serve: failed to read model directory `{}`: {e}",
                canonical_model_dir.display()
            );
            ServingError::invalid_arg(format!("failed to read model directory `{validated}`"))
        })?;

        let mut version_entries = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| {
                eprintln!("castforge-serve: failed to read version entry for `{validated}`: {e}");
                ServingError::invalid_arg(format!(
                    "failed to read version directory entry for `{validated}`"
                ))
            })?;
            let Some(ver_name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !validate_version_dir_name(&ver_name) {
                continue;
            }
            let path = entry.path();
            if entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            version_entries.push((ver_name, path));
        }
        version_entries.sort_by(|(a, _), (b, _)| {
            a.parse::<u64>()
                .unwrap_or(0)
                .cmp(&b.parse::<u64>().unwrap_or(0))
                .then_with(|| a.cmp(b))
        });
        Ok(self
            .version_policy
            .select_versions(version_entries, |(ver, _)| ver.parse::<u64>().ok()))
    }
}

const MAX_SANITIZED_ERROR_CAUSE_CHARS: usize = 240;

fn classify_load_error(raw: &str, is_backend_init: bool) -> &'static str {
    if is_backend_init {
        if raw.contains("does not support dtype")
            || raw.contains("Unsupported dtype")
            || raw.contains("requires at least 1 output")
        {
            return "unsupported_backend_spec";
        }
        return "load_failed";
    }

    if raw.contains("contains no `.so` artifact") {
        return "missing_artifact";
    }
    if raw.contains("contains multiple `.so` artifacts") {
        return "ambiguous_artifact";
    }

    let lower = raw.to_ascii_lowercase();
    if raw.contains("Failed to read artifact metadata sidecar")
        && (raw.contains("omits sidecar generation")
            || lower.contains("no such file")
            || lower.contains("not found")
            || lower.contains("cannot find the file"))
    {
        return "missing_sidecar";
    }
    if raw.contains("Artifact integrity mismatch") {
        return "integrity_mismatch";
    }
    if raw.contains("Invalid artifact metadata sidecar")
        || raw.contains("Invalid UTF-8 in artifact metadata sidecar")
        || raw.contains("Failed to read artifact metadata sidecar")
        || raw.contains("Artifact metadata `")
        || raw.contains("num_elements mismatch")
        || raw.contains("byte_len mismatch")
        || raw.contains("element count overflow")
        || raw.contains("byte length overflow")
        || raw.contains("overflows usize")
    {
        return "invalid_sidecar";
    }
    if raw.contains("Precompiled artifact has unsupported or mismatched dtype")
        || raw.contains("Precompiled artifact requires at least 1 output")
        || raw.contains("Precompiled artifact requires static non-negative shapes")
        || raw.contains("Unknown CastForgeDType")
        || raw.contains("Unsupported dtype")
        || raw.contains("does not support dtype")
    {
        return "unsupported_backend_spec";
    }
    if raw.contains("Unsupported artifact ABI version")
        || raw.contains("Unsupported compiled session ABI version")
        || raw.contains("Artifact host triple mismatch")
        || raw.contains("dlopen failed")
        || raw.contains("dlsym failed")
        || raw.contains("Failed to read precompiled shared library")
        || raw.contains("Failed to create temporary library directory")
        || raw.contains("Failed to write compiled shared library")
        || raw.contains("Invalid compiled library path")
        || raw.contains("Invalid compiled symbol name")
        || raw.contains("only supported on Unix/Linux hosts")
        || raw.contains("intra_op_num_threads")
    {
        return "abi_or_library_error";
    }
    "load_failed"
}

fn format_repo_relative_label(repo_root: &Path, path: &Path) -> Option<String> {
    path.strip_prefix(repo_root)
        .ok()
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
}

fn is_path_prefix_boundary(prev: Option<char>) -> bool {
    matches!(
        prev,
        None | Some(' ' | '\t' | '\n' | '\r' | '`' | '\'' | '"' | '(' | '[' | ':' | '=' | ',')
    )
}

fn is_path_token_char(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '`' | '\'' | '"' | ')' | ']' | ',' | ';')
}

fn redact_absolute_host_paths(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        let prev = if i == 0 { None } else { Some(chars[i - 1]) };
        let starts_unix_abs = chars[i] == '/'
            && is_path_prefix_boundary(prev)
            && chars
                .get(i + 1)
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
        let starts_win_abs = chars[i].is_ascii_alphabetic()
            && is_path_prefix_boundary(prev)
            && chars.get(i + 1) == Some(&':')
            && matches!(chars.get(i + 2), Some('\\' | '/'));

        if starts_unix_abs || starts_win_abs {
            let start = i;
            i += if starts_win_abs { 3 } else { 1 };
            while i < chars.len() && is_path_token_char(chars[i]) {
                if chars[i] == ':'
                    && chars
                        .get(i + 1)
                        .is_none_or(|next| next.is_whitespace() || matches!(next, '`' | '\'' | '"'))
                {
                    break;
                }
                i += 1;
            }
            if i > start + 1 {
                out.push_str("<host-path>");
            } else {
                out.push(chars[start]);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    for (count, (idx, _)) in input.char_indices().enumerate() {
        if count == max_chars {
            let mut truncated = input[..idx].trim_end().to_string();
            truncated.push_str("...");
            return truncated;
        }
    }
    input.to_string()
}

fn sanitize_load_error_cause(raw: &str, repo_root: &Path, so_path: &Path) -> String {
    let mut sanitized = raw.to_string();
    let sidecar_path = sidecar_path_for_lib(so_path);

    if let Some(rel_sidecar) = format_repo_relative_label(repo_root, &sidecar_path) {
        let sidecar_str = sidecar_path.to_string_lossy();
        sanitized = sanitized.replace(&*sidecar_str, &rel_sidecar);
    }
    if let Some(rel_so) = format_repo_relative_label(repo_root, so_path) {
        let so_str = so_path.to_string_lossy();
        sanitized = sanitized.replace(&*so_str, &rel_so);
    }

    let repo_root_str = repo_root.to_string_lossy();
    let repo_with_slash = format!("{repo_root_str}/");
    let repo_with_backslash = format!("{repo_root_str}\\");
    sanitized = sanitized.replace(&repo_with_slash, "");
    sanitized = sanitized.replace(&repo_with_backslash, "");
    sanitized = sanitized.replace(&*repo_root_str, "<model-repository>");

    let temp_dir = std::env::temp_dir();
    let temp_str = temp_dir.to_string_lossy();
    let trimmed_temp = temp_str.trim_end_matches(['/', '\\']);
    if !trimmed_temp.is_empty() {
        sanitized = sanitized.replace(trimmed_temp, "<temp-dir>");
    }
    if let Ok(canon_temp) = std::fs::canonicalize(&temp_dir) {
        let canon_str = canon_temp.to_string_lossy();
        let trimmed_canon = canon_str.trim_end_matches(['/', '\\']);
        if !trimmed_canon.is_empty() {
            sanitized = sanitized.replace(trimmed_canon, "<temp-dir>");
        }
    }

    sanitized = redact_absolute_host_paths(&sanitized);

    let normalized = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&normalized, MAX_SANITIZED_ERROR_CAUSE_CHARS)
}

fn format_sanitized_load_error(
    model_name: &str,
    version: &str,
    raw: &str,
    repo_root: &Path,
    so_path: &Path,
    is_backend_init: bool,
) -> String {
    let category = classify_load_error(raw, is_backend_init);
    let cause = sanitize_load_error_cause(raw, repo_root, so_path);
    let action = if is_backend_init {
        "failed to initialize backend for"
    } else {
        "failed to load"
    };
    format!("{action} `{model_name}` version `{version}` ({category}): {cause}")
}

impl ModelLoader for FilesystemModelLoader {
    fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
        let mut discovered = Vec::new();
        for model_name in self.list_top_level_model_names()? {
            let model_dir = self.repo_root.join(&model_name);
            let Ok(canonical_model_dir) = self.ensure_within_repo(&model_dir) else {
                continue;
            };
            let Ok(entries) = std::fs::read_dir(&canonical_model_dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Some(ver_name) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if !validate_version_dir_name(&ver_name) {
                    continue;
                }
                if let Ok(ver_dir) = self.ensure_within_repo(&entry.path())
                    && ver_dir.is_dir()
                {
                    discovered.push((model_name.clone(), ver_name));
                }
            }
        }
        Ok(discovered)
    }

    fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
        let outcome = self.load_model_versions(model_name)?;
        if !outcome.failed_versions.is_empty() {
            let mut failed: Vec<(&String, &String)> = outcome.failed_versions.iter().collect();
            failed.sort_by(|(a, _), (b, _)| {
                a.parse::<u64>()
                    .unwrap_or(0)
                    .cmp(&b.parse::<u64>().unwrap_or(0))
                    .then_with(|| a.cmp(b))
            });
            let summary = failed
                .into_iter()
                .map(|(_, reason)| reason.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            return Err(ServingError::invalid_arg(summary));
        }
        Ok(outcome.loaded)
    }

    fn load_model_versions(&self, model_name: &str) -> ServingResult<ModelLoadOutcome> {
        let validated = validate_decoded_model_name(model_name)?;
        let version_entries = self.discover_selected_version_entries(validated)?;

        let mut outcome = ModelLoadOutcome::default();
        for (version, entry_path) in version_entries {
            let so_path = match self.resolve_version_artifact(validated, &version, &entry_path) {
                Ok(Some(path)) => path,
                Ok(None) => continue,
                Err((err_path, raw_msg)) => {
                    outcome.failed_versions.insert(
                        version.clone(),
                        format_sanitized_load_error(
                            validated,
                            &version,
                            &raw_msg,
                            &self.repo_root,
                            &err_path,
                            false,
                        ),
                    );
                    continue;
                }
            };

            let session = match CastForgeSession::from_precompiled_lib(&so_path, None) {
                Ok(session) => session,
                Err(e) => {
                    eprintln!(
                        "castforge-serve: failed to load `{validated}` version `{version}` from \
                         `{}`: {e}",
                        so_path.display()
                    );
                    outcome.failed_versions.insert(
                        version.clone(),
                        format_sanitized_load_error(
                            validated,
                            &version,
                            &e,
                            &self.repo_root,
                            &so_path,
                            false,
                        ),
                    );
                    continue;
                }
            };

            let backend = match SessionInferenceBackend::new_with_name_and_version(
                Arc::new(session),
                validated.to_string(),
                version.clone(),
            ) {
                Ok(backend) => backend.with_workspace_pool_capacity(self.workspace_pool_capacity),
                Err(e) => {
                    let raw = format!("{e:#}");
                    eprintln!(
                        "castforge-serve: failed to initialize backend for `{validated}` version \
                         `{version}`: {raw}"
                    );
                    outcome.failed_versions.insert(
                        version.clone(),
                        format_sanitized_load_error(
                            validated,
                            &version,
                            &raw,
                            &self.repo_root,
                            &so_path,
                            true,
                        ),
                    );
                    continue;
                }
            };

            outcome.loaded.push(LoadedModelVersion {
                version,
                backend: Arc::new(backend),
            });
        }

        if outcome.loaded.is_empty() && outcome.failed_versions.is_empty() {
            return Err(ServingError::invalid_arg(format!(
                "no valid version directories found for model `{validated}` matching policy `{}`",
                self.version_policy
            )));
        }
        Ok(outcome)
    }

    fn discover_model_fingerprints(&self) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
        let mut out = BTreeMap::new();
        for model_name in self.list_top_level_model_names()? {
            let model_dir = self.repo_root.join(&model_name);
            let Ok(canonical_model_dir) = self.ensure_within_repo(&model_dir) else {
                continue;
            };
            if !canonical_model_dir.is_dir() {
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&canonical_model_dir) else {
                continue;
            };
            let mut candidate_dirs = Vec::new();
            for entry in entries.flatten() {
                let Some(ver_name) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if !validate_version_dir_name(&ver_name) {
                    continue;
                }
                let Ok(ver_dir) = self.ensure_within_repo(&entry.path()) else {
                    continue;
                };
                if !ver_dir.is_dir() {
                    continue;
                }
                candidate_dirs.push((ver_name, ver_dir));
            }
            candidate_dirs.sort_by(|(a, _), (b, _)| {
                a.parse::<u64>()
                    .unwrap_or(0)
                    .cmp(&b.parse::<u64>().unwrap_or(0))
            });
            let selected_dirs = self
                .version_policy
                .select_versions(candidate_dirs, |(ver, _)| ver.parse::<u64>().ok());

            let mut versions = Vec::with_capacity(selected_dirs.len());
            for (ver_name, ver_dir) in selected_dirs {
                let mut so_files = Vec::new();
                if let Ok(files) = std::fs::read_dir(&ver_dir) {
                    for f in files.flatten() {
                        let path = f.path();
                        if path.extension().and_then(|ext| ext.to_str()) == Some("so")
                            && let Ok(canonical_so) = self.ensure_within_repo(&path)
                            && canonical_so.is_file()
                        {
                            so_files.push(canonical_so);
                        }
                    }
                }
                so_files.sort();
                let mut artifacts = Vec::with_capacity(so_files.len());
                for so_path in &so_files {
                    let artifact_name = so_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default()
                        .to_string();
                    let so_meta = std::fs::metadata(so_path).ok();
                    let artifact_len = so_meta.as_ref().map(std::fs::Metadata::len);
                    let artifact_modified = so_meta.and_then(|m| m.modified().ok());
                    let sidecar = sidecar_path_for_lib(so_path);
                    let (sidecar_len, sidecar_modified) = if sidecar.exists()
                        && let Ok(canonical_sidecar) = self.ensure_within_repo(&sidecar)
                        && let Ok(sidecar_meta) = std::fs::metadata(&canonical_sidecar)
                    {
                        (Some(sidecar_meta.len()), sidecar_meta.modified().ok())
                    } else {
                        (None, None)
                    };
                    artifacts.push(ArtifactFingerprint {
                        artifact_name,
                        artifact_len,
                        artifact_modified,
                        sidecar_len,
                        sidecar_modified,
                    });
                }
                artifacts.sort_by(|a, b| a.artifact_name.cmp(&b.artifact_name));
                let fp = if let [single] = artifacts.as_slice() {
                    VersionFingerprint {
                        version: ver_name,
                        artifact_name: single.artifact_name.clone(),
                        artifact_len: single.artifact_len,
                        artifact_modified: single.artifact_modified,
                        sidecar_len: single.sidecar_len,
                        sidecar_modified: single.sidecar_modified,
                        artifacts,
                    }
                } else {
                    VersionFingerprint {
                        version: ver_name,
                        artifact_name: String::new(),
                        artifact_len: None,
                        artifact_modified: None,
                        sidecar_len: None,
                        sidecar_modified: None,
                        artifacts,
                    }
                };
                versions.push(fp);
            }
            out.insert(model_name, ModelFingerprint { versions });
        }
        Ok(out)
    }
}

impl InferenceBackend for SessionInferenceBackend {
    fn metadata(&self) -> &ModelMetadataResponse {
        &self.metadata
    }

    fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
        let mut guard = self.checkout_workspace()?;
        let Some(workspace) = guard.workspace.as_mut() else {
            return Err("checked-out execution workspace missing".to_string());
        };
        self.session.run_typed_with_workspace(inputs, workspace)?;
        let num_outputs = workspace.num_outputs();
        let mut outputs = Vec::with_capacity(num_outputs);
        for idx in 0..num_outputs {
            let bytes = workspace.output_bytes(idx).ok_or_else(|| {
                format!("Workspace output index {idx} out of bounds for {num_outputs} output(s)")
            })?;
            outputs.push(bytes.to_vec());
        }
        Ok(outputs)
    }
}

/// Environment variable providing an accepted API key for `castforge serve`.
pub const API_KEY_ENV_VAR: &str = "CASTFORGE_API_KEY";

/// Configuration options passed from `castforge serve` CLI arguments.
#[derive(Debug, Clone)]
pub struct ServeOptions<'a> {
    /// Optional path to a single precompiled `.so` shared library artifact.
    pub model: Option<&'a Path>,
    /// Optional path to a multi-model repository directory (`<dir>/<model>/<version>/*.so`).
    pub model_repository: Option<&'a Path>,
    /// Optional explicit path to the `.castforge.json` metadata sidecar (single-model mode only).
    pub metadata: Option<&'a Path>,
    /// Model repository lifecycle control mode (`none`, `explicit`, or `poll`).
    pub model_control_mode: ModelControlMode,
    /// Optional repository polling interval in seconds (only valid when
    /// `model_control_mode == ModelControlMode::Poll`; defaults to `15`).
    pub repository_poll_secs: Option<u64>,
    /// Model version selection policy for `--model-repository` (defaults to `latest:1`).
    pub model_version_policy: ModelVersionPolicy,
    /// Exit immediately at startup if any model in `--model-repository` fails to load.
    pub exit_on_error: bool,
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
    /// Optional inline API keys accepted on protected `/v2/models/*` and `/v2/repository/*` routes.
    pub api_keys: &'a [String],
    /// Optional path to a newline-delimited file of accepted API keys.
    pub api_key_file: Option<&'a Path>,
    /// Whether to expose Prometheus `/metrics` and KServe v2 `/v2/models/*/stats` endpoints.
    pub metrics_enabled: bool,
    /// Optional dedicated TCP port for Prometheus `/metrics` scraping.
    pub metrics_port: Option<u16>,
    /// Optional bind host address for the dedicated Prometheus `/metrics` listener.
    pub metrics_address: Option<&'a str>,
    /// Optional maximum combined batch size for opt-in dynamic batching (`None` disables batching).
    pub max_batch_size: Option<usize>,
    /// Optional maximum queue delay in microseconds before dispatching a partial batch.
    pub max_batch_delay_us: Option<u64>,
    /// Optional preferred batch sizes that trigger immediate dispatch when reached.
    pub preferred_batch_sizes: &'a [usize],
    /// Whether to emit per-request HTTP access logs to stderr.
    pub access_log: bool,
    /// Optional structured access log output format (`text` or `json`; defaults to `text`).
    pub log_format: Option<AccessLogFormat>,
    /// Whether to include `/v2/health/*`, `/health`, and `/metrics` probes in access logs.
    pub access_log_health: bool,
}

fn validate_session_dynamic_batching(metadata: &ModelMetadataResponse) -> Result<()> {
    for (kind, specs) in [("input", &metadata.inputs), ("output", &metadata.outputs)] {
        for spec in specs {
            if spec.shape.len() < 2 {
                anyhow::bail!(
                    "dynamic batching requires rank >= 2 (a leading batch dimension of 1 plus at \
                     least one inner dimension), but {kind} tensor `{}` has shape {:?} (rank {}); \
                     reshape the tensor to include an inner dimension such as [1, 1] or disable \
                     --max-batch-size",
                    spec.name,
                    spec.shape,
                    spec.shape.len()
                );
            }
            if spec.shape[0] != 1 {
                anyhow::bail!(
                    "dynamic batching with precompiled static artifact `{}` requires leading \
                     batch dimension 1, but {kind} tensor `{}` has shape {:?}",
                    metadata.name,
                    spec.name,
                    spec.shape
                );
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValidatedServeOptions {
    repository_poll_secs: Option<u64>,
    log_format: AccessLogFormat,
}

fn validate_serve_options(opts: &ServeOptions<'_>) -> Result<ValidatedServeOptions> {
    match (opts.model, opts.model_repository) {
        (Some(_), Some(_)) => {
            anyhow::bail!("--model and --model-repository cannot be used together");
        }
        (None, None) => {
            anyhow::bail!("either --model or --model-repository must be specified");
        }
        (None, Some(_)) if opts.metadata.is_some() => {
            anyhow::bail!("--metadata cannot be used with --model-repository");
        }
        (Some(_), None) if opts.model_control_mode != ModelControlMode::None => {
            anyhow::bail!(
                "--model-control-mode {} requires --model-repository",
                opts.model_control_mode.as_str()
            );
        }
        (Some(_), None) if opts.repository_poll_secs.is_some() => {
            anyhow::bail!(
                "--repository-poll-secs requires --model-repository and --model-control-mode poll"
            );
        }
        (Some(_), None) if opts.exit_on_error => {
            anyhow::bail!("--exit-on-error requires --model-repository");
        }
        (Some(_), None) if opts.model_version_policy != ModelVersionPolicy::default() => {
            anyhow::bail!("--model-version-policy requires --model-repository");
        }
        (None, Some(_))
            if opts.model_control_mode != ModelControlMode::Poll
                && opts.repository_poll_secs.is_some() =>
        {
            anyhow::bail!("--repository-poll-secs requires --model-control-mode poll");
        }
        (None, Some(_))
            if opts.model_control_mode == ModelControlMode::Poll
                && opts.repository_poll_secs == Some(0) =>
        {
            anyhow::bail!("--repository-poll-secs must be >= 1");
        }
        _ => {}
    }

    if opts.model_repository.is_some() {
        opts.model_version_policy
            .validate()
            .map_err(|e| anyhow::anyhow!("{}", e.message()))?;
        if opts.max_batch_size.is_some() {
            anyhow::bail!(
                "--max-batch-size is not supported with --model-repository; use single-model \
                 --model mode for dynamic batching"
            );
        }
    }

    if !opts.access_log {
        if opts.log_format.is_some() {
            anyhow::bail!("--log-format cannot be used with --access-log=false");
        }
        if opts.access_log_health {
            anyhow::bail!("--access-log-health cannot be used with --access-log=false");
        }
    }

    if opts.host.trim().is_empty() {
        anyhow::bail!("--host must not be empty");
    }
    if opts.workers == Some(0) {
        anyhow::bail!("--workers must be >= 1");
    }
    if opts.max_body_bytes == 0 {
        anyhow::bail!("--max-body-bytes must be >= 1");
    }
    if let Some(origin) = opts.cors_allow_origin {
        if origin.trim().is_empty() {
            anyhow::bail!("--cors-allow-origin must not be empty or whitespace-only");
        }
        if origin.bytes().any(|b| b.is_ascii_control()) {
            anyhow::bail!("--cors-allow-origin must not contain ASCII control characters");
        }
    }
    if !opts.metrics_enabled && (opts.metrics_port.is_some() || opts.metrics_address.is_some()) {
        anyhow::bail!("--metrics-port and --metrics-address cannot be used with --metrics=false");
    }
    if opts.metrics_address.is_some() && opts.metrics_port.is_none() {
        anyhow::bail!("--metrics-address requires --metrics-port");
    }
    if let Some(metrics_address) = opts.metrics_address
        && metrics_address.trim().is_empty()
    {
        anyhow::bail!("--metrics-address must not be empty");
    }
    match opts.max_batch_size {
        None => {
            if opts.max_batch_delay_us.is_some() {
                anyhow::bail!("--max-batch-delay-us requires --max-batch-size");
            }
            if !opts.preferred_batch_sizes.is_empty() {
                anyhow::bail!("--preferred-batch-size requires --max-batch-size");
            }
        }
        Some(0) => {
            anyhow::bail!("--max-batch-size must be >= 1");
        }
        Some(max_batch) => {
            for &pref in opts.preferred_batch_sizes {
                if pref == 0 || pref > max_batch {
                    anyhow::bail!(
                        "--preferred-batch-size {pref} must be between 1 and --max-batch-size \
                         ({max_batch})"
                    );
                }
            }
        }
    }

    let repository_poll_secs = (opts.model_control_mode == ModelControlMode::Poll).then_some(
        opts.repository_poll_secs
            .unwrap_or(crate::cli::args::DEFAULT_SERVE_REPOSITORY_POLL_SECS),
    );
    let log_format = opts.log_format.unwrap_or(AccessLogFormat::Text);

    Ok(ValidatedServeOptions {
        repository_poll_secs,
        log_format,
    })
}

fn build_http_server_config(
    opts: &ServeOptions<'_>,
    api_key_verifier: Option<Arc<ApiKeyVerifier>>,
) -> Result<HttpServerConfig> {
    let validated = validate_serve_options(opts)?;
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
        metrics_enabled: opts.metrics_enabled,
        metrics_host: opts.metrics_address.map(str::to_owned),
        metrics_port: opts.metrics_port,
        max_batch_size: opts.max_batch_size,
        max_batch_delay: opts.max_batch_delay_us.map(Duration::from_micros),
        preferred_batch_sizes: opts.preferred_batch_sizes.to_vec(),
        access_log_enabled: opts.access_log,
        access_log_format: validated.log_format,
        access_log_health: opts.access_log_health,
        ..HttpServerConfig::default()
    };
    if let Some(workers) = opts.workers {
        config.workers = workers;
        config.max_queue_size = workers.saturating_mul(4).max(16);
        config.max_idle_connections = workers.saturating_mul(16).max(16);
    }
    config
        .validate()
        .map_err(|e| anyhow::anyhow!("{}", e.message()))?;
    Ok(config)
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

fn effective_metrics_host<'a>(opts: &'a ServeOptions<'a>) -> &'a str {
    if opts.metrics_port.is_some() {
        opts.metrics_address.unwrap_or(opts.host)
    } else {
        opts.host
    }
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

fn format_auth_clause(auth: Option<&LoadedApiKeyAuth>) -> String {
    match auth {
        Some(loaded) => {
            let key_count = loaded.verifier.key_count();
            let key_word = if key_count == 1 { "key" } else { "keys" };
            let source_list = loaded.sources.join(", ");
            format!("auth: enabled; {key_count} {key_word} from {source_list}")
        }
        None => "auth: disabled".to_string(),
    }
}

fn format_metrics_clause(metrics_addr: Option<std::net::SocketAddr>) -> String {
    match metrics_addr {
        Some(addr) => format!(", metrics: http://{addr}/metrics"),
        None => String::new(),
    }
}

fn format_startup_banner(
    model_name: &str,
    addr: std::net::SocketAddr,
    metrics_addr: Option<std::net::SocketAddr>,
    worker_count: usize,
    auth: Option<&LoadedApiKeyAuth>,
) -> String {
    let auth_clause = format_auth_clause(auth);
    let metrics_clause = format_metrics_clause(metrics_addr);
    format!(
        "CastForge serving model `{model_name}` on http://{addr} \
         (workers: {worker_count}{metrics_clause}, {auth_clause})"
    )
}

fn format_repository_startup_banner(
    loaded: &[(String, Vec<String>)],
    addr: std::net::SocketAddr,
    metrics_addr: Option<std::net::SocketAddr>,
    worker_count: usize,
    control_mode: ModelControlMode,
    poll_interval_secs: Option<u64>,
    auth: Option<&LoadedApiKeyAuth>,
) -> String {
    let auth_clause = format_auth_clause(auth);
    let metrics_clause = format_metrics_clause(metrics_addr);
    let model_list = if loaded.is_empty() {
        "none".to_string()
    } else {
        loaded
            .iter()
            .map(|(name, vers)| format!("{name}[v{}]", vers.join(",v")))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let poll_clause = match poll_interval_secs {
        Some(secs) if control_mode == ModelControlMode::Poll => {
            format!(", poll-interval: {secs}s")
        }
        _ => String::new(),
    };
    format!(
        "CastForge serving {} model(s) ({model_list}) on http://{addr} \
         (workers: {worker_count}, control-mode: {}{poll_clause}{metrics_clause}, {auth_clause})",
        loaded.len(),
        control_mode.as_str(),
    )
}

struct RepositoryPollerGuard {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for RepositoryPollerGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.as_str()
    } else {
        "unknown panic payload"
    }
}

fn spawn_repository_poller(
    registry: Arc<ModelRegistry>,
    poll_interval: Duration,
) -> Result<RepositoryPollerGuard> {
    const SLEEP_SLICE: Duration = Duration::from_millis(50);
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let handle = std::thread::Builder::new()
        .name("castforge-repo-poller".to_string())
        .spawn(move || {
            let mut next_poll = std::time::Instant::now() + poll_interval;
            while !thread_stop.load(Ordering::Acquire) && !SIGNAL_SHUTDOWN.load(Ordering::Acquire) {
                let now = std::time::Instant::now();
                if now >= next_poll {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        registry.reconcile_repository()
                    })) {
                        Ok(Ok(report)) => {
                            for name in &report.loaded {
                                status_eprintln!("castforge-serve: poll loaded model `{name}`");
                            }
                            for name in &report.unloaded {
                                status_eprintln!("castforge-serve: poll unloaded model `{name}`");
                            }
                            for (name, err) in &report.failed {
                                status_eprintln!(
                                    "Warning: poll failed to load model `{name}`: {err}"
                                );
                            }
                        }
                        Ok(Err(err)) => {
                            eprintln!("Warning: repository poll failed: {err}");
                        }
                        Err(payload) => {
                            eprintln!(
                                "Warning: repository poll panicked: {}",
                                panic_payload_message(payload.as_ref())
                            );
                        }
                    }
                    next_poll = std::time::Instant::now() + poll_interval;
                } else {
                    let remaining = next_poll.saturating_duration_since(now);
                    std::thread::sleep(remaining.min(SLEEP_SLICE));
                }
            }
        })
        .context("Failed to spawn repository polling thread")?;
    Ok(RepositoryPollerGuard {
        stop,
        handle: Some(handle),
    })
}

/// Loads either a single precompiled `.so` artifact or a multi-model repository directory with
/// SHA-256 sidecar verification, binds the KServe v2 HTTP server, and serves requests until
/// `SIGINT` or `SIGTERM` is received.
pub fn run_serve(opts: &ServeOptions<'_>) -> Result<()> {
    let validated = validate_serve_options(opts)?;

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

    let api_key_verifier = loaded_auth.as_ref().map(|auth| Arc::clone(&auth.verifier));
    let config = build_http_server_config(opts, api_key_verifier)?;

    if !opts.api_keys.is_empty() {
        status_eprintln!(
            "Warning: --api-key arguments can appear in process listings; prefer \
             --api-key-file or {API_KEY_ENV_VAR} in production."
        );
    }

    if loaded_auth.is_none() && !is_loopback_host(opts.host) {
        status_eprintln!(
            "Warning: binding CastForge HTTP server to non-loopback host `{}` without API key \
             authentication; set --api-key, --api-key-file, or {API_KEY_ENV_VAR} to protect \
             /v2/models/* and /v2/repository/* endpoints.",
            opts.host
        );
    }
    let metrics_bind_host = effective_metrics_host(opts);
    if opts.metrics_enabled && !is_loopback_host(metrics_bind_host) {
        status_eprintln!(
            "Notice: Prometheus /metrics is exposed without authentication on non-loopback host \
             `{metrics_bind_host}`; bind --metrics-port/--metrics-address to a loopback \
             interface, restrict access via firewall/reverse proxy, or pass --metrics=false."
        );
    }

    let worker_count = config.workers;
    verbose_eprintln!(
        "[castforge:verbose] serve: bind={}:{}, workers={}",
        opts.host,
        opts.port,
        worker_count,
    );
    if config.max_batch_size.is_some() {
        status_eprintln!(
            "Notice: precompiled SessionInferenceBackend does not support native cross-request \
             batching; requests dispatch immediately across workers without waiting for \
             max_batch_delay, and default per-item infer_batch is used only within individual \
             multi-sample requests."
        );
    }

    let (server, banner, poll_registry) = if let Some(repo_dir) = opts.model_repository {
        let loader = Arc::new(
            FilesystemModelLoader::new(repo_dir)?
                .with_workspace_pool_capacity(worker_count)
                .with_version_policy(opts.model_version_policy.clone()),
        );
        let registry = Arc::new(ModelRegistry::with_repository(
            opts.model_control_mode,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        ));
        if opts.model_control_mode == ModelControlMode::Poll {
            let report = registry
                .reconcile_repository()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for (name, err) in &report.failed {
                status_eprintln!("Warning: failed to load model `{name}` at startup: {err}");
                if opts.exit_on_error {
                    anyhow::bail!(
                        "failed to load model `{name}` at startup with --exit-on-error: {err}"
                    );
                }
            }
        } else {
            let model_names = loader
                .list_top_level_model_names()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for name in model_names {
                match loader.load_model_versions(&name) {
                    Ok(outcome) => {
                        for loaded in outcome.loaded {
                            registry
                                .register(&name, loaded.version, loaded.backend)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                        }
                        for (ver, reason) in &outcome.failed_versions {
                            status_eprintln!(
                                "Warning: failed to load model `{name}` version `{ver}` at \
                                 startup: {reason}"
                            );
                            registry.record_version_unavailable(&name, ver, reason);
                            if opts.exit_on_error {
                                anyhow::bail!(
                                    "failed to load model `{name}` at startup with \
                                     --exit-on-error: {reason}"
                                );
                            }
                        }
                    }
                    Err(err) => {
                        status_eprintln!(
                            "Warning: failed to load model `{name}` at startup: {err}"
                        );
                        registry.record_unavailable(&name, err.message());
                        if opts.exit_on_error {
                            anyhow::bail!(
                                "failed to load model `{name}` at startup with --exit-on-error: {}",
                                err.message()
                            );
                        }
                    }
                }
            }
        }
        let summary = registry.loaded_summary();
        if opts.model_control_mode == ModelControlMode::None && summary.is_empty() {
            anyhow::bail!(
                "no models loaded from repository `{}` in `none` control mode \
                 (start with `--model-control-mode explicit` or `poll` to serve an empty \
                 repository)",
                repo_dir.display()
            );
        }
        let poll_registry =
            (opts.model_control_mode == ModelControlMode::Poll).then(|| Arc::clone(&registry));
        let server = HttpServer::bind_registry(config, registry)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("Failed to start CastForge HTTP inference server")?;
        let banner = format_repository_startup_banner(
            &summary,
            server.local_addr(),
            server.metrics_local_addr(),
            worker_count,
            opts.model_control_mode,
            validated.repository_poll_secs,
            loaded_auth.as_ref(),
        );
        (server, banner, poll_registry)
    } else {
        let model_path = opts
            .model
            .ok_or_else(|| anyhow::anyhow!("missing --model path"))?;
        let session = CastForgeSession::from_precompiled_lib(model_path, opts.metadata)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| {
                format!(
                    "Failed to load precompiled model artifact `{}`",
                    model_path.display()
                )
            })?;
        let session = Arc::new(session);
        let model_name = session.function_name().to_string();
        let backend = Arc::new(
            SessionInferenceBackend::new(session)?.with_workspace_pool_capacity(worker_count),
        );
        if config.max_batch_size.is_some() {
            validate_session_dynamic_batching(backend.metadata())?;
        }
        let server = HttpServer::bind(config, backend)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("Failed to start CastForge HTTP inference server")?;
        let banner = format_startup_banner(
            &model_name,
            server.local_addr(),
            server.metrics_local_addr(),
            worker_count,
            loaded_auth.as_ref(),
        );
        (server, banner, None)
    };

    #[cfg(unix)]
    unix_signals::install_shutdown_handlers();
    #[cfg(not(unix))]
    SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);

    let _poll_guard = match (poll_registry, validated.repository_poll_secs) {
        (Some(registry), Some(poll_secs)) => Some(spawn_repository_poller(
            registry,
            Duration::from_secs(poll_secs),
        )?),
        _ => None,
    };

    if !crate::cli::output::is_quiet() {
        println!("{banner}");
        let _ = std::io::stdout().flush();
    }

    server
        .serve_until(|| SIGNAL_SHUTDOWN.load(Ordering::Acquire))
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_api_key_verifier(
        cli_keys: &[String],
        api_key_file: Option<&Path>,
        env_api_key: Option<&str>,
    ) -> Result<Option<Arc<ApiKeyVerifier>>> {
        Ok(load_api_key_auth(cli_keys, api_key_file, env_api_key)?.map(|auth| auth.verifier))
    }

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
        let metrics_addr: std::net::SocketAddr = "127.0.0.1:8002".parse().expect("parse metrics");

        let disabled = format_startup_banner("demo_model", addr, None, 2, None);
        assert_eq!(
            disabled,
            "CastForge serving model `demo_model` on http://127.0.0.1:8080 \
             (workers: 2, auth: disabled)"
        );

        let with_metrics = format_startup_banner("demo_model", addr, Some(metrics_addr), 2, None);
        assert_eq!(
            with_metrics,
            "CastForge serving model `demo_model` on http://127.0.0.1:8080 \
             (workers: 2, metrics: http://127.0.0.1:8002/metrics, auth: disabled)"
        );

        let single_auth = load_api_key_auth(&[], None, Some("sk-env-secret"))
            .expect("load env auth")
            .expect("auth enabled");
        let single_banner = format_startup_banner("demo_model", addr, None, 1, Some(&single_auth));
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
        let multi_banner = format_startup_banner("demo_model", addr, None, 4, Some(&multi_auth));
        assert!(
            multi_banner.contains("auth: enabled; 3 keys from --api-key, CASTFORGE_API_KEY"),
            "unexpected multi-key banner: {multi_banner}"
        );
        assert!(!multi_banner.contains("sk-cli-1"));
        assert!(!multi_banner.contains("sk-env-secret"));
    }

    #[test]
    fn test_build_http_server_config_batching_validation_and_session_check() {
        let model_path = Path::new("dummy.so");
        let base_opts = ServeOptions {
            model: Some(model_path),
            model_repository: None,
            model_control_mode: ModelControlMode::None,
            repository_poll_secs: None,
            model_version_policy: ModelVersionPolicy::default(),
            exit_on_error: false,
            metadata: None,
            host: "127.0.0.1",
            port: 0,
            workers: Some(2),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: true,
            metrics_port: None,
            metrics_address: None,
            max_batch_size: Some(8),
            max_batch_delay_us: Some(2000),
            preferred_batch_sizes: &[2, 4],
            access_log: true,
            log_format: Some(AccessLogFormat::Json),
            access_log_health: true,
        };
        let repo_batch_opts = ServeOptions {
            model: None,
            model_repository: Some(Path::new(".")),
            ..base_opts.clone()
        };
        let repo_err = run_serve(&repo_batch_opts).expect_err("repo + max-batch-size must fail");
        assert!(
            repo_err.to_string().contains("--max-batch-size"),
            "unexpected error: {repo_err}"
        );
        let cfg = build_http_server_config(&base_opts, None).expect("valid batching config");
        assert_eq!(cfg.max_batch_size, Some(8));
        assert_eq!(cfg.max_batch_delay, Some(Duration::from_micros(2000)));
        assert_eq!(cfg.preferred_batch_sizes, vec![2, 4]);
        assert!(cfg.access_log_enabled);
        assert_eq!(cfg.access_log_format, AccessLogFormat::Json);
        assert!(cfg.access_log_health);

        let bad_pref = ServeOptions {
            preferred_batch_sizes: &[16],
            ..base_opts.clone()
        };
        assert!(build_http_server_config(&bad_pref, None).is_err());

        let delay_without_max = ServeOptions {
            max_batch_size: None,
            max_batch_delay_us: Some(1000),
            preferred_batch_sizes: &[],
            ..base_opts
        };
        assert!(build_http_server_config(&delay_without_max, None).is_err());

        let ok_meta = ModelMetadataResponse {
            name: "batch1".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1, 4],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1, 4],
            }],
        };
        validate_session_dynamic_batching(&ok_meta).expect("leading dim 1 is compatible");

        let static_batch4 = ModelMetadataResponse {
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![4, 4],
            }],
            ..ok_meta.clone()
        };
        assert!(validate_session_dynamic_batching(&static_batch4).is_err());

        let rank0 = ModelMetadataResponse {
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![],
            }],
            ..ok_meta.clone()
        };
        let rank0_err = validate_session_dynamic_batching(&rank0).expect_err("rank 0 must fail");
        assert!(rank0_err.to_string().contains("rank >= 2"));

        let rank1_input = ModelMetadataResponse {
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1],
            }],
            ..ok_meta.clone()
        };
        let rank1_err =
            validate_session_dynamic_batching(&rank1_input).expect_err("rank-1 [1] must fail");
        let rank1_msg = rank1_err.to_string();
        assert!(
            rank1_msg.contains("rank >= 2"),
            "unexpected msg: {rank1_msg}"
        );
        assert!(rank1_msg.contains("[1, 1]"), "unexpected msg: {rank1_msg}");

        let rank1_output = ModelMetadataResponse {
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1],
            }],
            ..ok_meta
        };
        assert!(validate_session_dynamic_batching(&rank1_output).is_err());
    }

    #[test]
    fn test_run_serve_rejects_empty_repo_in_none_mode_and_exit_on_error_with_single_model() {
        let base_opts = ServeOptions {
            model: Some(Path::new("dummy.so")),
            model_repository: None,
            model_control_mode: ModelControlMode::None,
            repository_poll_secs: None,
            model_version_policy: ModelVersionPolicy::default(),
            exit_on_error: true,
            metadata: None,
            host: "127.0.0.1",
            port: 0,
            workers: Some(1),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: true,
            metrics_port: None,
            metrics_address: None,
            max_batch_size: None,
            max_batch_delay_us: None,
            preferred_batch_sizes: &[],
            access_log: true,
            log_format: None,
            access_log_health: false,
        };
        let single_err =
            run_serve(&base_opts).expect_err("--exit-on-error with --model must be rejected");
        assert!(
            single_err.to_string().contains("--exit-on-error"),
            "unexpected error: {single_err}"
        );

        let empty_dir = std::env::temp_dir().join(format!(
            "castforge_empty_repo_none_mode_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&empty_dir);
        std::fs::create_dir_all(&empty_dir).expect("create empty repo dir");

        let empty_repo_opts = ServeOptions {
            model: None,
            model_repository: Some(&empty_dir),
            exit_on_error: false,
            ..base_opts
        };
        let empty_err =
            run_serve(&empty_repo_opts).expect_err("empty repo in none mode must fail startup");
        assert!(
            empty_err.to_string().contains("no models loaded"),
            "unexpected error: {empty_err}"
        );

        let _ = std::fs::remove_dir_all(&empty_dir);
    }

    #[test]
    fn test_sanitize_and_classify_load_errors_strip_host_paths_and_cap_length() {
        let repo_root = Path::new("/srv/secret/models");
        let so_path = Path::new("/srv/secret/models/demo/1/libdemo.so");

        let missing = format_sanitized_load_error(
            "demo",
            "1",
            "Failed to read artifact metadata sidecar \
             `/srv/secret/models/demo/1/libdemo.so.castforge.json`: No such file or directory \
             (os error 2). Note: `castforge codegen -t lib` omits sidecar generation when \
             `--no-sidecar` is passed.",
            repo_root,
            so_path,
            false,
        );
        assert!(missing.contains("(missing_sidecar)"));
        assert!(missing.contains("demo/1/libdemo.so.castforge.json"));
        assert!(!missing.contains("/srv/secret"));

        let invalid_json = format_sanitized_load_error(
            "demo",
            "1",
            "Invalid artifact metadata sidecar \
             `/srv/secret/models/demo/1/libdemo.so.castforge.json`: expected value at line 1",
            repo_root,
            so_path,
            false,
        );
        assert!(invalid_json.contains("(invalid_sidecar)"));
        assert!(invalid_json.contains("demo/1/libdemo.so.castforge.json"));
        assert!(!invalid_json.contains("/srv/secret"));

        let mismatch = format_sanitized_load_error(
            "demo",
            "1",
            "Artifact integrity mismatch for `/srv/secret/models/demo/1/libdemo.so`: \
             sidecar lib_sha256 is `aaa`, actual is `bbb`",
            repo_root,
            so_path,
            false,
        );
        assert!(mismatch.contains("(integrity_mismatch)"));
        assert!(mismatch.contains("demo/1/libdemo.so"));
        assert!(!mismatch.contains("/srv/secret"));

        let temp_prefix = std::env::temp_dir();
        let temp_sample = temp_prefix
            .join("castforge_session_lib_99")
            .join("libcastforge_session_kernel.so");
        let temp_prefix_trimmed = temp_prefix
            .to_string_lossy()
            .trim_end_matches(['/', '\\'])
            .to_string();
        let dlopen_msg = format!(
            "dlopen failed for compiled session: {}: invalid ELF header",
            temp_sample.display()
        );
        let dlopen_err =
            format_sanitized_load_error("demo", "1", &dlopen_msg, repo_root, so_path, false);
        assert!(dlopen_err.contains("(abi_or_library_error)"));
        assert!(!dlopen_err.contains(&temp_prefix_trimmed));
        assert!(dlopen_err.contains("<temp-dir>"));

        let host_err = format_sanitized_load_error(
            "demo",
            "1",
            "dlopen failed for compiled session: /opt/secret/libkernel.so: invalid ELF header",
            repo_root,
            so_path,
            false,
        );
        assert!(!host_err.contains("/opt/secret"));
        assert!(host_err.contains("<host-path>"));

        let unsupported_dtype = format_sanitized_load_error(
            "demo",
            "1",
            "Unsupported dtype for input `x`: castforge serve does not support dtype `f8e4m3fn`",
            repo_root,
            so_path,
            true,
        );
        assert!(unsupported_dtype.contains("failed to initialize backend for `demo` version `1`"));
        assert!(unsupported_dtype.contains("(unsupported_backend_spec)"));

        let generic_long = format!("unexpected failure {}", "x".repeat(400));
        let capped =
            format_sanitized_load_error("demo", "1", &generic_long, repo_root, so_path, false);
        assert!(capped.contains("(load_failed)"));
        assert!(capped.ends_with("..."));
        assert!(capped.len() < 340);
    }

    #[test]
    fn test_pooled_workspace_guard_drops_workspace_on_panic() {
        use std::ffi::{CString, c_char};

        let mlir = CString::new(
            "module @m {\n\
               func.func @add_f32(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %s : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstring");
        let cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg cstring");
        let mut sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            crate::ffi::castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_ptr,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "castforge_session_create failed");
        let session = Arc::new(unsafe { *Box::from_raw(sess_ptr) });
        let backend = SessionInferenceBackend::new(session)
            .expect("create SessionInferenceBackend")
            .with_workspace_pool_capacity(2);

        // Normal checkout + drop returns the workspace to the pool.
        {
            let _guard = backend.checkout_workspace().expect("checkout workspace");
            assert_eq!(backend.created_workspace_count(), 1);
            assert_eq!(backend.pooled_workspace_count(), 0);
        }
        assert_eq!(backend.pooled_workspace_count(), 1);

        // Unwinding panic while holding the guard drops the workspace instead of recycling it.
        let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = backend
                .checkout_workspace()
                .expect("checkout pooled workspace");
            assert_eq!(backend.pooled_workspace_count(), 0);
            panic!("simulated execution panic");
        }));
        assert!(panic_result.is_err());
        assert_eq!(backend.created_workspace_count(), 1);
        assert_eq!(backend.pooled_workspace_count(), 0);

        // Next checkout creates a fresh workspace and recycles it on normal drop.
        {
            let _guard = backend
                .checkout_workspace()
                .expect("checkout fresh workspace");
            assert_eq!(backend.created_workspace_count(), 2);
            assert_eq!(backend.pooled_workspace_count(), 0);
        }
        assert_eq!(backend.pooled_workspace_count(), 1);
    }

    #[test]
    fn test_poll_mode_validation_banner_and_filesystem_fingerprints() {
        let addr: std::net::SocketAddr = "127.0.0.1:8080".parse().expect("parse addr");
        let metrics_addr: std::net::SocketAddr = "127.0.0.1:8002".parse().expect("parse metrics");
        let loaded = vec![("alpha".to_string(), vec!["1".to_string()])];
        let poll_banner = format_repository_startup_banner(
            &loaded,
            addr,
            Some(metrics_addr),
            2,
            ModelControlMode::Poll,
            Some(15),
            None,
        );
        assert!(
            poll_banner.contains(
                "control-mode: poll, poll-interval: 15s, metrics: http://127.0.0.1:8002/metrics"
            ),
            "expected poll interval and metrics addr in banner, got: {poll_banner}"
        );
        let none_banner = format_repository_startup_banner(
            &loaded,
            addr,
            None,
            2,
            ModelControlMode::None,
            Some(15),
            None,
        );
        assert!(
            !none_banner.contains("poll-interval"),
            "unexpected poll interval in none banner: {none_banner}"
        );
        assert!(
            !none_banner.contains("metrics:"),
            "unexpected metrics addr in none banner: {none_banner}"
        );

        // --model with poll control mode must be rejected.
        let poll_single_opts = ServeOptions {
            model: Some(Path::new("dummy.so")),
            model_repository: None,
            model_control_mode: ModelControlMode::Poll,
            repository_poll_secs: Some(15),
            model_version_policy: ModelVersionPolicy::default(),
            exit_on_error: false,
            metadata: None,
            host: "127.0.0.1",
            port: 0,
            workers: Some(1),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: false,
            metrics_port: None,
            metrics_address: None,
            max_batch_size: None,
            max_batch_delay_us: None,
            preferred_batch_sizes: &[],
            access_log: true,
            log_format: None,
            access_log_health: false,
        };
        let err = run_serve(&poll_single_opts).expect_err("poll with --model must fail");
        assert!(
            err.to_string()
                .contains("--model-control-mode poll requires --model-repository"),
            "unexpected error: {err}"
        );

        // --repository-poll-secs 0 in poll mode must be rejected.
        let zero_poll_opts = ServeOptions {
            model: None,
            model_repository: Some(Path::new(".")),
            repository_poll_secs: Some(0),
            ..poll_single_opts
        };
        let err = run_serve(&zero_poll_opts).expect_err("poll secs 0 must fail");
        assert!(
            err.to_string().contains("--repository-poll-secs"),
            "unexpected error: {err}"
        );

        // FilesystemModelLoader::discover_model_fingerprints detects sizes and sidecar changes.
        let dir =
            std::env::temp_dir().join(format!("castforge_poll_fp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ver_dir = dir.join("demo/1");
        std::fs::create_dir_all(&ver_dir).expect("create ver dir");
        let so_path = ver_dir.join("libdemo.so");
        let sidecar_path = sidecar_path_for_lib(&so_path);
        std::fs::write(&so_path, b"fake-so-v1").expect("write so");
        std::fs::write(&sidecar_path, b"{\"ok\":true}").expect("write sidecar");

        let loader = FilesystemModelLoader::new(&dir).expect("create loader");
        let fp1 = loader.discover_model_fingerprints().expect("fp1");
        assert_eq!(fp1.len(), 1);
        let demo_fp1 = fp1.get("demo").expect("demo fp");
        assert_eq!(demo_fp1.versions.len(), 1);
        assert_eq!(demo_fp1.versions[0].version, "1");
        assert_eq!(demo_fp1.versions[0].artifact_len, Some(10));
        assert_eq!(demo_fp1.versions[0].sidecar_len, Some(11));

        // Modifying sidecar changes the fingerprint.
        std::fs::write(&sidecar_path, b"{\"ok\":true,\"v\":2}").expect("update sidecar");
        let fp2 = loader.discover_model_fingerprints().expect("fp2");
        assert_ne!(fp1.get("demo"), fp2.get("demo"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_build_http_server_config_dedicated_metrics_and_effective_host() {
        let base_opts = ServeOptions {
            model: Some(Path::new("dummy.so")),
            model_repository: None,
            model_control_mode: ModelControlMode::None,
            repository_poll_secs: None,
            model_version_policy: ModelVersionPolicy::default(),
            exit_on_error: false,
            metadata: None,
            host: "0.0.0.0",
            port: 8080,
            workers: Some(2),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: true,
            metrics_port: Some(8002),
            metrics_address: Some("127.0.0.1"),
            max_batch_size: None,
            max_batch_delay_us: None,
            preferred_batch_sizes: &[],
            access_log: true,
            log_format: None,
            access_log_health: false,
        };

        let cfg = build_http_server_config(&base_opts, None).expect("valid dedicated metrics");
        assert_eq!(cfg.metrics_port, Some(8002));
        assert_eq!(cfg.metrics_host.as_deref(), Some("127.0.0.1"));
        assert_eq!(effective_metrics_host(&base_opts), "127.0.0.1");
        assert!(is_loopback_host(effective_metrics_host(&base_opts)));

        let inherited_host_opts = ServeOptions {
            metrics_address: None,
            ..base_opts.clone()
        };
        assert_eq!(effective_metrics_host(&inherited_host_opts), "0.0.0.0");
        assert!(!is_loopback_host(effective_metrics_host(
            &inherited_host_opts
        )));

        let disabled_metrics_opts = ServeOptions {
            metrics_enabled: false,
            ..base_opts.clone()
        };
        assert!(build_http_server_config(&disabled_metrics_opts, None).is_err());

        let same_addr_opts = ServeOptions {
            host: "127.0.0.1",
            port: 8080,
            metrics_port: Some(8080),
            metrics_address: None,
            ..base_opts
        };
        assert!(build_http_server_config(&same_addr_opts, None).is_err());
    }

    #[test]
    fn test_repository_poller_catches_panics_and_joins_on_guard_drop() {
        use std::sync::atomic::AtomicUsize;

        struct PanickingOnceLoader {
            calls: AtomicUsize,
        }

        impl ModelLoader for PanickingOnceLoader {
            fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
                Ok(Vec::new())
            }

            fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
                Err(ServingError::not_found(format!(
                    "model `{model_name}` not found"
                )))
            }

            fn discover_model_fingerprints(
                &self,
            ) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    panic!("simulated poller panic");
                }
                Ok(BTreeMap::new())
            }
        }

        SIGNAL_SHUTDOWN.store(false, Ordering::SeqCst);
        let loader = Arc::new(PanickingOnceLoader {
            calls: AtomicUsize::new(0),
        });
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        ));

        let guard =
            spawn_repository_poller(registry, Duration::from_millis(20)).expect("spawn poller");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while loader.calls.load(Ordering::SeqCst) < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            loader.calls.load(Ordering::SeqCst) >= 2,
            "poller thread must survive a panic in reconcile_repository and continue polling"
        );

        let drop_start = std::time::Instant::now();
        drop(guard);
        assert!(
            drop_start.elapsed() < Duration::from_secs(1),
            "RepositoryPollerGuard::drop must stop and join promptly"
        );
    }

    fn compile_test_add_lib_with_sidecar(dir: &Path, lib_name: &str) -> PathBuf {
        use crate::codegen::{
            NativeCompileOptions, NativeEmitFormat, TargetConfig, compile_native_artifact_detailed,
            plan_native_compile, sha256_hex,
        };

        std::fs::create_dir_all(dir).expect("create version dir");
        let mlir = "module @m {\n\
                    func.func @add_f32(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                      %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                      func.return %s : tensor<4xf32>\n\
                    }\n\
                  }\n";
        let module = castforge_ir::parser::parse_mlir(mlir).expect("parse test mlir");
        let cfg = TargetConfig::default();
        let native_opts = NativeCompileOptions {
            emit_format: NativeEmitFormat::Shared,
            no_cache: true,
            ..NativeCompileOptions::default()
        };
        let plan =
            plan_native_compile(&cfg, &native_opts, std::env::consts::ARCH).expect("compile plan");
        let compiled =
            compile_native_artifact_detailed(&module, &cfg, &native_opts).expect("compile lib");
        let mut meta =
            crate::ffi::build_artifact_metadata(&module, None, plan.target_triple.as_deref())
                .expect("build metadata");
        meta.lib_sha256 = sha256_hex(&compiled.bytes);

        let so_path = dir.join(lib_name);
        std::fs::write(&so_path, &compiled.bytes).expect("write .so");
        let sidecar_path = sidecar_path_for_lib(&so_path);
        std::fs::write(
            &sidecar_path,
            serde_json::to_string_pretty(&meta).expect("serialize sidecar"),
        )
        .expect("write sidecar");
        so_path
    }

    #[test]
    fn test_filesystem_loader_isolates_broken_versions_and_sanitizes_reasons() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_fs_version_isolation_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create repo dir");

        // v1: healthy compiled .so + sidecar
        compile_test_add_lib_with_sidecar(&dir.join("alpha/1"), "libalpha.so");
        // v2: empty directory (0 .so files)
        std::fs::create_dir_all(dir.join("alpha/2")).expect("create empty v2");
        // v3: multiple .so files
        let v3_dir = dir.join("alpha/3");
        std::fs::create_dir_all(&v3_dir).expect("create multi-so v3");
        std::fs::write(v3_dir.join("liba.so"), b"fake-a").expect("write liba");
        std::fs::write(v3_dir.join("libb.so"), b"fake-b").expect("write libb");
        // v4: single .so missing its sidecar
        let v4_dir = dir.join("alpha/4");
        std::fs::create_dir_all(&v4_dir).expect("create missing-sidecar v4");
        std::fs::write(v4_dir.join("libalpha.so"), b"fake-v4").expect("write v4 so");

        let loader = Arc::new(
            FilesystemModelLoader::new(&dir)
                .expect("create loader")
                .with_version_policy(ModelVersionPolicy::All),
        );
        let outcome = loader
            .load_model_versions("alpha")
            .expect("partial version load");
        assert_eq!(outcome.loaded.len(), 1);
        assert_eq!(outcome.loaded[0].version, "1");
        assert_eq!(outcome.failed_versions.len(), 3);

        let dir_str = dir.to_string_lossy();
        let canon_str = std::fs::canonicalize(&dir)
            .expect("canonicalize dir")
            .to_string_lossy()
            .into_owned();
        let v2_reason = outcome.failed_versions.get("2").expect("v2 reason");
        assert!(
            v2_reason.contains("missing_artifact") && v2_reason.contains("alpha/2"),
            "unexpected v2 reason: {v2_reason}"
        );
        let v3_reason = outcome.failed_versions.get("3").expect("v3 reason");
        assert!(
            v3_reason.contains("ambiguous_artifact") && v3_reason.contains("alpha/3"),
            "unexpected v3 reason: {v3_reason}"
        );
        let v4_reason = outcome.failed_versions.get("4").expect("v4 reason");
        assert!(
            v4_reason.contains("missing_sidecar"),
            "unexpected v4 reason: {v4_reason}"
        );
        for reason in outcome.failed_versions.values() {
            assert!(
                !reason.contains(&*dir_str) && !reason.contains(&canon_str),
                "host path leaked in sanitized reason: {reason}"
            );
        }

        // Reconciling via ModelRegistry keeps v1 READY, reports v2..v4 UNAVAILABLE with reasons,
        // and skips unchanged broken disk states on the next poll.
        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        let r1 = registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert_eq!(r1.failed.len(), 1);

        let idx = registry.repository_index(false).expect("index");
        assert_eq!(idx.len(), 4);
        assert_eq!(idx[0].version.as_deref(), Some("1"));
        assert_eq!(idx[0].state, "READY");
        assert_eq!(idx[0].reason, None);
        for entry in &idx[1..] {
            assert_eq!(entry.state, "UNAVAILABLE");
            assert!(entry.reason.is_some(), "expected reason for {entry:?}");
        }

        let r2 = registry.reconcile_repository().expect("r2");
        assert!(r2.loaded.is_empty());
        assert!(r2.failed.is_empty());
        assert_eq!(r2.unchanged, vec!["alpha"]);

        // Removing broken v2..v4 restores the healthy v1 fingerprint without reloading v1.
        std::fs::remove_dir_all(dir.join("alpha/2")).expect("rm v2");
        std::fs::remove_dir_all(dir.join("alpha/3")).expect("rm v3");
        std::fs::remove_dir_all(dir.join("alpha/4")).expect("rm v4");
        let r3 = registry.reconcile_repository().expect("r3 rollback");
        assert!(r3.loaded.is_empty());
        assert!(r3.failed.is_empty());
        assert_eq!(r3.unchanged, vec!["alpha"]);
        let idx_after = registry.repository_index(false).expect("index after");
        assert_eq!(idx_after.len(), 1);
        assert_eq!(idx_after[0].version.as_deref(), Some("1"));
        assert_eq!(idx_after[0].state, "READY");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_filesystem_fingerprints_distinguish_zero_one_and_multiple_so_files() {
        let dir =
            std::env::temp_dir().join(format!("castforge_multi_so_fp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ver_dir = dir.join("demo/1");
        std::fs::create_dir_all(&ver_dir).expect("create empty version dir");

        let loader = FilesystemModelLoader::new(&dir).expect("create loader");

        // 0 .so files
        let fp_zero = loader
            .discover_model_fingerprints()
            .expect("fp_zero")
            .remove("demo")
            .expect("demo fp_zero");
        assert_eq!(fp_zero.versions.len(), 1);
        assert!(fp_zero.versions[0].artifacts.is_empty());

        // Transition 0 -> 2 .so files
        let so_a = ver_dir.join("liba.so");
        let so_b = ver_dir.join("libb.so");
        std::fs::write(&so_a, b"aaaa").expect("write liba");
        std::fs::write(&so_b, b"bbbb").expect("write libb");
        let fp_two = loader
            .discover_model_fingerprints()
            .expect("fp_two")
            .remove("demo")
            .expect("demo fp_two");
        assert_ne!(fp_zero, fp_two);
        assert_eq!(fp_two.versions[0].artifacts.len(), 2);

        // Edit one of the two .so files
        std::fs::write(&so_b, b"bbbb-edited").expect("edit libb");
        let fp_two_edited = loader
            .discover_model_fingerprints()
            .expect("fp_two_edited")
            .remove("demo")
            .expect("demo fp_two_edited");
        assert_ne!(fp_two, fp_two_edited);

        // Remove one .so file so only 1 remains
        std::fs::remove_file(&so_b).expect("remove libb");
        let fp_one = loader
            .discover_model_fingerprints()
            .expect("fp_one")
            .remove("demo")
            .expect("demo fp_one");
        assert_ne!(fp_one, fp_zero);
        assert_ne!(fp_one, fp_two);
        assert_ne!(fp_one, fp_two_edited);
        assert_eq!(fp_one.versions[0].artifacts.len(), 1);
        assert_eq!(fp_one.versions[0].artifact_name, "liba.so");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_filesystem_loader_version_policy_discovery_and_fingerprint_stability() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_version_policy_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        for (ver, content) in [("1", b"so-v1"), ("2", b"so-v2"), ("3", b"so-v3")] {
            let vdir = dir.join("demo").join(ver);
            std::fs::create_dir_all(&vdir).expect("create ver dir");
            let so = vdir.join("libdemo.so");
            std::fs::write(&so, content).expect("write so");
            std::fs::write(sidecar_path_for_lib(&so), b"{}").expect("write sidecar");
        }

        // Default policy is latest:1 -> selects only version 3.
        let latest1 = FilesystemModelLoader::new(&dir).expect("latest:1 loader");
        let v_latest1: Vec<String> = latest1
            .discover_model_versions("demo")
            .expect("discover latest:1")
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        assert_eq!(v_latest1, vec!["3"]);

        // list_repository_models continues to report all on-disk versions.
        let mut all_listed = latest1.list_repository_models().expect("list models");
        all_listed.sort();
        assert_eq!(
            all_listed,
            vec![
                ("demo".to_string(), "1".to_string()),
                ("demo".to_string(), "2".to_string()),
                ("demo".to_string(), "3".to_string()),
            ]
        );

        // Modifying an unselected version (v1) does not change the latest:1 fingerprint.
        let fp_before = latest1.discover_model_fingerprints().expect("fp before");
        assert_eq!(
            fp_before["demo"]
                .versions
                .iter()
                .map(|v| v.version.as_str())
                .collect::<Vec<_>>(),
            vec!["3"]
        );
        std::fs::write(dir.join("demo/1/libdemo.so"), b"so-v1-modified-longer").expect("modify v1");
        let fp_after = latest1.discover_model_fingerprints().expect("fp after");
        assert_eq!(fp_before, fp_after);

        // latest:2 selects versions 2 and 3; latest:10 selects all 3 without error.
        let latest2 = FilesystemModelLoader::new(&dir)
            .expect("latest:2 loader")
            .with_version_policy(ModelVersionPolicy::Latest { num_versions: 2 });
        let v_latest2: Vec<String> = latest2
            .discover_model_versions("demo")
            .expect("discover latest:2")
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        assert_eq!(v_latest2, vec!["2", "3"]);

        let latest10 = FilesystemModelLoader::new(&dir)
            .expect("latest:10 loader")
            .with_version_policy(ModelVersionPolicy::Latest { num_versions: 10 });
        let v_latest10: Vec<String> = latest10
            .discover_model_versions("demo")
            .expect("discover latest:10")
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        assert_eq!(v_latest10, vec!["1", "2", "3"]);

        // all selects every numeric version directory.
        let all = FilesystemModelLoader::new(&dir)
            .expect("all loader")
            .with_version_policy(ModelVersionPolicy::All);
        let v_all: Vec<String> = all
            .discover_model_versions("demo")
            .expect("discover all")
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        assert_eq!(v_all, vec!["1", "2", "3"]);

        // specific:1,3 selects versions 1 and 3 and ignores changes to v2.
        let specific = FilesystemModelLoader::new(&dir)
            .expect("specific loader")
            .with_version_policy(ModelVersionPolicy::Specific(vec![1, 3]));
        let v_spec: Vec<String> = specific
            .discover_model_versions("demo")
            .expect("discover specific")
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        assert_eq!(v_spec, vec!["1", "3"]);
        let spec_fp_before = specific.discover_model_fingerprints().expect("spec fp 1");
        std::fs::write(dir.join("demo/2/libdemo.so"), b"so-v2-modified-longer").expect("modify v2");
        let spec_fp_after = specific.discover_model_fingerprints().expect("spec fp 2");
        assert_eq!(spec_fp_before, spec_fp_after);

        // specific matching no existing version returns an error from load_model.
        let specific_missing = FilesystemModelLoader::new(&dir)
            .expect("specific missing loader")
            .with_version_policy(ModelVersionPolicy::Specific(vec![99]));
        assert!(specific_missing.load_model("demo").is_err());

        // run_serve rejects non-default policy with --model and invalid policy with
        // --model-repository.
        let single_with_policy = ServeOptions {
            model: Some(Path::new("dummy.so")),
            model_repository: None,
            model_control_mode: ModelControlMode::None,
            repository_poll_secs: None,
            model_version_policy: ModelVersionPolicy::All,
            exit_on_error: false,
            metadata: None,
            host: "127.0.0.1",
            port: 0,
            workers: Some(1),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: false,
            metrics_port: None,
            metrics_address: None,
            max_batch_size: None,
            max_batch_delay_us: None,
            preferred_batch_sizes: &[],
            access_log: false,
            access_log_health: false,
            log_format: None,
        };
        let err = run_serve(&single_with_policy)
            .expect_err("non-default --model-version-policy with --model must fail");
        assert!(
            err.to_string().contains("--model-version-policy"),
            "unexpected error: {err}"
        );

        let repo_invalid_policy = ServeOptions {
            model: None,
            model_repository: Some(&dir),
            model_version_policy: ModelVersionPolicy::Latest { num_versions: 0 },
            ..single_with_policy
        };
        assert!(run_serve(&repo_invalid_policy).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_validate_serve_options_rejects_inactive_flags_and_formats_cli_flag_names() {
        let base_model = ServeOptions {
            model: Some(Path::new("dummy.so")),
            model_repository: None,
            model_control_mode: ModelControlMode::None,
            repository_poll_secs: None,
            model_version_policy: ModelVersionPolicy::default(),
            exit_on_error: false,
            metadata: None,
            host: "127.0.0.1",
            port: 8080,
            workers: Some(2),
            max_body_bytes: 1024,
            keep_alive_timeout_secs: 5,
            max_keep_alive_requests: 100,
            cors_allow_origin: None,
            api_keys: &[],
            api_key_file: None,
            metrics_enabled: true,
            metrics_port: None,
            metrics_address: None,
            max_batch_size: None,
            max_batch_delay_us: None,
            preferred_batch_sizes: &[],
            access_log: true,
            log_format: None,
            access_log_health: false,
        };

        // Defaults resolve poll interval in poll mode and text log format.
        let poll_default = ServeOptions {
            model: None,
            model_repository: Some(Path::new(".")),
            model_control_mode: ModelControlMode::Poll,
            ..base_model.clone()
        };
        let resolved = validate_serve_options(&poll_default).expect("poll defaults valid");
        assert_eq!(
            resolved.repository_poll_secs,
            Some(crate::cli::args::DEFAULT_SERVE_REPOSITORY_POLL_SECS)
        );
        assert_eq!(resolved.log_format, AccessLogFormat::Text);

        // --access-log=false with --access-log-health=false and no --log-format is valid.
        let disabled_access_log = ServeOptions {
            access_log: false,
            access_log_health: false,
            log_format: None,
            ..base_model.clone()
        };
        assert!(validate_serve_options(&disabled_access_log).is_ok());

        // Inactive --repository-poll-secs outside poll mode is rejected.
        for mode in [ModelControlMode::None, ModelControlMode::Explicit] {
            let inactive_poll = ServeOptions {
                model: None,
                model_repository: Some(Path::new(".")),
                model_control_mode: mode,
                repository_poll_secs: Some(5),
                ..base_model.clone()
            };
            let err = validate_serve_options(&inactive_poll)
                .expect_err("explicit --repository-poll-secs outside poll mode must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("--repository-poll-secs") && msg.contains("--model-control-mode poll"),
                "unexpected error: {msg}"
            );
        }

        // Inactive --log-format and --access-log-health with --access-log=false are rejected.
        let inactive_log_fmt = ServeOptions {
            access_log: false,
            log_format: Some(AccessLogFormat::Json),
            ..base_model.clone()
        };
        let err = validate_serve_options(&inactive_log_fmt)
            .expect_err("--log-format with --access-log=false must fail");
        assert!(
            err.to_string().contains("--log-format")
                && err.to_string().contains("--access-log=false"),
            "unexpected error: {err}"
        );

        let inactive_log_health = ServeOptions {
            access_log: false,
            access_log_health: true,
            ..base_model.clone()
        };
        let err = validate_serve_options(&inactive_log_health)
            .expect_err("--access-log-health with --access-log=false must fail");
        assert!(
            err.to_string().contains("--access-log-health")
                && err.to_string().contains("--access-log=false"),
            "unexpected error: {err}"
        );

        // HTTP/metrics/batching validation errors report CLI flag names instead of struct fields.
        let flag_cases: Vec<(&str, ServeOptions<'_>, &[&str])> = vec![
            (
                "empty --host",
                ServeOptions {
                    host: "   ",
                    ..base_model.clone()
                },
                &["--host"],
            ),
            (
                "zero --workers",
                ServeOptions {
                    workers: Some(0),
                    ..base_model.clone()
                },
                &["--workers"],
            ),
            (
                "zero --max-body-bytes",
                ServeOptions {
                    max_body_bytes: 0,
                    ..base_model.clone()
                },
                &["--max-body-bytes"],
            ),
            (
                "--metrics=false with --metrics-port",
                ServeOptions {
                    metrics_enabled: false,
                    metrics_port: Some(8002),
                    ..base_model.clone()
                },
                &["--metrics-port", "--metrics=false"],
            ),
            (
                "--metrics-address without --metrics-port",
                ServeOptions {
                    metrics_address: Some("127.0.0.1"),
                    ..base_model.clone()
                },
                &["--metrics-address", "--metrics-port"],
            ),
            (
                "empty --metrics-address",
                ServeOptions {
                    metrics_port: Some(8002),
                    metrics_address: Some("  "),
                    ..base_model.clone()
                },
                &["--metrics-address"],
            ),
            (
                "--max-batch-delay-us without --max-batch-size",
                ServeOptions {
                    max_batch_delay_us: Some(500),
                    ..base_model.clone()
                },
                &["--max-batch-delay-us", "--max-batch-size"],
            ),
            (
                "--preferred-batch-size without --max-batch-size",
                ServeOptions {
                    preferred_batch_sizes: &[4],
                    ..base_model.clone()
                },
                &["--preferred-batch-size", "--max-batch-size"],
            ),
            (
                "zero --max-batch-size",
                ServeOptions {
                    max_batch_size: Some(0),
                    ..base_model.clone()
                },
                &["--max-batch-size"],
            ),
            (
                "--preferred-batch-size exceeding --max-batch-size",
                ServeOptions {
                    max_batch_size: Some(4),
                    preferred_batch_sizes: &[8],
                    ..base_model
                },
                &["--preferred-batch-size", "--max-batch-size"],
            ),
        ];

        for (label, opts, expected_tokens) in flag_cases {
            let err = build_http_server_config(&opts, None)
                .expect_err(&format!("{label} must fail validation"));
            let msg = err.to_string();
            for token in expected_tokens {
                assert!(
                    msg.contains(token),
                    "{label}: expected `{token}` in error `{msg}`"
                );
            }
            for internal_field in [
                "metrics_port",
                "metrics_host",
                "metrics_enabled",
                "max_body_bytes",
                "preferred_batch_size",
                "max_batch_size",
                "max_batch_delay",
            ] {
                assert!(
                    !msg.contains(internal_field),
                    "{label}: unexpected internal field `{internal_field}` in `{msg}`"
                );
            }
        }
    }
}
