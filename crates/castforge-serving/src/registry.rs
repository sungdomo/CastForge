//! Thread-safe multi-model registry and dynamic KServe v2 repository lifecycle management.

use crate::http_server::InferenceBackend;
use crate::protocol::{
    MODEL_STATE_READY, MODEL_STATE_UNAVAILABLE, ModelMetadataResponse, RepositoryIndexEntry,
};
use crate::{ServingError, ServingResult};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex, RwLock};
use std::time::SystemTime;

/// Controls whether runtime model load/unload endpoints or periodic polling are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelControlMode {
    /// Load models at startup and reject runtime `/load` and `/unload` requests.
    #[default]
    None,
    /// Enable runtime `POST /v2/repository/models/<model>/load` and `/unload` endpoints.
    Explicit,
    /// Periodically poll the model repository to load, reload, and unload changes automatically.
    Poll,
}

impl ModelControlMode {
    /// Returns the canonical lowercase CLI name for this control mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Explicit => "explicit",
            Self::Poll => "poll",
        }
    }
}

/// Controls which on-disk numeric model versions a repository [`ModelLoader`] selects for loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelVersionPolicy {
    /// Load only the highest `num_versions` numeric version directories (default: `1`).
    Latest {
        /// Number of highest versions to keep loaded (must be `>= 1`).
        num_versions: usize,
    },
    /// Load every numeric version directory present on disk.
    All,
    /// Load only the listed positive integer version numbers.
    Specific(Vec<u64>),
}

impl Default for ModelVersionPolicy {
    fn default() -> Self {
        Self::Latest { num_versions: 1 }
    }
}

impl fmt::Display for ModelVersionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Latest { num_versions } => write!(f, "latest:{num_versions}"),
            Self::All => f.write_str("all"),
            Self::Specific(versions) => {
                f.write_str("specific:")?;
                for (idx, ver) in versions.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{ver}")?;
                }
                Ok(())
            }
        }
    }
}

impl FromStr for ModelVersionPolicy {
    type Err = ServingError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw == "all" {
            return Ok(Self::All);
        }
        if raw == "latest" {
            return Ok(Self::Latest { num_versions: 1 });
        }
        if let Some(rest) = raw.strip_prefix("latest:") {
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ServingError::invalid_arg(format!(
                    "invalid model version policy `{raw}`: expected `latest:<N>` \
                     with integer N >= 1"
                )));
            }
            let num_versions = rest.parse::<usize>().map_err(|_| {
                ServingError::invalid_arg(format!(
                    "invalid model version policy `{raw}`: expected `latest:<N>` \
                     with integer N >= 1"
                ))
            })?;
            let policy = Self::Latest { num_versions };
            policy.validate()?;
            return Ok(policy);
        }
        if let Some(rest) = raw.strip_prefix("specific:") {
            if rest.is_empty() {
                return Err(ServingError::invalid_arg(format!(
                    "invalid model version policy `{raw}`: expected `specific:<v1,v2,...>` \
                     with positive integer version numbers"
                )));
            }
            let mut versions = Vec::new();
            for part in rest.split(',') {
                if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ServingError::invalid_arg(format!(
                        "invalid model version policy `{raw}`: `{part}` is not a positive integer \
                         version"
                    )));
                }
                let ver = part.parse::<u64>().map_err(|_| {
                    ServingError::invalid_arg(format!(
                        "invalid model version policy `{raw}`: `{part}` is not a valid positive \
                         integer version"
                    ))
                })?;
                if ver == 0 {
                    return Err(ServingError::invalid_arg(format!(
                        "invalid model version policy `{raw}`: version numbers must be >= 1"
                    )));
                }
                versions.push(ver);
            }
            versions.sort_unstable();
            versions.dedup();
            let policy = Self::Specific(versions);
            policy.validate()?;
            return Ok(policy);
        }
        Err(ServingError::invalid_arg(format!(
            "invalid model version policy `{raw}`: expected `latest`, `latest:<N>`, `all`, \
             or `specific:<v1,v2,...>`"
        )))
    }
}

impl ModelVersionPolicy {
    /// Validates that this policy has well-formed parameters (`num_versions >= 1` for `Latest`,
    /// non-empty positive version numbers for `Specific`).
    pub fn validate(&self) -> ServingResult<()> {
        match self {
            Self::Latest { num_versions: 0 } => Err(ServingError::invalid_arg(
                "model version policy `latest` requires num_versions >= 1",
            )),
            Self::Latest { .. } | Self::All => Ok(()),
            Self::Specific(versions) if versions.is_empty() => Err(ServingError::invalid_arg(
                "model version policy `specific` requires at least one version >= 1",
            )),
            Self::Specific(versions) if versions.contains(&0) => Err(ServingError::invalid_arg(
                "model version policy `specific` requires all version numbers to be >= 1",
            )),
            Self::Specific(_) => Ok(()),
        }
    }

    /// Filters a list of versioned items sorted in ascending numeric version order, keeping only
    /// entries selected by this policy in ascending order.
    pub fn select_versions<T>(
        &self,
        mut sorted_versions: Vec<T>,
        version_of: impl Fn(&T) -> Option<u64>,
    ) -> Vec<T> {
        match self {
            Self::All => sorted_versions,
            Self::Latest { num_versions } => {
                if *num_versions == 0 {
                    return Vec::new();
                }
                if sorted_versions.len() <= *num_versions {
                    return sorted_versions;
                }
                let start = sorted_versions.len() - *num_versions;
                sorted_versions.split_off(start)
            }
            Self::Specific(wanted) => {
                let allowed: HashSet<u64> = wanted.iter().copied().collect();
                sorted_versions
                    .into_iter()
                    .filter(|item| version_of(item).is_some_and(|v| allowed.contains(&v)))
                    .collect()
            }
        }
    }
}

/// Lightweight metadata fingerprint for a single `.so` artifact and its sidecar on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactFingerprint {
    /// File name of the discovered `.so` artifact.
    pub artifact_name: String,
    /// Byte length of the `.so` artifact, if stat succeeded.
    pub artifact_len: Option<u64>,
    /// Last-modified timestamp of the `.so` artifact, if stat succeeded.
    pub artifact_modified: Option<SystemTime>,
    /// Byte length of the `.castforge.json` sidecar, if present.
    pub sidecar_len: Option<u64>,
    /// Last-modified timestamp of the `.castforge.json` sidecar, if present.
    pub sidecar_modified: Option<SystemTime>,
}

/// Lightweight metadata fingerprint for a single discovered model version on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionFingerprint {
    /// Positive-integer version directory name (e.g. `"1"`, `"2"`).
    pub version: String,
    /// File name of the sole discovered `.so` artifact (empty if missing or ambiguous).
    pub artifact_name: String,
    /// Byte length of the sole `.so` artifact, if stat succeeded.
    pub artifact_len: Option<u64>,
    /// Last-modified timestamp of the sole `.so` artifact, if stat succeeded.
    pub artifact_modified: Option<SystemTime>,
    /// Byte length of the sole `.castforge.json` sidecar, if present.
    pub sidecar_len: Option<u64>,
    /// Last-modified timestamp of the sole `.castforge.json` sidecar, if present.
    pub sidecar_modified: Option<SystemTime>,
    /// Sorted per-artifact fingerprints for every `.so` file in this version directory.
    pub artifacts: Vec<ArtifactFingerprint>,
}

/// Lightweight fingerprint of all versions currently discovered for a model in the repository.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelFingerprint {
    /// Version fingerprints sorted in canonical numeric version order.
    pub versions: Vec<VersionFingerprint>,
}

/// Summary of actions taken during a single repository poll reconciliation pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReconcileReport {
    /// Models newly loaded or reloaded during this pass.
    pub loaded: Vec<String>,
    /// Models unloaded because they were removed from the repository.
    pub unloaded: Vec<String>,
    /// Models skipped because their on-disk fingerprint was unchanged.
    pub unchanged: Vec<String>,
    /// Models that failed to load or reload, paired with their error message.
    pub failed: Vec<(String, String)>,
}

/// A single loaded model version returned by a [`ModelLoader`].
pub struct LoadedModelVersion {
    /// Positive-integer version string (e.g. `"1"`, `"2"`).
    pub version: String,
    /// Compiled inference backend for this version.
    pub backend: Arc<dyn InferenceBackend>,
}

/// Outcome of loading all discoverable versions for a single model from a [`ModelLoader`].
#[derive(Default)]
pub struct ModelLoadOutcome {
    /// Successfully loaded model versions.
    pub loaded: Vec<LoadedModelVersion>,
    /// Per-version sanitized failure reasons for versions that failed to load.
    pub failed_versions: BTreeMap<String, String>,
}

/// Callback interface injected into [`ModelRegistry`] for repository discovery and loading.
///
/// Implementing this trait outside `castforge-serving` keeps `castforge-serving` free of
/// `unsafe` dynamic library loading (`#![forbid(unsafe_code)]`).
pub trait ModelLoader: Send + Sync + 'static {
    /// Lists `(model_name, version)` pairs currently discoverable in the repository.
    fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>>;

    /// Validates and loads all available versions for `model_name` from the repository.
    fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>>;

    /// Validates and loads each available version for `model_name`, isolating per-version
    /// failures from healthy sibling versions.
    ///
    /// The default implementation delegates to [`Self::load_model`] so existing custom loaders
    /// remain source-compatible.
    fn load_model_versions(&self, model_name: &str) -> ServingResult<ModelLoadOutcome> {
        let loaded = self.load_model(model_name)?;
        Ok(ModelLoadOutcome {
            loaded,
            failed_versions: BTreeMap::new(),
        })
    }

    /// Discovers repository models with lightweight per-model fingerprints for polling.
    ///
    /// The default implementation groups [`Self::list_repository_models`] by model name with
    /// version-name-only fingerprints so existing custom loaders remain source-compatible.
    fn discover_model_fingerprints(&self) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
        let mut by_model: BTreeMap<String, Vec<VersionFingerprint>> = BTreeMap::new();
        for (model_name, version) in self.list_repository_models()? {
            by_model
                .entry(model_name)
                .or_default()
                .push(VersionFingerprint {
                    version,
                    artifact_name: String::new(),
                    artifact_len: None,
                    artifact_modified: None,
                    sidecar_len: None,
                    sidecar_modified: None,
                    artifacts: Vec::new(),
                });
        }
        let mut out = BTreeMap::new();
        for (model_name, mut versions) in by_model {
            versions.sort_by(|a, b| cmp_version_str(&a.version, &b.version));
            out.insert(model_name, ModelFingerprint { versions });
        }
        Ok(out)
    }
}

/// Returns `true` if `version` is a canonical positive integer directory name (e.g. `"1"`, `"2"`).
pub fn validate_version_dir_name(version: &str) -> bool {
    !version.is_empty()
        && !version.starts_with('0')
        && version.bytes().all(|b| b.is_ascii_digit())
        && version.parse::<u64>().ok().is_some_and(|n| n > 0)
}

fn percent_decode_segment(raw: &str) -> ServingResult<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(ServingError::invalid_arg(format!(
                    "invalid percent-encoding in model name `{raw}`"
                )));
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or_else(|| {
                ServingError::invalid_arg(format!("invalid percent-encoding in model name `{raw}`"))
            })?;
            let lo = hex_nibble(bytes[i + 2]).ok_or_else(|| {
                ServingError::invalid_arg(format!("invalid percent-encoding in model name `{raw}`"))
            })?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| {
        ServingError::invalid_arg(format!(
            "model name `{raw}` is not valid UTF-8 after percent-decoding"
        ))
    })
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Validates an already-decoded model name before filesystem access or registry insertion.
///
/// Does not perform percent-decoding so callers never double-decode. Rejects empty names,
/// `.` / `..`, embedded `..`, path separators (`/` or `\`), null bytes, ASCII control
/// characters, and leading/trailing whitespace.
pub fn validate_decoded_model_name(name: &str) -> ServingResult<&str> {
    if name.is_empty() {
        return Err(ServingError::invalid_arg("model name must not be empty"));
    }
    if name != name.trim() {
        return Err(ServingError::invalid_arg(format!(
            "invalid model name `{name}`: must not have leading or trailing whitespace"
        )));
    }
    if name == "."
        || name == ".."
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.bytes().any(|b| b == 0 || b.is_ascii_control())
    {
        return Err(ServingError::invalid_arg(format!(
            "invalid model name `{name}`: path traversal and control characters are forbidden"
        )));
    }
    Ok(name)
}

/// Decodes percent-encoding once and validates a raw HTTP/API model name path segment.
///
/// Call this exactly once at the HTTP/API boundary and pass the returned string to
/// [`validate_decoded_model_name`] for downstream filesystem checks.
pub fn decode_and_validate_http_model_name(raw_name: &str) -> ServingResult<String> {
    if raw_name.is_empty() {
        return Err(ServingError::invalid_arg("model name must not be empty"));
    }
    let decoded = percent_decode_segment(raw_name)?;
    let _ = validate_decoded_model_name(&decoded)
        .map_err(|err| ServingError::invalid_arg(err.message().replace(&decoded, raw_name)))?;
    Ok(decoded)
}

/// Compares two version strings numerically when both parse as `u64`, falling back to
/// lexicographical order otherwise.
fn cmp_version_str(a: &str, b: &str) -> Ordering {
    match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(va), Ok(vb)) => va.cmp(&vb).then_with(|| a.cmp(b)),
        (Ok(_), Err(_)) => Ordering::Greater,
        (Err(_), Ok(_)) => Ordering::Less,
        (Err(_), Err(_)) => a.cmp(b),
    }
}

const MODEL_LOCK_STRIPES: usize = 64;

fn model_lock_stripe(model_name: &str) -> usize {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in model_name.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (hash as usize) & (MODEL_LOCK_STRIPES - 1)
}

fn new_lock_stripes() -> Vec<Mutex<()>> {
    (0..MODEL_LOCK_STRIPES).map(|_| Mutex::new(())).collect()
}

type ModelMap = HashMap<String, BTreeMap<String, Arc<dyn InferenceBackend>>>;

fn format_failed_versions_summary(failed_versions: &BTreeMap<String, String>) -> String {
    let mut entries: Vec<(&String, &String)> = failed_versions.iter().collect();
    entries.sort_by(|(va, _), (vb, _)| cmp_version_str(va, vb));
    entries
        .into_iter()
        .map(|(_, reason)| reason.as_str())
        .collect::<Vec<_>>()
        .join("; ")
}

fn format_ready_reload_failure_reason(error: &str) -> String {
    format!("reload failed (preserving active version): {error}")
}

/// Thread-safe registry mapping `(model_name, version)` pairs to compiled [`InferenceBackend`]
/// instances, with striped per-model serialization for dynamic load/unload operations.
pub struct ModelRegistry {
    models: RwLock<ModelMap>,
    model_locks: Vec<Mutex<()>>,
    reconcile_lock: Mutex<()>,
    model_reasons: RwLock<HashMap<String, String>>,
    version_reasons: RwLock<HashMap<(String, String), String>>,
    model_fingerprints: RwLock<HashMap<String, ModelFingerprint>>,
    failed_fingerprints: RwLock<HashMap<String, ModelFingerprint>>,
    loader: Option<Arc<dyn ModelLoader>>,
    control_mode: ModelControlMode,
    has_repository: bool,
    legacy_single_backend: bool,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRegistry {
    /// Creates an empty in-memory [`ModelRegistry`] without a backing repository loader.
    pub fn new() -> Self {
        Self {
            models: RwLock::new(HashMap::new()),
            model_locks: new_lock_stripes(),
            reconcile_lock: Mutex::new(()),
            model_reasons: RwLock::new(HashMap::new()),
            version_reasons: RwLock::new(HashMap::new()),
            model_fingerprints: RwLock::new(HashMap::new()),
            failed_fingerprints: RwLock::new(HashMap::new()),
            loader: None,
            control_mode: ModelControlMode::None,
            has_repository: false,
            legacy_single_backend: false,
        }
    }

    /// Wraps a single [`InferenceBackend`] in a one-entry registry for backward-compatible
    /// [`crate::HttpServer::bind`] usage.
    pub fn from_single_backend(backend: Arc<dyn InferenceBackend>) -> Self {
        let mut registry = Self::new();
        registry.legacy_single_backend = true;
        let meta = backend.metadata();
        let mut versions = BTreeMap::new();
        if meta.versions.is_empty() {
            versions.insert(String::new(), Arc::clone(&backend));
        } else {
            for ver in &meta.versions {
                versions.insert(ver.clone(), Arc::clone(&backend));
            }
        }
        if let Ok(mut guard) = registry.models.write() {
            guard.insert(meta.name.clone(), versions);
        }
        registry
    }

    /// Creates a [`ModelRegistry`] backed by a repository [`ModelLoader`] and control mode.
    pub fn with_repository(control_mode: ModelControlMode, loader: Arc<dyn ModelLoader>) -> Self {
        Self {
            models: RwLock::new(HashMap::new()),
            model_locks: new_lock_stripes(),
            reconcile_lock: Mutex::new(()),
            model_reasons: RwLock::new(HashMap::new()),
            version_reasons: RwLock::new(HashMap::new()),
            model_fingerprints: RwLock::new(HashMap::new()),
            failed_fingerprints: RwLock::new(HashMap::new()),
            loader: Some(loader),
            control_mode,
            has_repository: true,
            legacy_single_backend: false,
        }
    }

    /// Returns `true` when this registry is configured with a model repository.
    pub fn has_repository(&self) -> bool {
        self.has_repository
    }

    /// Returns the sole backend when created via [`Self::from_single_backend`].
    pub fn single_backend(&self) -> Option<Arc<dyn InferenceBackend>> {
        if !self.legacy_single_backend {
            return None;
        }
        let guard = self.models.read().ok()?;
        guard
            .values()
            .next()
            .and_then(|versions| versions.values().next())
            .cloned()
    }

    /// Returns the active [`ModelControlMode`].
    pub fn control_mode(&self) -> ModelControlMode {
        self.control_mode
    }

    /// Returns `true` when at least one model version is currently loaded in the registry.
    pub fn has_loaded_models(&self) -> bool {
        let Ok(guard) = self.models.read() else {
            return false;
        };
        guard.values().any(|versions| !versions.is_empty())
    }

    /// Registers a single `(model_name, version)` backend directly into the registry.
    pub fn register(
        &self,
        model_name: impl Into<String>,
        version: impl Into<String>,
        backend: Arc<dyn InferenceBackend>,
    ) -> ServingResult<()> {
        let model_name = model_name.into();
        let version = version.into();
        let mut guard = self
            .models
            .write()
            .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
        guard
            .entry(model_name.clone())
            .or_default()
            .insert(version.clone(), backend);
        drop(guard);
        if let Ok(mut fps) = self.model_fingerprints.write() {
            fps.remove(&model_name);
        }
        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
            failed_fps.remove(&model_name);
        }
        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.remove(&model_name);
        }
        if let Ok(mut ver_reasons) = self.version_reasons.write() {
            ver_reasons.remove(&(model_name, version));
        }
        Ok(())
    }

    /// Records a human-readable unavailability reason for `model_name` (used when startup
    /// discovery fails for a model or after explicit unload).
    pub fn record_unavailable(&self, model_name: impl Into<String>, reason: impl Into<String>) {
        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.insert(model_name.into(), reason.into());
        }
    }

    /// Records a human-readable unavailability reason for a specific `(model_name, version)` pair.
    pub fn record_version_unavailable(
        &self,
        model_name: impl Into<String>,
        version: impl Into<String>,
        reason: impl Into<String>,
    ) {
        if let Ok(mut reasons) = self.version_reasons.write() {
            reasons.insert((model_name.into(), version.into()), reason.into());
        }
    }

    fn clear_version_reasons_for_model(&self, model_name: &str) {
        if let Ok(mut reasons) = self.version_reasons.write() {
            reasons.retain(|(name, _), _| name != model_name);
        }
    }

    fn set_version_reasons_for_model(
        &self,
        model_name: &str,
        failed_versions: &BTreeMap<String, String>,
    ) {
        if let Ok(mut reasons) = self.version_reasons.write() {
            reasons.retain(|(name, _), _| name != model_name);
            for (ver, reason) in failed_versions {
                reasons.insert((model_name.to_string(), ver.clone()), reason.clone());
            }
        }
    }

    fn clear_failure_state_for_model(&self, model_name: &str) {
        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
            failed_fps.remove(model_name);
        }
        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.remove(model_name);
        }
        self.clear_version_reasons_for_model(model_name);
    }

    /// Resolves `(model_name, version)` under a brief read lock, cloning the `Arc` so callers
    /// execute inference without holding any registry lock.
    ///
    /// When `version` is `None`, selects the highest loaded numeric version for `model_name`.
    pub fn resolve(
        &self,
        model_name: &str,
        version: Option<&str>,
    ) -> Option<(String, Arc<dyn InferenceBackend>)> {
        let guard = self.models.read().ok()?;
        let versions = guard.get(model_name)?;
        match version {
            Some(ver) => versions
                .get(ver)
                .map(|backend| (ver.to_string(), Arc::clone(backend))),
            None if self.legacy_single_backend => versions.values().next().map(|backend| {
                let default_ver = backend
                    .metadata()
                    .versions
                    .first()
                    .cloned()
                    .unwrap_or_default();
                (default_ver, Arc::clone(backend))
            }),
            None => versions
                .iter()
                .max_by(|(a, _), (b, _)| cmp_version_str(a, b))
                .map(|(ver, backend)| (ver.clone(), Arc::clone(backend))),
        }
    }

    /// Returns KServe v2 [`ModelMetadataResponse`] for `model_name` (and optional `version`),
    /// dynamically populating `versions` from currently loaded versions in numeric order.
    pub fn model_metadata(
        &self,
        model_name: &str,
        version: Option<&str>,
    ) -> Option<ModelMetadataResponse> {
        let guard = self.models.read().ok()?;
        let versions = guard.get(model_name)?;
        let backend = match version {
            Some(ver) => versions.get(ver)?,
            None => versions
                .iter()
                .max_by(|(a, _), (b, _)| cmp_version_str(a, b))
                .map(|(_, b)| b)?,
        };
        if self.legacy_single_backend {
            return Some(backend.metadata().clone());
        }
        let mut meta = backend.metadata().clone();
        model_name.clone_into(&mut meta.name);
        let mut list: Vec<String> = versions.keys().cloned().collect();
        list.sort_by(|a, b| cmp_version_str(a, b));
        meta.versions = list;
        Some(meta)
    }

    /// Returns sorted loaded version strings for `model_name`, or `None` when `model_name` has no
    /// currently loaded versions.
    ///
    /// Versions are ordered using the same numeric-first ordering as [`Self::loaded_summary`].
    pub fn loaded_versions(&self, model_name: &str) -> Option<Vec<String>> {
        let guard = self.models.read().ok()?;
        let versions = guard.get(model_name)?;
        if versions.is_empty() {
            return None;
        }
        let mut vers: Vec<String> = versions.keys().cloned().collect();
        vers.sort_by(|a, b| cmp_version_str(a, b));
        Some(vers)
    }

    /// Returns a deterministic summary of all loaded `(model_name, sorted_versions)` pairs.
    pub fn loaded_summary(&self) -> Vec<(String, Vec<String>)> {
        let Ok(guard) = self.models.read() else {
            return Vec::new();
        };
        let mut summary: Vec<(String, Vec<String>)> = guard
            .iter()
            .filter(|(_, versions)| !versions.is_empty())
            .map(|(name, versions)| {
                let mut vers: Vec<String> = versions.keys().cloned().collect();
                vers.sort_by(|a, b| cmp_version_str(a, b));
                (name.clone(), vers)
            })
            .collect();
        summary.sort_by(|(a, _), (b, _)| a.cmp(b));
        summary
    }

    /// Builds the KServe v2 `POST /v2/repository/index` entry list.
    ///
    /// When `ready_only` is `true`, only entries in state `"READY"` are returned.
    pub fn repository_index(&self, ready_only: bool) -> ServingResult<Vec<RepositoryIndexEntry>> {
        let loaded_versions: Vec<(String, String)> = {
            let guard = self
                .models
                .read()
                .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
            let mut pairs = Vec::new();
            for (name, versions) in guard.iter() {
                for version in versions.keys() {
                    pairs.push((name.clone(), version.clone()));
                }
            }
            pairs
        };
        let reasons = self
            .model_reasons
            .read()
            .map_err(|_| ServingError::invalid_state("model reasons lock poisoned"))?
            .clone();
        let ver_reasons = self
            .version_reasons
            .read()
            .map_err(|_| ServingError::invalid_state("version reasons lock poisoned"))?
            .clone();

        let mut entries = Vec::with_capacity(loaded_versions.len());
        let mut loaded_pairs: HashSet<(String, String)> = HashSet::new();
        let mut loaded_models: HashSet<String> = HashSet::new();

        for (name, version) in loaded_versions {
            let key = (name.clone(), version.clone());
            let reason = ver_reasons
                .get(&key)
                .or_else(|| reasons.get(&name))
                .map(|err| format_ready_reload_failure_reason(err));
            loaded_pairs.insert(key);
            loaded_models.insert(name.clone());
            entries.push(RepositoryIndexEntry {
                name,
                version: Some(version),
                state: MODEL_STATE_READY.to_string(),
                reason,
            });
        }

        if !ready_only {
            let mut seen_unavailable_models: HashSet<String> = HashSet::new();
            let mut seen_unavailable_pairs: HashSet<(String, String)> = HashSet::new();
            if let Some(ref loader) = self.loader {
                let discovered = loader.list_repository_models()?;
                for (name, version) in discovered {
                    let key = (name.clone(), version.clone());
                    if !loaded_pairs.contains(&key) {
                        seen_unavailable_models.insert(name.clone());
                        seen_unavailable_pairs.insert(key.clone());
                        let reason = ver_reasons
                            .get(&key)
                            .or_else(|| reasons.get(&name))
                            .cloned();
                        entries.push(RepositoryIndexEntry {
                            name,
                            version: Some(version),
                            state: MODEL_STATE_UNAVAILABLE.to_string(),
                            reason,
                        });
                    }
                }
            }

            for ((name, version), reason) in ver_reasons {
                let key = (name.clone(), version.clone());
                if !loaded_pairs.contains(&key) && !seen_unavailable_pairs.contains(&key) {
                    seen_unavailable_models.insert(name.clone());
                    entries.push(RepositoryIndexEntry {
                        name,
                        version: Some(version),
                        state: MODEL_STATE_UNAVAILABLE.to_string(),
                        reason: Some(reason),
                    });
                }
            }

            for (name, reason) in reasons {
                if !loaded_models.contains(&name) && !seen_unavailable_models.contains(&name) {
                    entries.push(RepositoryIndexEntry {
                        name,
                        version: None,
                        state: MODEL_STATE_UNAVAILABLE.to_string(),
                        reason: Some(reason),
                    });
                }
            }
        }

        entries.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| match (a.version.as_deref(), b.version.as_deref()) {
                    (Some(va), Some(vb)) => cmp_version_str(va, vb),
                    (Some(_), None) => Ordering::Greater,
                    (None, Some(_)) => Ordering::Less,
                    (None, None) => Ordering::Equal,
                })
        });

        Ok(entries)
    }

    /// Dynamically loads (or reloads) all versions of `raw_model_name` from the configured
    /// repository when [`ModelControlMode::Explicit`] is active.
    pub fn load_model(&self, raw_model_name: &str) -> ServingResult<()> {
        let model_name = decode_and_validate_http_model_name(raw_model_name)?;
        self.load_decoded_model(&model_name)
    }

    pub(crate) fn load_decoded_model(&self, model_name: &str) -> ServingResult<()> {
        let model_name = validate_decoded_model_name(model_name)?;
        if self.control_mode != ModelControlMode::Explicit {
            return Err(ServingError::invalid_arg(
                "model load is disabled; start server with --model-control-mode explicit",
            ));
        }
        let Some(ref loader) = self.loader else {
            return Err(ServingError::invalid_arg(
                "model load requires a configured --model-repository",
            ));
        };

        let _op_guard = self.model_locks[model_lock_stripe(model_name)]
            .lock()
            .map_err(|_| ServingError::invalid_state("per-model operation lock poisoned"))?;

        if let Ok(mut fps) = self.model_fingerprints.write() {
            fps.remove(model_name);
        }
        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
            failed_fps.remove(model_name);
        }

        let outcome = match loader.load_model_versions(model_name) {
            Ok(outcome) => outcome,
            Err(err) => {
                if !matches!(err, ServingError::NotFound(_)) {
                    self.clear_version_reasons_for_model(model_name);
                    self.record_unavailable(model_name, err.message());
                }
                return Err(err);
            }
        };

        if outcome.loaded.is_empty() {
            if !outcome.failed_versions.is_empty() {
                if let Ok(mut reasons) = self.model_reasons.write() {
                    reasons.remove(model_name);
                }
                self.set_version_reasons_for_model(model_name, &outcome.failed_versions);
                return Err(ServingError::invalid_arg(format_failed_versions_summary(
                    &outcome.failed_versions,
                )));
            }
            let msg = format!("no valid model versions found for `{model_name}`");
            self.clear_version_reasons_for_model(model_name);
            self.record_unavailable(model_name, &msg);
            return Err(ServingError::invalid_arg(msg));
        }

        let mut version_map = BTreeMap::new();
        for item in outcome.loaded {
            version_map.insert(item.version, item.backend);
        }

        let mut guard = self
            .models
            .write()
            .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
        if !outcome.failed_versions.is_empty()
            && let Some(existing) = guard.get(model_name)
        {
            for failed_ver in outcome.failed_versions.keys() {
                if !version_map.contains_key(failed_ver)
                    && let Some(prev_backend) = existing.get(failed_ver)
                {
                    version_map.insert(failed_ver.clone(), Arc::clone(prev_backend));
                }
            }
        }
        guard.insert(model_name.to_string(), version_map);
        drop(guard);

        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.remove(model_name);
        }
        if outcome.failed_versions.is_empty() {
            self.clear_version_reasons_for_model(model_name);
            Ok(())
        } else {
            self.set_version_reasons_for_model(model_name, &outcome.failed_versions);
            Err(ServingError::invalid_arg(format_failed_versions_summary(
                &outcome.failed_versions,
            )))
        }
    }

    /// Dynamically unloads `raw_model_name` when [`ModelControlMode::Explicit`] is active.
    ///
    /// Existing in-flight inference calls keep their cloned `Arc<dyn InferenceBackend>` until
    /// completion while new requests immediately observe `404 Not Found`.
    pub fn unload_model(&self, raw_model_name: &str) -> ServingResult<()> {
        let model_name = decode_and_validate_http_model_name(raw_model_name)?;
        self.unload_decoded_model(&model_name)
    }

    pub(crate) fn unload_decoded_model(&self, model_name: &str) -> ServingResult<()> {
        let model_name = validate_decoded_model_name(model_name)?;
        if self.control_mode != ModelControlMode::Explicit {
            return Err(ServingError::invalid_arg(
                "model unload is disabled; start server with --model-control-mode explicit",
            ));
        }

        let _op_guard = self.model_locks[model_lock_stripe(model_name)]
            .lock()
            .map_err(|_| ServingError::invalid_state("per-model operation lock poisoned"))?;

        let removed = {
            let mut guard = self
                .models
                .write()
                .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
            guard.remove(model_name)
        };

        if removed.is_none() {
            return Err(ServingError::not_found(format!(
                "model `{model_name}` not found"
            )));
        }

        if let Ok(mut fps) = self.model_fingerprints.write() {
            fps.remove(model_name);
        }
        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
            failed_fps.remove(model_name);
        }
        self.clear_version_reasons_for_model(model_name);
        self.record_unavailable(model_name, "unloaded");
        Ok(())
    }

    /// Reconciles the in-memory registry with the backing repository's current on-disk state.
    ///
    /// Acquires per-model striped locks without holding the global `models` write lock during
    /// filesystem I/O or library loading. Unchanged models are skipped via their cached
    /// [`ModelFingerprint`], modified or newly added models have their version maps atomically
    /// swapped, failed reloads preserve the previously loaded version map, and removed models
    /// are unloaded while in-flight requests retain their cloned backend handles.
    pub fn reconcile_repository(&self) -> ServingResult<ReconcileReport> {
        let Some(ref loader) = self.loader else {
            return Err(ServingError::invalid_arg(
                "repository polling requires a configured --model-repository",
            ));
        };

        let _reconcile_guard = self
            .reconcile_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let discovered = loader.discover_model_fingerprints()?;
        let mut report = ReconcileReport::default();

        for (model_name, fingerprint) in &discovered {
            if validate_decoded_model_name(model_name).is_err() {
                continue;
            }
            let _op_guard = self.model_locks[model_lock_stripe(model_name)]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            let already_loaded = self
                .models
                .read()
                .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?
                .contains_key(model_name);

            let matches_loaded = already_loaded
                && self
                    .model_fingerprints
                    .read()
                    .map_err(|_| ServingError::invalid_state("model fingerprints lock poisoned"))?
                    .get(model_name)
                    == Some(fingerprint);

            if matches_loaded {
                self.clear_failure_state_for_model(model_name);
                report.unchanged.push(model_name.clone());
                continue;
            }

            let matches_failed = self
                .failed_fingerprints
                .read()
                .map_err(|_| ServingError::invalid_state("failed fingerprints lock poisoned"))?
                .get(model_name)
                == Some(fingerprint);

            if matches_failed {
                report.unchanged.push(model_name.clone());
                continue;
            }

            let outcome = match loader.load_model_versions(model_name) {
                Ok(outcome) => outcome,
                Err(err) => {
                    if !matches!(err, ServingError::NotFound(_)) {
                        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
                            failed_fps.insert(model_name.clone(), fingerprint.clone());
                        }
                        self.clear_version_reasons_for_model(model_name);
                        self.record_unavailable(model_name, err.message());
                    }
                    report
                        .failed
                        .push((model_name.clone(), err.message().to_string()));
                    continue;
                }
            };

            if outcome.loaded.is_empty() {
                if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
                    failed_fps.insert(model_name.clone(), fingerprint.clone());
                }
                if !outcome.failed_versions.is_empty() {
                    if let Ok(mut reasons) = self.model_reasons.write() {
                        reasons.remove(model_name);
                    }
                    self.set_version_reasons_for_model(model_name, &outcome.failed_versions);
                    report.failed.push((
                        model_name.clone(),
                        format_failed_versions_summary(&outcome.failed_versions),
                    ));
                } else {
                    let msg = format!("no valid model versions found for `{model_name}`");
                    self.clear_version_reasons_for_model(model_name);
                    self.record_unavailable(model_name, &msg);
                    report.failed.push((model_name.clone(), msg));
                }
                continue;
            }

            let mut version_map = BTreeMap::new();
            let mut freshly_loaded = HashSet::new();
            for item in outcome.loaded {
                freshly_loaded.insert(item.version.clone());
                version_map.insert(item.version, item.backend);
            }

            let mut preserved_versions = HashSet::new();
            {
                let mut guard = self
                    .models
                    .write()
                    .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
                if !outcome.failed_versions.is_empty()
                    && let Some(existing) = guard.get(model_name)
                {
                    for failed_ver in outcome.failed_versions.keys() {
                        if !version_map.contains_key(failed_ver)
                            && let Some(prev_backend) = existing.get(failed_ver)
                        {
                            version_map.insert(failed_ver.clone(), Arc::clone(prev_backend));
                            preserved_versions.insert(failed_ver.clone());
                        }
                    }
                }
                guard.insert(model_name.clone(), version_map);
            }
            {
                let mut fps = self
                    .model_fingerprints
                    .write()
                    .map_err(|_| ServingError::invalid_state("model fingerprints lock poisoned"))?;
                let loaded_fp = if outcome.failed_versions.is_empty() {
                    fingerprint.clone()
                } else {
                    let mut versions: Vec<VersionFingerprint> = fingerprint
                        .versions
                        .iter()
                        .filter(|v| freshly_loaded.contains(&v.version))
                        .cloned()
                        .collect();
                    if let Some(prev_fp) = fps.get(model_name) {
                        for prev_ver in &prev_fp.versions {
                            if preserved_versions.contains(&prev_ver.version) {
                                versions.push(prev_ver.clone());
                            }
                        }
                    }
                    versions.sort_by(|a, b| cmp_version_str(&a.version, &b.version));
                    ModelFingerprint { versions }
                };
                fps.insert(model_name.clone(), loaded_fp);
            }

            if outcome.failed_versions.is_empty() {
                self.clear_failure_state_for_model(model_name);
                report.loaded.push(model_name.clone());
            } else {
                if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
                    failed_fps.insert(model_name.clone(), fingerprint.clone());
                }
                if let Ok(mut reasons) = self.model_reasons.write() {
                    reasons.remove(model_name);
                }
                self.set_version_reasons_for_model(model_name, &outcome.failed_versions);
                report.loaded.push(model_name.clone());
                report.failed.push((
                    model_name.clone(),
                    format_failed_versions_summary(&outcome.failed_versions),
                ));
            }
        }

        let mut loaded_names: Vec<String> = self
            .models
            .read()
            .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?
            .keys()
            .cloned()
            .collect();
        loaded_names.sort();

        for model_name in loaded_names {
            if discovered.contains_key(&model_name) {
                continue;
            }
            let _op_guard = self.model_locks[model_lock_stripe(&model_name)]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            let removed = {
                let mut guard = self
                    .models
                    .write()
                    .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
                guard.remove(&model_name)
            };
            if let Ok(mut fps) = self.model_fingerprints.write() {
                fps.remove(&model_name);
            }
            self.clear_failure_state_for_model(&model_name);
            if removed.is_some() {
                report.unloaded.push(model_name);
            }
        }

        if let Ok(mut failed_fps) = self.failed_fingerprints.write() {
            failed_fps.retain(|name, _| discovered.contains_key(name));
        }
        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.retain(|name, _| discovered.contains_key(name));
        }
        if let Ok(mut ver_reasons) = self.version_reasons.write() {
            ver_reasons.retain(|(name, ver), _| {
                discovered
                    .get(name)
                    .is_some_and(|fp| fp.versions.iter().any(|v| v.version == *ver))
            });
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CASTFORGE_PLATFORM, KSERVE_DATATYPE_FP32, TensorMetadata};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::thread;

    struct DummyBackend {
        meta: ModelMetadataResponse,
        tag: f32,
    }

    impl DummyBackend {
        fn new(name: &str, version: &str, tag: f32) -> Self {
            Self {
                meta: ModelMetadataResponse {
                    name: name.to_string(),
                    versions: vec![version.to_string()],
                    platform: CASTFORGE_PLATFORM.to_string(),
                    inputs: vec![TensorMetadata {
                        name: "x".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![1],
                    }],
                    outputs: vec![TensorMetadata {
                        name: "y".to_string(),
                        datatype: KSERVE_DATATYPE_FP32.to_string(),
                        shape: vec![1],
                    }],
                },
                tag,
            }
        }
    }

    impl InferenceBackend for DummyBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.meta
        }

        fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            Ok(vec![self.tag.to_le_bytes().to_vec()])
        }
    }

    struct MockLoader {
        available: Mutex<HashMap<String, Vec<(String, f32)>>>,
        active_loads: AtomicUsize,
        max_concurrent_loads: AtomicUsize,
    }

    impl MockLoader {
        fn new() -> Self {
            Self {
                available: Mutex::new(HashMap::new()),
                active_loads: AtomicUsize::new(0),
                max_concurrent_loads: AtomicUsize::new(0),
            }
        }

        fn set_model(&self, name: &str, versions: Vec<(String, f32)>) {
            self.available
                .lock()
                .expect("lock available")
                .insert(name.to_string(), versions);
        }
    }

    impl ModelLoader for MockLoader {
        fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
            let guard = self.available.lock().expect("lock available");
            let mut out = Vec::new();
            for (name, versions) in guard.iter() {
                for (ver, _) in versions {
                    out.push((name.clone(), ver.clone()));
                }
            }
            Ok(out)
        }

        fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
            let in_flight = self.active_loads.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            self.max_concurrent_loads
                .fetch_max(in_flight, AtomicOrdering::SeqCst);
            thread::sleep(std::time::Duration::from_millis(15));
            let res = {
                let guard = self.available.lock().expect("lock available");
                match guard.get(model_name) {
                    Some(versions) => Ok(versions
                        .iter()
                        .map(|(ver, tag)| LoadedModelVersion {
                            version: ver.clone(),
                            backend: Arc::new(DummyBackend::new(model_name, ver, *tag)),
                        })
                        .collect()),
                    None => Err(ServingError::invalid_arg(format!(
                        "model `{model_name}` not found in repository"
                    ))),
                }
            };
            self.active_loads.fetch_sub(1, AtomicOrdering::SeqCst);
            res
        }
    }

    #[test]
    fn test_validate_model_name_blocks_traversal_and_control_chars() {
        assert_eq!(
            decode_and_validate_http_model_name("add_vec").expect("valid"),
            "add_vec"
        );
        assert_eq!(
            decode_and_validate_http_model_name("model-v2.1").expect("valid"),
            "model-v2.1"
        );
        assert_eq!(
            validate_decoded_model_name("add%20ok").expect("decoded valid"),
            "add%20ok"
        );
        for bad in [
            "",
            ".",
            "..",
            "..%2Fsecret",
            "..%2fsecret",
            "%2e%2e",
            "a/b",
            "a\\b",
            "foo%5cbar",
            "foo%00bar",
            "foo\0bar",
            " lead",
            "trail ",
            "bad%2",
            "bad%ZZ",
        ] {
            assert!(
                decode_and_validate_http_model_name(bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn test_validate_version_dir_name() {
        assert!(validate_version_dir_name("1"));
        assert!(validate_version_dir_name("2"));
        assert!(validate_version_dir_name("10"));
        for bad in ["", "0", "01", "-1", "v1", "1.0", "abc"] {
            assert!(
                !validate_version_dir_name(bad),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn test_highest_numeric_version_resolution() {
        let registry = ModelRegistry::new();
        registry
            .register("m", "2", Arc::new(DummyBackend::new("m", "2", 2.0)))
            .expect("register v2");
        registry
            .register("m", "10", Arc::new(DummyBackend::new("m", "10", 10.0)))
            .expect("register v10");
        registry
            .register("m", "1", Arc::new(DummyBackend::new("m", "1", 1.0)))
            .expect("register v1");

        let (ver, backend) = registry.resolve("m", None).expect("resolve latest");
        assert_eq!(ver, "10");
        let out = backend.infer(&[]).expect("infer");
        assert_eq!(out[0], 10.0f32.to_le_bytes());

        let (ver2, _) = registry.resolve("m", Some("2")).expect("resolve v2");
        assert_eq!(ver2, "2");
        assert!(registry.resolve("m", Some("99")).is_none());

        let meta = registry.model_metadata("m", None).expect("metadata");
        assert_eq!(meta.versions, vec!["1", "2", "10"]);
    }

    #[test]
    fn test_explicit_load_unload_and_index_filtering() {
        let loader = Arc::new(MockLoader::new());
        loader.set_model(
            "alpha",
            vec![("1".to_string(), 1.0), ("2".to_string(), 2.0)],
        );
        loader.set_model("beta", vec![("1".to_string(), 3.0)]);

        let registry = ModelRegistry::with_repository(ModelControlMode::Explicit, loader);
        let all_before = registry.repository_index(false).expect("index");
        assert_eq!(all_before.len(), 3);
        assert!(
            all_before
                .iter()
                .all(|e| e.state == MODEL_STATE_UNAVAILABLE)
        );

        let ready_before = registry.repository_index(true).expect("ready index");
        assert!(ready_before.is_empty());

        registry.load_model("alpha").expect("load alpha");
        let ready_after = registry.repository_index(true).expect("ready index");
        assert_eq!(ready_after.len(), 2);
        assert_eq!(ready_after[0].name, "alpha");
        assert_eq!(ready_after[0].version.as_deref(), Some("1"));
        assert_eq!(ready_after[1].version.as_deref(), Some("2"));

        registry.unload_model("alpha").expect("unload alpha");
        assert!(registry.resolve("alpha", None).is_none());
        let err = registry
            .unload_model("alpha")
            .expect_err("second unload must fail");
        assert!(matches!(err, ServingError::NotFound(_)));
    }

    #[test]
    fn test_per_model_serialization_for_concurrent_loads() {
        let loader = Arc::new(MockLoader::new());
        loader.set_model("shared", vec![("1".to_string(), 1.0)]);
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        ));
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let reg = Arc::clone(&registry);
            let bar = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                bar.wait();
                reg.load_model("shared").expect("serialized load");
            }));
        }
        for h in handles {
            h.join().expect("join");
        }
        assert_eq!(
            loader.max_concurrent_loads.load(AtomicOrdering::SeqCst),
            1,
            "loads for the same model must serialize"
        );
    }

    #[test]
    fn test_load_and_unload_decoded_model_single_decode_semantics() {
        let loader = Arc::new(MockLoader::new());
        loader.set_model("add%20ok", vec![("1".to_string(), 1.0)]);
        loader.set_model("my model", vec![("1".to_string(), 2.0)]);
        loader.set_model("a+b", vec![("1".to_string(), 3.0)]);
        loader.set_model("v1@prod", vec![("1".to_string(), 4.0)]);
        loader.set_model("mod\u{00e8}le", vec![("1".to_string(), 5.0)]);

        let registry = ModelRegistry::with_repository(ModelControlMode::Explicit, loader);

        // Public load_model/unload_model percent-decode once for API compatibility.
        registry
            .load_model("add%2520ok")
            .expect("public load_model decodes add%2520ok -> add%20ok");
        assert!(registry.resolve("add%20ok", None).is_some());
        assert!(registry.resolve("add ok", None).is_none());
        registry
            .unload_model("add%2520ok")
            .expect("public unload_model decodes add%2520ok -> add%20ok");
        assert!(registry.resolve("add%20ok", None).is_none());

        // Crate-internal decoded helpers never double-decode literal `%` sequences.
        for decoded in ["add%20ok", "my model", "a+b", "v1@prod", "mod\u{00e8}le"] {
            registry
                .load_decoded_model(decoded)
                .expect("load_decoded_model");
            assert!(
                registry.resolve(decoded, None).is_some(),
                "expected `{decoded}` to resolve"
            );
            registry
                .unload_decoded_model(decoded)
                .expect("unload_decoded_model");
            assert!(registry.resolve(decoded, None).is_none());
        }

        // Invalid decoded names are still rejected by decoded helpers.
        assert!(registry.load_decoded_model("../secret").is_err());
        assert!(registry.unload_decoded_model(" lead").is_err());
    }

    #[test]
    fn test_has_loaded_models_tracks_registration_and_unload() {
        let empty = ModelRegistry::new();
        assert!(!empty.has_loaded_models());

        let single =
            ModelRegistry::from_single_backend(Arc::new(DummyBackend::new("single", "1", 1.0)));
        assert!(single.has_loaded_models());

        let loader = Arc::new(MockLoader::new());
        loader.set_model("alpha", vec![("1".to_string(), 1.0)]);
        let repo_reg = ModelRegistry::with_repository(ModelControlMode::Explicit, loader);
        assert!(!repo_reg.has_loaded_models());

        repo_reg.load_model("alpha").expect("load alpha");
        assert!(repo_reg.has_loaded_models());

        repo_reg.unload_model("alpha").expect("unload alpha");
        assert!(!repo_reg.has_loaded_models());

        empty
            .register("beta", "1", Arc::new(DummyBackend::new("beta", "1", 2.0)))
            .expect("register beta");
        assert!(empty.has_loaded_models());
    }

    type PollMockEntry = (ModelFingerprint, Result<Vec<(String, f32)>, String>);

    struct PollMockLoader {
        models: Mutex<HashMap<String, PollMockEntry>>,
        load_calls: AtomicUsize,
    }

    impl PollMockLoader {
        fn new() -> Self {
            Self {
                models: Mutex::new(HashMap::new()),
                load_calls: AtomicUsize::new(0),
            }
        }

        fn set_ok(&self, name: &str, artifact_len: u64, versions: Vec<(String, f32)>) {
            let fp = ModelFingerprint {
                versions: versions
                    .iter()
                    .map(|(ver, _)| {
                        let artifact_name = format!("lib{name}.so");
                        VersionFingerprint {
                            version: ver.clone(),
                            artifact_name: artifact_name.clone(),
                            artifact_len: Some(artifact_len),
                            artifact_modified: None,
                            sidecar_len: Some(128),
                            sidecar_modified: None,
                            artifacts: vec![ArtifactFingerprint {
                                artifact_name,
                                artifact_len: Some(artifact_len),
                                artifact_modified: None,
                                sidecar_len: Some(128),
                                sidecar_modified: None,
                            }],
                        }
                    })
                    .collect(),
            };
            self.models
                .lock()
                .expect("lock models")
                .insert(name.to_string(), (fp, Ok(versions)));
        }

        fn set_err(&self, name: &str, artifact_len: u64, err: &str) {
            let artifact_name = format!("lib{name}.so");
            let fp = ModelFingerprint {
                versions: vec![VersionFingerprint {
                    version: "1".to_string(),
                    artifact_name: artifact_name.clone(),
                    artifact_len: Some(artifact_len),
                    artifact_modified: None,
                    sidecar_len: None,
                    sidecar_modified: None,
                    artifacts: vec![ArtifactFingerprint {
                        artifact_name,
                        artifact_len: Some(artifact_len),
                        artifact_modified: None,
                        sidecar_len: None,
                        sidecar_modified: None,
                    }],
                }],
            };
            self.models
                .lock()
                .expect("lock models")
                .insert(name.to_string(), (fp, Err(err.to_string())));
        }

        fn remove(&self, name: &str) {
            self.models.lock().expect("lock models").remove(name);
        }
    }

    impl ModelLoader for PollMockLoader {
        fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
            let guard = self.models.lock().expect("lock models");
            let mut out = Vec::new();
            for (name, (fp, _)) in guard.iter() {
                for v in &fp.versions {
                    out.push((name.clone(), v.version.clone()));
                }
            }
            Ok(out)
        }

        fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
            self.load_calls.fetch_add(1, AtomicOrdering::SeqCst);
            let guard = self.models.lock().expect("lock models");
            match guard.get(model_name) {
                Some((_, Ok(versions))) => Ok(versions
                    .iter()
                    .map(|(ver, tag)| LoadedModelVersion {
                        version: ver.clone(),
                        backend: Arc::new(DummyBackend::new(model_name, ver, *tag)),
                    })
                    .collect()),
                Some((_, Err(msg))) => Err(ServingError::invalid_arg(msg.clone())),
                None => Err(ServingError::not_found(format!(
                    "model `{model_name}` not found"
                ))),
            }
        }

        fn discover_model_fingerprints(&self) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
            let guard = self.models.lock().expect("lock models");
            Ok(guard
                .iter()
                .map(|(name, (fp, _))| (name.clone(), fp.clone()))
                .collect())
        }
    }

    #[test]
    fn test_poll_mode_reconcile_skips_unchanged_preserves_healthy_and_unloads() {
        assert_eq!(ModelControlMode::Poll.as_str(), "poll");

        let loader = Arc::new(PollMockLoader::new());
        loader.set_ok("alpha", 100, vec![("1".to_string(), 1.0)]);

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );

        // /load and /unload must be rejected in poll mode.
        assert!(matches!(
            registry.load_model("alpha"),
            Err(ServingError::InvalidArgument(_))
        ));
        assert!(matches!(
            registry.unload_model("alpha"),
            Err(ServingError::InvalidArgument(_))
        ));

        // 1. Initial reconcile loads alpha v1.
        let r1 = registry.reconcile_repository().expect("initial reconcile");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert!(r1.unchanged.is_empty());
        assert!(r1.unloaded.is_empty());
        assert!(r1.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // 2. Unchanged fingerprint skips reload.
        let r2 = registry.reconcile_repository().expect("second reconcile");
        assert!(r2.loaded.is_empty());
        assert_eq!(r2.unchanged, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // 3. Corrupt update to alpha fails but preserves healthy v1; never-loaded `broken` records
        //    an unavailability reason.
        loader.set_err("alpha", 101, "integrity_mismatch");
        loader.set_err("broken", 50, "missing_sidecar");
        let r3 = registry.reconcile_repository().expect("failure reconcile");
        assert!(r3.loaded.is_empty());
        assert_eq!(r3.failed.len(), 2);
        let (ver, backend) = registry.resolve("alpha", None).expect("v1 still serving");
        assert_eq!(ver, "1");
        assert_eq!(backend.infer(&[]).expect("infer")[0], 1.0f32.to_le_bytes());

        let idx = registry.repository_index(false).expect("index");
        let alpha_entry = idx
            .iter()
            .find(|e| e.name == "alpha")
            .expect("alpha in index");
        assert_eq!(alpha_entry.state, MODEL_STATE_READY);
        let alpha_reason = alpha_entry
            .reason
            .as_deref()
            .expect("alpha READY entry must surface reload failure reason");
        assert!(alpha_reason.contains("reload failed"));
        assert!(alpha_reason.contains("preserving active version"));
        assert!(alpha_reason.contains("integrity_mismatch"));
        let broken_entry = idx
            .iter()
            .find(|e| e.name == "broken")
            .expect("broken in index");
        assert_eq!(broken_entry.state, MODEL_STATE_UNAVAILABLE);
        assert_eq!(broken_entry.reason.as_deref(), Some("missing_sidecar"));

        // 4. Valid v2 replaces alpha while cloned handle to v1 continues to work.
        let (_, in_flight_v1) = registry.resolve("alpha", None).expect("clone v1 handle");
        loader.set_ok(
            "alpha",
            200,
            vec![("1".to_string(), 1.0), ("2".to_string(), 2.0)],
        );
        let r4 = registry.reconcile_repository().expect("recovery reconcile");
        assert_eq!(r4.loaded, vec!["alpha"]);
        let idx_recovered = registry.repository_index(true).expect("recovered index");
        assert_eq!(idx_recovered.len(), 2);
        assert!(idx_recovered.iter().all(|e| e.reason.is_none()));
        let (ver, backend_v2) = registry.resolve("alpha", None).expect("resolve v2");
        assert_eq!(ver, "2");
        assert_eq!(
            backend_v2.infer(&[]).expect("infer v2")[0],
            2.0f32.to_le_bytes()
        );
        assert_eq!(
            in_flight_v1.infer(&[]).expect("in-flight v1")[0],
            1.0f32.to_le_bytes()
        );

        // 5. Deleting models unloads alpha and clears stale unavailable reasons for broken.
        loader.remove("alpha");
        loader.remove("broken");
        let r5 = registry.reconcile_repository().expect("unload reconcile");
        assert_eq!(r5.unloaded, vec!["alpha"]);
        assert!(registry.resolve("alpha", None).is_none());
        assert!(
            registry
                .repository_index(false)
                .expect("empty index")
                .is_empty()
        );
        assert_eq!(
            in_flight_v1.infer(&[]).expect("in-flight after unload")[0],
            1.0f32.to_le_bytes()
        );
    }

    #[test]
    fn test_reconcile_repository_serializes_concurrent_calls() {
        struct TrackingLoader {
            active_discovers: AtomicUsize,
            max_concurrent_discovers: AtomicUsize,
        }

        impl ModelLoader for TrackingLoader {
            fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
                Ok(vec![("alpha".to_string(), "1".to_string())])
            }

            fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
                Ok(vec![LoadedModelVersion {
                    version: "1".to_string(),
                    backend: Arc::new(DummyBackend::new(model_name, "1", 1.0)),
                }])
            }

            fn discover_model_fingerprints(
                &self,
            ) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
                let in_flight = self.active_discovers.fetch_add(1, AtomicOrdering::SeqCst) + 1;
                self.max_concurrent_discovers
                    .fetch_max(in_flight, AtomicOrdering::SeqCst);
                thread::sleep(std::time::Duration::from_millis(20));
                self.active_discovers.fetch_sub(1, AtomicOrdering::SeqCst);

                let mut map = BTreeMap::new();
                map.insert(
                    "alpha".to_string(),
                    ModelFingerprint {
                        versions: vec![VersionFingerprint {
                            version: "1".to_string(),
                            artifact_name: "libalpha.so".to_string(),
                            artifact_len: Some(100),
                            artifact_modified: None,
                            sidecar_len: Some(64),
                            sidecar_modified: None,
                            artifacts: vec![ArtifactFingerprint {
                                artifact_name: "libalpha.so".to_string(),
                                artifact_len: Some(100),
                                artifact_modified: None,
                                sidecar_len: Some(64),
                                sidecar_modified: None,
                            }],
                        }],
                    },
                );
                Ok(map)
            }
        }

        let loader = Arc::new(TrackingLoader {
            active_discovers: AtomicUsize::new(0),
            max_concurrent_discovers: AtomicUsize::new(0),
        });
        let registry = Arc::new(ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        ));
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let reg = Arc::clone(&registry);
            let bar = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                bar.wait();
                reg.reconcile_repository().expect("serialized reconcile");
            }));
        }
        for h in handles {
            h.join().expect("join");
        }
        assert_eq!(
            loader.max_concurrent_discovers.load(AtomicOrdering::SeqCst),
            1,
            "concurrent reconcile_repository calls must serialize"
        );
    }

    #[test]
    fn test_register_and_load_decoded_model_invalidate_stale_fingerprints() {
        let loader = Arc::new(PollMockLoader::new());
        loader.set_ok("alpha", 100, vec![("1".to_string(), 1.0)]);

        let poll_registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        let r1 = poll_registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // Manual re-registration must invalidate the cached fingerprint so the next reconcile
        // reloads from the repository instead of skipping as unchanged.
        poll_registry
            .register("alpha", "1", Arc::new(DummyBackend::new("alpha", "1", 9.0)))
            .expect("manual register");
        let r2 = poll_registry.reconcile_repository().expect("r2");
        assert_eq!(r2.loaded, vec!["alpha"]);
        assert!(r2.unchanged.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);

        // Explicit load_decoded_model must also invalidate any cached fingerprint.
        let explicit_registry = ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        let e1 = explicit_registry.reconcile_repository().expect("e1");
        assert_eq!(e1.loaded, vec!["alpha"]);
        explicit_registry
            .load_decoded_model("alpha")
            .expect("explicit reload");
        let e2 = explicit_registry.reconcile_repository().expect("e2");
        assert_eq!(e2.loaded, vec!["alpha"]);
        assert!(e2.unchanged.is_empty());
    }

    #[test]
    fn test_model_version_policy_parsing_display_validation_and_selection() {
        assert_eq!(
            ModelVersionPolicy::default(),
            ModelVersionPolicy::Latest { num_versions: 1 }
        );
        assert_eq!(ModelVersionPolicy::default().to_string(), "latest:1");
        assert_eq!(ModelVersionPolicy::All.to_string(), "all");
        assert_eq!(
            ModelVersionPolicy::Specific(vec![1, 3]).to_string(),
            "specific:1,3"
        );

        assert_eq!(
            "latest"
                .parse::<ModelVersionPolicy>()
                .expect("parse latest"),
            ModelVersionPolicy::Latest { num_versions: 1 }
        );
        assert_eq!(
            "latest:3"
                .parse::<ModelVersionPolicy>()
                .expect("parse latest:3"),
            ModelVersionPolicy::Latest { num_versions: 3 }
        );
        assert_eq!(
            "all".parse::<ModelVersionPolicy>().expect("parse all"),
            ModelVersionPolicy::All
        );
        assert_eq!(
            "specific:3,1,3"
                .parse::<ModelVersionPolicy>()
                .expect("parse specific"),
            ModelVersionPolicy::Specific(vec![1, 3])
        );

        for invalid in [
            "",
            "none",
            "latest:",
            "latest:0",
            "latest:-1",
            "latest:+2",
            "latest:abc",
            "specific:",
            "specific:0",
            "specific:1,0",
            "specific:1,",
            "specific:,1",
            "specific:1,,2",
            "specific:+1",
            "specific:abc",
        ] {
            assert!(
                invalid.parse::<ModelVersionPolicy>().is_err(),
                "expected `{invalid}` to fail parsing"
            );
        }

        assert!(
            ModelVersionPolicy::Latest { num_versions: 0 }
                .validate()
                .is_err()
        );
        assert!(ModelVersionPolicy::Specific(vec![]).validate().is_err());
        assert!(ModelVersionPolicy::Specific(vec![1, 0]).validate().is_err());
        assert!(
            ModelVersionPolicy::Latest { num_versions: 2 }
                .validate()
                .is_ok()
        );
        assert!(ModelVersionPolicy::All.validate().is_ok());
        assert!(ModelVersionPolicy::Specific(vec![2, 4]).validate().is_ok());

        let available = vec![1u64, 2, 3, 5];
        assert_eq!(
            ModelVersionPolicy::Latest { num_versions: 1 }
                .select_versions(available.clone(), |&v| Some(v)),
            vec![5]
        );
        assert_eq!(
            ModelVersionPolicy::Latest { num_versions: 2 }
                .select_versions(available.clone(), |&v| Some(v)),
            vec![3, 5]
        );
        // latest:<N> larger than available returns all available without error.
        assert_eq!(
            ModelVersionPolicy::Latest { num_versions: 10 }
                .select_versions(available.clone(), |&v| Some(v)),
            vec![1, 2, 3, 5]
        );
        assert_eq!(
            ModelVersionPolicy::All.select_versions(available.clone(), |&v| Some(v)),
            vec![1, 2, 3, 5]
        );
        assert_eq!(
            ModelVersionPolicy::Specific(vec![2, 5, 99])
                .select_versions(available.clone(), |&v| Some(v)),
            vec![2, 5]
        );
        assert!(
            ModelVersionPolicy::Specific(vec![99])
                .select_versions(available, |&v| Some(v))
                .is_empty()
        );
    }

    #[test]
    fn test_reconcile_repository_unloads_superseded_versions_under_latest_policy() {
        struct PolicyMockLoader {
            policy: ModelVersionPolicy,
            on_disk: Mutex<HashMap<String, Vec<(String, f32)>>>,
            load_calls: AtomicUsize,
        }

        impl PolicyMockLoader {
            fn new(policy: ModelVersionPolicy) -> Self {
                Self {
                    policy,
                    on_disk: Mutex::new(HashMap::new()),
                    load_calls: AtomicUsize::new(0),
                }
            }

            fn set_versions(&self, name: &str, mut versions: Vec<(String, f32)>) {
                versions.sort_by(|(a, _), (b, _)| cmp_version_str(a, b));
                self.on_disk
                    .lock()
                    .expect("lock on_disk")
                    .insert(name.to_string(), versions);
            }
        }

        impl ModelLoader for PolicyMockLoader {
            fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
                let guard = self.on_disk.lock().expect("lock on_disk");
                let mut out = Vec::new();
                for (name, versions) in guard.iter() {
                    for (ver, _) in versions {
                        out.push((name.clone(), ver.clone()));
                    }
                }
                Ok(out)
            }

            fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
                self.load_calls.fetch_add(1, AtomicOrdering::SeqCst);
                let guard = self.on_disk.lock().expect("lock on_disk");
                let Some(versions) = guard.get(model_name) else {
                    return Err(ServingError::not_found(format!(
                        "model `{model_name}` not found"
                    )));
                };
                let selected = self
                    .policy
                    .select_versions(versions.clone(), |(ver, _)| ver.parse::<u64>().ok());
                if selected.is_empty() {
                    return Err(ServingError::invalid_arg(format!(
                        "no matching versions for `{model_name}`"
                    )));
                }
                Ok(selected
                    .into_iter()
                    .map(|(ver, tag)| LoadedModelVersion {
                        version: ver.clone(),
                        backend: Arc::new(DummyBackend::new(model_name, &ver, tag)),
                    })
                    .collect())
            }

            fn discover_model_fingerprints(
                &self,
            ) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
                let guard = self.on_disk.lock().expect("lock on_disk");
                let mut out = BTreeMap::new();
                for (name, versions) in guard.iter() {
                    let selected = self
                        .policy
                        .select_versions(versions.clone(), |(ver, _)| ver.parse::<u64>().ok());
                    let fps = selected
                        .into_iter()
                        .map(|(ver, tag)| {
                            let artifact_name = format!("lib{name}.so");
                            let artifact_len = Some(tag.to_bits().into());
                            VersionFingerprint {
                                version: ver,
                                artifact_name: artifact_name.clone(),
                                artifact_len,
                                artifact_modified: None,
                                sidecar_len: Some(64),
                                sidecar_modified: None,
                                artifacts: vec![ArtifactFingerprint {
                                    artifact_name,
                                    artifact_len,
                                    artifact_modified: None,
                                    sidecar_len: Some(64),
                                    sidecar_modified: None,
                                }],
                            }
                        })
                        .collect();
                    out.insert(name.clone(), ModelFingerprint { versions: fps });
                }
                Ok(out)
            }
        }

        let loader = Arc::new(PolicyMockLoader::new(ModelVersionPolicy::default()));
        loader.set_versions("alpha", vec![("1".to_string(), 1.0)]);

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );

        let r1 = registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert!(registry.resolve("alpha", Some("1")).is_some());

        // Adding v2 while v1 stays on disk swaps to v2 and drops v1 from the registry.
        loader.set_versions(
            "alpha",
            vec![("1".to_string(), 1.0), ("2".to_string(), 2.0)],
        );
        let r2 = registry.reconcile_repository().expect("r2");
        assert_eq!(r2.loaded, vec!["alpha"]);
        assert!(registry.resolve("alpha", Some("1")).is_none());
        let (ver, backend) = registry.resolve("alpha", None).expect("v2 loaded");
        assert_eq!(ver, "2");
        assert_eq!(backend.infer(&[]).expect("infer")[0], 2.0f32.to_le_bytes());

        // Modifying unselected v1 on disk leaves fingerprint unchanged and skips reload.
        loader.set_versions(
            "alpha",
            vec![("1".to_string(), 99.0), ("2".to_string(), 2.0)],
        );
        let calls_before = loader.load_calls.load(AtomicOrdering::SeqCst);
        let r3 = registry.reconcile_repository().expect("r3");
        assert_eq!(r3.unchanged, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), calls_before);

        // repository_index(false) lists v1 as UNAVAILABLE and v2 as READY.
        let index = registry.repository_index(false).expect("index");
        assert_eq!(index.len(), 2);
        assert_eq!(index[0].version.as_deref(), Some("1"));
        assert_eq!(index[0].state, MODEL_STATE_UNAVAILABLE);
        assert_eq!(index[1].version.as_deref(), Some("2"));
        assert_eq!(index[1].state, MODEL_STATE_READY);

        // Under specific policy, if the selected version disappears while other versions remain,
        // load_model fails and reconcile_repository preserves the previously loaded version map.
        let specific_loader =
            Arc::new(PolicyMockLoader::new(ModelVersionPolicy::Specific(vec![2])));
        specific_loader.set_versions("beta", vec![("1".to_string(), 1.0), ("2".to_string(), 2.0)]);
        let specific_registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&specific_loader) as Arc<dyn ModelLoader>,
        );
        let s1 = specific_registry.reconcile_repository().expect("s1");
        assert_eq!(s1.loaded, vec!["beta"]);
        assert!(specific_registry.resolve("beta", Some("2")).is_some());
        assert!(specific_registry.resolve("beta", Some("1")).is_none());

        // Remove v2 while v1 stays on disk: specific:2 matches nothing -> failure, v2 preserved.
        specific_loader.set_versions("beta", vec![("1".to_string(), 1.0)]);
        let s2 = specific_registry.reconcile_repository().expect("s2");
        assert_eq!(s2.failed.len(), 1);
        assert_eq!(s2.failed[0].0, "beta");
        assert!(s2.unloaded.is_empty());
        let (ver, backend) = specific_registry
            .resolve("beta", None)
            .expect("v2 preserved");
        assert_eq!(ver, "2");
        assert_eq!(backend.infer(&[]).expect("infer")[0], 2.0f32.to_le_bytes());
    }

    #[test]
    fn test_loaded_versions_ordering_and_legacy_empty_version() {
        let registry = ModelRegistry::new();
        assert_eq!(registry.loaded_versions("missing"), None);

        registry
            .register(
                "canary",
                "10",
                Arc::new(DummyBackend::new("canary", "10", 10.0)),
            )
            .expect("register v10");
        registry
            .register(
                "canary",
                "2",
                Arc::new(DummyBackend::new("canary", "2", 2.0)),
            )
            .expect("register v2");
        registry
            .register(
                "canary",
                "1",
                Arc::new(DummyBackend::new("canary", "1", 1.0)),
            )
            .expect("register v1");
        assert_eq!(
            registry.loaded_versions("canary"),
            Some(vec!["1".to_string(), "2".to_string(), "10".to_string()])
        );

        let empty_ver_backend = Arc::new(DummyBackend::new("legacy_unversioned", "", 1.0));
        let mut empty_meta = empty_ver_backend.metadata().clone();
        empty_meta.versions.clear();
        struct EmptyVersionBackend(ModelMetadataResponse);
        impl InferenceBackend for EmptyVersionBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                &self.0
            }
            fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
                Ok(Vec::new())
            }
        }
        let legacy = ModelRegistry::from_single_backend(Arc::new(EmptyVersionBackend(empty_meta)));
        assert_eq!(
            legacy.loaded_versions("legacy_unversioned"),
            Some(vec![String::new()])
        );
        assert_eq!(
            legacy.loaded_summary(),
            vec![("legacy_unversioned".to_string(), vec![String::new()])]
        );
    }

    type PartialVersionSpec = (
        ModelFingerprint,
        Result<(Vec<(String, f32)>, BTreeMap<String, String>), String>,
    );

    struct PartialMockLoader {
        models: Mutex<HashMap<String, PartialVersionSpec>>,
        load_calls: AtomicUsize,
    }

    impl PartialMockLoader {
        fn new() -> Self {
            Self {
                models: Mutex::new(HashMap::new()),
                load_calls: AtomicUsize::new(0),
            }
        }

        fn version_fp(version: &str, artifact_name: &str, len: Option<u64>) -> VersionFingerprint {
            let artifacts = if artifact_name.is_empty() {
                Vec::new()
            } else {
                vec![ArtifactFingerprint {
                    artifact_name: artifact_name.to_string(),
                    artifact_len: len,
                    artifact_modified: None,
                    sidecar_len: Some(64),
                    sidecar_modified: None,
                }]
            };
            VersionFingerprint {
                version: version.to_string(),
                artifact_name: artifact_name.to_string(),
                artifact_len: len,
                artifact_modified: None,
                sidecar_len: if artifact_name.is_empty() {
                    None
                } else {
                    Some(64)
                },
                sidecar_modified: None,
                artifacts,
            }
        }

        fn set_partial(
            &self,
            name: &str,
            fp: ModelFingerprint,
            loaded: Vec<(String, f32)>,
            failed: Vec<(&str, &str)>,
        ) {
            let failed_map = failed
                .into_iter()
                .map(|(ver, msg)| (ver.to_string(), msg.to_string()))
                .collect();
            self.models
                .lock()
                .expect("lock models")
                .insert(name.to_string(), (fp, Ok((loaded, failed_map))));
        }
    }

    impl ModelLoader for PartialMockLoader {
        fn list_repository_models(&self) -> ServingResult<Vec<(String, String)>> {
            let guard = self.models.lock().expect("lock models");
            let mut out = Vec::new();
            for (name, (fp, _)) in guard.iter() {
                for v in &fp.versions {
                    out.push((name.clone(), v.version.clone()));
                }
            }
            Ok(out)
        }

        fn load_model(&self, model_name: &str) -> ServingResult<Vec<LoadedModelVersion>> {
            let outcome = self.load_model_versions(model_name)?;
            if !outcome.failed_versions.is_empty() {
                return Err(ServingError::invalid_arg(format_failed_versions_summary(
                    &outcome.failed_versions,
                )));
            }
            Ok(outcome.loaded)
        }

        fn load_model_versions(&self, model_name: &str) -> ServingResult<ModelLoadOutcome> {
            self.load_calls.fetch_add(1, AtomicOrdering::SeqCst);
            let guard = self.models.lock().expect("lock models");
            match guard.get(model_name) {
                Some((_, Ok((loaded, failed_versions)))) => Ok(ModelLoadOutcome {
                    loaded: loaded
                        .iter()
                        .map(|(ver, tag)| LoadedModelVersion {
                            version: ver.clone(),
                            backend: Arc::new(DummyBackend::new(model_name, ver, *tag)),
                        })
                        .collect(),
                    failed_versions: failed_versions.clone(),
                }),
                Some((_, Err(msg))) => Err(ServingError::invalid_arg(msg.clone())),
                None => Err(ServingError::not_found(format!(
                    "model `{model_name}` not found"
                ))),
            }
        }

        fn discover_model_fingerprints(&self) -> ServingResult<BTreeMap<String, ModelFingerprint>> {
            let guard = self.models.lock().expect("lock models");
            Ok(guard
                .iter()
                .map(|(name, (fp, _))| (name.clone(), fp.clone()))
                .collect())
        }
    }

    #[test]
    fn test_partial_version_isolation_failed_fingerprint_caching_and_rollback() {
        let loader = Arc::new(PartialMockLoader::new());
        let fp_v1 = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(100))],
        };
        loader.set_partial("alpha", fp_v1.clone(), vec![("1".to_string(), 1.0)], vec![]);

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );

        // 1. Initial reconcile loads healthy v1.
        let r1 = registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert!(r1.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // 2. Stage broken v2 alongside healthy v1.
        let fp_v1_broken_v2 = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "", None),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_broken_v2.clone(),
            vec![("1".to_string(), 1.0)],
            vec![("2", "missing_artifact: alpha/2 has no .so")],
        );

        let r2 = registry.reconcile_repository().expect("r2");
        assert_eq!(r2.loaded, vec!["alpha"]);
        assert_eq!(r2.failed.len(), 1);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);

        let (ver, backend) = registry.resolve("alpha", None).expect("v1 stays ready");
        assert_eq!(ver, "1");
        assert_eq!(backend.infer(&[]).expect("infer")[0], 1.0f32.to_le_bytes());

        let idx = registry.repository_index(false).expect("index");
        assert_eq!(idx.len(), 2);
        assert_eq!(idx[0].version.as_deref(), Some("1"));
        assert_eq!(idx[0].state, MODEL_STATE_READY);
        assert_eq!(idx[0].reason, None);
        assert_eq!(idx[1].version.as_deref(), Some("2"));
        assert_eq!(idx[1].state, MODEL_STATE_UNAVAILABLE);
        assert_eq!(
            idx[1].reason.as_deref(),
            Some("missing_artifact: alpha/2 has no .so")
        );

        // 3. Repeated unchanged poll ticks skip reloading and emit no failures.
        for _ in 0..2 {
            let r_skip = registry.reconcile_repository().expect("skip broken");
            assert!(r_skip.loaded.is_empty());
            assert!(r_skip.failed.is_empty());
            assert_eq!(r_skip.unchanged, vec!["alpha"]);
        }
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);

        // 4. Changing broken v2 on disk triggers a fresh load and updates the reason.
        let fp_v1_bad_sidecar_v2 = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(150)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_bad_sidecar_v2,
            vec![("1".to_string(), 1.0)],
            vec![("2", "missing_sidecar: alpha/2")],
        );
        let r3 = registry.reconcile_repository().expect("r3");
        assert_eq!(r3.failed.len(), 1);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 3);
        let idx2 = registry.repository_index(false).expect("index2");
        assert_eq!(idx2[1].reason.as_deref(), Some("missing_sidecar: alpha/2"));

        // 5. Rolling back by deleting broken v2 matches healthy v1 fingerprint without reloading.
        loader.set_partial("alpha", fp_v1, vec![("1".to_string(), 1.0)], vec![]);
        let r4 = registry.reconcile_repository().expect("rollback");
        assert!(r4.loaded.is_empty());
        assert!(r4.failed.is_empty());
        assert_eq!(r4.unchanged, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 3);

        let idx3 = registry.repository_index(false).expect("index3");
        assert_eq!(idx3.len(), 1);
        assert_eq!(idx3[0].version.as_deref(), Some("1"));
        assert_eq!(idx3[0].state, MODEL_STATE_READY);
        assert_eq!(idx3[0].reason, None);

        // 6. Re-staging broken v2 after rollback triggers a fresh load because failed cache was
        //    cleared during rollback.
        loader.set_partial(
            "alpha",
            fp_v1_broken_v2,
            vec![("1".to_string(), 1.0)],
            vec![("2", "missing_artifact: re-staged")],
        );
        let r5 = registry.reconcile_repository().expect("restage");
        assert_eq!(r5.failed.len(), 1);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 4);
    }

    #[test]
    fn test_explicit_load_with_broken_version_preserves_healthy_and_records_reason() {
        let loader = Arc::new(PartialMockLoader::new());
        let fp_v1 = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(100))],
        };
        loader.set_partial("alpha", fp_v1, vec![("1".to_string(), 1.0)], vec![]);

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        registry.load_model("alpha").expect("initial load");

        // Stage broken v2 alongside healthy v1 and trigger explicit reload.
        let fp_v1_v2 = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(120)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_v2,
            vec![("1".to_string(), 1.0)],
            vec![("2", "integrity_mismatch on v2")],
        );
        let err = registry
            .load_model("alpha")
            .expect_err("partial reload must return error");
        assert!(err.message().contains("integrity_mismatch on v2"));

        // Healthy v1 must remain serving and v2 must expose its reason on /v2/repository/index.
        let (ver, backend) = registry.resolve("alpha", None).expect("v1 still loaded");
        assert_eq!(ver, "1");
        assert_eq!(backend.infer(&[]).expect("infer")[0], 1.0f32.to_le_bytes());

        let idx = registry.repository_index(false).expect("index");
        assert_eq!(idx.len(), 2);
        assert_eq!(idx[0].state, MODEL_STATE_READY);
        assert_eq!(idx[0].reason, None);
        assert_eq!(idx[1].version.as_deref(), Some("2"));
        assert_eq!(idx[1].state, MODEL_STATE_UNAVAILABLE);
        assert_eq!(idx[1].reason.as_deref(), Some("integrity_mismatch on v2"));

        // Reload yielding zero valid versions must preserve previously loaded v1.
        let fp_all_broken = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(999))],
        };
        loader.set_partial(
            "alpha",
            fp_all_broken,
            vec![],
            vec![("1", "corrupt_so on v1")],
        );
        let err2 = registry
            .load_model("alpha")
            .expect_err("zero-valid reload must fail");
        assert!(err2.message().contains("corrupt_so on v1"));
        let (ver_after, backend_after) = registry.resolve("alpha", None).expect("v1 preserved");
        assert_eq!(ver_after, "1");
        assert_eq!(
            backend_after.infer(&[]).expect("infer")[0],
            1.0f32.to_le_bytes()
        );
    }

    #[test]
    fn test_default_load_model_fallback_records_reason_and_caches_failed_fingerprint() {
        let loader = Arc::new(PollMockLoader::new());
        loader.set_ok("alpha", 100, vec![("1".to_string(), 1.0)]);

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        let r1 = registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // Stage broken v2 under a loader that only implements `load_model` (default fallback).
        let fp_v1_v2 = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(200)),
            ],
        };
        loader.models.lock().expect("lock models").insert(
            "alpha".to_string(),
            (fp_v1_v2, Err("corrupt_v2_fallback".to_string())),
        );

        let r2 = registry.reconcile_repository().expect("r2");
        assert_eq!(r2.failed.len(), 1);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);

        let idx = registry.repository_index(false).expect("index");
        assert_eq!(idx.len(), 2);
        assert_eq!(idx[0].version.as_deref(), Some("1"));
        assert_eq!(idx[0].state, MODEL_STATE_READY);
        let v1_reason = idx[0]
            .reason
            .as_deref()
            .expect("preserved READY v1 must surface model-level reload failure");
        assert!(v1_reason.contains("reload failed"));
        assert!(v1_reason.contains("corrupt_v2_fallback"));
        assert_eq!(idx[1].version.as_deref(), Some("2"));
        assert_eq!(idx[1].state, MODEL_STATE_UNAVAILABLE);
        assert_eq!(idx[1].reason.as_deref(), Some("corrupt_v2_fallback"));

        // Unchanged broken disk state must not call `load_model` again.
        let r3 = registry.reconcile_repository().expect("r3");
        assert_eq!(r3.unchanged, vec!["alpha"]);
        assert!(r3.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);
    }

    #[test]
    fn test_partial_reload_preserves_healthy_failed_version_and_unloads_removed_in_poll() {
        let loader = Arc::new(PartialMockLoader::new());
        let fp_v1_v2_v3 = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(200)),
                PartialMockLoader::version_fp("3", "libalpha.so", Some(300)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_v2_v3,
            vec![
                ("1".to_string(), 1.0),
                ("2".to_string(), 2.0),
                ("3".to_string(), 3.0),
            ],
            vec![],
        );

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        let r1 = registry.reconcile_repository().expect("r1");
        assert_eq!(r1.loaded, vec!["alpha"]);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 1);

        // Update v1, break v2, and remove v3 from disk.
        let fp_v1_new_v2_broken = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(150)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(250)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_new_v2_broken,
            vec![("1".to_string(), 1.5)],
            vec![("2", "corrupt_so on v2")],
        );
        let r2 = registry.reconcile_repository().expect("r2");
        assert_eq!(r2.loaded, vec!["alpha"]);
        assert_eq!(r2.failed.len(), 1);
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);

        // Healthy v2 must be preserved (no 404 or silent downgrade to v1), v1 updated, v3 unloaded.
        let (default_ver, default_backend) = registry.resolve("alpha", None).expect("default v2");
        assert_eq!(default_ver, "2");
        assert_eq!(
            default_backend.infer(&[]).expect("infer")[0],
            2.0f32.to_le_bytes()
        );
        let (v2_ver, v2_backend) = registry.resolve("alpha", Some("2")).expect("explicit v2");
        assert_eq!(v2_ver, "2");
        assert_eq!(
            v2_backend.infer(&[]).expect("infer")[0],
            2.0f32.to_le_bytes()
        );
        let (v1_ver, v1_backend) = registry.resolve("alpha", Some("1")).expect("updated v1");
        assert_eq!(v1_ver, "1");
        assert_eq!(
            v1_backend.infer(&[]).expect("infer")[0],
            1.5f32.to_le_bytes()
        );
        assert!(registry.resolve("alpha", Some("3")).is_none());

        // Both repository_index(false) and repository_index(true) must surface the reload failure
        // on preserved READY v2 while leaving healthy v1 with reason: None.
        for ready_only in [false, true] {
            let idx = registry.repository_index(ready_only).expect("index");
            assert_eq!(idx.len(), 2);
            assert_eq!(idx[0].version.as_deref(), Some("1"));
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            assert_eq!(idx[0].reason, None);
            assert_eq!(idx[1].version.as_deref(), Some("2"));
            assert_eq!(idx[1].state, MODEL_STATE_READY);
            let v2_reason = idx[1]
                .reason
                .as_deref()
                .expect("preserved READY v2 must include reload failure reason");
            assert!(v2_reason.contains("reload failed"));
            assert!(v2_reason.contains("preserving active version"));
            assert!(v2_reason.contains("corrupt_so on v2"));
        }

        // Repeated unchanged broken tick skips reload while continuing to surface v2's reason.
        let r3 = registry.reconcile_repository().expect("r3");
        assert_eq!(r3.unchanged, vec!["alpha"]);
        assert!(r3.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);
        let idx_cached = registry.repository_index(true).expect("cached index");
        assert!(
            idx_cached[1]
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("corrupt_so on v2"))
        );

        // Rolling v2 back to its prior healthy fingerprint matches `loaded_fp` without reloading
        // and clears the reload failure reason.
        let fp_v1_new_v2_orig = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(150)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(200)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_v1_new_v2_orig,
            vec![("1".to_string(), 1.5), ("2".to_string(), 2.0)],
            vec![],
        );
        let r4 = registry.reconcile_repository().expect("r4 rollback");
        assert_eq!(r4.unchanged, vec!["alpha"]);
        assert!(r4.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 2);
        for ready_only in [false, true] {
            let idx_rolled_back = registry
                .repository_index(ready_only)
                .expect("rollback index");
            assert_eq!(idx_rolled_back.len(), 2);
            assert!(idx_rolled_back.iter().all(|e| e.reason.is_none()));
        }

        // Genuinely removing v2 from disk unloads v2 and falls back to v1.
        let fp_v1_only = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(150))],
        };
        loader.set_partial("alpha", fp_v1_only, vec![("1".to_string(), 1.5)], vec![]);
        let r5 = registry.reconcile_repository().expect("r5 remove v2");
        assert_eq!(r5.loaded, vec!["alpha"]);
        assert!(r5.failed.is_empty());
        assert_eq!(loader.load_calls.load(AtomicOrdering::SeqCst), 3);
        assert!(registry.resolve("alpha", Some("2")).is_none());
        let (final_ver, _) = registry.resolve("alpha", None).expect("v1 now latest");
        assert_eq!(final_ver, "1");
    }

    #[test]
    fn test_explicit_partial_reload_preserves_healthy_failed_version_and_unloads_removed() {
        let loader = Arc::new(PartialMockLoader::new());
        let fp_init = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(100)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(200)),
                PartialMockLoader::version_fp("3", "libalpha.so", Some(300)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_init,
            vec![
                ("1".to_string(), 1.0),
                ("2".to_string(), 2.0),
                ("3".to_string(), 3.0),
            ],
            vec![],
        );

        let registry = ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
        );
        registry.load_model("alpha").expect("initial load");

        // Update v1, fail v2, and remove v3.
        let fp_partial = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(150)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(250)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_partial,
            vec![("1".to_string(), 1.5)],
            vec![("2", "invalid_sidecar on v2")],
        );
        let err = registry
            .load_model("alpha")
            .expect_err("partial reload must return error");
        assert!(err.message().contains("invalid_sidecar on v2"));

        // Healthy v2 is preserved, v1 is updated, and genuinely removed v3 is unloaded.
        let (default_ver, default_backend) = registry.resolve("alpha", None).expect("default v2");
        assert_eq!(default_ver, "2");
        assert_eq!(
            default_backend.infer(&[]).expect("infer")[0],
            2.0f32.to_le_bytes()
        );
        let (v1_ver, v1_backend) = registry.resolve("alpha", Some("1")).expect("updated v1");
        assert_eq!(v1_ver, "1");
        assert_eq!(
            v1_backend.infer(&[]).expect("infer")[0],
            1.5f32.to_le_bytes()
        );
        assert!(registry.resolve("alpha", Some("3")).is_none());

        // Both repository_index(false) and repository_index(true) surface v2's failure reason
        // while keeping unaffected v1 at reason: None.
        for ready_only in [false, true] {
            let idx = registry.repository_index(ready_only).expect("index");
            assert_eq!(idx.len(), 2);
            assert_eq!(idx[0].version.as_deref(), Some("1"));
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            assert_eq!(idx[0].reason, None);
            assert_eq!(idx[1].version.as_deref(), Some("2"));
            assert_eq!(idx[1].state, MODEL_STATE_READY);
            let v2_reason = idx[1]
                .reason
                .as_deref()
                .expect("preserved READY v2 must surface reload failure reason");
            assert!(v2_reason.contains("reload failed"));
            assert!(v2_reason.contains("preserving active version"));
            assert!(v2_reason.contains("invalid_sidecar on v2"));
        }

        // Subsequent healthy explicit reload clears the reason on v2.
        let fp_fixed = ModelFingerprint {
            versions: vec![
                PartialMockLoader::version_fp("1", "libalpha.so", Some(150)),
                PartialMockLoader::version_fp("2", "libalpha.so", Some(260)),
            ],
        };
        loader.set_partial(
            "alpha",
            fp_fixed,
            vec![("1".to_string(), 1.5), ("2".to_string(), 2.5)],
            vec![],
        );
        registry.load_model("alpha").expect("healthy reload");
        for ready_only in [false, true] {
            let idx = registry.repository_index(ready_only).expect("fixed index");
            assert_eq!(idx.len(), 2);
            assert!(idx.iter().all(|e| e.reason.is_none()));
        }
    }

    #[test]
    fn test_zero_valid_and_model_level_reload_failures_surface_reason_on_ready_entries() {
        // 1. Poll mode: zero-valid reload failure on an active version surfaces reason in both
        //    repository_index(false) and repository_index(true), then clears on healthy reload.
        let poll_loader = Arc::new(PartialMockLoader::new());
        let fp_v1 = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(100))],
        };
        poll_loader.set_partial("alpha", fp_v1, vec![("1".to_string(), 1.0)], vec![]);

        let poll_registry = ModelRegistry::with_repository(
            ModelControlMode::Poll,
            Arc::clone(&poll_loader) as Arc<dyn ModelLoader>,
        );
        poll_registry.reconcile_repository().expect("initial poll");

        let fp_v1_broken = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(200))],
        };
        poll_loader.set_partial(
            "alpha",
            fp_v1_broken,
            vec![],
            vec![("1", "corrupt_so on poll v1")],
        );
        let r_fail = poll_registry.reconcile_repository().expect("failed poll");
        assert_eq!(r_fail.failed.len(), 1);

        for ready_only in [false, true] {
            let idx = poll_registry
                .repository_index(ready_only)
                .expect("poll zero-valid index");
            assert_eq!(idx.len(), 1);
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            let reason = idx[0]
                .reason
                .as_deref()
                .expect("preserved READY v1 must include zero-valid failure reason");
            assert!(reason.contains("reload failed"));
            assert!(reason.contains("preserving active version"));
            assert!(reason.contains("corrupt_so on poll v1"));
        }

        let fp_v1_fixed = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libalpha.so", Some(300))],
        };
        poll_loader.set_partial("alpha", fp_v1_fixed, vec![("1".to_string(), 3.0)], vec![]);
        let r_ok = poll_registry.reconcile_repository().expect("recovery poll");
        assert_eq!(r_ok.loaded, vec!["alpha"]);
        for ready_only in [false, true] {
            let idx = poll_registry
                .repository_index(ready_only)
                .expect("recovered poll index");
            assert_eq!(idx.len(), 1);
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            assert_eq!(idx[0].reason, None);
        }

        // 2. Explicit mode: zero-valid reload failure and model-level load error both attach
        //    reason to preserved READY entries and clear on subsequent healthy load.
        let exp_loader = Arc::new(PartialMockLoader::new());
        let fp_exp_init = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libbeta.so", Some(100))],
        };
        exp_loader.set_partial("beta", fp_exp_init, vec![("1".to_string(), 1.0)], vec![]);

        let exp_registry = ModelRegistry::with_repository(
            ModelControlMode::Explicit,
            Arc::clone(&exp_loader) as Arc<dyn ModelLoader>,
        );
        exp_registry.load_model("beta").expect("initial load beta");

        let fp_exp_zero = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libbeta.so", Some(200))],
        };
        exp_loader.set_partial(
            "beta",
            fp_exp_zero,
            vec![],
            vec![("1", "corrupt_so on explicit v1")],
        );
        let err_zero = exp_registry
            .load_model("beta")
            .expect_err("zero-valid explicit reload must fail");
        assert!(err_zero.message().contains("corrupt_so on explicit v1"));
        for ready_only in [false, true] {
            let idx = exp_registry
                .repository_index(ready_only)
                .expect("explicit zero-valid index");
            assert_eq!(idx.len(), 1);
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            let reason = idx[0]
                .reason
                .as_deref()
                .expect("preserved READY v1 must include zero-valid failure reason");
            assert!(reason.contains("reload failed"));
            assert!(reason.contains("corrupt_so on explicit v1"));
        }

        // Model-level error (no valid versions discovered) attaches model_reasons to READY v1.
        let fp_exp_empty = ModelFingerprint { versions: vec![] };
        exp_loader.set_partial("beta", fp_exp_empty, vec![], vec![]);
        let err_model = exp_registry
            .load_model("beta")
            .expect_err("empty explicit reload must fail");
        assert!(err_model.message().contains("no valid model versions"));
        for ready_only in [false, true] {
            let idx = exp_registry
                .repository_index(ready_only)
                .expect("explicit model-level index");
            assert_eq!(idx.len(), 1);
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            let reason = idx[0]
                .reason
                .as_deref()
                .expect("preserved READY v1 must include model-level failure reason");
            assert!(reason.contains("reload failed"));
            assert!(reason.contains("no valid model versions"));
        }

        // Subsequent healthy explicit reload clears reason to None.
        let fp_exp_fixed = ModelFingerprint {
            versions: vec![PartialMockLoader::version_fp("1", "libbeta.so", Some(300))],
        };
        exp_loader.set_partial("beta", fp_exp_fixed, vec![("1".to_string(), 2.0)], vec![]);
        exp_registry.load_model("beta").expect("healthy reload");
        for ready_only in [false, true] {
            let idx = exp_registry
                .repository_index(ready_only)
                .expect("recovered explicit index");
            assert_eq!(idx.len(), 1);
            assert_eq!(idx[0].state, MODEL_STATE_READY);
            assert_eq!(idx[0].reason, None);
        }
    }
}
