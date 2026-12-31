//! Thread-safe multi-model registry and dynamic KServe v2 repository lifecycle management.

use crate::http_server::InferenceBackend;
use crate::protocol::{
    MODEL_STATE_READY, MODEL_STATE_UNAVAILABLE, ModelMetadataResponse, RepositoryIndexEntry,
};
use crate::{ServingError, ServingResult};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

/// Controls whether runtime model load/unload endpoints are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelControlMode {
    /// Load models at startup and reject runtime `/load` and `/unload` requests.
    #[default]
    None,
    /// Enable runtime `POST /v2/repository/models/<model>/load` and `/unload` endpoints.
    Explicit,
}

impl ModelControlMode {
    /// Returns the canonical lowercase CLI name for this control mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Explicit => "explicit",
        }
    }
}

/// A single loaded model version returned by a [`ModelLoader`].
pub struct LoadedModelVersion {
    /// Positive-integer version string (e.g. `"1"`, `"2"`).
    pub version: String,
    /// Compiled inference backend for this version.
    pub backend: Arc<dyn InferenceBackend>,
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

/// Thread-safe registry mapping `(model_name, version)` pairs to compiled [`InferenceBackend`]
/// instances, with striped per-model serialization for dynamic load/unload operations.
pub struct ModelRegistry {
    models: RwLock<ModelMap>,
    model_locks: Vec<Mutex<()>>,
    model_reasons: RwLock<HashMap<String, String>>,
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
            model_reasons: RwLock::new(HashMap::new()),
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
            model_reasons: RwLock::new(HashMap::new()),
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
            .insert(version, backend);
        drop(guard);
        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.remove(&model_name);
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
        let mut entries = Vec::new();
        let mut loaded_pairs: HashSet<(String, String)> = HashSet::new();
        let mut loaded_models: HashSet<String> = HashSet::new();

        {
            let guard = self
                .models
                .read()
                .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
            for (name, versions) in guard.iter() {
                for version in versions.keys() {
                    loaded_pairs.insert((name.clone(), version.clone()));
                    loaded_models.insert(name.clone());
                    entries.push(RepositoryIndexEntry {
                        name: name.clone(),
                        version: Some(version.clone()),
                        state: MODEL_STATE_READY.to_string(),
                        reason: None,
                    });
                }
            }
        }

        if !ready_only {
            let reasons = self
                .model_reasons
                .read()
                .map_err(|_| ServingError::invalid_state("model reasons lock poisoned"))?
                .clone();

            let mut seen_unavailable_models: HashSet<String> = HashSet::new();
            if let Some(ref loader) = self.loader {
                let discovered = loader.list_repository_models()?;
                for (name, version) in discovered {
                    if !loaded_pairs.contains(&(name.clone(), version.clone())) {
                        seen_unavailable_models.insert(name.clone());
                        entries.push(RepositoryIndexEntry {
                            name: name.clone(),
                            version: Some(version),
                            state: MODEL_STATE_UNAVAILABLE.to_string(),
                            reason: reasons.get(&name).cloned(),
                        });
                    }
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

        let already_loaded = self
            .models
            .read()
            .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?
            .contains_key(model_name);

        let loaded = match loader.load_model(model_name) {
            Ok(versions) if !versions.is_empty() => versions,
            Ok(_) => {
                let msg = format!("no valid model versions found for `{model_name}`");
                if !already_loaded {
                    self.record_unavailable(model_name, &msg);
                }
                return Err(ServingError::invalid_arg(msg));
            }
            Err(err) => {
                if !already_loaded && !matches!(err, ServingError::NotFound(_)) {
                    self.record_unavailable(model_name, err.message());
                }
                return Err(err);
            }
        };

        let mut version_map = BTreeMap::new();
        for item in loaded {
            version_map.insert(item.version, item.backend);
        }

        let mut guard = self
            .models
            .write()
            .map_err(|_| ServingError::invalid_state("model registry lock poisoned"))?;
        guard.insert(model_name.to_string(), version_map);
        drop(guard);

        if let Ok(mut reasons) = self.model_reasons.write() {
            reasons.remove(model_name);
        }
        Ok(())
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

        self.record_unavailable(model_name, "unloaded");
        Ok(())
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
}
