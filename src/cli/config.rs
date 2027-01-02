//! Project configuration discovery and loading for the `castforge` CLI.
//!
//! Searches upward from the working directory for `castforge.toml`, `.castforge.toml`, or
//! `pyproject.toml` (when a `[tool.castforge]` table is present), resolves relative paths against
//! the config file's directory, and preserves backward compatibility with legacy `opt` pipeline
//! TOML files (`[settings]` / `[[pipeline]]`).

use crate::codegen::{
    CACHE_DIR_ENV, WGPU_DEVICE_ENV, is_cache_disabled_by_env, read_regular_file_bounded,
};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Candidate configuration filenames checked in priority order within each directory.
pub const PROJECT_CONFIG_FILENAMES: [&str; 3] =
    ["castforge.toml", ".castforge.toml", "pyproject.toml"];

/// Maximum allowed configuration file size in bytes (`1 MiB`).
pub const MAX_PROJECT_CONFIG_BYTES: u64 = 1024 * 1024;

/// Top-level `castforge` project configuration schema.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    /// Default pass pipeline string (e.g. `"O2"` or `"fold-views | cse | dce"`).
    pub passes: Option<String>,
    /// Default `.safetensors` weights file path (resolved relative to config file directory).
    pub weights: Option<PathBuf>,
    /// Default codegen or execution target (e.g. `"rust"`, `"c"`, `"wgsl"`, `"lib"`).
    pub target: Option<String>,
    /// Default hardware architecture profile (e.g. `"x86_64-avx2"`, `"h100"`).
    pub arch: Option<String>,
    /// Default persistent disk cache directory (resolved relative to config file directory).
    pub cache_dir: Option<PathBuf>,
    /// Default intra-op worker thread count (`>= 1`).
    pub threads: Option<usize>,
    /// Default `wgpu` device selector URI (e.g. `"auto"`, `"vulkan://0"`, `"cpu://0"`).
    pub device: Option<String>,
    /// Default numerical verification tolerance.
    pub tolerance: Option<f32>,
    /// Default `--verify-shapes` toggle.
    pub verify_shapes: Option<bool>,
    /// Per-subcommand overrides for `castforge opt`.
    #[serde(default)]
    pub opt: OptProjectConfig,
    /// Per-subcommand overrides for `castforge run`.
    #[serde(default)]
    pub run: RunProjectConfig,
    /// Per-subcommand overrides for `castforge codegen`.
    #[serde(default)]
    pub codegen: CodegenProjectConfig,
    /// Per-subcommand overrides for `castforge bench`.
    #[serde(default)]
    pub bench: BenchProjectConfig,
    /// Per-subcommand overrides for `castforge profile`.
    #[serde(default)]
    pub profile: ProfileProjectConfig,
    /// Per-subcommand overrides for `castforge autotune`.
    #[serde(default)]
    pub autotune: AutotuneProjectConfig,
    /// Per-subcommand overrides for `castforge viz`.
    #[serde(default)]
    pub viz: VizProjectConfig,
    /// Per-subcommand overrides for `castforge parse`.
    #[serde(default)]
    pub parse: ParseProjectConfig,
    /// Per-subcommand overrides for `castforge inspect`.
    #[serde(default)]
    pub inspect: InspectProjectConfig,
    /// Per-subcommand overrides for `castforge import`.
    #[serde(default)]
    pub import: ImportProjectConfig,
    /// Per-subcommand overrides for `castforge export`.
    #[serde(default)]
    pub export: ExportProjectConfig,
    /// Per-subcommand overrides for `castforge diff`.
    #[serde(default)]
    pub diff: DiffProjectConfig,
    /// Per-subcommand overrides for `castforge link`.
    #[serde(default)]
    pub link: LinkProjectConfig,
    /// Per-subcommand overrides for `castforge chain`.
    #[serde(default)]
    pub chain: ChainProjectConfig,
    /// Per-subcommand overrides for `castforge reduce`.
    #[serde(default)]
    pub reduce: ReduceProjectConfig,
    /// Per-subcommand overrides for `castforge serve`.
    #[serde(default)]
    pub serve: ServeProjectConfig,
}

/// Per-subcommand project configuration overrides for `castforge opt`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptProjectConfig {
    /// Default pass pipeline for `opt`.
    pub passes: Option<String>,
    /// Default weights file path for `opt`.
    pub weights: Option<PathBuf>,
    /// Default numerical tolerance for `opt --verify-numerics` / `--bisect`.
    pub tolerance: Option<f32>,
    /// Default `--verify-shapes` toggle for `opt`.
    pub verify_shapes: Option<bool>,
}

/// Per-subcommand project configuration overrides for `castforge run`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunProjectConfig {
    /// Default pass pipeline for `run`.
    pub passes: Option<String>,
    /// Default weights file path for `run`.
    pub weights: Option<PathBuf>,
    /// Default execution target for `run` (e.g. `"wgsl"`).
    pub target: Option<String>,
    /// Default worker thread count for `run --artifact`.
    pub threads: Option<usize>,
    /// Default `wgpu` device selector for `run -t wgsl`.
    pub device: Option<String>,
    /// Default numerical tolerance for `run -p/--passes`.
    pub tolerance: Option<f32>,
}

/// Per-subcommand project configuration overrides for `castforge codegen`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodegenProjectConfig {
    /// Default pass pipeline for `codegen`.
    pub passes: Option<String>,
    /// Default weights file path for `codegen`.
    pub weights: Option<PathBuf>,
    /// Default codegen target (e.g. `"rust"`, `"c"`, `"wgsl"`, `"lib"`).
    pub target: Option<String>,
    /// Default hardware architecture profile for `codegen`.
    pub arch: Option<String>,
    /// Default disk cache directory for `codegen -t lib`.
    pub cache_dir: Option<PathBuf>,
    /// Default intra-op worker thread count for `codegen`.
    pub threads: Option<usize>,
}

/// Per-subcommand project configuration overrides for `castforge bench`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchProjectConfig {
    /// Default pass pipeline for `bench`.
    pub passes: Option<String>,
    /// Default weights file path for `bench`.
    pub weights: Option<PathBuf>,
    /// Default JIT benchmark target (`"rust"`, `"c"`, or `"wgsl"`).
    pub target: Option<String>,
    /// Default hardware architecture profile for `bench`.
    pub arch: Option<String>,
    /// Default disk cache directory for `bench`.
    pub cache_dir: Option<PathBuf>,
    /// Default worker thread count for `bench`.
    pub threads: Option<usize>,
    /// Default `wgpu` device selector for `bench -t wgsl`.
    pub device: Option<String>,
    /// Default numerical verification tolerance for `bench`.
    pub tolerance: Option<f32>,
}

/// Per-subcommand project configuration overrides for `castforge profile`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileProjectConfig {
    /// Default pass pipeline for `profile`.
    pub passes: Option<String>,
    /// Default weights file path for `profile`.
    pub weights: Option<PathBuf>,
    /// Default hardware architecture Roofline preset for `profile`.
    pub arch: Option<String>,
}

/// Per-subcommand project configuration overrides for `castforge autotune`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutotuneProjectConfig {
    /// Default pass pipeline for `autotune`.
    pub passes: Option<String>,
    /// Default weights file path for `autotune`.
    pub weights: Option<PathBuf>,
    /// Default JIT target for `autotune --bench-jit`.
    pub target: Option<String>,
    /// Default hardware architecture Roofline preset for `autotune`.
    pub arch: Option<String>,
    /// Default disk cache directory for `autotune --bench-jit`.
    pub cache_dir: Option<PathBuf>,
    /// Default `wgpu` device selector for `autotune --bench-jit -t wgsl`.
    pub device: Option<String>,
}

/// Per-subcommand project configuration overrides for `castforge viz`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VizProjectConfig {
    /// Default pass pipeline for `viz`.
    pub passes: Option<String>,
    /// Default weights file path for `viz`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge parse`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParseProjectConfig {
    /// Default `--verify-shapes` toggle for `parse`.
    pub verify_shapes: Option<bool>,
}

/// Per-subcommand project configuration overrides for `castforge inspect`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectProjectConfig {
    /// Default pass pipeline for `inspect`.
    pub passes: Option<String>,
    /// Default weights file path for `inspect`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge import`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportProjectConfig {
    /// Default pass pipeline for `import`.
    pub passes: Option<String>,
}

/// Per-subcommand project configuration overrides for `castforge export`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportProjectConfig {
    /// Default pass pipeline for `export`.
    pub passes: Option<String>,
    /// Default weights file path for `export`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge diff`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffProjectConfig {
    /// Default pass pipeline for `diff` when comparing a single input before vs. after passes.
    pub passes: Option<String>,
    /// Default weights file path for `diff`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge link`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkProjectConfig {
    /// Default pass pipeline for `link`.
    pub passes: Option<String>,
    /// Default weights file path for `link`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge chain`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainProjectConfig {
    /// Default weights file path for `chain`.
    pub weights: Option<PathBuf>,
}

/// Per-subcommand project configuration overrides for `castforge reduce`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReduceProjectConfig {
    /// Default weights file path for `reduce`.
    pub weights: Option<PathBuf>,
    /// Default `--verify-shapes` toggle for `reduce`.
    pub verify_shapes: Option<bool>,
}

/// Per-subcommand project configuration overrides for `castforge serve`.
///
/// Supports all 24 non-secret serving options. Inline `api_keys` are intentionally omitted so
/// secrets are supplied via `api_key_file` or `CASTFORGE_API_KEY` rather than committed to
/// `castforge.toml`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeProjectConfig {
    /// Default path to a precompiled `.so` shared library artifact.
    pub model: Option<PathBuf>,
    /// Default path to a multi-model repository directory (`<dir>/<model>/<version>/*.so`).
    pub model_repository: Option<PathBuf>,
    /// Default path to the `.castforge.json` metadata sidecar (single-model mode only).
    pub metadata: Option<PathBuf>,
    /// Default model repository lifecycle control mode (`"none"`, `"explicit"`, or `"poll"`).
    pub model_control_mode: Option<String>,
    /// Default repository polling interval in seconds when `model_control_mode = "poll"` (`>= 1`).
    pub repository_poll_secs: Option<u64>,
    /// Default model version loading policy (`"latest"`, `"latest:<N>"`, `"all"`, or
    /// `"specific:<v1,v2,...>"`).
    pub model_version_policy: Option<String>,
    /// Default `--exit-on-error` toggle for multi-model repository startup.
    pub exit_on_error: Option<bool>,
    /// Default HTTP listener bind host address.
    pub host: Option<String>,
    /// Default HTTP listener TCP port (`0` selects an ephemeral OS port).
    pub port: Option<u16>,
    /// Default HTTP worker thread count (`>= 1`; overrides top-level `threads`).
    pub workers: Option<usize>,
    /// Default maximum accepted HTTP request body size in bytes (`>= 1`).
    pub max_body_bytes: Option<usize>,
    /// Default HTTP/1.1 keep-alive idle timeout in seconds (`0` disables keep-alive).
    pub keep_alive_timeout_secs: Option<u64>,
    /// Default maximum requests served per keep-alive HTTP/1.1 connection (`0` disables
    /// keep-alive).
    pub max_keep_alive_requests: Option<usize>,
    /// Default `Access-Control-Allow-Origin` header value.
    pub cors_allow_origin: Option<String>,
    /// Default path to a newline-delimited file of accepted API keys.
    pub api_key_file: Option<PathBuf>,
    /// Default toggle for Prometheus `/metrics` and KServe v2 model statistics.
    pub metrics: Option<bool>,
    /// Default dedicated TCP port for Prometheus `/metrics` scraping.
    pub metrics_port: Option<u16>,
    /// Default host address for the dedicated Prometheus `/metrics` listener.
    pub metrics_address: Option<String>,
    /// Default maximum combined batch size for opt-in dynamic batching (`>= 1`).
    pub max_batch_size: Option<usize>,
    /// Default maximum delay window in microseconds before dispatching a partial dynamic batch.
    pub max_batch_delay_us: Option<u64>,
    /// Default preferred batch sizes triggering immediate dispatch (`1..=max_batch_size`).
    pub preferred_batch_sizes: Option<Vec<usize>>,
    /// Default toggle for emitting per-request HTTP access logs to stderr.
    pub access_log: Option<bool>,
    /// Default format for HTTP access logs (`"text"` or `"json"`).
    pub log_format: Option<String>,
    /// Default toggle for including health and metrics probes in access logs.
    pub access_log_health: Option<bool>,
}

impl ServeProjectConfig {
    /// Returns `true` when no `[serve]` fields are configured.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Provenance of a loaded [`ProjectConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSource {
    /// Auto-discovered by walking upward from the working directory.
    Discovered,
    /// Explicitly specified by the user via `--config <PATH>`.
    Explicit,
}

/// A parsed [`ProjectConfig`] together with its file path and provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedProjectConfig {
    /// Path to the loaded configuration file.
    pub path: PathBuf,
    /// Whether this config was auto-discovered or explicitly passed via `--config`.
    pub source: ConfigSource,
    /// Parsed configuration with relative `weights` and `cache_dir` paths resolved against
    /// `path`'s parent directory.
    pub config: ProjectConfig,
}

/// Result of resolving configuration for a CLI invocation.
#[derive(Debug, Clone, PartialEq)]
pub enum LoadedConfig {
    /// No configuration file was found, or `--no-config` was specified.
    None,
    /// A project configuration file was discovered or explicitly loaded.
    Project(Box<LoadedProjectConfig>),
    /// A legacy `opt` pipeline TOML file containing `[settings]` or `[[pipeline]]`.
    LegacyPipeline {
        /// Path to the pipeline TOML file as supplied on the CLI.
        path: PathBuf,
        /// Raw TOML file contents for `PassManager::from_toml_str`.
        toml_str: String,
    },
}

impl LoadedConfig {
    /// Returns the loaded [`LoadedProjectConfig`] when [`LoadedConfig::Project`] is active.
    pub fn loaded_project(&self) -> Option<&LoadedProjectConfig> {
        match self {
            Self::Project(loaded) => Some(loaded.as_ref()),
            Self::None | Self::LegacyPipeline { .. } => None,
        }
    }

    /// Returns the loaded [`ProjectConfig`] when [`LoadedConfig::Project`] is active.
    pub fn project(&self) -> Option<&ProjectConfig> {
        self.loaded_project().map(|loaded| &loaded.config)
    }

    /// Returns the [`ConfigSource`] when [`LoadedConfig::Project`] is active.
    pub fn source(&self) -> Option<ConfigSource> {
        self.loaded_project().map(|loaded| loaded.source)
    }
}

impl ProjectConfig {
    /// Returns the first configured `cache_dir` key name (`"cache_dir"`, `"codegen.cache_dir"`,
    /// `"bench.cache_dir"`, or `"autotune.cache_dir"`), if any is set.
    fn configured_cache_dir_key(&self) -> Option<&'static str> {
        if self.cache_dir.is_some() {
            Some("cache_dir")
        } else if self.codegen.cache_dir.is_some() {
            Some("codegen.cache_dir")
        } else if self.bench.cache_dir.is_some() {
            Some("bench.cache_dir")
        } else if self.autotune.cache_dir.is_some() {
            Some("autotune.cache_dir")
        } else {
            None
        }
    }

    /// Resolves all relative `weights`, `cache_dir`, and `serve` paths against `base_dir`.
    fn resolve_relative_paths(&mut self, base_dir: &Path) {
        resolve_opt_path(&mut self.weights, base_dir);
        resolve_opt_path(&mut self.cache_dir, base_dir);

        resolve_opt_path(&mut self.opt.weights, base_dir);
        resolve_opt_path(&mut self.run.weights, base_dir);
        resolve_opt_path(&mut self.codegen.weights, base_dir);
        resolve_opt_path(&mut self.codegen.cache_dir, base_dir);
        resolve_opt_path(&mut self.bench.weights, base_dir);
        resolve_opt_path(&mut self.bench.cache_dir, base_dir);
        resolve_opt_path(&mut self.profile.weights, base_dir);
        resolve_opt_path(&mut self.autotune.weights, base_dir);
        resolve_opt_path(&mut self.autotune.cache_dir, base_dir);
        resolve_opt_path(&mut self.viz.weights, base_dir);
        resolve_opt_path(&mut self.inspect.weights, base_dir);
        resolve_opt_path(&mut self.export.weights, base_dir);
        resolve_opt_path(&mut self.diff.weights, base_dir);
        resolve_opt_path(&mut self.link.weights, base_dir);
        resolve_opt_path(&mut self.chain.weights, base_dir);
        resolve_opt_path(&mut self.reduce.weights, base_dir);
        resolve_opt_path(&mut self.serve.model, base_dir);
        resolve_opt_path(&mut self.serve.model_repository, base_dir);
        resolve_opt_path(&mut self.serve.metadata, base_dir);
        resolve_opt_path(&mut self.serve.api_key_file, base_dir);
    }
}

fn resolve_opt_path(slot: &mut Option<PathBuf>, base_dir: &Path) {
    if let Some(path) = slot.as_mut()
        && path.is_relative()
    {
        *path = base_dir.join(&*path);
    }
}

fn config_base_dir(path: &Path, cwd: &Path) -> PathBuf {
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    resolved
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cwd.to_path_buf())
}

fn is_pyproject_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name == "pyproject.toml")
}

fn parse_project_config_from_str(
    path: &Path,
    content: &str,
    base_dir: &Path,
) -> Result<ProjectConfig> {
    let mut cfg: ProjectConfig = toml::from_str(content)
        .with_context(|| format!("Failed to parse project config `{}`", path.display()))?;
    cfg.resolve_relative_paths(base_dir);
    Ok(cfg)
}

fn parse_pyproject_castforge_table(
    path: &Path,
    content: &str,
    base_dir: &Path,
) -> Result<Option<ProjectConfig>> {
    let root: toml::Table = toml::from_str(content)
        .with_context(|| format!("Failed to parse TOML in `{}`", path.display()))?;
    let Some(tool_val) = root.get("tool") else {
        return Ok(None);
    };
    let Some(tool_table) = tool_val.as_table() else {
        return Ok(None);
    };
    let Some(cf_val) = tool_table.get("castforge") else {
        return Ok(None);
    };
    if !cf_val.is_table() {
        bail!(
            "Failed to parse project config `{}`: `[tool.castforge]` must be a TOML table",
            path.display()
        );
    }
    let mut cfg: ProjectConfig = cf_val
        .clone()
        .try_into()
        .with_context(|| format!("Failed to parse `[tool.castforge]` in `{}`", path.display()))?;
    cfg.resolve_relative_paths(base_dir);
    Ok(Some(cfg))
}

fn read_discovered_config_bounded(path: &Path, lmeta: &fs::Metadata) -> Result<String> {
    if lmeta.len() > MAX_PROJECT_CONFIG_BYTES {
        bail!(
            "Project config `{}` exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_PROJECT_CONFIG_BYTES
        );
    }
    let bytes = read_regular_file_bounded(path, Some(MAX_PROJECT_CONFIG_BYTES))
        .with_context(|| format!("Failed to read project config `{}`", path.display()))?;
    String::from_utf8(bytes).with_context(|| {
        format!(
            "Project config `{}` is not valid UTF-8 text",
            path.display()
        )
    })
}

fn read_explicit_config_bounded(path: &Path) -> Result<String> {
    let file = fs::File::open(path)
        .with_context(|| format!("Failed to read config `{}`", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("Failed to inspect config `{}`", path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "Failed to read config `{}`: path is not a regular file",
            path.display()
        );
    }
    if meta.len() > MAX_PROJECT_CONFIG_BYTES {
        bail!(
            "Config `{}` exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_PROJECT_CONFIG_BYTES
        );
    }
    let mut buf = Vec::with_capacity((meta.len().min(MAX_PROJECT_CONFIG_BYTES)) as usize);
    file.take(MAX_PROJECT_CONFIG_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("Failed to read config `{}`", path.display()))?;
    if buf.len() as u64 > MAX_PROJECT_CONFIG_BYTES {
        bail!(
            "Config `{}` exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_PROJECT_CONFIG_BYTES
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("Config `{}` is not valid UTF-8 text", path.display()))
}

fn validate_discovered_config(path: &Path, config: &ProjectConfig) -> Result<()> {
    if let Some(key) = config.configured_cache_dir_key() {
        bail!(
            "Refusing to load `{key}` from auto-discovered project config `{}`: \
             `cache_dir` is disallowed in auto-discovered configs for security \
             (pass `--cache-dir <DIR>` with `--no-config`, set `{CACHE_DIR_ENV}`, \
             or pass `--config <PATH>` explicitly)",
            path.display()
        );
    }
    Ok(())
}

/// Walks upward from `start_dir`, checking `castforge.toml`, `.castforge.toml`, and
/// `pyproject.toml` (only when `[tool.castforge]` exists) in that priority order within each
/// directory.
///
/// Upward traversal stops at repository (`.git`) boundaries as well as Unix filesystem mount
/// (`dev`) and owner (`uid`) boundaries. Discovered candidates must be regular files (symlinks and
/// special files are skipped via `symlink_metadata` / `O_NOFOLLOW`), must not exceed
/// [`MAX_PROJECT_CONFIG_BYTES`], and must not specify `cache_dir` (top-level or subcommand-level).
pub fn discover_project_config(start_dir: &Path) -> Result<Option<LoadedProjectConfig>> {
    #[cfg(unix)]
    let start_boundary = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(start_dir)
            .ok()
            .map(|meta| (meta.dev(), meta.uid()))
    };

    for dir in start_dir.ancestors() {
        #[cfg(unix)]
        if let Some((start_dev, start_uid)) = start_boundary {
            use std::os::unix::fs::MetadataExt;
            let Ok(dir_meta) = fs::metadata(dir) else {
                break;
            };
            if dir_meta.dev() != start_dev || dir_meta.uid() != start_uid {
                break;
            }
        }

        for filename in PROJECT_CONFIG_FILENAMES {
            let candidate = dir.join(filename);
            let Ok(lmeta) = fs::symlink_metadata(&candidate) else {
                continue;
            };
            if !lmeta.file_type().is_file() {
                continue;
            }
            #[cfg(unix)]
            if let Some((_, start_uid)) = start_boundary {
                use std::os::unix::fs::MetadataExt;
                if lmeta.uid() != start_uid {
                    continue;
                }
            }
            let content = read_discovered_config_bounded(&candidate, &lmeta)?;
            if filename == "pyproject.toml" {
                if let Some(config) = parse_pyproject_castforge_table(&candidate, &content, dir)? {
                    validate_discovered_config(&candidate, &config)?;
                    return Ok(Some(LoadedProjectConfig {
                        path: candidate,
                        source: ConfigSource::Discovered,
                        config,
                    }));
                }
                continue;
            }
            let config = parse_project_config_from_str(&candidate, &content, dir)?;
            validate_discovered_config(&candidate, &config)?;
            return Ok(Some(LoadedProjectConfig {
                path: candidate,
                source: ConfigSource::Discovered,
                config,
            }));
        }

        if fs::symlink_metadata(dir.join(".git")).is_ok() {
            break;
        }
    }
    Ok(None)
}

/// Loads an explicitly specified `--config <PATH>` file without upward directory discovery.
///
/// When `allow_legacy_pipeline` is `true` (used by `castforge opt`), files whose top-level TOML
/// table defines `settings` or `pipeline` are returned as [`LoadedConfig::LegacyPipeline`] so
/// `PassManager::from_toml_str` handles them with full backward compatibility.
pub fn load_explicit_config(
    path: &Path,
    cwd: &Path,
    allow_legacy_pipeline: bool,
) -> Result<LoadedConfig> {
    let content = read_explicit_config_bounded(path)?;
    let base_dir = config_base_dir(path, cwd);

    if is_pyproject_path(path) {
        let Some(config) = parse_pyproject_castforge_table(path, &content, &base_dir)? else {
            bail!(
                "Failed to load project config `{}`: missing `[tool.castforge]` table",
                path.display()
            );
        };
        return Ok(LoadedConfig::Project(Box::new(LoadedProjectConfig {
            path: path.to_path_buf(),
            source: ConfigSource::Explicit,
            config,
        })));
    }

    if allow_legacy_pipeline {
        let table: toml::Table = toml::from_str(&content)
            .with_context(|| format!("Failed to parse config `{}`", path.display()))?;
        if table.contains_key("settings") || table.contains_key("pipeline") {
            return Ok(LoadedConfig::LegacyPipeline {
                path: path.to_path_buf(),
                toml_str: content,
            });
        }
    }

    let config = parse_project_config_from_str(path, &content, &base_dir)?;
    Ok(LoadedConfig::Project(Box::new(LoadedProjectConfig {
        path: path.to_path_buf(),
        source: ConfigSource::Explicit,
        config,
    })))
}

/// Resolves the active configuration for a CLI invocation from global `--config` / `--no-config`
/// flags and the current working directory.
pub fn load_cli_config(
    explicit_path: Option<&Path>,
    no_config: bool,
    cwd: &Path,
    allow_legacy_pipeline: bool,
) -> Result<LoadedConfig> {
    if explicit_path.is_some() && no_config {
        bail!("Conflicting flags: `--config` and `--no-config` cannot be used together");
    }
    if no_config {
        return Ok(LoadedConfig::None);
    }
    if let Some(path) = explicit_path {
        return load_explicit_config(path, cwd, allow_legacy_pipeline);
    }
    match discover_project_config(cwd)? {
        Some(loaded) => Ok(LoadedConfig::Project(Box::new(loaded))),
        None => Ok(LoadedConfig::None),
    }
}

/// Returns `true` when the named environment variable is set to a non-empty, non-whitespace value.
fn env_var_is_set_non_empty(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|val| !val.trim().is_empty())
}

/// Resolves an optional `cache_dir` respecting strict precedence:
/// explicit CLI `--cache-dir`/`--no-cache` > `CASTFORGE_NO_CACHE`/`CASTFORGE_CACHE_DIR` >
/// explicit `--config` subcommand config > explicit `--config` shared project config >
/// platform default (`None`).
///
/// Config-provided `cache_dir` values are only honored when `source` is
/// [`ConfigSource::Explicit`] (defense in depth against untrusted auto-discovered configs).
pub(crate) fn resolve_config_cache_dir(
    cli_cache_dir: Option<PathBuf>,
    cli_no_cache: bool,
    source: ConfigSource,
    sub_cache_dir: Option<&PathBuf>,
    top_cache_dir: Option<&PathBuf>,
) -> Option<PathBuf> {
    if cli_no_cache {
        return None;
    }
    if cli_cache_dir.is_some() {
        return cli_cache_dir;
    }
    if is_cache_disabled_by_env() || env_var_is_set_non_empty(CACHE_DIR_ENV) {
        return None;
    }
    if source != ConfigSource::Explicit {
        return None;
    }
    sub_cache_dir.or(top_cache_dir).cloned()
}

/// Resolves an optional `wgpu` `device` selector respecting strict precedence:
/// explicit CLI `--device` > `CASTFORGE_DEVICE` > subcommand config > shared project config.
///
/// Only applies config-provided `device` when `is_wgsl_target` is `true`, so a shared `device`
/// default in `castforge.toml` does not trigger validation errors on CPU targets.
pub(crate) fn resolve_config_device(
    cli_device: Option<String>,
    is_wgsl_target: bool,
    sub_device: Option<&String>,
    top_device: Option<&String>,
) -> Option<String> {
    if cli_device.is_some() {
        return cli_device;
    }
    if !is_wgsl_target || env_var_is_set_non_empty(WGPU_DEVICE_ENV) {
        return None;
    }
    sub_device.or(top_device).cloned()
}

fn normalize_optional_passes(raw: &str) -> Option<String> {
    if raw.trim().is_empty() {
        None
    } else {
        Some(raw.to_string())
    }
}

/// Resolves an optional pass pipeline string respecting strict precedence:
/// explicit CLI `-p`/`--passes` > subcommand config > shared project config.
///
/// Empty or whitespace-only values (such as `-p ""` on the CLI or `passes = ""` in a
/// subcommand table) normalize to `None` and explicitly clear any inherited pipeline.
pub(crate) fn resolve_config_passes(
    cli_passes: Option<String>,
    sub_passes: Option<&String>,
    top_passes: Option<&String>,
) -> Option<String> {
    if let Some(cli) = cli_passes {
        return normalize_optional_passes(&cli);
    }
    if let Some(sub) = sub_passes {
        return normalize_optional_passes(sub);
    }
    top_passes.and_then(|top| normalize_optional_passes(top))
}

/// Resolves an optional `.safetensors` weights path respecting strict precedence:
/// explicit CLI `-w`/`--weights` > subcommand config > shared project config.
pub(crate) fn resolve_config_weights(
    cli_weights: Option<PathBuf>,
    sub_weights: Option<&PathBuf>,
    top_weights: Option<&PathBuf>,
) -> Option<PathBuf> {
    cli_weights.or_else(|| sub_weights.or(top_weights).cloned())
}

/// Resolves `--verify-shapes` respecting strict precedence:
/// explicit CLI `--verify-shapes[=BOOL]` > subcommand config > shared project config > `false`.
pub(crate) fn resolve_config_verify_shapes(
    cli_verify_shapes: Option<bool>,
    sub_verify_shapes: Option<bool>,
    top_verify_shapes: Option<bool>,
) -> bool {
    cli_verify_shapes
        .or(sub_verify_shapes)
        .or(top_verify_shapes)
        .unwrap_or(false)
}

/// Resolves `codegen` worker `threads` with provenance awareness for `--parallel=false`.
///
/// Explicit CLI `--threads` always takes precedence (preserving conflict validation with
/// `--parallel=false`). When `--parallel=false` is explicitly set without CLI `--threads`,
/// config-sourced thread counts (`[codegen].threads` / top-level `threads`) are suppressed so
/// single-threaded codegen succeeds without error.
pub(crate) fn resolve_config_codegen_threads(
    cli_threads: Option<usize>,
    cli_threads_explicit: bool,
    cli_parallel: Option<bool>,
    sub_threads: Option<usize>,
    top_threads: Option<usize>,
) -> Option<usize> {
    if cli_threads_explicit {
        return cli_threads;
    }
    if cli_parallel == Some(false) {
        return None;
    }
    cli_threads.or(sub_threads).or(top_threads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "castforge_cfg_test_{prefix}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn test_discover_upward_and_priority_order() {
        let root = make_temp_dir("priority");
        let nested = root.join("a").join("b").join("c");
        fs::create_dir_all(&nested).expect("create nested dirs");

        // 1. Only pyproject.toml without [tool.castforge] -> skipped, returns None.
        fs::write(
            root.join("pyproject.toml"),
            "[project]\nname = \"demo\"\n[tool.other]\nflag = true\n",
        )
        .expect("write unrelated pyproject.toml");
        let none = discover_project_config(&nested).expect("discover");
        assert!(none.is_none());

        // 2. Add [tool.castforge] to pyproject.toml -> discovered from nested dir.
        fs::write(
            root.join("pyproject.toml"),
            "[project]\nname = \"demo\"\n\n[tool.castforge]\ntarget = \"wgsl\"\n\
             weights = \"w/model.safetensors\"\n",
        )
        .expect("write pyproject.toml with tool.castforge");
        let from_py = discover_project_config(&nested)
            .expect("discover pyproject")
            .expect("expected pyproject config");
        assert_eq!(from_py.path, root.join("pyproject.toml"));
        assert_eq!(from_py.source, ConfigSource::Discovered);
        assert_eq!(from_py.config.target.as_deref(), Some("wgsl"));
        assert_eq!(
            from_py.config.weights,
            Some(root.join("w/model.safetensors"))
        );

        // 3. Add .castforge.toml in same dir -> beats pyproject.toml.
        fs::write(
            root.join(".castforge.toml"),
            "target = \"c\"\narch = \"x86_64-avx2\"\n",
        )
        .expect("write .castforge.toml");
        let from_dot = discover_project_config(&nested)
            .expect("discover dot")
            .expect("expected .castforge.toml");
        assert_eq!(from_dot.path, root.join(".castforge.toml"));
        assert_eq!(from_dot.source, ConfigSource::Discovered);
        assert_eq!(from_dot.config.target.as_deref(), Some("c"));
        assert_eq!(from_dot.config.arch.as_deref(), Some("x86_64-avx2"));

        // 4. Add castforge.toml in same dir -> beats .castforge.toml.
        fs::write(root.join("castforge.toml"), "target = \"rust\"\n")
            .expect("write castforge.toml");
        let from_plain = discover_project_config(&nested)
            .expect("discover plain")
            .expect("expected castforge.toml");
        assert_eq!(from_plain.path, root.join("castforge.toml"));
        assert_eq!(from_plain.source, ConfigSource::Discovered);
        assert_eq!(from_plain.config.target.as_deref(), Some("rust"));

        // 5. Unrelated pyproject.toml in child dir does NOT shadow ancestor castforge.toml.
        fs::write(
            root.join("a").join("pyproject.toml"),
            "[project]\nname = \"subpkg\"\n",
        )
        .expect("write child pyproject.toml");
        let still_root = discover_project_config(&nested)
            .expect("discover past unrelated child pyproject")
            .expect("expected ancestor castforge.toml");
        assert_eq!(still_root.path, root.join("castforge.toml"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_relative_and_absolute_paths_resolved_against_config_dir() {
        let root = make_temp_dir("paths");
        let cfg_dir = root.join("proj");
        let nested = cfg_dir.join("sub").join("deep");
        fs::create_dir_all(&nested).expect("create dirs");
        let abs_weights = root.join("abs.safetensors");
        let cfg_path = cfg_dir.join("castforge.toml");
        fs::write(
            &cfg_path,
            format!(
                "weights = \"rel/w.safetensors\"\n\
                 cache_dir = \".cache/cf\"\n\
                 [codegen]\n\
                 weights = \"{}\"\n\
                 cache_dir = \"cg_cache\"\n",
                abs_weights.display()
            ),
        )
        .expect("write config");

        // Explicit --config honors both `weights` and `cache_dir` relative to config dir.
        let explicit = load_explicit_config(&cfg_path, &nested, false).expect("explicit load");
        let loaded = explicit.loaded_project().expect("project config");
        assert_eq!(loaded.source, ConfigSource::Explicit);
        assert_eq!(
            loaded.config.weights,
            Some(cfg_dir.join("rel/w.safetensors"))
        );
        assert_eq!(loaded.config.cache_dir, Some(cfg_dir.join(".cache/cf")));
        assert_eq!(loaded.config.codegen.weights, Some(abs_weights.clone()));
        assert_eq!(
            loaded.config.codegen.cache_dir,
            Some(cfg_dir.join("cg_cache"))
        );

        // Auto-discovery resolves `weights` when `cache_dir` is omitted.
        fs::write(
            &cfg_path,
            format!(
                "weights = \"rel/w.safetensors\"\n\
                 [codegen]\n\
                 weights = \"{}\"\n",
                abs_weights.display()
            ),
        )
        .expect("write config without cache_dir");
        let discovered = discover_project_config(&nested)
            .expect("discover")
            .expect("config");
        assert_eq!(discovered.source, ConfigSource::Discovered);
        assert_eq!(
            discovered.config.weights,
            Some(cfg_dir.join("rel/w.safetensors"))
        );
        assert_eq!(discovered.config.codegen.weights, Some(abs_weights));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_unknown_field_and_malformed_toml_fail_fast_with_path_and_key() {
        let root = make_temp_dir("errors");

        // Unknown top-level key
        let unknown_path = root.join("castforge.toml");
        fs::write(&unknown_path, "bogus_option = 42\n").expect("write unknown");
        let err = load_explicit_config(&unknown_path, &root, false)
            .expect_err("unknown field must error");
        let msg = format!("{err:#}");
        assert!(msg.contains("castforge.toml"), "missing path: {msg}");
        assert!(msg.contains("bogus_option"), "missing key: {msg}");

        // Unknown key in subcommand table
        let sub_unknown = root.join("sub_bad.toml");
        fs::write(&sub_unknown, "[parse]\nnot_a_parse_flag = true\n").expect("write sub bad");
        let err = load_explicit_config(&sub_unknown, &root, false)
            .expect_err("unknown subcommand field must error");
        let msg = format!("{err:#}");
        assert!(msg.contains("sub_bad.toml"), "missing path: {msg}");
        assert!(msg.contains("not_a_parse_flag"), "missing key: {msg}");

        // Unknown key in pyproject.toml [tool.castforge]
        let py_bad = root.join("pyproject.toml");
        fs::write(&py_bad, "[tool.castforge]\nunknown_py_key = \"x\"\n").expect("write py bad");
        let err = load_explicit_config(&py_bad, &root, false)
            .expect_err("unknown pyproject field must error");
        let msg = format!("{err:#}");
        assert!(msg.contains("pyproject.toml"), "missing path: {msg}");
        assert!(msg.contains("unknown_py_key"), "missing key: {msg}");

        // Malformed TOML
        let malformed = root.join("broken.toml");
        fs::write(&malformed, "target = [unterminated\n").expect("write broken");
        let err =
            load_explicit_config(&malformed, &root, false).expect_err("malformed toml must error");
        let msg = format!("{err:#}");
        assert!(msg.contains("broken.toml"), "missing path: {msg}");

        // Missing explicit --config path
        let missing = root.join("does_not_exist.toml");
        let err = load_explicit_config(&missing, &root, false)
            .expect_err("missing explicit config must error");
        let msg = format!("{err:#}");
        assert!(msg.contains("does_not_exist.toml"), "missing path: {msg}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_legacy_pipeline_detection_only_for_opt() {
        let root = make_temp_dir("legacy");
        let pipeline_path = root.join("pipeline.toml");
        fs::write(
            &pipeline_path,
            "[settings]\nverify_after_each_pass = false\n\n[[pipeline]]\npass = \"dce\"\n",
        )
        .expect("write pipeline.toml");

        let opt_loaded = load_explicit_config(&pipeline_path, &root, true)
            .expect("opt should accept legacy pipeline");
        assert!(matches!(opt_loaded, LoadedConfig::LegacyPipeline { .. }));

        let other_err = load_explicit_config(&pipeline_path, &root, false)
            .expect_err("non-opt should reject legacy pipeline fields");
        let msg = format!("{other_err:#}");
        assert!(msg.contains("pipeline.toml"), "missing path: {msg}");
        assert!(
            msg.contains("settings") || msg.contains("pipeline"),
            "missing legacy key name: {msg}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_load_cli_config_no_config_skips_discovery_and_rejects_conflict() {
        let root = make_temp_dir("no_config");
        let cfg_path = root.join("castforge.toml");
        fs::write(&cfg_path, "target = \"c\"\n").expect("write castforge.toml");

        let skipped = load_cli_config(None, true, &root, false).expect("no-config");
        assert_eq!(skipped, LoadedConfig::None);

        let conflict = load_cli_config(Some(&cfg_path), true, &root, false)
            .expect_err("config + no-config must conflict");
        assert!(conflict.to_string().contains("--no-config"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_discover_stops_at_git_boundary() {
        let root = make_temp_dir("git_boundary");
        fs::write(root.join("castforge.toml"), "target = \"c\"\n").expect("write outer config");

        // 1. Directory `.git` blocks escaping to outer config.
        let repo_dir = root.join("repo");
        let sub_dir = repo_dir.join("nested").join("dir");
        fs::create_dir_all(repo_dir.join(".git")).expect("create .git dir");
        fs::create_dir_all(&sub_dir).expect("create sub dir");
        let none = discover_project_config(&sub_dir).expect("discover in repo");
        assert!(none.is_none(), "must not escape past .git directory");

        // 2. Config placed at the `.git` root itself IS discovered.
        fs::write(repo_dir.join("castforge.toml"), "target = \"rust\"\n")
            .expect("write repo config");
        let found = discover_project_config(&sub_dir)
            .expect("discover repo config")
            .expect("expected config at repo root");
        assert_eq!(found.path, repo_dir.join("castforge.toml"));
        assert_eq!(found.config.target.as_deref(), Some("rust"));

        // 3. File `.git` (worktree/submodule) also bounds upward discovery.
        let worktree = root.join("worktree");
        let wt_sub = worktree.join("pkg");
        fs::create_dir_all(&wt_sub).expect("create worktree sub");
        fs::write(worktree.join(".git"), "gitdir: ../.git/worktrees/wt\n")
            .expect("write .git file");
        let wt_none = discover_project_config(&wt_sub).expect("discover in worktree");
        assert!(wt_none.is_none(), "must not escape past .git file");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn test_discover_skips_symlinks_and_directories() {
        use std::os::unix::fs::symlink;

        let root = make_temp_dir("symlink_skip");
        let real_cfg = root.join("real.toml");
        fs::write(&real_cfg, "target = \"c\"\n").expect("write real.toml");
        symlink(&real_cfg, root.join("castforge.toml")).expect("create castforge.toml symlink");
        fs::create_dir_all(root.join(".castforge.toml")).expect("create dir named .castforge.toml");

        let found = discover_project_config(&root).expect("discover");
        assert!(
            found.is_none(),
            "symlinked or directory config candidates must be skipped"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_config_size_cap_enforced() {
        let root = make_temp_dir("size_cap");
        let big_cfg = root.join("castforge.toml");
        let oversized = vec![b'#'; (MAX_PROJECT_CONFIG_BYTES as usize) + 1];
        fs::write(&big_cfg, &oversized).expect("write oversized config");

        let disc_err = discover_project_config(&root).expect_err("oversized discovered config");
        let disc_msg = format!("{disc_err:#}");
        assert!(
            disc_msg.contains("castforge.toml"),
            "missing path: {disc_msg}"
        );
        assert!(
            disc_msg.contains("maximum allowed size"),
            "missing size cap detail: {disc_msg}"
        );

        let exp_err =
            load_explicit_config(&big_cfg, &root, false).expect_err("oversized explicit config");
        let exp_msg = format!("{exp_err:#}");
        assert!(
            exp_msg.contains("castforge.toml"),
            "missing path: {exp_msg}"
        );
        assert!(
            exp_msg.contains("maximum allowed size"),
            "missing size cap detail: {exp_msg}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_new_subcommand_tables_parse_resolve_paths_and_reject_unknown_keys() {
        let root = make_temp_dir("new_subcommands");
        let cfg_path = root.join("castforge.toml");
        fs::write(
            &cfg_path,
            concat!(
                "passes = \"O2\"\n",
                "weights = \"top.safetensors\"\n",
                "verify_shapes = true\n\n",
                "[inspect]\n",
                "passes = \"\"\n",
                "weights = \"w/inspect.safetensors\"\n\n",
                "[import]\n",
                "passes = \"dce\"\n\n",
                "[export]\n",
                "passes = \"\"\n",
                "weights = \"w/export.safetensors\"\n\n",
                "[diff]\n",
                "passes = \"cse\"\n",
                "weights = \"w/diff.safetensors\"\n\n",
                "[link]\n",
                "passes = \"canonicalize\"\n",
                "weights = \"w/link.safetensors\"\n\n",
                "[chain]\n",
                "weights = \"w/chain.safetensors\"\n\n",
                "[reduce]\n",
                "weights = \"w/reduce.safetensors\"\n",
                "verify_shapes = false\n",
            ),
        )
        .expect("write castforge.toml");

        let loaded = load_explicit_config(&cfg_path, &root, false).expect("load config");
        let cfg = loaded.project().expect("expected project config");
        assert_eq!(cfg.inspect.passes.as_deref(), Some(""));
        assert_eq!(
            cfg.inspect.weights,
            Some(root.join("w/inspect.safetensors"))
        );
        assert_eq!(cfg.import.passes.as_deref(), Some("dce"));
        assert_eq!(cfg.export.passes.as_deref(), Some(""));
        assert_eq!(cfg.export.weights, Some(root.join("w/export.safetensors")));
        assert_eq!(cfg.diff.passes.as_deref(), Some("cse"));
        assert_eq!(cfg.diff.weights, Some(root.join("w/diff.safetensors")));
        assert_eq!(cfg.link.passes.as_deref(), Some("canonicalize"));
        assert_eq!(cfg.link.weights, Some(root.join("w/link.safetensors")));
        assert_eq!(cfg.chain.weights, Some(root.join("w/chain.safetensors")));
        assert_eq!(cfg.reduce.weights, Some(root.join("w/reduce.safetensors")));
        assert_eq!(cfg.reduce.verify_shapes, Some(false));

        for table in [
            "inspect", "import", "export", "diff", "link", "chain", "reduce",
        ] {
            let bad_path = root.join(format!("bad_{table}.toml"));
            fs::write(&bad_path, format!("[{table}]\nbogus_key = true\n"))
                .expect("write bad subcommand table");
            let err = load_explicit_config(&bad_path, &root, false)
                .expect_err("unknown field in new subcommand table must error");
            let msg = format!("{err:#}");
            assert!(msg.contains("bogus_key"), "missing key for {table}: {msg}");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_centralized_config_resolvers() {
        let top_p = "O2".to_string();
        let sub_p = "dce".to_string();
        let empty = String::new();
        let spaces = "   ".to_string();

        // passes: CLI > subcommand > top-level, with empty/whitespace clearing to None.
        assert_eq!(
            resolve_config_passes(None, None, Some(&top_p)),
            Some("O2".to_string())
        );
        assert_eq!(
            resolve_config_passes(None, Some(&sub_p), Some(&top_p)),
            Some("dce".to_string())
        );
        assert_eq!(
            resolve_config_passes(Some("cse".to_string()), Some(&sub_p), Some(&top_p)),
            Some("cse".to_string())
        );
        assert_eq!(
            resolve_config_passes(Some(String::new()), Some(&sub_p), Some(&top_p)),
            None
        );
        assert_eq!(
            resolve_config_passes(Some("  \t ".to_string()), Some(&sub_p), Some(&top_p)),
            None
        );
        assert_eq!(
            resolve_config_passes(None, Some(&empty), Some(&top_p)),
            None
        );
        assert_eq!(
            resolve_config_passes(None, Some(&spaces), Some(&top_p)),
            None
        );
        assert_eq!(resolve_config_passes(None, None, Some(&empty)), None);

        // weights: CLI > subcommand > top-level.
        let top_w = PathBuf::from("top.safetensors");
        let sub_w = PathBuf::from("sub.safetensors");
        let cli_w = PathBuf::from("cli.safetensors");
        assert_eq!(
            resolve_config_weights(None, None, Some(&top_w)),
            Some(top_w.clone())
        );
        assert_eq!(
            resolve_config_weights(None, Some(&sub_w), Some(&top_w)),
            Some(sub_w.clone())
        );
        assert_eq!(
            resolve_config_weights(Some(cli_w.clone()), Some(&sub_w), Some(&top_w)),
            Some(cli_w)
        );

        // verify_shapes: CLI > subcommand > top-level > false.
        assert!(!resolve_config_verify_shapes(None, None, None));
        assert!(resolve_config_verify_shapes(None, None, Some(true)));
        assert!(!resolve_config_verify_shapes(None, Some(false), Some(true)));
        assert!(!resolve_config_verify_shapes(
            Some(false),
            Some(true),
            Some(true)
        ));
        assert!(resolve_config_verify_shapes(
            Some(true),
            Some(false),
            Some(false)
        ));

        // codegen threads: suppress config threads on --parallel=false unless CLI --threads given.
        assert_eq!(
            resolve_config_codegen_threads(None, false, Some(false), Some(8), Some(4)),
            None
        );
        assert_eq!(
            resolve_config_codegen_threads(Some(8), true, Some(false), Some(4), Some(2)),
            Some(8)
        );
        assert_eq!(
            resolve_config_codegen_threads(None, false, None, Some(8), Some(4)),
            Some(8)
        );
        assert_eq!(
            resolve_config_codegen_threads(None, false, Some(true), None, Some(4)),
            Some(4)
        );
    }

    #[test]
    fn test_discovered_config_rejects_cache_dir_for_all_files_and_scopes() {
        let scopes: [(&str, &str, &str); 4] = [
            ("cache_dir", "cache_dir = \".cf-cache\"\n", ""),
            (
                "codegen.cache_dir",
                "[codegen]\ncache_dir = \".cf-cache\"\n",
                "[tool.castforge.codegen]\ncache_dir = \".cf-cache\"\n",
            ),
            (
                "bench.cache_dir",
                "[bench]\ncache_dir = \".cf-cache\"\n",
                "[tool.castforge.bench]\ncache_dir = \".cf-cache\"\n",
            ),
            (
                "autotune.cache_dir",
                "[autotune]\ncache_dir = \".cf-cache\"\n",
                "[tool.castforge.autotune]\ncache_dir = \".cf-cache\"\n",
            ),
        ];

        for filename in PROJECT_CONFIG_FILENAMES {
            for (expected_key, standard_toml, pyproject_sub_toml) in scopes {
                let root = make_temp_dir("reject_cache_dir");
                let nested = root.join("sub");
                fs::create_dir_all(&nested).expect("create nested dir");

                let content = if filename == "pyproject.toml" {
                    if pyproject_sub_toml.is_empty() {
                        "[tool.castforge]\ncache_dir = \".cf-cache\"\n".to_string()
                    } else {
                        format!("[tool.castforge]\n{pyproject_sub_toml}")
                    }
                } else {
                    standard_toml.to_string()
                };
                let cfg_path = root.join(filename);
                fs::write(&cfg_path, content).expect("write config");

                // 1. Auto-discovery rejects `cache_dir` with actionable error message.
                let err = discover_project_config(&nested)
                    .expect_err("discovered config with cache_dir must fail");
                let msg = format!("{err:#}");
                assert!(msg.contains(filename), "missing filename: {msg}");
                assert!(msg.contains(expected_key), "missing key: {msg}");
                assert!(msg.contains("--cache-dir"), "missing --cache-dir: {msg}");
                assert!(msg.contains(CACHE_DIR_ENV), "missing env var hint: {msg}");
                assert!(msg.contains("--config"), "missing --config hint: {msg}");
                assert!(
                    !root.join(".cf-cache").exists(),
                    "must not create cache dir"
                );

                // 2. `load_cli_config` without explicit path also rejects it.
                let cli_err = load_cli_config(None, false, &nested, false)
                    .expect_err("load_cli_config discovery must reject cache_dir");
                assert!(format!("{cli_err:#}").contains(expected_key));

                // 3. `--no-config` bypasses discovery cleanly.
                let no_cfg = load_cli_config(None, true, &nested, false).expect("no-config");
                assert_eq!(no_cfg, LoadedConfig::None);

                // 4. Explicit `--config <PATH>` honors `cache_dir` with Explicit provenance.
                let explicit = load_cli_config(Some(&cfg_path), false, &nested, false)
                    .expect("explicit --config must allow cache_dir");
                let loaded = explicit.loaded_project().expect("expected project config");
                assert_eq!(loaded.source, ConfigSource::Explicit);
                assert_eq!(loaded.config.configured_cache_dir_key(), Some(expected_key));

                let _ = fs::remove_dir_all(&root);
            }
        }
    }

    #[test]
    fn test_resolve_config_cache_dir_defense_in_depth_requires_explicit_source() {
        let sub_dir = PathBuf::from("/tmp/sub_cache");
        let top_dir = PathBuf::from("/tmp/top_cache");
        let cli_dir = PathBuf::from("/tmp/cli_cache");

        // Defense in depth: even if a Discovered config somehow reached resolve_config_cache_dir,
        // its `cache_dir` fields are ignored.
        assert_eq!(
            resolve_config_cache_dir(
                None,
                false,
                ConfigSource::Discovered,
                Some(&sub_dir),
                Some(&top_dir),
            ),
            None
        );

        // Explicit CLI `--cache-dir` still wins even when config source is Discovered.
        assert_eq!(
            resolve_config_cache_dir(
                Some(cli_dir.clone()),
                false,
                ConfigSource::Discovered,
                Some(&sub_dir),
                Some(&top_dir),
            ),
            Some(cli_dir)
        );

        // Explicit `--config` honors subcommand `cache_dir` over top-level `cache_dir`
        // (unless env overrides are set in the process environment).
        if !is_cache_disabled_by_env() && !env_var_is_set_non_empty(CACHE_DIR_ENV) {
            assert_eq!(
                resolve_config_cache_dir(
                    None,
                    false,
                    ConfigSource::Explicit,
                    Some(&sub_dir),
                    Some(&top_dir),
                ),
                Some(sub_dir)
            );
            assert_eq!(
                resolve_config_cache_dir(None, false, ConfigSource::Explicit, None, Some(&top_dir)),
                Some(top_dir)
            );
        }
    }

    #[test]
    fn test_serve_table_parses_all_24_keys_and_resolves_relative_paths() {
        let root = make_temp_dir("serve_all_keys");
        let nested = root.join("sub").join("deep");
        fs::create_dir_all(&nested).expect("create nested dir");

        let serve_body = r#"
model = "artifacts/model.so"
model_repository = "models/repo"
metadata = "artifacts/model.castforge.json"
model_control_mode = "poll"
repository_poll_secs = 7
model_version_policy = "latest:2"
exit_on_error = true
host = "0.0.0.0"
port = 9000
workers = 6
max_body_bytes = 2097152
keep_alive_timeout_secs = 12
max_keep_alive_requests = 250
cors_allow_origin = "https://app.example.com"
api_key_file = "secrets/keys.txt"
metrics = true
metrics_port = 9091
metrics_address = "127.0.0.1"
max_batch_size = 16
max_batch_delay_us = 2500
preferred_batch_sizes = [4, 8]
access_log = false
log_format = "json"
access_log_health = true
"#;

        let check_loaded = |cfg: &ServeProjectConfig, base: &Path| {
            assert_eq!(cfg.model, Some(base.join("artifacts/model.so")));
            assert_eq!(cfg.model_repository, Some(base.join("models/repo")));
            assert_eq!(
                cfg.metadata,
                Some(base.join("artifacts/model.castforge.json"))
            );
            assert_eq!(cfg.model_control_mode.as_deref(), Some("poll"));
            assert_eq!(cfg.repository_poll_secs, Some(7));
            assert_eq!(cfg.model_version_policy.as_deref(), Some("latest:2"));
            assert_eq!(cfg.exit_on_error, Some(true));
            assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
            assert_eq!(cfg.port, Some(9000));
            assert_eq!(cfg.workers, Some(6));
            assert_eq!(cfg.max_body_bytes, Some(2_097_152));
            assert_eq!(cfg.keep_alive_timeout_secs, Some(12));
            assert_eq!(cfg.max_keep_alive_requests, Some(250));
            assert_eq!(
                cfg.cors_allow_origin.as_deref(),
                Some("https://app.example.com")
            );
            assert_eq!(cfg.api_key_file, Some(base.join("secrets/keys.txt")));
            assert_eq!(cfg.metrics, Some(true));
            assert_eq!(cfg.metrics_port, Some(9091));
            assert_eq!(cfg.metrics_address.as_deref(), Some("127.0.0.1"));
            assert_eq!(cfg.max_batch_size, Some(16));
            assert_eq!(cfg.max_batch_delay_us, Some(2500));
            assert_eq!(cfg.preferred_batch_sizes, Some(vec![4, 8]));
            assert_eq!(cfg.access_log, Some(false));
            assert_eq!(cfg.log_format.as_deref(), Some("json"));
            assert_eq!(cfg.access_log_health, Some(true));
        };

        // 1. pyproject.toml ([tool.castforge.serve]) discovered from nested directory
        fs::write(
            root.join("pyproject.toml"),
            format!("[tool.castforge.serve]\n{serve_body}"),
        )
        .expect("write pyproject.toml");
        let py = discover_project_config(&nested)
            .expect("discover pyproject")
            .expect("expected pyproject");
        check_loaded(&py.config.serve, &root);

        // 2. .castforge.toml
        fs::write(
            root.join(".castforge.toml"),
            format!("[serve]\n{serve_body}"),
        )
        .expect("write .castforge.toml");
        let dot = discover_project_config(&nested)
            .expect("discover .castforge.toml")
            .expect("expected .castforge.toml");
        check_loaded(&dot.config.serve, &root);

        // 3. castforge.toml
        fs::write(
            root.join("castforge.toml"),
            format!("[serve]\n{serve_body}"),
        )
        .expect("write castforge.toml");
        let plain = discover_project_config(&nested)
            .expect("discover castforge.toml")
            .expect("expected castforge.toml");
        check_loaded(&plain.config.serve, &root);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_serve_table_rejects_unknown_keys_and_api_keys() {
        let root = make_temp_dir("serve_reject_unknown");
        let cfg_path = root.join("castforge.toml");

        fs::write(
            &cfg_path,
            "[serve]\nmodel = \"m.so\"\napi_keys = [\"secret\"]\n",
        )
        .expect("write api_keys config");
        let err = load_explicit_config(&cfg_path, &root, false)
            .expect_err("api_keys must be rejected in [serve]");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("api_keys"),
            "expected error mentioning `api_keys`, got: {msg}"
        );

        fs::write(
            &cfg_path,
            "[serve]\nmodel = \"m.so\"\nunknown_serve_flag = true\n",
        )
        .expect("write unknown key config");
        let err = load_explicit_config(&cfg_path, &root, false)
            .expect_err("unknown keys must be rejected in [serve]");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown_serve_flag"),
            "expected error mentioning `unknown_serve_flag`, got: {msg}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
