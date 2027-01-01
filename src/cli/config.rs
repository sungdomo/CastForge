//! Project configuration discovery and loading for the `castforge` CLI.
//!
//! Searches upward from the working directory for `castforge.toml`, `.castforge.toml`, or
//! `pyproject.toml` (when a `[tool.castforge]` table is present), resolves relative paths against
//! the config file's directory, and preserves backward compatibility with legacy `opt` pipeline
//! TOML files (`[settings]` / `[[pipeline]]`).

use crate::codegen::{CACHE_DIR_ENV, WGPU_DEVICE_ENV, is_cache_disabled_by_env};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

/// Candidate configuration filenames checked in priority order within each directory.
pub const PROJECT_CONFIG_FILENAMES: [&str; 3] =
    ["castforge.toml", ".castforge.toml", "pyproject.toml"];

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

/// A parsed [`ProjectConfig`] together with the file path it was loaded from.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedProjectConfig {
    /// Path to the loaded configuration file.
    pub path: PathBuf,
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
    /// Returns the loaded [`ProjectConfig`] when [`LoadedConfig::Project`] is active.
    pub fn project(&self) -> Option<&ProjectConfig> {
        match self {
            Self::Project(loaded) => Some(&loaded.config),
            Self::None | Self::LegacyPipeline { .. } => None,
        }
    }
}

impl ProjectConfig {
    /// Resolves all relative `weights` and `cache_dir` paths against `base_dir`.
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

/// Walks upward from `start_dir` to the filesystem root, checking `castforge.toml`,
/// `.castforge.toml`, and `pyproject.toml` (only when `[tool.castforge]` exists) in that priority
/// order within each directory.
pub fn discover_project_config(start_dir: &Path) -> Result<Option<LoadedProjectConfig>> {
    for dir in start_dir.ancestors() {
        for filename in PROJECT_CONFIG_FILENAMES {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            let content = fs::read_to_string(&candidate).with_context(|| {
                format!("Failed to read project config `{}`", candidate.display())
            })?;
            if filename == "pyproject.toml" {
                if let Some(config) = parse_pyproject_castforge_table(&candidate, &content, dir)? {
                    return Ok(Some(LoadedProjectConfig {
                        path: candidate,
                        config,
                    }));
                }
                continue;
            }
            let config = parse_project_config_from_str(&candidate, &content, dir)?;
            return Ok(Some(LoadedProjectConfig {
                path: candidate,
                config,
            }));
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
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read config `{}`", path.display()))?;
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
pub(crate) fn env_var_is_set_non_empty(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|val| !val.trim().is_empty())
}

/// Resolves an optional `cache_dir` respecting strict precedence:
/// explicit CLI `--cache-dir`/`--no-cache` > `CASTFORGE_NO_CACHE`/`CASTFORGE_CACHE_DIR` >
/// subcommand config > shared project config > platform default (`None`).
pub(crate) fn resolve_config_cache_dir(
    cli_cache_dir: Option<PathBuf>,
    cli_no_cache: bool,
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
        assert_eq!(from_py.config.target.as_deref(), Some("wgsl"));
        assert_eq!(
            from_py.config.weights,
            Some(root.join("w/model.safetensors"))
        );

        // 3. Add .castforge.toml in same dir -> beats pyproject.toml.
        fs::write(
            root.join(".castforge.toml"),
            "target = \"c\"\ncache_dir = \".cf-cache\"\n",
        )
        .expect("write .castforge.toml");
        let from_dot = discover_project_config(&nested)
            .expect("discover dot")
            .expect("expected .castforge.toml");
        assert_eq!(from_dot.path, root.join(".castforge.toml"));
        assert_eq!(from_dot.config.target.as_deref(), Some("c"));
        assert_eq!(from_dot.config.cache_dir, Some(root.join(".cf-cache")));

        // 4. Add castforge.toml in same dir -> beats .castforge.toml.
        fs::write(root.join("castforge.toml"), "target = \"rust\"\n")
            .expect("write castforge.toml");
        let from_plain = discover_project_config(&nested)
            .expect("discover plain")
            .expect("expected castforge.toml");
        assert_eq!(from_plain.path, root.join("castforge.toml"));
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

        let loaded = discover_project_config(&nested)
            .expect("discover")
            .expect("config");
        assert_eq!(
            loaded.config.weights,
            Some(cfg_dir.join("rel/w.safetensors"))
        );
        assert_eq!(loaded.config.cache_dir, Some(cfg_dir.join(".cache/cf")));
        assert_eq!(loaded.config.codegen.weights, Some(abs_weights));
        assert_eq!(
            loaded.config.codegen.cache_dir,
            Some(cfg_dir.join("cg_cache"))
        );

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
}
