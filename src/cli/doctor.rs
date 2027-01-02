//! Read-only host environment diagnostics for `castforge doctor`.
//!
//! Probes external toolchains (`rustc`, `cc`, `ar`), Linux OpenMP runtimes, Vulkan/wgpu adapter
//! availability, compiled Cargo features, host target triple, and `CASTFORGE_CACHE_DIR`
//! permissions without creating directories or temporary files on disk.

use crate::codegen::disk_cache::{
    CACHE_DIR_ENV, DiskArtifactCache, NO_CACHE_ENV, current_host_triple, format_byte_size,
    is_cache_disabled_by_env, resolve_cache_dir, resolve_cache_max_bytes,
};
use crate::codegen::run_command_with_timeout;
use crate::codegen::wgpu_runtime::{WgpuAdapterProbe, probe_adapter_info};
use anyhow::Result;
use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Status reported for an individual `castforge doctor` host probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DoctorStatus {
    /// Prerequisite is present and ready for use.
    Ok,
    /// Optional capability is disabled, unconfigured, or degraded.
    Warn,
    /// Required or explicitly configured prerequisite is missing or unusable.
    Missing,
}

impl DoctorStatus {
    /// Returns the lowercase display label for this status.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Missing => "missing",
        }
    }
}

/// Optional Cargo features compiled into this CastForge binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CompiledFeatures {
    /// Command-line interface (`cli`).
    pub cli: bool,
    /// Serving KV-cache and encryption utilities (`serving`).
    pub serving: bool,
    /// Portable WebGPU/Vulkan WGSL compute runtime (`gpu-wgpu`).
    #[serde(rename = "gpu-wgpu")]
    pub gpu_wgpu: bool,
}

impl CompiledFeatures {
    /// Captures the compile-time Cargo features enabled in the current build.
    pub const fn current() -> Self {
        Self {
            cli: cfg!(feature = "cli"),
            serving: cfg!(feature = "serving"),
            gpu_wgpu: cfg!(feature = "gpu-wgpu"),
        }
    }

    /// Formats enabled feature names as a comma-separated list.
    pub fn enabled_list(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(3);
        if self.cli {
            out.push("cli");
        }
        if self.serving {
            out.push("serving");
        }
        if self.gpu_wgpu {
            out.push("gpu-wgpu");
        }
        out
    }
}

/// Single diagnostic check entry produced by `castforge doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorCheck {
    /// Short identifier for the probed capability or tool (e.g. `rustc`, `cc`, `vulkan`).
    pub name: String,
    /// Outcome status (`ok`, `warn`, or `missing`).
    pub status: DoctorStatus,
    /// Concise detail string (version line, adapter name, or diagnostic reason).
    pub detail: String,
    /// Optional one-line remediation hint when the prerequisite is missing or disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Aggregated status counts across all [`DoctorCheck`] entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DoctorSummary {
    /// Number of checks that passed (`ok`).
    pub ok: usize,
    /// Number of checks with non-fatal warnings (`warn`).
    pub warn: usize,
    /// Number of checks that failed or reported missing prerequisites (`missing`).
    pub missing: usize,
}

/// Configuration options for [`collect_doctor_report`] and [`run_doctor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorOptions {
    /// Optional override for the C compiler executable (defaults to `"cc"`).
    pub cc: Option<String>,
    /// Optional override for the static archiver executable (defaults to `"ar"`).
    pub ar: Option<String>,
    /// Per-subprocess timeout applied to `--version` probes.
    pub probe_timeout: Duration,
}

impl Default for DoctorOptions {
    fn default() -> Self {
        Self {
            cc: None,
            ar: None,
            probe_timeout: DEFAULT_PROBE_TIMEOUT,
        }
    }
}

/// Full host environment diagnostic report produced by `castforge doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorReport {
    /// Canonical host target triple (e.g. `x86_64-unknown-linux-gnu`).
    pub host_triple: String,
    /// Cargo features compiled into this binary.
    pub features: CompiledFeatures,
    /// Ordered list of host environment checks.
    pub checks: Vec<DoctorCheck>,
    /// Aggregated check counts by status.
    pub summary: DoctorSummary,
}

impl DoctorReport {
    /// Returns `true` when any probe reported [`DoctorStatus::Missing`].
    pub const fn has_failures(&self) -> bool {
        self.summary.missing > 0
    }
}

/// Collects a full read-only [`DoctorReport`] for the live host environment.
pub fn collect_doctor_report(options: &DoctorOptions) -> DoctorReport {
    collect_doctor_report_with_cache(options, resolve_cache_dir(None).as_deref())
}

fn collect_doctor_report_with_cache(
    options: &DoctorOptions,
    cache_dir: Option<&Path>,
) -> DoctorReport {
    let cc_bin = options.cc.as_deref().unwrap_or("cc");
    let ar_bin = options.ar.as_deref().unwrap_or("ar");

    let checks = vec![
        probe_tool_version(
            "rustc",
            "rustc",
            options.probe_timeout,
            "Install Rust via rustup (https://rustup.rs) or ensure `rustc` is on PATH",
        ),
        probe_tool_version(
            "cc",
            cc_bin,
            options.probe_timeout,
            "Install a C compiler (gcc/clang) or pass `--cc <path>`",
        ),
        probe_tool_version(
            "ar",
            ar_bin,
            options.probe_timeout,
            "Install binutils (`ar`) or pass `--ar <path>`",
        ),
        probe_openmp_runtime(),
        probe_wgpu_adapter(),
        probe_serving_feature(),
        probe_cache_dir(cache_dir),
    ];

    build_report(current_host_triple(), CompiledFeatures::current(), checks)
}

fn build_report(
    host_triple: String,
    features: CompiledFeatures,
    checks: Vec<DoctorCheck>,
) -> DoctorReport {
    let mut summary = DoctorSummary {
        ok: 0,
        warn: 0,
        missing: 0,
    };
    for check in &checks {
        match check.status {
            DoctorStatus::Ok => summary.ok += 1,
            DoctorStatus::Warn => summary.warn += 1,
            DoctorStatus::Missing => summary.missing += 1,
        }
    }
    DoctorReport {
        host_triple,
        features,
        checks,
        summary,
    }
}

/// Runs `castforge doctor` probes and formats the report as text or pretty JSON.
pub fn run_doctor(options: &DoctorOptions, json: bool) -> Result<(String, DoctorReport)> {
    let report = collect_doctor_report(options);
    let rendered = if json {
        format_doctor_json(&report)?
    } else {
        format_doctor_text(&report)
    };
    Ok((rendered, report))
}

/// Serializes a [`DoctorReport`] as pretty-printed JSON with a trailing newline.
pub fn format_doctor_json(report: &DoctorReport) -> Result<String> {
    Ok(format!("{}\n", serde_json::to_string_pretty(report)?))
}

/// Formats a [`DoctorReport`] as a concise human-readable summary table with fix hints.
pub fn format_doctor_text(report: &DoctorReport) -> String {
    let mut out = String::new();
    let enabled = report.features.enabled_list();
    let features_str = if enabled.is_empty() {
        "none".to_string()
    } else {
        enabled.join(", ")
    };

    let _ = writeln!(out, "=== CastForge Host Environment Doctor ===");
    let _ = writeln!(out, "Host Triple: {}", report.host_triple);
    let _ = writeln!(out, "Features:    {features_str}");
    let _ = writeln!(out);
    let _ = writeln!(out, "{:<14} {:<9} DETAIL", "CHECK", "STATUS");
    let _ = writeln!(out, "{}", "-".repeat(88));

    for check in &report.checks {
        let _ = writeln!(
            out,
            "{:<14} {:<9} {}",
            check.name,
            check.status.as_str(),
            check.detail
        );
        if let Some(hint) = &check.hint {
            let _ = writeln!(out, "  hint: {hint}");
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Summary: {} ok, {} warn, {} missing",
        report.summary.ok, report.summary.warn, report.summary.missing
    );
    out
}

fn probe_tool_version(name: &str, bin: &str, timeout: Duration, fix_hint: &str) -> DoctorCheck {
    let trimmed = bin.trim();
    if trimmed.is_empty() {
        return DoctorCheck {
            name: name.to_string(),
            status: DoctorStatus::Missing,
            detail: "empty executable path".to_string(),
            hint: Some(fix_hint.to_string()),
        };
    }

    let mut cmd = Command::new(trimmed);
    cmd.arg("--version");
    match run_command_with_timeout(&mut cmd, timeout, trimmed) {
        Ok(output) => {
            let version_line = first_non_empty_line(&output.stdout)
                .or_else(|| first_non_empty_line(&output.stderr))
                .unwrap_or_else(|| format!("{trimmed} (no version output)"));
            if output.status.success() {
                DoctorCheck {
                    name: name.to_string(),
                    status: DoctorStatus::Ok,
                    detail: version_line,
                    hint: None,
                }
            } else {
                DoctorCheck {
                    name: name.to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!(
                        "`{trimmed} --version` exited with {}: {version_line}",
                        output.status
                    ),
                    hint: Some(fix_hint.to_string()),
                }
            }
        }
        Err(err) => DoctorCheck {
            name: name.to_string(),
            status: DoctorStatus::Missing,
            detail: format!("`{trimmed}` unavailable ({err})"),
            hint: Some(fix_hint.to_string()),
        },
    }
}

fn first_non_empty_line(bytes: &[u8]) -> Option<String> {
    String::from_utf8_lossy(bytes)
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flags: std::ffi::c_int) -> *mut std::ffi::c_void;
    fn dlclose(handle: *mut std::ffi::c_void) -> std::ffi::c_int;
}

#[cfg(target_os = "linux")]
fn probe_openmp_runtime() -> DoctorCheck {
    const RTLD_LAZY: std::ffi::c_int = 1;
    const RTLD_LOCAL: std::ffi::c_int = 0;
    const OMP_LIBS: &[(&str, &[u8])] = &[
        ("libgomp.so.1", b"libgomp.so.1\0"),
        ("libomp.so.5", b"libomp.so.5\0"),
        ("libomp.so", b"libomp.so\0"),
    ];

    let mut found = Vec::new();
    for (display_name, c_name) in OMP_LIBS {
        let handle = unsafe {
            dlopen(
                c_name.as_ptr().cast::<std::ffi::c_char>(),
                RTLD_LAZY | RTLD_LOCAL,
            )
        };
        if !handle.is_null() {
            unsafe {
                let _ = dlclose(handle);
            }
            found.push(*display_name);
        }
    }

    if found.is_empty() {
        DoctorCheck {
            name: "openmp".to_string(),
            status: DoctorStatus::Missing,
            detail: "none of libgomp.so.1, libomp.so.5, libomp.so found".to_string(),
            hint: Some(
                "Install OpenMP runtime (e.g. `apt install libgomp1` or `libomp-dev`) \
                 for multi-threaded native kernels"
                    .to_string(),
            ),
        }
    } else {
        DoctorCheck {
            name: "openmp".to_string(),
            status: DoctorStatus::Ok,
            detail: format!("available ({})", found.join(", ")),
            hint: None,
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_openmp_runtime() -> DoctorCheck {
    DoctorCheck {
        name: "openmp".to_string(),
        status: DoctorStatus::Ok,
        detail: format!(
            "skipped on {} (dlopen OpenMP probe is Linux-only)",
            std::env::consts::OS
        ),
        hint: None,
    }
}

fn probe_wgpu_adapter() -> DoctorCheck {
    match probe_adapter_info() {
        WgpuAdapterProbe::Available {
            name,
            backend,
            device_type,
            is_software,
        } => {
            let suffix = if is_software { ", software" } else { "" };
            DoctorCheck {
                name: "vulkan".to_string(),
                status: DoctorStatus::Ok,
                detail: format!("{name} ({backend}, {device_type}{suffix})"),
                hint: None,
            }
        }
        WgpuAdapterProbe::Unavailable(reason) => DoctorCheck {
            name: "vulkan".to_string(),
            status: DoctorStatus::Missing,
            detail: reason,
            hint: Some(
                "Install a Vulkan driver or Mesa Lavapipe \
                 (e.g. `apt install mesa-vulkan-drivers`)"
                    .to_string(),
            ),
        },
        WgpuAdapterProbe::FeatureDisabled => DoctorCheck {
            name: "vulkan".to_string(),
            status: DoctorStatus::Warn,
            detail: "compiled without `gpu-wgpu` feature".to_string(),
            hint: Some(
                "Rebuild with `--features gpu-wgpu` to enable portable WGSL GPU execution"
                    .to_string(),
            ),
        },
    }
}

fn probe_serving_feature() -> DoctorCheck {
    #[cfg(feature = "serving")]
    {
        DoctorCheck {
            name: "serving".to_string(),
            status: DoctorStatus::Ok,
            detail: "compiled with `serving` feature (KServe v2 HTTP server enabled)".to_string(),
            hint: None,
        }
    }
    #[cfg(not(feature = "serving"))]
    {
        DoctorCheck {
            name: "serving".to_string(),
            status: DoctorStatus::Warn,
            detail: "compiled without `serving` feature".to_string(),
            hint: Some(
                "Rebuild with `--features serving` to enable `castforge serve` HTTP inference"
                    .to_string(),
            ),
        }
    }
}

fn probe_cache_dir(cache_dir: Option<&Path>) -> DoctorCheck {
    let Some(path) = cache_dir else {
        if is_cache_disabled_by_env() {
            return DoctorCheck {
                name: "cache-dir".to_string(),
                status: DoctorStatus::Warn,
                detail: format!("persistent disk cache disabled via {NO_CACHE_ENV}"),
                hint: Some(format!(
                    "Unset `{NO_CACHE_ENV}` to re-enable persistent artifact caching"
                )),
            };
        }
        return DoctorCheck {
            name: "cache-dir".to_string(),
            status: DoctorStatus::Warn,
            detail: format!(
                "no default cache directory available ({CACHE_DIR_ENV} unset and home/cache env \
                 unavailable)"
            ),
            hint: Some(format!(
                "Set `{CACHE_DIR_ENV}=/path/to/cache` to enable persistent artifact caching"
            )),
        };
    };

    let cap_label = match resolve_cache_max_bytes() {
        Some(limit) => format_byte_size(limit),
        None => "unlimited".to_string(),
    };

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.file_type().is_symlink() && !meta.is_dir() {
                return DoctorCheck {
                    name: "cache-dir".to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!("{} exists but is not a directory", path.display()),
                    hint: Some(format!(
                        "Point `{CACHE_DIR_ENV}` to a writable directory path"
                    )),
                };
            }
            if let Err(err) = DiskArtifactCache::new(path).validate_existing_root_dir_if_present() {
                return DoctorCheck {
                    name: "cache-dir".to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!("{} is unsafe for disk caching: {err}", path.display()),
                    hint: Some(format!(
                        "Ensure `{}` is a real directory owned by you with mode 0700 \
                         (`chmod 700`)",
                        path.display()
                    )),
                };
            }
            let inspect_res = DiskArtifactCache::new(path).inspect();
            let stats_suffix = match &inspect_res {
                Ok(report) => {
                    let problems = report.problem_count();
                    if problems == 0 {
                        format!(
                            "; {} entries, {} bytes, max {cap_label}",
                            report.entry_count, report.total_bytes
                        )
                    } else {
                        format!(
                            "; {} entries, {} bytes, max {cap_label}, {} corrupt, {} orphan \
                             sidecars, {} orphan temp files",
                            report.entry_count,
                            report.total_bytes,
                            report.corrupt_entries,
                            report.orphan_sidecars,
                            report.orphan_temp_files
                        )
                    }
                }
                Err(err) => format!("; inspection error: {err}"),
            };
            if is_dir_writable_readonly_check(path, &meta) {
                let problems = inspect_res.as_ref().map_or(0, |r| r.problem_count());
                if problems > 0 {
                    DoctorCheck {
                        name: "cache-dir".to_string(),
                        status: DoctorStatus::Warn,
                        detail: format!("{} (writable{stats_suffix})", path.display()),
                        hint: Some(
                            "Run `castforge cache prune` (or `castforge cache prune --verify` for \
                             full SHA-256 verification) to remove corrupt or orphaned cache files"
                                .to_string(),
                        ),
                    }
                } else {
                    DoctorCheck {
                        name: "cache-dir".to_string(),
                        status: DoctorStatus::Ok,
                        detail: format!("{} (writable{stats_suffix})", path.display()),
                        hint: None,
                    }
                }
            } else {
                DoctorCheck {
                    name: "cache-dir".to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!("{} is not writable{stats_suffix}", path.display()),
                    hint: Some(format!(
                        "Grant write permissions to `{}` or set `{CACHE_DIR_ENV}` to a writable \
                         directory",
                        path.display()
                    )),
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            match find_existing_ancestor(path) {
                Some((ancestor, meta))
                    if meta.is_dir() && is_dir_writable_readonly_check(ancestor, &meta) =>
                {
                    DoctorCheck {
                        name: "cache-dir".to_string(),
                        status: DoctorStatus::Ok,
                        detail: format!(
                            "{} (not created yet; parent {} is writable; max {cap_label})",
                            path.display(),
                            ancestor.display()
                        ),
                        hint: None,
                    }
                }
                Some((ancestor, _)) => DoctorCheck {
                    name: "cache-dir".to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!(
                        "{} does not exist and parent {} is not writable",
                        path.display(),
                        ancestor.display()
                    ),
                    hint: Some(format!(
                        "Choose a writable path for `{CACHE_DIR_ENV}` or fix parent permissions"
                    )),
                },
                None => DoctorCheck {
                    name: "cache-dir".to_string(),
                    status: DoctorStatus::Missing,
                    detail: format!("{} has no accessible parent directory", path.display()),
                    hint: Some(format!("Set `{CACHE_DIR_ENV}` to a valid writable path")),
                },
            }
        }
        Err(err) => DoctorCheck {
            name: "cache-dir".to_string(),
            status: DoctorStatus::Missing,
            detail: format!("cannot inspect {}: {err}", path.display()),
            hint: Some(format!(
                "Check path permissions for `{CACHE_DIR_ENV}` ({})",
                path.display()
            )),
        },
    }
}

fn find_existing_ancestor(path: &Path) -> Option<(&Path, fs::Metadata)> {
    for ancestor in path.ancestors().skip(1) {
        let candidate = if ancestor.as_os_str().is_empty() {
            Path::new(".")
        } else {
            ancestor
        };
        if let Ok(meta) = fs::metadata(candidate) {
            return Some((candidate, meta));
        }
    }
    None
}

#[cfg(unix)]
unsafe extern "C" {
    fn access(pathname: *const std::ffi::c_char, mode: std::ffi::c_int) -> std::ffi::c_int;
}

/// Checks whether `dir` is writable using metadata and POSIX `access(W_OK | X_OK)` without
/// creating or modifying any files on disk.
fn is_dir_writable_readonly_check(dir: &Path, meta: &fs::Metadata) -> bool {
    if meta.permissions().readonly() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        const W_OK: std::ffi::c_int = 2;
        const X_OK: std::ffi::c_int = 1;
        let Ok(c_path) = CString::new(dir.as_os_str().as_bytes()) else {
            return false;
        };
        unsafe { access(c_path.as_ptr(), W_OK | X_OK) == 0 }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "castforge_doctor_{tag}_{}_{seq}",
            std::process::id()
        ))
    }

    #[test]
    fn test_doctor_text_and_json_formatting() {
        let report = build_report(
            "x86_64-unknown-linux-gnu".to_string(),
            CompiledFeatures {
                cli: true,
                serving: false,
                gpu_wgpu: false,
            },
            vec![
                DoctorCheck {
                    name: "rustc".to_string(),
                    status: DoctorStatus::Ok,
                    detail: "rustc 1.100.0".to_string(),
                    hint: None,
                },
                DoctorCheck {
                    name: "vulkan".to_string(),
                    status: DoctorStatus::Warn,
                    detail: "compiled without `gpu-wgpu` feature".to_string(),
                    hint: Some("Rebuild with `--features gpu-wgpu`".to_string()),
                },
                DoctorCheck {
                    name: "cc".to_string(),
                    status: DoctorStatus::Missing,
                    detail: "`bad-cc` unavailable".to_string(),
                    hint: Some("Install gcc or pass `--cc`".to_string()),
                },
            ],
        );

        assert!(report.has_failures());
        assert_eq!(report.summary.ok, 1);
        assert_eq!(report.summary.warn, 1);
        assert_eq!(report.summary.missing, 1);

        let text = format_doctor_text(&report);
        assert!(text.contains("Host Triple: x86_64-unknown-linux-gnu"));
        assert!(text.contains("Features:    cli"));
        assert!(text.contains("rustc"));
        assert!(text.contains("missing"));
        assert!(text.contains("hint: Install gcc or pass `--cc`"));
        assert!(text.contains("Summary: 1 ok, 1 warn, 1 missing"));

        let json_str = format_doctor_json(&report).expect("serialize doctor JSON");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("parse doctor JSON");
        assert_eq!(parsed["host_triple"], "x86_64-unknown-linux-gnu");
        assert_eq!(parsed["features"]["cli"], true);
        assert_eq!(parsed["features"]["serving"], false);
        assert_eq!(parsed["features"]["gpu-wgpu"], false);
        assert_eq!(parsed["summary"]["ok"], 1);
        assert_eq!(parsed["summary"]["warn"], 1);
        assert_eq!(parsed["summary"]["missing"], 1);
        assert_eq!(parsed["checks"].as_array().map(Vec::len), Some(3));
    }

    #[test]
    fn test_probe_missing_custom_cc_and_ar() {
        let opts = DoctorOptions {
            cc: Some("/nonexistent/castforge-missing-cc".to_string()),
            ar: Some("/nonexistent/castforge-missing-ar".to_string()),
            probe_timeout: Duration::from_secs(2),
        };
        let report = collect_doctor_report_with_cache(&opts, None);
        assert!(report.has_failures());

        let cc = report
            .checks
            .iter()
            .find(|c| c.name == "cc")
            .expect("cc check present");
        assert_eq!(cc.status, DoctorStatus::Missing);
        assert!(cc.hint.is_some());

        let ar = report
            .checks
            .iter()
            .find(|c| c.name == "ar")
            .expect("ar check present");
        assert_eq!(ar.status, DoctorStatus::Missing);
        assert!(ar.hint.is_some());
    }

    #[test]
    fn test_probe_empty_executable_is_missing() {
        let check = probe_tool_version("cc", "   ", Duration::from_secs(1), "pass --cc");
        assert_eq!(check.status, DoctorStatus::Missing);
        assert!(check.detail.contains("empty"));
        assert_eq!(check.hint.as_deref(), Some("pass --cc"));
    }

    #[test]
    fn test_probe_cache_dir_unset_and_nonexistent_is_readonly() {
        let unset = probe_cache_dir(None);
        assert_eq!(unset.status, DoctorStatus::Warn);
        assert!(unset.detail.contains(CACHE_DIR_ENV));

        let parent = unique_tmp_dir("parent");
        fs::create_dir_all(&parent).expect("create temp parent");
        let missing_child = parent.join("does_not_exist_yet");
        let check = probe_cache_dir(Some(&missing_child));
        assert_eq!(check.status, DoctorStatus::Ok);
        assert!(check.hint.is_none());
        assert!(
            !missing_child.exists(),
            "doctor must not create CASTFORGE_CACHE_DIR on disk"
        );
        let _ = fs::remove_dir_all(&parent);
    }

    #[test]
    fn test_probe_cache_dir_writable_and_not_dir() {
        let dir = unique_tmp_dir("writable");
        fs::create_dir_all(&dir).expect("create writable dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
        }
        let ok = probe_cache_dir(Some(&dir));
        assert_eq!(ok.status, DoctorStatus::Ok);
        assert!(ok.hint.is_none());

        let file_path = dir.join("not_a_dir");
        fs::write(&file_path, b"x").expect("create regular file");
        let not_dir = probe_cache_dir(Some(&file_path));
        assert_eq!(not_dir.status, DoctorStatus::Missing);
        assert!(not_dir.detail.contains("not a directory"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_probe_cache_dir_readonly_reports_missing() {
        use std::os::unix::fs::PermissionsExt;

        let dir = unique_tmp_dir("readonly");
        fs::create_dir_all(&dir).expect("create temp dir");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("chmod 0555");

        let check = probe_cache_dir(Some(&dir));
        assert_eq!(check.status, DoctorStatus::Missing);
        assert!(check.detail.contains("not writable"));
        assert!(check.hint.is_some());

        // Restore write bit before cleanup.
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_probe_serving_feature_status_and_report_integration() {
        let check = probe_serving_feature();
        assert_eq!(check.name, "serving");

        #[cfg(feature = "serving")]
        {
            assert_eq!(check.status, DoctorStatus::Ok);
            assert!(check.hint.is_none());
        }
        #[cfg(not(feature = "serving"))]
        {
            assert_eq!(check.status, DoctorStatus::Warn);
            let hint = check.hint.as_deref().expect("serving warn hint");
            assert!(
                hint.contains("--features serving"),
                "expected `--features serving` hint, got: {hint}"
            );
        }

        let report = collect_doctor_report_with_cache(&DoctorOptions::default(), None);
        let entry = report
            .checks
            .iter()
            .find(|c| c.name == "serving")
            .expect("serving check must be present in doctor report");
        assert_eq!(entry, &check);

        let text = format_doctor_text(&report);
        assert!(text.contains("serving"), "doctor text missing serving row");
        let json_str = format_doctor_json(&report).expect("serialize doctor JSON");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("parse doctor JSON");
        let json_entry = parsed["checks"]
            .as_array()
            .expect("checks array")
            .iter()
            .find(|c| c["name"] == "serving")
            .expect("serving check in doctor JSON");
        assert_eq!(json_entry["status"], check.status.as_str());
    }

    #[test]
    fn test_probe_cache_dir_reports_entries_bytes_and_corrupt_orphans_readonly() {
        let dir = unique_tmp_dir("inspect_stats");
        let cache = DiskArtifactCache::new(&dir);

        // 1 valid ELF entry
        let mut valid_elf = b"\x7fELF".to_vec();
        valid_elf.extend_from_slice(&[0u8; 64]);
        let _ = cache
            .put_atomic("valid_key_01", "so", &valid_elf, true)
            .expect("put valid entry");

        let clean = probe_cache_dir(Some(&dir));
        assert_eq!(clean.status, DoctorStatus::Ok);
        assert!(
            clean.detail.contains("1 entries"),
            "expected entry count in detail: {}",
            clean.detail
        );
        assert!(
            clean.detail.contains("bytes"),
            "expected byte count in detail: {}",
            clean.detail
        );

        // Add 1 corrupt entry (bad bytes) and 1 orphan sidecar and 1 orphan temp file.
        let corrupt_so = cache.artifact_path("corrupt_key_02", "so");
        fs::write(&corrupt_so, b"not_elf").expect("write corrupt so");
        let orphan_sc = cache.sidecar_path("orphan_key_03", "so");
        fs::write(&orphan_sc, b"{}").expect("write orphan sidecar");
        let orphan_tmp = dir.join(".tmp.leftover.123.0.so");
        fs::write(&orphan_tmp, b"partial").expect("write orphan tmp");

        let dirty = probe_cache_dir(Some(&dir));
        assert_eq!(dirty.status, DoctorStatus::Warn);
        assert!(
            dirty.detail.contains("1 entries")
                && dirty.detail.contains("1 corrupt")
                && dirty.detail.contains("1 orphan sidecars")
                && dirty.detail.contains("1 orphan temp files"),
            "unexpected doctor cache detail: {}",
            dirty.detail
        );
        assert!(dirty.hint.as_deref().is_some_and(|h| {
            h.contains("castforge cache prune") && h.contains("castforge cache prune --verify")
        }));
        // Verify strictly read-only: corrupt and orphan files must still exist.
        assert!(corrupt_so.is_file());
        assert!(orphan_sc.is_file());
        assert!(orphan_tmp.is_file());

        let _ = fs::remove_dir_all(&dir);
    }
}
