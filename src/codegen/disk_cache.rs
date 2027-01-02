//! Content-addressed persistent disk cache for compiled native artifacts (`.so`, `.o`, `.a`,
//! and JIT benchmark binaries) plus AOT shared-library JSON sidecar metadata.

use crate::codegen::TargetConfig;
use crate::ir::{Attribute, DType, Dim, Module, RegionId, TensorType, Type, ValueId};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const CACHE_KEY_VERSION: &str = "v3";
const INTEGRITY_SIDECAR_EXT: &str = "sha256";
const COMPILER_VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const STALE_TEMP_FILE_MAX_AGE: Duration = Duration::from_secs(3600);
const STALE_LOCK_FILE_MAX_AGE: Duration = Duration::from_secs(60);
const KEY_LOCK_MAX_RETRIES: usize = 200;
const KEY_LOCK_RETRY_SLEEP: Duration = Duration::from_millis(10);
const MAX_INTEGRITY_SIDECAR_BYTES: u64 = 4096;
const HASH_CHUNK_BYTES: usize = 4096;
const STREAM_HASH_CHUNK_BYTES: usize = 64 * 1024;
const BINARY_MAGIC_PROBE_BYTES: usize = 64;
const FULL_EXTERNAL_HASH_CHUNK_BYTES: usize = 64 * 1024;
const MAX_EXTERNAL_HASH_SLICE_BYTES: u64 = 64 * 1024 * 1024;
const EXTERNAL_SAMPLE_BYTES: usize = 4096;
const EVICTION_RECONCILE_WRITE_STRIDE: u64 = 256;
const MAX_TRACKED_CACHE_ROOTS: usize = 256;

/// Computes the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize_hex()
}

/// Computes the lowercase hex SHA-256 digest of the file at `path` by streaming
/// fixed 64 KiB chunks without allocating a full-file buffer in memory.
pub fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    let (mut file, _) = open_regular_file(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; STREAM_HASH_CHUNK_BYTES];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(hasher.finalize_hex())
}

fn validate_cache_key(key: &str) -> Result<()> {
    if key.is_empty()
        || !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        bail!("Invalid disk cache key `{key}`: expected non-empty ASCII [A-Za-z0-9_-]+");
    }
    Ok(())
}

fn validate_cache_ext(ext: &str) -> Result<()> {
    if ext.is_empty() || !ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        bail!("Invalid disk cache extension `{ext}`: expected non-empty ASCII [A-Za-z0-9]+");
    }
    Ok(())
}

fn is_valid_c_ident(sym: &str) -> bool {
    let mut bytes = sym.bytes();
    match bytes.next() {
        Some(first) if first.is_ascii_alphabetic() || first == b'_' => {
            bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        }
        _ => false,
    }
}

/// Environment variable configuring the default persistent disk cache directory.
pub const CACHE_DIR_ENV: &str = "CASTFORGE_CACHE_DIR";
/// Environment variable disabling persistent disk caching globally (`1`, `true`, `yes`).
pub const NO_CACHE_ENV: &str = "CASTFORGE_NO_CACHE";
/// Environment variable configuring the maximum persistent disk cache size in bytes
/// (e.g. `512M`, `2G`, or `0` for unlimited; default: `2G`).
pub const CACHE_MAX_BYTES_ENV: &str = "CASTFORGE_CACHE_MAX_BYTES";
/// Default maximum persistent disk cache size in bytes (`2 GiB`).
pub const DEFAULT_CACHE_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
static COMPILER_VERSION_CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
static WRITE_EVICTION_STATES: OnceLock<Mutex<HashMap<PathBuf, Arc<WriteEvictionState>>>> =
    OnceLock::new();

#[cfg(test)]
thread_local! {
    static STREAMING_VERIFY_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Default)]
struct WriteEvictionState {
    initialized: AtomicBool,
    estimated_bytes: AtomicU64,
    writes_since_scan: AtomicU64,
    /// Serializes directory scans (`evict_lru_to_cap_best_effort`, `prune_with_verify`, `clear`)
    /// per cache root so concurrent scans cannot race or duplicate work.
    scan_lock: Mutex<()>,
    #[cfg(test)]
    eviction_scan_count: AtomicU64,
}

#[derive(Debug, Clone, Copy)]
struct ScanSnapshot {
    pre_scan_bytes: u64,
    pre_scan_writes: u64,
}

impl WriteEvictionState {
    fn needs_scan(&self, limit_bytes: u64) -> bool {
        !self.initialized.load(Ordering::Acquire)
            || self.estimated_bytes.load(Ordering::Acquire) > limit_bytes
            || self.writes_since_scan.load(Ordering::Acquire) >= EVICTION_RECONCILE_WRITE_STRIDE
    }

    /// Captures pre-scan counter baselines while `scan_lock` is held. Because `subtract_bytes`
    /// skips mutating `estimated_bytes` while `scan_lock` is held, any change between
    /// `begin_scan` and `finish_scan` comes solely from concurrent `put_atomic` `fetch_add`s.
    fn begin_scan(&self) -> ScanSnapshot {
        ScanSnapshot {
            pre_scan_bytes: self.estimated_bytes.load(Ordering::Acquire),
            pre_scan_writes: self.writes_since_scan.load(Ordering::Acquire),
        }
    }

    /// Reconciles the scanned directory total without clobbering concurrent `put_atomic`
    /// `fetch_add` increments that arrived after `begin_scan`.
    fn finish_scan(&self, snapshot: ScanSnapshot, scanned_total_bytes: u64) {
        let _ = self
            .estimated_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let post_scan_delta = cur.saturating_sub(snapshot.pre_scan_bytes);
                Some(scanned_total_bytes.saturating_add(post_scan_delta))
            });
        let _ = self
            .writes_since_scan
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(snapshot.pre_scan_writes))
            });
        self.initialized.store(true, Ordering::Release);
    }

    fn subtract_bytes(&self, freed: u64) {
        if freed == 0 {
            return;
        }
        // Only decrement when no scan holds `scan_lock`; if a scan is active it will reconcile
        // the true disk total, and skipping ensures `estimated_bytes` is monotonically
        // non-decreasing during an active scan.
        let Ok(_guard) = self.scan_lock.try_lock() else {
            return;
        };
        let _ = self
            .estimated_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(freed))
            });
    }
}

fn eviction_state_for_root(root: &Path) -> Arc<WriteEvictionState> {
    let map_lock = WRITE_EVICTION_STATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(root) {
        return Arc::clone(existing);
    }
    if guard.len() >= MAX_TRACKED_CACHE_ROOTS {
        guard.retain(|_, state| Arc::strong_count(state) > 1);
        if guard.len() >= MAX_TRACKED_CACHE_ROOTS {
            guard.clear();
        }
    }
    let state = Arc::new(WriteEvictionState::default());
    guard.insert(root.to_path_buf(), Arc::clone(&state));
    state
}

/// Captures a process-local memoized version fingerprint for `compiler` (e.g. `cc` or `rustc`)
/// by invoking `<compiler> --version` once per distinct executable name.
///
/// Returns `None` if `compiler` cannot be executed (for example when `PATH` is empty in a
/// pre-warmed runtime container).
pub fn try_compiler_version_fingerprint(compiler: &str) -> Option<String> {
    let trimmed = compiler.trim();
    if trimmed.is_empty() {
        return None;
    }
    let cache = COMPILER_VERSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(trimmed) {
            return existing.clone();
        }
    }

    let fingerprint = probe_compiler_version(trimmed);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(trimmed.to_string())
        .or_insert(fingerprint)
        .clone()
}

/// Captures a process-local memoized version fingerprint for `compiler` (e.g. `cc` or `rustc`),
/// falling back to `"unavailable:<compiler>"` when the binary cannot be invoked.
///
/// Mixing this fingerprint into artifact cache keys ensures host toolchain upgrades automatically
/// invalidate stale cached binaries without manual cache cleanup.
pub fn compiler_version_fingerprint(compiler: &str) -> String {
    try_compiler_version_fingerprint(compiler).unwrap_or_else(|| {
        let trimmed = compiler.trim();
        if trimmed.is_empty() {
            "unavailable:empty".to_string()
        } else {
            format!("unavailable:{trimmed}")
        }
    })
}

fn probe_compiler_version(compiler: &str) -> Option<String> {
    let mut cmd = Command::new(compiler);
    cmd.arg("--version");
    let label = format!("{compiler} --version");
    let out =
        crate::codegen::run_command_with_timeout(&mut cmd, COMPILER_VERSION_PROBE_TIMEOUT, &label)
            .ok()?;
    let text = if !out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stdout)
    } else {
        String::from_utf8_lossy(&out.stderr)
    };
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(3)
        .collect();
    if lines.is_empty() {
        return None;
    }
    Some(lines.join(" | "))
}

/// Parses a human-readable byte size string (`0`, `1048576`, `512M`, `2G`, `4KiB`, etc.).
///
/// Recognized units (case-insensitive): `B` (or omitted), `K`/`KB`/`KiB` (1024),
/// `M`/`MB`/`MiB` (1024²), and `G`/`GB`/`GiB` (1024³).
pub fn parse_byte_size(raw: &str) -> Result<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Invalid byte size ``: expected a byte size (e.g. 1048576, 512M, 2G)");
    }
    let split_idx = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (num_part, unit_part) = trimmed.split_at(split_idx);
    if num_part.is_empty() {
        bail!("Invalid byte size `{raw}`: expected leading non-negative integer");
    }
    let val: u64 = num_part
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid byte size `{raw}`: integer overflow"))?;
    let mult: u64 = match unit_part.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        other => {
            bail!("Invalid byte size `{raw}`: unrecognized unit `{other}` (expected B, K, M, or G)")
        }
    };
    val.checked_mul(mult)
        .ok_or_else(|| anyhow::anyhow!("Invalid byte size `{raw}`: byte size overflows u64"))
}

/// Formats a byte count into a concise human-readable string (e.g. `2.0 GiB`, `512.0 MiB`).
pub fn format_byte_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn is_truthy_env_value(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Returns `true` when [`NO_CACHE_ENV`] (`CASTFORGE_NO_CACHE`) is set to `1`, `true`, or `yes`
/// (case-insensitive).
pub fn is_cache_disabled_by_env() -> bool {
    std::env::var(NO_CACHE_ENV)
        .ok()
        .is_some_and(|v| is_truthy_env_value(&v))
}

static IMPLICIT_CACHE_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);
static INVALID_CACHE_MAX_BYTES_WARNED: AtomicBool = AtomicBool::new(false);

fn emit_warning_once(
    flag: &AtomicBool,
    build_msg: impl FnOnce() -> String,
    emit: impl FnOnce(&str),
) {
    if !flag.swap(true, Ordering::Relaxed) {
        let msg = build_msg();
        emit(&msg);
    }
}

/// Formats the stderr warning emitted when an implicit default disk cache directory fails and
/// compilation falls back to uncached execution.
fn format_implicit_cache_fallback_warning(cache_root: &Path, err: &anyhow::Error) -> String {
    format!(
        "warning: default disk cache at `{}` is unavailable ({err}); \
         continuing without disk caching \
         (hint: fix permissions with `chmod 700 {}`, set `{CACHE_DIR_ENV}` to a writable \
         directory, or set `{NO_CACHE_ENV}=1` to silence this warning)",
        cache_root.display(),
        cache_root.display(),
    )
}

/// Emits a process-wide one-time stderr warning when an implicit default disk cache fails.
pub(crate) fn warn_implicit_cache_fallback_once(cache_root: &Path, err: &anyhow::Error) {
    emit_warning_once(
        &IMPLICIT_CACHE_FALLBACK_WARNED,
        || format_implicit_cache_fallback_warning(cache_root, err),
        |msg| crate::diagnostics::warn_eprintln!("{msg}"),
    );
}

fn format_invalid_cache_max_bytes_warning(raw: &str, err: &anyhow::Error) -> String {
    format!(
        "warning: ignoring invalid {CACHE_MAX_BYTES_ENV} value `{raw}` ({err}); \
         falling back to default {}",
        format_byte_size(DEFAULT_CACHE_MAX_BYTES),
    )
}

fn resolve_cache_max_bytes_from_str_with_warn(
    raw: Option<&str>,
    warned: &AtomicBool,
    emit: impl FnOnce(&str),
) -> Option<u64> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_CACHE_MAX_BYTES);
    };
    match parse_byte_size(val) {
        Ok(0) => None,
        Ok(limit) => Some(limit),
        Err(err) => {
            emit_warning_once(
                warned,
                || format_invalid_cache_max_bytes_warning(val, &err),
                emit,
            );
            Some(DEFAULT_CACHE_MAX_BYTES)
        }
    }
}

/// Resolves the configured maximum persistent disk cache size in bytes from
/// [`CACHE_MAX_BYTES_ENV`] (`CASTFORGE_CACHE_MAX_BYTES`).
///
/// Defaults to [`DEFAULT_CACHE_MAX_BYTES`] (`2 GiB`). Returns `None` when explicitly set to `0`
/// (unlimited). Emits a one-time warning to stderr if `CASTFORGE_CACHE_MAX_BYTES` cannot be
/// parsed.
pub fn resolve_cache_max_bytes() -> Option<u64> {
    let raw = std::env::var(CACHE_MAX_BYTES_ENV).ok();
    resolve_cache_max_bytes_from_str_with_warn(
        raw.as_deref(),
        &INVALID_CACHE_MAX_BYTES_WARNED,
        |msg| crate::diagnostics::warn_eprintln!("{msg}"),
    )
}

/// Resolved persistent disk cache directory together with whether it was explicitly configured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCacheDir {
    /// Filesystem root of the persistent disk cache.
    pub path: PathBuf,
    /// `true` when configured explicitly via `--cache-dir`, API `cache_dir`, or
    /// [`CACHE_DIR_ENV`]; `false` when resolved from XDG or platform defaults.
    pub explicit: bool,
}

fn resolve_cache_dir_detailed_from_env(
    explicit: Option<&Path>,
    no_cache_env: Option<&str>,
    cache_dir_env: Option<std::ffi::OsString>,
    xdg_cache_home: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
    local_app_data: Option<std::ffi::OsString>,
) -> Option<ResolvedCacheDir> {
    if let Some(path) = explicit
        && !path.as_os_str().is_empty()
    {
        return Some(ResolvedCacheDir {
            path: path.to_path_buf(),
            explicit: true,
        });
    }
    if no_cache_env.is_some_and(is_truthy_env_value) {
        return None;
    }
    if let Some(dir) = cache_dir_env.filter(|v| !v.is_empty()) {
        return Some(ResolvedCacheDir {
            path: PathBuf::from(dir),
            explicit: true,
        });
    }
    if let Some(xdg) = xdg_cache_home.filter(|v| !v.is_empty() && Path::new(v).is_absolute()) {
        return Some(ResolvedCacheDir {
            path: PathBuf::from(xdg).join("castforge"),
            explicit: false,
        });
    }
    #[cfg(target_os = "macos")]
    {
        let _ = local_app_data;
        home.filter(|v| !v.is_empty()).map(|h| ResolvedCacheDir {
            path: PathBuf::from(h)
                .join("Library")
                .join("Caches")
                .join("castforge"),
            explicit: false,
        })
    }
    #[cfg(target_os = "windows")]
    {
        let _ = home;
        local_app_data
            .filter(|v| !v.is_empty())
            .map(|d| ResolvedCacheDir {
                path: PathBuf::from(d).join("castforge").join("cache"),
                explicit: false,
            })
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = local_app_data;
        home.filter(|v| !v.is_empty()).map(|h| ResolvedCacheDir {
            path: PathBuf::from(h).join(".cache").join("castforge"),
            explicit: false,
        })
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = (home, local_app_data);
        None
    }
}

/// Resolves the effective disk cache directory together with whether it was explicitly
/// configured (`explicit` argument or [`CACHE_DIR_ENV`]) versus resolved from XDG or platform
/// defaults.
pub fn resolve_cache_dir_detailed(explicit: Option<&Path>) -> Option<ResolvedCacheDir> {
    let no_cache_env = std::env::var(NO_CACHE_ENV).ok();
    resolve_cache_dir_detailed_from_env(
        explicit,
        no_cache_env.as_deref(),
        std::env::var_os(CACHE_DIR_ENV),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
        std::env::var_os("LOCALAPPDATA"),
    )
}

/// Resolves the effective disk cache directory in priority order:
///
/// 1. Explicit `explicit` override (`--cache-dir` or API config).
/// 2. Returns `None` when [`NO_CACHE_ENV`] (`CASTFORGE_NO_CACHE`) is `1`, `true`, or `yes`.
/// 3. [`CACHE_DIR_ENV`] (`CASTFORGE_CACHE_DIR`).
/// 4. `$XDG_CACHE_HOME/castforge` (when `XDG_CACHE_HOME` is absolute per XDG spec).
/// 5. Platform default (`~/.cache/castforge` on Unix, `~/Library/Caches/castforge` on macOS,
///    `%LOCALAPPDATA%\castforge\cache` on Windows).
///
/// Returns `None` cleanly when no cache or home environment variables are available.
pub fn resolve_cache_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    resolve_cache_dir_detailed(explicit).map(|resolved| resolved.path)
}

/// Returns the canonical host target triple (e.g. `x86_64-unknown-linux-gnu` or
/// `aarch64-apple-darwin`) used for cache keying and AOT artifact compatibility checks.
pub fn current_host_triple() -> String {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    match os {
        "linux" => {
            #[cfg(target_env = "musl")]
            let env = "musl";
            #[cfg(not(target_env = "musl"))]
            let env = "gnu";
            format!("{arch}-unknown-linux-{env}")
        }
        "macos" => format!("{arch}-apple-darwin"),
        "windows" => {
            #[cfg(target_env = "gnu")]
            let env = "gnu";
            #[cfg(not(target_env = "gnu"))]
            let env = "msvc";
            format!("{arch}-pc-windows-{env}")
        }
        other => format!("{arch}-unknown-{other}"),
    }
}

/// Returns the companion JSON metadata sidecar path (`<lib_path>.castforge.json`) for a shared
/// library artifact.
pub fn sidecar_path_for_lib(lib_path: &Path) -> PathBuf {
    let mut os = lib_path.as_os_str().to_os_string();
    os.push(".castforge.json");
    PathBuf::from(os)
}

/// Result of compiling a native shared library with optional disk caching.
#[derive(Debug, Clone)]
pub enum CompiledArtifact {
    /// Shared library persisted in the disk cache (must not be deleted on session drop).
    CachedPath {
        /// Path to the cached `.so` file.
        path: PathBuf,
        /// Whether the compiled library was effectively built and linked with OpenMP.
        openmp_enabled: bool,
    },
    /// Ephemeral in-memory shared library bytes (written to a temporary directory on load).
    InMemory {
        /// Compiled `.so` bytes.
        bytes: Vec<u8>,
        /// Whether the compiled library was effectively built and linked with OpenMP.
        openmp_enabled: bool,
    },
}

impl CompiledArtifact {
    /// Returns `true` when the compiled shared library was effectively linked with OpenMP.
    pub fn openmp_enabled(&self) -> bool {
        match self {
            Self::CachedPath { openmp_enabled, .. } | Self::InMemory { openmp_enabled, .. } => {
                *openmp_enabled
            }
        }
    }
}

/// Pure-Rust SHA-256 hasher (FIPS 180-4) with zero external crate dependencies.
#[derive(Debug, Clone)]
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        if blocks.is_empty() {
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: CPU support for SHA-NI, SSSE3, and SSE4.1 was checked above.
            unsafe {
                Self::compress_blocks_sha_ni(state, blocks);
            }
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
            // SAFETY: CPU support for BMI1 and BMI2 was checked above.
            unsafe {
                Self::compress_blocks_bmi2(state, blocks);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: CPU support for ARMv8 SHA2 instructions was checked above.
            unsafe {
                Self::compress_blocks_aarch64_sha2(state, blocks);
            }
            return;
        }
        Self::compress_blocks_scalar(state, blocks);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "bmi1,bmi2")]
    unsafe fn compress_blocks_bmi2(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        Self::compress_blocks_scalar_inner(state, blocks);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    unsafe fn compress_blocks_sha_ni(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86 as arch;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64 as arch;

        macro_rules! sha256_rounds4 {
            ($s0:expr, $s1:expr, $msg:expr, $k_off:expr) => {{
                let k_vec = arch::_mm_loadu_si128(Self::K.as_ptr().add($k_off).cast());
                let wk = arch::_mm_add_epi32($msg, k_vec);
                $s1 = arch::_mm_sha256rnds2_epu32($s1, $s0, wk);
                let wk = arch::_mm_shuffle_epi32(wk, 0x0E);
                $s0 = arch::_mm_sha256rnds2_epu32($s0, $s1, wk);
            }};
        }

        macro_rules! sha256_schedule {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                $m0 = arch::_mm_sha256msg1_epu32($m0, $m1);
                let tmp = arch::_mm_alignr_epi8($m3, $m2, 4);
                $m0 = arch::_mm_add_epi32($m0, tmp);
                $m0 = arch::_mm_sha256msg2_epu32($m0, $m3);
            }};
        }

        unsafe {
            let mut state0 = arch::_mm_set_epi32(
                state[0] as i32,
                state[1] as i32,
                state[4] as i32,
                state[5] as i32,
            );
            let mut state1 = arch::_mm_set_epi32(
                state[2] as i32,
                state[3] as i32,
                state[6] as i32,
                state[7] as i32,
            );
            let shuf_mask = arch::_mm_set_epi64x(
                0x0c0d_0e0f_0809_0a0b_u64 as i64,
                0x0405_0607_0001_0203_u64 as i64,
            );

            for block in blocks {
                let abef_save = state0;
                let cdgh_save = state1;

                let ptr = block.as_ptr();
                let mut m0 = arch::_mm_shuffle_epi8(arch::_mm_loadu_si128(ptr.cast()), shuf_mask);
                let mut m1 =
                    arch::_mm_shuffle_epi8(arch::_mm_loadu_si128(ptr.add(16).cast()), shuf_mask);
                let mut m2 =
                    arch::_mm_shuffle_epi8(arch::_mm_loadu_si128(ptr.add(32).cast()), shuf_mask);
                let mut m3 =
                    arch::_mm_shuffle_epi8(arch::_mm_loadu_si128(ptr.add(48).cast()), shuf_mask);

                // Rounds 0..16
                sha256_rounds4!(state0, state1, m0, 0);
                sha256_rounds4!(state0, state1, m1, 4);
                sha256_rounds4!(state0, state1, m2, 8);
                sha256_rounds4!(state0, state1, m3, 12);

                // Rounds 16..32
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(state0, state1, m0, 16);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(state0, state1, m1, 20);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(state0, state1, m2, 24);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(state0, state1, m3, 28);

                // Rounds 32..48
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(state0, state1, m0, 32);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(state0, state1, m1, 36);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(state0, state1, m2, 40);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(state0, state1, m3, 44);

                // Rounds 48..64
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(state0, state1, m0, 48);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(state0, state1, m1, 52);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(state0, state1, m2, 56);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(state0, state1, m3, 60);

                state0 = arch::_mm_add_epi32(state0, abef_save);
                state1 = arch::_mm_add_epi32(state1, cdgh_save);
            }

            let mut s0 = [0u32; 4];
            let mut s1 = [0u32; 4];
            arch::_mm_storeu_si128(s0.as_mut_ptr().cast(), state0);
            arch::_mm_storeu_si128(s1.as_mut_ptr().cast(), state1);
            state[0] = s0[3];
            state[1] = s0[2];
            state[2] = s1[3];
            state[3] = s1[2];
            state[4] = s0[1];
            state[5] = s0[0];
            state[6] = s1[1];
            state[7] = s1[0];
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "sha2")]
    unsafe fn compress_blocks_aarch64_sha2(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        use std::arch::aarch64 as arch;

        macro_rules! sha256_rounds4 {
            ($abcd:expr, $efgh:expr, $msg:expr, $k_off:expr) => {{
                let k_vec = arch::vld1q_u32(Self::K.as_ptr().add($k_off));
                let wk = arch::vaddq_u32($msg, k_vec);
                let prev = $abcd;
                $abcd = arch::vsha256hq_u32($abcd, $efgh, wk);
                $efgh = arch::vsha256h2q_u32($efgh, prev, wk);
            }};
        }

        macro_rules! sha256_schedule {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                $m0 = arch::vsha256su1q_u32(arch::vsha256su0q_u32($m0, $m1), $m2, $m3);
            }};
        }

        unsafe {
            let mut abcd = arch::vld1q_u32(state.as_ptr());
            let mut efgh = arch::vld1q_u32(state.as_ptr().add(4));

            for block in blocks {
                let abcd_save = abcd;
                let efgh_save = efgh;

                let ptr = block.as_ptr();
                #[cfg(target_endian = "little")]
                let (mut m0, mut m1, mut m2, mut m3) = (
                    arch::vreinterpretq_u32_u8(arch::vrev32q_u8(arch::vld1q_u8(ptr))),
                    arch::vreinterpretq_u32_u8(arch::vrev32q_u8(arch::vld1q_u8(ptr.add(16)))),
                    arch::vreinterpretq_u32_u8(arch::vrev32q_u8(arch::vld1q_u8(ptr.add(32)))),
                    arch::vreinterpretq_u32_u8(arch::vrev32q_u8(arch::vld1q_u8(ptr.add(48)))),
                );
                #[cfg(target_endian = "big")]
                let (mut m0, mut m1, mut m2, mut m3) = (
                    arch::vreinterpretq_u32_u8(arch::vld1q_u8(ptr)),
                    arch::vreinterpretq_u32_u8(arch::vld1q_u8(ptr.add(16))),
                    arch::vreinterpretq_u32_u8(arch::vld1q_u8(ptr.add(32))),
                    arch::vreinterpretq_u32_u8(arch::vld1q_u8(ptr.add(48))),
                );

                // Rounds 0..16
                sha256_rounds4!(abcd, efgh, m0, 0);
                sha256_rounds4!(abcd, efgh, m1, 4);
                sha256_rounds4!(abcd, efgh, m2, 8);
                sha256_rounds4!(abcd, efgh, m3, 12);

                // Rounds 16..32
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(abcd, efgh, m0, 16);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(abcd, efgh, m1, 20);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(abcd, efgh, m2, 24);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(abcd, efgh, m3, 28);

                // Rounds 32..48
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(abcd, efgh, m0, 32);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(abcd, efgh, m1, 36);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(abcd, efgh, m2, 40);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(abcd, efgh, m3, 44);

                // Rounds 48..64
                sha256_schedule!(m0, m1, m2, m3);
                sha256_rounds4!(abcd, efgh, m0, 48);
                sha256_schedule!(m1, m2, m3, m0);
                sha256_rounds4!(abcd, efgh, m1, 52);
                sha256_schedule!(m2, m3, m0, m1);
                sha256_rounds4!(abcd, efgh, m2, 56);
                sha256_schedule!(m3, m0, m1, m2);
                sha256_rounds4!(abcd, efgh, m3, 60);

                abcd = arch::vaddq_u32(abcd, abcd_save);
                efgh = arch::vaddq_u32(efgh, efgh_save);
            }

            arch::vst1q_u32(state.as_mut_ptr(), abcd);
            arch::vst1q_u32(state.as_mut_ptr().add(4), efgh);
        }
    }

    fn compress_blocks_scalar(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        Self::compress_blocks_scalar_inner(state, blocks);
    }

    #[inline(always)]
    fn compress_blocks_scalar_inner(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        macro_rules! round {
            ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr, $f:expr, $g:expr, $h:expr, $kw:expr) => {{
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let t1 = $h.wrapping_add(s1).wrapping_add(ch).wrapping_add($kw);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ ($c & ($a ^ $b));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(s0.wrapping_add(maj));
            }};
        }

        macro_rules! schedule_word_value {
            ($w:expr, $i:expr) => {{
                let w15 = $w[($i + 1) & 15];
                let w2 = $w[($i + 14) & 15];
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                $w[$i]
                    .wrapping_add(s0)
                    .wrapping_add($w[($i + 9) & 15])
                    .wrapping_add(s1)
            }};
        }

        macro_rules! schedule_word {
            ($w:expr, $i:expr) => {{
                let next = schedule_word_value!($w, $i);
                $w[$i] = next;
                next
            }};
        }

        macro_rules! rounds16_scheduled {
            (
                $a:expr, $b:expr, $c:expr, $d:expr, $e:expr, $f:expr, $g:expr, $h:expr,
                $w:expr, $base:expr, $tail_sched:ident
            ) => {{
                let w0 = schedule_word!($w, 0);
                round!(
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    Self::K[$base].wrapping_add(w0)
                );
                let w1 = schedule_word!($w, 1);
                round!(
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    Self::K[$base + 1].wrapping_add(w1)
                );
                let w2 = schedule_word!($w, 2);
                round!(
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    Self::K[$base + 2].wrapping_add(w2)
                );
                let w3 = schedule_word!($w, 3);
                round!(
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    Self::K[$base + 3].wrapping_add(w3)
                );
                let w4 = schedule_word!($w, 4);
                round!(
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    Self::K[$base + 4].wrapping_add(w4)
                );
                let w5 = schedule_word!($w, 5);
                round!(
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    Self::K[$base + 5].wrapping_add(w5)
                );
                let w6 = schedule_word!($w, 6);
                round!(
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    Self::K[$base + 6].wrapping_add(w6)
                );
                let w7 = schedule_word!($w, 7);
                round!(
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    Self::K[$base + 7].wrapping_add(w7)
                );
                let w8 = schedule_word!($w, 8);
                round!(
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    Self::K[$base + 8].wrapping_add(w8)
                );
                let w9 = schedule_word!($w, 9);
                round!(
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    Self::K[$base + 9].wrapping_add(w9)
                );
                let w10 = schedule_word!($w, 10);
                round!(
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    Self::K[$base + 10].wrapping_add(w10)
                );
                let w11 = schedule_word!($w, 11);
                round!(
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    $e,
                    Self::K[$base + 11].wrapping_add(w11)
                );
                let w12 = schedule_word!($w, 12);
                round!(
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    $d,
                    Self::K[$base + 12].wrapping_add(w12)
                );
                let w13 = schedule_word!($w, 13);
                round!(
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    $c,
                    Self::K[$base + 13].wrapping_add(w13)
                );
                let w14 = $tail_sched!($w, 14);
                round!(
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    $b,
                    Self::K[$base + 14].wrapping_add(w14)
                );
                let w15 = $tail_sched!($w, 15);
                round!(
                    $b,
                    $c,
                    $d,
                    $e,
                    $f,
                    $g,
                    $h,
                    $a,
                    Self::K[$base + 15].wrapping_add(w15)
                );
            }};
        }

        for block in blocks {
            let mut w = [0u32; 16];
            let (words, _) = block.as_chunks::<4>();
            for (word, &chunk) in w.iter_mut().zip(words.iter()) {
                *word = u32::from_be_bytes(chunk);
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

            // Rounds 0..16
            round!(a, b, c, d, e, f, g, h, Self::K[0].wrapping_add(w[0]));
            round!(h, a, b, c, d, e, f, g, Self::K[1].wrapping_add(w[1]));
            round!(g, h, a, b, c, d, e, f, Self::K[2].wrapping_add(w[2]));
            round!(f, g, h, a, b, c, d, e, Self::K[3].wrapping_add(w[3]));
            round!(e, f, g, h, a, b, c, d, Self::K[4].wrapping_add(w[4]));
            round!(d, e, f, g, h, a, b, c, Self::K[5].wrapping_add(w[5]));
            round!(c, d, e, f, g, h, a, b, Self::K[6].wrapping_add(w[6]));
            round!(b, c, d, e, f, g, h, a, Self::K[7].wrapping_add(w[7]));
            round!(a, b, c, d, e, f, g, h, Self::K[8].wrapping_add(w[8]));
            round!(h, a, b, c, d, e, f, g, Self::K[9].wrapping_add(w[9]));
            round!(g, h, a, b, c, d, e, f, Self::K[10].wrapping_add(w[10]));
            round!(f, g, h, a, b, c, d, e, Self::K[11].wrapping_add(w[11]));
            round!(e, f, g, h, a, b, c, d, Self::K[12].wrapping_add(w[12]));
            round!(d, e, f, g, h, a, b, c, Self::K[13].wrapping_add(w[13]));
            round!(c, d, e, f, g, h, a, b, Self::K[14].wrapping_add(w[14]));
            round!(b, c, d, e, f, g, h, a, Self::K[15].wrapping_add(w[15]));

            // Rounds 16..64 fully unrolled with compile-time K constants.
            rounds16_scheduled!(a, b, c, d, e, f, g, h, w, 16, schedule_word);
            rounds16_scheduled!(a, b, c, d, e, f, g, h, w, 32, schedule_word);
            rounds16_scheduled!(a, b, c, d, e, f, g, h, w, 48, schedule_word_value);

            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress_blocks(&mut self.state, std::slice::from_ref(&block));
                self.buf_len = 0;
            }
        }
        let (blocks, rem) = data.as_chunks::<64>();
        if !blocks.is_empty() {
            Self::compress_blocks(&mut self.state, blocks);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn update_len_prefixed(&mut self, tag: &[u8], bytes: &[u8]) {
        self.update(&(tag.len() as u64).to_le_bytes());
        self.update(tag);
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress_blocks(&mut self.state, std::slice::from_ref(&block));
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress_blocks(&mut self.state, std::slice::from_ref(&block));

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

/// Precomputed SHA-256 hasher state covering the namespace, compiler/ABI/host metadata,
/// canonical IR, function symbols, and out-of-line `TensorStore` weights of an immutable
/// [`Module`].
///
/// Cloning and finalizing this digest with per-candidate [`TargetConfig`] and `extra_fields`
/// produces a cache key bit-for-bit identical to [`compute_artifact_cache_key`] without
/// re-hashing the module on every candidate schedule.
#[derive(Debug, Clone)]
pub struct ModuleArtifactDigest {
    hasher: Sha256,
}

impl ModuleArtifactDigest {
    /// Computes the reusable module-level SHA-256 digest prefix for `namespace` and `module`.
    pub fn new(namespace: &str, module: &Module) -> Self {
        let mut hasher = Sha256::new();
        hasher.update_len_prefixed(b"key_version", CACHE_KEY_VERSION.as_bytes());
        hasher.update_len_prefixed(b"ns", namespace.as_bytes());
        hasher.update_len_prefixed(b"compiler_version", env!("CARGO_PKG_VERSION").as_bytes());
        hasher.update_len_prefixed(
            b"abi_version",
            &crate::ffi::CASTFORGE_ABI_VERSION.to_le_bytes(),
        );
        let host_triple = current_host_triple();
        hasher.update_len_prefixed(b"host_triple", host_triple.as_bytes());

        match &module.name {
            Some(name) => hasher.update_len_prefixed(b"module_name", name.as_bytes()),
            None => hasher.update_len_prefixed(b"module_unnamed", b""),
        }
        hash_module_canonical(&mut hasher, module);

        for fn_id in module.functions() {
            let sym = module.ops[fn_id]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .unwrap_or("unnamed");
            hasher.update_len_prefixed(b"fn_sym", sym.as_bytes());
        }

        // Hash out-of-line weights in deterministic name order so weight updates invalidate cache.
        let mut tensor_entries: Vec<(&String, &crate::ir::TensorEntry)> =
            module.tensor_store.iter().collect();
        tensor_entries.sort_unstable_by_key(|(a, _)| *a);
        hasher.update_len_prefixed(
            b"tensor_count",
            &(tensor_entries.len() as u64).to_le_bytes(),
        );
        let mut ext_cache: ExternalFileCache<'_> = HashMap::new();
        for (name, entry) in tensor_entries {
            hasher.update_len_prefixed(b"t_name", name.as_bytes());
            hash_tensor_type(&mut hasher, &entry.ty);
            hash_tensor_backing(&mut hasher, &entry.backing, &mut ext_cache);
        }

        Self { hasher }
    }

    /// Finalizes a 64-character hex SHA-256 cache key by mixing `config` and `extra_fields` into
    /// a cheap clone of the precomputed module digest, using `config.uses_openmp_parallel()` as
    /// the effective OpenMP linkage state.
    pub fn finalize_key(&self, config: &TargetConfig, extra_fields: &[(&str, &str)]) -> String {
        self.finalize_key_with_openmp(config, config.uses_openmp_parallel(), extra_fields)
    }

    /// Finalizes a 64-character hex SHA-256 cache key by mixing `config`, the explicit effective
    /// `openmp_enabled` linkage state, and `extra_fields` into a cheap clone of the precomputed
    /// module digest.
    pub fn finalize_key_with_openmp(
        &self,
        config: &TargetConfig,
        openmp_enabled: bool,
        extra_fields: &[(&str, &str)],
    ) -> String {
        let mut hasher = self.hasher.clone();
        let normalized_cfg;
        let cfg_for_key = if openmp_enabled && config.intra_op_num_threads.is_some() {
            normalized_cfg = TargetConfig {
                intra_op_num_threads: None,
                ..*config
            };
            &normalized_cfg
        } else {
            config
        };
        let cfg_json =
            serde_json::to_string(cfg_for_key).unwrap_or_else(|_| format!("{cfg_for_key:?}"));
        hasher.update_len_prefixed(b"target_config", cfg_json.as_bytes());
        hasher.update_len_prefixed(b"openmp_enabled", if openmp_enabled { b"1" } else { b"0" });

        for (k, v) in extra_fields {
            hasher.update_len_prefixed(k.as_bytes(), v.as_bytes());
        }

        hasher.finalize_hex()
    }
}

/// Computes a deterministic 64-character hex SHA-256 cache key for a compiled native artifact.
///
/// Uses `config.uses_openmp_parallel()` as the effective OpenMP linkage state. To compute keys
/// for an explicit effective OpenMP state (for example, separating single-threaded fallback
/// binaries from OpenMP-linked builds), call [`compute_artifact_cache_key_with_openmp`].
pub fn compute_artifact_cache_key(
    namespace: &str,
    module: &Module,
    config: &TargetConfig,
    extra_fields: &[(&str, &str)],
) -> String {
    compute_artifact_cache_key_with_openmp(
        namespace,
        module,
        config,
        config.uses_openmp_parallel(),
        extra_fields,
    )
}

/// Computes a deterministic 64-character hex SHA-256 cache key for a compiled native artifact,
/// incorporating the effective `openmp_enabled` linkage state.
///
/// The key incorporates:
/// - Cache-key schema version (`"v2"`)
/// - `namespace` (e.g. `"native-c"` or `"jit-bench"`)
/// - Direct canonical IR stream (blocks, argument types, op dialects/names, canonical SSA operand
///   indices, result types, sorted attributes including `sym_name` and resource references, and
///   nested regions)
/// - Module name and all `func.func` `sym_name`s
/// - Out-of-line `TensorStore` weights (sorted by name, including dtype, shape, chunked in-memory
///   data, full streamed external slices up to 64 MiB, and metadata plus head/mid/tail samples
///   above 64 MiB)
/// - Canonical `TargetConfig`
/// - Effective OpenMP linkage state (`openmp_enabled`)
/// - Host target triple (`current_host_triple`)
/// - CastForge compiler version (`CARGO_PKG_VERSION`)
/// - CastForge ABI version (`CASTFORGE_ABI_VERSION`)
/// - Arbitrary artifact-specific discriminator key/value pairs (`extra_fields`)
pub fn compute_artifact_cache_key_with_openmp(
    namespace: &str,
    module: &Module,
    config: &TargetConfig,
    openmp_enabled: bool,
    extra_fields: &[(&str, &str)],
) -> String {
    ModuleArtifactDigest::new(namespace, module).finalize_key_with_openmp(
        config,
        openmp_enabled,
        extra_fields,
    )
}

type ExternalFileCache<'a> = HashMap<&'a Path, (Option<fs::Metadata>, Option<fs::File>)>;

fn hash_module_canonical(hasher: &mut Sha256, module: &Module) {
    let mut val_map: HashMap<ValueId, u64> = HashMap::with_capacity(module.values.len());
    hash_region_canonical(hasher, module, module.root_region, &mut val_map);
}

fn hash_region_canonical(
    hasher: &mut Sha256,
    module: &Module,
    region_id: RegionId,
    val_map: &mut HashMap<ValueId, u64>,
) {
    let Some(region) = module.regions.get(region_id) else {
        hasher.update_len_prefixed(b"reg_missing", b"");
        return;
    };
    hasher.update_len_prefixed(b"reg_blocks", &(region.blocks.len() as u64).to_le_bytes());
    for &block_id in &region.blocks {
        let Some(block) = module.blocks.get(block_id) else {
            hasher.update_len_prefixed(b"blk_missing", b"");
            continue;
        };
        match &block.label {
            Some(lbl) => hasher.update_len_prefixed(b"blk_label", lbl.as_bytes()),
            None => hasher.update_len_prefixed(b"blk_no_label", b""),
        }
        hasher.update_len_prefixed(b"blk_args", &(block.arguments.len() as u64).to_le_bytes());
        for &arg_val in &block.arguments {
            let next_idx = val_map.len() as u64;
            val_map.insert(arg_val, next_idx);
            if let Some(v) = module.values.get(arg_val) {
                hash_type(hasher, &v.ty);
            } else {
                hasher.update_len_prefixed(b"val_missing", b"");
            }
        }
        hasher.update_len_prefixed(b"blk_ops", &(block.ops.len() as u64).to_le_bytes());
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                hasher.update_len_prefixed(b"op_missing", b"");
                continue;
            };
            hasher.update_len_prefixed(b"op_dialect", op.name.dialect.as_bytes());
            hasher.update_len_prefixed(b"op_name", op.name.name.as_bytes());
            hasher.update_len_prefixed(b"op_operands", &(op.operands.len() as u64).to_le_bytes());
            for &operand in &op.operands {
                let canonical_idx = val_map.get(&operand).copied().unwrap_or(u64::MAX);
                hasher.update(&canonical_idx.to_le_bytes());
            }
            hasher.update_len_prefixed(b"op_results", &(op.results.len() as u64).to_le_bytes());
            for &res in &op.results {
                let next_idx = val_map.len() as u64;
                val_map.insert(res, next_idx);
                if let Some(v) = module.values.get(res) {
                    hash_type(hasher, &v.ty);
                } else {
                    hasher.update_len_prefixed(b"val_missing", b"");
                }
            }
            hasher.update_len_prefixed(b"op_attrs", &(op.attributes.len() as u64).to_le_bytes());
            if op.attributes.len() == 1 {
                if let Some((k, attr)) = op.attributes.iter().next() {
                    hasher.update_len_prefixed(b"attr_k", k.as_bytes());
                    hash_attribute(hasher, attr);
                }
            } else if !op.attributes.is_empty() {
                let mut attr_keys: Vec<&str> = op.attributes.keys().map(String::as_str).collect();
                attr_keys.sort_unstable();
                for k in attr_keys {
                    hasher.update_len_prefixed(b"attr_k", k.as_bytes());
                    if let Some(attr) = op.attributes.get(k) {
                        hash_attribute(hasher, attr);
                    }
                }
            }
            hasher.update_len_prefixed(b"op_regions", &(op.regions.len() as u64).to_le_bytes());
            for &child_reg in &op.regions {
                hash_region_canonical(hasher, module, child_reg, val_map);
            }
        }
    }
}

fn hash_dtype(hasher: &mut Sha256, dtype: &DType) {
    match dtype {
        DType::I1 => hasher.update_len_prefixed(b"dt", b"i1"),
        DType::I4 => hasher.update_len_prefixed(b"dt", b"i4"),
        DType::U4 => hasher.update_len_prefixed(b"dt", b"u4"),
        DType::I8 => hasher.update_len_prefixed(b"dt", b"i8"),
        DType::I16 => hasher.update_len_prefixed(b"dt", b"i16"),
        DType::I32 => hasher.update_len_prefixed(b"dt", b"i32"),
        DType::I64 => hasher.update_len_prefixed(b"dt", b"i64"),
        DType::U8 => hasher.update_len_prefixed(b"dt", b"u8"),
        DType::U16 => hasher.update_len_prefixed(b"dt", b"u16"),
        DType::U32 => hasher.update_len_prefixed(b"dt", b"u32"),
        DType::U64 => hasher.update_len_prefixed(b"dt", b"u64"),
        DType::F8E4M3FN => hasher.update_len_prefixed(b"dt", b"f8e4m3fn"),
        DType::F8E5M2 => hasher.update_len_prefixed(b"dt", b"f8e5m2"),
        DType::F16 => hasher.update_len_prefixed(b"dt", b"f16"),
        DType::BF16 => hasher.update_len_prefixed(b"dt", b"bf16"),
        DType::F32 => hasher.update_len_prefixed(b"dt", b"f32"),
        DType::F64 => hasher.update_len_prefixed(b"dt", b"f64"),
        DType::Index => hasher.update_len_prefixed(b"dt", b"index"),
        DType::QuantUniform {
            storage_type,
            expressed_type,
            scale,
            zero_point,
        } => {
            hasher.update_len_prefixed(b"dt", b"quant_uniform");
            hash_dtype(hasher, storage_type);
            hash_dtype(hasher, expressed_type);
            hasher.update_len_prefixed(b"qu_scale", scale.as_bytes());
            hasher.update_len_prefixed(b"qu_zp", &zero_point.to_le_bytes());
        }
    }
}

fn hash_dim(hasher: &mut Sha256, dim: &Dim) {
    match dim {
        Dim::Static(d) => hasher.update_len_prefixed(b"dim_s", &d.to_le_bytes()),
        Dim::Dynamic => hasher.update_len_prefixed(b"dim_d", b""),
        Dim::Symbolic(s) => hasher.update_len_prefixed(b"dim_sym", s.as_bytes()),
    }
}

fn hash_tensor_type(hasher: &mut Sha256, tt: &TensorType) {
    hasher.update_len_prefixed(b"tt_rank", &(tt.shape.len() as u64).to_le_bytes());
    for dim in &tt.shape {
        hash_dim(hasher, dim);
    }
    hash_dtype(hasher, &tt.dtype);
    match &tt.encoding {
        Some(enc) => hasher.update_len_prefixed(b"tt_enc", enc.as_bytes()),
        None => hasher.update_len_prefixed(b"tt_no_enc", b""),
    }
}

fn hash_type(hasher: &mut Sha256, ty: &Type) {
    match ty {
        Type::Tensor(tt) => {
            hasher.update_len_prefixed(b"ty", b"tensor");
            hash_tensor_type(hasher, tt);
        }
        Type::Scalar(dt) => {
            hasher.update_len_prefixed(b"ty", b"scalar");
            hash_dtype(hasher, dt);
        }
        Type::Tuple(items) => {
            hasher.update_len_prefixed(b"ty_tuple", &(items.len() as u64).to_le_bytes());
            for item in items {
                hash_type(hasher, item);
            }
        }
        Type::Function { inputs, results } => {
            hasher.update_len_prefixed(b"ty_fn_in", &(inputs.len() as u64).to_le_bytes());
            for inp in inputs {
                hash_type(hasher, inp);
            }
            hasher.update_len_prefixed(b"ty_fn_out", &(results.len() as u64).to_le_bytes());
            for res in results {
                hash_type(hasher, res);
            }
        }
        Type::Opaque(raw) => {
            hasher.update_len_prefixed(b"ty_opaque", raw.as_bytes());
        }
    }
}

fn hash_attribute(hasher: &mut Sha256, attr: &Attribute) {
    match attr {
        Attribute::Bool(b) => {
            hasher.update_len_prefixed(b"a_bool", &[u8::from(*b)]);
        }
        Attribute::Int(i) => {
            hasher.update_len_prefixed(b"a_int", &i.to_le_bytes());
        }
        Attribute::Float(f) => {
            hasher.update_len_prefixed(b"a_float", &f.to_bits().to_le_bytes());
        }
        Attribute::String(s) => {
            hasher.update_len_prefixed(b"a_str", s.as_bytes());
        }
        Attribute::SymbolRef(s) => {
            hasher.update_len_prefixed(b"a_sym", s.as_bytes());
        }
        Attribute::Type(ty) => {
            hasher.update_len_prefixed(b"a_ty", b"");
            hash_type(hasher, ty);
        }
        Attribute::Array(items) => {
            hasher.update_len_prefixed(b"a_arr", &(items.len() as u64).to_le_bytes());
            for item in items {
                hash_attribute(hasher, item);
            }
        }
        Attribute::DenseIntArray(vals) => {
            hasher.update_len_prefixed(b"a_i64_arr", &(vals.len() as u64).to_le_bytes());
            const I64_PER_CHUNK: usize = HASH_CHUNK_BYTES / 8;
            let mut buf = [0u8; HASH_CHUNK_BYTES];
            for chunk in vals.chunks(I64_PER_CHUNK) {
                let byte_len = chunk.len() * 8;
                let (slots, _) = buf[..byte_len].as_chunks_mut::<8>();
                for (dst, &v) in slots.iter_mut().zip(chunk.iter()) {
                    *dst = v.to_le_bytes();
                }
                hasher.update(&buf[..byte_len]);
            }
        }
        Attribute::DenseF64Array(vals) => {
            hasher.update_len_prefixed(b"a_f64_arr", &(vals.len() as u64).to_le_bytes());
            const F64_PER_CHUNK: usize = HASH_CHUNK_BYTES / 8;
            let mut buf = [0u8; HASH_CHUNK_BYTES];
            for chunk in vals.chunks(F64_PER_CHUNK) {
                let byte_len = chunk.len() * 8;
                let (slots, _) = buf[..byte_len].as_chunks_mut::<8>();
                for (dst, &v) in slots.iter_mut().zip(chunk.iter()) {
                    *dst = v.to_bits().to_le_bytes();
                }
                hasher.update(&buf[..byte_len]);
            }
        }
        Attribute::DenseElements { ty, raw_literal } => {
            hasher.update_len_prefixed(b"a_dense", b"");
            hash_tensor_type(hasher, ty);
            hasher.update_len_prefixed(b"a_dense_lit", raw_literal.as_bytes());
        }
        Attribute::TensorRef { key, ty } => {
            hasher.update_len_prefixed(b"a_tref_key", key.as_bytes());
            hash_tensor_type(hasher, ty);
        }
        Attribute::Dictionary(map) => {
            hasher.update_len_prefixed(b"a_dict", &(map.len() as u64).to_le_bytes());
            if map.len() == 1 {
                if let Some((k, v)) = map.iter().next() {
                    hasher.update_len_prefixed(b"a_dict_k", k.as_bytes());
                    hash_attribute(hasher, v);
                }
            } else if !map.is_empty() {
                let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                keys.sort_unstable();
                for k in keys {
                    hasher.update_len_prefixed(b"a_dict_k", k.as_bytes());
                    if let Some(v) = map.get(k) {
                        hash_attribute(hasher, v);
                    }
                }
            }
        }
        Attribute::Opaque(raw) => {
            hasher.update_len_prefixed(b"a_opaque", raw.as_bytes());
        }
    }
}

fn hash_tensor_backing<'a>(
    hasher: &mut Sha256,
    backing: &'a crate::ir::TensorBacking,
    ext_cache: &mut ExternalFileCache<'a>,
) {
    use crate::ir::{GgmlBlockStorage, TensorBacking};
    match backing {
        TensorBacking::InMemory(bytes) => {
            hasher.update_len_prefixed(b"backing_mem", bytes);
        }
        TensorBacking::F32Data(vals) => {
            hasher.update_len_prefixed(b"backing_f32_len", &(vals.len() as u64).to_le_bytes());
            const F32_PER_CHUNK: usize = HASH_CHUNK_BYTES / 4;
            let mut buf = [0u8; HASH_CHUNK_BYTES];
            for chunk in vals.chunks(F32_PER_CHUNK) {
                let byte_len = chunk.len() * 4;
                let (slots, _) = buf[..byte_len].as_chunks_mut::<4>();
                for (dst, &v) in slots.iter_mut().zip(chunk.iter()) {
                    *dst = v.to_bits().to_le_bytes();
                }
                hasher.update(&buf[..byte_len]);
            }
        }
        TensorBacking::SplatF32(v) => {
            hasher.update_len_prefixed(b"backing_splat", &v.to_bits().to_le_bytes());
        }
        TensorBacking::QuantizedI8 {
            data,
            scale,
            zero_point,
        } => {
            hasher.update_len_prefixed(b"backing_qi8_scale", &scale.to_bits().to_le_bytes());
            hasher.update_len_prefixed(b"backing_qi8_zp", &zero_point.to_le_bytes());
            hasher.update_len_prefixed(b"backing_qi8_len", &(data.len() as u64).to_le_bytes());
            let mut buf = [0u8; HASH_CHUNK_BYTES];
            for chunk in data.chunks(HASH_CHUNK_BYTES) {
                for (dst, &x) in buf.iter_mut().zip(chunk.iter()) {
                    *dst = x as u8;
                }
                hasher.update(&buf[..chunk.len()]);
            }
        }
        TensorBacking::QuantizedBlocks { ggml_type, storage } => {
            let tag = format!("{ggml_type:?}");
            hasher.update_len_prefixed(b"backing_qblk_ty", tag.as_bytes());
            match storage {
                GgmlBlockStorage::InMemory(bytes) => {
                    hasher.update_len_prefixed(b"backing_qblk_mem", bytes);
                }
                GgmlBlockStorage::ExternalFile {
                    path,
                    offset,
                    length,
                } => {
                    hash_external_file_ref(
                        hasher,
                        b"backing_qblk",
                        path.as_path(),
                        *offset,
                        *length,
                        ext_cache,
                    );
                }
            }
        }
        TensorBacking::ExternalFile {
            path,
            offset,
            length,
        } => {
            hash_external_file_ref(
                hasher,
                b"backing_ext",
                path.as_path(),
                *offset,
                *length,
                ext_cache,
            );
        }
        TensorBacking::Symbolic => {
            hasher.update_len_prefixed(b"backing_sym", b"1");
        }
    }
}

fn read_file_sample(f: &mut fs::File, offset: u64, buf: &mut [u8]) -> Option<usize> {
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut total = 0usize;
    while total < buf.len() {
        match f.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(total)
}

fn hash_external_file_ref<'a>(
    hasher: &mut Sha256,
    tag: &[u8],
    path: &'a Path,
    offset: u64,
    length: u64,
    ext_cache: &mut ExternalFileCache<'a>,
) {
    hasher.update_len_prefixed(tag, path.to_string_lossy().as_bytes());
    hasher.update_len_prefixed(b"ext_off", &offset.to_le_bytes());
    hasher.update_len_prefixed(b"ext_len", &length.to_le_bytes());

    let (meta_opt, file_opt) = ext_cache
        .entry(path)
        .or_insert_with(|| (fs::metadata(path).ok(), fs::File::open(path).ok()));

    if let Some(meta) = meta_opt.as_ref() {
        hasher.update_len_prefixed(b"ext_file_len", &meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified()
            && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
        {
            hasher.update_len_prefixed(b"ext_mtime_s", &dur.as_secs().to_le_bytes());
            hasher.update_len_prefixed(b"ext_mtime_ns", &dur.subsec_nanos().to_le_bytes());
        } else {
            hasher.update_len_prefixed(b"ext_no_mtime", b"");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            hasher.update_len_prefixed(b"ext_dev", &meta.dev().to_le_bytes());
            hasher.update_len_prefixed(b"ext_ino", &meta.ino().to_le_bytes());
            hasher.update_len_prefixed(b"ext_ctime_s", &meta.ctime().to_le_bytes());
            hasher.update_len_prefixed(b"ext_ctime_ns", &meta.ctime_nsec().to_le_bytes());
        }
    } else {
        hasher.update_len_prefixed(b"ext_no_meta", b"");
    }

    if length == 0 {
        return;
    }

    let Some(f) = file_opt.as_mut() else {
        hasher.update_len_prefixed(b"ext_io_err", b"open");
        return;
    };

    if length <= MAX_EXTERNAL_HASH_SLICE_BYTES {
        if f.seek(SeekFrom::Start(offset)).is_err() {
            hasher.update_len_prefixed(b"ext_io_err", b"seek");
            return;
        }
        let mut buf = [0u8; FULL_EXTERNAL_HASH_CHUNK_BYTES];
        let mut remaining = length;
        hasher.update_len_prefixed(b"ext_full_data", &length.to_le_bytes());
        while remaining > 0 {
            let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
            match f.read(&mut buf[..want]) {
                Ok(0) => {
                    hasher.update_len_prefixed(b"ext_io_err", b"eof");
                    break;
                }
                Ok(n) => {
                    hasher.update(&buf[..n]);
                    remaining = remaining.saturating_sub(n as u64);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    hasher.update_len_prefixed(b"ext_io_err", b"read");
                    break;
                }
            }
        }
        return;
    }

    // For multi-gigabyte slices exceeding MAX_EXTERNAL_HASH_SLICE_BYTES, hash bounded
    // head, middle, and tail samples alongside file metadata and inode/ctime fingerprints.
    let mut buf = [0u8; EXTERNAL_SAMPLE_BYTES];
    let head_len =
        usize::try_from(length.min(EXTERNAL_SAMPLE_BYTES as u64)).unwrap_or(EXTERNAL_SAMPLE_BYTES);
    match read_file_sample(f, offset, &mut buf[..head_len]) {
        Some(n) => hasher.update_len_prefixed(b"ext_head", &buf[..n]),
        None => hasher.update_len_prefixed(b"ext_io_err", b"head"),
    }

    let remaining = length.saturating_sub(head_len as u64);
    let tail_len = usize::try_from(remaining.min(EXTERNAL_SAMPLE_BYTES as u64))
        .unwrap_or(EXTERNAL_SAMPLE_BYTES);
    if tail_len > 0 {
        let mid_rem = remaining.saturating_sub(tail_len as u64);
        if mid_rem > 0 {
            let mid_len = usize::try_from(mid_rem.min(EXTERNAL_SAMPLE_BYTES as u64))
                .unwrap_or(EXTERNAL_SAMPLE_BYTES);
            let mid_off = offset
                .saturating_add(length / 2)
                .saturating_sub((mid_len / 2) as u64);
            match read_file_sample(f, mid_off, &mut buf[..mid_len]) {
                Some(n) => hasher.update_len_prefixed(b"ext_mid", &buf[..n]),
                None => hasher.update_len_prefixed(b"ext_io_err", b"mid"),
            }
        }
        if let Some(tail_off) = offset.checked_add(length - tail_len as u64) {
            match read_file_sample(f, tail_off, &mut buf[..tail_len]) {
                Some(n) => hasher.update_len_prefixed(b"ext_tail", &buf[..n]),
                None => hasher.update_len_prefixed(b"ext_io_err", b"tail"),
            }
        }
    }
}

/// Companion integrity sidecar stored alongside every cached artifact (`<key>.<ext>.sha256`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct IntegritySidecar {
    byte_len: u64,
    sha256: String,
}

/// Read-only health and disk-usage summary returned by [`DiskArtifactCache::inspect`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskCacheReport {
    /// Root directory of the inspected cache.
    pub cache_dir: PathBuf,
    /// Whether the cache directory currently exists on disk.
    pub exists: bool,
    /// Number of valid cached binary entries.
    pub entry_count: usize,
    /// Total bytes occupied by cached binaries, sidecars, and leftover temp files.
    pub total_bytes: u64,
    /// Total bytes occupied by integrity sidecar files.
    pub sidecar_bytes: u64,
    /// Number of cached binary entries failing size, magic, or SHA-256 verification.
    pub corrupt_entries: usize,
    /// Number of `.sha256` sidecar files without a corresponding cached binary.
    pub orphan_sidecars: usize,
    /// Number of leftover `.tmp.*` temporary files in the cache directory.
    pub orphan_temp_files: usize,
}

impl DiskCacheReport {
    /// Returns the total number of corrupt or orphaned files detected in the cache directory.
    pub fn problem_count(&self) -> usize {
        self.corrupt_entries + self.orphan_sidecars + self.orphan_temp_files
    }
}

/// Summary of entries and bytes removed by [`DiskArtifactCache::clear`] or
/// [`DiskArtifactCache::prune`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskCacheCleanReport {
    /// Number of cache entries removed.
    pub removed_entries: usize,
    /// Total number of individual files (binaries, sidecars, and temp files) removed.
    pub removed_files: usize,
    /// Total bytes freed on disk.
    pub freed_bytes: u64,
}

struct CacheRootFile {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

impl CacheRootFile {
    fn mtime_or_epoch(&self) -> SystemTime {
        self.modified.unwrap_or(UNIX_EPOCH)
    }
}

#[derive(Default)]
struct CacheRootInventory {
    artifacts: HashMap<(String, String), CacheRootFile>,
    sidecars: HashMap<(String, String), CacheRootFile>,
    temp_files: Vec<CacheRootFile>,
    lock_files: Vec<CacheRootFile>,
    toolchain_markers: Vec<CacheRootFile>,
}

fn is_known_cache_artifact_ext(ext: &str) -> bool {
    matches!(ext, "so" | "o" | "a" | "bench" | "dylib" | "dll" | "exe")
}

/// Returns `true` if `bytes` begins with a recognized platform binary or archive magic header
/// for `ext` (ELF, Mach-O 32/64/Fat, PE, or Unix `ar` archive for `.a`).
pub fn has_valid_binary_magic(ext: &str, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if ext == "a" {
        return bytes.starts_with(b"!<arch>\n");
    }
    // ELF (Linux / BSD / etc.)
    if bytes.starts_with(b"\x7fELF") {
        return true;
    }
    // Mach-O 32-bit, 64-bit, and Universal/Fat (big & little endian)
    if bytes.len() >= 4 {
        let head = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if matches!(
            head,
            [0xfe, 0xed, 0xfa, 0xce]
                | [0xce, 0xfa, 0xed, 0xfe]
                | [0xfe, 0xed, 0xfa, 0xcf]
                | [0xcf, 0xfa, 0xed, 0xfe]
                | [0xca, 0xfe, 0xba, 0xbe]
                | [0xbe, 0xba, 0xfe, 0xca]
                | [0xca, 0xfe, 0xba, 0xbf]
                | [0xbf, 0xba, 0xfe, 0xca]
        ) {
            return true;
        }
    }
    // Windows COFF object files (.o / .obj) start with the 2-byte Machine field (no MZ header).
    if matches!(ext, "o" | "obj")
        && bytes.len() >= 20
        && matches!(
            [bytes[0], bytes[1]],
            [0x64, 0x86] | [0x4c, 0x01] | [0x64, 0xaa]
        )
    {
        return true;
    }
    // PE / MZ (Windows)
    bytes.starts_with(b"MZ")
}

fn parse_sidecar_filename(name: &str) -> Option<(String, String)> {
    let base = name.strip_suffix(".sha256")?;
    let (key, ext) = base.rsplit_once('.')?;
    (validate_cache_key(key).is_ok()
        && validate_cache_ext(ext).is_ok()
        && ext != INTEGRITY_SIDECAR_EXT)
        .then(|| (key.to_string(), ext.to_string()))
}

fn parse_artifact_filename(name: &str) -> Option<(String, String)> {
    if name.starts_with('.') {
        return None;
    }
    let (key, ext) = name.rsplit_once('.')?;
    (validate_cache_key(key).is_ok()
        && validate_cache_ext(ext).is_ok()
        && ext != INTEGRITY_SIDECAR_EXT)
        .then(|| (key.to_string(), ext.to_string()))
}

fn remove_regular_file_if_present(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => {
            let len = meta.len();
            match fs::remove_file(path) {
                Ok(()) => Ok(Some(len)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e)
                    .with_context(|| format!("Failed to remove cached file `{}`", path.display())),
            }
        }
        Ok(_) => Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => {
            Err(e).with_context(|| format!("Failed to stat cached file `{}`", path.display()))
        }
    }
}

#[cfg(unix)]
fn current_euid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid(2)` is a thread-safe POSIX syscall with no preconditions.
    unsafe { geteuid() }
}

#[cfg(unix)]
fn validate_root_dir_metadata(root: &Path, meta: &fs::Metadata) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        bail!(
            "Refusing to use non-directory or symlinked disk cache path `{}`",
            root.display()
        );
    }
    let euid = current_euid();
    if meta.uid() != euid {
        bail!(
            "Refusing to use disk cache directory `{}` owned by uid {} (expected uid {euid})",
            root.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "Refusing to use group- or world-writable disk cache directory `{}` \
             (mode {mode:04o}; expected no group/other write bits — run `chmod 700 {}`)",
            root.display(),
            root.display()
        );
    }
    Ok(())
}

fn open_regular_file(path: &Path) -> std::io::Result<(fs::File, fs::Metadata)> {
    let lmeta = fs::symlink_metadata(path)?;
    if !lmeta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing to read non-regular or symlinked file",
        ));
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "s390x"
        )
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0x20000); // O_NOFOLLOW
    }
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0x10000); // O_NOFOLLOW
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0x0100); // O_NOFOLLOW
    }

    let file = opts.open(path)?;
    let fmeta = file.metadata()?;
    if !fmeta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "opened file is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if lmeta.dev() != fmeta.dev() || lmeta.ino() != fmeta.ino() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "file changed identity during open",
            ));
        }
    }
    Ok((file, fmeta))
}

pub(crate) fn read_regular_file_bounded(
    path: &Path,
    max_bytes: Option<u64>,
) -> std::io::Result<Vec<u8>> {
    let (mut file, fmeta) = open_regular_file(path)?;

    if let Some(cap) = max_bytes {
        if fmeta.len() > cap {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cache metadata file exceeds size limit",
            ));
        }
        let mut buf = Vec::with_capacity((fmeta.len().min(cap)) as usize);
        file.take(cap.saturating_add(1)).read_to_end(&mut buf)?;
        if buf.len() as u64 > cap {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cache metadata file exceeds size limit",
            ));
        }
        return Ok(buf);
    }

    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

fn verify_regular_file_magic(path: &Path, ext: &str, expected_len: u64) -> std::io::Result<bool> {
    let (mut file, fmeta) = open_regular_file(path)?;
    if fmeta.len() != expected_len || expected_len == 0 {
        return Ok(false);
    }
    let mut header = [0u8; BINARY_MAGIC_PROBE_BYTES];
    let mut filled = 0usize;
    while filled < header.len() {
        match file.read(&mut header[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(has_valid_binary_magic(ext, &header[..filled]))
}

fn verify_regular_file_streaming(
    path: &Path,
    ext: &str,
    expected_len: u64,
    expected_sha256: &str,
) -> std::io::Result<bool> {
    #[cfg(test)]
    STREAMING_VERIFY_CALLS.with(|c| c.set(c.get().saturating_add(1)));

    let (file, fmeta) = open_regular_file(path)?;
    if fmeta.len() != expected_len || expected_len == 0 {
        return Ok(false);
    }

    let mut reader = file.take(expected_len.saturating_add(1));
    let mut buf = [0u8; STREAM_HASH_CHUNK_BYTES];
    let mut header = [0u8; BINARY_MAGIC_PROBE_BYTES];
    let mut header_len = 0usize;
    let mut magic_checked = false;
    let mut total_read = 0u64;
    let mut hasher = Sha256::new();

    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        total_read = total_read.saturating_add(n as u64);
        if total_read > expected_len {
            return Ok(false);
        }
        if !magic_checked {
            let take = (header.len() - header_len).min(n);
            header[header_len..header_len + take].copy_from_slice(&buf[..take]);
            header_len += take;
            if header_len == header.len() {
                if !has_valid_binary_magic(ext, &header) {
                    return Ok(false);
                }
                magic_checked = true;
            }
        }
        hasher.update(&buf[..n]);
    }

    if total_read != expected_len {
        return Ok(false);
    }
    if !magic_checked && !has_valid_binary_magic(ext, &header[..header_len]) {
        return Ok(false);
    }
    Ok(hasher.finalize_hex().eq_ignore_ascii_case(expected_sha256))
}

fn read_and_validate_sidecar(sidecar_path: &Path, expected_len: u64) -> Option<IntegritySidecar> {
    let raw_bytes =
        read_regular_file_bounded(sidecar_path, Some(MAX_INTEGRITY_SIDECAR_BYTES)).ok()?;
    let raw = std::str::from_utf8(&raw_bytes).ok()?;
    let sidecar: IntegritySidecar = serde_json::from_str(raw).ok()?;
    if sidecar.byte_len == 0 || sidecar.byte_len != expected_len {
        return None;
    }
    if sidecar.sha256.len() != 64 || !sidecar.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(sidecar)
}

fn is_fresh_lock_file(lock_path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(lock_path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    let Ok(mtime) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(mtime)
        .unwrap_or(Duration::ZERO)
        < STALE_LOCK_FILE_MAX_AGE
}

struct CacheKeyLock {
    path: PathBuf,
}

impl CacheKeyLock {
    fn lock_path(root: &Path, key: &str, ext: &str) -> PathBuf {
        root.join(format!(".lock.{key}.{ext}"))
    }

    fn acquire(root: &Path, key: &str, ext: &str) -> Result<Self> {
        let path = Self::lock_path(root, key, ext);
        for _ in 0..KEY_LOCK_MAX_RETRIES {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    let _ = write!(f, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !is_fresh_lock_file(&path) {
                        let _ = remove_regular_file_if_present(&path);
                        continue;
                    }
                    std::thread::sleep(KEY_LOCK_RETRY_SLEEP);
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("Failed to acquire disk cache lock `{}`", path.display())
                    });
                }
            }
        }
        bail!("Timed out waiting for disk cache lock `{}`", path.display());
    }

    fn try_acquire(root: &Path, key: &str, ext: &str) -> Option<Self> {
        let path = Self::lock_path(root, key, ext);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                let _ = write!(f, "{}", std::process::id());
                Some(Self { path })
            }
            Err(_) => None,
        }
    }
}

impl Drop for CacheKeyLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn touch_file_mtime_best_effort(path: &Path) {
    #[cfg(unix)]
    {
        if let Ok((file, _)) = open_regular_file(path) {
            let _ = file.set_modified(SystemTime::now());
        }
    }
    #[cfg(not(unix))]
    {
        if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file())
            && let Ok(file) = OpenOptions::new().write(true).open(path)
        {
            let _ = file.set_modified(SystemTime::now());
        }
    }
}

/// Content-addressed persistent disk cache storing compiled native binaries with atomic writes
/// and companion SHA-256 integrity sidecars.
#[derive(Debug, Clone)]
pub struct DiskArtifactCache {
    root: PathBuf,
    max_bytes: Option<u64>,
    eviction_state: Arc<WriteEvictionState>,
}

impl DiskArtifactCache {
    /// Creates a [`DiskArtifactCache`] rooted at `root`, using [`resolve_cache_max_bytes`] for
    /// automatic LRU eviction on writes.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let eviction_state = eviction_state_for_root(&root);
        Self {
            root,
            max_bytes: resolve_cache_max_bytes(),
            eviction_state,
        }
    }

    /// Overrides the automatic LRU eviction byte cap (`None` disables automatic eviction).
    pub fn with_max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Returns the configured maximum byte cap for automatic LRU eviction (`None` = unlimited).
    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    /// Returns the cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the deterministic path for an artifact with `key` and extension `ext`.
    pub fn artifact_path(&self, key: &str, ext: &str) -> PathBuf {
        self.root.join(format!("{key}.{ext}"))
    }

    /// Returns the deterministic integrity sidecar path (`<root>/<key>.<ext>.sha256`).
    pub fn sidecar_path(&self, key: &str, ext: &str) -> PathBuf {
        self.root
            .join(format!("{key}.{ext}.{INTEGRITY_SIDECAR_EXT}"))
    }

    fn toolchain_version_path(&self, compiler: &str) -> PathBuf {
        let tag = sha256_hex(compiler.trim().as_bytes());
        self.root.join(format!(".toolchain.{}.version", &tag[..16]))
    }

    /// Resolves the compiler version fingerprint for cache keying: always prefers the live
    /// `<compiler> --version` probe (so toolchain upgrades immediately invalidate stale entries),
    /// and falls back to the last recorded toolchain fingerprint in this cache directory only when
    /// `compiler` is unavailable in `PATH` (e.g. a pre-warmed runtime container).
    pub fn resolve_compiler_version(&self, compiler: &str) -> String {
        if let Some(live) = try_compiler_version_fingerprint(compiler) {
            return live;
        }
        let marker = self.toolchain_version_path(compiler);
        if let Ok(raw_bytes) = read_regular_file_bounded(&marker, Some(MAX_INTEGRITY_SIDECAR_BYTES))
            && let Ok(raw) = std::str::from_utf8(&raw_bytes)
        {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        compiler_version_fingerprint(compiler)
    }

    /// Atomically records the live `version` fingerprint for `compiler` inside this cache
    /// directory so subsequent `PATH`-less warm runs can look up the matching cache key.
    pub fn record_compiler_version(&self, compiler: &str, version: &str) {
        let trimmed = version.trim();
        if trimmed.is_empty() || trimmed.starts_with("unavailable:") {
            return;
        }
        if self.ensure_root_dir().is_err() {
            return;
        }
        let marker = self.toolchain_version_path(compiler);
        let tag = sha256_hex(compiler.trim().as_bytes());
        let _ = self.write_atomic_file(
            &tag[..16],
            "toolchain",
            &marker,
            trimmed.as_bytes(),
            false,
            false,
        );
    }

    /// Validates `key` and `ext` against path traversal and returns the artifact path.
    pub fn validated_artifact_path(&self, key: &str, ext: &str) -> Result<PathBuf> {
        validate_cache_key(key)?;
        validate_cache_ext(ext)?;
        Ok(self.root.join(format!("{key}.{ext}")))
    }

    /// Validates `key` and `ext` against path traversal and returns the integrity sidecar path.
    pub fn validated_sidecar_path(&self, key: &str, ext: &str) -> Result<PathBuf> {
        validate_cache_key(key)?;
        validate_cache_ext(ext)?;
        Ok(self
            .root
            .join(format!("{key}.{ext}.{INTEGRITY_SIDECAR_EXT}")))
    }

    /// Safely removes the cached artifact `<key>.<ext>` and its companion integrity sidecar
    /// without failing when either file is already absent. Never deletes symlinks or directories.
    pub fn evict(&self, key: &str, ext: &str) -> Result<()> {
        if !self.validate_existing_root_dir_if_present()? {
            return Ok(());
        }
        let artifact = self.validated_artifact_path(key, ext)?;
        let sidecar = self.validated_sidecar_path(key, ext)?;
        let mut freed = 0u64;
        if let Some(n) = remove_regular_file_if_present(&artifact)? {
            freed = freed.saturating_add(n);
        }
        if let Some(n) = remove_regular_file_if_present(&sidecar)? {
            freed = freed.saturating_add(n);
        }
        self.eviction_state.subtract_bytes(freed);
        Ok(())
    }

    /// Safely evicts a cached artifact and its companion integrity sidecar given the artifact's
    /// full file path (e.g. from [`CompiledArtifact::CachedPath`]).
    pub fn evict_path(path: &Path) -> Result<()> {
        let Some(parent) = path.parent() else {
            bail!(
                "Cannot evict cached artifact `{}` without a parent directory",
                path.display()
            );
        };
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            bail!(
                "Cannot evict cached artifact `{}` with non-UTF-8 file name",
                path.display()
            );
        };
        let Some((key, ext)) = parse_artifact_filename(file_name) else {
            bail!(
                "Refusing to evict non-cache artifact path `{}`",
                path.display()
            );
        };
        if !is_known_cache_artifact_ext(&ext) {
            bail!(
                "Refusing to evict non-cache artifact path `{}`",
                path.display()
            );
        }
        Self::new(parent).evict(&key, &ext)
    }

    fn verify_entry_streaming_no_evict(&self, key: &str, ext: &str) -> Result<Option<PathBuf>> {
        if !self.validate_existing_root_dir_if_present()? {
            return Ok(None);
        }
        let path = self.validated_artifact_path(key, ext)?;
        let sidecar_path = self.validated_sidecar_path(key, ext)?;
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_file() => meta,
            Ok(_) => bail!(
                "Refusing to read non-regular or symlinked cached artifact `{}`",
                path.display()
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Failed to stat cached artifact `{}`", path.display())
                });
            }
        };

        if meta.len() == 0 {
            return Ok(None);
        }

        let Some(sidecar) = read_and_validate_sidecar(&sidecar_path, meta.len()) else {
            return Ok(None);
        };

        match verify_regular_file_streaming(&path, ext, sidecar.byte_len, &sidecar.sha256) {
            Ok(true) => Ok(Some(path)),
            Ok(false) => Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e)
                .with_context(|| format!("Failed to verify cached artifact `{}`", path.display())),
        }
    }

    fn verify_entry_path(&self, key: &str, ext: &str) -> Result<Option<PathBuf>> {
        if let Some(valid) = self.verify_entry_streaming_no_evict(key, ext)? {
            return Ok(Some(valid));
        }

        let lock_path = CacheKeyLock::lock_path(&self.root, key, ext);
        if is_fresh_lock_file(&lock_path) {
            return Ok(None);
        }
        let Some(_lock) = CacheKeyLock::try_acquire(&self.root, key, ext) else {
            return Ok(None);
        };
        if let Some(valid) = self.verify_entry_streaming_no_evict(key, ext)? {
            return Ok(Some(valid));
        }
        let path = self.validated_artifact_path(key, ext)?;
        if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
            let _ = self.evict(key, ext);
        }
        Ok(None)
    }

    fn read_verified_entry_no_evict(
        &self,
        key: &str,
        ext: &str,
    ) -> Result<Option<(PathBuf, Vec<u8>)>> {
        let path = self.validated_artifact_path(key, ext)?;
        let sidecar_path = self.validated_sidecar_path(key, ext)?;
        if !self.validate_existing_root_dir_if_present()? {
            return Ok(None);
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_file() => meta,
            Ok(_) => bail!(
                "Refusing to read non-regular or symlinked cached artifact `{}`",
                path.display()
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Failed to stat cached artifact `{}`", path.display())
                });
            }
        };

        if meta.len() == 0 {
            return Ok(None);
        }

        let Some(sidecar) = read_and_validate_sidecar(&sidecar_path, meta.len()) else {
            return Ok(None);
        };

        let bytes = match read_regular_file_bounded(&path, None) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Failed to read cached artifact `{}`", path.display())
                });
            }
        };

        if bytes.len() as u64 != sidecar.byte_len
            || !has_valid_binary_magic(ext, &bytes)
            || !sha256_hex(&bytes).eq_ignore_ascii_case(&sidecar.sha256)
        {
            return Ok(None);
        }

        Ok(Some((path, bytes)))
    }

    fn verify_and_read_entry(&self, key: &str, ext: &str) -> Result<Option<(PathBuf, Vec<u8>)>> {
        if let Some(valid) = self.read_verified_entry_no_evict(key, ext)? {
            return Ok(Some(valid));
        }

        // Only evict when no writer currently holds the per-key lock; re-verify under the lock
        // so we never delete an in-flight or just-committed concurrent write.
        let lock_path = CacheKeyLock::lock_path(&self.root, key, ext);
        if is_fresh_lock_file(&lock_path) {
            return Ok(None);
        }
        let Some(_lock) = CacheKeyLock::try_acquire(&self.root, key, ext) else {
            return Ok(None);
        };
        if let Some(valid) = self.read_verified_entry_no_evict(key, ext)? {
            return Ok(Some(valid));
        }
        let path = self.validated_artifact_path(key, ext)?;
        if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
            let _ = self.evict(key, ext);
        }
        Ok(None)
    }

    /// Returns the path to a cached artifact if it exists as a regular non-symlink file and
    /// passes size, binary magic header, and streaming sidecar SHA-256 verification. Corrupt
    /// regular entries are evicted and reported as a cache miss (`None`).
    #[deprecated(
        note = "use get_bytes() and stage verified bytes in a private temp dir before execution"
    )]
    pub fn get_path(&self, key: &str, ext: &str) -> Option<PathBuf> {
        self.verify_entry_path(key, ext).ok().flatten()
    }

    /// Reads cached artifact bytes if present as a regular non-symlink file on disk and valid
    /// against its companion integrity sidecar. Corrupt regular entries are evicted and reported
    /// as a cache miss (`Ok(None)`). Refreshes the artifact file's `mtime` on hits so automatic
    /// eviction follows LRU order.
    pub fn get_bytes(&self, key: &str, ext: &str) -> Result<Option<Vec<u8>>> {
        let Some((path, bytes)) = self.verify_and_read_entry(key, ext)? else {
            return Ok(None);
        };
        touch_file_mtime_best_effort(&path);
        Ok(Some(bytes))
    }

    /// Validates an existing cache root directory on Unix, rejecting symlinks, non-directories,
    /// directories owned by another UID, and group/world-writable directories.
    /// Returns `Ok(true)` if the directory exists and is safe, or `Ok(false)` if absent.
    pub fn validate_existing_root_dir_if_present(&self) -> Result<bool> {
        #[cfg(unix)]
        {
            match fs::symlink_metadata(&self.root) {
                Ok(meta) => {
                    validate_root_dir_metadata(&self.root, &meta)?;
                    Ok(true)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(e) => Err(e).with_context(|| {
                    format!(
                        "Failed to stat disk cache directory `{}`",
                        self.root.display()
                    )
                }),
            }
        }
        #[cfg(not(unix))]
        {
            Ok(self.root.exists())
        }
    }

    fn ensure_root_dir(&self) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            if self.validate_existing_root_dir_if_present()? {
                return Ok(());
            }
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&self.root)
                .with_context(|| {
                    format!(
                        "Failed to create disk cache directory `{}`",
                        self.root.display()
                    )
                })?;
            let meta = fs::symlink_metadata(&self.root).with_context(|| {
                format!(
                    "Failed to stat disk cache directory `{}`",
                    self.root.display()
                )
            })?;
            validate_root_dir_metadata(&self.root, &meta)?;
        }
        #[cfg(not(unix))]
        fs::create_dir_all(&self.root).with_context(|| {
            format!(
                "Failed to create disk cache directory `{}`",
                self.root.display()
            )
        })?;
        Ok(())
    }

    fn write_atomic_file(
        &self,
        key: &str,
        tmp_suffix: &str,
        final_path: &Path,
        bytes: &[u8],
        executable: bool,
        sync: bool,
    ) -> Result<()> {
        let pid = std::process::id();
        let (tmp_path, mut file) = loop {
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = self
                .root
                .join(format!(".tmp.{key}.{pid}.{seq}.{tmp_suffix}"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => break (candidate, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("Failed to create temp cache file `{}`", candidate.display())
                    });
                }
            }
        };

        let write_result = (|| -> Result<()> {
            file.write_all(bytes)?;
            if sync {
                file.sync_all()?;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = if executable { 0o700 } else { 0o600 };
                file.set_permissions(fs::Permissions::from_mode(mode))?;
            }
            #[cfg(not(unix))]
            let _ = executable;
            drop(file);
            fs::rename(&tmp_path, final_path).with_context(|| {
                format!(
                    "Failed to atomically move `{}` to `{}`",
                    tmp_path.display(),
                    final_path.display()
                )
            })?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        Ok(())
    }

    /// Atomically writes `bytes` to `<root>/<key>.<ext>` together with its companion integrity
    /// sidecar `<root>/<key>.<ext>.sha256` via same-directory temporary files and `rename(2)`,
    /// ensuring concurrent readers never observe a partially written binary or missing sidecar.
    ///
    /// After committing, runs a best-effort metadata-only LRU eviction pass when the configured
    /// byte cap is exceeded while protecting the newly written entry from eviction.
    pub fn put_atomic(
        &self,
        key: &str,
        ext: &str,
        bytes: &[u8],
        executable: bool,
    ) -> Result<PathBuf> {
        let final_path = self.validated_artifact_path(key, ext)?;
        let sidecar_path = self.validated_sidecar_path(key, ext)?;
        self.ensure_root_dir()?;

        let lock = CacheKeyLock::acquire(&self.root, key, ext)?;
        // First-writer-wins: if another writer already published a verified entry for this key,
        // keep that matched (binary, sidecar) pair intact instead of interleaving a replacement.
        if let Ok(Some(existing_path)) = self.verify_entry_streaming_no_evict(key, ext) {
            touch_file_mtime_best_effort(&existing_path);
            return Ok(existing_path);
        }

        let sidecar = IntegritySidecar {
            byte_len: bytes.len() as u64,
            sha256: sha256_hex(bytes),
        };
        let sidecar_bytes =
            serde_json::to_vec(&sidecar).context("Failed to serialize cache integrity sidecar")?;

        // Publish sidecar first so the final binary rename is the atomic commit point; sync once
        // on the binary commit to avoid a redundant fsync on the sidecar write.
        self.write_atomic_file(
            key,
            &format!("{ext}.{INTEGRITY_SIDECAR_EXT}"),
            &sidecar_path,
            &sidecar_bytes,
            false,
            false,
        )?;
        if let Err(err) = self.write_atomic_file(key, ext, &final_path, bytes, executable, true) {
            let _ = remove_regular_file_if_present(&sidecar_path);
            return Err(err);
        }
        drop(lock);
        let written_bytes = (bytes.len() as u64).saturating_add(sidecar_bytes.len() as u64);
        self.record_write_and_maybe_evict(key, ext, written_bytes);
        Ok(final_path)
    }

    fn record_write_and_maybe_evict(
        &self,
        protected_key: &str,
        protected_ext: &str,
        written_bytes: u64,
    ) {
        let prev_bytes = self
            .eviction_state
            .estimated_bytes
            .fetch_add(written_bytes, Ordering::AcqRel);
        let estimated_total = prev_bytes.saturating_add(written_bytes);
        let writes = self
            .eviction_state
            .writes_since_scan
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);

        let Some(limit_bytes) = self.max_bytes else {
            return;
        };

        let initialized = self.eviction_state.initialized.load(Ordering::Acquire);
        if !initialized
            || estimated_total > limit_bytes
            || writes >= EVICTION_RECONCILE_WRITE_STRIDE
        {
            self.evict_lru_to_cap_best_effort(protected_key, protected_ext);
        }
    }

    fn scan_root_inventory(&self, best_effort: bool) -> Result<Option<CacheRootInventory>> {
        let root_present = if best_effort {
            matches!(self.validate_existing_root_dir_if_present(), Ok(true))
        } else {
            self.validate_existing_root_dir_if_present()?
        };
        if !root_present {
            return Ok(None);
        }

        let read_dir = match fs::read_dir(&self.root) {
            Ok(rd) => rd,
            Err(_) if best_effort => return Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "Failed to read disk cache directory `{}`",
                        self.root.display()
                    )
                });
            }
        };

        let mut inventory = CacheRootInventory::default();

        for entry_res in read_dir {
            let entry = if best_effort {
                let Ok(entry) = entry_res else {
                    continue;
                };
                entry
            } else {
                entry_res?
            };
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.file_type().is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            let file = CacheRootFile {
                path,
                len: meta.len(),
                modified: meta.modified().ok(),
            };
            if name.starts_with(".tmp.") {
                inventory.temp_files.push(file);
            } else if name.starts_with(".lock.") {
                inventory.lock_files.push(file);
            } else if name.starts_with(".toolchain.") {
                inventory.toolchain_markers.push(file);
            } else if let Some(pair) = parse_sidecar_filename(name) {
                inventory.sidecars.insert(pair, file);
            } else if let Some((key, ext)) = parse_artifact_filename(name)
                && is_known_cache_artifact_ext(&ext)
            {
                inventory.artifacts.insert((key, ext), file);
            }
        }

        Ok(Some(inventory))
    }

    fn evict_lru_to_cap_best_effort(&self, protected_key: &str, protected_ext: &str) {
        let Some(limit_bytes) = self.max_bytes else {
            return;
        };
        let _scan_guard = self
            .eviction_state
            .scan_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !self.eviction_state.needs_scan(limit_bytes) {
            return;
        }
        let snapshot = self.eviction_state.begin_scan();
        let Ok(Some(inventory)) = self.scan_root_inventory(true) else {
            return;
        };
        #[cfg(test)]
        self.eviction_state
            .eviction_scan_count
            .fetch_add(1, Ordering::Relaxed);

        struct EvictCandidate {
            key: String,
            ext: String,
            art_path: PathBuf,
            sc_path: Option<PathBuf>,
            entry_bytes: u64,
            mtime: SystemTime,
        }

        let mut total_bytes: u64 = 0;
        let mut candidates: Vec<EvictCandidate> = Vec::with_capacity(inventory.artifacts.len());

        for ((key, ext), art) in &inventory.artifacts {
            let sc_entry = inventory.sidecars.get(&(key.clone(), ext.clone()));
            let sc_len = sc_entry.map_or(0, |sc| sc.len);
            let entry_bytes = art.len.saturating_add(sc_len);
            total_bytes = total_bytes.saturating_add(entry_bytes);
            if key == protected_key && ext == protected_ext {
                continue;
            }
            candidates.push(EvictCandidate {
                key: key.clone(),
                ext: ext.clone(),
                art_path: art.path.clone(),
                sc_path: sc_entry.map(|sc| sc.path.clone()),
                entry_bytes,
                mtime: art.mtime_or_epoch(),
            });
        }

        let mut orphan_sidecars: Vec<(String, String, PathBuf, u64)> = Vec::new();
        for (pair, sc) in &inventory.sidecars {
            if !inventory.artifacts.contains_key(pair) {
                total_bytes = total_bytes.saturating_add(sc.len);
                orphan_sidecars.push((pair.0.clone(), pair.1.clone(), sc.path.clone(), sc.len));
            }
        }

        if total_bytes <= limit_bytes {
            self.eviction_state.finish_scan(snapshot, total_bytes);
            return;
        }

        // Remove unlocked orphan sidecars first so stale metadata never evicts valid artifacts.
        for (key, ext, sc_path, sc_len) in orphan_sidecars {
            if total_bytes <= limit_bytes {
                break;
            }
            let Some(_evict_lock) = CacheKeyLock::try_acquire(&self.root, &key, &ext) else {
                continue;
            };
            if remove_regular_file_if_present(&sc_path).is_ok() {
                total_bytes = total_bytes.saturating_sub(sc_len);
            }
        }

        if total_bytes <= limit_bytes {
            self.eviction_state.finish_scan(snapshot, total_bytes);
            return;
        }

        candidates.sort_by(|a, b| {
            a.mtime
                .cmp(&b.mtime)
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.ext.cmp(&b.ext))
        });

        for cand in candidates {
            if total_bytes <= limit_bytes {
                break;
            }
            let Some(_evict_lock) = CacheKeyLock::try_acquire(&self.root, &cand.key, &cand.ext)
            else {
                continue;
            };
            let _ = remove_regular_file_if_present(&cand.art_path);
            if let Some(sc_path) = &cand.sc_path {
                let _ = remove_regular_file_if_present(sc_path);
            }
            total_bytes = total_bytes.saturating_sub(cand.entry_bytes);
        }
        self.eviction_state.finish_scan(snapshot, total_bytes);
    }

    /// Inspects the cache directory in strictly read-only mode using fast metadata, sidecar,
    /// and binary magic-header checks without hashing full artifact payloads.
    pub fn inspect(&self) -> Result<DiskCacheReport> {
        self.inspect_with_verify(false)
    }

    /// Inspects the cache directory in strictly read-only mode, reporting valid entry count,
    /// total bytes, and any corrupt or orphaned files. When `verify_hashes` is `true`, each
    /// cached artifact is streamed through SHA-256 verification against its companion sidecar.
    pub fn inspect_with_verify(&self, verify_hashes: bool) -> Result<DiskCacheReport> {
        let mut report = DiskCacheReport {
            cache_dir: self.root.clone(),
            ..DiskCacheReport::default()
        };
        let Some(inventory) = self.scan_root_inventory(false)? else {
            return Ok(report);
        };
        report.exists = true;

        for tmp in &inventory.temp_files {
            report.orphan_temp_files += 1;
            report.total_bytes = report.total_bytes.saturating_add(tmp.len);
        }

        // Deliberately preserve existing 3600s (`STALE_TEMP_FILE_MAX_AGE`) staleness threshold
        // for `.lock.*` files during inspection (separate from `STALE_LOCK_FILE_MAX_AGE` used
        // for lock acquisition), and keep `.toolchain.*` markers excluded from `total_bytes`.
        for lock in &inventory.lock_files {
            let stale = lock
                .modified
                .and_then(|mt| SystemTime::now().duration_since(mt).ok())
                .is_some_and(|age| age >= STALE_TEMP_FILE_MAX_AGE);
            if stale {
                report.orphan_temp_files += 1;
                report.total_bytes = report.total_bytes.saturating_add(lock.len);
            }
        }

        for ((key, ext), art) in &inventory.artifacts {
            report.total_bytes = report.total_bytes.saturating_add(art.len);
            let sidecar_entry = inventory.sidecars.get(&(key.clone(), ext.clone()));
            if let Some(sc) = sidecar_entry {
                report.total_bytes = report.total_bytes.saturating_add(sc.len);
                report.sidecar_bytes = report.sidecar_bytes.saturating_add(sc.len);
            }
            let valid = art.len > 0
                && sidecar_entry
                    .and_then(|sc| read_and_validate_sidecar(&sc.path, art.len))
                    .is_some_and(|sc| {
                        if verify_hashes {
                            verify_regular_file_streaming(&art.path, ext, sc.byte_len, &sc.sha256)
                                .unwrap_or(false)
                        } else {
                            verify_regular_file_magic(&art.path, ext, sc.byte_len).unwrap_or(false)
                        }
                    });
            if valid {
                report.entry_count += 1;
            } else {
                report.corrupt_entries += 1;
            }
        }

        for (pair, sc) in &inventory.sidecars {
            if !inventory.artifacts.contains_key(pair) {
                report.orphan_sidecars += 1;
                report.total_bytes = report.total_bytes.saturating_add(sc.len);
                report.sidecar_bytes = report.sidecar_bytes.saturating_add(sc.len);
            }
        }

        Ok(report)
    }

    /// Removes all regular cached artifacts, companion sidecars, and leftover `.tmp.*` files
    /// from the cache directory. Leaves symlinks, subdirectories, and unrelated files untouched.
    pub fn clear(&self) -> Result<DiskCacheCleanReport> {
        let mut report = DiskCacheCleanReport::default();
        let _scan_guard = self
            .eviction_state
            .scan_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let snapshot = self.eviction_state.begin_scan();
        let Some(mut inventory) = self.scan_root_inventory(false)? else {
            return Ok(report);
        };

        for (pair, art) in &inventory.artifacts {
            let mut removed_any = false;
            if let Some(freed) = remove_regular_file_if_present(&art.path)? {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
                removed_any = true;
            }
            if let Some(sc) = inventory.sidecars.remove(pair)
                && let Some(freed) = remove_regular_file_if_present(&sc.path)?
            {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
                removed_any = true;
            }
            if removed_any {
                report.removed_entries += 1;
            }
        }

        for sc in inventory.sidecars.values() {
            if let Some(freed) = remove_regular_file_if_present(&sc.path)? {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
            }
        }

        for file in inventory
            .temp_files
            .iter()
            .chain(&inventory.lock_files)
            .chain(&inventory.toolchain_markers)
        {
            if let Some(freed) = remove_regular_file_if_present(&file.path)? {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
            }
        }

        self.eviction_state.finish_scan(snapshot, 0);
        Ok(report)
    }

    /// Prunes structurally corrupt entries, orphan sidecars, stale `.tmp.*` files, and entries
    /// exceeding `max_age` or `max_bytes` (evicting oldest entries first) using fast metadata,
    /// sidecar, and binary magic-header checks without hashing full artifact payloads.
    ///
    /// Use [`Self::prune_with_verify`] with `verify_hashes = true` (or `castforge cache prune
    /// --verify` on the CLI) to also stream SHA-256 verification over surviving entries.
    pub fn prune(
        &self,
        max_age: Option<Duration>,
        max_bytes: Option<u64>,
    ) -> Result<DiskCacheCleanReport> {
        self.prune_with_verify(max_age, max_bytes, false)
    }

    /// Prunes corrupt entries, orphan sidecars, stale `.tmp.*` files, and entries exceeding
    /// `max_age` or `max_bytes` (evicting oldest entries first). Operates safely on regular cache
    /// entries only.
    ///
    /// Structural checks and `max_age` expiration run before payload verification. Remaining
    /// candidates are then walked newest-first: each candidate is verified before charging
    /// `max_bytes` (corrupt entries are deleted immediately without consuming budget so newer
    /// corrupt entries cannot evict older valid ones), and once the `max_bytes` budget is
    /// exhausted, older entries are evicted immediately without reading or hashing their payloads.
    /// When `verify_hashes` is `true`, verification streams SHA-256 against the companion sidecar;
    /// otherwise it uses a fast magic-header probe.
    pub fn prune_with_verify(
        &self,
        max_age: Option<Duration>,
        max_bytes: Option<u64>,
        verify_hashes: bool,
    ) -> Result<DiskCacheCleanReport> {
        let mut report = DiskCacheCleanReport::default();
        let now = SystemTime::now();
        let _scan_guard = self
            .eviction_state
            .scan_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let snapshot = self.eviction_state.begin_scan();
        let Some(inventory) = self.scan_root_inventory(false)? else {
            return Ok(report);
        };

        // 1. Remove stale leftover temp and lock files.
        // Deliberately preserve existing 3600s (`STALE_TEMP_FILE_MAX_AGE`) default cutoff for
        // `.lock.*` files (capped by `max_age` when provided) and keep `.toolchain.*` markers.
        let tmp_cutoff =
            max_age.map_or(STALE_TEMP_FILE_MAX_AGE, |d| d.min(STALE_TEMP_FILE_MAX_AGE));
        for file in inventory.temp_files.iter().chain(&inventory.lock_files) {
            let age = now
                .duration_since(file.mtime_or_epoch())
                .unwrap_or(Duration::ZERO);
            if age >= tmp_cutoff
                && let Some(freed) = remove_regular_file_if_present(&file.path)?
            {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
            }
        }

        // 2. Remove orphan sidecars (metadata-only, before touching artifact payloads).
        for (pair, sc) in &inventory.sidecars {
            if !inventory.artifacts.contains_key(pair)
                && let Some(freed) = remove_regular_file_if_present(&sc.path)?
            {
                report.removed_files += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(freed);
            }
        }

        // 3. Partition artifacts using metadata and sidecar byte-length checks only (no payload
        //    reads or SHA-256 hashing). Remove zero-byte or missing/invalid-sidecar entries now.
        struct PruneCandidate {
            ext: String,
            art_path: PathBuf,
            sc_path: PathBuf,
            sidecar: IntegritySidecar,
            total_bytes: u64,
            mtime: SystemTime,
        }
        let mut candidates: Vec<PruneCandidate> = Vec::with_capacity(inventory.artifacts.len());

        for ((key, ext), art) in &inventory.artifacts {
            let sidecar_entry = inventory.sidecars.get(&(key.clone(), ext.clone()));
            let valid_sidecar = if art.len > 0 {
                sidecar_entry.and_then(|sc| read_and_validate_sidecar(&sc.path, art.len))
            } else {
                None
            };

            if let (Some(sidecar), Some(sc)) = (valid_sidecar, sidecar_entry) {
                candidates.push(PruneCandidate {
                    ext: ext.clone(),
                    art_path: art.path.clone(),
                    sc_path: sc.path.clone(),
                    sidecar,
                    total_bytes: art.len.saturating_add(sc.len),
                    mtime: art.mtime_or_epoch(),
                });
            } else {
                let mut removed_any = false;
                if let Some(freed) = remove_regular_file_if_present(&art.path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if let Some(sc) = sidecar_entry
                    && let Some(freed) = remove_regular_file_if_present(&sc.path)?
                {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if removed_any {
                    report.removed_entries += 1;
                }
            }
        }

        // 4. Evict entries exceeding max_age before any payload reads or hashing.
        let mut remaining: Vec<PruneCandidate> = Vec::with_capacity(candidates.len());
        for entry in candidates {
            let expired = max_age.is_some_and(|limit| {
                now.duration_since(entry.mtime).unwrap_or(Duration::ZERO) >= limit
            });
            if expired {
                let mut removed_any = false;
                if let Some(freed) = remove_regular_file_if_present(&entry.art_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if let Some(freed) = remove_regular_file_if_present(&entry.sc_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if removed_any {
                    report.removed_entries += 1;
                }
            } else {
                remaining.push(entry);
            }
        }

        // 5. Sort remaining candidates newest-first and verify each before charging `max_bytes`
        //    (deleting corrupt entries immediately without charging budget), so newer corrupt
        //    entries cannot evict older valid ones while older over-budget entries are still
        //    evicted without reading or hashing their payloads.
        remaining.sort_by(|a, b| {
            b.mtime
                .cmp(&a.mtime)
                .then_with(|| a.art_path.cmp(&b.art_path))
        });
        let mut surviving_bytes: u64 = 0;
        let mut budget_exhausted = false;
        for entry in remaining {
            if let Some(limit_bytes) = max_bytes
                && (budget_exhausted
                    || surviving_bytes.saturating_add(entry.total_bytes) > limit_bytes)
            {
                budget_exhausted = true;
                let mut removed_any = false;
                if let Some(freed) = remove_regular_file_if_present(&entry.art_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if let Some(freed) = remove_regular_file_if_present(&entry.sc_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if removed_any {
                    report.removed_entries += 1;
                }
                continue;
            }

            let is_valid = if verify_hashes {
                verify_regular_file_streaming(
                    &entry.art_path,
                    &entry.ext,
                    entry.sidecar.byte_len,
                    &entry.sidecar.sha256,
                )
                .unwrap_or(false)
            } else {
                verify_regular_file_magic(&entry.art_path, &entry.ext, entry.sidecar.byte_len)
                    .unwrap_or(false)
            };

            if is_valid {
                surviving_bytes = surviving_bytes.saturating_add(entry.total_bytes);
            } else {
                let mut removed_any = false;
                if let Some(freed) = remove_regular_file_if_present(&entry.art_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if let Some(freed) = remove_regular_file_if_present(&entry.sc_path)? {
                    report.removed_files += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    removed_any = true;
                }
                if removed_any {
                    report.removed_entries += 1;
                }
            }
        }

        self.eviction_state.finish_scan(snapshot, surviving_bytes);
        Ok(report)
    }
}

/// Serialized tensor signature entry shared by [`ArtifactMetadata`] sidecars and session metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactTensorSpec {
    /// Parameter or output name (e.g. `"%arg0"`, `"output_0"`).
    pub name: String,
    /// Static tensor dimensions (must all be non-negative for AOT compiled artifacts).
    pub shape: Vec<i64>,
    /// Canonical dtype string (e.g. `"f32"`).
    pub dtype: String,
    /// `CastForgeDType` integer tag (`14` for `f32`).
    pub dtype_code: i32,
    /// Total number of elements.
    pub num_elements: usize,
    /// Total buffer size in bytes.
    pub byte_len: usize,
}

/// Compiled-kernel session entry-point ABI version (`__cf_session_entry`) recorded in
/// [`ArtifactMetadata::session_abi_version`].
pub const ARTIFACT_SESSION_ABI_VERSION: u32 = 5;

fn default_legacy_session_abi_version() -> u32 {
    1
}

/// Companion JSON sidecar metadata emitted alongside precompiled `.so` libraries by
/// `castforge codegen -t lib` (`<lib_path>.castforge.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    /// CastForge C ABI version (must match [`crate::ffi::CASTFORGE_ABI_VERSION`]).
    pub abi_version: u32,
    /// Compiled-kernel session entry-point ABI version (defaults to `1` for legacy sidecars
    /// emitted before `__cf_session_entry` v2).
    #[serde(default = "default_legacy_session_abi_version")]
    pub session_abi_version: u32,
    /// Target host triple the shared library was compiled for.
    pub host_triple: String,
    /// Original MLIR function name (without leading `@`).
    pub function: String,
    /// Exported C symbol name inside the `.so`.
    pub symbol: String,
    /// Lowercase hex SHA-256 digest of the companion `.so` file bytes.
    pub lib_sha256: String,
    /// Static input tensor specifications.
    pub inputs: Vec<ArtifactTensorSpec>,
    /// Static output tensor specifications.
    pub outputs: Vec<ArtifactTensorSpec>,
    /// Whether the compiled shared library was effectively built and linked with OpenMP.
    #[serde(default)]
    pub openmp_enabled: bool,
    /// Effective intra-op thread count configured for this artifact (`None` = OpenMP runtime
    /// default when OpenMP is enabled, or `Some(1)` when single-threaded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intra_op_num_threads: Option<usize>,
    /// Required caller-owned activation arena capacity in `f32` elements (session ABI v4+;
    /// defaults to `0` for legacy sidecars or kernels without an activation arena).
    #[serde(default)]
    pub arena_f32_len: usize,
    /// Optional per-operator static profiling metadata persisted when the shared library was
    /// compiled with `profile_ops` enabled (omitted for legacy or unprofiled sidecars).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub op_profile_meta: Vec<super::profiler::OpProfileMeta>,
}

impl ArtifactMetadata {
    /// Validates ABI version, host triple, and compiled-session static tensor constraints
    /// before calling `dlopen`.
    pub fn validate_for_runtime(&self) -> std::result::Result<(), String> {
        let expected_abi = crate::ffi::CASTFORGE_ABI_VERSION;
        if self.abi_version != expected_abi {
            return Err(format!(
                "Unsupported artifact ABI version `{}` \
                 (runtime supports ABI version `{expected_abi}`)",
                self.abi_version
            ));
        }
        if !matches!(
            self.session_abi_version,
            2 | 3 | 4 | ARTIFACT_SESSION_ABI_VERSION
        ) {
            return Err(format!(
                "Unsupported compiled session ABI version `{}` \
                 (runtime supports session ABI versions `2`, `3`, `4`, and \
                 `{ARTIFACT_SESSION_ABI_VERSION}`); \
                 rebuild the artifact with `castforge codegen -t lib`",
                self.session_abi_version
            ));
        }
        let runtime_triple = current_host_triple();
        if self.host_triple.trim() != runtime_triple {
            return Err(format!(
                "Artifact host triple mismatch: artifact targets `{}` \
                 but current host is `{runtime_triple}`",
                self.host_triple
            ));
        }
        if self.function.trim().is_empty() {
            return Err("Artifact metadata `function` must not be empty".to_string());
        }
        if !is_valid_c_ident(&self.symbol) {
            return Err(format!(
                "Artifact metadata `symbol` (`{}`) is not a valid C identifier",
                self.symbol
            ));
        }
        if self.lib_sha256.len() != 64 || !self.lib_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Artifact metadata `lib_sha256` must be a 64-char hex SHA-256".to_string());
        }
        if self.outputs.is_empty() {
            return Err("Precompiled artifact requires at least 1 output, got 0".to_string());
        }
        for (kind, specs) in [("input", &self.inputs), ("output", &self.outputs)] {
            for (idx, spec) in specs.iter().enumerate() {
                if spec.shape.iter().any(|&d| d < 0) {
                    return Err(format!(
                        "Precompiled artifact requires static non-negative shapes; \
                         {kind} {idx} (`{}`) has shape {:?}",
                        spec.name, spec.shape
                    ));
                }
                let dtype = crate::ffi::CastForgeDType::from_raw(spec.dtype_code)?;
                if !dtype.is_supported_in_session() || spec.dtype != dtype.as_str() {
                    return Err(format!(
                        "Precompiled artifact has unsupported or mismatched dtype `{}` (code {}) \
                         for {kind} {idx} (`{}`)",
                        spec.dtype, spec.dtype_code, spec.name
                    ));
                }
                let mut expected_elems: usize = 1;
                for &d in &spec.shape {
                    let dim_usize = usize::try_from(d).map_err(|_| {
                        format!(
                            "Artifact {kind} {idx} (`{}`) dimension {d} overflows usize",
                            spec.name
                        )
                    })?;
                    expected_elems = expected_elems.checked_mul(dim_usize).ok_or_else(|| {
                        format!(
                            "Artifact {kind} {idx} (`{}`) element count overflow",
                            spec.name
                        )
                    })?;
                }
                if spec.num_elements != expected_elems {
                    return Err(format!(
                        "Artifact {kind} {idx} (`{}`) num_elements mismatch: metadata says {}, \
                         shape {:?} implies {expected_elems}",
                        spec.name, spec.num_elements, spec.shape
                    ));
                }
                let expected_bytes =
                    expected_elems
                        .checked_mul(dtype.byte_size())
                        .ok_or_else(|| {
                            format!(
                                "Artifact {kind} {idx} (`{}`) byte length overflow",
                                spec.name
                            )
                        })?;
                if spec.byte_len != expected_bytes {
                    return Err(format!(
                        "Artifact {kind} {idx} (`{}`) byte_len mismatch: metadata says {}, \
                         expected {expected_bytes}",
                        spec.name, spec.byte_len
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve_cache_max_bytes_from_str(raw: Option<&str>) -> Option<u64> {
        let dummy = AtomicBool::new(false);
        resolve_cache_max_bytes_from_str_with_warn(raw, &dummy, |_| {})
    }

    fn resolve_cache_dir_from_env(
        explicit: Option<&Path>,
        no_cache_env: Option<&str>,
        cache_dir_env: Option<std::ffi::OsString>,
        xdg_cache_home: Option<std::ffi::OsString>,
        home: Option<std::ffi::OsString>,
        local_app_data: Option<std::ffi::OsString>,
    ) -> Option<PathBuf> {
        resolve_cache_dir_detailed_from_env(
            explicit,
            no_cache_env,
            cache_dir_env,
            xdg_cache_home,
            home,
            local_app_data,
        )
        .map(|resolved| resolved.path)
    }

    fn temp_cache_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "castforge_disk_cache_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)
                .expect("create temp cache dir");
        }
        #[cfg(not(unix))]
        fs::create_dir_all(&dir).expect("create temp cache dir");
        dir
    }

    #[test]
    fn test_has_valid_binary_magic_accepts_windows_coff_object() {
        let mut coff_x64 = vec![0u8; 20];
        coff_x64[0] = 0x64;
        coff_x64[1] = 0x86;
        assert!(has_valid_binary_magic("o", &coff_x64));
        assert!(has_valid_binary_magic("obj", &coff_x64));
        assert!(!has_valid_binary_magic("so", &coff_x64));

        let mut coff_i386 = vec![0u8; 20];
        coff_i386[0] = 0x4c;
        coff_i386[1] = 0x01;
        assert!(has_valid_binary_magic("o", &coff_i386));

        let mut coff_arm64 = vec![0u8; 20];
        coff_arm64[0] = 0x64;
        coff_arm64[1] = 0xaa;
        assert!(has_valid_binary_magic("o", &coff_arm64));

        assert!(!has_valid_binary_magic("o", &[0x64, 0x86])); // truncated header
        assert!(!has_valid_binary_magic("o", &[0xde; 24])); // random bytes
    }

    #[test]
    fn test_evict_path_refuses_unknown_extension() {
        let dir = temp_cache_dir("evict_ext");
        let unrelated = dir.join("notes.txt");
        fs::write(&unrelated, b"keep me").expect("write unrelated");
        let err = DiskArtifactCache::evict_path(&unrelated)
            .expect_err("evict_path must refuse unknown extension");
        assert!(err.to_string().contains("Refusing to evict"));
        assert!(unrelated.is_file(), "notes.txt must remain untouched");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_oversized_integrity_sidecar_rejected_as_corrupt() {
        let dir = temp_cache_dir("oversized_sc");
        let cache = DiskArtifactCache::new(&dir);
        let key = "a".repeat(64);
        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(&[1u8; 64]);
        let art_path = cache.put_atomic(&key, "so", &payload, false).expect("put");
        let sc_path = cache.sidecar_path(&key, "so");
        let bloated = " ".repeat((MAX_INTEGRITY_SIDECAR_BYTES as usize) + 64);
        fs::write(&sc_path, bloated).expect("write oversized sidecar");

        let got = cache.get_bytes(&key, "so").expect("get_bytes ok");
        assert!(got.is_none(), "oversized sidecar must fail validation");
        assert!(!art_path.exists(), "corrupt entry must be evicted");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_put_atomic_concurrent_distinct_payloads_stay_consistent() {
        let dir = temp_cache_dir("concurrent_distinct");
        let cache = DiskArtifactCache::new(&dir);
        let key = "b".repeat(64);

        let handles: Vec<_> = (0..6u8)
            .map(|id| {
                let c = cache.clone();
                let k = key.clone();
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        let mut bytes = b"\x7fELF".to_vec();
                        bytes.resize(256 + usize::from(id) * 16, id.wrapping_add(1));
                        c.put_atomic(&k, "so", &bytes, false).expect("put_atomic");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("join writer");
        }

        let got = cache
            .get_bytes(&key, "so")
            .expect("get_bytes ok")
            .expect("final entry must pass integrity verification");
        assert!(has_valid_binary_magic("so", &got));
        let report = cache.inspect().expect("inspect");
        assert_eq!(report.entry_count, 1);
        assert_eq!(report.corrupt_entries, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_ensure_root_dir_rejects_world_group_writable_and_symlinked_dirs() {
        use std::os::unix::fs::PermissionsExt;

        let base = temp_cache_dir("root_dir_perm");

        // World-writable existing directory must be rejected on both write and read.
        let world_dir = base.join("world_writable");
        fs::create_dir(&world_dir).expect("create world_dir");
        fs::set_permissions(&world_dir, fs::Permissions::from_mode(0o777))
            .expect("chmod 0o777 world_dir");
        let world_cache = DiskArtifactCache::new(&world_dir);
        let err = world_cache
            .ensure_root_dir()
            .expect_err("world-writable cache root must be rejected");
        assert!(
            err.to_string().contains("group- or world-writable"),
            "unexpected error: {err}"
        );
        assert!(
            world_cache
                .put_atomic("a".repeat(64).as_str(), "so", b"\x7fELFtest", true)
                .is_err()
        );
        assert!(
            world_cache
                .get_bytes("a".repeat(64).as_str(), "so")
                .is_err()
        );

        // Group-writable existing directory must also be rejected.
        let group_dir = base.join("group_writable");
        fs::create_dir(&group_dir).expect("create group_dir");
        fs::set_permissions(&group_dir, fs::Permissions::from_mode(0o770))
            .expect("chmod 0o770 group_dir");
        let group_cache = DiskArtifactCache::new(&group_dir);
        assert!(group_cache.ensure_root_dir().is_err());

        // Symlinked cache root must be rejected even when pointing to a 0o700 directory.
        let real_dir = base.join("real_0700");
        fs::create_dir(&real_dir).expect("create real_dir");
        fs::set_permissions(&real_dir, fs::Permissions::from_mode(0o700))
            .expect("chmod 0o700 real_dir");
        let link_dir = base.join("symlink_cache");
        std::os::unix::fs::symlink(&real_dir, &link_dir).expect("create symlink");
        let link_cache = DiskArtifactCache::new(&link_dir);
        let sym_err = link_cache
            .ensure_root_dir()
            .expect_err("symlinked cache root must be rejected");
        assert!(
            sym_err.to_string().contains("non-directory or symlinked"),
            "unexpected error: {sym_err}"
        );
        assert!(link_cache.get_bytes("a".repeat(64).as_str(), "so").is_err());

        // Regular file at cache root path must be rejected.
        let file_path = base.join("not_a_dir");
        fs::write(&file_path, b"not a directory").expect("write file");
        assert!(
            DiskArtifactCache::new(&file_path)
                .ensure_root_dir()
                .is_err()
        );

        // Private 0o700 owned directory succeeds.
        assert!(DiskArtifactCache::new(&real_dir).ensure_root_dir().is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn test_cleanup_inspection_and_evict_reject_unsafe_root_dirs() {
        use std::os::unix::fs::PermissionsExt;

        let base = temp_cache_dir("unsafe_root_cleanup");
        let canary_key = "c".repeat(64);
        let canary_payload = b"\x7fELFcanary_payload";

        // 1. Symlinked cache root pointing to a private 0o700 victim directory with canary files.
        let victim_dir = base.join("victim_0700");
        fs::create_dir(&victim_dir).expect("create victim_dir");
        fs::set_permissions(&victim_dir, fs::Permissions::from_mode(0o700))
            .expect("chmod 0o700 victim_dir");
        let victim_cache = DiskArtifactCache::new(&victim_dir);
        let canary_art = victim_cache
            .put_atomic(&canary_key, "so", canary_payload, true)
            .expect("populate victim canary");
        let canary_sc = victim_cache.sidecar_path(&canary_key, "so");
        let extra_so = victim_dir.join("libcanary_extra.so");
        fs::write(&extra_so, b"inert-canary-so\n").expect("write extra canary");

        let link_root = base.join("symlink_root");
        std::os::unix::fs::symlink(&victim_dir, &link_root).expect("create root symlink");
        let link_cache = DiskArtifactCache::new(&link_root);

        for (op, res) in [
            ("inspect", link_cache.inspect_with_verify(false).map(|_| ())),
            (
                "inspect_verify",
                link_cache.inspect_with_verify(true).map(|_| ()),
            ),
            ("clear", link_cache.clear().map(|_| ())),
            ("prune", link_cache.prune(None, Some(0)).map(|_| ())),
            ("evict", link_cache.evict(&canary_key, "so")),
            (
                "evict_path",
                DiskArtifactCache::evict_path(&link_root.join(format!("{canary_key}.so"))),
            ),
        ] {
            let err = res.expect_err(&format!("{op} must reject symlinked cache root"));
            assert!(
                err.to_string().contains("non-directory or symlinked"),
                "{op} unexpected error: {err}"
            );
        }
        assert!(canary_art.is_file(), "victim canary artifact must survive");
        assert!(canary_sc.is_file(), "victim canary sidecar must survive");
        assert!(extra_so.is_file(), "victim extra .so file must survive");

        // 2. Group-writable (0o775) and world-writable (0o777) roots must be rejected with
        //    files preserved.
        for (name, mode) in [("group_775", 0o775), ("world_777", 0o777)] {
            let unsafe_dir = base.join(name);
            fs::create_dir(&unsafe_dir).expect("create unsafe_dir");
            let unsafe_canary = unsafe_dir.join(format!("{canary_key}.so"));
            fs::write(&unsafe_canary, canary_payload).expect("write unsafe canary");
            fs::set_permissions(&unsafe_dir, fs::Permissions::from_mode(mode))
                .expect("chmod unsafe_dir");
            let unsafe_cache = DiskArtifactCache::new(&unsafe_dir);

            for (op, res) in [
                (
                    "inspect",
                    unsafe_cache.inspect_with_verify(false).map(|_| ()),
                ),
                ("clear", unsafe_cache.clear().map(|_| ())),
                ("prune", unsafe_cache.prune(None, Some(0)).map(|_| ())),
                ("evict", unsafe_cache.evict(&canary_key, "so")),
            ] {
                let err = res.expect_err(&format!("{op} must reject {name} cache root"));
                assert!(
                    err.to_string().contains("group- or world-writable"),
                    "{op} ({name}) unexpected error: {err}"
                );
            }
            assert!(
                unsafe_canary.is_file(),
                "canary in {name} dir must remain untouched"
            );
        }

        // 3. Regular file at cache root path must be rejected.
        let file_root = base.join("regular_file_root");
        fs::write(&file_root, b"not-a-dir").expect("write file_root");
        let file_cache = DiskArtifactCache::new(&file_root);
        assert!(file_cache.inspect_with_verify(false).is_err());
        assert!(file_cache.clear().is_err());
        assert!(file_cache.prune(None, None).is_err());
        assert!(file_cache.evict(&canary_key, "so").is_err());

        // 4. Foreign-UID directory (e.g. `/` owned by root when running unprivileged) must be
        //    rejected before reading or modifying anything.
        if current_euid() != 0 {
            let root_cache = DiskArtifactCache::new(Path::new("/"));
            for (op, res) in [
                ("inspect", root_cache.inspect_with_verify(false).map(|_| ())),
                ("clear", root_cache.clear().map(|_| ())),
                ("prune", root_cache.prune(None, Some(0)).map(|_| ())),
                ("evict", root_cache.evict(&canary_key, "so")),
            ] {
                let err = res.expect_err(&format!("{op} must reject foreign-UID cache root"));
                assert!(
                    err.to_string().contains("owned by uid"),
                    "{op} unexpected foreign-UID error: {err}"
                );
            }
        }

        // 5. Missing cache root remains a clean no-op across inspect/clear/prune/evict.
        let missing_cache = DiskArtifactCache::new(base.join("does_not_exist"));
        let report = missing_cache
            .inspect_with_verify(false)
            .expect("inspect missing root");
        assert!(!report.exists);
        assert_eq!(report.entry_count, 0);
        let clear_rep = missing_cache.clear().expect("clear missing root");
        assert_eq!(clear_rep.removed_files, 0);
        let prune_rep = missing_cache
            .prune(None, Some(0))
            .expect("prune missing root");
        assert_eq!(prune_rep.removed_files, 0);
        missing_cache
            .evict(&canary_key, "so")
            .expect("evict missing root");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_sha256_file_hex_matches_fips_vectors_and_streaming_chunks() {
        let dir = temp_cache_dir("sha256_stream");
        let vectors: &[(&[u8], &str)] = &[
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ];
        for (idx, (input, expected)) in vectors.iter().enumerate() {
            assert_eq!(sha256_hex(input), *expected);
            let path = dir.join(format!("vec_{idx}.bin"));
            fs::write(&path, input).expect("write vector");
            let file_hex = sha256_file_hex(&path).expect("sha256_file_hex");
            assert_eq!(file_hex, *expected);
        }

        // Multi-chunk (> 64 KiB) non-block-aligned payload.
        let mut large = vec![0u8; STREAM_HASH_CHUNK_BYTES * 3 + 137];
        for (i, b) in large.iter_mut().enumerate() {
            *b = ((i * 31 + 17) & 0xff) as u8;
        }
        let large_path = dir.join("large.bin");
        fs::write(&large_path, &large).expect("write large");
        assert_eq!(
            sha256_file_hex(&large_path).expect("sha256_file_hex large"),
            sha256_hex(&large)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_streaming_get_bytes_16mib_and_fast_vs_deep_inspect() {
        let dir = temp_cache_dir("stream_16mib");
        let cache = DiskArtifactCache::new(&dir);
        let key = "c".repeat(64);
        let mut payload = vec![0x5au8; 16 * 1024 * 1024];
        payload[..4].copy_from_slice(b"\x7fELF");

        let art_path = cache.put_atomic(&key, "so", &payload, true).expect("put");
        let hit = cache.get_bytes(&key, "so").expect("get_bytes 16mib");
        assert_eq!(hit.as_deref(), Some(payload.as_slice()));
        assert_eq!(
            sha256_file_hex(&art_path).expect("sha256_file_hex"),
            sha256_hex(&payload)
        );

        let fast_clean = cache.inspect().expect("fast inspect");
        assert_eq!(fast_clean.entry_count, 1);
        assert_eq!(fast_clean.corrupt_entries, 0);

        let deep_clean = cache.inspect_with_verify(true).expect("deep inspect");
        assert_eq!(deep_clean.entry_count, 1);
        assert_eq!(deep_clean.corrupt_entries, 0);

        // Flip a byte near the end: magic and size remain valid, SHA-256 no longer matches.
        {
            let mut file = OpenOptions::new()
                .write(true)
                .open(&art_path)
                .expect("open artifact for flip");
            file.seek(SeekFrom::End(-1)).expect("seek end");
            file.write_all(&[0xa5]).expect("flip last byte");
        }

        // Fast inspection skips full-file hashing; deep inspection catches the body corruption.
        let fast_corrupt = cache.inspect().expect("fast inspect after flip");
        assert_eq!(fast_corrupt.entry_count, 1);
        assert_eq!(fast_corrupt.corrupt_entries, 0);

        let deep_corrupt = cache
            .inspect_with_verify(true)
            .expect("deep inspect after flip");
        assert_eq!(deep_corrupt.entry_count, 0);
        assert_eq!(deep_corrupt.corrupt_entries, 1);

        // get_bytes verifies SHA-256, rejects the corrupt entry, and evicts it.
        let corrupt_hit = cache
            .get_bytes(&key, "so")
            .expect("get_bytes after corruption");
        assert_eq!(corrupt_hit, None);
        assert!(!art_path.exists(), "corrupt entry must be evicted");
        assert!(
            !cache.sidecar_path(&key, "so").exists(),
            "corrupt sidecar must be evicted"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(deprecated)]
    fn test_deprecated_get_path_compatibility() {
        let dir = temp_cache_dir("deprecated_get_path_compat");
        let cache = DiskArtifactCache::new(dir.join("cache"));
        let key = "d".repeat(64);
        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(b"compat_payload");

        let art_path = cache.put_atomic(&key, "so", &payload, true).expect("put");
        assert_eq!(cache.get_path(&key, "so"), Some(art_path.clone()));

        // Path traversal keys return None.
        assert_eq!(cache.get_path("../escape", "so"), None);
        assert_eq!(cache.get_path("/tmp/evil", "so"), None);

        // Symlinked entries return None on Unix.
        #[cfg(unix)]
        {
            let outside = dir.join("outside.so");
            fs::write(&outside, &payload).expect("write outside");
            let link = cache.artifact_path("sym_key", "so");
            std::os::unix::fs::symlink(&outside, &link).expect("symlink");
            assert_eq!(cache.get_path("sym_key", "so"), None);
        }

        // Corrupt regular entries return None and are evicted along with their sidecar.
        let mut tampered = payload.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        fs::write(&art_path, &tampered).expect("write tampered artifact");
        assert_eq!(cache.get_path(&key, "so"), None);
        assert!(!art_path.exists(), "corrupt entry must be evicted");
        assert!(
            !cache.sidecar_path(&key, "so").exists(),
            "corrupt sidecar must be evicted"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sha256_accelerated_backends_match_scalar_across_lengths() {
        fn digest_with(data: &[u8], compress: fn(&mut [u32; 8], &[[u8; 64]])) -> [u32; 8] {
            let mut state = Sha256::new().state;
            let mut padded = data.to_vec();
            let bit_len = (data.len() as u64) * 8;
            padded.push(0x80);
            while (padded.len() % 64) != 56 {
                padded.push(0);
            }
            padded.extend_from_slice(&bit_len.to_be_bytes());
            let (blocks, _) = padded.as_chunks::<64>();
            compress(&mut state, blocks);
            state
        }

        for len in [0usize, 1, 55, 56, 63, 64, 65, 128, 4097] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let scalar = digest_with(&data, Sha256::compress_blocks_scalar);
            let mut dispatched = Sha256::new();
            dispatched.update(&data);
            assert_eq!(dispatched.finalize_hex(), sha256_hex(&data));
            let expected_hex: String = scalar.iter().map(|w| format!("{w:08x}")).collect();
            assert_eq!(
                sha256_hex(&data),
                expected_hex,
                "dispatch mismatch at len={len}"
            );

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2") {
                    let mut st = Sha256::new().state;
                    let mut padded = data.clone();
                    let bit_len = (data.len() as u64) * 8;
                    padded.push(0x80);
                    while (padded.len() % 64) != 56 {
                        padded.push(0);
                    }
                    padded.extend_from_slice(&bit_len.to_be_bytes());
                    let (blocks, _) = padded.as_chunks::<64>();
                    // SAFETY: guarded by runtime bmi1 && bmi2 feature detection.
                    unsafe { Sha256::compress_blocks_bmi2(&mut st, blocks) };
                    assert_eq!(st, scalar, "bmi2 mismatch at len={len}");
                }
                if is_x86_feature_detected!("sha")
                    && is_x86_feature_detected!("ssse3")
                    && is_x86_feature_detected!("sse4.1")
                {
                    let mut st = Sha256::new().state;
                    let mut padded = data.clone();
                    let bit_len = (data.len() as u64) * 8;
                    padded.push(0x80);
                    while (padded.len() % 64) != 56 {
                        padded.push(0);
                    }
                    padded.extend_from_slice(&bit_len.to_be_bytes());
                    let (blocks, _) = padded.as_chunks::<64>();
                    // SAFETY: guarded by runtime sha && ssse3 && sse4.1 feature detection.
                    unsafe { Sha256::compress_blocks_sha_ni(&mut st, blocks) };
                    assert_eq!(st, scalar, "sha_ni mismatch at len={len}");
                }
            }
        }
    }

    #[test]
    fn test_resolve_cache_dir_priority_no_cache_and_stripped_env() {
        use std::ffi::OsString;

        let explicit = PathBuf::from("/explicit/cache");
        let env_dir = Some(OsString::from("/env/cache"));
        let xdg = Some(OsString::from("/xdg/cache"));
        let home = Some(OsString::from("/home/tester"));
        let local_app_data = Some(OsString::from("C:\\Users\\tester\\AppData\\Local"));

        // 1. Explicit --cache-dir takes precedence over CASTFORGE_NO_CACHE; otherwise
        //    CASTFORGE_NO_CACHE disables env/default resolution.
        for truthy in ["1", "true", "TRUE", " yes ", "Yes"] {
            assert_eq!(
                resolve_cache_dir_from_env(
                    Some(&explicit),
                    Some(truthy),
                    env_dir.clone(),
                    xdg.clone(),
                    home.clone(),
                    local_app_data.clone(),
                ),
                Some(explicit.clone()),
                "explicit --cache-dir must override CASTFORGE_NO_CACHE={truthy:?}"
            );
            assert_eq!(
                resolve_cache_dir_from_env(
                    None,
                    Some(truthy),
                    env_dir.clone(),
                    xdg.clone(),
                    home.clone(),
                    local_app_data.clone(),
                ),
                None,
                "expected None for CASTFORGE_NO_CACHE={truthy:?}"
            );
        }

        // Relative XDG_CACHE_HOME must be ignored per XDG Base Directory Specification.
        let rel_xdg = Some(OsString::from("relative/cache"));
        let rel_xdg_resolved = resolve_cache_dir_from_env(
            None,
            None,
            None,
            rel_xdg,
            home.clone(),
            local_app_data.clone(),
        );
        assert_ne!(
            rel_xdg_resolved,
            Some(PathBuf::from("relative/cache").join("castforge"))
        );

        // Falsy CASTFORGE_NO_CACHE values do not disable caching.
        assert_eq!(
            resolve_cache_dir_from_env(
                Some(&explicit),
                Some("0"),
                env_dir.clone(),
                xdg.clone(),
                home.clone(),
                local_app_data.clone(),
            ),
            Some(explicit.clone())
        );

        // 2. Priority: explicit > CASTFORGE_CACHE_DIR > XDG_CACHE_HOME > platform default.
        assert_eq!(
            resolve_cache_dir_from_env(
                None,
                None,
                env_dir,
                xdg.clone(),
                home.clone(),
                local_app_data.clone(),
            ),
            Some(PathBuf::from("/env/cache"))
        );
        let xdg_resolved =
            resolve_cache_dir_from_env(None, None, None, xdg, home.clone(), local_app_data.clone());
        assert_eq!(
            xdg_resolved,
            Some(PathBuf::from("/xdg/cache").join("castforge"))
        );

        let platform_default =
            resolve_cache_dir_from_env(None, None, None, None, home, local_app_data);
        #[cfg(target_os = "macos")]
        assert_eq!(
            platform_default,
            Some(
                PathBuf::from("/home/tester")
                    .join("Library")
                    .join("Caches")
                    .join("castforge")
            )
        );
        #[cfg(target_os = "windows")]
        assert_eq!(
            platform_default,
            Some(
                PathBuf::from("C:\\Users\\tester\\AppData\\Local")
                    .join("castforge")
                    .join("cache")
            )
        );
        #[cfg(all(unix, not(target_os = "macos")))]
        assert_eq!(
            platform_default,
            Some(
                PathBuf::from("/home/tester")
                    .join(".cache")
                    .join("castforge")
            )
        );

        // 3. Stripped container (all env vars missing) cleanly returns None.
        assert_eq!(
            resolve_cache_dir_from_env(None, None, None, None, None, None),
            None
        );
    }

    #[test]
    fn test_resolve_cache_max_bytes_from_str() {
        assert_eq!(
            resolve_cache_max_bytes_from_str(None),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
        assert_eq!(
            resolve_cache_max_bytes_from_str(Some("")),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
        assert_eq!(resolve_cache_max_bytes_from_str(Some("0")), None);
        assert_eq!(resolve_cache_max_bytes_from_str(Some("0G")), None);
        assert_eq!(
            resolve_cache_max_bytes_from_str(Some("512M")),
            Some(512 * 1024 * 1024)
        );
        assert_eq!(resolve_cache_max_bytes_from_str(Some("4K")), Some(4 * 1024));
        assert_eq!(
            resolve_cache_max_bytes_from_str(Some("not-a-size")),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
    }

    #[test]
    fn test_resolve_cache_dir_detailed_explicit_vs_implicit() {
        use std::ffi::OsString;

        let explicit = PathBuf::from("/explicit/cache");
        let env_dir = Some(OsString::from("/env/cache"));
        let xdg = Some(OsString::from("/xdg/cache"));
        let home = Some(OsString::from("/home/tester"));
        let local_app_data = Some(OsString::from("C:\\Users\\tester\\AppData\\Local"));

        let from_arg = resolve_cache_dir_detailed_from_env(
            Some(&explicit),
            None,
            env_dir.clone(),
            xdg.clone(),
            home.clone(),
            local_app_data.clone(),
        )
        .expect("explicit arg resolves");
        assert_eq!(from_arg.path, explicit);
        assert!(from_arg.explicit);

        let from_env = resolve_cache_dir_detailed_from_env(
            None,
            None,
            env_dir,
            xdg.clone(),
            home.clone(),
            local_app_data.clone(),
        )
        .expect("CASTFORGE_CACHE_DIR resolves");
        assert_eq!(from_env.path, PathBuf::from("/env/cache"));
        assert!(from_env.explicit);

        let from_xdg = resolve_cache_dir_detailed_from_env(
            None,
            None,
            None,
            xdg,
            home.clone(),
            local_app_data.clone(),
        )
        .expect("XDG_CACHE_HOME resolves");
        assert_eq!(from_xdg.path, PathBuf::from("/xdg/cache").join("castforge"));
        assert!(!from_xdg.explicit);

        let from_default =
            resolve_cache_dir_detailed_from_env(None, None, None, None, home, local_app_data)
                .expect("platform default resolves");
        assert!(!from_default.explicit);
    }

    #[test]
    fn test_implicit_cache_fallback_warning_format_and_once() {
        let root = Path::new("/tmp/castforge-ro-cache");
        let err = anyhow::anyhow!("permission denied");
        let msg = format_implicit_cache_fallback_warning(root, &err);
        assert!(msg.contains("/tmp/castforge-ro-cache"), "msg: {msg}");
        assert!(msg.contains("permission denied"), "msg: {msg}");
        assert!(msg.contains("chmod 700"), "msg: {msg}");
        assert!(msg.contains(CACHE_DIR_ENV), "msg: {msg}");
        assert!(msg.contains("CASTFORGE_NO_CACHE=1"), "msg: {msg}");

        let flag = AtomicBool::new(false);
        let mut emitted = Vec::new();
        emit_warning_once(&flag, || msg.clone(), |s| emitted.push(s.to_string()));
        emit_warning_once(&flag, || msg.clone(), |s| emitted.push(s.to_string()));
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0], msg);
    }

    #[test]
    fn test_resolve_cache_max_bytes_invalid_warns_once() {
        let flag = AtomicBool::new(false);
        let mut emitted = Vec::new();

        // Valid and empty inputs must not warn or set the flag.
        assert_eq!(
            resolve_cache_max_bytes_from_str_with_warn(None, &flag, |s| {
                emitted.push(s.to_string())
            }),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
        assert_eq!(
            resolve_cache_max_bytes_from_str_with_warn(Some("512M"), &flag, |s| {
                emitted.push(s.to_string())
            }),
            Some(512 * 1024 * 1024)
        );
        assert!(emitted.is_empty());

        // First invalid value emits a clear warning and falls back to DEFAULT_CACHE_MAX_BYTES.
        assert_eq!(
            resolve_cache_max_bytes_from_str_with_warn(Some("bogus-size"), &flag, |s| {
                emitted.push(s.to_string())
            }),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
        assert_eq!(emitted.len(), 1);
        assert!(
            emitted[0].contains(CACHE_MAX_BYTES_ENV),
            "msg: {}",
            emitted[0]
        );
        assert!(emitted[0].contains("bogus-size"), "msg: {}", emitted[0]);

        // Second invalid value is suppressed by the once flag.
        assert_eq!(
            resolve_cache_max_bytes_from_str_with_warn(Some("still-bad"), &flag, |s| {
                emitted.push(s.to_string())
            }),
            Some(DEFAULT_CACHE_MAX_BYTES)
        );
        assert_eq!(emitted.len(), 1);
    }

    #[test]
    fn test_get_bytes_refreshes_mtime_and_put_atomic_evicts_lru() {
        let dir = temp_cache_dir("lru_eviction");
        let mut payload_a = b"\x7fELF".to_vec();
        payload_a.extend_from_slice(&[0x11u8; 200]);
        let mut payload_b = b"\x7fELF".to_vec();
        payload_b.extend_from_slice(&[0x22u8; 200]);
        let mut payload_c = b"\x7fELF".to_vec();
        payload_c.extend_from_slice(&[0x33u8; 200]);

        // Uncapped cache first to measure exact entry size (artifact + sidecar).
        let uncapped = DiskArtifactCache::new(&dir).with_max_bytes(None);
        let path_a = uncapped
            .put_atomic("entry_a", "so", &payload_a, true)
            .expect("put A");
        let path_b = uncapped
            .put_atomic("entry_b", "so", &payload_b, true)
            .expect("put B");

        // Backdate A older than B so A would normally be evicted first.
        let now = SystemTime::now();
        let old_a = now
            .checked_sub(Duration::from_secs(120))
            .unwrap_or(UNIX_EPOCH);
        let old_b = now
            .checked_sub(Duration::from_secs(60))
            .unwrap_or(UNIX_EPOCH);
        OpenOptions::new()
            .write(true)
            .open(&path_a)
            .expect("open A")
            .set_modified(old_a)
            .expect("set mtime A");
        OpenOptions::new()
            .write(true)
            .open(&path_b)
            .expect("open B")
            .set_modified(old_b)
            .expect("set mtime B");

        // Reading A via get_bytes must refresh A's mtime above B's.
        let hit_a = uncapped
            .get_bytes("entry_a", "so")
            .expect("get A")
            .expect("A hit");
        assert_eq!(hit_a, payload_a);
        let mtime_a = fs::metadata(&path_a)
            .expect("meta A")
            .modified()
            .expect("mtime A");
        let mtime_b = fs::metadata(&path_b)
            .expect("meta B")
            .modified()
            .expect("mtime B");
        assert!(
            mtime_a > mtime_b,
            "get_bytes must refresh mtime on hit (A={mtime_a:?}, B={mtime_b:?})"
        );

        // Cap enough for 2 entries (A + C), but not 3 (A + B + C).
        let report_two = uncapped.inspect().expect("inspect two");
        let cap_for_two = report_two.total_bytes;
        let capped = DiskArtifactCache::new(&dir).with_max_bytes(Some(cap_for_two));
        let path_c = capped
            .put_atomic("entry_c", "so", &payload_c, true)
            .expect("put C");

        // B (least recently used) must be evicted; A (recently hit) and C (newly written) remain.
        assert!(!path_b.exists(), "LRU entry B must be evicted");
        assert!(
            !capped.sidecar_path("entry_b", "so").exists(),
            "LRU entry B sidecar must be evicted"
        );
        assert!(path_a.exists(), "recently hit entry A must remain");
        assert!(path_c.exists(), "newly written entry C must remain");
        assert!(
            capped.sidecar_path("entry_c", "so").exists(),
            "newly written entry C sidecar must remain"
        );
        let report_after = capped.inspect().expect("inspect after C");
        assert!(
            report_after.total_bytes <= cap_for_two,
            "total bytes {} must stay <= cap {}",
            report_after.total_bytes,
            cap_for_two
        );

        // Even when a single new entry exceeds max_bytes, the newly written entry + sidecar
        // are protected while older entries are evicted.
        let tiny_cap = DiskArtifactCache::new(&dir).with_max_bytes(Some(10));
        let mut payload_d = b"\x7fELF".to_vec();
        payload_d.extend_from_slice(&[0x44u8; 256]);
        let path_d = tiny_cap
            .put_atomic("entry_d", "so", &payload_d, true)
            .expect("put D");
        assert!(
            !path_a.exists(),
            "older entry A must be evicted under tiny cap"
        );
        assert!(
            !path_c.exists(),
            "older entry C must be evicted under tiny cap"
        );
        assert!(path_d.exists(), "newly written entry D must be protected");
        assert!(
            tiny_cap.sidecar_path("entry_d", "so").exists(),
            "newly written entry D sidecar must be protected"
        );
        assert_eq!(
            tiny_cap.get_bytes("entry_d", "so").expect("get D"),
            Some(payload_d)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_put_atomic_gates_eviction_scans_below_cap_and_enforces_cap() {
        let dir = temp_cache_dir("gated_eviction_scans");
        let cache = DiskArtifactCache::new(&dir).with_max_bytes(Some(DEFAULT_CACHE_MAX_BYTES));
        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(&[0x5au8; 512]);

        // Writing 100 entries well below the 2 GiB cap should perform only the initial baseline
        // directory scan (O(1) scans instead of 100 scans).
        for i in 0..100u32 {
            let key = format!("below_cap_{i:04}");
            cache
                .put_atomic(&key, "so", &payload, true)
                .expect("put below cap");
        }
        let scans_100 = cache
            .eviction_state
            .eviction_scan_count
            .load(Ordering::Relaxed);
        assert_eq!(
            scans_100, 1,
            "expected 1 initial baseline scan for 100 writes below 2 GiB cap, got {scans_100}"
        );

        // Reaching the periodic reconciliation stride (256 writes) triggers one additional scan
        // and refreshes estimated_bytes from actual directory totals.
        for i in 100..300u32 {
            let key = format!("below_cap_{i:04}");
            cache
                .put_atomic(&key, "so", &payload, true)
                .expect("put below cap stride");
        }
        let scans_300 = cache
            .eviction_state
            .eviction_scan_count
            .load(Ordering::Relaxed);
        assert_eq!(
            scans_300, 2,
            "expected 2 scans across 300 writes below 2 GiB cap, got {scans_300}"
        );

        // Now verify a tight cap still enforces LRU eviction as soon as estimated usage exceeds it.
        let tight_dir = temp_cache_dir("gated_eviction_tight");
        let entry_probe = DiskArtifactCache::new(&tight_dir).with_max_bytes(None);
        entry_probe
            .put_atomic("probe_0", "so", &payload, true)
            .expect("put probe");
        let one_entry_bytes = entry_probe.inspect().expect("inspect probe").total_bytes;
        entry_probe.clear().expect("clear probe");

        let cap = one_entry_bytes.saturating_mul(3);
        let tight_cache = DiskArtifactCache::new(&tight_dir).with_max_bytes(Some(cap));
        tight_cache
            .eviction_state
            .eviction_scan_count
            .store(0, Ordering::Relaxed);

        for i in 0..8u32 {
            let key = format!("tight_{i:02}");
            let path = tight_cache
                .put_atomic(&key, "so", &payload, true)
                .expect("put tight");
            let mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000 + u64::from(i) * 10);
            OpenOptions::new()
                .write(true)
                .open(&path)
                .expect("open tight entry")
                .set_modified(mtime)
                .expect("set mtime");
        }
        let report = tight_cache.inspect().expect("inspect tight");
        assert!(
            report.total_bytes <= cap,
            "tight cache total_bytes {} exceeded cap {cap}",
            report.total_bytes
        );
        assert_eq!(report.entry_count, 3, "expected 3 surviving entries");
        assert!(
            !tight_cache.artifact_path("tight_00", "so").exists(),
            "oldest entry must be evicted"
        );
        assert!(
            tight_cache.artifact_path("tight_07", "so").exists(),
            "newest entry must survive"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&tight_dir);
    }

    #[test]
    fn test_prune_skips_hashing_evicted_entries_and_prune_with_verify_catches_corruption() {
        let dir = temp_cache_dir("prune_reorder_verify");
        let cache = DiskArtifactCache::new(&dir).with_max_bytes(None);
        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(&[0x33u8; 4096]);

        let now = SystemTime::now();
        let expired_time = now
            .checked_sub(Duration::from_secs(3600))
            .unwrap_or(UNIX_EPOCH);
        let older_time = now
            .checked_sub(Duration::from_secs(300))
            .unwrap_or(UNIX_EPOCH);
        let mid_time = now
            .checked_sub(Duration::from_secs(120))
            .unwrap_or(UNIX_EPOCH);
        let newest_time = now
            .checked_sub(Duration::from_secs(10))
            .unwrap_or(UNIX_EPOCH);

        let set_mtime = |path: &Path, t: SystemTime| {
            OpenOptions::new()
                .write(true)
                .open(path)
                .expect("open for mtime")
                .set_modified(t)
                .expect("set mtime");
        };

        let p_expired = cache
            .put_atomic("expired_01", "so", &payload, true)
            .expect("put expired");
        let p_over_budget = cache
            .put_atomic("over_budget_02", "so", &payload, true)
            .expect("put over_budget");
        let p_corrupt = cache
            .put_atomic("corrupt_body_03", "so", &payload, true)
            .expect("put corrupt");
        let p_valid = cache
            .put_atomic("valid_04", "so", &payload, true)
            .expect("put valid");

        set_mtime(&p_expired, expired_time);
        set_mtime(&p_over_budget, older_time);
        set_mtime(&p_corrupt, mid_time);
        set_mtime(&p_valid, newest_time);

        // Corrupt a body byte near the end of p_corrupt (magic header and length remain valid).
        {
            let mut f = OpenOptions::new()
                .write(true)
                .open(&p_corrupt)
                .expect("open corrupt");
            f.seek(SeekFrom::End(-1)).expect("seek end");
            f.write_all(&[0xff]).expect("flip last byte");
        }
        set_mtime(&p_corrupt, mid_time);

        // Also add a zero-byte artifact and an orphan sidecar.
        let zero_art = dir.join("zero_entry.so");
        fs::write(&zero_art, b"").expect("write zero artifact");
        let orphan_sc = dir.join("orphan_only.so.sha256");
        fs::write(&orphan_sc, b"{}").expect("write orphan sidecar");

        let one_entry_bytes = fs::metadata(&p_valid).expect("meta valid").len()
            + fs::metadata(cache.sidecar_path("valid_04", "so"))
                .expect("meta sc")
                .len();
        let cap_for_two = one_entry_bytes.saturating_mul(2);

        // 1. Default `prune` must evict expired, over-budget, zero-byte, and orphan files with
        //    ZERO streaming SHA-256 hash calls.
        STREAMING_VERIFY_CALLS.with(|c| c.set(0));
        let fast_rep = cache
            .prune(Some(Duration::from_secs(600)), Some(cap_for_two))
            .expect("default prune");
        let fast_hashes = STREAMING_VERIFY_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            fast_hashes, 0,
            "default prune must not run streaming SHA-256 verification"
        );
        assert!(!p_expired.exists(), "expired entry must be evicted");
        assert!(!p_over_budget.exists(), "over-budget entry must be evicted");
        assert!(!zero_art.exists(), "zero-byte artifact must be removed");
        assert!(!orphan_sc.exists(), "orphan sidecar must be removed");
        assert!(p_valid.exists(), "newest valid entry must survive");
        assert!(
            p_corrupt.exists(),
            "default prune skips full SHA-256 body verification on surviving entries"
        );
        assert!(fast_rep.removed_entries >= 3);

        // 2. Add expired, older-valid, and oldest-over-budget entries and run
        //    `prune_with_verify(..., true)`. Because verification runs newest-first BEFORE
        //    charging `max_bytes`, the newer corrupt entry (`corrupt_body_03`) is deleted without
        //    consuming budget, allowing the older valid entry (`older_valid_06`) to survive while
        //    the oldest over-budget entry (`oldest_over_budget_07`) is evicted without hashing.
        let oldest_time = now
            .checked_sub(Duration::from_secs(450))
            .unwrap_or(UNIX_EPOCH);
        let p_expired_2 = cache
            .put_atomic("expired_05", "so", &payload, true)
            .expect("put expired 2");
        let p_older_valid = cache
            .put_atomic("older_valid_06", "so", &payload, true)
            .expect("put older_valid");
        let p_oldest_over = cache
            .put_atomic("oldest_over_budget_07", "so", &payload, true)
            .expect("put oldest_over");
        set_mtime(&p_expired_2, expired_time);
        set_mtime(&p_older_valid, older_time);
        set_mtime(&p_oldest_over, oldest_time);

        STREAMING_VERIFY_CALLS.with(|c| c.set(0));
        let deep_rep = cache
            .prune_with_verify(Some(Duration::from_secs(600)), Some(cap_for_two), true)
            .expect("deep prune");
        let deep_hashes = STREAMING_VERIFY_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            deep_hashes, 3,
            "prune_with_verify(true) must verify valid_04, corrupt_body_03, and older_valid_06, \
             while skipping expired_05 and oldest_over_budget_07"
        );
        assert!(!p_expired_2.exists(), "expired_05 must be evicted");
        assert!(
            !p_corrupt.exists(),
            "prune_with_verify(true) must remove hash-corrupted newer entry"
        );
        assert!(
            p_older_valid.exists(),
            "newer corrupt entry must not evict older valid entry under max_bytes"
        );
        assert!(
            !p_oldest_over.exists(),
            "oldest_over_budget_07 must be evicted once budget is filled by valid entries"
        );
        assert!(p_valid.exists(), "valid surviving entry must remain");
        assert_eq!(deep_rep.removed_entries, 3);

        // 3. Confirm get_bytes still performs full SHA-256 verification on read.
        assert_eq!(
            cache.get_bytes("valid_04", "so").expect("get valid"),
            Some(payload)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_eviction_state_preserves_concurrent_deltas_across_scan() {
        let state = WriteEvictionState::default();
        state.estimated_bytes.fetch_add(1_000, Ordering::AcqRel);
        state.writes_since_scan.fetch_add(3, Ordering::AcqRel);

        // Simulate a scan starting at (1000 bytes, 3 writes), while a concurrent `put_atomic`
        // adds (400 bytes, 1 write) before the scan finishes with scanned total 800 bytes.
        let snapshot = state.begin_scan();
        state.estimated_bytes.fetch_add(400, Ordering::AcqRel);
        state.writes_since_scan.fetch_add(1, Ordering::AcqRel);
        state.finish_scan(snapshot, 800);

        assert!(state.initialized.load(Ordering::Acquire));
        assert_eq!(
            state.estimated_bytes.load(Ordering::Acquire),
            1_200,
            "finish_scan must preserve concurrent post-scan fetch_add byte delta"
        );
        assert_eq!(
            state.writes_since_scan.load(Ordering::Acquire),
            1,
            "finish_scan must preserve concurrent post-scan write count delta"
        );

        // Multi-threaded put_atomic stress test against a tight cap on the same cache root.
        let dir = temp_cache_dir("concurrent_write_eviction_state");
        let payload = {
            let mut buf = b"\x7fELF".to_vec();
            buf.extend_from_slice(&[0x55u8; 2048]);
            buf
        };
        let probe_cache = DiskArtifactCache::new(&dir).with_max_bytes(None);
        let probe_path = probe_cache
            .put_atomic("probe_entry", "so", &payload, true)
            .expect("put probe");
        let one_entry_bytes = fs::metadata(&probe_path).expect("meta probe").len()
            + fs::metadata(probe_cache.sidecar_path("probe_entry", "so"))
                .expect("meta sc")
                .len();
        probe_cache.clear().expect("clear probe");

        let cap = one_entry_bytes.saturating_mul(4);
        let shared_cache = DiskArtifactCache::new(&dir).with_max_bytes(Some(cap));
        let mut handles = Vec::new();
        for tid in 0..4u32 {
            let cache = shared_cache.clone();
            let bytes = payload.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..6u32 {
                    let key = format!("conc_t{tid}_k{i:02}");
                    cache
                        .put_atomic(&key, "so", &bytes, true)
                        .expect("concurrent put_atomic");
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread");
        }

        let report = shared_cache.inspect().expect("inspect after concurrent");
        assert!(
            report.total_bytes <= cap.saturating_add(one_entry_bytes.saturating_mul(4)),
            "concurrent eviction must keep cache bounded near cap {cap}, got {}",
            report.total_bytes
        );
        assert!(
            shared_cache
                .eviction_state
                .initialized
                .load(Ordering::Acquire),
            "eviction state must be initialized after concurrent writes"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_maintenance_methods_preserve_toolchain_and_lock_policies() {
        let dir = temp_cache_dir("toolchain_lock_policies");
        let cache = DiskArtifactCache::new(&dir);

        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(&[0x11u8; 64]);
        let art_path = cache
            .put_atomic("keep_entry", "so", &payload, true)
            .expect("put keep_entry");
        let sc_path = cache.sidecar_path("keep_entry", "so");
        let expected_entry_bytes = fs::metadata(&art_path).expect("meta art").len()
            + fs::metadata(&sc_path).expect("meta sc").len();

        // Write a .toolchain.* marker via record_compiler_version.
        cache.record_compiler_version("cc", "cc-version-test-1.0");
        let toolchain_path = cache.toolchain_version_path("cc");
        assert!(toolchain_path.is_file(), "toolchain marker must exist");

        // Write three .lock.* files: fresh (now), mid-age (120s: > 60s lock age, < 3600s temp age),
        // and stale (3700s: >= 3600s temp age).
        let now = SystemTime::now();
        let fresh_lock = dir.join(".lock.fresh.so");
        let mid_lock = dir.join(".lock.mid.so");
        let stale_lock = dir.join(".lock.stale.so");
        fs::write(&fresh_lock, b"fresh-lock").expect("write fresh lock");
        fs::write(&mid_lock, b"mid-age-lock").expect("write mid lock");
        fs::write(&stale_lock, b"stale-lock-payload").expect("write stale lock");
        let stale_lock_len = fs::metadata(&stale_lock).expect("meta stale lock").len();

        let mid_time = now
            .checked_sub(Duration::from_secs(120))
            .unwrap_or(UNIX_EPOCH);
        let stale_time = now
            .checked_sub(STALE_TEMP_FILE_MAX_AGE + Duration::from_secs(100))
            .unwrap_or(UNIX_EPOCH);
        OpenOptions::new()
            .write(true)
            .open(&mid_lock)
            .expect("open mid lock")
            .set_modified(mid_time)
            .expect("set mid lock mtime");
        OpenOptions::new()
            .write(true)
            .open(&stale_lock)
            .expect("open stale lock")
            .set_modified(stale_time)
            .expect("set stale lock mtime");

        // 1. inspect_with_verify: excludes .toolchain.* from total_bytes and counts only .lock.*
        //    files aged >= STALE_TEMP_FILE_MAX_AGE (3600s), not mid-age (120s) or fresh locks.
        for verify in [false, true] {
            let report = cache.inspect_with_verify(verify).expect("inspect");
            assert!(report.exists);
            assert_eq!(report.entry_count, 1);
            assert_eq!(report.orphan_temp_files, 1);
            assert_eq!(report.total_bytes, expected_entry_bytes + stale_lock_len);
        }

        // 2. evict_lru_to_cap_best_effort: keeps .toolchain.* and all .lock.* files even under a
        //    tiny cap that evicts unprotected artifacts.
        let capped = DiskArtifactCache::new(&dir).with_max_bytes(Some(1));
        capped.evict_lru_to_cap_best_effort("other_protected", "so");
        assert!(!art_path.exists(), "unprotected artifact must be evicted");
        assert!(toolchain_path.is_file(), "evict must keep .toolchain.*");
        assert!(fresh_lock.is_file(), "evict must keep fresh .lock.*");
        assert!(mid_lock.is_file(), "evict must keep mid-age .lock.*");
        assert!(stale_lock.is_file(), "evict must keep stale .lock.*");

        // 3. prune(None, None): keeps .toolchain.*, fresh .lock.*, and mid-age (120s) .lock.*,
        //    while removing only the stale (>= 3600s) .lock.* file.
        let prune_report = cache.prune(None, None).expect("prune");
        assert_eq!(prune_report.removed_entries, 0);
        assert_eq!(prune_report.removed_files, 1);
        assert_eq!(prune_report.freed_bytes, stale_lock_len);
        assert!(!stale_lock.exists(), "prune must remove stale .lock.*");
        assert!(fresh_lock.is_file(), "prune must keep fresh .lock.*");
        assert!(mid_lock.is_file(), "prune must keep mid-age .lock.*");
        assert!(toolchain_path.is_file(), "prune must keep .toolchain.*");

        // 4. clear(): removes .toolchain.* markers and all remaining .lock.* files.
        let clear_report = cache.clear().expect("clear");
        assert_eq!(clear_report.removed_files, 3);
        assert!(!toolchain_path.exists(), "clear must remove .toolchain.*");
        assert!(!fresh_lock.exists(), "clear must remove fresh .lock.*");
        assert!(!mid_lock.exists(), "clear must remove mid-age .lock.*");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_maintenance_methods_skip_symlinks_and_validate_root() {
        let base = temp_cache_dir("symlinks_and_root_validation");
        let cache_dir = base.join("cache");
        let outside_dir = base.join("outside");
        fs::create_dir(&outside_dir).expect("create outside dir");

        let cache = DiskArtifactCache::new(&cache_dir);
        let mut payload = b"\x7fELF".to_vec();
        payload.extend_from_slice(&[0x22u8; 64]);
        let real_art = cache
            .put_atomic("real_entry", "so", &payload, true)
            .expect("put real_entry");

        // Create external target files and symlink them into the cache root under every bucket
        // naming convention (.so, .sha256, .tmp.*, .lock.*, .toolchain.*).
        let outside_target = outside_dir.join("victim.bin");
        fs::write(&outside_target, b"\x7fELFvictim-target-bytes").expect("write target");
        let sym_names = [
            "symlink_art.so",
            "symlink_sc.so.sha256",
            ".tmp.symlink",
            ".lock.symlink.so",
            ".toolchain.symlink.version",
        ];
        for name in sym_names {
            std::os::unix::fs::symlink(&outside_target, cache_dir.join(name))
                .expect("create symlink");
        }

        // inspect_with_verify ignores all symlinks inside the cache root.
        let report = cache.inspect_with_verify(false).expect("inspect");
        assert_eq!(report.entry_count, 1);
        assert_eq!(report.corrupt_entries, 0);
        assert_eq!(report.orphan_sidecars, 0);
        assert_eq!(report.orphan_temp_files, 0);

        // evict_lru_to_cap_best_effort leaves symlinks and their targets untouched.
        let capped = DiskArtifactCache::new(&cache_dir).with_max_bytes(Some(1));
        capped.evict_lru_to_cap_best_effort("real_entry", "so");
        assert!(real_art.is_file(), "protected entry must remain");
        for name in sym_names {
            assert!(
                fs::symlink_metadata(cache_dir.join(name)).is_ok(),
                "evict must leave symlink {name} untouched"
            );
        }

        // prune and clear leave symlinks and outside target untouched.
        let _ = cache.prune(Some(Duration::ZERO), Some(0)).expect("prune");
        let _ = cache.clear().expect("clear");
        for name in sym_names {
            assert!(
                fs::symlink_metadata(cache_dir.join(name)).is_ok(),
                "prune/clear must leave symlink {name} untouched"
            );
        }
        assert!(
            outside_target.is_file(),
            "symlink target must remain intact"
        );

        // evict_lru_to_cap_best_effort on a symlinked root returns early without touching target.
        let real_art_again = cache
            .put_atomic("victim_entry", "so", &payload, true)
            .expect("put victim_entry");
        let link_root = base.join("link_root");
        std::os::unix::fs::symlink(&cache_dir, &link_root).expect("create root symlink");
        let link_cache = DiskArtifactCache::new(&link_root).with_max_bytes(Some(1));
        link_cache.evict_lru_to_cap_best_effort("other", "so");
        assert!(
            real_art_again.is_file(),
            "best-effort evict must not traverse a symlinked cache root"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
