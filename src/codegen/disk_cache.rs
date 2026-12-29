//! Content-addressed persistent disk cache for compiled native artifacts (`.so`, `.o`, `.a`,
//! and JIT benchmark binaries) plus AOT shared-library JSON sidecar metadata.

use crate::codegen::TargetConfig;
use crate::ir::hash::{FNV_OFFSET_BASIS, compute_module_structural_hash, fnv1a_bytes, fnv1a_u64};
use crate::ir::{Module, PrintOptions, ResourceEmitPolicy, print_mlir_with_options};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

const MAX_EXTERNAL_HASH_SLICE_BYTES: u64 = 64 * 1024 * 1024;

/// Computes the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize_hex()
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

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolves the effective disk cache directory from an explicit override or [`CACHE_DIR_ENV`].
///
/// Disk caching is strictly opt-in: returns `None` when neither an explicit non-empty directory
/// nor a non-empty `CASTFORGE_CACHE_DIR` environment variable is configured.
pub fn resolve_cache_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit
        && !path.as_os_str().is_empty()
    {
        return Some(path.to_path_buf());
    }
    std::env::var_os(CACHE_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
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

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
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
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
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
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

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
        hasher.update_len_prefixed(b"ns", namespace.as_bytes());
        hasher.update_len_prefixed(b"compiler_version", env!("CARGO_PKG_VERSION").as_bytes());
        hasher.update_len_prefixed(
            b"abi_version",
            &crate::ffi::CASTFORGE_ABI_VERSION.to_le_bytes(),
        );
        let host_triple = current_host_triple();
        hasher.update_len_prefixed(b"host_triple", host_triple.as_bytes());

        let ir_hash = compute_module_structural_hash(module);
        hasher.update_len_prefixed(b"ir_hash", &ir_hash.to_le_bytes());
        let canonical_ir = print_mlir_with_options(
            module,
            PrintOptions {
                emit_resources: ResourceEmitPolicy::Never,
                ..PrintOptions::default()
            },
        );
        hasher.update_len_prefixed(b"canonical_ir", canonical_ir.as_bytes());

        let mut sym_hash = fnv1a_bytes(
            FNV_OFFSET_BASIS,
            module.name.as_deref().unwrap_or("").as_bytes(),
        );
        hasher.update_len_prefixed(
            b"module_name",
            module.name.as_deref().unwrap_or("").as_bytes(),
        );
        for fn_id in module.functions() {
            let sym = module.ops[fn_id]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .unwrap_or("unnamed");
            sym_hash = fnv1a_u64(sym_hash, sym.len() as u64);
            sym_hash = fnv1a_bytes(sym_hash, sym.as_bytes());
            hasher.update_len_prefixed(b"fn_sym", sym.as_bytes());
        }
        hasher.update_len_prefixed(b"sym_hash", &sym_hash.to_le_bytes());

        // Hash out-of-line weights in deterministic name order so weight updates invalidate cache.
        let mut tensor_entries: Vec<(&String, &crate::ir::TensorEntry)> =
            module.tensor_store.iter().collect();
        tensor_entries.sort_unstable_by_key(|(a, _)| *a);
        hasher.update_len_prefixed(
            b"tensor_count",
            &(tensor_entries.len() as u64).to_le_bytes(),
        );
        for (name, entry) in tensor_entries {
            hasher.update_len_prefixed(b"t_name", name.as_bytes());
            let ty_str = format!("{}", entry.ty);
            hasher.update_len_prefixed(b"t_ty", ty_str.as_bytes());
            hash_tensor_backing(&mut hasher, &entry.backing);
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
        let cfg_json = serde_json::to_string(config).unwrap_or_else(|_| format!("{config:?}"));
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
/// - `namespace` (e.g. `"native-c"` or `"jit-bench"`)
/// - Structural IR hash (`compute_module_structural_hash`)
/// - Module name and all `func.func` `sym_name`s
/// - Out-of-line `TensorStore` weights (sorted by name, including dtype, shape, and raw bytes)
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

fn hash_tensor_backing(hasher: &mut Sha256, backing: &crate::ir::TensorBacking) {
    use crate::ir::{GgmlBlockStorage, TensorBacking};
    match backing {
        TensorBacking::InMemory(bytes) => {
            hasher.update_len_prefixed(b"backing_mem", bytes);
        }
        TensorBacking::F32Data(vals) => {
            hasher.update_len_prefixed(b"backing_f32_len", &(vals.len() as u64).to_le_bytes());
            for v in vals {
                hasher.update(&v.to_bits().to_le_bytes());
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
            for &x in data {
                hasher.update(&[x as u8]);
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
                    hash_external_file_ref(hasher, b"backing_qblk", path, *offset, *length);
                }
            }
        }
        TensorBacking::ExternalFile {
            path,
            offset,
            length,
        } => {
            hash_external_file_ref(hasher, b"backing_ext", path, *offset, *length);
        }
        TensorBacking::Symbolic => {
            hasher.update_len_prefixed(b"backing_sym", b"1");
        }
    }
}

fn hash_external_file_ref(hasher: &mut Sha256, tag: &[u8], path: &Path, offset: u64, length: u64) {
    hasher.update_len_prefixed(tag, path.to_string_lossy().as_bytes());
    hasher.update_len_prefixed(b"ext_off", &offset.to_le_bytes());
    hasher.update_len_prefixed(b"ext_len", &length.to_le_bytes());
    if let Ok(meta) = fs::metadata(path) {
        hasher.update_len_prefixed(b"ext_file_len", &meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified()
            && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
        {
            hasher.update_len_prefixed(b"ext_mtime_s", &dur.as_secs().to_le_bytes());
            hasher.update_len_prefixed(b"ext_mtime_ns", &dur.subsec_nanos().to_le_bytes());
        }
    }
    if length <= MAX_EXTERNAL_HASH_SLICE_BYTES
        && let Ok(mut f) = fs::File::open(path)
    {
        use std::io::{Read, Seek, SeekFrom};
        if f.seek(SeekFrom::Start(offset)).is_ok() {
            let mut buf = Vec::with_capacity(length.min(1024 * 1024) as usize);
            if f.take(length).read_to_end(&mut buf).is_ok() {
                hasher.update_len_prefixed(b"ext_data", &buf);
            }
        }
    }
}

/// Content-addressed persistent disk cache storing compiled native binaries with atomic writes.
#[derive(Debug, Clone)]
pub struct DiskArtifactCache {
    root: PathBuf,
}

impl DiskArtifactCache {
    /// Creates a [`DiskArtifactCache`] rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Returns the cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the deterministic path for an artifact with `key` and extension `ext`.
    pub fn artifact_path(&self, key: &str, ext: &str) -> PathBuf {
        self.root.join(format!("{key}.{ext}"))
    }

    /// Validates `key` and `ext` against path traversal and returns the artifact path.
    pub fn validated_artifact_path(&self, key: &str, ext: &str) -> Result<PathBuf> {
        validate_cache_key(key)?;
        validate_cache_ext(ext)?;
        Ok(self.root.join(format!("{key}.{ext}")))
    }

    /// Returns the path to a cached artifact if it already exists as a regular non-symlink file.
    pub fn get_path(&self, key: &str, ext: &str) -> Option<PathBuf> {
        let path = self.validated_artifact_path(key, ext).ok()?;
        fs::symlink_metadata(&path)
            .is_ok_and(|m| m.file_type().is_file())
            .then_some(path)
    }

    /// Reads cached artifact bytes if present as a regular non-symlink file on disk.
    pub fn get_bytes(&self, key: &str, ext: &str) -> Result<Option<Vec<u8>>> {
        let path = self.validated_artifact_path(key, ext)?;
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_file() => {}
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
        }
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e)
                .with_context(|| format!("Failed to read cached artifact `{}`", path.display())),
        }
    }

    /// Atomically writes `bytes` to `<root>/<key>.<ext>` via a same-directory temporary file and
    /// `rename(2)`, ensuring concurrent readers never observe a partially written binary.
    pub fn put_atomic(
        &self,
        key: &str,
        ext: &str,
        bytes: &[u8],
        executable: bool,
    ) -> Result<PathBuf> {
        let final_path = self.validated_artifact_path(key, ext)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            if !self.root.exists() {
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
            }
        }
        #[cfg(not(unix))]
        fs::create_dir_all(&self.root).with_context(|| {
            format!(
                "Failed to create disk cache directory `{}`",
                self.root.display()
            )
        })?;
        let pid = std::process::id();

        let (tmp_path, mut file) = loop {
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = self.root.join(format!(".tmp.{key}.{pid}.{seq}.{ext}"));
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
            file.sync_all()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = if executable { 0o700 } else { 0o600 };
                file.set_permissions(fs::Permissions::from_mode(mode))?;
            }
            #[cfg(not(unix))]
            let _ = executable;
            drop(file);
            fs::rename(&tmp_path, &final_path).with_context(|| {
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
        Ok(final_path)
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

/// Companion JSON sidecar metadata emitted alongside precompiled `.so` libraries by
/// `castforge codegen -t lib` (`<lib_path>.castforge.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    /// CastForge C ABI version (must match [`crate::ffi::CASTFORGE_ABI_VERSION`]).
    pub abi_version: u32,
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
}

impl ArtifactMetadata {
    /// Validates ABI version, host triple, and compiled-session `f32` static tensor constraints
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
        if self.inputs.len() > 8 {
            return Err(format!(
                "Precompiled artifact supports at most 8 inputs, got {}",
                self.inputs.len()
            ));
        }
        if self.outputs.len() != 1 {
            return Err(format!(
                "Precompiled artifact requires exactly 1 output, got {}",
                self.outputs.len()
            ));
        }
        let f32_code = crate::ffi::CastForgeDType::F32 as i32;
        for (kind, specs) in [("input", &self.inputs), ("output", &self.outputs)] {
            for (idx, spec) in specs.iter().enumerate() {
                if spec.shape.iter().any(|&d| d < 0) {
                    return Err(format!(
                        "Precompiled artifact requires static non-negative shapes; \
                         {kind} {idx} (`{}`) has shape {:?}",
                        spec.name, spec.shape
                    ));
                }
                if spec.dtype_code != f32_code || spec.dtype != "f32" {
                    return Err(format!(
                        "Precompiled artifact requires `f32` (code {f32_code}) tensors; \
                         {kind} {idx} (`{}`) has dtype `{}` (code {})",
                        spec.name, spec.dtype, spec.dtype_code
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
                let expected_bytes = expected_elems.checked_mul(4).ok_or_else(|| {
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
