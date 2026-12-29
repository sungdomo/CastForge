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
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

const CACHE_KEY_VERSION: &str = "v2";
const HASH_CHUNK_BYTES: usize = 4096;
const FULL_EXTERNAL_HASH_CHUNK_BYTES: usize = 64 * 1024;
const MAX_EXTERNAL_HASH_SLICE_BYTES: u64 = 64 * 1024 * 1024;
const EXTERNAL_SAMPLE_BYTES: usize = 4096;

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
        let (blocks, rem) = data.as_chunks::<64>();
        for block in blocks {
            Self::compress(&mut self.state, block);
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

/// Compiled-kernel session entry-point ABI version (`__cf_session_entry`) recorded in
/// [`ArtifactMetadata::session_abi_version`].
pub const ARTIFACT_SESSION_ABI_VERSION: u32 = 2;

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
        if self.session_abi_version != ARTIFACT_SESSION_ABI_VERSION {
            return Err(format!(
                "Unsupported compiled session ABI version `{}` \
                 (runtime supports session ABI version `{ARTIFACT_SESSION_ABI_VERSION}`); \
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
