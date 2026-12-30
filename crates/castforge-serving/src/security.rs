//! Per-tenant HKDF key derivation, AES-GCM authenticated framing, and constant-time API key
//! verification.

use crate::{ServingError, ServingResult};
use aes_gcm::{
    Aes128Gcm, Aes256Gcm, KeyInit, Nonce, Tag,
    aead::{AeadInOut, common::Generate},
};
use hkdf::Hkdf;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::Arc;
use subtle::{Choice, ConstantTimeEq};
use zeroize::Zeroize;

/// Wire format version for authenticated encryption frames
/// (`[1B version][12B IV][ciphertext][16B tag]`).
pub const AESGCM_WIRE_VERSION: u8 = 1;

/// 96-bit (12-byte) initialization vector length for AEAD frames.
pub const AESGCM_IV_BYTES: usize = 12;

/// 128-bit (16-byte) authentication tag length for AEAD frames.
pub const AESGCM_TAG_BYTES: usize = 16;

/// Total byte overhead added by an AEAD frame (`1 + 12 + 16 = 29` bytes).
pub const AESGCM_FRAME_OVERHEAD_BYTES: usize = 1 + AESGCM_IV_BYTES + AESGCM_TAG_BYTES;

/// Minimum accepted master key length in bytes (128 bits).
pub const MIN_MASTER_KEY_BYTES: usize = 16;

/// Maximum number of derived per-tenant DEKs retained in the provider cache.
pub const MAX_CACHED_TENANTS: usize = 4096;

pub(crate) fn zeroize_slice(buf: &mut [u8]) {
    buf.zeroize();
}

fn generate_csprng_nonce() -> ServingResult<[u8; AESGCM_IV_BYTES]> {
    <[u8; AESGCM_IV_BYTES]>::try_generate()
        .map_err(|e| ServingError::auth(format!("aesgcm: failed to generate CSPRNG nonce: {e}")))
}

fn build_frame_aad(
    version: u8,
    iv: &[u8],
    plaintext_len: usize,
    cache_salt: &str,
    context: &[u8],
) -> Vec<u8> {
    let salt_bytes = cache_salt.as_bytes();
    let salt_len = u32::try_from(salt_bytes.len()).unwrap_or(u32::MAX);
    let ctx_len = u32::try_from(context.len()).unwrap_or(u32::MAX);
    let cap = 1 + iv.len() + 8 + 4 + salt_bytes.len() + 4 + context.len();
    let mut aad = Vec::with_capacity(cap);
    aad.push(version);
    aad.extend_from_slice(iv);
    aad.extend_from_slice(&(plaintext_len as u64).to_le_bytes());
    aad.extend_from_slice(&salt_len.to_le_bytes());
    aad.extend_from_slice(salt_bytes);
    aad.extend_from_slice(&ctx_len.to_le_bytes());
    aad.extend_from_slice(context);
    aad
}

// Always stored behind `Arc<AesCipher>`, so keeping variants inline avoids double indirection.
#[allow(clippy::large_enum_variant)]
pub(crate) enum AesCipher {
    Aes128(Aes128Gcm),
    Aes256(Aes256Gcm),
}

impl AesCipher {
    fn from_key(dek: &[u8]) -> ServingResult<Self> {
        if dek.len() == 16 {
            Aes128Gcm::new_from_slice(dek)
                .map(Self::Aes128)
                .map_err(|_| ServingError::auth("aesgcm serde: invalid AES-128 key"))
        } else {
            Aes256Gcm::new_from_slice(dek)
                .map(Self::Aes256)
                .map_err(|_| ServingError::auth("aesgcm serde: invalid AES-256 key"))
        }
    }

    fn encrypt_in_place_detached(
        &self,
        iv: &[u8; AESGCM_IV_BYTES],
        associated_data: &[u8],
        buffer: &mut [u8],
    ) -> aes_gcm::aead::Result<Tag> {
        let nonce = Nonce::from(*iv);
        match self {
            Self::Aes128(cipher) => {
                cipher.encrypt_inout_detached(&nonce, associated_data, buffer.into())
            }
            Self::Aes256(cipher) => {
                cipher.encrypt_inout_detached(&nonce, associated_data, buffer.into())
            }
        }
    }

    fn decrypt_in_place_detached(
        &self,
        iv: &[u8; AESGCM_IV_BYTES],
        associated_data: &[u8],
        buffer: &mut [u8],
        provided_tag: &[u8; AESGCM_TAG_BYTES],
    ) -> aes_gcm::aead::Result<()> {
        let nonce = Nonce::from(*iv);
        let tag = Tag::from(*provided_tag);
        match self {
            Self::Aes128(cipher) => {
                cipher.decrypt_inout_detached(&nonce, associated_data, buffer.into(), &tag)
            }
            Self::Aes256(cipher) => {
                cipher.decrypt_inout_detached(&nonce, associated_data, buffer.into(), &tag)
            }
        }
    }
}

#[derive(Clone)]
struct CachedTenantEntry {
    dek: Vec<u8>,
    cipher: Arc<AesCipher>,
}

impl Drop for CachedTenantEntry {
    fn drop(&mut self) {
        zeroize_slice(&mut self.dek);
    }
}

/// Domain-separated per-tenant (`cache_salt`) key derivation provider with bounded caching.
#[derive(Clone)]
pub struct HkdfTenantKeyProvider {
    master_key: Vec<u8>,
    key_len: usize,
    info_prefix: Vec<u8>,
    cache: HashMap<Arc<str>, CachedTenantEntry>,
    order: VecDeque<Arc<str>>,
}

impl fmt::Debug for HkdfTenantKeyProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HkdfTenantKeyProvider")
            .field("key_len", &self.key_len)
            .field("cached_tenants", &self.cache.len())
            .field("master_key", &"[REDACTED]")
            .finish()
    }
}

impl Drop for HkdfTenantKeyProvider {
    fn drop(&mut self) {
        zeroize_slice(&mut self.master_key);
    }
}

impl HkdfTenantKeyProvider {
    /// Creates a new key provider for `aes_bits` (`128` or `256`).
    pub fn new(master_key: Vec<u8>, aes_bits: usize, info_prefix: Vec<u8>) -> ServingResult<Self> {
        if master_key.len() < MIN_MASTER_KEY_BYTES {
            return Err(ServingError::auth(format!(
                "master_key must be at least {MIN_MASTER_KEY_BYTES} bytes, got {}",
                master_key.len()
            )));
        }
        if aes_bits != 128 && aes_bits != 256 {
            return Err(ServingError::auth(format!(
                "aes_bits must be one of (128, 256), got {aes_bits}"
            )));
        }
        Ok(Self {
            master_key,
            key_len: aes_bits / 8,
            info_prefix,
            cache: HashMap::new(),
            order: VecDeque::new(),
        })
    }

    /// Returns the derived key length in bytes (`16` or `32`).
    #[must_use]
    pub fn key_len(&self) -> usize {
        self.key_len
    }

    fn derive_and_cache_entry(&mut self, cache_salt: &str) -> ServingResult<&CachedTenantEntry> {
        let hk = Hkdf::<Sha256>::new(Some(cache_salt.as_bytes()), &self.master_key);
        let mut derived = vec![0u8; self.key_len];
        let mut info = Vec::with_capacity(self.info_prefix.len() + 1 + cache_salt.len());
        info.extend_from_slice(&self.info_prefix);
        info.push(b':');
        info.extend_from_slice(cache_salt.as_bytes());
        hk.expand(&info, &mut derived)
            .map_err(|_| ServingError::auth("HKDF-SHA256 expansion failed"))?;
        let cipher = match AesCipher::from_key(&derived) {
            Ok(c) => Arc::new(c),
            Err(e) => {
                zeroize_slice(&mut derived);
                return Err(e);
            }
        };
        if self.cache.len() >= MAX_CACHED_TENANTS
            && let Some(oldest) = self.order.pop_front()
        {
            self.cache.remove(&oldest);
        }
        let key: Arc<str> = Arc::from(cache_salt);
        self.order.push_back(Arc::clone(&key));
        self.cache.insert(
            key,
            CachedTenantEntry {
                dek: derived,
                cipher,
            },
        );
        debug_assert_eq!(self.cache.len(), self.order.len());
        self.cache
            .get(cache_salt)
            .ok_or_else(|| ServingError::auth("aesgcm: failed to retrieve cached tenant entry"))
    }

    /// Derives and caches the tenant key for a non-empty `cache_salt` using HKDF-SHA256.
    pub fn get_key(&mut self, cache_salt: &str) -> ServingResult<Vec<u8>> {
        if cache_salt.is_empty() {
            return Err(ServingError::invalid_arg("cache_salt must be non-empty"));
        }
        if let Some(existing) = self.cache.get(cache_salt) {
            return Ok(existing.dek.clone());
        }
        self.derive_and_cache_entry(cache_salt)
            .map(|entry| entry.dek.clone())
    }

    /// Derives and caches the pre-initialized AES-GCM cipher for a non-empty `cache_salt`.
    pub(crate) fn get_cipher(&mut self, cache_salt: &str) -> ServingResult<Arc<AesCipher>> {
        if cache_salt.is_empty() {
            return Err(ServingError::invalid_arg("cache_salt must be non-empty"));
        }
        if let Some(existing) = self.cache.get(cache_salt) {
            return Ok(Arc::clone(&existing.cipher));
        }
        self.derive_and_cache_entry(cache_salt)
            .map(|entry| Arc::clone(&entry.cipher))
    }

    /// Returns the number of cached tenant keys.
    #[must_use]
    pub fn cached_tenant_count(&self) -> usize {
        self.cache.len()
    }
}

/// At-rest authenticated frame serializer and deserializer keyed per `cache_salt`.
///
/// # Nonce Limit & Key Rotation
/// Frames use random 96-bit nonces generated via `OsRng`. Under NIST SP 800-38D §8.3, a single
/// per-tenant derived key must not exceed $2^{32}$ encryptions (~4.29 billion frames); rotate the
/// master key or `cache_salt` before approaching that bound.
#[derive(Clone)]
pub struct AesGcmFrameSerde {
    key_provider: HkdfTenantKeyProvider,
}

impl fmt::Debug for AesGcmFrameSerde {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AesGcmFrameSerde")
            .field("key_provider", &self.key_provider)
            .finish()
    }
}

impl AesGcmFrameSerde {
    /// Creates an [`AesGcmFrameSerde`] backed by `key_provider`.
    #[must_use]
    pub fn new(key_provider: HkdfTenantKeyProvider) -> Self {
        Self { key_provider }
    }

    /// Returns a reference to the underlying key provider.
    #[must_use]
    pub fn key_provider(&self) -> &HkdfTenantKeyProvider {
        &self.key_provider
    }

    /// Returns a mutable reference to the underlying key provider.
    pub fn key_provider_mut(&mut self) -> &mut HkdfTenantKeyProvider {
        &mut self.key_provider
    }

    /// Returns the exact serialized frame size (`plaintext_len + 29` bytes).
    #[must_use]
    pub const fn estimate_serialized_size(plaintext_len: usize) -> usize {
        plaintext_len + AESGCM_FRAME_OVERHEAD_BYTES
    }

    /// Encrypts `src` into `[1B version][12B iv][ciphertext][16B tag]`.
    pub fn serialize(&mut self, src: &[u8], cache_salt: &str) -> ServingResult<Vec<u8>> {
        self.serialize_with_context(src, cache_salt, &[])
    }

    /// Encrypts `src` binding `cache_salt`, frame metadata, and `context_aad` into AAD.
    pub fn serialize_with_context(
        &mut self,
        src: &[u8],
        cache_salt: &str,
        context_aad: &[u8],
    ) -> ServingResult<Vec<u8>> {
        let cipher = self.key_provider.get_cipher(cache_salt)?;
        let iv = generate_csprng_nonce()?;
        let cap = src
            .len()
            .checked_add(AESGCM_FRAME_OVERHEAD_BYTES)
            .ok_or_else(|| ServingError::auth("aesgcm serde: frame size overflow"))?;
        let mut out = Vec::with_capacity(cap);
        out.push(AESGCM_WIRE_VERSION);
        out.extend_from_slice(&iv);
        let ct_start = out.len();
        out.extend_from_slice(src);
        let aad = build_frame_aad(AESGCM_WIRE_VERSION, &iv, src.len(), cache_salt, context_aad);
        let tag = cipher
            .encrypt_in_place_detached(&iv, &aad, &mut out[ct_start..])
            .map_err(|_| ServingError::auth("aesgcm serde: encryption failed"))?;
        out.extend_from_slice(tag.as_slice());
        Ok(out)
    }

    /// Decrypts and authenticates `src` into `dst`.
    pub fn deserialize(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        cache_salt: &str,
    ) -> ServingResult<()> {
        self.deserialize_with_context(src, dst, cache_salt, &[])
    }

    /// Decrypts and authenticates `src` into `dst`, verifying AAD. Zeroizes `dst` on failure.
    pub fn deserialize_with_context(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        cache_salt: &str,
        context_aad: &[u8],
    ) -> ServingResult<()> {
        let plaintext_len = dst.len();
        let frame_end = 1usize
            .checked_add(AESGCM_IV_BYTES)
            .and_then(|n| n.checked_add(plaintext_len))
            .and_then(|n| n.checked_add(AESGCM_TAG_BYTES))
            .ok_or_else(|| ServingError::auth("aesgcm serde: frame size overflow"))?;
        if src.len() < frame_end || src[0] != AESGCM_WIRE_VERSION {
            zeroize_slice(dst);
            return Err(ServingError::protocol(
                "aesgcm serde: malformed frame or unknown version",
            ));
        }
        let iv: &[u8; AESGCM_IV_BYTES] = src[1..1 + AESGCM_IV_BYTES]
            .try_into()
            .map_err(|_| ServingError::protocol("aesgcm serde: invalid IV length"))?;
        let ct_start = 1 + AESGCM_IV_BYTES;
        let ct_end = ct_start + plaintext_len;
        let ciphertext = &src[ct_start..ct_end];
        let provided_tag: &[u8; AESGCM_TAG_BYTES] = src[ct_end..frame_end]
            .try_into()
            .map_err(|_| ServingError::protocol("aesgcm serde: invalid tag length"))?;

        let cipher = match self.key_provider.get_cipher(cache_salt) {
            Ok(c) => c,
            Err(e) => {
                zeroize_slice(dst);
                return Err(e);
            }
        };
        dst.copy_from_slice(ciphertext);
        let aad = build_frame_aad(
            AESGCM_WIRE_VERSION,
            iv,
            plaintext_len,
            cache_salt,
            context_aad,
        );
        if cipher
            .decrypt_in_place_detached(iv, &aad, dst, provided_tag)
            .is_err()
        {
            zeroize_slice(dst);
            return Err(ServingError::auth(
                "aesgcm serde: authentication tag mismatch (tampered ciphertext or wrong key)",
            ));
        }
        Ok(())
    }
}

fn validate_header_token(key: &str, source: Option<&str>) -> ServingResult<()> {
    let prefix = match source.map(str::trim).filter(|s| !s.is_empty()) {
        Some(label) => format!("API key from {label}"),
        None => "API key".to_string(),
    };
    if key.is_empty() {
        return Err(ServingError::auth(format!("{prefix} must not be empty")));
    }
    if key.chars().any(|c| c.is_control() && c != '\t') {
        return Err(ServingError::auth(format!(
            "{prefix} must not contain control characters or newlines"
        )));
    }
    if key.chars().any(char::is_whitespace) {
        return Err(ServingError::auth(format!(
            "{prefix} must not contain whitespace"
        )));
    }
    Ok(())
}

/// Constant-time bearer-token verifier supporting key rotation without exposing key material.
#[derive(Clone)]
pub struct ApiKeyVerifier {
    key_digests: Vec<[u8; 32]>,
}

impl Drop for ApiKeyVerifier {
    fn drop(&mut self) {
        for digest in &mut self.key_digests {
            zeroize_slice(digest);
        }
    }
}

impl ApiKeyVerifier {
    /// Creates a new [`ApiKeyVerifier`] from accepted plaintext API keys.
    pub fn new<I, S>(api_keys: I) -> ServingResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::from_labeled_keys(api_keys.into_iter().map(|key| ("", key)))
    }

    /// Creates a new [`ApiKeyVerifier`] from `(source_label, plaintext_key)` pairs so validation
    /// errors name the caller's source without exposing secret values.
    pub fn from_labeled_keys<I, L, S>(api_keys: I) -> ServingResult<Self>
    where
        I: IntoIterator<Item = (L, S)>,
        L: AsRef<str>,
        S: AsRef<str>,
    {
        let mut key_digests = Vec::new();
        for (source, key) in api_keys {
            let key_str = key.as_ref();
            validate_header_token(key_str, Some(source.as_ref()))?;
            let digest: [u8; 32] = Sha256::digest(key_str.as_bytes()).into();
            key_digests.push(digest);
        }
        Ok(Self { key_digests })
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        !self.key_digests.is_empty()
    }

    #[must_use]
    pub fn key_count(&self) -> usize {
        self.key_digests.len()
    }

    /// Verifies `token` in constant time against every configured API key without short-circuiting.
    #[must_use]
    pub fn verify_token(&self, token: Option<&str>) -> bool {
        let Some(tok_str) = token else {
            return false;
        };
        let mut tok_digest: [u8; 32] = Sha256::digest(tok_str.as_bytes()).into();
        let mut matched = Choice::from(0u8);
        for expected in &self.key_digests {
            matched |= tok_digest.ct_eq(expected);
        }
        zeroize_slice(&mut tok_digest);
        bool::from(matched)
    }
}

impl fmt::Debug for ApiKeyVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ApiKeyVerifier(enabled={}, key_count={})",
            self.enabled(),
            self.key_count()
        )
    }
}

impl fmt::Display for ApiKeyVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ApiKeyVerifier(enabled={}, key_count={})",
            self.enabled(),
            self.key_count()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hkdf_cache_evicts_in_fifo_order_and_stays_bounded() {
        let master = vec![0x33u8; 32];
        let mut provider =
            HkdfTenantKeyProvider::new(master, 256, b"cf-fifo".to_vec()).expect("provider");

        // Fill cache to exact capacity.
        for i in 0..MAX_CACHED_TENANTS {
            let salt = format!("tenant-{i}");
            let _ = provider.get_key(&salt).expect("derive initial key");
        }
        assert_eq!(provider.cached_tenant_count(), MAX_CACHED_TENANTS);
        assert_eq!(provider.order.len(), MAX_CACHED_TENANTS);
        assert!(provider.cache.contains_key("tenant-0"));
        assert!(provider.cache.contains_key("tenant-1"));

        // Cache hit on tenant-0 must not change FIFO order or duplicate order entries.
        let k0_before = provider.get_key("tenant-0").expect("cached hit");
        assert_eq!(provider.cached_tenant_count(), MAX_CACHED_TENANTS);
        assert_eq!(provider.order.len(), MAX_CACHED_TENANTS);

        // Inserting additional tenants must evict oldest entries in strict FIFO order.
        let churn = 64usize;
        for i in 0..churn {
            let salt = format!("tenant-{}", MAX_CACHED_TENANTS + i);
            let _ = provider.get_key(&salt).expect("derive churn key");
            assert_eq!(provider.cached_tenant_count(), MAX_CACHED_TENANTS);
            assert_eq!(provider.order.len(), MAX_CACHED_TENANTS);
        }

        for i in 0..churn {
            let evicted = format!("tenant-{i}");
            assert!(
                !provider.cache.contains_key(evicted.as_str()),
                "expected {evicted} to be evicted in FIFO order"
            );
        }
        let oldest_retained = format!("tenant-{churn}");
        assert!(provider.cache.contains_key(oldest_retained.as_str()));
        assert_eq!(
            provider.order.front().map(AsRef::as_ref),
            Some(oldest_retained.as_str())
        );

        // Re-deriving an evicted tenant succeeds deterministically and evicts oldest_retained.
        let k0_after = provider.get_key("tenant-0").expect("re-derive tenant-0");
        assert_eq!(k0_before, k0_after);
        assert_eq!(provider.cached_tenant_count(), MAX_CACHED_TENANTS);
        assert!(!provider.cache.contains_key(oldest_retained.as_str()));
    }

    #[test]
    fn api_key_verifier_handles_empty_single_and_rotated_keys() {
        // Empty verifier rejects everything.
        let empty = ApiKeyVerifier::new(Vec::<&str>::new()).expect("empty verifier");
        assert!(!empty.enabled());
        assert_eq!(empty.key_count(), 0);
        assert!(!empty.verify_token(None));
        assert!(!empty.verify_token(Some("")));
        assert!(!empty.verify_token(Some("sk-any")));

        // Single-key verifier.
        let single = ApiKeyVerifier::new(["sk-single-key"]).expect("single verifier");
        assert!(single.enabled());
        assert_eq!(single.key_count(), 1);
        assert!(single.verify_token(Some("sk-single-key")));
        assert!(!single.verify_token(Some("")));
        assert!(!single.verify_token(Some("sk-single-ke")));
        assert!(!single.verify_token(Some("sk-single-key-extra")));
        assert!(!single.verify_token(None));

        // Rotated multi-key set.
        let keys: Vec<String> = (0..16).map(|i| format!("sk-rotated-key-{i}")).collect();
        let rotated = ApiKeyVerifier::new(&keys).expect("rotated verifier");
        assert!(rotated.enabled());
        assert_eq!(rotated.key_count(), keys.len());
        for key in &keys {
            assert!(rotated.verify_token(Some(key)));
        }
        assert!(!rotated.verify_token(Some("")));
        assert!(!rotated.verify_token(Some("sk-rotated-key-999")));
        assert!(!rotated.verify_token(None));

        // Invalid keys are rejected on construction.
        assert!(ApiKeyVerifier::new([""]).is_err());
        assert!(ApiKeyVerifier::new(["bad\nkey"]).is_err());
        assert!(ApiKeyVerifier::new(["bad\0key"]).is_err());
    }

    #[test]
    fn api_key_verifier_rejects_whitespace_and_uses_plain_language_source_labels() {
        let whitespace_cases = [
            "   ",
            " sk-leading",
            "sk-trailing ",
            "sk internal",
            "sk\ttab",
            "sk\u{00a0}nbsp",
        ];
        for bad_key in whitespace_cases {
            let err = ApiKeyVerifier::new([bad_key]).expect_err("whitespace key must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("API key must not contain whitespace"),
                "unexpected error for whitespace key: {msg}"
            );
            assert!(
                !msg.contains("verifier"),
                "error must not contain internal verifier jargon: {msg}"
            );
            assert!(
                !msg.contains(bad_key.trim()) || bad_key.trim().is_empty(),
                "error must not leak key material: {msg}"
            );
        }

        let empty_err = ApiKeyVerifier::new([""]).expect_err("empty key must fail");
        assert!(empty_err.to_string().contains("API key must not be empty"));
        assert!(!empty_err.to_string().contains("verifier"));

        for ctrl_key in ["sk\nnewline", "sk\rcarriage", "sk\0nul"] {
            let err = ApiKeyVerifier::new([ctrl_key]).expect_err("control char key must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("API key must not contain control characters or newlines"),
                "unexpected control char error: {msg}"
            );
            assert!(!msg.contains("verifier"));
            assert!(!msg.contains("sk"));
        }

        let secret = "sk-super-secret-value";
        let padded = format!(" {secret} ");
        let labeled_err = ApiKeyVerifier::from_labeled_keys([("CASTFORGE_API_KEY", padded)])
            .expect_err("padded labeled key must fail");
        let labeled_msg = labeled_err.to_string();
        assert!(
            labeled_msg.contains("API key from CASTFORGE_API_KEY must not contain whitespace"),
            "unexpected labeled error: {labeled_msg}"
        );
        assert!(!labeled_msg.contains("verifier"));
        assert!(!labeled_msg.contains(secret));
    }
}
