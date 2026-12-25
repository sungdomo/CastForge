//! Per-tenant HKDF key derivation, AES-GCM authenticated framing, and constant-time API key
//! verification.

use crate::{ServingError, ServingResult};
use aes_gcm::{
    Aes128Gcm, Aes256Gcm, KeyInit, Nonce, Tag,
    aead::{AeadInPlace, OsRng, rand_core::RngCore},
};
use hkdf::Hkdf;
use indexmap::IndexMap;
use sha2::{Digest, Sha256};
use std::fmt;
use std::sync::Arc;
use subtle::ConstantTimeEq;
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
    let mut nonce = [0u8; AESGCM_IV_BYTES];
    OsRng
        .try_fill_bytes(&mut nonce)
        .map_err(|e| ServingError::auth(format!("aesgcm: failed to generate CSPRNG nonce: {e}")))?;
    Ok(nonce)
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
        let nonce = Nonce::from_slice(iv);
        match self {
            Self::Aes128(cipher) => {
                cipher.encrypt_in_place_detached(nonce, associated_data, buffer)
            }
            Self::Aes256(cipher) => {
                cipher.encrypt_in_place_detached(nonce, associated_data, buffer)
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
        let nonce = Nonce::from_slice(iv);
        let tag = Tag::from_slice(provided_tag);
        match self {
            Self::Aes128(cipher) => {
                cipher.decrypt_in_place_detached(nonce, associated_data, buffer, tag)
            }
            Self::Aes256(cipher) => {
                cipher.decrypt_in_place_detached(nonce, associated_data, buffer, tag)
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
    cache: IndexMap<String, CachedTenantEntry>,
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
            cache: IndexMap::new(),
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
        if self.cache.len() >= MAX_CACHED_TENANTS {
            let _ = self.cache.shift_remove_index(0);
        }
        let (idx, _) = self.cache.insert_full(
            cache_salt.to_string(),
            CachedTenantEntry {
                dek: derived,
                cipher,
            },
        );
        self.cache
            .get_index(idx)
            .map(|(_, entry)| entry)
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

fn validate_header_token(key: &str, source: &str) -> ServingResult<String> {
    if key.is_empty() {
        return Err(ServingError::auth(format!(
            "{source} API key must not be empty"
        )));
    }
    if key.chars().any(|c| c.is_control()) {
        return Err(ServingError::auth(format!(
            "{source} API key must not contain control characters or newlines"
        )));
    }
    Ok(key.to_string())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let da = Sha256::digest(a);
    let db = Sha256::digest(b);
    bool::from(da.as_slice().ct_eq(db.as_slice()))
}

/// Constant-time bearer-token verifier supporting key rotation without exposing key material.
#[derive(Clone)]
pub struct ApiKeyVerifier {
    api_keys: Vec<Vec<u8>>,
}

impl Drop for ApiKeyVerifier {
    fn drop(&mut self) {
        for key in &mut self.api_keys {
            zeroize_slice(key);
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
        let mut encoded = Vec::new();
        for key in api_keys {
            let s = validate_header_token(key.as_ref(), "verifier")?;
            encoded.push(s.into_bytes());
        }
        Ok(Self { api_keys: encoded })
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        !self.api_keys.is_empty()
    }

    #[must_use]
    pub fn key_count(&self) -> usize {
        self.api_keys.len()
    }

    /// Verifies `token` in constant time against every configured API key without short-circuiting.
    #[must_use]
    pub fn verify_token(&self, token: Option<&str>) -> bool {
        let Some(tok_str) = token else {
            return false;
        };
        let tok_bytes = tok_str.as_bytes();
        let mut matched = false;
        for expected in &self.api_keys {
            matched |= constant_time_eq(tok_bytes, expected);
        }
        matched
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
