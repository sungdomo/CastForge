//! Typed error definitions for CastForge serving subsystems and passes (`ServingError`).

use thiserror::Error;

/// Canonical typed error returned across all `castforge-serving` subsystems and compiler passes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ServingError {
    /// Invalid caller input, configuration, shape, alignment, or numeric bounds.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Structural or semantic IR validation failure.
    #[error("IR error: {0}")]
    IrError(String),

    /// Missing symbol, session, tenant, peer, block, key, or adapter.
    #[error("not found: {0}")]
    NotFound(String),

    /// Quota, pool capacity, slab budget, timeout, or alignment resource exhaustion.
    #[error("resource limit exceeded: {0}")]
    ResourceLimit(String),

    /// Wire protocol framing, codec, transport, URI, or serialization failure.
    #[error("protocol/codec error: {0}")]
    Protocol(String),

    /// Cryptographic authentication, HKDF derivation, key verification, or AEAD tag mismatch.
    #[error("security/auth error: {0}")]
    Auth(String),

    /// Lifecycle, state machine, or ordering precondition violation.
    #[error("invalid state: {0}")]
    InvalidState(String),
}

impl ServingError {
    /// Constructs [`ServingError::InvalidArgument`].
    pub fn invalid_arg(msg: impl Into<String>) -> Self {
        Self::InvalidArgument(msg.into())
    }

    /// Constructs [`ServingError::IrError`].
    pub fn ir(msg: impl Into<String>) -> Self {
        Self::IrError(msg.into())
    }

    /// Constructs [`ServingError::NotFound`].
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::NotFound(msg.into())
    }

    /// Constructs [`ServingError::ResourceLimit`].
    pub fn resource_limit(msg: impl Into<String>) -> Self {
        Self::ResourceLimit(msg.into())
    }

    /// Constructs [`ServingError::Protocol`].
    pub fn protocol(msg: impl Into<String>) -> Self {
        Self::Protocol(msg.into())
    }

    /// Constructs [`ServingError::Auth`].
    pub fn auth(msg: impl Into<String>) -> Self {
        Self::Auth(msg.into())
    }

    /// Constructs [`ServingError::InvalidState`].
    pub fn invalid_state(msg: impl Into<String>) -> Self {
        Self::InvalidState(msg.into())
    }

    /// Returns the inner human-readable message without the category prefix.
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidArgument(s)
            | Self::IrError(s)
            | Self::NotFound(s)
            | Self::ResourceLimit(s)
            | Self::Protocol(s)
            | Self::Auth(s)
            | Self::InvalidState(s) => s.as_str(),
        }
    }
}

/// Convenience result alias returning [`ServingError`].
pub type ServingResult<T> = std::result::Result<T, ServingError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serving_error_variants_and_anyhow_compat() {
        let errs = [
            ServingError::invalid_arg("bad arg"),
            ServingError::ir("bad ir"),
            ServingError::not_found("missing"),
            ServingError::resource_limit("oom"),
            ServingError::protocol("bad frame"),
            ServingError::auth("bad tag"),
            ServingError::invalid_state("not running"),
        ];
        for err in &errs {
            assert!(!err.message().is_empty());
            assert!(err.to_string().contains(err.message()));
        }
        assert_eq!(
            errs[0],
            ServingError::InvalidArgument("bad arg".to_string())
        );
        let any: anyhow::Error = errs[3].clone().into();
        assert!(any.to_string().contains("oom"));
    }
}
