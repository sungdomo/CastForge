//! Optional pure-Rust KV-cache codecs, eviction policies, and cryptographic framing utilities
//! for CastForge.

#![forbid(unsafe_code)]

pub mod error;
pub mod kv_codecs;
pub mod security;

pub use castforge_ir::EngineKvFormat;
pub use error::{ServingError, ServingResult};
pub use kv_codecs::*;
pub use security::*;
