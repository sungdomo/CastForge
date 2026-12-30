//! Optional pure-Rust KV-cache codecs, eviction policies, cryptographic framing utilities,
//! and a minimal KServe Open Inference Protocol v2 HTTP/1.1 server for CastForge.

#![forbid(unsafe_code)]

pub mod error;
pub mod http_server;
pub mod kv_codecs;
pub mod protocol;
pub mod security;

pub use castforge_ir::EngineKvFormat;
pub use error::{ServingError, ServingResult};
pub use http_server::{
    DEFAULT_KEEP_ALIVE_TIMEOUT, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_KEEP_ALIVE_REQUESTS, DEFAULT_READ_TIMEOUT, DEFAULT_WRITE_TIMEOUT, HttpServer,
    HttpServerConfig, InferenceBackend,
};
pub use kv_codecs::*;
pub use protocol::{
    CASTFORGE_PLATFORM, ErrorResponse, HealthLiveResponse, HealthReadyResponse, InferenceRequest,
    InferenceResponse, KSERVE_DATATYPE_FP32, KSERVE_EXT_BINARY_DATA, KServeDataType,
    LegacyHealthResponse, ModelMetadataResponse, RequestInput, RequestOutput, ResponseOutput,
    ServerMetadataResponse, TensorMetadata, parse_bool_parameter, validate_and_extract_f32_inputs,
    validate_and_extract_inputs,
};
pub use security::*;
