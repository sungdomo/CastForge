//! Optional pure-Rust KV-cache codecs, eviction policies, cryptographic framing utilities,
//! and a minimal KServe Open Inference Protocol v2 HTTP/1.1 server for CastForge.

#![forbid(unsafe_code)]

pub mod access_log;
mod batcher;
pub mod error;
pub mod http_server;
pub mod kv_codecs;
pub mod metrics;
pub mod protocol;
pub mod registry;
pub mod security;

pub use access_log::{AccessLogFormat, AccessLogRecord, RequestContext, TraceContext};
pub use castforge_ir::EngineKvFormat;
pub use error::{ServingError, ServingResult};
pub use http_server::{
    DEFAULT_KEEP_ALIVE_TIMEOUT, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_KEEP_ALIVE_REQUESTS, DEFAULT_READ_TIMEOUT, DEFAULT_WRITE_TIMEOUT, HttpServer,
    HttpServerConfig, InferenceBackend,
};
pub use kv_codecs::*;
pub use metrics::{PROMETHEUS_CONTENT_TYPE, ServingMetrics};
pub use protocol::{
    CASTFORGE_PLATFORM, ErrorResponse, HealthLiveResponse, HealthReadyResponse, InferenceRequest,
    InferenceResponse, InferenceStats, KSERVE_DATATYPE_FP32, KSERVE_EXT_BINARY_DATA,
    KSERVE_EXT_MODEL_CONFIGURATION, KSERVE_EXT_MODEL_REPOSITORY, KSERVE_EXT_STATISTICS,
    KServeDataType, LegacyHealthResponse, MODEL_STATE_READY, MODEL_STATE_UNAVAILABLE,
    ModelConfigDynamicBatching, ModelConfigResponse, ModelConfigTensor, ModelMetadataResponse,
    ModelStatistics, ModelStatisticsResponse, RepositoryIndexEntry, RepositoryIndexRequest,
    RequestInput, RequestOutput, ResponseOutput, ServerMetadataResponse, StatDuration,
    TensorMetadata, parse_bool_parameter, validate_and_extract_f32_inputs,
    validate_and_extract_inputs,
};
pub use registry::{
    ArtifactFingerprint, LoadedModelVersion, ModelControlMode, ModelFingerprint, ModelLoadOutcome,
    ModelLoader, ModelRegistry, ModelVersionPolicy, ReconcileReport, VersionFingerprint,
    decode_and_validate_http_model_name, validate_decoded_model_name, validate_version_dir_name,
};
pub use security::*;
