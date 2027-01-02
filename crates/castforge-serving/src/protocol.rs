//! Pure-Rust KServe Open Inference Protocol v2 REST request, response, metadata, and error types.

use crate::{ServingError, ServingResult};
use castforge_ir::{f16_bits_to_f32, f32_to_f16_bits};
use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::{Error as _, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;

/// Canonical KServe v2 datatype tag for 32-bit IEEE floating-point tensors.
pub const KSERVE_DATATYPE_FP32: &str = "FP32";

/// Supported KServe Open Inference Protocol v2 tensor element datatypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KServeDataType {
    /// Boolean (`BOOL`), encoded as 1 byte (`0` or `1`).
    Bool,
    /// 8-bit signed integer (`INT8`).
    Int8,
    /// 16-bit signed integer (`INT16`).
    Int16,
    /// 32-bit signed integer (`INT32`).
    Int32,
    /// 64-bit signed integer (`INT64`).
    Int64,
    /// 8-bit unsigned integer (`UINT8`).
    Uint8,
    /// 16-bit unsigned integer (`UINT16`).
    Uint16,
    /// 32-bit unsigned integer (`UINT32`).
    Uint32,
    /// 64-bit unsigned integer (`UINT64`).
    Uint64,
    /// 16-bit IEEE 754 floating-point (`FP16`).
    Fp16,
    /// 16-bit Brain floating-point (`BF16`).
    Bf16,
    /// 32-bit IEEE 754 floating-point (`FP32`).
    Fp32,
    /// 64-bit IEEE 754 floating-point (`FP64`).
    Fp64,
}

impl KServeDataType {
    /// Returns the canonical KServe v2 datatype string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::Int8 => "INT8",
            Self::Int16 => "INT16",
            Self::Int32 => "INT32",
            Self::Int64 => "INT64",
            Self::Uint8 => "UINT8",
            Self::Uint16 => "UINT16",
            Self::Uint32 => "UINT32",
            Self::Uint64 => "UINT64",
            Self::Fp16 => "FP16",
            Self::Bf16 => "BF16",
            Self::Fp32 => KSERVE_DATATYPE_FP32,
            Self::Fp64 => "FP64",
        }
    }

    /// Returns the Triton `ModelConfig` datatype string (e.g. `"TYPE_FP32"`).
    pub fn as_triton_type(self) -> &'static str {
        match self {
            Self::Bool => "TYPE_BOOL",
            Self::Int8 => "TYPE_INT8",
            Self::Int16 => "TYPE_INT16",
            Self::Int32 => "TYPE_INT32",
            Self::Int64 => "TYPE_INT64",
            Self::Uint8 => "TYPE_UINT8",
            Self::Uint16 => "TYPE_UINT16",
            Self::Uint32 => "TYPE_UINT32",
            Self::Uint64 => "TYPE_UINT64",
            Self::Fp16 => "TYPE_FP16",
            Self::Bf16 => "TYPE_BF16",
            Self::Fp32 => "TYPE_FP32",
            Self::Fp64 => "TYPE_FP64",
        }
    }

    /// Parses a KServe v2 datatype string into a [`KServeDataType`].
    pub fn parse(tag: &str) -> ServingResult<Self> {
        match tag {
            "BOOL" => Ok(Self::Bool),
            "INT8" => Ok(Self::Int8),
            "INT16" => Ok(Self::Int16),
            "INT32" => Ok(Self::Int32),
            "INT64" => Ok(Self::Int64),
            "UINT8" => Ok(Self::Uint8),
            "UINT16" => Ok(Self::Uint16),
            "UINT32" => Ok(Self::Uint32),
            "UINT64" => Ok(Self::Uint64),
            "FP16" => Ok(Self::Fp16),
            "BF16" => Ok(Self::Bf16),
            "FP32" => Ok(Self::Fp32),
            "FP64" => Ok(Self::Fp64),
            other => Err(ServingError::invalid_arg(format!(
                "unsupported KServe v2 datatype `{other}`"
            ))),
        }
    }

    /// Returns the element storage size in bytes for contiguous little-endian buffers.
    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 | Self::Fp16 | Self::Bf16 => 2,
            Self::Int32 | Self::Uint32 | Self::Fp32 => 4,
            Self::Int64 | Self::Uint64 | Self::Fp64 => 8,
        }
    }

    /// Flattens and validates a KServe v2 JSON `data` array into contiguous little-endian bytes,
    /// enforcing integer ranges and rejecting non-finite floating-point values.
    pub fn encode_json_data(
        self,
        value: &Value,
        tensor_name: &str,
        expected_elems: usize,
    ) -> ServingResult<Vec<u8>> {
        const MAX_STREAMING_PREALLOC_BYTES: usize = 4096;
        let mut out = Vec::with_capacity(
            expected_elems
                .saturating_mul(self.byte_size())
                .min(MAX_STREAMING_PREALLOC_BYTES),
        );
        let mut count = 0usize;
        encode_json_data_inner(
            self,
            value,
            tensor_name,
            expected_elems,
            0,
            &mut count,
            &mut out,
        )?;
        if count != expected_elems {
            return Err(ServingError::invalid_arg(format!(
                "element count mismatch for input `{tensor_name}`: expected {expected_elems}, \
                 got {count}"
            )));
        }
        Ok(out)
    }

    /// Streams a raw KServe v2 JSON `data` array directly into contiguous little-endian bytes
    /// without materializing an intermediate `serde_json::Value` tree.
    pub(crate) fn encode_json_raw_data(
        self,
        raw: &RawValue,
        tensor_name: &str,
        expected_elems: usize,
    ) -> ServingResult<Vec<u8>> {
        const MAX_STREAMING_PREALLOC_BYTES: usize = 4096;
        let mut out = Vec::with_capacity(
            expected_elems
                .saturating_mul(self.byte_size())
                .min(MAX_STREAMING_PREALLOC_BYTES),
        );
        let mut state = StreamingEncodeState {
            dtype: self,
            tensor_name,
            max_elements: expected_elems,
            count: 0,
            out: &mut out,
            error: None,
        };
        let mut de = serde_json::Deserializer::from_str(raw.get());
        let seed = JsonTensorArraySeed { state: &mut state };
        if let Err(err) = seed.deserialize(&mut de) {
            if let Some(domain_err) = state.error.take() {
                return Err(domain_err);
            }
            return Err(ServingError::invalid_arg(format!(
                "invalid JSON data for input `{tensor_name}`: {err}"
            )));
        }
        if let Err(err) = de.end() {
            return Err(ServingError::invalid_arg(format!(
                "invalid JSON data for input `{tensor_name}`: {err}"
            )));
        }
        if state.count != expected_elems {
            return Err(ServingError::invalid_arg(format!(
                "element count mismatch for input `{tensor_name}`: expected {expected_elems}, \
                 got {}",
                state.count
            )));
        }
        Ok(out)
    }

    /// Decodes contiguous little-endian output bytes into flat KServe v2 JSON values, rejecting
    /// non-finite (`NaN` / `Inf`) floating-point outputs.
    pub fn decode_bytes_to_json(
        self,
        bytes: &[u8],
        tensor_name: &str,
        expected_elems: usize,
    ) -> ServingResult<Vec<Value>> {
        let expected_bytes = expected_elems
            .checked_mul(self.byte_size())
            .ok_or_else(|| {
                ServingError::protocol(format!(
                    "output `{tensor_name}` byte length overflow for {expected_elems} element(s)"
                ))
            })?;
        if bytes.len() != expected_bytes {
            return Err(ServingError::protocol(format!(
                "output `{tensor_name}` byte length mismatch: expected {expected_bytes} byte(s), \
                 got {}",
                bytes.len()
            )));
        }
        let mut out = Vec::with_capacity(expected_elems);
        match self {
            Self::Bool => {
                for &b in bytes {
                    out.push(Value::Bool(b != 0));
                }
            }
            Self::Int8 => {
                for &b in bytes {
                    out.push(Value::from(b as i8));
                }
            }
            Self::Int16 => {
                for &c in bytes.as_chunks::<2>().0 {
                    out.push(Value::from(i16::from_le_bytes(c)));
                }
            }
            Self::Int32 => {
                for &c in bytes.as_chunks::<4>().0 {
                    out.push(Value::from(i32::from_le_bytes(c)));
                }
            }
            Self::Int64 => {
                for &c in bytes.as_chunks::<8>().0 {
                    out.push(Value::from(i64::from_le_bytes(c)));
                }
            }
            Self::Uint8 => {
                for &b in bytes {
                    out.push(Value::from(b));
                }
            }
            Self::Uint16 => {
                for &c in bytes.as_chunks::<2>().0 {
                    out.push(Value::from(u16::from_le_bytes(c)));
                }
            }
            Self::Uint32 => {
                for &c in bytes.as_chunks::<4>().0 {
                    out.push(Value::from(u32::from_le_bytes(c)));
                }
            }
            Self::Uint64 => {
                for &c in bytes.as_chunks::<8>().0 {
                    out.push(Value::from(u64::from_le_bytes(c)));
                }
            }
            Self::Fp16 => {
                for &c in bytes.as_chunks::<2>().0 {
                    let v = f16_bits_to_f32(u16::from_le_bytes(c));
                    out.push(finite_f32_to_json(v)?);
                }
            }
            Self::Bf16 => {
                for &c in bytes.as_chunks::<2>().0 {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16);
                    out.push(finite_f32_to_json(v)?);
                }
            }
            Self::Fp32 => {
                for &c in bytes.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(c);
                    out.push(finite_f32_to_json(v)?);
                }
            }
            Self::Fp64 => {
                for &c in bytes.as_chunks::<8>().0 {
                    let v = f64::from_le_bytes(c);
                    if !v.is_finite() {
                        return Err(ServingError::protocol(
                            "inference produced non-finite output value(s)",
                        ));
                    }
                    let val = serde_json::to_value(v).map_err(|e| {
                        ServingError::protocol(format!("failed to encode f64 output: {e}"))
                    })?;
                    out.push(val);
                }
            }
        }
        Ok(out)
    }
}

fn finite_f32_to_json(v: f32) -> ServingResult<Value> {
    if !v.is_finite() {
        return Err(ServingError::protocol(
            "inference produced non-finite output value(s)",
        ));
    }
    serde_json::to_value(v)
        .map_err(|e| ServingError::protocol(format!("failed to encode f32 output: {e}")))
}

/// Platform identifier advertised in KServe v2 model metadata responses.
pub const CASTFORGE_PLATFORM: &str = "castforge";

/// KServe v2 protocol extension name for raw binary tensor payloads.
pub const KSERVE_EXT_BINARY_DATA: &str = "binary_data";

/// KServe v2 protocol extension name for Triton-compatible model configuration endpoints.
pub const KSERVE_EXT_MODEL_CONFIGURATION: &str = "model_configuration";

/// KServe v2 protocol extension name for model repository management endpoints.
pub const KSERVE_EXT_MODEL_REPOSITORY: &str = "model_repository";

/// KServe v2 protocol extension name for model inference statistics.
pub const KSERVE_EXT_STATISTICS: &str = "statistics";

/// KServe v2 repository index state for a loaded model version ready to serve inference.
pub const MODEL_STATE_READY: &str = "READY";

/// KServe v2 repository index state for an unloaded or failed model version.
pub const MODEL_STATE_UNAVAILABLE: &str = "UNAVAILABLE";

/// KServe v2 repository index request body (`POST /v2/repository/index`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepositoryIndexRequest {
    /// When `Some(true)`, return only models currently in the `READY` state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready: Option<bool>,
}

/// Single entry in a KServe v2 repository index response (`POST /v2/repository/index`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepositoryIndexEntry {
    /// Registered or discovered model name.
    pub name: String,
    /// Model version string (when known).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Model state (`"READY"` or `"UNAVAILABLE"`).
    pub state: String,
    /// Optional human-readable reason when a model is unavailable or failed to load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// KServe v2 server metadata response (`GET /v2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerMetadataResponse {
    /// Inference server name (e.g. `"castforge"`).
    pub name: String,
    /// Inference server version string.
    pub version: String,
    /// Supported KServe v2 protocol extensions.
    pub extensions: Vec<String>,
}

/// KServe v2 liveness probe payload (`GET /v2/health/live`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthLiveResponse {
    /// Whether the inference server process is alive.
    pub live: bool,
}

/// KServe v2 readiness probe payload (`GET /v2/health/ready`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthReadyResponse {
    /// Whether the inference server is ready to accept inference requests.
    pub ready: bool,
}

/// Compatibility health payload (`GET /health`) matching `llama-server` health probes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyHealthResponse {
    /// Health status string (e.g. `"ok"` or `"unavailable"`).
    pub status: String,
}

/// KServe v2 structured JSON error response body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorResponse {
    /// Human-readable error message describing why the request failed.
    pub error: String,
}

impl ErrorResponse {
    /// Creates a new [`ErrorResponse`] from any string-like message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            error: message.into(),
        }
    }
}

/// Tensor input or output descriptor in KServe v2 model metadata (`GET /v2/models/<name>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMetadata {
    /// Tensor name matching the compiled function signature.
    pub name: String,
    /// KServe v2 element datatype string (e.g. `"FP32"`).
    pub datatype: String,
    /// Static tensor dimensions.
    pub shape: Vec<i64>,
}

impl TensorMetadata {
    /// Computes the exact element count implied by `self.shape`, rejecting negative or
    /// overflowing dimensions.
    pub fn num_elements(&self) -> ServingResult<usize> {
        let mut total: usize = 1;
        for &dim in &self.shape {
            let dim_usize = usize::try_from(dim).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "tensor `{}` has negative or unsupported dimension {dim}",
                    self.name
                ))
            })?;
            total = total.checked_mul(dim_usize).ok_or_else(|| {
                ServingError::invalid_arg(format!(
                    "tensor `{}` shape {:?} overflows element count",
                    self.name, self.shape
                ))
            })?;
        }
        Ok(total)
    }

    /// Computes the element count for a single item along axis 0 (`shape[1..]`).
    ///
    /// Dynamic batching requires rank `>= 1`, a leading dimension of `-1` (dynamic) or `1`,
    /// and non-negative static trailing dimensions.
    pub fn per_sample_num_elements(&self) -> ServingResult<usize> {
        let Some((&leading, trailing)) = self.shape.split_first() else {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` has rank 0; dynamic batching requires rank >= 1",
                self.name
            )));
        };
        if leading != -1 && leading != 1 {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` has invalid leading batch dimension {leading}; expected -1 or 1",
                self.name
            )));
        }
        let mut total: usize = 1;
        for &dim in trailing {
            let dim_usize = usize::try_from(dim).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "tensor `{}` has negative or unsupported trailing dimension {dim}",
                    self.name
                ))
            })?;
            total = total.checked_mul(dim_usize).ok_or_else(|| {
                ServingError::invalid_arg(format!(
                    "tensor `{}` trailing shape {trailing:?} overflows element count",
                    self.name
                ))
            })?;
        }
        Ok(total)
    }

    /// Computes the element count for a dynamic batch of size `batch_size` along axis 0.
    pub fn num_elements_for_batch(&self, batch_size: usize) -> ServingResult<usize> {
        if batch_size == 0 {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` batch size must be >= 1",
                self.name
            )));
        }
        let per_sample = self.per_sample_num_elements()?;
        batch_size.checked_mul(per_sample).ok_or_else(|| {
            ServingError::invalid_arg(format!(
                "tensor `{}` shape {:?} with batch size {batch_size} overflows element count",
                self.name, self.shape
            ))
        })
    }

    /// Returns the concrete tensor shape `[batch_size, shape[1..]]` for a dynamic batch.
    pub fn shape_for_batch(&self, batch_size: usize) -> ServingResult<Vec<i64>> {
        if self.shape.is_empty() {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` has rank 0; dynamic batching requires rank >= 1",
                self.name
            )));
        }
        if batch_size == 0 {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` batch size must be >= 1",
                self.name
            )));
        }
        let batch_i64 = i64::try_from(batch_size).map_err(|_| {
            ServingError::invalid_arg(format!(
                "tensor `{}` batch size {batch_size} exceeds i64::MAX",
                self.name
            ))
        })?;
        let mut out = Vec::with_capacity(self.shape.len());
        out.push(batch_i64);
        out.extend_from_slice(&self.shape[1..]);
        Ok(out)
    }

    /// Validates that this tensor metadata is compatible with dynamic batching up to
    /// `max_batch_size`, returning `(dtype, per_sample_byte_len)`.
    pub(crate) fn validate_dynamic_batch_spec(
        &self,
        max_batch_size: usize,
    ) -> ServingResult<(KServeDataType, usize)> {
        if max_batch_size == 0 {
            return Err(ServingError::invalid_arg(
                "max_batch_size must be >= 1 when dynamic batching is enabled",
            ));
        }
        let _ = i64::try_from(max_batch_size).map_err(|_| {
            ServingError::invalid_arg(format!("max_batch_size {max_batch_size} exceeds i64::MAX"))
        })?;
        if self.shape.len() < 2 {
            return Err(ServingError::invalid_arg(format!(
                "tensor `{}` has shape {:?} (rank {}); dynamic batching requires rank >= 2 \
                 (a leading batch dimension plus at least one inner dimension)",
                self.name,
                self.shape,
                self.shape.len()
            )));
        }
        let dtype = KServeDataType::parse(&self.datatype)?;
        let per_sample_elems = self.per_sample_num_elements()?;
        let per_sample_bytes =
            per_sample_elems
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| {
                    ServingError::invalid_arg(format!(
                        "tensor `{}` per-sample byte length overflows usize",
                        self.name
                    ))
                })?;
        per_sample_bytes
            .checked_mul(max_batch_size)
            .ok_or_else(|| {
                ServingError::invalid_arg(format!(
                    "tensor `{}` max batch byte length overflows usize for max_batch_size \
                     {max_batch_size}",
                    self.name
                ))
            })?;
        Ok((dtype, per_sample_bytes))
    }
}

/// KServe v2 model metadata response (`GET /v2/models/<model_name>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMetadataResponse {
    /// Served model name (derived from `CastForgeSession::function_name`).
    pub name: String,
    /// Available model versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub versions: Vec<String>,
    /// Execution platform identifier (`"castforge"`).
    pub platform: String,
    /// Ordered input tensor descriptors.
    pub inputs: Vec<TensorMetadata>,
    /// Ordered output tensor descriptors.
    pub outputs: Vec<TensorMetadata>,
}

/// Tensor input or output descriptor in a Triton-compatible [`ModelConfigResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfigTensor {
    /// Tensor name matching the compiled function signature.
    pub name: String,
    /// Triton `ModelConfig` element datatype string (e.g. `"TYPE_FP32"`).
    pub data_type: String,
    /// Tensor dimensions (excluding the implicit leading batch dimension when
    /// `max_batch_size > 0`).
    pub dims: Vec<i64>,
}

impl ModelConfigTensor {
    /// Converts a KServe v2 [`TensorMetadata`] into a Triton-compatible [`ModelConfigTensor`].
    ///
    /// When `strip_batch_dim` is `true`, the leading batch dimension is omitted from `dims` to
    /// match Triton's `ModelConfig` contract for batched models (`max_batch_size > 0`). For
    /// rank-1 (or scalar) tensors where stripping the batch dimension would otherwise leave an
    /// empty `dims: []`, `[1]` is preserved so Triton clients always receive non-empty `dims`.
    pub fn from_metadata(meta: &TensorMetadata, strip_batch_dim: bool) -> Self {
        let data_type = match KServeDataType::parse(&meta.datatype) {
            Ok(dtype) => dtype.as_triton_type().to_string(),
            Err(_) => {
                if meta.datatype.starts_with("TYPE_") {
                    meta.datatype.clone()
                } else {
                    format!("TYPE_{}", meta.datatype)
                }
            }
        };
        let dims = if strip_batch_dim {
            if meta.shape.len() > 1 {
                meta.shape[1..].to_vec()
            } else {
                vec![1]
            }
        } else {
            meta.shape.clone()
        };
        Self {
            name: meta.name.clone(),
            data_type,
            dims,
        }
    }
}

/// Dynamic batching policy inside a Triton-compatible [`ModelConfigResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfigDynamicBatching {
    /// Preferred batch sizes prioritized when forming dynamic batches.
    #[serde(default)]
    pub preferred_batch_size: Vec<u64>,
    /// Maximum time (in microseconds) a request may wait in the batch queue before dispatch.
    pub max_queue_delay_microseconds: u64,
}

/// Triton-compatible KServe v2 model configuration response
/// (`GET /v2/models/<model_name>[/versions/<ver>]/config`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfigResponse {
    /// Served model name.
    pub name: String,
    /// Execution platform identifier (`"castforge"`).
    pub platform: String,
    /// Maximum batch size (`0` when dynamic batching is disabled).
    pub max_batch_size: u64,
    /// Ordered input tensor configurations.
    pub input: Vec<ModelConfigTensor>,
    /// Ordered output tensor configurations.
    pub output: Vec<ModelConfigTensor>,
    /// Dynamic batching configuration (omitted when dynamic batching is disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_batching: Option<ModelConfigDynamicBatching>,
}

impl ModelConfigResponse {
    /// Builds a Triton-compatible [`ModelConfigResponse`] from [`ModelMetadataResponse`] and an
    /// optional `(max_batch_size, dynamic_batching)` configuration.
    pub fn from_metadata(
        metadata: &ModelMetadataResponse,
        max_batch_size: u64,
        dynamic_batching: Option<ModelConfigDynamicBatching>,
    ) -> Self {
        let strip_batch_dim = max_batch_size > 0;
        let input = metadata
            .inputs
            .iter()
            .map(|t| ModelConfigTensor::from_metadata(t, strip_batch_dim))
            .collect();
        let output = metadata
            .outputs
            .iter()
            .map(|t| ModelConfigTensor::from_metadata(t, strip_batch_dim))
            .collect();
        Self {
            name: metadata.name.clone(),
            platform: metadata.platform.clone(),
            max_batch_size,
            input,
            output,
            dynamic_batching,
        }
    }
}

/// Event count and cumulative duration in nanoseconds for a KServe v2 statistics stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatDuration {
    /// Number of recorded events for this stage.
    pub count: u64,
    /// Cumulative elapsed duration in nanoseconds across all recorded events.
    pub ns: u64,
}

/// Per-stage inference timing breakdown in a KServe v2 [`ModelStatistics`] entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceStats {
    /// Successful inference requests and their cumulative end-to-end duration.
    pub success: StatDuration,
    /// Failed inference requests and their cumulative end-to-end duration.
    pub fail: StatDuration,
    /// Inference requests queued for worker execution and cumulative queue wait duration.
    pub queue: StatDuration,
    /// Input parsing and validation count and cumulative duration.
    pub compute_input: StatDuration,
    /// Model inference execution count and cumulative duration.
    pub compute_infer: StatDuration,
    /// Output encoding and serialization count and cumulative duration.
    pub compute_output: StatDuration,
}

/// Single model entry inside a KServe v2 [`ModelStatisticsResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatistics {
    /// Served model name.
    pub name: String,
    /// Served model version string (empty if unversioned).
    pub version: String,
    /// Total number of completed inferences.
    pub inference_count: u64,
    /// Total number of model executions.
    pub execution_count: u64,
    /// Per-stage inference counters and cumulative nanosecond durations.
    pub inference_stats: InferenceStats,
}

/// KServe v2 model statistics response (`GET /v2/models/<name>[/versions/<ver>]/stats`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatisticsResponse {
    /// Statistics entries for the requested model(s).
    pub model_stats: Vec<ModelStatistics>,
}

/// Input tensor entry inside a KServe v2 [`InferenceRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestInput {
    /// Input tensor name.
    pub name: String,
    /// Declared tensor shape.
    pub shape: Vec<i64>,
    /// Declared KServe v2 datatype (e.g. `"FP32"`, `"FP64"`, `"INT32"`, `"BOOL"`).
    pub datatype: String,
    /// Optional KServe v2 per-input parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Tensor elements encoded as a flat or nested JSON array (omitted when
    /// `parameters.binary_data_size` is provided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Requested output tensor filter inside a KServe v2 [`InferenceRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestOutput {
    /// Requested output tensor name.
    pub name: String,
    /// Optional KServe v2 per-output parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
}

/// KServe v2 inference request body (`POST /v2/models/<model_name>/infer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceRequest {
    /// Optional caller-assigned request identifier echoed back in the response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional request-level KServe v2 parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Input tensors for inference.
    pub inputs: Vec<RequestInput>,
    /// Optional list of requested output tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Vec<RequestOutput>>,
}

/// Output tensor entry inside a KServe v2 [`InferenceResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseOutput {
    /// Output tensor name.
    pub name: String,
    /// Output tensor shape.
    pub shape: Vec<i64>,
    /// Output KServe v2 datatype (e.g. `"FP32"`, `"FP64"`, `"INT32"`, `"BOOL"`).
    pub datatype: String,
    /// Optional output-level KServe v2 parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Flat row-major JSON output values matching `datatype` (omitted when
    /// `parameters.binary_data_size` is provided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Vec<Value>>,
}

/// KServe v2 inference response body (`POST /v2/models/<model_name>/infer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceResponse {
    /// Name of the model that executed the request.
    pub model_name: String,
    /// Version of the model that executed the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    /// Caller-assigned request identifier echoed from [`InferenceRequest::id`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional response-level KServe v2 parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Output tensors produced by the model.
    pub outputs: Vec<ResponseOutput>,
}

/// Internal borrowed KServe v2 input tensor entry that captures any non-null `data` field as a
/// borrowed [`RawValue`] slice for post-parse metadata validation and zero-DOM streaming decode.
#[derive(Debug)]
pub(crate) struct StreamingRequestInput<'a> {
    pub name: String,
    pub shape: Vec<i64>,
    pub datatype: String,
    pub parameters: Option<Map<String, Value>>,
    pub data: Option<&'a RawValue>,
}

impl<'de: 'a, 'a> Deserialize<'de> for StreamingRequestInput<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InputVisitor<'a>(std::marker::PhantomData<&'a ()>);

        impl<'de: 'a, 'a> Visitor<'de> for InputVisitor<'a> {
            type Value = StreamingRequestInput<'a>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a KServe v2 inference request input object")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut name: Option<String> = None;
                let mut shape: Option<Vec<i64>> = None;
                let mut datatype: Option<String> = None;
                let mut parameters: Option<Map<String, Value>> = None;
                let mut data: Option<&'a RawValue> = None;
                let mut saw_parameters = false;
                let mut saw_data = false;

                #[derive(Deserialize)]
                #[serde(field_identifier, rename_all = "lowercase")]
                enum InputField {
                    Name,
                    Shape,
                    Datatype,
                    Parameters,
                    Data,
                    #[serde(other)]
                    Other,
                }

                while let Some(key) = map.next_key::<InputField>()? {
                    match key {
                        InputField::Name => {
                            if name.is_some() {
                                return Err(de::Error::duplicate_field("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        InputField::Shape => {
                            if shape.is_some() {
                                return Err(de::Error::duplicate_field("shape"));
                            }
                            shape = Some(map.next_value()?);
                        }
                        InputField::Datatype => {
                            if datatype.is_some() {
                                return Err(de::Error::duplicate_field("datatype"));
                            }
                            datatype = Some(map.next_value()?);
                        }
                        InputField::Parameters => {
                            if saw_parameters {
                                return Err(de::Error::duplicate_field("parameters"));
                            }
                            saw_parameters = true;
                            parameters = map.next_value()?;
                        }
                        InputField::Data => {
                            if saw_data {
                                return Err(de::Error::duplicate_field("data"));
                            }
                            saw_data = true;
                            let raw: &'de RawValue = map.next_value()?;
                            if raw.get() != "null" {
                                data = Some(raw);
                            }
                        }
                        InputField::Other => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let name = name.ok_or_else(|| de::Error::missing_field("name"))?;
                let shape = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
                let datatype = datatype.ok_or_else(|| de::Error::missing_field("datatype"))?;
                Ok(StreamingRequestInput {
                    name,
                    shape,
                    datatype,
                    parameters,
                    data,
                })
            }
        }

        deserializer.deserialize_map(InputVisitor(std::marker::PhantomData))
    }
}

/// Internal borrowed KServe v2 inference request used by `handle_infer` to avoid DOM allocation.
#[derive(Debug, Deserialize)]
pub(crate) struct StreamingInferenceRequest<'a> {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub parameters: Option<Map<String, Value>>,
    #[serde(borrow)]
    pub inputs: Vec<StreamingRequestInput<'a>>,
    #[serde(default)]
    pub outputs: Option<Vec<RequestOutput>>,
}

/// Streaming serializer for contiguous little-endian tensor bytes that writes JSON elements
/// directly through [`SerializeSeq`] without building `Vec<Value>`.
pub(crate) struct StreamingTensorData<'a> {
    dtype: KServeDataType,
    bytes: &'a [u8],
    expected_elems: usize,
}

impl<'a> StreamingTensorData<'a> {
    /// Validates `bytes.len()` against `dtype` and `expected_elems`, returning a zero-copy
    /// streaming serializer over `bytes`.
    pub(crate) fn new(
        dtype: KServeDataType,
        bytes: &'a [u8],
        tensor_name: &str,
        expected_elems: usize,
    ) -> ServingResult<Self> {
        let expected_bytes = expected_elems
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| {
                ServingError::protocol(format!(
                    "output `{tensor_name}` byte length overflow for {expected_elems} element(s)"
                ))
            })?;
        if bytes.len() != expected_bytes {
            return Err(ServingError::protocol(format!(
                "output `{tensor_name}` byte length mismatch: expected {expected_bytes} byte(s), \
                 got {}",
                bytes.len()
            )));
        }
        Ok(Self {
            dtype,
            bytes,
            expected_elems,
        })
    }
}

impl Serialize for StreamingTensorData<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.expected_elems))?;
        match self.dtype {
            KServeDataType::Bool => {
                for &b in self.bytes {
                    seq.serialize_element(&(b != 0))?;
                }
            }
            KServeDataType::Int8 => {
                for &b in self.bytes {
                    seq.serialize_element(&(b as i8))?;
                }
            }
            KServeDataType::Int16 => {
                for &c in self.bytes.as_chunks::<2>().0 {
                    seq.serialize_element(&i16::from_le_bytes(c))?;
                }
            }
            KServeDataType::Int32 => {
                for &c in self.bytes.as_chunks::<4>().0 {
                    seq.serialize_element(&i32::from_le_bytes(c))?;
                }
            }
            KServeDataType::Int64 => {
                for &c in self.bytes.as_chunks::<8>().0 {
                    seq.serialize_element(&i64::from_le_bytes(c))?;
                }
            }
            KServeDataType::Uint8 => {
                for &b in self.bytes {
                    seq.serialize_element(&b)?;
                }
            }
            KServeDataType::Uint16 => {
                for &c in self.bytes.as_chunks::<2>().0 {
                    seq.serialize_element(&u16::from_le_bytes(c))?;
                }
            }
            KServeDataType::Uint32 => {
                for &c in self.bytes.as_chunks::<4>().0 {
                    seq.serialize_element(&u32::from_le_bytes(c))?;
                }
            }
            KServeDataType::Uint64 => {
                for &c in self.bytes.as_chunks::<8>().0 {
                    seq.serialize_element(&u64::from_le_bytes(c))?;
                }
            }
            KServeDataType::Fp16 => {
                for &c in self.bytes.as_chunks::<2>().0 {
                    let v = f16_bits_to_f32(u16::from_le_bytes(c));
                    if !v.is_finite() {
                        return Err(S::Error::custom(
                            "inference produced non-finite output value(s)",
                        ));
                    }
                    seq.serialize_element(&v)?;
                }
            }
            KServeDataType::Bf16 => {
                for &c in self.bytes.as_chunks::<2>().0 {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16);
                    if !v.is_finite() {
                        return Err(S::Error::custom(
                            "inference produced non-finite output value(s)",
                        ));
                    }
                    seq.serialize_element(&v)?;
                }
            }
            KServeDataType::Fp32 => {
                for &c in self.bytes.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(c);
                    if !v.is_finite() {
                        return Err(S::Error::custom(
                            "inference produced non-finite output value(s)",
                        ));
                    }
                    seq.serialize_element(&v)?;
                }
            }
            KServeDataType::Fp64 => {
                for &c in self.bytes.as_chunks::<8>().0 {
                    let v = f64::from_le_bytes(c);
                    if !v.is_finite() {
                        return Err(S::Error::custom(
                            "inference produced non-finite output value(s)",
                        ));
                    }
                    seq.serialize_element(&v)?;
                }
            }
        }
        seq.end()
    }
}

/// Internal borrowed KServe v2 output entry serialized directly from raw bytes (or omitted `data`
/// when `parameters.binary_data_size` is set for binary responses).
#[derive(Serialize)]
pub(crate) struct StreamingResponseOutput<'a> {
    pub name: &'a str,
    pub shape: Cow<'a, [i64]>,
    pub datatype: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<StreamingTensorData<'a>>,
}

/// Internal borrowed KServe v2 inference response serialized without `Value` materialization.
#[derive(Serialize)]
pub(crate) struct StreamingInferenceResponse<'a> {
    pub model_name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_version: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<&'a Map<String, Value>>,
    pub outputs: Vec<StreamingResponseOutput<'a>>,
}

fn parse_binary_data_size_from_params(
    parameters: Option<&Map<String, Value>>,
    input_name: &str,
) -> ServingResult<Option<usize>> {
    let Some(params) = parameters else {
        return Ok(None);
    };
    let Some(raw) = params.get("binary_data_size") else {
        return Ok(None);
    };
    let Some(size_u64) = raw.as_u64() else {
        return Err(ServingError::invalid_arg(format!(
            "invalid `parameters.binary_data_size` for input `{input_name}`: \
             expected non-negative integer"
        )));
    };
    let size = usize::try_from(size_u64).map_err(|_| {
        ServingError::invalid_arg(format!(
            "`parameters.binary_data_size` ({size_u64}) overflows usize for input `{input_name}`"
        ))
    })?;
    Ok(Some(size))
}

fn parse_binary_data_size(req_input: &RequestInput) -> ServingResult<Option<usize>> {
    parse_binary_data_size_from_params(req_input.parameters.as_ref(), &req_input.name)
}

/// Parses an optional boolean parameter from a KServe v2 `parameters` map.
pub fn parse_bool_parameter(
    parameters: Option<&Map<String, Value>>,
    key: &str,
    context: &str,
) -> ServingResult<Option<bool>> {
    let Some(params) = parameters else {
        return Ok(None);
    };
    let Some(raw) = params.get(key) else {
        return Ok(None);
    };
    raw.as_bool().map(Some).ok_or_else(|| {
        ServingError::invalid_arg(format!(
            "invalid `parameters.{key}` for {context}: expected boolean"
        ))
    })
}

/// Selected output tensor index and whether it should be encoded with the KServe v2
/// `binary_data` extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedOutputSpec {
    pub index: usize,
    pub binary: bool,
}

/// Validates optional `request.outputs` names and per-output `binary_data` parameters, rejecting
/// unknown or duplicate entries, and returns ordered [`SelectedOutputSpec`] entries.
pub(crate) fn resolve_requested_outputs_with_binary(
    requested: Option<&[RequestOutput]>,
    metadata: &ModelMetadataResponse,
    default_binary_output: bool,
) -> ServingResult<Vec<SelectedOutputSpec>> {
    let Some(requested) = requested else {
        return Ok((0..metadata.outputs.len())
            .map(|index| SelectedOutputSpec {
                index,
                binary: default_binary_output,
            })
            .collect());
    };
    let mut seen = HashSet::with_capacity(requested.len());
    let mut selected = Vec::with_capacity(requested.len());
    for req_out in requested {
        if !seen.insert(req_out.name.as_str()) {
            return Err(ServingError::invalid_arg(format!(
                "duplicate output tensor `{}` in inference request",
                req_out.name
            )));
        }
        let Some(pos) = metadata
            .outputs
            .iter()
            .position(|spec| spec.name == req_out.name)
        else {
            return Err(ServingError::invalid_arg(format!(
                "unknown output tensor `{}` for model `{}`",
                req_out.name, metadata.name
            )));
        };
        let per_out_binary = parse_bool_parameter(
            req_out.parameters.as_ref(),
            "binary_data",
            &format!("output `{}`", req_out.name),
        )?
        .unwrap_or(default_binary_output);
        selected.push(SelectedOutputSpec {
            index: pos,
            binary: per_out_binary,
        });
    }
    Ok(selected)
}

/// Validates optional `request.outputs` names and rejects unknown or duplicate entries, returning
/// the ordered indices into `metadata.outputs` that should be serialized.
pub(crate) fn resolve_requested_outputs(
    requested: Option<&[RequestOutput]>,
    metadata: &ModelMetadataResponse,
) -> ServingResult<Vec<usize>> {
    resolve_requested_outputs_with_binary(requested, metadata, false)
        .map(|specs| specs.into_iter().map(|spec| spec.index).collect())
}

struct BinaryPayloadCursor<'a> {
    payload: Option<&'a [u8]>,
    offset: usize,
}

impl<'a> BinaryPayloadCursor<'a> {
    fn new(payload: Option<&'a [u8]>) -> Self {
        Self { payload, offset: 0 }
    }

    fn take_tensor(
        &mut self,
        input_name: &str,
        dtype: KServeDataType,
        expected_elems: usize,
        declared_size: usize,
    ) -> ServingResult<Vec<u8>> {
        let Some(payload) = self.payload else {
            return Err(ServingError::invalid_arg(format!(
                "input `{input_name}` sets `parameters.binary_data_size` without \
                 `Inference-Header-Content-Length` header"
            )));
        };
        let expected_bytes = expected_elems
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| {
                ServingError::invalid_arg(format!(
                    "input `{input_name}` byte length overflow for {expected_elems} element(s)"
                ))
            })?;
        if declared_size != expected_bytes {
            return Err(ServingError::invalid_arg(format!(
                "binary_data_size mismatch for input `{input_name}`: expected {expected_bytes} \
                 byte(s), got {declared_size}"
            )));
        }
        let end = self.offset.checked_add(declared_size).ok_or_else(|| {
            ServingError::invalid_arg(format!(
                "binary payload offset overflow for input `{input_name}`"
            ))
        })?;
        if end > payload.len() {
            return Err(ServingError::invalid_arg(format!(
                "truncated binary payload for input `{input_name}`: expected {declared_size} \
                 byte(s), only {} remaining",
                payload.len().saturating_sub(self.offset)
            )));
        }
        let slice = payload[self.offset..end].to_vec();
        self.offset = end;
        Ok(slice)
    }

    fn resolve_input<J>(
        &mut self,
        input_name: &str,
        dtype: KServeDataType,
        expected_elems: usize,
        json_data: Option<J>,
        binary_size: Option<usize>,
        encode_json: impl FnOnce(J) -> ServingResult<Vec<u8>>,
    ) -> ServingResult<Vec<u8>> {
        match (json_data, binary_size) {
            (Some(_), Some(_)) => Err(ServingError::invalid_arg(format!(
                "input `{input_name}` cannot specify both JSON `data` and \
                 `parameters.binary_data_size`"
            ))),
            (None, None) => Err(ServingError::invalid_arg(format!(
                "input `{input_name}` must provide either JSON `data` or \
                 `parameters.binary_data_size`"
            ))),
            (Some(data), None) => encode_json(data),
            (None, Some(declared_size)) => {
                self.take_tensor(input_name, dtype, expected_elems, declared_size)
            }
        }
    }

    fn finish(self) -> ServingResult<()> {
        if let Some(payload) = self.payload
            && self.offset != payload.len()
        {
            return Err(ServingError::invalid_arg(format!(
                "trailing binary payload has {} unconsumed byte(s)",
                payload.len() - self.offset
            )));
        }
        Ok(())
    }
}

fn validate_metadata_datatype(
    input_name: &str,
    actual_datatype: &str,
    spec: &TensorMetadata,
) -> ServingResult<KServeDataType> {
    if actual_datatype != spec.datatype {
        return Err(ServingError::invalid_arg(format!(
            "unsupported datatype `{actual_datatype}` for input `{input_name}`: expected `{}`",
            spec.datatype
        )));
    }
    KServeDataType::parse(&spec.datatype)
}

fn validate_and_extract_ordered_inputs<I, D, T>(
    inputs: impl ExactSizeIterator<Item = I>,
    metadata: &ModelMetadataResponse,
    max_batch_size: Option<usize>,
    input_header: impl Fn(&I) -> (&str, &[i64]),
    mut validate_dtype: impl FnMut(&I, &TensorMetadata) -> ServingResult<D>,
    mut extract: impl FnMut(I, D, usize) -> ServingResult<T>,
) -> ServingResult<(Vec<T>, usize)> {
    let expected_count = metadata.inputs.len();
    if inputs.len() != expected_count {
        return Err(ServingError::invalid_arg(format!(
            "expected {expected_count} input tensor(s) for model `{}`, got {}",
            metadata.name,
            inputs.len()
        )));
    }

    let mut ordered: Vec<Option<T>> = std::iter::repeat_with(|| None)
        .take(expected_count)
        .collect();
    let mut seen_names = HashSet::with_capacity(expected_count);
    let mut request_batch_size: Option<usize> = None;

    for req_input in inputs {
        let (pos, dtype_ctx, expected_elems) = {
            let (name, shape) = input_header(&req_input);
            let Some(pos) = metadata.inputs.iter().position(|spec| spec.name == name) else {
                return Err(ServingError::invalid_arg(format!(
                    "unknown input tensor `{name}` for model `{}`",
                    metadata.name
                )));
            };
            let spec = &metadata.inputs[pos];
            if !seen_names.insert(spec.name.as_str()) {
                return Err(ServingError::invalid_arg(format!(
                    "duplicate input tensor `{name}` in request"
                )));
            }
            let dtype_ctx = validate_dtype(&req_input, spec)?;
            let expected_elems = if let Some(max_batch) = max_batch_size {
                if spec.shape.is_empty() {
                    return Err(ServingError::invalid_arg(format!(
                        "input `{name}` has rank 0; dynamic batching requires rank >= 1"
                    )));
                }
                if shape.len() != spec.shape.len() || shape[1..] != spec.shape[1..] {
                    return Err(ServingError::invalid_arg(format!(
                        "shape mismatch for input `{name}`: expected leading batch axis in \
                         1..={max_batch} with trailing shape {:?}, got {shape:?}",
                        &spec.shape[1..]
                    )));
                }
                let batch_dim = usize::try_from(shape[0]).ok().filter(|&b| b >= 1);
                let Some(batch_size) = batch_dim else {
                    return Err(ServingError::invalid_arg(format!(
                        "invalid batch dimension {} for input `{name}`: expected 1..={max_batch}",
                        shape[0]
                    )));
                };
                if batch_size > max_batch {
                    return Err(ServingError::invalid_arg(format!(
                        "batch size {batch_size} for input `{name}` exceeds max_batch_size \
                         {max_batch}"
                    )));
                }
                if let Some(prev_batch) = request_batch_size {
                    if prev_batch != batch_size {
                        return Err(ServingError::invalid_arg(format!(
                            "inconsistent batch size for input `{name}`: expected {prev_batch} to \
                             match earlier inputs, got {batch_size}"
                        )));
                    }
                } else {
                    request_batch_size = Some(batch_size);
                }
                spec.num_elements_for_batch(batch_size)?
            } else {
                if shape != spec.shape {
                    return Err(ServingError::invalid_arg(format!(
                        "shape mismatch for input `{name}`: expected {:?}, got {shape:?}",
                        spec.shape
                    )));
                }
                spec.num_elements()?
            };
            (pos, dtype_ctx, expected_elems)
        };
        let extracted = extract(req_input, dtype_ctx, expected_elems)?;
        ordered[pos] = Some(extracted);
    }

    let mut result = Vec::with_capacity(expected_count);
    for (idx, maybe_buf) in ordered.into_iter().enumerate() {
        match maybe_buf {
            Some(buf) => result.push(buf),
            None => {
                return Err(ServingError::invalid_arg(format!(
                    "missing required input tensor `{}` for model `{}`",
                    metadata.inputs[idx].name, metadata.name
                )));
            }
        }
    }
    Ok((result, request_batch_size.unwrap_or(1)))
}

/// Validates a borrowed [`StreamingInferenceRequest`] against `metadata`, resolving requested
/// [`SelectedOutputSpec`] entries and extracting ordered little-endian input byte buffers.
///
/// When `max_batch_size` is `Some(max_batch)`, allows a variable leading batch axis in
/// `1..=max_batch` across all inputs and returns the resolved request batch size.
pub(crate) fn validate_and_extract_streaming_inputs_with_batching(
    request: StreamingInferenceRequest<'_>,
    metadata: &ModelMetadataResponse,
    binary_payload: Option<&[u8]>,
    max_batch_size: Option<usize>,
) -> ServingResult<(Vec<Vec<u8>>, Vec<SelectedOutputSpec>, usize)> {
    let default_binary_output = parse_bool_parameter(
        request.parameters.as_ref(),
        "binary_data_output",
        "inference request",
    )?
    .unwrap_or(false);
    let selected_outputs = resolve_requested_outputs_with_binary(
        request.outputs.as_deref(),
        metadata,
        default_binary_output,
    )?;

    let mut binary_cursor = BinaryPayloadCursor::new(binary_payload);
    let (result, batch_size) = validate_and_extract_ordered_inputs(
        request.inputs.into_iter(),
        metadata,
        max_batch_size,
        |req_input| (req_input.name.as_str(), req_input.shape.as_slice()),
        |req_input, spec| validate_metadata_datatype(&req_input.name, &req_input.datatype, spec),
        |req_input, dtype, expected_elems| {
            let binary_size =
                parse_binary_data_size_from_params(req_input.parameters.as_ref(), &req_input.name)?;
            binary_cursor.resolve_input(
                &req_input.name,
                dtype,
                expected_elems,
                req_input.data,
                binary_size,
                |raw| dtype.encode_json_raw_data(raw, &req_input.name, expected_elems),
            )
        },
    )?;
    binary_cursor.finish()?;
    Ok((result, selected_outputs, batch_size))
}

/// Validates a KServe v2 [`InferenceRequest`] against `metadata` and extracts ordered
/// little-endian raw byte buffers matching `metadata.inputs`.
///
/// When `binary_payload` is `Some(bytes)`, inputs declaring `parameters.binary_data_size` slice
/// contiguous little-endian bytes from `bytes` in the order inputs appear in `request.inputs`.
pub fn validate_and_extract_inputs(
    request: &InferenceRequest,
    metadata: &ModelMetadataResponse,
    binary_payload: Option<&[u8]>,
) -> ServingResult<Vec<Vec<u8>>> {
    resolve_requested_outputs(request.outputs.as_deref(), metadata)?;

    let mut binary_cursor = BinaryPayloadCursor::new(binary_payload);
    let (result, _batch_size) = validate_and_extract_ordered_inputs(
        request.inputs.iter(),
        metadata,
        None,
        |req_input| (req_input.name.as_str(), req_input.shape.as_slice()),
        |req_input, spec| validate_metadata_datatype(&req_input.name, &req_input.datatype, spec),
        |req_input, dtype, expected_elems| {
            let binary_size = parse_binary_data_size(req_input)?;
            binary_cursor.resolve_input(
                &req_input.name,
                dtype,
                expected_elems,
                req_input.data.as_ref(),
                binary_size,
                |json_data| dtype.encode_json_data(json_data, &req_input.name, expected_elems),
            )
        },
    )?;
    binary_cursor.finish()?;
    Ok(result)
}

/// Validates a KServe v2 [`InferenceRequest`] against `metadata` and extracts ordered `f32`
/// input buffers matching `metadata.inputs`.
pub fn validate_and_extract_f32_inputs(
    request: &InferenceRequest,
    metadata: &ModelMetadataResponse,
) -> ServingResult<Vec<Vec<f32>>> {
    resolve_requested_outputs(request.outputs.as_deref(), metadata)?;

    let (result, _batch_size) = validate_and_extract_ordered_inputs(
        request.inputs.iter(),
        metadata,
        None,
        |req_input| (req_input.name.as_str(), req_input.shape.as_slice()),
        |req_input, _spec| {
            if req_input.datatype != KSERVE_DATATYPE_FP32 {
                return Err(ServingError::invalid_arg(format!(
                    "unsupported datatype `{}` for input `{}`: expected `{KSERVE_DATATYPE_FP32}`",
                    req_input.datatype, req_input.name
                )));
            }
            Ok(())
        },
        |req_input, (), expected_elems| {
            if parse_binary_data_size(req_input)?.is_some() {
                return Err(ServingError::invalid_arg(format!(
                    "input `{}` specifies `parameters.binary_data_size`, which is not supported \
                     by JSON-only f32 extraction",
                    req_input.name
                )));
            }
            let Some(data) = &req_input.data else {
                return Err(ServingError::invalid_arg(format!(
                    "input `{}` is missing JSON `data`",
                    req_input.name
                )));
            };
            let mut flat = Vec::with_capacity(expected_elems);
            flatten_f32_data(data, &req_input.name, expected_elems, &mut flat)?;
            if flat.len() != expected_elems {
                return Err(ServingError::invalid_arg(format!(
                    "element count mismatch for input `{}`: expected {expected_elems}, got {}",
                    req_input.name,
                    flat.len()
                )));
            }
            Ok(flat)
        },
    )?;
    Ok(result)
}

const MAX_DATA_NESTING_DEPTH: usize = 64;

struct StreamingEncodeState<'a> {
    dtype: KServeDataType,
    tensor_name: &'a str,
    max_elements: usize,
    count: usize,
    out: &'a mut Vec<u8>,
    error: Option<ServingError>,
}

impl StreamingEncodeState<'_> {
    fn fail<E: de::Error>(&mut self, msg: String) -> E {
        let err = E::custom(&msg);
        self.error = Some(ServingError::invalid_arg(msg));
        err
    }

    fn check_capacity<E: de::Error>(&mut self) -> Result<(), E> {
        if self.count >= self.max_elements {
            return Err(self.fail(format!(
                "too many elements for input `{}`: expected {}",
                self.tensor_name, self.max_elements
            )));
        }
        Ok(())
    }

    fn fail_wrong_scalar_type<E: de::Error>(&mut self) -> E {
        let dtype_name = self.dtype.as_str();
        let msg = match self.dtype {
            KServeDataType::Bool => format!(
                "input `{}` data must contain only JSON booleans for `BOOL`",
                self.tensor_name
            ),
            KServeDataType::Int8
            | KServeDataType::Int16
            | KServeDataType::Int32
            | KServeDataType::Int64 => format!(
                "input `{}` data must contain only integers for `{dtype_name}`",
                self.tensor_name
            ),
            KServeDataType::Uint8
            | KServeDataType::Uint16
            | KServeDataType::Uint32
            | KServeDataType::Uint64 => format!(
                "input `{}` data must contain only unsigned integers for `{dtype_name}`",
                self.tensor_name
            ),
            KServeDataType::Fp16
            | KServeDataType::Bf16
            | KServeDataType::Fp32
            | KServeDataType::Fp64 => format!(
                "input `{}` data must contain only finite JSON numbers for `{dtype_name}`",
                self.tensor_name
            ),
        };
        self.fail(msg)
    }

    fn encode_signed_int<E: de::Error>(&mut self, v: i64) -> Result<(), E> {
        match self.dtype {
            KServeDataType::Int8 => {
                let narrowed = i8::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `INT8` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.push(narrowed as u8);
            }
            KServeDataType::Int16 => {
                let narrowed = i16::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `INT16` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.extend_from_slice(&narrowed.to_le_bytes());
            }
            KServeDataType::Int32 => {
                let narrowed = i32::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `INT32` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.extend_from_slice(&narrowed.to_le_bytes());
            }
            KServeDataType::Int64 => {
                self.out.extend_from_slice(&v.to_le_bytes());
            }
            _ => return Err(self.fail_wrong_scalar_type()),
        }
        self.count += 1;
        Ok(())
    }

    fn encode_unsigned_int<E: de::Error>(&mut self, v: u64) -> Result<(), E> {
        match self.dtype {
            KServeDataType::Uint8 => {
                let narrowed = u8::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `UINT8` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.push(narrowed);
            }
            KServeDataType::Uint16 => {
                let narrowed = u16::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `UINT16` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.extend_from_slice(&narrowed.to_le_bytes());
            }
            KServeDataType::Uint32 => {
                let narrowed = u32::try_from(v).map_err(|_| {
                    self.fail(format!(
                        "value `{v}` out of range for `UINT32` input `{}`",
                        self.tensor_name
                    ))
                })?;
                self.out.extend_from_slice(&narrowed.to_le_bytes());
            }
            KServeDataType::Uint64 => {
                self.out.extend_from_slice(&v.to_le_bytes());
            }
            _ => return Err(self.fail_wrong_scalar_type()),
        }
        self.count += 1;
        Ok(())
    }

    fn encode_float<E: de::Error>(&mut self, raw: f64) -> Result<(), E> {
        if !raw.is_finite() {
            return Err(self.fail(format!(
                "non-finite {} value `{raw}` in input `{}`",
                self.dtype.as_str(),
                self.tensor_name
            )));
        }
        match self.dtype {
            KServeDataType::Fp32 => {
                let val = raw as f32;
                if !val.is_finite() {
                    return Err(self.fail(format!(
                        "non-finite f32 value `{raw}` in input `{}`",
                        self.tensor_name
                    )));
                }
                self.out.extend_from_slice(&val.to_le_bytes());
            }
            KServeDataType::Fp64 => {
                self.out.extend_from_slice(&raw.to_le_bytes());
            }
            KServeDataType::Fp16 => {
                let val = raw as f32;
                if !val.is_finite() {
                    return Err(self.fail(format!(
                        "non-finite f16 value `{raw}` in input `{}`",
                        self.tensor_name
                    )));
                }
                let bits = f32_to_f16_bits(val);
                if (bits & 0x7c00) == 0x7c00 {
                    return Err(self.fail(format!(
                        "value `{raw}` overflows finite `FP16` range in input `{}`",
                        self.tensor_name
                    )));
                }
                self.out.extend_from_slice(&bits.to_le_bytes());
            }
            KServeDataType::Bf16 => {
                let val = raw as f32;
                if !val.is_finite() {
                    return Err(self.fail(format!(
                        "non-finite bf16 value `{raw}` in input `{}`",
                        self.tensor_name
                    )));
                }
                let bits = (val.to_bits() >> 16) as u16;
                if (bits & 0x7f80) == 0x7f80 {
                    return Err(self.fail(format!(
                        "value `{raw}` overflows finite `BF16` range in input `{}`",
                        self.tensor_name
                    )));
                }
                self.out.extend_from_slice(&bits.to_le_bytes());
            }
            _ => return Err(self.fail_wrong_scalar_type()),
        }
        self.count += 1;
        Ok(())
    }

    fn push_bool<E: de::Error>(&mut self, v: bool) -> Result<(), E> {
        self.check_capacity()?;
        if self.dtype != KServeDataType::Bool {
            return Err(self.fail_wrong_scalar_type());
        }
        self.out.push(u8::from(v));
        self.count += 1;
        Ok(())
    }

    fn push_i64<E: de::Error>(&mut self, v: i64) -> Result<(), E> {
        self.check_capacity()?;
        match self.dtype {
            KServeDataType::Int8
            | KServeDataType::Int16
            | KServeDataType::Int32
            | KServeDataType::Int64 => self.encode_signed_int(v),
            KServeDataType::Uint8
            | KServeDataType::Uint16
            | KServeDataType::Uint32
            | KServeDataType::Uint64 => {
                let Ok(unsigned) = u64::try_from(v) else {
                    return Err(self.fail(format!(
                        "value `{v}` is not a valid in-range unsigned integer for `{}` input `{}`",
                        self.dtype.as_str(),
                        self.tensor_name
                    )));
                };
                self.encode_unsigned_int(unsigned)
            }
            KServeDataType::Fp16
            | KServeDataType::Bf16
            | KServeDataType::Fp32
            | KServeDataType::Fp64 => self.encode_float(v as f64),
            KServeDataType::Bool => Err(self.fail_wrong_scalar_type()),
        }
    }

    fn push_u64<E: de::Error>(&mut self, v: u64) -> Result<(), E> {
        self.check_capacity()?;
        match self.dtype {
            KServeDataType::Int8
            | KServeDataType::Int16
            | KServeDataType::Int32
            | KServeDataType::Int64 => {
                let Ok(signed) = i64::try_from(v) else {
                    return Err(self.fail(format!(
                        "value `{v}` is not a valid in-range integer for `{}` input `{}`",
                        self.dtype.as_str(),
                        self.tensor_name
                    )));
                };
                self.encode_signed_int(signed)
            }
            KServeDataType::Uint8
            | KServeDataType::Uint16
            | KServeDataType::Uint32
            | KServeDataType::Uint64 => self.encode_unsigned_int(v),
            KServeDataType::Fp16
            | KServeDataType::Bf16
            | KServeDataType::Fp32
            | KServeDataType::Fp64 => self.encode_float(v as f64),
            KServeDataType::Bool => Err(self.fail_wrong_scalar_type()),
        }
    }

    fn push_f64<E: de::Error>(&mut self, v: f64) -> Result<(), E> {
        self.check_capacity()?;
        match self.dtype {
            KServeDataType::Fp16
            | KServeDataType::Bf16
            | KServeDataType::Fp32
            | KServeDataType::Fp64 => self.encode_float(v),
            KServeDataType::Int8
            | KServeDataType::Int16
            | KServeDataType::Int32
            | KServeDataType::Int64 => Err(self.fail(format!(
                "value `{v}` is not a valid in-range integer for `{}` input `{}`",
                self.dtype.as_str(),
                self.tensor_name
            ))),
            KServeDataType::Uint8
            | KServeDataType::Uint16
            | KServeDataType::Uint32
            | KServeDataType::Uint64 => Err(self.fail(format!(
                "value `{v}` is not a valid in-range unsigned integer for `{}` input `{}`",
                self.dtype.as_str(),
                self.tensor_name
            ))),
            KServeDataType::Bool => Err(self.fail_wrong_scalar_type()),
        }
    }
}

struct JsonTensorArraySeed<'a, 'b> {
    state: &'a mut StreamingEncodeState<'b>,
}

impl<'de> DeserializeSeed<'de> for JsonTensorArraySeed<'_, '_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for JsonTensorArraySeed<'_, '_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a KServe v2 JSON tensor array")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq
            .next_element_seed(JsonTensorElemSeed {
                state: self.state,
                depth: 0,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }

    fn visit_map<A: de::MapAccess<'de>>(self, _map: A) -> Result<Self::Value, A::Error> {
        Err(self.state.fail(format!(
            "input `{}` data must be a JSON array",
            self.state.tensor_name
        )))
    }
}

struct JsonTensorElemSeed<'a, 'b> {
    state: &'a mut StreamingEncodeState<'b>,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for JsonTensorElemSeed<'_, '_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for JsonTensorElemSeed<'_, '_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a KServe v2 JSON tensor element or nested array")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let next_depth = self.depth + 1;
        if next_depth > MAX_DATA_NESTING_DEPTH {
            return Err(self.state.fail(format!(
                "input `{}` data nesting depth exceeds limit ({MAX_DATA_NESTING_DEPTH})",
                self.state.tensor_name
            )));
        }
        while seq
            .next_element_seed(JsonTensorElemSeed {
                state: self.state,
                depth: next_depth,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        self.state.push_bool(v)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        self.state.push_i64(v)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        self.state.push_u64(v)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        self.state.push_f64(v)
    }

    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        self.state.check_capacity()?;
        Err(self.state.fail_wrong_scalar_type())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.state.check_capacity()?;
        Err(self.state.fail_wrong_scalar_type())
    }

    fn visit_map<A: de::MapAccess<'de>>(self, _map: A) -> Result<Self::Value, A::Error> {
        self.state.check_capacity()?;
        Err(self.state.fail_wrong_scalar_type())
    }
}

fn encode_json_data_inner(
    dtype: KServeDataType,
    value: &Value,
    tensor_name: &str,
    max_elements: usize,
    depth: usize,
    count: &mut usize,
    out: &mut Vec<u8>,
) -> ServingResult<()> {
    if depth > MAX_DATA_NESTING_DEPTH {
        return Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data nesting depth exceeds limit ({MAX_DATA_NESTING_DEPTH})"
        )));
    }
    match value {
        Value::Array(items) => {
            for item in items {
                if let Value::Array(_) = item {
                    encode_json_data_inner(
                        dtype,
                        item,
                        tensor_name,
                        max_elements,
                        depth + 1,
                        count,
                        out,
                    )?;
                } else {
                    if *count >= max_elements {
                        return Err(ServingError::invalid_arg(format!(
                            "too many elements for input `{tensor_name}`: expected {max_elements}"
                        )));
                    }
                    encode_json_scalar(dtype, item, tensor_name, out)?;
                    *count += 1;
                }
            }
            Ok(())
        }
        _ => Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data must be a JSON array"
        ))),
    }
}

fn encode_json_scalar(
    dtype: KServeDataType,
    item: &Value,
    tensor_name: &str,
    out: &mut Vec<u8>,
) -> ServingResult<()> {
    match dtype {
        KServeDataType::Bool => match item {
            Value::Bool(b) => {
                out.push(u8::from(*b));
                Ok(())
            }
            _ => Err(ServingError::invalid_arg(format!(
                "input `{tensor_name}` data must contain only JSON booleans for `BOOL`"
            ))),
        },
        KServeDataType::Int8 => {
            let v = require_signed_int(item, tensor_name, "INT8")?;
            let narrowed = i8::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `INT8` input `{tensor_name}`"
                ))
            })?;
            out.push(narrowed as u8);
            Ok(())
        }
        KServeDataType::Int16 => {
            let v = require_signed_int(item, tensor_name, "INT16")?;
            let narrowed = i16::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `INT16` input `{tensor_name}`"
                ))
            })?;
            out.extend_from_slice(&narrowed.to_le_bytes());
            Ok(())
        }
        KServeDataType::Int32 => {
            let v = require_signed_int(item, tensor_name, "INT32")?;
            let narrowed = i32::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `INT32` input `{tensor_name}`"
                ))
            })?;
            out.extend_from_slice(&narrowed.to_le_bytes());
            Ok(())
        }
        KServeDataType::Int64 => {
            let v = require_signed_int(item, tensor_name, "INT64")?;
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        KServeDataType::Uint8 => {
            let v = require_unsigned_int(item, tensor_name, "UINT8")?;
            let narrowed = u8::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `UINT8` input `{tensor_name}`"
                ))
            })?;
            out.push(narrowed);
            Ok(())
        }
        KServeDataType::Uint16 => {
            let v = require_unsigned_int(item, tensor_name, "UINT16")?;
            let narrowed = u16::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `UINT16` input `{tensor_name}`"
                ))
            })?;
            out.extend_from_slice(&narrowed.to_le_bytes());
            Ok(())
        }
        KServeDataType::Uint32 => {
            let v = require_unsigned_int(item, tensor_name, "UINT32")?;
            let narrowed = u32::try_from(v).map_err(|_| {
                ServingError::invalid_arg(format!(
                    "value `{v}` out of range for `UINT32` input `{tensor_name}`"
                ))
            })?;
            out.extend_from_slice(&narrowed.to_le_bytes());
            Ok(())
        }
        KServeDataType::Uint64 => {
            let v = require_unsigned_int(item, tensor_name, "UINT64")?;
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        KServeDataType::Fp32 => {
            let raw = require_finite_f64(item, tensor_name, "FP32")?;
            let val = raw as f32;
            if !val.is_finite() {
                return Err(ServingError::invalid_arg(format!(
                    "non-finite f32 value `{raw}` in input `{tensor_name}`"
                )));
            }
            out.extend_from_slice(&val.to_le_bytes());
            Ok(())
        }
        KServeDataType::Fp64 => {
            let raw = require_finite_f64(item, tensor_name, "FP64")?;
            out.extend_from_slice(&raw.to_le_bytes());
            Ok(())
        }
        KServeDataType::Fp16 => {
            let raw = require_finite_f64(item, tensor_name, "FP16")?;
            let val = raw as f32;
            if !val.is_finite() {
                return Err(ServingError::invalid_arg(format!(
                    "non-finite f16 value `{raw}` in input `{tensor_name}`"
                )));
            }
            let bits = f32_to_f16_bits(val);
            if (bits & 0x7c00) == 0x7c00 {
                return Err(ServingError::invalid_arg(format!(
                    "value `{raw}` overflows finite `FP16` range in input `{tensor_name}`"
                )));
            }
            out.extend_from_slice(&bits.to_le_bytes());
            Ok(())
        }
        KServeDataType::Bf16 => {
            let raw = require_finite_f64(item, tensor_name, "BF16")?;
            let val = raw as f32;
            if !val.is_finite() {
                return Err(ServingError::invalid_arg(format!(
                    "non-finite bf16 value `{raw}` in input `{tensor_name}`"
                )));
            }
            let bits = (val.to_bits() >> 16) as u16;
            if (bits & 0x7f80) == 0x7f80 {
                return Err(ServingError::invalid_arg(format!(
                    "value `{raw}` overflows finite `BF16` range in input `{tensor_name}`"
                )));
            }
            out.extend_from_slice(&bits.to_le_bytes());
            Ok(())
        }
    }
}

fn require_signed_int(item: &Value, tensor_name: &str, dtype_name: &str) -> ServingResult<i64> {
    let Value::Number(num) = item else {
        return Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data must contain only integers for `{dtype_name}`"
        )));
    };
    num.as_i64().ok_or_else(|| {
        ServingError::invalid_arg(format!(
            "value `{num}` is not a valid in-range integer for `{dtype_name}` input \
             `{tensor_name}`"
        ))
    })
}

fn require_unsigned_int(item: &Value, tensor_name: &str, dtype_name: &str) -> ServingResult<u64> {
    let Value::Number(num) = item else {
        return Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data must contain only unsigned integers for `{dtype_name}`"
        )));
    };
    num.as_u64().ok_or_else(|| {
        ServingError::invalid_arg(format!(
            "value `{num}` is not a valid in-range unsigned integer for `{dtype_name}` input \
             `{tensor_name}`"
        ))
    })
}

fn require_finite_f64(item: &Value, tensor_name: &str, dtype_name: &str) -> ServingResult<f64> {
    let Value::Number(num) = item else {
        return Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data must contain only finite JSON numbers for `{dtype_name}`"
        )));
    };
    let raw = num.as_f64().ok_or_else(|| {
        ServingError::invalid_arg(format!("invalid numeric value in input `{tensor_name}`"))
    })?;
    if !raw.is_finite() {
        return Err(ServingError::invalid_arg(format!(
            "non-finite {dtype_name} value `{raw}` in input `{tensor_name}`"
        )));
    }
    Ok(raw)
}

fn flatten_f32_data(
    value: &Value,
    tensor_name: &str,
    max_elements: usize,
    out: &mut Vec<f32>,
) -> ServingResult<()> {
    flatten_f32_data_inner(value, tensor_name, max_elements, 0, out)
}

fn flatten_f32_data_inner(
    value: &Value,
    tensor_name: &str,
    max_elements: usize,
    depth: usize,
    out: &mut Vec<f32>,
) -> ServingResult<()> {
    if depth > MAX_DATA_NESTING_DEPTH {
        return Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data nesting depth exceeds limit ({MAX_DATA_NESTING_DEPTH})"
        )));
    }
    match value {
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::Array(_) => {
                        flatten_f32_data_inner(item, tensor_name, max_elements, depth + 1, out)?;
                    }
                    Value::Number(num) => {
                        if out.len() >= max_elements {
                            return Err(ServingError::invalid_arg(format!(
                                "too many elements for input `{tensor_name}`: expected \
                                 {max_elements}"
                            )));
                        }
                        let raw = num.as_f64().ok_or_else(|| {
                            ServingError::invalid_arg(format!(
                                "invalid numeric value in input `{tensor_name}`"
                            ))
                        })?;
                        let val = raw as f32;
                        if !val.is_finite() {
                            return Err(ServingError::invalid_arg(format!(
                                "non-finite f32 value `{raw}` in input `{tensor_name}`"
                            )));
                        }
                        out.push(val);
                    }
                    _ => {
                        return Err(ServingError::invalid_arg(format!(
                            "input `{tensor_name}` data must contain only finite JSON numbers"
                        )));
                    }
                }
            }
            Ok(())
        }
        _ => Err(ServingError::invalid_arg(format!(
            "input `{tensor_name}` data must be a JSON array of numbers"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn validate_and_extract_streaming_inputs(
        request: StreamingInferenceRequest<'_>,
        metadata: &ModelMetadataResponse,
        binary_payload: Option<&[u8]>,
    ) -> ServingResult<(Vec<Vec<u8>>, Vec<SelectedOutputSpec>)> {
        let (inputs, selected_outputs, _batch_size) =
            validate_and_extract_streaming_inputs_with_batching(
                request,
                metadata,
                binary_payload,
                None,
            )?;
        Ok((inputs, selected_outputs))
    }

    fn sample_metadata() -> ModelMetadataResponse {
        ModelMetadataResponse {
            name: "add_vec".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![
                TensorMetadata {
                    name: "a".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![2, 2],
                },
                TensorMetadata {
                    name: "b".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![2, 2],
                },
            ],
            outputs: vec![TensorMetadata {
                name: "out".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![2, 2],
            }],
        }
    }

    #[test]
    fn test_validate_extract_reorders_by_name_and_supports_nested_arrays() {
        let meta = sample_metadata();
        let req: InferenceRequest = serde_json::from_value(json!({
            "id": "req-42",
            "inputs": [
                {
                    "name": "b",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "data": [[10.0, 20.0], [30.0, 40.0]]
                },
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "data": [1, 2, 3, 4]
                }
            ],
            "outputs": [{"name": "out"}]
        }))
        .expect("parse valid request");

        let extracted = validate_and_extract_f32_inputs(&req, &meta).expect("valid inputs");
        assert_eq!(
            extracted,
            vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]]
        );
    }

    #[test]
    fn test_validate_rejects_bad_datatype_shape_count_duplicate_and_non_numeric() {
        let meta = sample_metadata();

        // Wrong datatype
        let bad_dtype: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "INT32", "data": [1, 2, 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&bad_dtype, &meta).expect_err("bad dtype");
        assert!(err.to_string().contains("unsupported datatype"));

        // Wrong shape
        let bad_shape: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [4], "datatype": "FP32", "data": [1, 2, 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&bad_shape, &meta).expect_err("bad shape");
        assert!(err.to_string().contains("shape mismatch"));

        // Wrong element count (too few)
        let too_few: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&too_few, &meta).expect_err("too few");
        assert!(err.to_string().contains("element count mismatch"));

        // Wrong element count (too many)
        let too_many: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4, 5]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&too_many, &meta).expect_err("too many");
        assert!(err.to_string().contains("too many elements"));

        // Duplicate input
        let dup: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]},
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&dup, &meta).expect_err("duplicate");
        assert!(err.to_string().contains("duplicate input tensor"));

        // Non-numeric element
        let bad_val: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, "x", 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&bad_val, &meta).expect_err("non-numeric");
        assert!(err.to_string().contains("finite JSON numbers"));

        // Unknown output filter
        let bad_out: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ],
            "outputs": [{"name": "missing"}]
        }))
        .expect("parse");
        let err = validate_and_extract_f32_inputs(&bad_out, &meta).expect_err("unknown output");
        assert!(err.to_string().contains("unknown output tensor"));
    }

    #[test]
    fn test_server_metadata_response_serialization() {
        let meta = ServerMetadataResponse {
            name: CASTFORGE_PLATFORM.to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            extensions: Vec::new(),
        };
        let encoded = serde_json::to_value(&meta).expect("serialize server metadata");
        assert_eq!(
            encoded,
            json!({
                "name": "castforge",
                "version": env!("CARGO_PKG_VERSION"),
                "extensions": []
            })
        );
        let decoded: ServerMetadataResponse =
            serde_json::from_value(encoded).expect("deserialize server metadata");
        assert_eq!(decoded, meta);
    }

    #[test]
    fn test_model_statistics_response_serialization() {
        let stats = ModelStatisticsResponse {
            model_stats: vec![ModelStatistics {
                name: "add_vec".to_string(),
                version: "1".to_string(),
                inference_count: 3,
                execution_count: 3,
                inference_stats: InferenceStats {
                    success: StatDuration { count: 3, ns: 900 },
                    fail: StatDuration { count: 1, ns: 120 },
                    queue: StatDuration { count: 4, ns: 80 },
                    compute_input: StatDuration { count: 3, ns: 150 },
                    compute_infer: StatDuration { count: 3, ns: 500 },
                    compute_output: StatDuration { count: 3, ns: 170 },
                },
            }],
        };
        let encoded = serde_json::to_value(&stats).expect("serialize model statistics");
        assert_eq!(
            encoded,
            json!({
                "model_stats": [
                    {
                        "name": "add_vec",
                        "version": "1",
                        "inference_count": 3,
                        "execution_count": 3,
                        "inference_stats": {
                            "success": { "count": 3, "ns": 900 },
                            "fail": { "count": 1, "ns": 120 },
                            "queue": { "count": 4, "ns": 80 },
                            "compute_input": { "count": 3, "ns": 150 },
                            "compute_infer": { "count": 3, "ns": 500 },
                            "compute_output": { "count": 3, "ns": 170 }
                        }
                    }
                ]
            })
        );
        let decoded: ModelStatisticsResponse =
            serde_json::from_value(encoded).expect("deserialize model statistics");
        assert_eq!(decoded, stats);
        assert_eq!(KSERVE_EXT_STATISTICS, "statistics");
    }

    #[test]
    fn test_kserve_typed_encode_decode_range_and_non_finite_validation() {
        // Integer round-trip and range checks
        let i8_bytes = KServeDataType::Int8
            .encode_json_data(&json!([-128, 0, 127]), "x", 3)
            .expect("valid i8");
        assert_eq!(
            KServeDataType::Int8
                .decode_bytes_to_json(&i8_bytes, "x", 3)
                .expect("decode i8"),
            vec![json!(-128), json!(0), json!(127)]
        );
        assert!(
            KServeDataType::Int8
                .encode_json_data(&json!([128]), "x", 1)
                .is_err()
        );
        assert!(
            KServeDataType::Int8
                .encode_json_data(&json!([-129]), "x", 1)
                .is_err()
        );

        let u8_bytes = KServeDataType::Uint8
            .encode_json_data(&json!([0, 255]), "u", 2)
            .expect("valid u8");
        assert_eq!(
            KServeDataType::Uint8
                .decode_bytes_to_json(&u8_bytes, "u", 2)
                .expect("decode u8"),
            vec![json!(0), json!(255)]
        );
        assert!(
            KServeDataType::Uint8
                .encode_json_data(&json!([-1]), "u", 1)
                .is_err()
        );
        assert!(
            KServeDataType::Uint8
                .encode_json_data(&json!([256]), "u", 1)
                .is_err()
        );
        assert!(
            KServeDataType::Int32
                .encode_json_data(&json!([1.5]), "i", 1)
                .is_err()
        );

        // Bool round-trip and rejection of non-bool
        let bool_bytes = KServeDataType::Bool
            .encode_json_data(&json!([true, false]), "b", 2)
            .expect("valid bool");
        assert_eq!(
            KServeDataType::Bool
                .decode_bytes_to_json(&bool_bytes, "b", 2)
                .expect("decode bool"),
            vec![json!(true), json!(false)]
        );
        assert!(
            KServeDataType::Bool
                .encode_json_data(&json!([1]), "b", 1)
                .is_err()
        );

        // FP64, FP16, BF16 round-trip and non-finite output rejection
        let f64_bytes = KServeDataType::Fp64
            .encode_json_data(&json!([1.25, -3.5]), "d", 2)
            .expect("valid f64");
        assert_eq!(
            KServeDataType::Fp64
                .decode_bytes_to_json(&f64_bytes, "d", 2)
                .expect("decode f64"),
            vec![json!(1.25), json!(-3.5)]
        );
        let nan_f64 = f64::NAN.to_le_bytes();
        assert!(
            KServeDataType::Fp64
                .decode_bytes_to_json(&nan_f64, "d", 1)
                .is_err()
        );
        let inf_f32 = f32::INFINITY.to_le_bytes();
        assert!(
            KServeDataType::Fp32
                .decode_bytes_to_json(&inf_f32, "f", 1)
                .is_err()
        );
        let f16_bytes = KServeDataType::Fp16
            .encode_json_data(&json!([1.5, -2.0]), "h", 2)
            .expect("valid f16");
        assert_eq!(
            KServeDataType::Fp16
                .decode_bytes_to_json(&f16_bytes, "h", 2)
                .expect("decode f16"),
            vec![json!(1.5), json!(-2.0)]
        );
        let bf16_bytes = KServeDataType::Bf16
            .encode_json_data(&json!([1.5, -2.0]), "bf", 2)
            .expect("valid bf16");
        assert_eq!(
            KServeDataType::Bf16
                .decode_bytes_to_json(&bf16_bytes, "bf", 2)
                .expect("decode bf16"),
            vec![json!(1.5), json!(-2.0)]
        );
    }

    #[test]
    fn test_streaming_encode_and_serialize_parity_across_all_datatypes() {
        let cases: &[(KServeDataType, &str, usize)] = &[
            (KServeDataType::Bool, "[true, false, [true]]", 3),
            (KServeDataType::Int8, "[[-128, 0], [127]]", 3),
            (KServeDataType::Int16, "[-32768, 0, 32767]", 3),
            (KServeDataType::Int32, "[[-2147483648], 42, 2147483647]", 3),
            (
                KServeDataType::Int64,
                "[-9223372036854775808, 0, 9223372036854775807]",
                3,
            ),
            (KServeDataType::Uint8, "[0, 128, 255]", 3),
            (KServeDataType::Uint16, "[0, 65535]", 2),
            (KServeDataType::Uint32, "[0, 4294967295]", 2),
            (KServeDataType::Uint64, "[0, 18446744073709551615]", 2),
            (KServeDataType::Fp16, "[[1.5, -2.0], [0, 3]]", 4),
            (KServeDataType::Bf16, "[[1.5, -2.0], [0, -4]]", 4),
            (KServeDataType::Fp32, "[[1.25, -3.5], [0, 7]]", 4),
            (KServeDataType::Fp64, "[[1.25, -3.5], [0, 9]]", 4),
        ];

        for &(dtype, raw_json, expected_elems) in cases {
            let value: Value = serde_json::from_str(raw_json).expect("parse value");
            let raw: Box<RawValue> = serde_json::from_str(raw_json).expect("parse raw value");

            let dom_bytes = dtype
                .encode_json_data(&value, "t", expected_elems)
                .expect("dom encode");
            let stream_bytes = dtype
                .encode_json_raw_data(&raw, "t", expected_elems)
                .expect("stream encode");
            assert_eq!(
                stream_bytes,
                dom_bytes,
                "encoded bytes mismatch for {}",
                dtype.as_str()
            );

            let dom_decoded = dtype
                .decode_bytes_to_json(&dom_bytes, "t", expected_elems)
                .expect("dom decode");
            let dom_serialized = serde_json::to_vec(&dom_decoded).expect("serialize dom");

            let stream_data = StreamingTensorData::new(dtype, &stream_bytes, "t", expected_elems)
                .expect("stream data");
            let stream_serialized = serde_json::to_vec(&stream_data).expect("serialize stream");
            assert_eq!(
                stream_serialized,
                dom_serialized,
                "serialized JSON mismatch for {}",
                dtype.as_str()
            );
        }
    }

    #[test]
    fn test_streaming_encode_validation_nesting_bounds_and_non_finite() {
        // Depth 64 nested inside top-level array is allowed; depth 65 is rejected.
        let ok_nested = format!("{}1.0{}", "[".repeat(65), "]".repeat(65));
        let ok_raw: Box<RawValue> = serde_json::from_str(&ok_nested).expect("parse ok nested");
        let ok_bytes = KServeDataType::Fp32
            .encode_json_raw_data(&ok_raw, "deep", 1)
            .expect("depth 64 allowed");
        assert_eq!(ok_bytes, 1.0f32.to_le_bytes());

        let too_deep = format!("{}1.0{}", "[".repeat(66), "]".repeat(66));
        let too_deep_raw: Box<RawValue> =
            serde_json::from_str(&too_deep).expect("parse deep nested");
        let err = KServeDataType::Fp32
            .encode_json_raw_data(&too_deep_raw, "deep", 1)
            .expect_err("depth 65 rejected");
        assert!(err.to_string().contains("nesting depth exceeds limit"));

        // Non-array top-level data rejected.
        for bad_top in ["42", "true", "\"hi\"", "null", "{}"] {
            let raw: Box<RawValue> = serde_json::from_str(bad_top).expect("parse raw");
            let err = KServeDataType::Fp32
                .encode_json_raw_data(&raw, "x", 1)
                .expect_err("non-array rejected");
            assert!(err.to_string().contains("must be a JSON array"));
        }

        // Element count checks.
        let too_few: Box<RawValue> = serde_json::from_str("[1, 2]").expect("raw");
        assert!(
            KServeDataType::Int32
                .encode_json_raw_data(&too_few, "x", 3)
                .expect_err("too few")
                .to_string()
                .contains("element count mismatch")
        );
        let too_many: Box<RawValue> = serde_json::from_str("[1, 2, 3, 4]").expect("raw");
        assert!(
            KServeDataType::Int32
                .encode_json_raw_data(&too_many, "x", 3)
                .expect_err("too many")
                .to_string()
                .contains("too many elements")
        );

        // Integer & bool & float range checks.
        let bad_cases: &[(KServeDataType, &str)] = &[
            (KServeDataType::Bool, "[1]"),
            (KServeDataType::Int8, "[128]"),
            (KServeDataType::Int8, "[-129]"),
            (KServeDataType::Int64, "[18446744073709551615]"),
            (KServeDataType::Int32, "[1.5]"),
            (KServeDataType::Uint8, "[-1]"),
            (KServeDataType::Uint8, "[256]"),
            (KServeDataType::Uint64, "[-1]"),
            (KServeDataType::Uint32, "[1.5]"),
            (KServeDataType::Fp32, "[1e39]"),
            (KServeDataType::Fp16, "[100000.0]"),
            (KServeDataType::Bf16, "[1e39]"),
            (KServeDataType::Fp32, "[\"bad\"]"),
            (KServeDataType::Fp32, "[null]"),
        ];
        for &(dtype, raw_json) in bad_cases {
            let raw: Box<RawValue> = serde_json::from_str(raw_json).expect("raw");
            assert!(
                dtype.encode_json_raw_data(&raw, "x", 1).is_err(),
                "expected error for {} with {raw_json}",
                dtype.as_str()
            );
        }

        // Non-finite streaming output serialization rejected for FP16, BF16, FP32, FP64.
        let non_finite_cases: &[(KServeDataType, Vec<u8>)] = &[
            (KServeDataType::Fp16, 0x7e00u16.to_le_bytes().to_vec()),
            (KServeDataType::Fp16, 0x7c00u16.to_le_bytes().to_vec()),
            (KServeDataType::Bf16, 0x7fc0u16.to_le_bytes().to_vec()),
            (KServeDataType::Bf16, 0x7f80u16.to_le_bytes().to_vec()),
            (KServeDataType::Fp32, f32::NAN.to_le_bytes().to_vec()),
            (
                KServeDataType::Fp32,
                f32::NEG_INFINITY.to_le_bytes().to_vec(),
            ),
            (KServeDataType::Fp64, f64::NAN.to_le_bytes().to_vec()),
            (KServeDataType::Fp64, f64::INFINITY.to_le_bytes().to_vec()),
        ];
        for (dtype, bytes) in non_finite_cases {
            let data = StreamingTensorData::new(*dtype, bytes, "out", 1).expect("valid len");
            let err = serde_json::to_vec(&data).expect_err("non-finite must fail");
            assert!(
                err.to_string().contains("non-finite"),
                "unexpected error for {}: {err}",
                dtype.as_str()
            );
        }
    }

    #[test]
    fn test_resolve_requested_outputs_validates_unknown_and_duplicates() {
        let meta = ModelMetadataResponse {
            name: "multi".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![],
            outputs: vec![
                TensorMetadata {
                    name: "first".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1],
                },
                TensorMetadata {
                    name: "second".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1],
                },
            ],
        };

        assert_eq!(
            resolve_requested_outputs(None, &meta).expect("all"),
            vec![0, 1]
        );
        let reordered = vec![
            RequestOutput {
                name: "second".to_string(),
                parameters: None,
            },
            RequestOutput {
                name: "first".to_string(),
                parameters: None,
            },
        ];
        assert_eq!(
            resolve_requested_outputs(Some(&reordered), &meta).expect("reordered"),
            vec![1, 0]
        );

        let unknown = vec![RequestOutput {
            name: "missing".to_string(),
            parameters: None,
        }];
        assert!(
            resolve_requested_outputs(Some(&unknown), &meta)
                .expect_err("unknown")
                .to_string()
                .contains("unknown output tensor")
        );

        let duplicate = vec![
            RequestOutput {
                name: "first".to_string(),
                parameters: None,
            },
            RequestOutput {
                name: "first".to_string(),
                parameters: None,
            },
        ];
        assert!(
            resolve_requested_outputs(Some(&duplicate), &meta)
                .expect_err("duplicate")
                .to_string()
                .contains("duplicate output tensor")
        );
    }

    #[test]
    fn test_streaming_request_deserializes_both_canonical_and_deferred_key_orders() {
        let meta = sample_metadata();

        // Canonical key order ("name", "shape", "datatype", "data") takes single-pass fast path.
        let canonical = serde_json::to_vec(&InferenceRequest {
            id: Some("canon".to_string()),
            parameters: None,
            inputs: vec![
                RequestInput {
                    name: "b".to_string(),
                    shape: vec![2, 2],
                    datatype: "FP32".to_string(),
                    parameters: None,
                    data: Some(json!([[10.0, 20.0], [30.0, 40.0]])),
                },
                RequestInput {
                    name: "a".to_string(),
                    shape: vec![2, 2],
                    datatype: "FP32".to_string(),
                    parameters: None,
                    data: Some(json!([1, 2, 3, 4])),
                },
            ],
            outputs: Some(vec![RequestOutput {
                name: "out".to_string(),
                parameters: None,
            }]),
        })
        .expect("serialize canonical");
        let parsed: StreamingInferenceRequest<'_> =
            serde_json::from_slice(&canonical).expect("parse canonical");
        assert!(parsed.inputs[0].data.is_some());
        assert!(parsed.inputs[1].data.is_some());
        let (canon_bytes, canon_outputs) =
            validate_and_extract_streaming_inputs(parsed, &meta, None).expect("validate canonical");
        assert_eq!(
            canon_outputs,
            vec![SelectedOutputSpec {
                index: 0,
                binary: false,
            }]
        );

        // Out-of-order keys ("data" before "name"/"shape"/"datatype") take the same deferred path.
        let deferred = br#"{
            "inputs": [
                {"data": [1, 2, 3, 4], "datatype": "FP32", "shape": [2, 2], "name": "a"},
                {
                    "data": [[10.0, 20.0], [30.0, 40.0]],
                    "name": "b",
                    "shape": [2, 2],
                    "datatype": "FP32"
                }
            ]
        }"#;
        let parsed_def: StreamingInferenceRequest<'_> =
            serde_json::from_slice(deferred).expect("parse deferred");
        assert!(parsed_def.inputs[0].data.is_some());
        assert!(parsed_def.inputs[1].data.is_some());
        let (def_bytes, def_outputs) =
            validate_and_extract_streaming_inputs(parsed_def, &meta, None)
                .expect("validate deferred");
        assert_eq!(
            def_outputs,
            vec![SelectedOutputSpec {
                index: 0,
                binary: false,
            }]
        );
        assert_eq!(def_bytes, canon_bytes);
    }

    #[test]
    fn test_validate_and_extract_binary_and_mixed_inputs() {
        let meta = sample_metadata();

        // All-binary inputs supplied in reversed JSON order [b, a]:
        // trailing bytes must be sliced in request input order (b then a) and reordered to [a, b].
        let a_vals = [1.0f32, 2.0, 3.0, 4.0];
        let b_vals = [10.0f32, 20.0, 30.0, 40.0];
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut payload = Vec::new();
        payload.extend_from_slice(&b_bytes);
        payload.extend_from_slice(&a_bytes);

        let all_bin_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {
                    "name": "b",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                },
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                }
            ]
        }))
        .expect("parse all-binary request");
        let extracted = validate_and_extract_inputs(&all_bin_req, &meta, Some(&payload))
            .expect("extract all-binary inputs");
        assert_eq!(extracted, vec![a_bytes.clone(), b_bytes.clone()]);

        // Mixed JSON (a) + binary (b)
        let mixed_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "data": [1.0, 2.0, 3.0, 4.0]
                },
                {
                    "name": "b",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                }
            ]
        }))
        .expect("parse mixed request");
        let extracted_mixed = validate_and_extract_inputs(&mixed_req, &meta, Some(&b_bytes))
            .expect("extract mixed inputs");
        assert_eq!(extracted_mixed, vec![a_bytes, b_bytes]);

        // Zero-element binary tensor
        let zero_meta = ModelMetadataResponse {
            name: "empty_in".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![0],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![0],
            }],
        };
        let zero_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [{
                "name": "x",
                "shape": [0],
                "datatype": "FP32",
                "parameters": {"binary_data_size": 0}
            }]
        }))
        .expect("parse zero-size binary request");
        let extracted_zero =
            validate_and_extract_inputs(&zero_req, &zero_meta, Some(&[])).expect("zero binary");
        assert_eq!(extracted_zero, vec![Vec::<u8>::new()]);

        // ResponseOutput omits `data` when None and keeps `parameters.binary_data_size`
        let mut params = Map::new();
        params.insert("binary_data_size".to_string(), Value::from(16usize));
        let bin_out = ResponseOutput {
            name: "out".to_string(),
            shape: vec![2, 2],
            datatype: KSERVE_DATATYPE_FP32.to_string(),
            parameters: Some(params),
            data: None,
        };
        let encoded = serde_json::to_value(&bin_out).expect("serialize binary response output");
        assert!(encoded.get("data").is_none());
        assert_eq!(encoded["parameters"]["binary_data_size"], 16);
    }

    #[test]
    fn test_validate_binary_inputs_rejects_framing_and_size_errors() {
        let meta = sample_metadata();
        let zeros16 = vec![0u8; 16];
        let zeros32 = vec![0u8; 32];

        // Ambiguous: both `data` and `parameters.binary_data_size`
        let both_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "data": [1.0, 2.0, 3.0, 4.0],
                    "parameters": {"binary_data_size": 16}
                },
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_inputs(&both_req, &meta, Some(&zeros16))
            .expect_err("both data and binary_data_size");
        assert!(err.to_string().contains("cannot specify both"));

        // Neither `data` nor `parameters.binary_data_size`
        let neither_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32"},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_inputs(&neither_req, &meta, None)
            .expect_err("neither data nor binary_data_size");
        assert!(err.to_string().contains("must provide either"));

        // `binary_data_size` without `Inference-Header-Content-Length` (`binary_payload: None`)
        let no_hdr_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 16}
                },
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_inputs(&no_hdr_req, &meta, None)
            .expect_err("missing Inference-Header-Content-Length");
        assert!(
            err.to_string()
                .contains("without `Inference-Header-Content-Length`")
        );

        // Trailing binary bytes with no binary inputs declared
        let json_only_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_inputs(&json_only_req, &meta, Some(&[1, 2, 3, 4]))
            .expect_err("unexpected trailing bytes");
        assert!(err.to_string().contains("unconsumed"));

        // Leftover bytes after binary inputs
        let err = validate_and_extract_inputs(&no_hdr_req, &meta, Some(&zeros32))
            .expect_err("leftover binary bytes");
        assert!(err.to_string().contains("unconsumed"));

        // Truncated binary payload
        let err = validate_and_extract_inputs(&no_hdr_req, &meta, Some(&[0u8; 12]))
            .expect_err("truncated binary bytes");
        assert!(err.to_string().contains("truncated binary payload"));

        // Wrong binary_data_size vs shape * dtype byte width
        let wrong_size_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {
                    "name": "a",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": 8}
                },
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
            ]
        }))
        .expect("parse");
        let err = validate_and_extract_inputs(&wrong_size_req, &meta, Some(&[0u8; 8]))
            .expect_err("binary_data_size mismatch");
        assert!(err.to_string().contains("binary_data_size mismatch"));

        // Malformed binary_data_size type (negative or string)
        for bad_val in [json!(-4), json!("16"), json!(true)] {
            let bad_param_req: InferenceRequest = serde_json::from_value(json!({
                "inputs": [
                    {
                        "name": "a",
                        "shape": [2, 2],
                        "datatype": "FP32",
                        "parameters": {"binary_data_size": bad_val}
                    },
                    {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
                ]
            }))
            .expect("parse");
            let err = validate_and_extract_inputs(&bad_param_req, &meta, Some(&zeros16))
                .expect_err("malformed binary_data_size");
            assert!(
                err.to_string()
                    .contains("invalid `parameters.binary_data_size`")
            );
        }

        // Bool parameter helper
        let mut params = Map::new();
        params.insert("binary_data_output".to_string(), Value::Bool(true));
        assert_eq!(
            parse_bool_parameter(Some(&params), "binary_data_output", "req").expect("bool"),
            Some(true)
        );
        params.insert("binary_data_output".to_string(), json!("yes"));
        assert!(parse_bool_parameter(Some(&params), "binary_data_output", "req").is_err());
    }

    #[test]
    fn test_streaming_input_rejects_huge_shape_without_oom_and_accepts_escaped_keys() {
        // Malicious tiny payload claiming a giant shape must fail cleanly without OOM through
        // `validate_and_extract_streaming_inputs`.
        let giant_meta = ModelMetadataResponse {
            name: "giant".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "FP64".to_string(),
                shape: vec![1_000_000_000],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP64".to_string(),
                shape: vec![1],
            }],
        };
        let oom_req =
            r#"{"inputs":[{"name":"x","shape":[1000000000],"datatype":"FP64","data":[1.0]}]}"#;
        let parsed_oom: StreamingInferenceRequest<'_> =
            serde_json::from_str(oom_req).expect("valid JSON defers data to RawValue");
        assert!(parsed_oom.inputs[0].data.is_some());
        let err = validate_and_extract_streaming_inputs(parsed_oom, &giant_meta, None)
            .expect_err("giant shape with 1 element must fail");
        assert!(err.to_string().contains("element count mismatch"));

        // RFC 8259 Unicode-escaped keys must deserialize and decode identically to plain keys.
        let small_meta = ModelMetadataResponse {
            name: "small".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![2],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![2],
            }],
        };
        let escaped_req = concat!(
            r#"{"inputs":[{"\u006eame":"x","shape":[2],"datatype":"FP32","#,
            r#""\u0064ata":[1.5,2.5]}]}"#,
        );
        let parsed: StreamingInferenceRequest<'_> =
            serde_json::from_str(escaped_req).expect("escaped keys should deserialize");
        assert_eq!(parsed.inputs[0].name, "x");
        assert_eq!(parsed.inputs[0].shape, vec![2]);
        assert!(parsed.inputs[0].data.is_some());
        let (bytes, _) = validate_and_extract_streaming_inputs(parsed, &small_meta, None)
            .expect("escaped keys should validate and decode");
        assert_eq!(bytes[0].len(), 8);

        // binary_data input (no `data` field) coexists cleanly with streaming JSON.
        let binary_payload = concat!(
            r#"{"name":"x","shape":[2],"datatype":"FP32","#,
            r#""parameters":{"binary_data_size":8}}"#
        );
        let parsed_bin: StreamingRequestInput<'_> =
            serde_json::from_str(binary_payload).expect("binary_data input should deserialize");
        assert_eq!(parsed_bin.name, "x");
        assert!(parsed_bin.data.is_none());
    }

    #[test]
    fn test_kserve_f16_rounding_subnormals_and_finite_overflow() {
        let one_plus_half_ulp = 1.0_f64 + 2.0_f64.powi(-11);
        let one_plus_three_half_ulps = 1.0_f64 + 3.0 * 2.0_f64.powi(-11);
        let min_subnormal = 2.0_f64.powi(-24);
        let half_min_subnormal = 0.5 * min_subnormal;
        let one_half_min_subnormal = 1.5 * min_subnormal;
        let max_subnormal = f64::from(f16_bits_to_f32(0x03ff));

        let finite_samples = [
            one_plus_half_ulp,
            one_plus_three_half_ulps,
            half_min_subnormal,
            min_subnormal,
            one_half_min_subnormal,
            max_subnormal,
            65504.0_f64,
            65519.0_f64,
        ];
        let expected_bits: Vec<u16> = finite_samples
            .iter()
            .map(|&v| f32_to_f16_bits(v as f32))
            .collect();
        assert_eq!(expected_bits[0], 0x3c00); // 1.0 + 2^-11 -> ties to even (1.0)
        assert_eq!(expected_bits[1], 0x3c02); // 1.0 + 3*2^-11 -> ties to even (1.0 + 2^-9)
        assert_eq!(expected_bits[2], 0x0000); // 0.5 * 2^-24 -> ties to even (0.0)
        assert_eq!(expected_bits[3], 0x0001); // 2^-24 -> smallest subnormal
        assert_eq!(expected_bits[4], 0x0002); // 1.5 * 2^-24 -> ties to even (2 * 2^-24)
        assert_eq!(expected_bits[5], 0x03ff); // max subnormal
        assert_eq!(expected_bits[6], 0x7bff); // max finite f16
        assert_eq!(expected_bits[7], 0x7bff); // 65519.0 rounds down to 65504.0

        let expected_bytes: Vec<u8> = expected_bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();

        // Eager JSON encoding matches castforge_ir::f32_to_f16_bits.
        let eager_bytes = KServeDataType::Fp16
            .encode_json_data(&json!(finite_samples), "h", finite_samples.len())
            .expect("finite f16 samples must encode");
        assert_eq!(eager_bytes, expected_bytes);

        // Post-parse streaming validation matches eager encoding.
        let data_json = serde_json::to_string(&finite_samples).expect("serialize samples");
        let stream_meta = ModelMetadataResponse {
            name: "f16_model".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "h".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![finite_samples.len() as i64],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![finite_samples.len() as i64],
            }],
        };
        let stream_req = format!(
            r#"{{"inputs":[{{"name":"h","shape":[{}],"datatype":"FP16","data":{data_json}}}]}}"#,
            finite_samples.len()
        );
        let parsed: StreamingInferenceRequest<'_> =
            serde_json::from_str(&stream_req).expect("streaming f16 must deserialize");
        let (stream_inputs, _) = validate_and_extract_streaming_inputs(parsed, &stream_meta, None)
            .expect("streaming f16 must validate");
        assert_eq!(stream_inputs, vec![expected_bytes]);

        // Decoding bytes back to JSON matches castforge_ir::f16_bits_to_f32.
        let decoded = KServeDataType::Fp16
            .decode_bytes_to_json(&eager_bytes, "h", finite_samples.len())
            .expect("decode f16");
        let expected_json: Vec<Value> = expected_bits
            .iter()
            .map(|&bits| json!(f16_bits_to_f32(bits)))
            .collect();
        assert_eq!(decoded, expected_json);

        // Values that round to +/-inf under round-to-nearest-even must be rejected.
        let ovf_meta = ModelMetadataResponse {
            name: "f16_ovf".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "h_ovf".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![1],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![1],
            }],
        };
        for overflow_val in [65520.0_f64, -65520.0_f64, 65536.0_f64] {
            let err = KServeDataType::Fp16
                .encode_json_data(&json!([overflow_val]), "h_ovf", 1)
                .expect_err("value rounding to inf must fail eager encoding");
            assert!(
                err.to_string().contains("overflows finite `FP16` range"),
                "unexpected error for {overflow_val}: {err}"
            );

            let stream_ovf = format!(
                concat!(
                    r#"{{"inputs":[{{"name":"h_ovf","shape":[1],"datatype":"FP16","#,
                    r#""data":[{}]}}]}}"#
                ),
                overflow_val
            );
            let parsed_ovf: StreamingInferenceRequest<'_> =
                serde_json::from_str(&stream_ovf).expect("streaming overflow JSON parses");
            let stream_err = validate_and_extract_streaming_inputs(parsed_ovf, &ovf_meta, None)
                .expect_err("value rounding to inf must fail streaming validation");
            assert!(
                stream_err
                    .to_string()
                    .contains("overflows finite `FP16` range"),
                "unexpected streaming error for {overflow_val}: {stream_err}"
            );
        }
    }

    #[test]
    fn test_public_validators_reject_duplicate_output_names() {
        let meta = sample_metadata();
        let dup_out_req: InferenceRequest = serde_json::from_value(json!({
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ],
            "outputs": [{"name": "out"}, {"name": "out"}]
        }))
        .expect("parse duplicate-output request");

        let err_raw = validate_and_extract_inputs(&dup_out_req, &meta, None)
            .expect_err("validate_and_extract_inputs must reject duplicate outputs");
        assert!(
            matches!(
                &err_raw,
                ServingError::InvalidArgument(msg) if msg.contains("duplicate output tensor")
            ),
            "unexpected error from validate_and_extract_inputs: {err_raw:?}"
        );

        let err_f32 = validate_and_extract_f32_inputs(&dup_out_req, &meta)
            .expect_err("validate_and_extract_f32_inputs must reject duplicate outputs");
        assert!(
            matches!(
                &err_f32,
                ServingError::InvalidArgument(msg) if msg.contains("duplicate output tensor")
            ),
            "unexpected error from validate_and_extract_f32_inputs: {err_f32:?}"
        );
    }

    #[test]
    fn test_streaming_validation_errors_are_identical_across_json_key_orders() {
        let meta = ModelMetadataResponse {
            name: "typed_model".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "INT8".to_string(),
                shape: vec![2],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "INT8".to_string(),
                shape: vec![2],
            }],
        };
        let fp16_meta = ModelMetadataResponse {
            name: "fp16_model".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![2],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP16".to_string(),
                shape: vec![2],
            }],
        };

        let assert_same_error = |model: &ModelMetadataResponse,
                                 canonical: &str,
                                 reordered: &str,
                                 expected_substr: &str| {
            let parsed_a: StreamingInferenceRequest<'_> =
                serde_json::from_str(canonical).expect("canonical JSON should parse");
            let parsed_b: StreamingInferenceRequest<'_> =
                serde_json::from_str(reordered).expect("reordered JSON should parse");
            let err_a = validate_and_extract_streaming_inputs(parsed_a, model, None)
                .expect_err("canonical should fail");
            let err_b = validate_and_extract_streaming_inputs(parsed_b, model, None)
                .expect_err("reordered should fail");
            assert_eq!(err_a.message(), err_b.message());
            assert!(
                err_a.message().contains(expected_substr),
                "expected `{expected_substr}` in `{}`",
                err_a.message()
            );
        };

        // 1. Shape mismatch takes precedence over data element count mismatch in all key orders.
        assert_same_error(
            &meta,
            r#"{"inputs":[{"name":"x","shape":[1],"datatype":"INT8","data":[1,2]}]}"#,
            r#"{"inputs":[{"data":[1,2],"datatype":"INT8","shape":[1],"name":"x"}]}"#,
            "shape mismatch for input `x`",
        );

        // 2. Mixed JSON `data` and `parameters.binary_data_size` with `parameters` before/after.
        assert_same_error(
            &meta,
            concat!(
                r#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT8","#,
                r#""data":[1,2],"parameters":{"binary_data_size":2}}]}"#,
            ),
            concat!(
                r#"{"inputs":[{"parameters":{"binary_data_size":2},"data":[1,2],"#,
                r#""datatype":"INT8","shape":[2],"name":"x"}]}"#,
            ),
            "cannot specify both JSON `data` and `parameters.binary_data_size`",
        );

        // 3. Out-of-range integer.
        assert_same_error(
            &meta,
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT8","data":[1,200]}]}"#,
            r#"{"inputs":[{"data":[1,200],"name":"x","datatype":"INT8","shape":[2]}]}"#,
            "value `200` out of range for `INT8` input `x`",
        );

        // 4. Overflowing / non-finite float.
        assert_same_error(
            &fp16_meta,
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"FP16","data":[1.0,70000.0]}]}"#,
            r#"{"inputs":[{"data":[1.0,70000.0],"datatype":"FP16","shape":[2],"name":"x"}]}"#,
            "overflows finite `FP16` range",
        );

        // 5. Wrong scalar type.
        assert_same_error(
            &meta,
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT8","data":[1,"bad"]}]}"#,
            r#"{"inputs":[{"data":[1,"bad"],"shape":[2],"name":"x","datatype":"INT8"}]}"#,
            "must contain only integers for `INT8`",
        );

        // 6. Element count mismatch.
        assert_same_error(
            &meta,
            r#"{"inputs":[{"name":"x","shape":[2],"datatype":"INT8","data":[1]}]}"#,
            r#"{"inputs":[{"data":[1],"datatype":"INT8","name":"x","shape":[2]}]}"#,
            "element count mismatch for input `x`",
        );
    }

    #[test]
    fn test_dynamic_batch_tensor_metadata_helpers_and_validation() {
        let dyn_spec = TensorMetadata {
            name: "x".to_string(),
            datatype: "FP32".to_string(),
            shape: vec![-1, 3],
        };
        assert!(dyn_spec.num_elements().is_err());
        assert_eq!(dyn_spec.per_sample_num_elements().expect("per sample"), 3);
        assert_eq!(dyn_spec.num_elements_for_batch(4).expect("batch elems"), 12);
        assert_eq!(
            dyn_spec.shape_for_batch(4).expect("batch shape"),
            vec![4, 3]
        );
        assert!(dyn_spec.num_elements_for_batch(0).is_err());
        assert!(dyn_spec.shape_for_batch(0).is_err());

        let rank0 = TensorMetadata {
            name: "scalar".to_string(),
            datatype: "FP32".to_string(),
            shape: vec![],
        };
        assert!(rank0.per_sample_num_elements().is_err());
        assert!(rank0.validate_dynamic_batch_spec(8).is_err());

        for rank1_shape in [vec![1], vec![-1]] {
            let rank1 = TensorMetadata {
                name: "flag".to_string(),
                datatype: "FP32".to_string(),
                shape: rank1_shape,
            };
            let err = rank1
                .validate_dynamic_batch_spec(8)
                .expect_err("rank-1 tensor must be rejected for dynamic batching");
            assert!(
                err.message().contains("rank >= 2"),
                "unexpected rank-1 error message: {}",
                err.message()
            );
        }
        assert!(dyn_spec.validate_dynamic_batch_spec(8).is_ok());

        let neg_trailing = TensorMetadata {
            name: "bad_tail".to_string(),
            datatype: "FP32".to_string(),
            shape: vec![-1, -1],
        };
        assert!(neg_trailing.per_sample_num_elements().is_err());

        let meta = ModelMetadataResponse {
            name: "dyn_add".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![
                TensorMetadata {
                    name: "a".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![-1, 2],
                },
                TensorMetadata {
                    name: "b".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1, 2],
                },
            ],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![-1, 2],
            }],
        };

        let ok_json = r#"{
            "inputs": [
                {"name": "a", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [5, 6, 7, 8]}
            ]
        }"#;
        let parsed: StreamingInferenceRequest<'_> =
            serde_json::from_str(ok_json).expect("parse ok json");
        let (inputs, _, batch_size) =
            validate_and_extract_streaming_inputs_with_batching(parsed, &meta, None, Some(4))
                .expect("dynamic batch 2 should succeed");
        assert_eq!(batch_size, 2);
        assert_eq!(inputs[0].len(), 16);
        assert_eq!(inputs[1].len(), 16);

        // Batch > max_batch_size -> error.
        let too_large = r#"{
            "inputs": [
                {"name": "a", "shape": [5, 2], "datatype": "FP32", "data": [0,0,0,0,0,0,0,0,0,0]},
                {"name": "b", "shape": [5, 2], "datatype": "FP32", "data": [0,0,0,0,0,0,0,0,0,0]}
            ]
        }"#;
        let parsed_large: StreamingInferenceRequest<'_> =
            serde_json::from_str(too_large).expect("parse too large");
        let err =
            validate_and_extract_streaming_inputs_with_batching(parsed_large, &meta, None, Some(4))
                .expect_err("batch > max must fail");
        assert!(err.message().contains("exceeds max_batch_size"));

        // Batch == 0 -> error.
        let zero_batch = r#"{
            "inputs": [
                {"name": "a", "shape": [0, 2], "datatype": "FP32", "data": []},
                {"name": "b", "shape": [0, 2], "datatype": "FP32", "data": []}
            ]
        }"#;
        let parsed_zero: StreamingInferenceRequest<'_> =
            serde_json::from_str(zero_batch).expect("parse zero batch");
        assert!(
            validate_and_extract_streaming_inputs_with_batching(parsed_zero, &meta, None, Some(4))
                .is_err()
        );

        // Mismatched trailing dim -> error.
        let bad_trailing = r#"{
            "inputs": [
                {"name": "a", "shape": [1, 3], "datatype": "FP32", "data": [1, 2, 3]},
                {"name": "b", "shape": [1, 2], "datatype": "FP32", "data": [1, 2]}
            ]
        }"#;
        let parsed_tail: StreamingInferenceRequest<'_> =
            serde_json::from_str(bad_trailing).expect("parse bad trailing");
        assert!(
            validate_and_extract_streaming_inputs_with_batching(parsed_tail, &meta, None, Some(4))
                .is_err()
        );

        // Inconsistent batch size across inputs -> error.
        let mismatched_batch = r#"{
            "inputs": [
                {"name": "a", "shape": [1, 2], "datatype": "FP32", "data": [1, 2]},
                {"name": "b", "shape": [2, 2], "datatype": "FP32", "data": [1, 2, 3, 4]}
            ]
        }"#;
        let parsed_mismatch: StreamingInferenceRequest<'_> =
            serde_json::from_str(mismatched_batch).expect("parse mismatched batch");
        let err = validate_and_extract_streaming_inputs_with_batching(
            parsed_mismatch,
            &meta,
            None,
            Some(4),
        )
        .expect_err("inconsistent batch across inputs must fail");
        assert!(err.message().contains("inconsistent batch size"));
    }

    #[test]
    fn test_kserve_data_type_as_triton_type_and_model_config_roundtrip() {
        assert_eq!(KSERVE_EXT_MODEL_CONFIGURATION, "model_configuration");

        let cases = [
            (KServeDataType::Bool, "TYPE_BOOL"),
            (KServeDataType::Int8, "TYPE_INT8"),
            (KServeDataType::Int16, "TYPE_INT16"),
            (KServeDataType::Int32, "TYPE_INT32"),
            (KServeDataType::Int64, "TYPE_INT64"),
            (KServeDataType::Uint8, "TYPE_UINT8"),
            (KServeDataType::Uint16, "TYPE_UINT16"),
            (KServeDataType::Uint32, "TYPE_UINT32"),
            (KServeDataType::Uint64, "TYPE_UINT64"),
            (KServeDataType::Fp16, "TYPE_FP16"),
            (KServeDataType::Bf16, "TYPE_BF16"),
            (KServeDataType::Fp32, "TYPE_FP32"),
            (KServeDataType::Fp64, "TYPE_FP64"),
        ];
        for (dtype, expected) in cases {
            assert_eq!(dtype.as_triton_type(), expected);
        }

        let meta = ModelMetadataResponse {
            name: "add_vec".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![
                TensorMetadata {
                    name: "a".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![-1, 4],
                },
                TensorMetadata {
                    name: "flag".to_string(),
                    datatype: "BOOL".to_string(),
                    shape: vec![-1],
                },
            ],
            outputs: vec![TensorMetadata {
                name: "out".to_string(),
                datatype: "INT64".to_string(),
                shape: vec![-1, 4],
            }],
        };

        // Without dynamic batching: max_batch_size=0, full shapes kept, dynamic_batching omitted.
        let unbatched = ModelConfigResponse::from_metadata(&meta, 0, None);
        let unbatched_json = serde_json::to_value(&unbatched).expect("serialize unbatched config");
        assert_eq!(
            unbatched_json,
            json!({
                "name": "add_vec",
                "platform": "castforge",
                "max_batch_size": 0,
                "input": [
                    { "name": "a", "data_type": "TYPE_FP32", "dims": [-1, 4] },
                    { "name": "flag", "data_type": "TYPE_BOOL", "dims": [-1] }
                ],
                "output": [
                    { "name": "out", "data_type": "TYPE_INT64", "dims": [-1, 4] }
                ]
            })
        );
        assert!(unbatched_json.get("dynamic_batching").is_none());
        let decoded_unbatched: ModelConfigResponse =
            serde_json::from_value(unbatched_json).expect("deserialize unbatched config");
        assert_eq!(decoded_unbatched, unbatched);

        // With dynamic batching: max_batch_size>0 strips leading batch dim and includes policy.
        let batched = ModelConfigResponse::from_metadata(
            &meta,
            8,
            Some(ModelConfigDynamicBatching {
                preferred_batch_size: vec![2, 4, 8],
                max_queue_delay_microseconds: 5000,
            }),
        );
        let batched_json = serde_json::to_value(&batched).expect("serialize batched config");
        assert_eq!(
            batched_json,
            json!({
                "name": "add_vec",
                "platform": "castforge",
                "max_batch_size": 8,
                "input": [
                    { "name": "a", "data_type": "TYPE_FP32", "dims": [4] },
                    { "name": "flag", "data_type": "TYPE_BOOL", "dims": [1] }
                ],
                "output": [
                    { "name": "out", "data_type": "TYPE_INT64", "dims": [4] }
                ],
                "dynamic_batching": {
                    "preferred_batch_size": [2, 4, 8],
                    "max_queue_delay_microseconds": 5000
                }
            })
        );
        let decoded_batched: ModelConfigResponse =
            serde_json::from_value(batched_json).expect("deserialize batched config");
        assert_eq!(decoded_batched, batched);

        // Stripping batch dim must never emit empty `dims: []` for rank-1 or rank-0 tensors.
        let rank1_one = ModelConfigTensor::from_metadata(
            &TensorMetadata {
                name: "scalar_batched".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1],
            },
            true,
        );
        assert_eq!(rank1_one.dims, vec![1]);

        let rank0_batched = ModelConfigTensor::from_metadata(
            &TensorMetadata {
                name: "empty_shape".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![],
            },
            true,
        );
        assert_eq!(rank0_batched.dims, vec![1]);

        // Non-batched tensors preserve their full original shapes.
        let rank1_unbatched = ModelConfigTensor::from_metadata(
            &TensorMetadata {
                name: "vec1".to_string(),
                datatype: "FP32".to_string(),
                shape: vec![1],
            },
            false,
        );
        assert_eq!(rank1_unbatched.dims, vec![1]);

        // Custom/unrecognized datatype fallback avoids panicking or duplicating TYPE_ prefix.
        let custom = ModelConfigTensor::from_metadata(
            &TensorMetadata {
                name: "raw".to_string(),
                datatype: "BYTES".to_string(),
                shape: vec![2],
            },
            false,
        );
        assert_eq!(custom.data_type, "TYPE_BYTES");
        let prefixed = ModelConfigTensor::from_metadata(
            &TensorMetadata {
                name: "raw".to_string(),
                datatype: "TYPE_STRING".to_string(),
                shape: vec![2],
            },
            false,
        );
        assert_eq!(prefixed.data_type, "TYPE_STRING");
    }
}
