//! Pure-Rust KServe Open Inference Protocol v2 REST request, response, metadata, and error types.

use crate::{ServingError, ServingResult};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;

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
        let mut out = Vec::with_capacity(expected_elems.saturating_mul(self.byte_size()));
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

fn parse_binary_data_size(req_input: &RequestInput) -> ServingResult<Option<usize>> {
    let Some(params) = &req_input.parameters else {
        return Ok(None);
    };
    let Some(raw) = params.get("binary_data_size") else {
        return Ok(None);
    };
    let Some(size_u64) = raw.as_u64() else {
        return Err(ServingError::invalid_arg(format!(
            "invalid `parameters.binary_data_size` for input `{}`: expected non-negative integer",
            req_input.name
        )));
    };
    let size = usize::try_from(size_u64).map_err(|_| {
        ServingError::invalid_arg(format!(
            "`parameters.binary_data_size` ({size_u64}) overflows usize for input `{}`",
            req_input.name
        ))
    })?;
    Ok(Some(size))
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
    if let Some(requested_outputs) = &request.outputs {
        for out in requested_outputs {
            if !metadata.outputs.iter().any(|spec| spec.name == out.name) {
                return Err(ServingError::invalid_arg(format!(
                    "unknown output tensor `{}` for model `{}`",
                    out.name, metadata.name
                )));
            }
        }
    }

    let expected_count = metadata.inputs.len();
    if request.inputs.len() != expected_count {
        return Err(ServingError::invalid_arg(format!(
            "expected {expected_count} input tensor(s) for model `{}`, got {}",
            metadata.name,
            request.inputs.len()
        )));
    }

    let mut ordered: Vec<Option<Vec<u8>>> = vec![None; expected_count];
    let mut seen_names = HashSet::with_capacity(expected_count);
    let mut binary_offset = 0usize;

    for req_input in &request.inputs {
        if !seen_names.insert(req_input.name.as_str()) {
            return Err(ServingError::invalid_arg(format!(
                "duplicate input tensor `{}` in request",
                req_input.name
            )));
        }
        let Some(pos) = metadata
            .inputs
            .iter()
            .position(|spec| spec.name == req_input.name)
        else {
            return Err(ServingError::invalid_arg(format!(
                "unknown input tensor `{}` for model `{}`",
                req_input.name, metadata.name
            )));
        };

        let spec = &metadata.inputs[pos];
        if req_input.datatype != spec.datatype {
            return Err(ServingError::invalid_arg(format!(
                "unsupported datatype `{}` for input `{}`: expected `{}`",
                req_input.datatype, req_input.name, spec.datatype
            )));
        }
        let dtype = KServeDataType::parse(&spec.datatype)?;
        if req_input.shape != spec.shape {
            return Err(ServingError::invalid_arg(format!(
                "shape mismatch for input `{}`: expected {:?}, got {:?}",
                req_input.name, spec.shape, req_input.shape
            )));
        }

        let expected_elems = spec.num_elements()?;
        let binary_size = parse_binary_data_size(req_input)?;
        let bytes = match (&req_input.data, binary_size) {
            (Some(_), Some(_)) => {
                return Err(ServingError::invalid_arg(format!(
                    "input `{}` cannot specify both JSON `data` and `parameters.binary_data_size`",
                    req_input.name
                )));
            }
            (None, None) => {
                return Err(ServingError::invalid_arg(format!(
                    "input `{}` must provide either JSON `data` or `parameters.binary_data_size`",
                    req_input.name
                )));
            }
            (Some(json_data), None) => {
                dtype.encode_json_data(json_data, &req_input.name, expected_elems)?
            }
            (None, Some(declared_size)) => {
                let Some(payload) = binary_payload else {
                    return Err(ServingError::invalid_arg(format!(
                        "input `{}` sets `parameters.binary_data_size` without \
                         `Inference-Header-Content-Length` header",
                        req_input.name
                    )));
                };
                let expected_bytes =
                    expected_elems
                        .checked_mul(dtype.byte_size())
                        .ok_or_else(|| {
                            ServingError::invalid_arg(format!(
                                "input `{}` byte length overflow for {expected_elems} element(s)",
                                req_input.name
                            ))
                        })?;
                if declared_size != expected_bytes {
                    return Err(ServingError::invalid_arg(format!(
                        "binary_data_size mismatch for input `{}`: expected {expected_bytes} \
                         byte(s), got {declared_size}",
                        req_input.name
                    )));
                }
                let end = binary_offset.checked_add(declared_size).ok_or_else(|| {
                    ServingError::invalid_arg(format!(
                        "binary payload offset overflow for input `{}`",
                        req_input.name
                    ))
                })?;
                if end > payload.len() {
                    return Err(ServingError::invalid_arg(format!(
                        "truncated binary payload for input `{}`: expected {declared_size} \
                         byte(s), only {} remaining",
                        req_input.name,
                        payload.len().saturating_sub(binary_offset)
                    )));
                }
                let slice = payload[binary_offset..end].to_vec();
                binary_offset = end;
                slice
            }
        };
        ordered[pos] = Some(bytes);
    }

    if let Some(payload) = binary_payload
        && binary_offset != payload.len()
    {
        return Err(ServingError::invalid_arg(format!(
            "trailing binary payload has {} unconsumed byte(s)",
            payload.len() - binary_offset
        )));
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
    Ok(result)
}

/// Validates a KServe v2 [`InferenceRequest`] against `metadata` and extracts ordered `f32`
/// input buffers matching `metadata.inputs`.
pub fn validate_and_extract_f32_inputs(
    request: &InferenceRequest,
    metadata: &ModelMetadataResponse,
) -> ServingResult<Vec<Vec<f32>>> {
    if let Some(requested_outputs) = &request.outputs {
        for out in requested_outputs {
            if !metadata.outputs.iter().any(|spec| spec.name == out.name) {
                return Err(ServingError::invalid_arg(format!(
                    "unknown output tensor `{}` for model `{}`",
                    out.name, metadata.name
                )));
            }
        }
    }

    let expected_count = metadata.inputs.len();
    if request.inputs.len() != expected_count {
        return Err(ServingError::invalid_arg(format!(
            "expected {expected_count} input tensor(s) for model `{}`, got {}",
            metadata.name,
            request.inputs.len()
        )));
    }

    let mut ordered: Vec<Option<Vec<f32>>> = vec![None; expected_count];
    let mut seen_names = HashSet::with_capacity(expected_count);

    for req_input in &request.inputs {
        if !seen_names.insert(req_input.name.as_str()) {
            return Err(ServingError::invalid_arg(format!(
                "duplicate input tensor `{}` in request",
                req_input.name
            )));
        }
        let Some(pos) = metadata
            .inputs
            .iter()
            .position(|spec| spec.name == req_input.name)
        else {
            return Err(ServingError::invalid_arg(format!(
                "unknown input tensor `{}` for model `{}`",
                req_input.name, metadata.name
            )));
        };

        let spec = &metadata.inputs[pos];
        if req_input.datatype != KSERVE_DATATYPE_FP32 {
            return Err(ServingError::invalid_arg(format!(
                "unsupported datatype `{}` for input `{}`: expected `{KSERVE_DATATYPE_FP32}`",
                req_input.datatype, req_input.name
            )));
        }
        if req_input.shape != spec.shape {
            return Err(ServingError::invalid_arg(format!(
                "shape mismatch for input `{}`: expected {:?}, got {:?}",
                req_input.name, spec.shape, req_input.shape
            )));
        }

        let expected_elems = spec.num_elements()?;
        if parse_binary_data_size(req_input)?.is_some() {
            return Err(ServingError::invalid_arg(format!(
                "input `{}` specifies `parameters.binary_data_size`, which is not supported by \
                 JSON-only f32 extraction",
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
        ordered[pos] = Some(flat);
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
    Ok(result)
}

const MAX_DATA_NESTING_DEPTH: usize = 64;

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

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f_exp = ((e + 127) as u32) << 23;
            let f_mant = (m & 0x03ff) << 13;
            sign | f_exp | f_mant
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        let nan_mant = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan_mant;
    }
    let new_exp = exp - 112;
    if new_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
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
}
