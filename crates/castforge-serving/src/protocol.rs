//! Pure-Rust KServe Open Inference Protocol v2 REST request, response, metadata, and error types.

use crate::{ServingError, ServingResult};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;

/// Canonical KServe v2 datatype tag for 32-bit IEEE floating-point tensors.
pub const KSERVE_DATATYPE_FP32: &str = "FP32";

/// Platform identifier advertised in KServe v2 model metadata responses.
pub const CASTFORGE_PLATFORM: &str = "castforge";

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
    /// Declared KServe v2 datatype (must be `"FP32"`).
    pub datatype: String,
    /// Optional KServe v2 per-input parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Tensor elements encoded as a flat or nested JSON number array.
    pub data: Value,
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
    /// Output KServe v2 datatype (`"FP32"`).
    pub datatype: String,
    /// Optional output-level KServe v2 parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Flat row-major `f32` output values.
    pub data: Vec<f32>,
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
        let mut flat = Vec::with_capacity(expected_elems);
        flatten_f32_data(&req_input.data, &req_input.name, expected_elems, &mut flat)?;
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
}
