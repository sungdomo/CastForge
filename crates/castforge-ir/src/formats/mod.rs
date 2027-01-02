//! Model format importers and exporters (`GGUF` v2/v3 binary, `ONNX` JSON graphs,
//! `SafeTensors`, and HuggingFace `config.json` Transformer definitions) for CastForge's
//! Dual-Plane StableHLO IR (`Module` + `TensorStore`).

pub mod detect;
pub mod gguf;
pub mod gguf_imatrix;
pub(crate) mod gguf_quants;
pub mod hf_config;
pub mod onnx;
pub(crate) mod onnx_binary;
pub(crate) mod onnx_proto;
pub mod safetensors;

pub use detect::{detect_export_format, detect_import_format};

pub use gguf::{
    GgmlType, GgufExportOptions, GgufExportPreset, GgufExportReport, GgufExportTranslator,
    GgufFallbackReason, GgufFallbackTensor, GgufImportTranslator, GgufMetadataValue,
    GgufOutputTensorDisposition, GgufTensorTypeOverride, GgufValueType,
    MAX_GGUF_TENSOR_TYPE_OVERRIDES, SUPPORTED_GGUF_EXPORT_PRESETS, SUPPORTED_GGUF_EXPORT_TYPES,
    decode_ggml_blocks, encode_ggml_blocks, encode_ggml_blocks_with_imatrix, export_gguf_bytes,
    export_gguf_bytes_with_options, export_gguf_bytes_with_report, export_gguf_bytes_with_target,
    export_gguf_file, export_gguf_file_with_options, export_gguf_file_with_report,
    export_gguf_file_with_target, export_gguf_writer, import_gguf_bytes, import_gguf_file,
};
pub use gguf_imatrix::{
    GgufImatrixFallback, GgufImatrixFallbackReason, ImportanceMatrix, load_imatrix_bytes,
    load_imatrix_file,
};
pub use hf_config::{
    HfConfigImportTranslator, HfModelConfig, import_hf_config_json,
    import_hf_config_json_with_options, import_hf_model_dir, import_hf_model_dir_with_options,
};
pub use onnx::{
    DEFAULT_ONNX_AUTO_EXTERNAL_DATA_LIMIT, DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD,
    MAX_ONNX_PROTOBUF_BYTES, OnnxBinaryExportTranslator, OnnxBinaryImportTranslator,
    OnnxExportOptions, OnnxExportTranslator, OnnxExternalDataMode, OnnxImportTranslator,
    OnnxJsonInitializer, OnnxJsonModel, OnnxJsonNode, OnnxJsonValueInfo, export_onnx_binary_file,
    export_onnx_binary_file_with_options, export_onnx_bytes, export_onnx_bytes_with_options,
    export_onnx_file, export_onnx_json, import_onnx_bytes, import_onnx_file, import_onnx_json,
};
pub use safetensors::{
    ExportTensorView, SafetensorsExportTranslator, SafetensorsImportTranslator,
    collect_module_tensors, import_safetensors_bytes, import_safetensors_file,
};
pub(crate) use safetensors::{fmt_shape, sanitize_name};
