//! Core MLIR-compatible Dual-Plane Intermediate Representation (`castforge-ir`).
//!
//! Provides arena-allocated SSA IR data structures ([`Module`], [`Operation`], [`Value`],
//! [`Block`], [`Region`], [`Type`], [`Attribute`], [`Location`]), the [`TensorStore`] weight
//! plane, SafeTensors binary I/O, strongly-typed [`StableHloOp`] dialect views, the MLIR
//! Parser/printer, ONNX/GGUF importers/exporters, structural hashing, progressive [`LoopModule`]
//! definitions, and the composable [`Translator`] / [`TranslatorChain`] A-to-B pipeline.

#![forbid(unsafe_code)]

pub mod bytecode;
pub mod diagnostic;
pub mod formats;
pub mod hash;
pub mod kv_layout;
pub mod loops;
pub mod mlir;
pub mod parser;
pub mod printer;
pub mod stablehlo;
pub mod tensor_store;
pub mod translator;

pub use bytecode::{
    BytecodeError, BytecodeWriteOptions, DEFAULT_BYTECODE_VERSION, MAX_BYTECODE_VERSION,
    MIN_BYTECODE_VERSION, MLIR_BYTECODE_MAGIC, MlirBytecodeParseTranslator, MlirBytecodeReader,
    MlirBytecodeWriteTranslator, MlirBytecodeWriter, SectionId, is_mlir_bytecode,
    parse_mlir_bytecode, parse_mlir_bytecode_with_max_tensor_store, write_mlir_bytecode,
    write_mlir_bytecode_with_options, write_mlir_bytecode_with_report,
};
pub use diagnostic::{
    ColorChoice, render_parse_error, render_parse_error_with_color,
    render_parse_error_with_line_offset, render_span_snippet, render_span_snippet_with_line_offset,
    should_use_color, should_use_color_for_choice,
};
pub use formats::{
    DEFAULT_ONNX_AUTO_EXTERNAL_DATA_LIMIT, DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD, ExportTensorView,
    GgmlType, GgufExportOptions, GgufExportPreset, GgufExportReport, GgufExportTranslator,
    GgufFallbackReason, GgufFallbackTensor, GgufImatrixFallback, GgufImatrixFallbackReason,
    GgufImportTranslator, GgufMetadataValue, GgufOutputTensorDisposition, GgufTensorTypeOverride,
    GgufValueType, HfConfigImportTranslator, HfModelConfig, ImportanceMatrix,
    MAX_GGUF_TENSOR_TYPE_OVERRIDES, MAX_ONNX_PROTOBUF_BYTES, OnnxBinaryExportTranslator,
    OnnxBinaryImportTranslator, OnnxExportOptions, OnnxExportTranslator, OnnxExternalDataMode,
    OnnxImportTranslator, OnnxJsonInitializer, OnnxJsonModel, OnnxJsonNode, OnnxJsonValueInfo,
    SUPPORTED_GGUF_EXPORT_PRESETS, SUPPORTED_GGUF_EXPORT_TYPES, SafetensorsExportTranslator,
    SafetensorsImportTranslator, collect_module_tensors, decode_ggml_blocks, detect_export_format,
    detect_import_format, encode_ggml_blocks, encode_ggml_blocks_with_imatrix, export_gguf_bytes,
    export_gguf_bytes_with_options, export_gguf_bytes_with_report, export_gguf_bytes_with_target,
    export_gguf_file, export_gguf_file_with_options, export_gguf_file_with_report,
    export_gguf_file_with_target, export_gguf_writer, export_onnx_binary_file,
    export_onnx_binary_file_with_options, export_onnx_bytes, export_onnx_bytes_with_options,
    export_onnx_file, export_onnx_json, import_gguf_bytes, import_gguf_file, import_hf_config_json,
    import_hf_config_json_with_options, import_hf_model_dir, import_hf_model_dir_with_options,
    import_onnx_bytes, import_onnx_file, import_onnx_json, import_safetensors_bytes,
    import_safetensors_file, load_imatrix_bytes, load_imatrix_file,
};
pub use hash::{
    FNV_OFFSET_BASIS, FNV_PRIME, compute_function_structural_hashes,
    compute_module_structural_hash, compute_region_structural_hash, fnv1a_bytes, fnv1a_u64,
};
pub use kv_layout::{EngineKvFormat, checked_lcm_u64};
pub use loops::{
    BinaryLoopOp, CmpLoopOp, ConstFillValues, GemmEpilogue, GemmEpilogueAct, GemmRhsDequant,
    GemmTileOrder, IndexExpr, LoopCond, LoopDType, LoopExpr, LoopKernel, LoopModule, LoopStmt,
    TiledGemmStmt, UnaryLoopOp,
};
pub use mlir::{
    Attribute, Block, BlockId, BlockPositionIndex, BlockRewriter, DType, Dim, Location, Module,
    OpDesc, OpId, OpName, Operation, Region, RegionId, TensorType, Type, Value, ValueDef, ValueId,
    VerifyContext, VerifyError,
};
pub use parser::{
    MlirParseTranslator, MlirParser, ParseError, Span, parse_mlir,
    parse_mlir_with_source_locations, parse_type,
};
pub use printer::{
    DEFAULT_MAX_INLINE_RESOURCE_BYTES, MlirPrintTranslator, MlirPrinter, OmittedResource,
    OmittedResourceReason, PrintOptions, ResourceEmitPolicy, ResourcePrintReport, print_mlir,
    print_mlir_with_options, print_mlir_with_report,
};
pub use stablehlo::{
    DotDimensionNumbers, FuncView, GatherOperandDimPlan, ResolvedGatherSpec, ShapeVerifyError,
    StableHloOp, format_shape_verify_errors, validate_gather_op, verify_module_stablehlo_shapes,
    verify_stablehlo_shapes,
};
pub use tensor_store::{
    ConstantWriteOptions, DEFAULT_MAX_TENSOR_STORE_BYTES, DEFAULT_SAFETENSORS_MAX_SHARD_SIZE,
    GgmlBlockStorage, INLINE_WEIGHT_PROMOTION_THRESHOLD, LoadedTypedTensor,
    MAX_INLINE_DENSE_ELEMENTS, NamedF32Tensor, ParsedDenseF32, SafetensorsSaveReport,
    SafetensorsShardOptions, TensorBacking, TensorEntry, TensorResolveError, TensorStore,
    TensorStoreBudgetError, bf16_bits_to_f32, f8e4m3fn_bits_to_f32, f8e5m2_bits_to_f32,
    f16_bits_to_f32, f32_to_bf16_bits, f32_to_f8e4m3fn_bits, f32_to_f8e5m2_bits, f32_to_f16_bits,
    format_dense_f32_literal, format_dense_i8_literal, load_npy_f32_bytes, load_npy_f32_file,
    load_npy_typed_bytes, load_npy_typed_file, load_safetensors_f32_bytes,
    load_safetensors_f32_file, load_safetensors_typed_bytes, load_safetensors_typed_file,
    parse_dense_f32_literal, parse_dense_f32_literal_lazy, parse_safetensors_shard_size,
    parse_splat_f32_literal,
};
pub use translator::{Payload, Translator, TranslatorChain};
