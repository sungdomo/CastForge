//! Shared, fallible model format detection helpers for import and export paths.

use crate::tensor_store::TensorStore;
use anyhow::Result;
use std::path::Path;

/// Detects the import format from a file or directory path.
///
/// Recognizes `.mlirbc`, `.gguf`, `.safetensors`, `.st`, sharded `.safetensors.index.json`,
/// HuggingFace `config.json` / directories, and `.onnx` / `.onnx.json` / `.json`.
/// Returns an explicit error for unrecognized extensions.
pub fn detect_import_format(path: impl AsRef<Path>) -> Result<&'static str> {
    let path_ref = path.as_ref();
    let lower = path_ref.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".mlirbc") {
        Ok("mlirbc")
    } else if lower.ends_with(".gguf") {
        Ok("gguf")
    } else if lower.ends_with(".safetensors")
        || lower.ends_with(".st")
        || TensorStore::is_safetensors_index_path(path_ref)
    {
        Ok("safetensors")
    } else if path_ref.is_dir() || lower.ends_with("config.json") {
        Ok("hf")
    } else if lower.ends_with(".onnx") || lower.ends_with(".onnx.json") || lower.ends_with(".json")
    {
        Ok("onnx")
    } else {
        anyhow::bail!(
            "Unrecognized import file extension for `{}`. \
             Supported formats: mlirbc (.mlirbc), onnx (.onnx, .onnx.json, .json), \
             gguf (.gguf), safetensors (.safetensors, .st, .safetensors.index.json), \
             hf (directory or config.json). \
             Specify the format explicitly (e.g., `-f/--format <format>`).",
            path_ref.display()
        );
    }
}

/// Detects the export format from an output file path.
///
/// Recognizes `.mlirbc`, `.gguf`, `.safetensors`, `.st`, sharded `.safetensors.index.json`,
/// `.onnx` (binary protobuf), and `.onnx.json` / `.json` (`onnx-json`). Returns an explicit error
/// for unrecognized extensions.
pub fn detect_export_format(path: impl AsRef<Path>) -> Result<&'static str> {
    let path_ref = path.as_ref();
    let lower = path_ref.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".mlirbc") {
        Ok("mlirbc")
    } else if lower.ends_with(".gguf") {
        Ok("gguf")
    } else if lower.ends_with(".safetensors")
        || lower.ends_with(".st")
        || TensorStore::is_safetensors_index_path(path_ref)
    {
        Ok("safetensors")
    } else if lower.ends_with(".onnx.json") || lower.ends_with(".json") {
        Ok("onnx-json")
    } else if lower.ends_with(".onnx") {
        Ok("onnx")
    } else {
        anyhow::bail!(
            "Unrecognized export file extension for `{}`. \
             Supported formats: mlirbc (.mlirbc), onnx (.onnx), onnx-json (.onnx.json, .json), \
             gguf (.gguf), safetensors (.safetensors, .st, .safetensors.index.json). \
             Specify the format explicitly (e.g., `-f/--format <format>`).",
            path_ref.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_import_format_supported_and_unknown() {
        assert_eq!(
            detect_import_format("model.mlirbc").expect("mlirbc"),
            "mlirbc"
        );
        assert_eq!(detect_import_format("model.gguf").expect("gguf"), "gguf");
        assert_eq!(
            detect_import_format("weights.safetensors").expect("st"),
            "safetensors"
        );
        assert_eq!(
            detect_import_format("weights.st").expect("short st"),
            "safetensors"
        );
        assert_eq!(
            detect_import_format("model.safetensors.index.json").expect("sharded"),
            "safetensors"
        );
        assert_eq!(
            detect_import_format("/tmp/model/config.json").expect("hf config"),
            "hf"
        );
        assert_eq!(detect_import_format("graph.onnx").expect("onnx"), "onnx");
        assert_eq!(
            detect_import_format("graph.onnx.json").expect("onnx json"),
            "onnx"
        );
        assert_eq!(detect_import_format("graph.json").expect("json"), "onnx");

        let err = detect_import_format("weights.bin").expect_err("unknown bin");
        let msg = err.to_string();
        assert!(msg.contains("Unrecognized import file extension"));
        assert!(msg.contains(".safetensors.index.json"));
    }

    #[test]
    fn test_detect_export_format_supported_and_unknown() {
        assert_eq!(
            detect_export_format("out.mlirbc").expect("mlirbc"),
            "mlirbc"
        );
        assert_eq!(detect_export_format("out.gguf").expect("gguf"), "gguf");
        assert_eq!(
            detect_export_format("out.safetensors").expect("st"),
            "safetensors"
        );
        assert_eq!(
            detect_export_format("out.st").expect("short st"),
            "safetensors"
        );
        assert_eq!(
            detect_export_format("model.safetensors.index.json").expect("sharded index"),
            "safetensors"
        );
        assert_eq!(detect_export_format("out.onnx").expect("onnx"), "onnx");
        assert_eq!(
            detect_export_format("out.onnx.json").expect("onnx json"),
            "onnx-json"
        );
        assert_eq!(detect_export_format("out.json").expect("json"), "onnx-json");

        let err = detect_export_format("out.bin").expect_err("unknown bin");
        assert!(
            err.to_string()
                .contains("Unrecognized export file extension")
        );
    }
}
