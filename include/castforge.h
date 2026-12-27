/*
 * CastForge C/C++ Embedding Header (`include/castforge.h`)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#ifndef CASTFORGE_H
#define CASTFORGE_H

#include <stdint.h>

#define CASTFORGE_ABI_VERSION 1U

#define CASTFORGE_OK 0
#define CASTFORGE_ERR 1
#define CASTFORGE_ERR_PANIC 2

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns the C ABI version number (matches `CASTFORGE_ABI_VERSION`).
 */
uint32_t castforge_abi_version(void);

/**
 * Returns the static NUL-terminated CastForge library version string (e.g., "1.0.0").
 */
const char *castforge_version(void);

/**
 * Frees a heap-allocated NUL-terminated string returned by CastForge FFI functions
 * (including `*out_mlir`, `*out_telemetry_json`, `*out_code`, `*out_report_json`,
 * `*out_result_json`, and `*out_error`).
 */
void castforge_free_string(char *ptr);

/**
 * Optimizes an MLIR text string using `pipeline_spec` (e.g., "O2", "cse,dce").
 * Writes the optimized MLIR string to `*out_mlir` and optional JSON pass telemetry to
 * `*out_telemetry_json` (pass NULL to skip). Non-null output pointers are initialized to NULL
 * on entry and must not alias one another.
 *
 * Returns `CASTFORGE_OK` (0) on success or non-zero (`CASTFORGE_ERR` / `CASTFORGE_ERR_PANIC`)
 * on error (writing the error message to `*out_error`, which must be freed via
 * `castforge_free_string`).
 */
int32_t castforge_optimize_mlir(
    const char *input_mlir,
    const char *pipeline_spec,
    char **out_mlir,
    char **out_telemetry_json,
    char **out_error
);

/**
 * Compiles an MLIR text string through `pipeline_spec` and emits target code for `target_name`
 * ("rust", "c", "wgsl", "cuda", "msl", "hip", "opencl") into `*out_code`. Non-null output
 * pointers are initialized to NULL on entry and must not alias one another.
 *
 * Returns `CASTFORGE_OK` (0) on success or non-zero (`CASTFORGE_ERR` / `CASTFORGE_ERR_PANIC`)
 * on error (writing the error message to `*out_error`, which must be freed via
 * `castforge_free_string`).
 */
int32_t castforge_compile_mlir(
    const char *input_mlir,
    const char *pipeline_spec,
    const char *target_name,
    char **out_code,
    char **out_error
);

/**
 * Compiles an MLIR text string with optional `pipeline_spec` (NULL or empty for no passes),
 * optional JSON `TargetConfig` overrides (`config_json`, supporting `arch` and any `TargetConfig`
 * fields), and optional `weights_path` (accepts both single `.safetensors` files and sharded
 * `.safetensors.index.json` manifests), emitting target code into `*out_code`. Non-null output
 * pointers are initialized to NULL on entry and must not alias.
 */
int32_t castforge_compile_mlir_with_config(
    const char *input_mlir,
    const char *pipeline_spec,
    const char *target_name,
    const char *config_json,
    const char *weights_path,
    char **out_code,
    char **out_error
);

/**
 * Imports a model file or directory (`gguf`, `onnx` [binary `.onnx` protobuf or `.onnx.json`],
 * `safetensors`, or `hf_config`). Pass NULL for `format` to auto-detect from `input_path`
 * (returns `CASTFORGE_ERR` for unknown extensions). Optionally runs `pipeline_spec`, optionally
 * saves weights to `save_weights_path`, and writes the resulting MLIR text to `*out_mlir`.
 */
int32_t castforge_import_model(
    const char *input_path,
    const char *format,
    const char *pipeline_spec,
    const char *save_weights_path,
    char **out_mlir,
    char **out_error
);

/**
 * Exports an MLIR module to `output_path` in `format` (`gguf`, `onnx` [binary `.onnx` protobuf],
 * `onnx-json` [`.onnx.json`], or `safetensors`). Pass NULL for `format` to auto-detect from
 * `output_path` (returns `CASTFORGE_ERR` for unknown extensions). Optionally loads `weights_path`
 * (single `.safetensors` file or sharded `.safetensors.index.json` manifest) and runs
 * `pipeline_spec`.
 */
int32_t castforge_export_model(
    const char *input_mlir,
    const char *output_path,
    const char *format,
    const char *pipeline_spec,
    const char *weights_path,
    char **out_error
);

/**
 * Inspects an MLIR module (optionally loading `weights_path`, which accepts both single
 * `.safetensors` files and sharded `.safetensors.index.json` manifests, and running
 * `pipeline_spec`) and writes the JSON-serialized `ModuleInspectionReport` into
 * `*out_report_json`.
 */
int32_t castforge_inspect_mlir(
    const char *input_mlir,
    const char *pipeline_spec,
    const char *weights_path,
    char **out_report_json,
    char **out_error
);

/**
 * Evaluates an MLIR module with the reference interpreter using optional `func_name`, optional
 * JSON input tensors (`inputs_json`, e.g., `[[1.0, 2.0]]`), and optional `weights_path` (single
 * `.safetensors` file or sharded `.safetensors.index.json` manifest), writing JSON
 * `{"function", "inputs", "outputs"}` to `*out_result_json`.
 */
int32_t castforge_run_mlir(
    const char *input_mlir,
    const char *func_name,
    const char *inputs_json,
    const char *weights_path,
    char **out_result_json,
    char **out_error
);

#ifdef __cplusplus
}
#endif

#endif /* CASTFORGE_H */
