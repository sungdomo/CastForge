/*
 * CastForge C/C++ Embedding Header (`include/castforge.h`)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#ifndef CASTFORGE_H
#define CASTFORGE_H

#include <stddef.h>
#include <stdint.h>

#define CASTFORGE_ABI_VERSION 1U

/**
 * Status codes returned by CastForge FFI functions (and by `castforge_last_error_code`).
 *
 * `CASTFORGE_OK` (0), `CASTFORGE_ERR` (1), and `CASTFORGE_ERR_PANIC` (2) preserve ABI v1 values;
 * typed error codes start at 3. Callers checking `rc != CASTFORGE_OK` continue to work unchanged.
 */
typedef enum CastForgeStatus {
    CASTFORGE_OK = 0,
    CASTFORGE_ERR = 1,
    CASTFORGE_ERR_PANIC = 2,
    CASTFORGE_ERR_INVALID_ARGUMENT = 3,
    CASTFORGE_ERR_NOT_FOUND = 4,
    CASTFORGE_ERR_INVALID_MODEL = 5,
    CASTFORGE_ERR_UNSUPPORTED = 6,
    CASTFORGE_ERR_IO = 7,
    CASTFORGE_ERR_COMPILE = 8,
    CASTFORGE_ERR_RUNTIME = 9,
    CASTFORGE_ERR_DEVICE = 10,
    CASTFORGE_ERR_INVALID_STATE = 11
} CastForgeStatus;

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
 * Returns the thread-local `CastForgeStatus` code from the latest FFI call on the current thread
 * (`CASTFORGE_OK` if the latest call succeeded or no FFI call has failed on this thread).
 */
int32_t castforge_last_error_code(void);

/**
 * Returns a static NUL-terminated ASCII name for `status_code` (e.g., `"CASTFORGE_OK"`,
 * `"CASTFORGE_ERR_NOT_FOUND"`, or `"CASTFORGE_ERR_UNKNOWN"` for unrecognized codes).
 */
const char *castforge_status_name(int32_t status_code);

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
 * optional JSON `TargetConfig` overrides (`config_json`, supporting `arch`, `intra_op_num_threads`
 * [`>= 1`], and any `TargetConfig` fields), and optional `weights_path` (accepts both single
 * `.safetensors` files and sharded `.safetensors.index.json` manifests), emitting target code
 * into `*out_code`. Non-null output pointers are initialized to NULL on entry and must not alias.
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
 * Imports a model file or directory (`mlir`, `mlir-text`, `mlirbc`, `gguf`, `onnx` [binary
 * `.onnx` protobuf or `.onnx.json`], `safetensors`, or `hf_config`). Pass NULL for `format` to
 * auto-detect from `input_path` (returns `CASTFORGE_ERR` for unknown extensions). Optionally runs
 * `pipeline_spec`, optionally saves weights to `save_weights_path`, and writes the resulting MLIR
 * text to `*out_mlir`.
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
 * Exports an MLIR module to `output_path` in `format` (`gguf`, `onnx` [binary `.onnx` protobuf],
 * `onnx-json` [`.onnx.json`], or `safetensors`) with optional JSON export options (`options_json`,
 * NULL or empty for defaults). For `gguf`, `options_json` accepts `gguf_type` (or `type` /
 * `target_type`), `pure`, `leave_output_tensor`, and `output_tensor_type`.
 */
int32_t castforge_export_model_with_options(
    const char *input_mlir,
    const char *output_path,
    const char *format,
    const char *pipeline_spec,
    const char *weights_path,
    const char *options_json,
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

/**
 * Opaque handle to a prepared CastForge inference session holding a parsed MLIR module,
 * loaded weights, function signature metadata, and optional compiled native shared library.
 */
typedef struct CastForgeSession CastForgeSession;

/**
 * Element data type tags matching `castforge_ir::mlir::DType`.
 */
typedef enum CastForgeDType {
    CASTFORGE_DTYPE_I1 = 0,
    CASTFORGE_DTYPE_I4 = 1,
    CASTFORGE_DTYPE_I8 = 2,
    CASTFORGE_DTYPE_I16 = 3,
    CASTFORGE_DTYPE_I32 = 4,
    CASTFORGE_DTYPE_I64 = 5,
    CASTFORGE_DTYPE_U8 = 6,
    CASTFORGE_DTYPE_U16 = 7,
    CASTFORGE_DTYPE_U32 = 8,
    CASTFORGE_DTYPE_U64 = 9,
    CASTFORGE_DTYPE_F8E4M3FN = 10,
    CASTFORGE_DTYPE_F8E5M2 = 11,
    CASTFORGE_DTYPE_F16 = 12,
    CASTFORGE_DTYPE_BF16 = 13,
    CASTFORGE_DTYPE_F32 = 14,
    CASTFORGE_DTYPE_F64 = 15,
    CASTFORGE_DTYPE_INDEX = 16,
    CASTFORGE_DTYPE_QUANT_UNIFORM = 17,
    CASTFORGE_DTYPE_U4 = 18
} CastForgeDType;

/**
 * Contiguous binary tensor descriptor shared across C, C++, Rust, and Python callers.
 * `data` points to `byte_len` host-endian contiguous bytes; `shape` points to `rank` signed
 * dimension extents; `dtype` holds a `CastForgeDType` tag value.
 */
typedef struct CastForgeTensor {
    uint8_t *data;
    size_t byte_len;
    int64_t *shape;
    size_t rank;
    int32_t dtype;
} CastForgeTensor;

/**
 * Creates a reusable inference session by parsing `input_mlir`, optionally loading `.safetensors`
 * weights (`weights_path`), optionally running `pipeline_spec`, and optionally compiling a native
 * shared library when `config_json` sets `"execution_mode": "compiled"`. `config_json` also
 * accepts `TargetConfig` overrides including `"intra_op_num_threads"` (`>= 1`) to bound OpenMP
 * worker threads per compiled session, `"cache_dir"` (string path) to specify an explicit
 * persistent disk cache directory, `"no_cache"` (boolean) to disable persistent disk caching
 * for the session (`"no_cache": true` cannot be combined with a non-empty `"cache_dir"`),
 * `"enable_profiling"` (boolean, default `false`) to collect per-operator / execution spans,
 * `"profile_file_prefix"` (non-empty string, default `"castforge_profile"`) for the Chrome Trace
 * output path prefix written by `castforge_session_end_profiling`, `"profile_max_spans"`
 * (integer `>= 1`, default `100000`) to cap collected profiling spans, and `"providers"` (optional
 * non-empty JSON array of provider names or `{"name": "...", "options": {...}}` objects tried in
 * order with fallback; cannot be combined with a non-default `"execution_mode"`).
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_create(
    const char *input_mlir,
    const char *func_name,
    const char *pipeline_spec,
    const char *weights_path,
    const char *config_json,
    CastForgeSession **out_session,
    char **out_error
);

/**
 * Creates a reusable inference session directly from a model file or directory (`mlir`, `mlirbc`,
 * `onnx` [binary `.onnx` protobuf or `.onnx.json`], `gguf`, `safetensors`, or `hf_config`),
 * without serializing to MLIR text or writing temporary weight files. Pass NULL or empty string
 * for `format` to auto-detect from `input_path`. Optional `func_name`, `pipeline_spec`,
 * `weights_path`, and `config_json` behave identically to `castforge_session_create`.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_create_from_file(
    const char *input_path,
    const char *format,
    const char *func_name,
    const char *pipeline_spec,
    const char *weights_path,
    const char *config_json,
    CastForgeSession **out_session,
    char **out_error
);

/**
 * Creates a reusable inference session directly from an in-memory serialized model byte buffer
 * (`data`, `data_len`). Pass NULL or empty string for `format` to auto-detect (`ML\xefR` bytecode,
 * `GGUF`, SafeTensors, UTF-8 MLIR text, ONNX-JSON / HF config JSON, or binary ONNX protobuf);
 * returns `CASTFORGE_ERR` when format detection is ambiguous or unrecognized. Optional
 * `func_name`, `pipeline_spec`, `weights_path`, and `config_json` behave identically to
 * `castforge_session_create`.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_create_from_bytes(
    const uint8_t *data,
    size_t data_len,
    const char *format,
    const char *func_name,
    const char *pipeline_spec,
    const char *weights_path,
    const char *config_json,
    CastForgeSession **out_session,
    char **out_error
);

/**
 * Creates a compiled inference session directly from a precompiled native shared library
 * (`lib_path`) and its companion JSON metadata sidecar (`metadata_path`, or
 * `<lib_path>.castforge.json` when NULL or empty), without parsing MLIR or invoking a compiler.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_create_from_lib(
    const char *lib_path,
    const char *metadata_path,
    CastForgeSession **out_session,
    char **out_error
);

/**
 * Creates a compiled inference session directly from a precompiled native shared library
 * (`lib_path`), its companion JSON metadata sidecar (`metadata_path`, or
 * `<lib_path>.castforge.json` when NULL or empty), and an optional JSON runtime configuration
 * (`config_json`, accepting `"intra_op_num_threads"` [`>= 1`], `"enable_profiling"` [boolean],
 * `"profile_file_prefix"` [non-empty string], and `"profile_max_spans"` [integer `>= 1`, default
 * `100000`]), without parsing MLIR or invoking a compiler.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_create_from_lib_with_config(
    const char *lib_path,
    const char *metadata_path,
    const char *config_json,
    CastForgeSession **out_session,
    char **out_error
);

/**
 * Destroys a session created by `castforge_session_create`, `castforge_session_create_from_file`,
 * `castforge_session_create_from_bytes`, `castforge_session_create_from_lib`, or
 * `castforge_session_create_from_lib_with_config`, releasing all cached IR, weights, and any
 * loaded native shared library / temporary files.
 * Safe to call with NULL.
 */
void castforge_session_destroy(CastForgeSession *session);

/**
 * Ends session profiling, writes collected Chrome Trace Event Format JSON to a timestamped file
 * using the session's `profile_file_prefix`, disables further profiling on `session`, and writes
 * the exported file path into `*out_profile_path` (free with `castforge_free_string`).
 * Returns `CASTFORGE_ERR` if profiling was never enabled, has already ended, or file creation
 * fails.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_end_profiling(
    const CastForgeSession *session,
    char **out_profile_path,
    char **out_error
);

/**
 * Serializes session metadata (target function name, execution mode, active `providers` list,
 * `provider_options` map, optional `provider_fallbacks` array omitted when no fallback occurred
 * where each entry has `provider`, `status`, `status_code`, and `error`, optional `device_uri` /
 * `adapter_name` for `wgpu` sessions, and input/output tensor names, integer `shape` arrays,
 * `symbolic_shape` arrays with integer extents / symbolic names / `null` for unnamed dynamic
 * dimensions, `dim_params` arrays with symbolic names or `null`, dtypes, and byte sizes) as JSON
 * into `*out_metadata_json`.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_session_metadata(
    const CastForgeSession *session,
    char **out_metadata_json,
    char **out_error
);

/**
 * Executes `session` with `num_inputs` contiguous `CastForgeTensor` descriptors and writes an
 * owned array of `*out_num_outputs` output `CastForgeTensor` descriptors to `*out_outputs`.
 * Free returned outputs with `castforge_free_tensors(*out_outputs, *out_num_outputs)`.
 * Non-null output pointers are initialized on entry and must not alias one another.
 */
int32_t castforge_session_run(
    const CastForgeSession *session,
    const CastForgeTensor *inputs,
    size_t num_inputs,
    CastForgeTensor **out_outputs,
    size_t *out_num_outputs,
    char **out_error
);

/**
 * Executes `session` with `num_inputs` contiguous `CastForgeTensor` input descriptors and writes
 * outputs directly into `num_outputs` caller-owned `CastForgeTensor` output buffers.
 *
 * Each output descriptor must provide the expected `dtype`, `rank`, `shape`, and exact `byte_len`,
 * with a non-null writable `data` pointer whenever `byte_len > 0`. Distinct output buffers must
 * not overlap in memory, and non-null `out_error` must not overlap the `outputs` descriptor array
 * or any non-empty `outputs[i].data` buffer. Inputs that alias output buffers or unaligned /
 * big-endian output buffers are staged safely. Non-null `out_error` is initialized to NULL on
 * entry.
 */
int32_t castforge_session_run_into(
    const CastForgeSession *session,
    const CastForgeTensor *inputs,
    size_t num_inputs,
    CastForgeTensor *outputs,
    size_t num_outputs,
    char **out_error
);

/**
 * Frees an output `CastForgeTensor` array and its owned data and shape buffers returned by
 * `castforge_session_run`. Safe to call with NULL or `num_tensors == 0`.
 */
void castforge_free_tensors(CastForgeTensor *tensors, size_t num_tensors);

/**
 * Enumerates live host `wgpu` GPU and software compute adapters and writes a JSON object
 * (`{"devices": [...]}`) with canonical URIs, backend names, device types, and compute limits
 * into `*out_devices_json` (free with `castforge_free_string`). Requires `--features gpu-wgpu`.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_list_devices(
    char **out_devices_json,
    char **out_error
);

/**
 * Enumerates available execution providers on this host and writes a JSON array of provider names
 * (e.g. `["wgpu","compiled","interpreter"]`) into `*out_providers_json` (free with
 * `castforge_free_string`). `"wgpu"` is included only when built with `--features gpu-wgpu` and
 * at least one live adapter exists; `"compiled"` is included when native compilation is ready;
 * `"interpreter"` is always included. Never fails with a missing-feature error when `gpu-wgpu` is
 * disabled.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 */
int32_t castforge_available_providers(
    char **out_providers_json,
    char **out_error
);

#ifdef __cplusplus
}
#endif

#endif /* CASTFORGE_H */
