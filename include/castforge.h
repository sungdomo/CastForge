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
 * (including `*out_mlir`, `*out_telemetry_json`, `*out_code`, `*out_json`, and `*out_error`).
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
 * Compiles an MLIR text string through `pipeline_spec` and emits target code for `target_name`
 * using an optional UTF-8 JSON `config_json` object (pass NULL or empty string for defaults).
 * Supports an optional `arch` profile (e.g., `"x86_64-avx2"`, `"aarch64-neon"`) plus explicit
 * `TargetConfig` field overrides (`tile_m`, `tile_n`, `tile_k`, `simd_isa`, `unroll_factor`,
 * `vectorize`, `parallel`, `wgsl_workgroup_size`, `loop_order`, `reg_tile_m`, `reg_tile_n`).
 * Unknown JSON keys are rejected with an error. Non-null output pointers are initialized to
 * NULL on entry and must not alias one another.
 *
 * Returns `CASTFORGE_OK` (0) on success or non-zero (`CASTFORGE_ERR` / `CASTFORGE_ERR_PANIC`)
 * on error (writing the error message to `*out_error`, which must be freed via
 * `castforge_free_string`).
 */
int32_t castforge_compile_mlir_with_config(
    const char *input_mlir,
    const char *pipeline_spec,
    const char *target_name,
    const char *config_json,
    char **out_code,
    char **out_error
);

/**
 * Writes a JSON array describing all registered codegen targets (`name`, `file_extension`,
 * `description`) to `*out_json`. Non-null output pointers are initialized to NULL on entry
 * and must not alias one another.
 *
 * Returns `CASTFORGE_OK` (0) on success or non-zero (`CASTFORGE_ERR` / `CASTFORGE_ERR_PANIC`)
 * on error (writing the error message to `*out_error`, which must be freed via
 * `castforge_free_string`).
 */
int32_t castforge_list_targets(
    char **out_json,
    char **out_error
);

/**
 * Writes a JSON array describing all registered optimization passes from the pass catalog
 * (`name`, `family`, `tier`, `description`, `child_passes`, `options`) to `*out_json`.
 * Non-null output pointers are initialized to NULL on entry and must not alias one another.
 *
 * Returns `CASTFORGE_OK` (0) on success or non-zero (`CASTFORGE_ERR` / `CASTFORGE_ERR_PANIC`)
 * on error (writing the error message to `*out_error`, which must be freed via
 * `castforge_free_string`).
 */
int32_t castforge_list_passes(
    char **out_json,
    char **out_error
);

#ifdef __cplusplus
}
#endif

#endif /* CASTFORGE_H */
