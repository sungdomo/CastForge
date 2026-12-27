/*
 * Minimal C99 embedding example for CastForge (`include/castforge.h`).
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include <stdio.h>
#include <string.h>

#include "castforge.h"

static const char *SAMPLE_MLIR =
    "module @embed_demo {\n"
    "  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n"
    "    %c = stablehlo.add %a, %b : tensor<4xf32>\n"
    "    func.return %c : tensor<4xf32>\n"
    "  }\n"
    "}\n";

int main(void) {
    uint32_t abi = castforge_abi_version();
    if (abi != CASTFORGE_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: expected %u, got %u\n", CASTFORGE_ABI_VERSION, abi);
        return 1;
    }

    char *opt_mlir = NULL;
    char *telemetry = NULL;
    char *err = NULL;
    int32_t rc = castforge_optimize_mlir(SAMPLE_MLIR, "O1", &opt_mlir, &telemetry, &err);
    if (rc != CASTFORGE_OK) {
        fprintf(stderr, "castforge_optimize_mlir failed: %s\n", err ? err : "(unknown error)");
        castforge_free_string(err);
        castforge_free_string(opt_mlir);
        castforge_free_string(telemetry);
        return 1;
    }

    char *code = NULL;
    rc = castforge_compile_mlir_with_config(
        opt_mlir,
        NULL,
        "c",
        "{\"arch\":\"scalar\"}",
        NULL,
        &code,
        &err
    );
    if (rc != CASTFORGE_OK) {
        fprintf(
            stderr,
            "castforge_compile_mlir_with_config failed: %s\n",
            err ? err : "(unknown error)"
        );
        castforge_free_string(err);
        castforge_free_string(code);
        castforge_free_string(opt_mlir);
        castforge_free_string(telemetry);
        return 1;
    }

    if (strstr(code, "void add(") == NULL) {
        fprintf(stderr, "Unexpected generated C code (missing `void add(`)\n");
        castforge_free_string(code);
        castforge_free_string(opt_mlir);
        castforge_free_string(telemetry);
        return 1;
    }

    printf(
        "CastForge %s (ABI v%u): optimized %zu bytes, emitted %zu bytes of C99\n",
        castforge_version(),
        abi,
        strlen(opt_mlir),
        strlen(code)
    );

    castforge_free_string(code);
    castforge_free_string(opt_mlir);
    castforge_free_string(telemetry);
    return 0;
}
