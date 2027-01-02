/*
 * Minimal C++17 RAII embedding example for CastForge (`include/castforge.hpp`).
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

#include "castforge.hpp"

namespace {

constexpr std::string_view kSampleMlir =
    "module @embed_demo {\n"
    "  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n"
    "    %c = stablehlo.add %a, %b : tensor<4xf32>\n"
    "    func.return %c : tensor<4xf32>\n"
    "  }\n"
    "}\n";

}  // namespace

int main() {
    try {
        const uint32_t abi = castforge::abi_version();
        if (abi != castforge::kAbiVersion) {
            std::cerr << "ABI mismatch: expected " << castforge::kAbiVersion
                      << ", got " << abi << "\n";
            return 1;
        }

        const castforge::OptimizeResult opt = castforge::optimize_mlir(kSampleMlir, "O1");
        const castforge::AllocatedString default_code = castforge::compile_mlir(
            opt.mlir.view(),
            std::nullopt,
            "c"
        );
        if (default_code.view().find("void add(") == std::string_view::npos) {
            std::cerr << "Unexpected default C code (missing `void add(`)\n";
            return 1;
        }

        const castforge::AllocatedString code = castforge::compile_mlir_with_config(
            opt.mlir.view(),
            std::nullopt,
            "c",
            "{\"arch\":\"scalar\"}"
        );

        if (code.view().find("void add(") == std::string_view::npos) {
            std::cerr << "Unexpected generated C code (missing `void add(`)\n";
            return 1;
        }

        castforge::Session session = castforge::Session::create(opt.mlir.view(), "add");
        const castforge::AllocatedString meta = session.metadata();
        if (meta.view().find("\"add\"") == std::string_view::npos) {
            std::cerr << "Unexpected session metadata: " << meta.view() << "\n";
            return 1;
        }

        const std::vector<int64_t> shape = {4};
        const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> b = {10.0f, 20.0f, 30.0f, 40.0f};
        const std::vector<castforge::TensorView> inputs = {
            castforge::TensorView::from_typed(a, shape),
            castforge::TensorView::from_typed(b, shape),
        };

        const castforge::TensorList outputs = session.run(inputs);
        if (outputs.size() != 1 || outputs[0].element_count<float>() != 4) {
            std::cerr << "Unexpected session.run output shape\n";
            return 1;
        }
        const float* out_vals = outputs[0].data_as<float>();
        for (size_t i = 0; i < 4; ++i) {
            const float expected = a[i] + b[i];
            if (std::fabs(out_vals[i] - expected) > 1e-5f) {
                std::cerr << "session.run mismatch at index " << i << "\n";
                return 1;
            }
        }

        std::vector<float> preallocated(4, 0.0f);
        session.run_into(
            inputs,
            {castforge::MutableTensorView::from_typed(preallocated, shape)}
        );
        for (size_t i = 0; i < 4; ++i) {
            const float expected = a[i] + b[i];
            if (std::fabs(preallocated[i] - expected) > 1e-5f) {
                std::cerr << "session.run_into mismatch at index " << i << "\n";
                return 1;
            }
        }

        std::cout << "CastForge " << castforge::version() << " (ABI v" << abi
                  << "): optimized " << opt.mlir.size() << " bytes, emitted " << code.size()
                  << " bytes of C99, verified Session::run & run_into\n";
        return 0;
    } catch (const castforge::Error& err) {
        std::cerr << "CastForge error (code=" << err.code() << "): " << err.what() << "\n";
        return 1;
    }
}
