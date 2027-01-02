/*
 * Minimal C++17 RAII embedding example for CastForge (`include/castforge.hpp`).
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <string>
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

bool verify_status_and_errors(std::string_view valid_mlir) {
    if (castforge::to_c_status(castforge::Status::Ok) != CASTFORGE_OK ||
        castforge::from_c_status(CASTFORGE_ERR_NOT_FOUND) != castforge::Status::NotFound ||
        castforge::status_name(castforge::Status::Ok) != "CASTFORGE_OK" ||
        castforge::status_name(castforge::Status::InvalidModel) != "CASTFORGE_ERR_INVALID_MODEL") {
        std::cerr << "Status enum / helper mismatch\n";
        return false;
    }

    bool caught_invalid_model = false;
    try {
        (void)castforge::optimize_mlir("not valid mlir {{{", "O1");
    } catch (const castforge::InvalidModelError& err) {
        caught_invalid_model =
            err.status() == castforge::Status::InvalidModel &&
            err.code() == CASTFORGE_ERR_INVALID_MODEL &&
            err.status_name() == "CASTFORGE_ERR_INVALID_MODEL" &&
            !err.is_panic() &&
            castforge::last_error_code() == castforge::Status::InvalidModel;
    }
    if (!caught_invalid_model) {
        std::cerr << "Expected InvalidModelError for malformed MLIR\n";
        return false;
    }

    bool caught_not_found = false;
    try {
        (void)castforge::Session::create(valid_mlir, "missing_function");
    } catch (const castforge::NotFoundError& err) {
        caught_not_found =
            err.status() == castforge::Status::NotFound &&
            err.status_name() == "CASTFORGE_ERR_NOT_FOUND" &&
            castforge::last_error_code() == castforge::Status::NotFound;
    }
    if (!caught_not_found) {
        std::cerr << "Expected NotFoundError for missing function\n";
        return false;
    }

    bool caught_null_fallback = false;
    try {
        castforge::detail::throw_if_error(CASTFORGE_ERR_DEVICE, nullptr);
    } catch (const castforge::DeviceError& err) {
        caught_null_fallback =
            err.status() == castforge::Status::Device &&
            std::string_view(err.what()) == "CASTFORGE_ERR_DEVICE";
    }
    if (!caught_null_fallback) {
        std::cerr << "Expected DeviceError with status-name fallback when raw_error is null\n";
        return false;
    }

    return true;
}

bool verify_providers_and_options(std::string_view valid_mlir) {
    const castforge::AllocatedString providers_json = castforge::available_providers_json();
    const std::vector<std::string> providers = castforge::available_providers();
    if (providers_json.empty() ||
        std::find(providers.begin(), providers.end(), "interpreter") == providers.end()) {
        std::cerr << "Expected available_providers() to include \"interpreter\"\n";
        return false;
    }

    castforge::SessionOptions escape_opts;
    escape_opts.profile_file_prefix = "dir\\sub\"quote\n\t\x01";
    const std::string escaped_json = escape_opts.to_json();
    if (escaped_json.find("dir\\\\sub\\\"quote\\n\\t\\u0001") == std::string::npos) {
        std::cerr << "Unexpected SessionOptions JSON escaping: " << escaped_json << "\n";
        return false;
    }

    bool rejected_mode_conflict = false;
    try {
        castforge::SessionOptions bad;
        bad.execution_mode = "compiled";
        bad.providers = std::vector<std::string>{"interpreter"};
        (void)bad.to_json();
    } catch (const castforge::InvalidArgumentError& err) {
        rejected_mode_conflict = err.status() == castforge::Status::InvalidArgument;
    }
    if (!rejected_mode_conflict) {
        std::cerr << "Expected InvalidArgumentError for conflicting execution_mode & providers\n";
        return false;
    }

    bool rejected_cache_conflict = false;
    try {
        castforge::SessionOptions bad;
        bad.no_cache = true;
        bad.cache_dir = "/tmp/castforge-cache";
        (void)bad.to_json();
    } catch (const castforge::InvalidArgumentError& err) {
        rejected_cache_conflict = err.status() == castforge::Status::InvalidArgument;
    }
    if (!rejected_cache_conflict) {
        std::cerr << "Expected InvalidArgumentError for conflicting no_cache & cache_dir\n";
        return false;
    }

    castforge::SessionOptions opts;
    opts.providers = std::vector<std::string>{"interpreter"};
    opts.intra_op_num_threads = 1;
    opts.no_cache = true;
    opts.allow_cpu_fallback = true;
    opts.allow_lossy_narrowing = false;
    opts.free_dim_overrides = std::map<std::string, int64_t>{{"batch", 4}};
    opts.shape_cache_size = 4;
    opts.enable_profiling = false;
    opts.profile_max_spans = 64;

    castforge::Session s1 = castforge::Session::create(valid_mlir, opts, "add");
    castforge::Session s2 =
        castforge::Session::create(valid_mlir, "add", std::nullopt, std::nullopt, opts);
    const std::vector<uint8_t> mlir_bytes(valid_mlir.begin(), valid_mlir.end());
    castforge::Session s3 = castforge::Session::create_from_bytes(mlir_bytes, opts, "mlir", "add");
    if (!s1 || !s2 || !s3) {
        std::cerr << "Failed to create Session with SessionOptions\n";
        return false;
    }
    if (castforge::last_error_code() != castforge::Status::Ok) {
        std::cerr << "Expected Status::Ok after successful Session creation\n";
        return false;
    }

    return true;
}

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

        if (!verify_status_and_errors(opt.mlir.view())) {
            return 1;
        }
        if (!verify_providers_and_options(opt.mlir.view())) {
            return 1;
        }

        castforge::SessionOptions session_opts;
        session_opts.providers = std::vector<std::string>{"interpreter"};
        castforge::Session session =
            castforge::Session::create(opt.mlir.view(), session_opts, "add");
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
        if (outputs.size() != 1 || std::distance(outputs.cbegin(), outputs.cend()) != 1 ||
            outputs.begin()->dtype() != castforge::DType::F32 ||
            outputs.begin()[0].element_count<float>() != 4) {
            std::cerr << "Unexpected session.run output shape or iterator state\n";
            return 1;
        }
        size_t iterated_count = 0;
        for (const castforge::TensorView& out : outputs) {
            ++iterated_count;
            const float* out_vals = out.data_as<float>();
            for (size_t i = 0; i < 4; ++i) {
                const float expected = a[i] + b[i];
                if (std::fabs(out_vals[i] - expected) > 1e-5f) {
                    std::cerr << "session.run mismatch at index " << i << "\n";
                    return 1;
                }
            }
        }
        size_t value_iterated = 0;
        for (auto view : outputs) {
            if (view.element_count<float>() == 4) {
                ++value_iterated;
            }
        }
        const castforge::TensorList empty_outputs;
        size_t empty_iterated = 0;
        for (auto view : empty_outputs) {
            (void)view;
            ++empty_iterated;
        }
        if (iterated_count != 1 || value_iterated != 1 || empty_iterated != 0) {
            std::cerr << "Unexpected TensorList range-based iteration count\n";
            return 1;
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
                  << " bytes of C99, verified Status, providers, SessionOptions, & TensorList\n";
        return 0;
    } catch (const castforge::Error& err) {
        std::cerr << "CastForge error (" << err.status_name() << ", code=" << err.code()
                  << "): " << err.what() << "\n";
        return 1;
    }
}
