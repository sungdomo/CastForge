/*
 * CastForge C++17 Header-Only RAII Wrapper (`include/castforge.hpp`)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#ifndef CASTFORGE_HPP
#define CASTFORGE_HPP

#if defined(__cplusplus) && __cplusplus < 201703L && \
    (!defined(_MSVC_LANG) || _MSVC_LANG < 201703L)
#error "include/castforge.hpp requires C++17 or later."
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "castforge.h"

namespace castforge {

inline constexpr uint32_t kAbiVersion = CASTFORGE_ABI_VERSION;

enum class DType : int32_t {
    I1 = CASTFORGE_DTYPE_I1,
    I4 = CASTFORGE_DTYPE_I4,
    I8 = CASTFORGE_DTYPE_I8,
    I16 = CASTFORGE_DTYPE_I16,
    I32 = CASTFORGE_DTYPE_I32,
    I64 = CASTFORGE_DTYPE_I64,
    U8 = CASTFORGE_DTYPE_U8,
    U16 = CASTFORGE_DTYPE_U16,
    U32 = CASTFORGE_DTYPE_U32,
    U64 = CASTFORGE_DTYPE_U64,
    F8E4M3FN = CASTFORGE_DTYPE_F8E4M3FN,
    F8E5M2 = CASTFORGE_DTYPE_F8E5M2,
    F16 = CASTFORGE_DTYPE_F16,
    BF16 = CASTFORGE_DTYPE_BF16,
    F32 = CASTFORGE_DTYPE_F32,
    F64 = CASTFORGE_DTYPE_F64,
    Index = CASTFORGE_DTYPE_INDEX,
    QuantUniform = CASTFORGE_DTYPE_QUANT_UNIFORM,
    U4 = CASTFORGE_DTYPE_U4,
};

constexpr CastForgeDType to_c_dtype(DType dtype) noexcept {
    return static_cast<CastForgeDType>(static_cast<int32_t>(dtype));
}

constexpr DType from_c_dtype(int32_t dtype) noexcept {
    return static_cast<DType>(dtype);
}

namespace detail {

template <typename T>
struct DTypeTraits;

template <>
struct DTypeTraits<bool> {
    static constexpr DType value = DType::I1;
};

template <>
struct DTypeTraits<int8_t> {
    static constexpr DType value = DType::I8;
};

template <>
struct DTypeTraits<int16_t> {
    static constexpr DType value = DType::I16;
};

template <>
struct DTypeTraits<int32_t> {
    static constexpr DType value = DType::I32;
};

template <>
struct DTypeTraits<int64_t> {
    static constexpr DType value = DType::I64;
};

template <>
struct DTypeTraits<uint8_t> {
    static constexpr DType value = DType::U8;
};

template <>
struct DTypeTraits<uint16_t> {
    static constexpr DType value = DType::U16;
};

template <>
struct DTypeTraits<uint32_t> {
    static constexpr DType value = DType::U32;
};

template <>
struct DTypeTraits<uint64_t> {
    static constexpr DType value = DType::U64;
};

template <>
struct DTypeTraits<float> {
    static constexpr DType value = DType::F32;
};

template <>
struct DTypeTraits<double> {
    static constexpr DType value = DType::F64;
};

template <typename T>
constexpr DType dtype_of() noexcept {
    return DTypeTraits<std::remove_cv_t<T>>::value;
}

class OptionalCString {
  public:
    explicit OptionalCString(std::optional<std::string_view> value) {
        if (value.has_value()) {
            storage_.emplace(*value);
        }
    }

    const char* c_str() const noexcept {
        return storage_.has_value() ? storage_->c_str() : nullptr;
    }

  private:
    std::optional<std::string> storage_;
};

struct StringDeleter {
    void operator()(char* ptr) const noexcept {
        castforge_free_string(ptr);
    }
};

struct SessionDeleter {
    void operator()(CastForgeSession* session) const noexcept {
        castforge_session_destroy(session);
    }
};

struct TensorListDeleter {
    size_t count = 0;

    TensorListDeleter() noexcept = default;
    explicit TensorListDeleter(size_t n) noexcept : count(n) {}
    TensorListDeleter(const TensorListDeleter&) noexcept = default;
    TensorListDeleter& operator=(const TensorListDeleter&) noexcept = default;

    TensorListDeleter(TensorListDeleter&& other) noexcept
        : count(std::exchange(other.count, 0)) {}

    TensorListDeleter& operator=(TensorListDeleter&& other) noexcept {
        if (this != &other) {
            count = std::exchange(other.count, 0);
        }
        return *this;
    }

    void operator()(CastForgeTensor* ptr) const noexcept {
        castforge_free_tensors(ptr, count);
    }
};

}  // namespace detail

/**
 * Exception thrown when a CastForge C ABI call returns a non-zero status code
 * (`CASTFORGE_ERR` or `CASTFORGE_ERR_PANIC`).
 */
class Error : public std::runtime_error {
  public:
    Error(int32_t code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    int32_t code() const noexcept {
        return code_;
    }

    bool is_panic() const noexcept {
        return code_ == CASTFORGE_ERR_PANIC;
    }

  private:
    int32_t code_;
};

/**
 * Move-only RAII wrapper for heap-allocated strings returned by CastForge FFI
 * functions (freed via `castforge_free_string`).
 */
class AllocatedString {
  public:
    AllocatedString() noexcept = default;

    explicit AllocatedString(char* ptr) noexcept : ptr_(ptr) {}

    AllocatedString(const AllocatedString&) = delete;
    AllocatedString& operator=(const AllocatedString&) = delete;

    AllocatedString(AllocatedString&&) noexcept = default;
    AllocatedString& operator=(AllocatedString&&) noexcept = default;
    ~AllocatedString() = default;

    const char* c_str() const noexcept {
        return ptr_ ? ptr_.get() : "";
    }

    const char* data() const noexcept {
        return ptr_.get();
    }

    char* get() noexcept {
        return ptr_.get();
    }

    const char* get() const noexcept {
        return ptr_.get();
    }

    std::string_view view() const noexcept {
        return ptr_ ? std::string_view(ptr_.get()) : std::string_view{};
    }

    std::string str() const {
        return std::string(view());
    }

    size_t size() const noexcept {
        return view().size();
    }

    bool empty() const noexcept {
        return size() == 0;
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(ptr_);
    }

    operator std::string_view() const noexcept {
        return view();
    }

    char* release() noexcept {
        return ptr_.release();
    }

    void reset(char* ptr = nullptr) noexcept {
        ptr_.reset(ptr);
    }

  private:
    std::unique_ptr<char, detail::StringDeleter> ptr_;
};

namespace detail {

inline void throw_if_error(int32_t rc, char* raw_error) {
    AllocatedString err(raw_error);
    if (rc == CASTFORGE_OK) {
        return;
    }
    std::string message = err
        ? err.str()
        : (rc == CASTFORGE_ERR_PANIC
               ? std::string("CastForge FFI panic")
               : std::string("CastForge FFI error"));
    err.reset();
    throw Error(rc, message);
}

}  // namespace detail

/**
 * Lightweight non-owning read-only view of a contiguous host tensor buffer
 * and its `int64_t` shape.
 */
class TensorView {
  public:
    TensorView() noexcept = default;

    TensorView(
        const void* data,
        size_t byte_len,
        const int64_t* shape,
        size_t rank,
        DType dtype
    ) noexcept
        : data_(static_cast<const uint8_t*>(data)),
          byte_len_(byte_len),
          shape_(shape),
          rank_(rank),
          dtype_(dtype) {}

    TensorView(
        const void* data,
        size_t byte_len,
        const std::vector<int64_t>& shape,
        DType dtype
    ) noexcept
        : TensorView(data, byte_len, shape.data(), shape.size(), dtype) {}

    explicit TensorView(const CastForgeTensor& raw) noexcept
        : data_(raw.data),
          byte_len_(raw.byte_len),
          shape_(raw.shape),
          rank_(raw.rank),
          dtype_(from_c_dtype(raw.dtype)) {}

    template <typename T>
    static TensorView from_typed(
        const T* data,
        size_t count,
        const int64_t* shape,
        size_t rank,
        DType dtype = detail::dtype_of<T>()
    ) noexcept {
        return TensorView(data, count * sizeof(T), shape, rank, dtype);
    }

    template <typename T>
    static TensorView from_typed(
        const std::vector<T>& data,
        const std::vector<int64_t>& shape,
        DType dtype = detail::dtype_of<T>()
    ) noexcept {
        return from_typed(data.data(), data.size(), shape.data(), shape.size(), dtype);
    }

    const uint8_t* data() const noexcept {
        return data_;
    }

    size_t byte_len() const noexcept {
        return byte_len_;
    }

    const int64_t* shape() const noexcept {
        return shape_;
    }

    size_t rank() const noexcept {
        return rank_;
    }

    DType dtype() const noexcept {
        return dtype_;
    }

    template <typename T>
    const T* data_as() const noexcept {
        return reinterpret_cast<const T*>(data_);
    }

    template <typename T>
    size_t element_count() const noexcept {
        return byte_len_ / sizeof(T);
    }

    CastForgeTensor to_c_tensor() const noexcept {
        CastForgeTensor raw{};
        raw.data = const_cast<uint8_t*>(data_);
        raw.byte_len = byte_len_;
        raw.shape = const_cast<int64_t*>(shape_);
        raw.rank = rank_;
        raw.dtype = static_cast<int32_t>(dtype_);
        return raw;
    }

  private:
    const uint8_t* data_ = nullptr;
    size_t byte_len_ = 0;
    const int64_t* shape_ = nullptr;
    size_t rank_ = 0;
    DType dtype_ = DType::F32;
};

/**
 * Lightweight non-owning writable view of a caller-owned contiguous host
 * tensor buffer and its `int64_t` shape for `Session::run_into`.
 */
class MutableTensorView {
  public:
    MutableTensorView() noexcept = default;

    MutableTensorView(
        void* data,
        size_t byte_len,
        const int64_t* shape,
        size_t rank,
        DType dtype
    ) noexcept
        : data_(static_cast<uint8_t*>(data)),
          byte_len_(byte_len),
          shape_(shape),
          rank_(rank),
          dtype_(dtype) {}

    MutableTensorView(
        void* data,
        size_t byte_len,
        const std::vector<int64_t>& shape,
        DType dtype
    ) noexcept
        : MutableTensorView(data, byte_len, shape.data(), shape.size(), dtype) {}

    template <typename T>
    static MutableTensorView from_typed(
        T* data,
        size_t count,
        const int64_t* shape,
        size_t rank,
        DType dtype = detail::dtype_of<T>()
    ) noexcept {
        return MutableTensorView(data, count * sizeof(T), shape, rank, dtype);
    }

    template <typename T>
    static MutableTensorView from_typed(
        std::vector<T>& data,
        const std::vector<int64_t>& shape,
        DType dtype = detail::dtype_of<T>()
    ) noexcept {
        return from_typed(data.data(), data.size(), shape.data(), shape.size(), dtype);
    }

    uint8_t* data() const noexcept {
        return data_;
    }

    size_t byte_len() const noexcept {
        return byte_len_;
    }

    const int64_t* shape() const noexcept {
        return shape_;
    }

    size_t rank() const noexcept {
        return rank_;
    }

    DType dtype() const noexcept {
        return dtype_;
    }

    template <typename T>
    T* data_as() const noexcept {
        return reinterpret_cast<T*>(data_);
    }

    template <typename T>
    size_t element_count() const noexcept {
        return byte_len_ / sizeof(T);
    }

    TensorView as_const() const noexcept {
        return TensorView(data_, byte_len_, shape_, rank_, dtype_);
    }

    CastForgeTensor to_c_tensor() const noexcept {
        CastForgeTensor raw{};
        raw.data = data_;
        raw.byte_len = byte_len_;
        raw.shape = const_cast<int64_t*>(shape_);
        raw.rank = rank_;
        raw.dtype = static_cast<int32_t>(dtype_);
        return raw;
    }

  private:
    uint8_t* data_ = nullptr;
    size_t byte_len_ = 0;
    const int64_t* shape_ = nullptr;
    size_t rank_ = 0;
    DType dtype_ = DType::F32;
};

/**
 * Move-only RAII container owning an output `CastForgeTensor` array returned
 * by `castforge_session_run` (freed via `castforge_free_tensors`).
 */
class TensorList {
  public:
    TensorList() noexcept = default;

    TensorList(CastForgeTensor* tensors, size_t count) noexcept
        : tensors_(tensors, detail::TensorListDeleter(tensors ? count : 0)) {}

    TensorList(const TensorList&) = delete;
    TensorList& operator=(const TensorList&) = delete;

    TensorList(TensorList&&) noexcept = default;
    TensorList& operator=(TensorList&&) noexcept = default;
    ~TensorList() = default;

    size_t size() const noexcept {
        return tensors_ ? tensors_.get_deleter().count : 0;
    }

    bool empty() const noexcept {
        return size() == 0;
    }

    const CastForgeTensor* data() const noexcept {
        return tensors_.get();
    }

    CastForgeTensor* data() noexcept {
        return tensors_.get();
    }

    TensorView operator[](size_t index) const noexcept {
        return TensorView(tensors_.get()[index]);
    }

    TensorView at(size_t index) const {
        if (index >= size()) {
            throw std::out_of_range("castforge::TensorList index out of range");
        }
        return TensorView(tensors_.get()[index]);
    }

    const CastForgeTensor& raw(size_t index) const {
        if (index >= size()) {
            throw std::out_of_range("castforge::TensorList index out of range");
        }
        return tensors_.get()[index];
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(tensors_);
    }

    CastForgeTensor* release() noexcept {
        tensors_.get_deleter().count = 0;
        return tensors_.release();
    }

    void reset(CastForgeTensor* tensors = nullptr, size_t count = 0) noexcept {
        tensors_.reset(tensors);
        tensors_.get_deleter().count = tensors ? count : 0;
    }

  private:
    std::unique_ptr<CastForgeTensor, detail::TensorListDeleter> tensors_;
};

/**
 * Result returned by `optimize_mlir`, pairing the optimized MLIR module with
 * optional pass telemetry JSON.
 */
struct OptimizeResult {
    AllocatedString mlir;
    AllocatedString telemetry_json;
};

/**
 * Returns the C ABI version number (matches `kAbiVersion`).
 */
inline uint32_t abi_version() noexcept {
    return castforge_abi_version();
}

/**
 * Returns the static CastForge library version string (e.g., "1.0.0").
 */
inline std::string_view version() noexcept {
    const char* ver = castforge_version();
    return ver ? std::string_view(ver) : std::string_view{};
}

/**
 * Optimizes an MLIR text string using `pipeline_spec` (e.g., "O2", "cse,dce").
 * When `collect_telemetry` is false, `telemetry_json` is left empty.
 */
inline OptimizeResult optimize_mlir(
    std::string_view input_mlir,
    std::string_view pipeline_spec,
    bool collect_telemetry = true
) {
    std::string input_str(input_mlir);
    std::string pipeline_str(pipeline_spec);
    char* raw_mlir = nullptr;
    char* raw_telemetry = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_optimize_mlir(
        input_str.c_str(),
        pipeline_str.c_str(),
        &raw_mlir,
        collect_telemetry ? &raw_telemetry : nullptr,
        &raw_error
    );

    OptimizeResult result{
        AllocatedString(raw_mlir),
        AllocatedString(raw_telemetry),
    };
    detail::throw_if_error(rc, raw_error);
    return result;
}

/**
 * Compiles an MLIR text string through optional `pipeline_spec` and emits
 * target code for `target_name`.
 */
inline AllocatedString compile_mlir(
    std::string_view input_mlir,
    std::optional<std::string_view> pipeline_spec,
    std::string_view target_name
) {
    std::string input_str(input_mlir);
    std::string pipeline_str(pipeline_spec.value_or(""));
    std::string target_str(target_name);
    char* raw_code = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_compile_mlir(
        input_str.c_str(),
        pipeline_str.c_str(),
        target_str.c_str(),
        &raw_code,
        &raw_error
    );

    AllocatedString code(raw_code);
    detail::throw_if_error(rc, raw_error);
    return code;
}

/**
 * Compiles an MLIR text string with optional `pipeline_spec`, JSON
 * `TargetConfig` overrides (`config_json`), and `weights_path`.
 */
inline AllocatedString compile_mlir_with_config(
    std::string_view input_mlir,
    std::optional<std::string_view> pipeline_spec,
    std::string_view target_name,
    std::optional<std::string_view> config_json = std::nullopt,
    std::optional<std::string_view> weights_path = std::nullopt
) {
    std::string input_str(input_mlir);
    detail::OptionalCString pipeline_str(pipeline_spec);
    std::string target_str(target_name);
    detail::OptionalCString config_str(config_json);
    detail::OptionalCString weights_str(weights_path);
    char* raw_code = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_compile_mlir_with_config(
        input_str.c_str(),
        pipeline_str.c_str(),
        target_str.c_str(),
        config_str.c_str(),
        weights_str.c_str(),
        &raw_code,
        &raw_error
    );

    AllocatedString code(raw_code);
    detail::throw_if_error(rc, raw_error);
    return code;
}

/**
 * Imports a model file or directory and returns the resulting MLIR text.
 */
inline AllocatedString import_model(
    std::string_view input_path,
    std::optional<std::string_view> format = std::nullopt,
    std::optional<std::string_view> pipeline_spec = std::nullopt,
    std::optional<std::string_view> save_weights_path = std::nullopt
) {
    std::string path_str(input_path);
    detail::OptionalCString format_str(format);
    detail::OptionalCString pipeline_str(pipeline_spec);
    detail::OptionalCString save_weights_str(save_weights_path);
    char* raw_mlir = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_import_model(
        path_str.c_str(),
        format_str.c_str(),
        pipeline_str.c_str(),
        save_weights_str.c_str(),
        &raw_mlir,
        &raw_error
    );

    AllocatedString mlir(raw_mlir);
    detail::throw_if_error(rc, raw_error);
    return mlir;
}

/**
 * Exports an MLIR module to `output_path` in the requested or auto-detected
 * format.
 */
inline void export_model(
    std::string_view input_mlir,
    std::string_view output_path,
    std::optional<std::string_view> format = std::nullopt,
    std::optional<std::string_view> pipeline_spec = std::nullopt,
    std::optional<std::string_view> weights_path = std::nullopt
) {
    std::string input_str(input_mlir);
    std::string output_str(output_path);
    detail::OptionalCString format_str(format);
    detail::OptionalCString pipeline_str(pipeline_spec);
    detail::OptionalCString weights_str(weights_path);
    char* raw_error = nullptr;

    int32_t rc = castforge_export_model(
        input_str.c_str(),
        output_str.c_str(),
        format_str.c_str(),
        pipeline_str.c_str(),
        weights_str.c_str(),
        &raw_error
    );

    detail::throw_if_error(rc, raw_error);
}

/**
 * Exports an MLIR module to `output_path` with optional JSON export options.
 */
inline void export_model_with_options(
    std::string_view input_mlir,
    std::string_view output_path,
    std::optional<std::string_view> format = std::nullopt,
    std::optional<std::string_view> pipeline_spec = std::nullopt,
    std::optional<std::string_view> weights_path = std::nullopt,
    std::optional<std::string_view> options_json = std::nullopt
) {
    std::string input_str(input_mlir);
    std::string output_str(output_path);
    detail::OptionalCString format_str(format);
    detail::OptionalCString pipeline_str(pipeline_spec);
    detail::OptionalCString weights_str(weights_path);
    detail::OptionalCString options_str(options_json);
    char* raw_error = nullptr;

    int32_t rc = castforge_export_model_with_options(
        input_str.c_str(),
        output_str.c_str(),
        format_str.c_str(),
        pipeline_str.c_str(),
        weights_str.c_str(),
        options_str.c_str(),
        &raw_error
    );

    detail::throw_if_error(rc, raw_error);
}

/**
 * Inspects an MLIR module and returns the JSON-serialized
 * `ModuleInspectionReport`.
 */
inline AllocatedString inspect_mlir(
    std::string_view input_mlir,
    std::optional<std::string_view> pipeline_spec = std::nullopt,
    std::optional<std::string_view> weights_path = std::nullopt
) {
    std::string input_str(input_mlir);
    detail::OptionalCString pipeline_str(pipeline_spec);
    detail::OptionalCString weights_str(weights_path);
    char* raw_report = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_inspect_mlir(
        input_str.c_str(),
        pipeline_str.c_str(),
        weights_str.c_str(),
        &raw_report,
        &raw_error
    );

    AllocatedString report(raw_report);
    detail::throw_if_error(rc, raw_error);
    return report;
}

/**
 * Evaluates an MLIR module with the reference interpreter and returns JSON
 * `{"function", "inputs", "outputs"}`.
 */
inline AllocatedString run_mlir(
    std::string_view input_mlir,
    std::optional<std::string_view> func_name = std::nullopt,
    std::optional<std::string_view> inputs_json = std::nullopt,
    std::optional<std::string_view> weights_path = std::nullopt
) {
    std::string input_str(input_mlir);
    detail::OptionalCString func_str(func_name);
    detail::OptionalCString inputs_str(inputs_json);
    detail::OptionalCString weights_str(weights_path);
    char* raw_result = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_run_mlir(
        input_str.c_str(),
        func_str.c_str(),
        inputs_str.c_str(),
        weights_str.c_str(),
        &raw_result,
        &raw_error
    );

    AllocatedString result(raw_result);
    detail::throw_if_error(rc, raw_error);
    return result;
}

/**
 * Enumerates live host `wgpu` GPU and software compute adapters as JSON
 * (`{"devices": [...]}`). Requires `castforge-capi` built with `gpu-wgpu`.
 */
inline AllocatedString list_devices() {
    char* raw_devices = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_list_devices(&raw_devices, &raw_error);

    AllocatedString devices(raw_devices);
    detail::throw_if_error(rc, raw_error);
    return devices;
}

/**
 * Move-only RAII wrapper for `CastForgeSession` (destroyed via
 * `castforge_session_destroy`).
 */
class Session {
  public:
    Session() noexcept = default;

    explicit Session(CastForgeSession* handle) noexcept : handle_(handle) {}

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Session(Session&&) noexcept = default;
    Session& operator=(Session&&) noexcept = default;
    ~Session() = default;

    /**
     * Wraps `castforge_session_create`.
     */
    static Session create(
        std::string_view input_mlir,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt,
        std::optional<std::string_view> config_json = std::nullopt
    ) {
        std::string input_str(input_mlir);
        detail::OptionalCString func_str(func_name);
        detail::OptionalCString pipeline_str(pipeline_spec);
        detail::OptionalCString weights_str(weights_path);
        detail::OptionalCString config_str(config_json);
        CastForgeSession* raw_session = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_create(
            input_str.c_str(),
            func_str.c_str(),
            pipeline_str.c_str(),
            weights_str.c_str(),
            config_str.c_str(),
            &raw_session,
            &raw_error
        );

        Session session(raw_session);
        detail::throw_if_error(rc, raw_error);
        return session;
    }

    /**
     * Wraps `castforge_session_create_from_file`.
     */
    static Session create_from_file(
        std::string_view input_path,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt,
        std::optional<std::string_view> config_json = std::nullopt
    ) {
        std::string path_str(input_path);
        detail::OptionalCString format_str(format);
        detail::OptionalCString func_str(func_name);
        detail::OptionalCString pipeline_str(pipeline_spec);
        detail::OptionalCString weights_str(weights_path);
        detail::OptionalCString config_str(config_json);
        CastForgeSession* raw_session = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_create_from_file(
            path_str.c_str(),
            format_str.c_str(),
            func_str.c_str(),
            pipeline_str.c_str(),
            weights_str.c_str(),
            config_str.c_str(),
            &raw_session,
            &raw_error
        );

        Session session(raw_session);
        detail::throw_if_error(rc, raw_error);
        return session;
    }

    /**
     * Wraps `castforge_session_create_from_bytes`.
     */
    static Session create_from_bytes(
        const uint8_t* data,
        size_t data_len,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt,
        std::optional<std::string_view> config_json = std::nullopt
    ) {
        detail::OptionalCString format_str(format);
        detail::OptionalCString func_str(func_name);
        detail::OptionalCString pipeline_str(pipeline_spec);
        detail::OptionalCString weights_str(weights_path);
        detail::OptionalCString config_str(config_json);
        CastForgeSession* raw_session = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_create_from_bytes(
            data,
            data_len,
            format_str.c_str(),
            func_str.c_str(),
            pipeline_str.c_str(),
            weights_str.c_str(),
            config_str.c_str(),
            &raw_session,
            &raw_error
        );

        Session session(raw_session);
        detail::throw_if_error(rc, raw_error);
        return session;
    }

    /**
     * Convenience overload of `create_from_bytes` accepting a byte vector.
     */
    static Session create_from_bytes(
        const std::vector<uint8_t>& bytes,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt,
        std::optional<std::string_view> config_json = std::nullopt
    ) {
        return create_from_bytes(
            bytes.data(),
            bytes.size(),
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json
        );
    }

    /**
     * Wraps `castforge_session_create_from_lib`.
     */
    static Session create_from_lib(
        std::string_view lib_path,
        std::optional<std::string_view> metadata_path = std::nullopt
    ) {
        std::string lib_str(lib_path);
        detail::OptionalCString metadata_str(metadata_path);
        CastForgeSession* raw_session = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_create_from_lib(
            lib_str.c_str(),
            metadata_str.c_str(),
            &raw_session,
            &raw_error
        );

        Session session(raw_session);
        detail::throw_if_error(rc, raw_error);
        return session;
    }

    /**
     * Wraps `castforge_session_create_from_lib_with_config`.
     */
    static Session create_from_lib_with_config(
        std::string_view lib_path,
        std::optional<std::string_view> metadata_path = std::nullopt,
        std::optional<std::string_view> config_json = std::nullopt
    ) {
        std::string lib_str(lib_path);
        detail::OptionalCString metadata_str(metadata_path);
        detail::OptionalCString config_str(config_json);
        CastForgeSession* raw_session = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_create_from_lib_with_config(
            lib_str.c_str(),
            metadata_str.c_str(),
            config_str.c_str(),
            &raw_session,
            &raw_error
        );

        Session session(raw_session);
        detail::throw_if_error(rc, raw_error);
        return session;
    }

    /**
     * Wraps `castforge_session_metadata`.
     */
    AllocatedString metadata() const {
        char* raw_metadata = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_metadata(handle_.get(), &raw_metadata, &raw_error);

        AllocatedString meta(raw_metadata);
        detail::throw_if_error(rc, raw_error);
        return meta;
    }

    /**
     * Wraps `castforge_session_end_profiling`.
     */
    AllocatedString end_profiling() const {
        char* raw_path = nullptr;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_end_profiling(handle_.get(), &raw_path, &raw_error);

        AllocatedString path(raw_path);
        detail::throw_if_error(rc, raw_error);
        return path;
    }

    /**
     * Wraps `castforge_session_run` with a raw array of `TensorView` inputs.
     */
    TensorList run(const TensorView* inputs, size_t num_inputs) const {
        std::vector<CastForgeTensor> c_inputs;
        c_inputs.reserve(num_inputs);
        for (size_t i = 0; i < num_inputs; ++i) {
            c_inputs.push_back(inputs[i].to_c_tensor());
        }

        CastForgeTensor* raw_outputs = nullptr;
        size_t num_outputs = 0;
        char* raw_error = nullptr;

        int32_t rc = castforge_session_run(
            handle_.get(),
            c_inputs.empty() ? nullptr : c_inputs.data(),
            c_inputs.size(),
            &raw_outputs,
            &num_outputs,
            &raw_error
        );

        TensorList outputs(raw_outputs, num_outputs);
        detail::throw_if_error(rc, raw_error);
        return outputs;
    }

    /**
     * Wraps `castforge_session_run` with a vector of `TensorView` inputs.
     */
    TensorList run(const std::vector<TensorView>& inputs) const {
        return run(inputs.data(), inputs.size());
    }

    /**
     * Wraps `castforge_session_run_into` with raw arrays of input/output views.
     */
    void run_into(
        const TensorView* inputs,
        size_t num_inputs,
        const MutableTensorView* outputs,
        size_t num_outputs
    ) const {
        std::vector<CastForgeTensor> c_inputs;
        c_inputs.reserve(num_inputs);
        for (size_t i = 0; i < num_inputs; ++i) {
            c_inputs.push_back(inputs[i].to_c_tensor());
        }

        std::vector<CastForgeTensor> c_outputs;
        c_outputs.reserve(num_outputs);
        for (size_t i = 0; i < num_outputs; ++i) {
            c_outputs.push_back(outputs[i].to_c_tensor());
        }

        char* raw_error = nullptr;
        int32_t rc = castforge_session_run_into(
            handle_.get(),
            c_inputs.empty() ? nullptr : c_inputs.data(),
            c_inputs.size(),
            c_outputs.empty() ? nullptr : c_outputs.data(),
            c_outputs.size(),
            &raw_error
        );

        detail::throw_if_error(rc, raw_error);
    }

    /**
     * Wraps `castforge_session_run_into` with vectors of input/output views.
     */
    void run_into(
        const std::vector<TensorView>& inputs,
        const std::vector<MutableTensorView>& outputs
    ) const {
        run_into(inputs.data(), inputs.size(), outputs.data(), outputs.size());
    }

    CastForgeSession* get() noexcept {
        return handle_.get();
    }

    const CastForgeSession* get() const noexcept {
        return handle_.get();
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(handle_);
    }

    CastForgeSession* release() noexcept {
        return handle_.release();
    }

    void reset(CastForgeSession* handle = nullptr) noexcept {
        handle_.reset(handle);
    }

  private:
    std::unique_ptr<CastForgeSession, detail::SessionDeleter> handle_;
};

}  // namespace castforge

#endif  // CASTFORGE_HPP
