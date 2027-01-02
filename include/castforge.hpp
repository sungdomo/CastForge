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
#include <iterator>
#include <map>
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

enum class Status : int32_t {
    Ok = CASTFORGE_OK,
    Err = CASTFORGE_ERR,
    Panic = CASTFORGE_ERR_PANIC,
    InvalidArgument = CASTFORGE_ERR_INVALID_ARGUMENT,
    NotFound = CASTFORGE_ERR_NOT_FOUND,
    InvalidModel = CASTFORGE_ERR_INVALID_MODEL,
    Unsupported = CASTFORGE_ERR_UNSUPPORTED,
    IO = CASTFORGE_ERR_IO,
    Compile = CASTFORGE_ERR_COMPILE,
    Runtime = CASTFORGE_ERR_RUNTIME,
    Device = CASTFORGE_ERR_DEVICE,
    InvalidState = CASTFORGE_ERR_INVALID_STATE,
};

constexpr CastForgeStatus to_c_status(Status status) noexcept {
    return static_cast<CastForgeStatus>(static_cast<int32_t>(status));
}

constexpr Status from_c_status(int32_t status) noexcept {
    return static_cast<Status>(status);
}

/**
 * Returns the thread-local `Status` code from the latest FFI call on the
 * current thread (`Status::Ok` if the latest call succeeded or none failed).
 */
inline Status last_error_code() noexcept {
    return from_c_status(castforge_last_error_code());
}

/**
 * Returns the static ASCII status name for a raw `CastForgeStatus` code
 * (e.g., `"CASTFORGE_OK"`, `"CASTFORGE_ERR_NOT_FOUND"`, or
 * `"CASTFORGE_ERR_UNKNOWN"` for unrecognized codes).
 */
inline std::string_view status_name(int32_t status_code) noexcept {
    const char* name = castforge_status_name(status_code);
    return name ? std::string_view(name) : std::string_view("CASTFORGE_ERR_UNKNOWN");
}

/**
 * Returns the static ASCII status name for a typed `Status` value.
 */
inline std::string_view status_name(Status status) noexcept {
    return status_name(static_cast<int32_t>(status));
}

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
 * Exception thrown when a CastForge C ABI call returns a non-zero status code.
 */
class Error : public std::runtime_error {
  public:
    Error(int32_t code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    Error(Status status, const std::string& message)
        : std::runtime_error(message), code_(static_cast<int32_t>(status)) {}

    int32_t code() const noexcept {
        return code_;
    }

    Status status() const noexcept {
        return from_c_status(code_);
    }

    std::string_view status_name() const noexcept {
        return castforge::status_name(code_);
    }

    bool is_panic() const noexcept {
        return code_ == CASTFORGE_ERR_PANIC;
    }

  private:
    int32_t code_;
};

/**
 * Raised on invalid arguments, null/aliasing pointers, or malformed configuration.
 */
class InvalidArgumentError : public Error {
  public:
    explicit InvalidArgumentError(const std::string& message)
        : Error(Status::InvalidArgument, message) {}
};

/**
 * Raised when a model, weight, library, or target function cannot be found.
 */
class NotFoundError : public Error {
  public:
    explicit NotFoundError(const std::string& message)
        : Error(Status::NotFound, message) {}
};

/**
 * Raised on MLIR parse/verify errors or invalid/corrupt model payloads.
 */
class InvalidModelError : public Error {
  public:
    explicit InvalidModelError(const std::string& message)
        : Error(Status::InvalidModel, message) {}
};

/**
 * Raised for unsupported formats, dtypes, targets, features, or host environments.
 */
class UnsupportedError : public Error {
  public:
    explicit UnsupportedError(const std::string& message)
        : Error(Status::Unsupported, message) {}
};

/**
 * Raised on non-ENOENT filesystem, permission, or library-loading I/O failures.
 */
class IOError : public Error {
  public:
    explicit IOError(const std::string& message)
        : Error(Status::IO, message) {}
};

/**
 * Raised when optimization passes, codegen, or native compilation fails.
 */
class CompileError : public Error {
  public:
    explicit CompileError(const std::string& message)
        : Error(Status::Compile, message) {}
};

/**
 * Raised on interpreter, native execution, or profiling runtime failures.
 */
class RuntimeError : public Error {
  public:
    explicit RuntimeError(const std::string& message)
        : Error(Status::Runtime, message) {}
};

/**
 * Raised on GPU/accelerator adapter discovery or device execution failures.
 */
class DeviceError : public Error {
  public:
    explicit DeviceError(const std::string& message)
        : Error(Status::Device, message) {}
};

/**
 * Raised when using a closed handle or invalid lifecycle state.
 */
class InvalidStateError : public Error {
  public:
    explicit InvalidStateError(const std::string& message)
        : Error(Status::InvalidState, message) {}
};

/**
 * Raised when an internal panic is caught across the C FFI boundary.
 */
class PanicError : public Error {
  public:
    explicit PanicError(const std::string& message)
        : Error(Status::Panic, message) {}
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
    std::string message = err ? err.str() : std::string(status_name(rc));
    err.reset();
    switch (rc) {
        case CASTFORGE_ERR_PANIC:
            throw PanicError(message);
        case CASTFORGE_ERR_INVALID_ARGUMENT:
            throw InvalidArgumentError(message);
        case CASTFORGE_ERR_NOT_FOUND:
            throw NotFoundError(message);
        case CASTFORGE_ERR_INVALID_MODEL:
            throw InvalidModelError(message);
        case CASTFORGE_ERR_UNSUPPORTED:
            throw UnsupportedError(message);
        case CASTFORGE_ERR_IO:
            throw IOError(message);
        case CASTFORGE_ERR_COMPILE:
            throw CompileError(message);
        case CASTFORGE_ERR_RUNTIME:
            throw RuntimeError(message);
        case CASTFORGE_ERR_DEVICE:
            throw DeviceError(message);
        case CASTFORGE_ERR_INVALID_STATE:
            throw InvalidStateError(message);
        default:
            throw Error(rc, message);
    }
}

inline void append_json_string(std::string& out, std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (char ch : value) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"':
                out.append("\\\"");
                break;
            case '\\':
                out.append("\\\\");
                break;
            case '\b':
                out.append("\\b");
                break;
            case '\f':
                out.append("\\f");
                break;
            case '\n':
                out.append("\\n");
                break;
            case '\r':
                out.append("\\r");
                break;
            case '\t':
                out.append("\\t");
                break;
            default:
                if (uc < 0x20U) {
                    out.append("\\u00");
                    out.push_back(kHex[(uc >> 4U) & 0x0FU]);
                    out.push_back(kHex[uc & 0x0FU]);
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
}

inline bool is_json_whitespace(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

inline void skip_json_whitespace(std::string_view json, size_t& pos) noexcept {
    while (pos < json.size() && is_json_whitespace(json[pos])) {
        ++pos;
    }
}

inline int hex_digit_value(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
        return 10 + (ch - 'A');
    }
    return -1;
}

inline uint32_t parse_json_hex4(std::string_view json, size_t& pos) {
    if (pos + 4 > json.size()) {
        throw RuntimeError("Invalid JSON string array: truncated \\uXXXX escape");
    }
    uint32_t code = 0;
    for (size_t i = 0; i < 4; ++i) {
        const int digit = hex_digit_value(json[pos + i]);
        if (digit < 0) {
            throw RuntimeError("Invalid JSON string array: invalid hex digit in \\uXXXX");
        }
        code = (code << 4U) | static_cast<uint32_t>(digit);
    }
    pos += 4;
    return code;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

inline std::string parse_json_string(std::string_view json, size_t& pos) {
    if (pos >= json.size() || json[pos] != '"') {
        throw RuntimeError("Invalid JSON string array: expected string element");
    }
    ++pos;
    std::string out;
    while (pos < json.size()) {
        const char ch = json[pos++];
        if (ch == '"') {
            return out;
        }
        if (static_cast<unsigned char>(ch) < 0x20U) {
            throw RuntimeError("Invalid JSON string array: unescaped control character");
        }
        if (ch != '\\') {
            out.push_back(ch);
            continue;
        }
        if (pos >= json.size()) {
            throw RuntimeError("Invalid JSON string array: unterminated escape sequence");
        }
        const char esc = json[pos++];
        switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                uint32_t cp = parse_json_hex4(json, pos);
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    if (pos + 2 > json.size() || json[pos] != '\\' || json[pos + 1] != 'u') {
                        throw RuntimeError("Invalid JSON string array: unpaired high surrogate");
                    }
                    pos += 2;
                    const uint32_t low = parse_json_hex4(json, pos);
                    if (low < 0xDC00U || low > 0xDFFFU) {
                        throw RuntimeError("Invalid JSON string array: invalid low surrogate");
                    }
                    cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                    throw RuntimeError("Invalid JSON string array: unexpected low surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default:
                throw RuntimeError("Invalid JSON string array: unsupported escape sequence");
        }
    }
    throw RuntimeError("Invalid JSON string array: unterminated string");
}

inline std::vector<std::string> parse_json_string_array(std::string_view json) {
    size_t pos = 0;
    skip_json_whitespace(json, pos);
    if (pos >= json.size() || json[pos] != '[') {
        throw RuntimeError("Invalid `castforge_available_providers` payload: expected JSON array");
    }
    ++pos;
    skip_json_whitespace(json, pos);

    std::vector<std::string> items;
    if (pos < json.size() && json[pos] == ']') {
        ++pos;
        skip_json_whitespace(json, pos);
        if (pos != json.size()) {
            throw RuntimeError(
                "Invalid `castforge_available_providers` payload: trailing characters"
            );
        }
        return items;
    }

    while (true) {
        items.push_back(parse_json_string(json, pos));
        skip_json_whitespace(json, pos);
        if (pos >= json.size()) {
            throw RuntimeError("Invalid `castforge_available_providers` payload: unterminated");
        }
        if (json[pos] == ',') {
            ++pos;
            skip_json_whitespace(json, pos);
            continue;
        }
        if (json[pos] == ']') {
            ++pos;
            skip_json_whitespace(json, pos);
            if (pos != json.size()) {
                throw RuntimeError(
                    "Invalid `castforge_available_providers` payload: trailing characters"
                );
            }
            return items;
        }
        throw RuntimeError("Invalid `castforge_available_providers` payload: expected ',' or ']'");
    }
}

inline std::string_view trim_ascii_whitespace(std::string_view value) noexcept {
    size_t start = 0;
    while (start < value.size() && is_json_whitespace(value[start])) {
        ++start;
    }
    size_t end = value.size();
    while (end > start && is_json_whitespace(value[end - 1])) {
        --end;
    }
    return value.substr(start, end - start);
}

inline bool is_non_default_execution_mode(std::string_view mode) {
    const std::string_view trimmed = trim_ascii_whitespace(mode);
    std::string lower;
    lower.reserve(trimmed.size());
    for (char ch : trimmed) {
        if (ch >= 'A' && ch <= 'Z') {
            lower.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            lower.push_back(ch);
        }
    }
    return !lower.empty() && lower != "interpreter" && lower != "eval" && lower != "reference";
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
    class Iterator {
      public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = TensorView;
        using difference_type = std::ptrdiff_t;
        using reference = TensorView;

        class ArrowProxy {
          public:
            explicit ArrowProxy(TensorView view) noexcept : view_(view) {}

            const TensorView* operator->() const noexcept {
                return &view_;
            }

          private:
            TensorView view_;
        };

        using pointer = ArrowProxy;

        Iterator() noexcept = default;
        explicit Iterator(const CastForgeTensor* ptr) noexcept : ptr_(ptr) {}

        reference operator*() const noexcept {
            return TensorView(*ptr_);
        }

        pointer operator->() const noexcept {
            return ArrowProxy(TensorView(*ptr_));
        }

        reference operator[](difference_type n) const noexcept {
            return TensorView(ptr_[n]);
        }

        Iterator& operator++() noexcept {
            ++ptr_;
            return *this;
        }

        Iterator operator++(int) noexcept {
            Iterator tmp(*this);
            ++ptr_;
            return tmp;
        }

        Iterator& operator--() noexcept {
            --ptr_;
            return *this;
        }

        Iterator operator--(int) noexcept {
            Iterator tmp(*this);
            --ptr_;
            return tmp;
        }

        Iterator& operator+=(difference_type n) noexcept {
            ptr_ += n;
            return *this;
        }

        Iterator& operator-=(difference_type n) noexcept {
            ptr_ -= n;
            return *this;
        }

        friend Iterator operator+(Iterator it, difference_type n) noexcept {
            return it += n;
        }

        friend Iterator operator+(difference_type n, Iterator it) noexcept {
            return it += n;
        }

        friend Iterator operator-(Iterator it, difference_type n) noexcept {
            return it -= n;
        }

        friend difference_type operator-(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ - rhs.ptr_;
        }

        friend bool operator==(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ == rhs.ptr_;
        }

        friend bool operator!=(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ != rhs.ptr_;
        }

        friend bool operator<(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ < rhs.ptr_;
        }

        friend bool operator<=(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ <= rhs.ptr_;
        }

        friend bool operator>(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ > rhs.ptr_;
        }

        friend bool operator>=(Iterator lhs, Iterator rhs) noexcept {
            return lhs.ptr_ >= rhs.ptr_;
        }

      private:
        const CastForgeTensor* ptr_ = nullptr;
    };

    using value_type = TensorView;
    using size_type = size_t;
    using difference_type = std::ptrdiff_t;
    using reference = TensorView;
    using const_reference = TensorView;
    using iterator = Iterator;
    using const_iterator = Iterator;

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

    const_iterator begin() const noexcept {
        return const_iterator(tensors_.get());
    }

    const_iterator end() const noexcept {
        return const_iterator(tensors_ ? tensors_.get() + size() : nullptr);
    }

    const_iterator cbegin() const noexcept {
        return begin();
    }

    const_iterator cend() const noexcept {
        return end();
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
 * Enumerates available execution providers on this host as a raw JSON string
 * array (e.g., `["wgpu","compiled","interpreter"]`). Never fails with a
 * missing-feature error when `gpu-wgpu` is disabled.
 */
inline AllocatedString available_providers_json() {
    char* raw_providers = nullptr;
    char* raw_error = nullptr;

    int32_t rc = castforge_available_providers(&raw_providers, &raw_error);

    AllocatedString providers(raw_providers);
    detail::throw_if_error(rc, raw_error);
    return providers;
}

/**
 * Enumerates available execution providers on this host in priority order.
 * Always includes `"interpreter"` even when `castforge-capi` is built without
 * `gpu-wgpu`.
 */
inline std::vector<std::string> available_providers() {
    const AllocatedString raw_json = available_providers_json();
    return detail::parse_json_string_array(raw_json.view());
}

/**
 * Typed session configuration builder serialized to `config_json` for
 * `Session::create*` overloads. Unset fields (`std::nullopt`) are omitted so
 * CastForge applies its defaults.
 */
struct SessionOptions {
    std::optional<std::string> execution_mode;
    std::optional<std::vector<std::string>> providers;
    std::optional<std::string> arch;
    std::optional<size_t> intra_op_num_threads;
    std::optional<std::string> cache_dir;
    std::optional<bool> no_cache;
    std::optional<std::string> device;
    std::optional<bool> allow_cpu_fallback;
    std::optional<bool> allow_lossy_narrowing;
    std::optional<std::map<std::string, int64_t>> free_dim_overrides;
    std::optional<size_t> shape_cache_size;
    std::optional<bool> enable_profiling;
    std::optional<std::string> profile_file_prefix;
    std::optional<size_t> profile_max_spans;

    bool empty() const noexcept {
        return !execution_mode.has_value() && !providers.has_value() && !arch.has_value() &&
               !intra_op_num_threads.has_value() && !cache_dir.has_value() &&
               !no_cache.has_value() && !device.has_value() && !allow_cpu_fallback.has_value() &&
               !allow_lossy_narrowing.has_value() && !free_dim_overrides.has_value() &&
               !shape_cache_size.has_value() && !enable_profiling.has_value() &&
               !profile_file_prefix.has_value() && !profile_max_spans.has_value();
    }

    /**
     * Serializes configured fields into a `config_json` object string.
     * Throws `InvalidArgumentError` on conflicting options (`execution_mode`
     * with `providers`, or `no_cache = true` with a non-empty `cache_dir`).
     */
    std::string to_json() const {
        if (providers.has_value() && execution_mode.has_value() &&
            detail::is_non_default_execution_mode(*execution_mode)) {
            throw InvalidArgumentError(
                "Invalid session config: non-default `execution_mode` (`" + *execution_mode +
                "`) and `providers` cannot both be set"
            );
        }
        if (no_cache.value_or(false) && cache_dir.has_value() &&
            !detail::trim_ascii_whitespace(*cache_dir).empty()) {
            throw InvalidArgumentError(
                "Invalid session config: `no_cache` and `cache_dir` cannot both be set"
            );
        }

        std::string out;
        out.push_back('{');
        bool first = true;
        auto append_key = [&](std::string_view key) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            detail::append_json_string(out, key);
            out.push_back(':');
        };

        if (arch.has_value()) {
            append_key("arch");
            detail::append_json_string(out, *arch);
        }
        if (intra_op_num_threads.has_value()) {
            append_key("intra_op_num_threads");
            out.append(std::to_string(*intra_op_num_threads));
        }
        if (cache_dir.has_value()) {
            append_key("cache_dir");
            detail::append_json_string(out, *cache_dir);
        }
        if (no_cache.has_value()) {
            append_key("no_cache");
            out.append(*no_cache ? "true" : "false");
        }
        if (device.has_value()) {
            append_key("device");
            detail::append_json_string(out, *device);
        }
        if (allow_cpu_fallback.has_value()) {
            append_key("allow_cpu_fallback");
            out.append(*allow_cpu_fallback ? "true" : "false");
        }
        if (allow_lossy_narrowing.has_value()) {
            append_key("allow_lossy_narrowing");
            out.append(*allow_lossy_narrowing ? "true" : "false");
        }
        if (free_dim_overrides.has_value()) {
            append_key("free_dim_overrides");
            out.push_back('{');
            bool first_dim = true;
            for (const auto& entry : *free_dim_overrides) {
                if (!first_dim) {
                    out.push_back(',');
                }
                first_dim = false;
                detail::append_json_string(out, entry.first);
                out.push_back(':');
                out.append(std::to_string(entry.second));
            }
            out.push_back('}');
        }
        if (shape_cache_size.has_value()) {
            append_key("shape_cache_size");
            out.append(std::to_string(*shape_cache_size));
        }
        if (enable_profiling.has_value()) {
            append_key("enable_profiling");
            out.append(*enable_profiling ? "true" : "false");
        }
        if (profile_file_prefix.has_value()) {
            append_key("profile_file_prefix");
            detail::append_json_string(out, *profile_file_prefix);
        }
        if (profile_max_spans.has_value()) {
            append_key("profile_max_spans");
            out.append(std::to_string(*profile_max_spans));
        }
        if (providers.has_value()) {
            append_key("providers");
            out.push_back('[');
            for (size_t i = 0; i < providers->size(); ++i) {
                if (i > 0) {
                    out.push_back(',');
                }
                detail::append_json_string(out, (*providers)[i]);
            }
            out.push_back(']');
        } else if (execution_mode.has_value()) {
            append_key("execution_mode");
            detail::append_json_string(out, *execution_mode);
        }

        out.push_back('}');
        return out;
    }
};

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
     * Wraps `castforge_session_create` with typed `SessionOptions`.
     */
    static Session create(
        std::string_view input_mlir,
        const SessionOptions& options,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt
    ) {
        const std::string config_json = options.to_json();
        return create(input_mlir, func_name, pipeline_spec, weights_path, config_json);
    }

    /**
     * Positional overload of `create` accepting typed `SessionOptions`.
     */
    static Session create(
        std::string_view input_mlir,
        std::optional<std::string_view> func_name,
        std::optional<std::string_view> pipeline_spec,
        std::optional<std::string_view> weights_path,
        const SessionOptions& options
    ) {
        const std::string config_json = options.to_json();
        return create(input_mlir, func_name, pipeline_spec, weights_path, config_json);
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
     * Wraps `castforge_session_create_from_file` with typed `SessionOptions`.
     */
    static Session create_from_file(
        std::string_view input_path,
        const SessionOptions& options,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt
    ) {
        const std::string config_json = options.to_json();
        return create_from_file(
            input_path,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json
        );
    }

    /**
     * Positional overload of `create_from_file` accepting typed `SessionOptions`.
     */
    static Session create_from_file(
        std::string_view input_path,
        std::optional<std::string_view> format,
        std::optional<std::string_view> func_name,
        std::optional<std::string_view> pipeline_spec,
        std::optional<std::string_view> weights_path,
        const SessionOptions& options
    ) {
        const std::string config_json = options.to_json();
        return create_from_file(
            input_path,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json
        );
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
     * Wraps `castforge_session_create_from_bytes` with typed `SessionOptions`.
     */
    static Session create_from_bytes(
        const uint8_t* data,
        size_t data_len,
        const SessionOptions& options,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt
    ) {
        const std::string config_json = options.to_json();
        return create_from_bytes(
            data,
            data_len,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json
        );
    }

    /**
     * Positional overload of `create_from_bytes` accepting typed `SessionOptions`.
     */
    static Session create_from_bytes(
        const uint8_t* data,
        size_t data_len,
        std::optional<std::string_view> format,
        std::optional<std::string_view> func_name,
        std::optional<std::string_view> pipeline_spec,
        std::optional<std::string_view> weights_path,
        const SessionOptions& options
    ) {
        const std::string config_json = options.to_json();
        return create_from_bytes(
            data,
            data_len,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json
        );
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
     * Convenience overload of `create_from_bytes` accepting a byte vector and
     * typed `SessionOptions`.
     */
    static Session create_from_bytes(
        const std::vector<uint8_t>& bytes,
        const SessionOptions& options,
        std::optional<std::string_view> format = std::nullopt,
        std::optional<std::string_view> func_name = std::nullopt,
        std::optional<std::string_view> pipeline_spec = std::nullopt,
        std::optional<std::string_view> weights_path = std::nullopt
    ) {
        const std::string config_json = options.to_json();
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
     * Positional convenience overload of `create_from_bytes` accepting a byte
     * vector and typed `SessionOptions`.
     */
    static Session create_from_bytes(
        const std::vector<uint8_t>& bytes,
        std::optional<std::string_view> format,
        std::optional<std::string_view> func_name,
        std::optional<std::string_view> pipeline_spec,
        std::optional<std::string_view> weights_path,
        const SessionOptions& options
    ) {
        const std::string config_json = options.to_json();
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
     * Wraps `castforge_session_create_from_lib_with_config` with typed
     * `SessionOptions`.
     */
    static Session create_from_lib_with_config(
        std::string_view lib_path,
        const SessionOptions& options,
        std::optional<std::string_view> metadata_path = std::nullopt
    ) {
        const std::string config_json = options.to_json();
        return create_from_lib_with_config(lib_path, metadata_path, config_json);
    }

    /**
     * Positional overload of `create_from_lib_with_config` accepting typed
     * `SessionOptions`.
     */
    static Session create_from_lib_with_config(
        std::string_view lib_path,
        std::optional<std::string_view> metadata_path,
        const SessionOptions& options
    ) {
        const std::string config_json = options.to_json();
        return create_from_lib_with_config(lib_path, metadata_path, config_json);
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
