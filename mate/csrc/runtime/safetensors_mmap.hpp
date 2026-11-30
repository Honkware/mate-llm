#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef MATE_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace mate::runtime {

#ifndef MATE_RUNTIME_JSON_DEFINED
#define MATE_RUNTIME_JSON_DEFINED

namespace json {

struct Value {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::vector<std::pair<std::string, Value>> obj_val;

    bool is_null() const noexcept { return kind == Kind::Null; }
    bool is_bool() const noexcept { return kind == Kind::Bool; }
    bool is_int() const noexcept { return kind == Kind::Int; }
    bool is_double() const noexcept { return kind == Kind::Double; }
    bool is_number() const noexcept { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_array() const noexcept { return kind == Kind::Array; }
    bool is_object() const noexcept { return kind == Kind::Object; }

    double as_double(double fallback = 0.0) const noexcept {
        if (kind == Kind::Double) return double_val;
        if (kind == Kind::Int) return static_cast<double>(int_val);
        return fallback;
    }

    int64_t as_int(int64_t fallback = 0) const noexcept {
        if (kind == Kind::Int) return int_val;
        if (kind == Kind::Double) return static_cast<int64_t>(double_val);
        return fallback;
    }

    bool as_bool(bool fallback = false) const noexcept {
        return kind == Kind::Bool ? bool_val : fallback;
    }

    const std::string& as_string() const {
        if (kind != Kind::String) {
            throw std::runtime_error("JSON value is not a string");
        }
        return str_val;
    }

    const Value* find(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool contains(std::string_view key) const noexcept {
        return find(key) != nullptr;
    }
};

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view input) : src_(input) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Unexpected trailing characters in JSON");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) {
            throw std::runtime_error("Unexpected end of JSON input");
        }
        return src_[pos_];
    }

    Value parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            Value v;
            v.kind = Value::Kind::String;
            v.str_val = parse_string();
            return v;
        }
        if (c == 't') {
            expect_literal("true");
            Value v;
            v.kind = Value::Kind::Bool;
            v.bool_val = true;
            return v;
        }
        if (c == 'f') {
            expect_literal("false");
            Value v;
            v.kind = Value::Kind::Bool;
            v.bool_val = false;
            return v;
        }
        if (c == 'n') {
            expect_literal("null");
            return Value{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        throw std::runtime_error(std::string("Invalid JSON token starting with '") + c + "'");
    }

    void expect_literal(std::string_view lit) {
        if (src_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error(std::string("Expected JSON literal ") + std::string(lit));
        }
        pos_ += lit.size();
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) {
            throw std::runtime_error("Truncated unicode escape in JSON string");
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(10 + (c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(10 + (c - 'A'));
            } else {
                throw std::runtime_error("Invalid hex digit in JSON unicode escape");
            }
        }
        return val;
    }

    std::string parse_string() {
        if (peek() != '"') {
            throw std::runtime_error("Expected '\"' to start JSON string");
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    throw std::runtime_error("Unterminated escape in JSON string");
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        // Combine UTF-16 surrogate pairs into a single codepoint.
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                const uint32_t low = parse_hex4();
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                        }
                        append_utf8_codepoint(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        const size_t start = pos_;
        bool is_float = false;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string token(src_.substr(start, pos_ - start));
        Value v;
        if (is_float) {
            v.kind = Value::Kind::Double;
            v.double_val = std::strtod(token.c_str(), nullptr);
        } else {
            char* endp = nullptr;
            const long long iv = std::strtoll(token.c_str(), &endp, 10);
            if (endp == token.c_str() + token.size()) {
                v.kind = Value::Kind::Int;
                v.int_val = static_cast<int64_t>(iv);
            } else {
                v.kind = Value::Kind::Double;
                v.double_val = std::strtod(token.c_str(), nullptr);
            }
        }
        return v;
    }

    Value parse_array() {
        ++pos_;  // '['
        Value v;
        v.kind = Value::Kind::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr_val.push_back(parse_value());
            skip_ws();
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return v;
            }
            if (c != ',') {
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            ++pos_;
        }
    }

    Value parse_object() {
        ++pos_;  // '{'
        Value v;
        v.kind = Value::Kind::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') {
                throw std::runtime_error("Expected ':' after JSON object key");
            }
            ++pos_;
            Value val = parse_value();
            v.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws();
            const char c = peek();
            if (c == '}') {
                ++pos_;
                return v;
            }
            if (c != ',') {
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t pos_ = 0;
};

inline Value parse(std::string_view input) {
    return Parser(input).parse();
}

}  // namespace json
#endif  // MATE_RUNTIME_JSON_DEFINED

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_offset_begin = 0;
    size_t data_offset_end = 0;
    size_t nbytes = 0;
    const uint8_t* data = nullptr;
    bool is_64b_aligned = false;
};

struct MateLayerMeta {
    std::string name;
    int64_t out_features = 0;
    int64_t in_features = 0;
    int64_t padded_in = 0;
    int bits = 0;
    int trellis_depth = 0;
    double a0 = 0.0;
    double a1 = 0.0;
    double i8_scale = 0.0;
    std::string role;
    std::string codec;
    int subspace_dim = 0;
    bool has_svh = false;
};

// RAII container for a small hot tensor replicated onto a target NUMA node via
// mmap + MADV_HUGEPAGE + SYS_mbind before first touch (zero external libnuma dependency).
struct NumaReplicatedTensor {
    NumaReplicatedTensor() = default;

    ~NumaReplicatedTensor() {
        release();
    }

    NumaReplicatedTensor(const NumaReplicatedTensor&) = delete;
    NumaReplicatedTensor& operator=(const NumaReplicatedTensor&) = delete;

    NumaReplicatedTensor(NumaReplicatedTensor&& other) noexcept
        : data_(other.data_),
          size_(other.size_),
          mapped_size_(other.mapped_size_),
          numa_node_(other.numa_node_),
          thp_advised_(other.thp_advised_),
          is_mmap_(other.is_mmap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.mapped_size_ = 0;
        other.numa_node_ = -1;
        other.thp_advised_ = false;
        other.is_mmap_ = false;
    }

    NumaReplicatedTensor& operator=(NumaReplicatedTensor&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            mapped_size_ = other.mapped_size_;
            numa_node_ = other.numa_node_;
            thp_advised_ = other.thp_advised_;
            is_mmap_ = other.is_mmap_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.mapped_size_ = 0;
            other.numa_node_ = -1;
            other.thp_advised_ = false;
            other.is_mmap_ = false;
        }
        return *this;
    }

    void release() noexcept {
        if (data_ != nullptr) {
            if (is_mmap_ && mapped_size_ > 0) {
                ::munmap(data_, mapped_size_);
            } else {
                std::free(data_);
            }
            data_ = nullptr;
        }
        size_ = 0;
        mapped_size_ = 0;
        numa_node_ = -1;
        thp_advised_ = false;
        is_mmap_ = false;
    }

    const uint8_t* data() const noexcept { return data_; }
    uint8_t* mutable_data() noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    int numa_node() const noexcept { return numa_node_; }
    bool thp_advised() const noexcept { return thp_advised_; }
    bool empty() const noexcept { return data_ == nullptr || size_ == 0; }

    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t mapped_size_ = 0;
    int numa_node_ = -1;
    bool thp_advised_ = false;
    bool is_mmap_ = false;
};

// Zero-copy mmap reader for .mate.safetensors v1 and v2 checkpoints.
class SafetensorsMmap {
public:
    SafetensorsMmap() = default;

    explicit SafetensorsMmap(
        const std::string& path,
        int numa_node = -1,
        bool advise_hugepage = true) {
        open(path, numa_node, advise_hugepage);
    }

    ~SafetensorsMmap() {
        close();
    }

    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;

    SafetensorsMmap(SafetensorsMmap&& other) noexcept
        : map_base_(other.map_base_),
          file_size_(other.file_size_),
          header_len_(other.header_len_),
          data_offset_(other.data_offset_),
          metadata_(std::move(other.metadata_)),
          tensors_(std::move(other.tensors_)),
          tensor_names_(std::move(other.tensor_names_)),
          layers_(std::move(other.layers_)),
          format_(std::move(other.format_)),
          format_version_(other.format_version_),
          has_folded_hadamard_(other.has_folded_hadamard_),
          folded_hadamard_json_(std::move(other.folded_hadamard_json_)),
          numa_node_(other.numa_node_),
          thp_advised_(other.thp_advised_) {
        other.map_base_ = nullptr;
        other.file_size_ = 0;
        other.header_len_ = 0;
        other.data_offset_ = 0;
        other.format_version_ = 0;
        other.has_folded_hadamard_ = false;
        other.numa_node_ = -1;
        other.thp_advised_ = false;
    }

    SafetensorsMmap& operator=(SafetensorsMmap&& other) noexcept {
        if (this != &other) {
            close();
            map_base_ = other.map_base_;
            file_size_ = other.file_size_;
            header_len_ = other.header_len_;
            data_offset_ = other.data_offset_;
            metadata_ = std::move(other.metadata_);
            tensors_ = std::move(other.tensors_);
            tensor_names_ = std::move(other.tensor_names_);
            layers_ = std::move(other.layers_);
            format_ = std::move(other.format_);
            format_version_ = other.format_version_;
            has_folded_hadamard_ = other.has_folded_hadamard_;
            folded_hadamard_json_ = std::move(other.folded_hadamard_json_);
            numa_node_ = other.numa_node_;
            thp_advised_ = other.thp_advised_;
            other.map_base_ = nullptr;
            other.file_size_ = 0;
            other.header_len_ = 0;
            other.data_offset_ = 0;
            other.format_version_ = 0;
            other.has_folded_hadamard_ = false;
            other.numa_node_ = -1;
            other.thp_advised_ = false;
        }
        return *this;
    }

    void open(const std::string& path, int numa_node = -1, bool advise_hugepage = true) {
        close();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("SafetensorsMmap failed to open file: " + path);
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("SafetensorsMmap fstat failed: " + path);
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        if (fsize < 8) {
            ::close(fd);
            throw std::runtime_error("SafetensorsMmap file smaller than 8-byte header: " + path);
        }

        void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            throw std::runtime_error("SafetensorsMmap mmap failed: " + path);
        }

#ifdef __linux__
#ifdef MADV_HUGEPAGE
        if (advise_hugepage && fsize >= 2ULL * 1024ULL * 1024ULL) {
            thp_advised_ = (::madvise(mapped, fsize, MADV_HUGEPAGE) == 0);
        }
#else
        (void)advise_hugepage;
#endif
#ifdef SYS_mbind
        if (numa_node >= 0) {
            unsigned long nodemask[16] = {};
            const size_t bits_per_word = sizeof(unsigned long) * 8;
            const size_t word = static_cast<size_t>(numa_node) / bits_per_word;
            const size_t bit = static_cast<size_t>(numa_node) % bits_per_word;
            if (word < 16) {
                nodemask[word] = 1UL << bit;
                const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2UL;
                if (::syscall(SYS_mbind, mapped, fsize, 2, nodemask, maxnode, 0UL) == 0) {
                    numa_node_ = numa_node;
                }
            }
        }
#else
        (void)numa_node;
#endif
#else
        (void)numa_node;
        (void)advise_hugepage;
#endif

        map_base_ = static_cast<const uint8_t*>(mapped);
        file_size_ = fsize;

        try {
            parse_header();
        } catch (...) {
            close();
            throw;
        }
    }

    void close() noexcept {
        if (map_base_ != nullptr && file_size_ > 0) {
            ::munmap(const_cast<uint8_t*>(map_base_), file_size_);
        }
        map_base_ = nullptr;
        file_size_ = 0;
        header_len_ = 0;
        data_offset_ = 0;
        metadata_.clear();
        tensors_.clear();
        tensor_names_.clear();
        layers_.clear();
        format_.clear();
        format_version_ = 0;
        has_folded_hadamard_ = false;
        folded_hadamard_json_.clear();
        numa_node_ = -1;
        thp_advised_ = false;
    }

    bool is_open() const noexcept { return map_base_ != nullptr; }
    size_t file_size() const noexcept { return file_size_; }
    size_t header_length() const noexcept { return header_len_; }
    size_t data_section_offset() const noexcept { return data_offset_; }
    int numa_node() const noexcept { return numa_node_; }
    bool thp_advised() const noexcept { return thp_advised_; }

    NumaReplicatedTensor replicate_tensor_to_numa(
        const std::string& name,
        int numa_node,
        bool advise_hugepage = true) const {
        const TensorInfo& info = tensor(name);
        NumaReplicatedTensor rep;
        if (info.nbytes == 0) {
            return rep;
        }
        const size_t mapped_len = (info.nbytes + 4095ULL) & ~4095ULL;
        void* ptr = ::mmap(
            nullptr,
            mapped_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0);
        if (ptr == MAP_FAILED) {
            throw std::bad_alloc();
        }
        rep.data_ = static_cast<uint8_t*>(ptr);
        rep.size_ = info.nbytes;
        rep.mapped_size_ = mapped_len;
        rep.is_mmap_ = true;

#ifdef __linux__
#ifdef MADV_HUGEPAGE
        if (advise_hugepage) {
            rep.thp_advised_ = (::madvise(ptr, mapped_len, MADV_HUGEPAGE) == 0);
        }
#else
        (void)advise_hugepage;
#endif
#ifdef SYS_mbind
        if (numa_node >= 0) {
            unsigned long nodemask[16] = {};
            const size_t bits_per_word = sizeof(unsigned long) * 8;
            const size_t word = static_cast<size_t>(numa_node) / bits_per_word;
            const size_t bit = static_cast<size_t>(numa_node) % bits_per_word;
            if (word < 16) {
                nodemask[word] = 1UL << bit;
                const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2UL;
                if (::syscall(SYS_mbind, ptr, mapped_len, 2, nodemask, maxnode, 0UL) == 0) {
                    rep.numa_node_ = numa_node;
                }
            }
        }
#else
        (void)numa_node;
#endif
#else
        (void)numa_node;
        (void)advise_hugepage;
#endif
        std::memcpy(rep.data_, info.data, info.nbytes);
        return rep;
    }

    const std::unordered_map<std::string, std::string>& metadata() const noexcept {
        return metadata_;
    }

    std::string metadata_value(const std::string& key, const std::string& fallback = "") const {
        const auto it = metadata_.find(key);
        return it == metadata_.end() ? fallback : it->second;
    }

    const std::string& format() const noexcept { return format_; }
    int format_version() const noexcept { return format_version_; }
    bool has_folded_hadamard() const noexcept { return has_folded_hadamard_; }
    const std::string& folded_hadamard_json() const noexcept { return folded_hadamard_json_; }

    const std::unordered_map<std::string, MateLayerMeta>& layers() const noexcept {
        return layers_;
    }

    const MateLayerMeta* find_layer_meta(const std::string& layer_name) const noexcept {
        const auto it = layers_.find(layer_name);
        return it == layers_.end() ? nullptr : &it->second;
    }

    bool has_tensor(const std::string& name) const noexcept {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorInfo& tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::out_of_range("SafetensorsMmap tensor not found: " + name);
        }
        return it->second;
    }

    const uint8_t* tensor_data(const std::string& name, bool require_64b_aligned = false) const {
        const TensorInfo& info = tensor(name);
        if (require_64b_aligned && !info.is_64b_aligned) {
            throw std::runtime_error(
                "SafetensorsMmap tensor is not 64-byte aligned in mmap: " + name);
        }
        return info.data;
    }

    bool is_tensor_64b_aligned(const std::string& name) const {
        return tensor(name).is_64b_aligned;
    }

    const std::vector<std::string>& tensor_names() const noexcept {
        return tensor_names_;
    }

    void upload_to_device(const std::string& name, void* dst_ptr, void* stream = nullptr) const {
        const TensorInfo& info = tensor(name);
        if (info.nbytes == 0) {
            return;
        }
        if (dst_ptr == nullptr) {
            throw std::invalid_argument("upload_to_device destination pointer is null");
        }
#ifdef MATE_HAS_CUDA
        cudaError_t err = cudaMemcpyAsync(
            dst_ptr, info.data, info.nbytes, cudaMemcpyHostToDevice,
            static_cast<cudaStream_t>(stream));
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("SafetensorsMmap cudaMemcpyAsync failed for ") + name + ": " +
                cudaGetErrorString(err));
        }
#else
        (void)stream;
        std::memcpy(dst_ptr, info.data, info.nbytes);
#endif
    }

private:
    static uint64_t read_le_u64(const uint8_t* p) noexcept {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(p[i]) << (8 * i);
        }
        return v;
    }

    void parse_header() {
        const uint64_t hlen = read_le_u64(map_base_);
        if (hlen == 0 || hlen > file_size_ - 8) {
            throw std::runtime_error("SafetensorsMmap invalid header length");
        }
        header_len_ = static_cast<size_t>(hlen);
        data_offset_ = 8 + header_len_;

        const std::string_view header_view(
            reinterpret_cast<const char*>(map_base_ + 8), header_len_);
        const json::Value root = json::parse(header_view);
        if (!root.is_object()) {
            throw std::runtime_error("SafetensorsMmap header root must be a JSON object");
        }

        const uint8_t* data_base = map_base_ + data_offset_;
        const size_t data_section_size = file_size_ - data_offset_;

        for (const auto& kv : root.obj_val) {
            const std::string& key = kv.first;
            const json::Value& val = kv.second;
            if (key == "__metadata__") {
                if (val.is_object()) {
                    for (const auto& mkv : val.obj_val) {
                        if (mkv.second.is_string()) {
                            metadata_[mkv.first] = mkv.second.str_val;
                        }
                    }
                }
                continue;
            }
            if (!val.is_object()) {
                continue;
            }

            TensorInfo info;
            info.name = key;
            const json::Value* dtype_v = val.find("dtype");
            const json::Value* shape_v = val.find("shape");
            const json::Value* offsets_v = val.find("data_offsets");
            if (dtype_v == nullptr || !dtype_v->is_string() ||
                shape_v == nullptr || !shape_v->is_array() ||
                offsets_v == nullptr || !offsets_v->is_array() ||
                offsets_v->arr_val.size() != 2) {
                throw std::runtime_error("SafetensorsMmap malformed tensor entry: " + key);
            }

            info.dtype = dtype_v->str_val;
            info.shape.reserve(shape_v->arr_val.size());
            for (const auto& dim_v : shape_v->arr_val) {
                info.shape.push_back(dim_v.as_int());
            }
            const int64_t begin_off = offsets_v->arr_val[0].as_int(-1);
            const int64_t end_off = offsets_v->arr_val[1].as_int(-1);
            if (begin_off < 0 || end_off < begin_off ||
                static_cast<size_t>(end_off) > data_section_size) {
                throw std::runtime_error("SafetensorsMmap out-of-bounds data_offsets: " + key);
            }

            info.data_offset_begin = static_cast<size_t>(begin_off);
            info.data_offset_end = static_cast<size_t>(end_off);
            info.nbytes = info.data_offset_end - info.data_offset_begin;
            info.data = data_base + info.data_offset_begin;
            info.is_64b_aligned = (reinterpret_cast<uintptr_t>(info.data) % 64 == 0);

            tensor_names_.push_back(key);
            tensors_.emplace(key, std::move(info));
        }

        parse_mate_metadata();
    }

    void parse_mate_metadata() {
        format_ = metadata_value("format");
        if (format_.find("v2") != std::string::npos) {
            format_version_ = 2;
        } else if (format_.find("v1") != std::string::npos) {
            format_version_ = 1;
        } else {
            format_version_ = 0;
        }

        // v2 may store folded_hadamard either top-level or inside the "model" JSON blob.
        const auto fh_it = metadata_.find("folded_hadamard");
        if (fh_it != metadata_.end() && !fh_it->second.empty() && fh_it->second != "{}" &&
            fh_it->second != "false") {
            has_folded_hadamard_ = true;
            folded_hadamard_json_ = fh_it->second;
        } else {
            const auto model_it = metadata_.find("model");
            if (model_it != metadata_.end() && !model_it->second.empty()) {
                try {
                    const json::Value model_obj = json::parse(model_it->second);
                    const json::Value* fh = model_obj.find("folded_hadamard");
                    if (fh != nullptr && fh->is_object() && !fh->obj_val.empty()) {
                        has_folded_hadamard_ = true;
                        folded_hadamard_json_ = model_it->second;
                    } else if (fh != nullptr && fh->is_bool() && fh->bool_val) {
                        has_folded_hadamard_ = true;
                        folded_hadamard_json_ = "true";
                    }
                } catch (...) {
                    // Ignore non-JSON model metadata fields.
                }
            }
        }

        const auto layers_it = metadata_.find("layers");
        if (layers_it != metadata_.end() && !layers_it->second.empty()) {
            try {
                const json::Value layers_obj = json::parse(layers_it->second);
                if (layers_obj.is_object()) {
                    for (const auto& kv : layers_obj.obj_val) {
                        if (!kv.second.is_object()) continue;
                        MateLayerMeta lm;
                        lm.name = kv.first;
                        const auto& obj = kv.second;
                        if (const auto* v = obj.find("out_features")) lm.out_features = v->as_int();
                        if (const auto* v = obj.find("in_features")) lm.in_features = v->as_int();
                        if (const auto* v = obj.find("padded_in")) lm.padded_in = v->as_int();
                        if (const auto* v = obj.find("bits")) lm.bits = static_cast<int>(v->as_int());
                        if (const auto* v = obj.find("trellis_depth")) lm.trellis_depth = static_cast<int>(v->as_int());
                        if (const auto* v = obj.find("a0")) lm.a0 = v->as_double();
                        if (const auto* v = obj.find("a1")) lm.a1 = v->as_double();
                        if (const auto* v = obj.find("i8_scale")) lm.i8_scale = v->as_double();
                        if (const auto* v = obj.find("role"); v && v->is_string()) lm.role = v->str_val;
                        if (const auto* v = obj.find("codec"); v && v->is_string()) lm.codec = v->str_val;
                        if (const auto* v = obj.find("subspace_dim")) lm.subspace_dim = static_cast<int>(v->as_int());
                        lm.has_svh = has_tensor(kv.first + ".svh") ||
                                     has_tensor("__extra__." + kv.first + ".svh");
                        if (const auto* v = obj.find("has_svh"); v && v->is_bool()) {
                            lm.has_svh = lm.has_svh || v->bool_val;
                        }
                        layers_.emplace(kv.first, std::move(lm));
                    }
                }
            } catch (...) {
                // Keep raw metadata accessible even if layers blob is custom.
            }
        }
    }

    const uint8_t* map_base_ = nullptr;
    size_t file_size_ = 0;
    size_t header_len_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, std::string> metadata_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::vector<std::string> tensor_names_;
    std::unordered_map<std::string, MateLayerMeta> layers_;
    std::string format_;
    int format_version_ = 0;
    bool has_folded_hadamard_ = false;
    std::string folded_hadamard_json_;
    int numa_node_ = -1;
    bool thp_advised_ = false;
};

}  // namespace mate::runtime
