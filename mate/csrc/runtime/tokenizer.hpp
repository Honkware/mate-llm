#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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
        ++pos_;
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
        ++pos_;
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

namespace detail {

inline size_t utf8_next(std::string_view s, size_t pos, uint32_t& cp) noexcept {
    if (pos >= s.size()) {
        cp = 0;
        return s.size();
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        return pos + 1;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        return pos + 2;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((b0 & 0x0F) << 12) |
             ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        return pos + 3;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((b0 & 0x07) << 18) |
             ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
             (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        return pos + 4;
    }
    cp = b0;
    return pos + 1;
}

inline bool is_unicode_space(uint32_t cp) noexcept {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_unicode_number(uint32_t cp) noexcept {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

inline bool is_unicode_letter(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) ||
        (cp >= 0x00F8 && cp <= 0x02AF)) {
        return true;
    }
    if (cp >= 0x0370 && cp <= 0x052F) return true;  // Greek, Cyrillic
    if (cp >= 0x0590 && cp <= 0x06FF) return true;  // Hebrew, Arabic
    if (cp >= 0x0900 && cp <= 0x1FFF) return true;  // Indic, Thai, etc.
    if (cp >= 0x3040 && cp <= 0x30FF) return true;  // Hiragana, Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;  // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;  // CJK Unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;  // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

inline bool is_word_char(uint32_t cp) noexcept {
    return is_unicode_letter(cp) || is_unicode_number(cp) || cp == '_';
}

// Implements the GPT-2 ByteLevel regex without std::regex unicode limitations:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
inline std::vector<std::string> gpt2_regex_split(std::string_view text) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = text.size();

    auto match_contraction = [&](size_t pos) -> size_t {
        if (pos >= n || text[pos] != '\'') return 0;
        if (pos + 2 <= n) {
            const char c1 = text[pos + 1];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        }
        if (pos + 3 <= n) {
            const std::string_view two = text.substr(pos + 1, 2);
            if (two == "re" || two == "ve" || two == "ll") return 3;
        }
        return 0;
    };

    while (i < n) {
        if (const size_t clen = match_contraction(i); clen > 0) {
            out.emplace_back(text.substr(i, clen));
            i += clen;
            continue;
        }

        const size_t start = i;
        size_t p = i;
        const bool leading_space = (text[p] == ' ');
        if (leading_space) {
            ++p;
        }

        if (p < n) {
            uint32_t cp = 0;
            size_t next_p = utf8_next(text, p, cp);
            if (is_unicode_letter(cp)) {
                p = next_p;
                while (p < n) {
                    uint32_t cp2 = 0;
                    const size_t np = utf8_next(text, p, cp2);
                    if (!is_unicode_letter(cp2)) break;
                    p = np;
                }
                out.emplace_back(text.substr(start, p - start));
                i = p;
                continue;
            }
            if (is_unicode_number(cp)) {
                p = next_p;
                while (p < n) {
                    uint32_t cp2 = 0;
                    const size_t np = utf8_next(text, p, cp2);
                    if (!is_unicode_number(cp2)) break;
                    p = np;
                }
                out.emplace_back(text.substr(start, p - start));
                i = p;
                continue;
            }
            if (!is_unicode_space(cp)) {
                p = next_p;
                while (p < n) {
                    uint32_t cp2 = 0;
                    const size_t np = utf8_next(text, p, cp2);
                    if (is_unicode_space(cp2) || is_unicode_letter(cp2) || is_unicode_number(cp2)) {
                        break;
                    }
                    p = np;
                }
                out.emplace_back(text.substr(start, p - start));
                i = p;
                continue;
            }
        }

        // Whitespace branch: \s+(?!\S)|\s+
        size_t ws_end = i;
        size_t last_ws_start = i;
        while (ws_end < n) {
            uint32_t cp = 0;
            const size_t np = utf8_next(text, ws_end, cp);
            if (!is_unicode_space(cp)) break;
            last_ws_start = ws_end;
            ws_end = np;
        }
        if (ws_end < n && last_ws_start > i) {
            // Backtrack one whitespace character because of (?!\S).
            out.emplace_back(text.substr(i, last_ws_start - i));
            i = last_ws_start;
        } else {
            out.emplace_back(text.substr(i, ws_end - i));
            i = ws_end;
        }
    }
    return out;
}

inline std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

}  // namespace detail

// Native C++20 Hugging Face tokenizer.json loader supporting ByteLevel BPE
// (GPT-2/Qwen/Llama/Inkling) and Unigram/SentencePiece (Gemma/SentencePiece).
class HfTokenizer {
public:
    HfTokenizer() {
        init_byte_tables();
    }

    static HfTokenizer from_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("HfTokenizer failed to open file: " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return from_json_string(oss.str());
    }

    static HfTokenizer from_json_string(std::string_view json_str) {
        HfTokenizer tok;
        tok.load_from_json(json::parse(json_str));
        return tok;
    }

    std::vector<int32_t> encode(const std::string& text, bool add_special_tokens = true) const {
        std::vector<int32_t> ids;
        if (!text.empty()) {
            const auto segments = split_added_tokens(text);
            for (const auto& seg : segments) {
                if (seg.is_added) {
                    ids.push_back(seg.added_id);
                } else if (!seg.text.empty()) {
                    const std::string normalized = apply_normalizers(seg.text);
                    const auto pieces = apply_pre_tokenizers(normalized);
                    for (const auto& piece : pieces) {
                        if (piece.empty()) continue;
                        if (model_type_ == "Unigram") {
                            encode_unigram_piece(piece, ids);
                        } else {
                            encode_bpe_piece(piece, ids);
                        }
                    }
                }
            }
        }

        if (add_special_tokens && !post_template_.empty()) {
            std::vector<int32_t> out;
            out.reserve(ids.size() + post_template_.size());
            for (const auto& item : post_template_) {
                if (item.is_sequence) {
                    out.insert(out.end(), ids.begin(), ids.end());
                } else {
                    out.push_back(item.special_id);
                }
            }
            return out;
        }
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const {
        std::vector<std::string> tokens;
        tokens.reserve(ids.size());
        for (int32_t id : ids) {
            if (skip_special_tokens && special_ids_.count(id) > 0) {
                continue;
            }
            if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size()) {
                tokens.push_back(id_to_token_[static_cast<size_t>(id)]);
            }
        }
        return apply_decoders(tokens);
    }

    std::string id_to_token(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
            return "";
        }
        return id_to_token_[static_cast<size_t>(id)];
    }

    int32_t token_to_id(const std::string& token) const {
        const auto it = vocab_.find(token);
        return it == vocab_.end() ? -1 : it->second;
    }

    size_t vocab_size() const noexcept { return id_to_token_.size(); }
    const std::string& model_type() const noexcept { return model_type_; }

private:
    struct AddedToken {
        int32_t id = -1;
        std::string content;
        bool single_word = false;
        bool lstrip = false;
        bool rstrip = false;
        bool special = false;
    };

    struct TextSegment {
        std::string text;
        bool is_added = false;
        int32_t added_id = -1;
    };

    struct NormalizerStep {
        std::string type;
        std::string pattern;
        std::string content;
        std::string prepend;
        bool strip_left = false;
        bool strip_right = false;
    };

    struct PreTokStep {
        std::string type;
        bool add_prefix_space = false;
        bool use_regex = true;
        std::string replacement = "\xE2\x96\x81";
        std::string prepend_scheme = "always";
        bool split = true;
        std::string pattern;
        std::string behavior = "Isolated";
        bool invert = false;
    };

    struct DecoderStep {
        std::string type;
        std::string replacement = "\xE2\x96\x81";
        std::string prepend_scheme = "always";
        bool add_prefix_space = true;
        std::string pattern;
        std::string content;
        std::string strip_content;
        int strip_start = 0;
        int strip_stop = 0;
    };

    struct PostItem {
        bool is_sequence = false;
        int32_t special_id = -1;
    };

    struct TrieNode {
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t token_id = -1;
        double score = 0.0;
    };

    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            const size_t h1 = std::hash<std::string>{}(p.first);
            const size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t extra_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra_cp++;
            std::string utf8;
            json::append_utf8_codepoint(utf8, cp);
            byte_to_unicode_[static_cast<size_t>(b)] = utf8;
            unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string encode_bytes_to_unicode(std::string_view raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) {
            out += byte_to_unicode_[c];
        }
        return out;
    }

    std::string decode_unicode_to_bytes(std::string_view text) const {
        std::string out;
        out.reserve(text.size());
        size_t pos = 0;
        while (pos < text.size()) {
            uint32_t cp = 0;
            const size_t next = detail::utf8_next(text, pos, cp);
            const auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(text.substr(pos, next - pos));
            }
            pos = next;
        }
        return out;
    }

    void ensure_id_capacity(int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) >= id_to_token_.size()) {
            id_to_token_.resize(static_cast<size_t>(id) + 1);
        }
    }

    void load_from_json(const json::Value& root) {
        if (!root.is_object()) {
            throw std::runtime_error("tokenizer.json root must be a JSON object");
        }

        if (const auto* norm = root.find("normalizer"); norm && !norm->is_null()) {
            parse_normalizer(*norm);
        }
        if (const auto* pt = root.find("pre_tokenizer"); pt && !pt->is_null()) {
            parse_pre_tokenizer(*pt);
        }
        if (const auto* dec = root.find("decoder"); dec && !dec->is_null()) {
            parse_decoder(*dec);
        }

        const auto* model = root.find("model");
        if (model == nullptr || !model->is_object()) {
            throw std::runtime_error("tokenizer.json missing model object");
        }
        parse_model(*model);

        if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->arr_val) {
                if (!item.is_object()) continue;
                AddedToken at;
                if (const auto* v = item.find("id")) at.id = static_cast<int32_t>(v->as_int(-1));
                if (const auto* v = item.find("content"); v && v->is_string()) at.content = v->str_val;
                if (const auto* v = item.find("single_word")) at.single_word = v->as_bool(false);
                if (const auto* v = item.find("lstrip")) at.lstrip = v->as_bool(false);
                if (const auto* v = item.find("rstrip")) at.rstrip = v->as_bool(false);
                if (const auto* v = item.find("special")) at.special = v->as_bool(false);
                if (at.id >= 0 && !at.content.empty()) {
                    ensure_id_capacity(at.id);
                    id_to_token_[static_cast<size_t>(at.id)] = at.content;
                    vocab_[at.content] = at.id;
                    if (at.special) {
                        special_ids_.insert(at.id);
                    }
                    added_tokens_.push_back(std::move(at));
                }
            }
            // Sort longest content first so scanning checks longest match first.
            std::sort(added_tokens_.begin(), added_tokens_.end(),
                      [](const AddedToken& a, const AddedToken& b) {
                          return a.content.size() > b.content.size();
                      });
        }

        if (const auto* pp = root.find("post_processor"); pp && !pp->is_null()) {
            parse_post_processor(*pp);
        }
    }

    void parse_model(const json::Value& model) {
        if (const auto* t = model.find("type"); t && t->is_string()) {
            model_type_ = t->str_val;
        }
        if (model_type_.empty()) {
            if (const auto* v = model.find("vocab"); v && v->is_array()) {
                model_type_ = "Unigram";
            } else {
                model_type_ = "BPE";
            }
        }

        if (const auto* bf = model.find("byte_fallback")) {
            byte_fallback_ = bf->as_bool(false);
        }

        if (model_type_ == "Unigram") {
            if (const auto* u = model.find("unk_id")) {
                unk_id_ = static_cast<int32_t>(u->as_int(0));
            }
            const auto* vocab = model.find("vocab");
            if (vocab == nullptr || !vocab->is_array()) {
                throw std::runtime_error("Unigram model missing vocab array");
            }
            id_to_token_.resize(vocab->arr_val.size());
            unigram_scores_.resize(vocab->arr_val.size(), 0.0);
            double min_score = std::numeric_limits<double>::infinity();
            trie_.clear();
            trie_.emplace_back();

            for (size_t idx = 0; idx < vocab->arr_val.size(); ++idx) {
                const auto& entry = vocab->arr_val[idx];
                if (!entry.is_array() || entry.arr_val.size() < 2 || !entry.arr_val[0].is_string()) {
                    continue;
                }
                const std::string& piece = entry.arr_val[0].str_val;
                const double score = entry.arr_val[1].as_double(0.0);
                id_to_token_[idx] = piece;
                unigram_scores_[idx] = score;
                vocab_[piece] = static_cast<int32_t>(idx);
                if (static_cast<int32_t>(idx) != unk_id_ && score < min_score) {
                    min_score = score;
                }
                if (!piece.empty() && static_cast<int32_t>(idx) != unk_id_) {
                    insert_trie(piece, static_cast<int32_t>(idx), score);
                }
            }
            unk_score_ = std::isfinite(min_score) ? (min_score - 10.0) : -10.0;
        } else {
            const auto* vocab = model.find("vocab");
            if (vocab == nullptr || !vocab->is_object()) {
                throw std::runtime_error("BPE model missing vocab object");
            }
            for (const auto& kv : vocab->obj_val) {
                const int32_t id = static_cast<int32_t>(kv.second.as_int(-1));
                if (id < 0) continue;
                ensure_id_capacity(id);
                id_to_token_[static_cast<size_t>(id)] = kv.first;
                vocab_[kv.first] = id;
            }
            if (const auto* unk = model.find("unk_token"); unk && unk->is_string()) {
                unk_id_ = token_to_id(unk->str_val);
            }
            if (const auto* merges = model.find("merges"); merges && merges->is_array()) {
                int32_t rank = 0;
                for (const auto& m : merges->arr_val) {
                    if (m.is_string()) {
                        const size_t sp = m.str_val.find(' ');
                        if (sp != std::string::npos) {
                            merge_ranks_.emplace(
                                std::make_pair(m.str_val.substr(0, sp), m.str_val.substr(sp + 1)),
                                rank++);
                        }
                    } else if (m.is_array() && m.arr_val.size() == 2 &&
                               m.arr_val[0].is_string() && m.arr_val[1].is_string()) {
                        merge_ranks_.emplace(
                            std::make_pair(m.arr_val[0].str_val, m.arr_val[1].str_val),
                            rank++);
                    }
                }
            }
        }
    }

    void insert_trie(std::string_view piece, int32_t id, double score) {
        int32_t node = 0;
        for (unsigned char b : piece) {
            int32_t next = -1;
            for (const auto& edge : trie_[static_cast<size_t>(node)].children) {
                if (edge.first == b) {
                    next = edge.second;
                    break;
                }
            }
            if (next < 0) {
                next = static_cast<int32_t>(trie_.size());
                trie_[static_cast<size_t>(node)].children.emplace_back(b, next);
                trie_.emplace_back();
            }
            node = next;
        }
        // Keep higher-scoring piece if duplicates exist.
        auto& leaf = trie_[static_cast<size_t>(node)];
        if (leaf.token_id < 0 || score > leaf.score) {
            leaf.token_id = id;
            leaf.score = score;
        }
    }

    void parse_normalizer(const json::Value& v) {
        if (!v.is_object()) return;
        const auto* t = v.find("type");
        if (!t || !t->is_string()) return;
        const std::string& type = t->str_val;
        if (type == "Sequence") {
            if (const auto* arr = v.find("normalizers"); arr && arr->is_array()) {
                for (const auto& sub : arr->arr_val) parse_normalizer(sub);
            }
            return;
        }
        NormalizerStep step;
        step.type = type;
        if (type == "Replace") {
            if (const auto* p = v.find("pattern"); p && p->is_object()) {
                if (const auto* s = p->find("String"); s && s->is_string()) {
                    step.pattern = s->str_val;
                }
            }
            if (const auto* c = v.find("content"); c && c->is_string()) {
                step.content = c->str_val;
            }
        } else if (type == "Prepend") {
            if (const auto* p = v.find("prepend"); p && p->is_string()) {
                step.prepend = p->str_val;
            }
        } else if (type == "Strip") {
            if (const auto* l = v.find("strip_left")) step.strip_left = l->as_bool(false);
            if (const auto* r = v.find("strip_right")) step.strip_right = r->as_bool(false);
        }
        normalizers_.push_back(std::move(step));
    }

    void parse_pre_tokenizer(const json::Value& v) {
        if (!v.is_object()) return;
        const auto* t = v.find("type");
        if (!t || !t->is_string()) return;
        const std::string& type = t->str_val;
        if (type == "Sequence") {
            if (const auto* arr = v.find("pretokenizers"); arr && arr->is_array()) {
                for (const auto& sub : arr->arr_val) parse_pre_tokenizer(sub);
            }
            return;
        }
        PreTokStep step;
        step.type = type;
        if (type == "ByteLevel") {
            if (const auto* aps = v.find("add_prefix_space")) step.add_prefix_space = aps->as_bool(false);
            if (const auto* ur = v.find("use_regex")) step.use_regex = ur->as_bool(true);
        } else if (type == "Metaspace") {
            if (const auto* r = v.find("replacement"); r && r->is_string()) step.replacement = r->str_val;
            if (const auto* ps = v.find("prepend_scheme"); ps && ps->is_string()) {
                step.prepend_scheme = ps->str_val;
            } else if (const auto* aps = v.find("add_prefix_space")) {
                step.prepend_scheme = aps->as_bool(true) ? "always" : "never";
            }
            if (const auto* sp = v.find("split")) step.split = sp->as_bool(true);
        } else if (type == "Split") {
            if (const auto* p = v.find("pattern"); p && p->is_object()) {
                if (const auto* s = p->find("String"); s && s->is_string()) {
                    step.pattern = s->str_val;
                } else if (const auto* rx = p->find("Regex"); rx && rx->is_string()) {
                    step.pattern = rx->str_val;
                }
            }
            if (const auto* b = v.find("behavior"); b && b->is_string()) step.behavior = b->str_val;
            if (const auto* inv = v.find("invert")) step.invert = inv->as_bool(false);
        }
        pre_tokenizers_.push_back(std::move(step));
    }

    void parse_decoder(const json::Value& v) {
        if (!v.is_object()) return;
        const auto* t = v.find("type");
        if (!t || !t->is_string()) return;
        const std::string& type = t->str_val;
        if (type == "Sequence") {
            if (const auto* arr = v.find("decoders"); arr && arr->is_array()) {
                for (const auto& sub : arr->arr_val) parse_decoder(sub);
            }
            return;
        }
        DecoderStep step;
        step.type = type;
        if (type == "Metaspace") {
            if (const auto* r = v.find("replacement"); r && r->is_string()) step.replacement = r->str_val;
            if (const auto* ps = v.find("prepend_scheme"); ps && ps->is_string()) {
                step.prepend_scheme = ps->str_val;
            } else if (const auto* aps = v.find("add_prefix_space")) {
                step.add_prefix_space = aps->as_bool(true);
                step.prepend_scheme = step.add_prefix_space ? "always" : "never";
            }
        } else if (type == "Replace") {
            if (const auto* p = v.find("pattern"); p && p->is_object()) {
                if (const auto* s = p->find("String"); s && s->is_string()) step.pattern = s->str_val;
            }
            if (const auto* c = v.find("content"); c && c->is_string()) step.content = c->str_val;
        } else if (type == "Strip") {
            if (const auto* c = v.find("content"); c && c->is_string()) step.strip_content = c->str_val;
            if (const auto* s = v.find("start")) step.strip_start = static_cast<int>(s->as_int(0));
            if (const auto* e = v.find("stop")) step.strip_stop = static_cast<int>(e->as_int(0));
        }
        decoders_.push_back(std::move(step));
    }

    void parse_post_processor(const json::Value& v) {
        if (!v.is_object()) return;
        const auto* t = v.find("type");
        if (!t || !t->is_string()) return;
        const std::string& type = t->str_val;
        if (type == "Sequence") {
            if (const auto* arr = v.find("processors"); arr && arr->is_array()) {
                for (const auto& sub : arr->arr_val) parse_post_processor(sub);
            }
            return;
        }
        if (type == "TemplateProcessing") {
            const auto* single = v.find("single");
            const auto* specials = v.find("special_tokens");
            if (!single || !single->is_array()) return;
            std::vector<PostItem> items;
            for (const auto& entry : single->arr_val) {
                if (!entry.is_object()) continue;
                if (entry.contains("Sequence")) {
                    items.push_back(PostItem{true, -1});
                } else if (const auto* st = entry.find("SpecialToken"); st && st->is_object()) {
                    const auto* id_str = st->find("id");
                    if (!id_str || !id_str->is_string()) continue;
                    int32_t tok_id = -1;
                    if (specials && specials->is_object()) {
                        if (const auto* sp = specials->find(id_str->str_val); sp && sp->is_object()) {
                            if (const auto* ids = sp->find("ids"); ids && ids->is_array() && !ids->arr_val.empty()) {
                                tok_id = static_cast<int32_t>(ids->arr_val[0].as_int(-1));
                            }
                        }
                    }
                    if (tok_id < 0) {
                        tok_id = token_to_id(id_str->str_val);
                    }
                    if (tok_id >= 0) {
                        items.push_back(PostItem{false, tok_id});
                    }
                }
            }
            if (!items.empty()) {
                post_template_ = std::move(items);
            }
        }
    }

    std::vector<TextSegment> split_added_tokens(const std::string& text) const {
        if (added_tokens_.empty()) {
            return {TextSegment{text, false, -1}};
        }
        std::vector<TextSegment> out;
        size_t pos = 0;
        size_t chunk_start = 0;
        const size_t n = text.size();

        while (pos < n) {
            const AddedToken* matched = nullptr;
            for (const auto& at : added_tokens_) {
                const size_t len = at.content.size();
                if (len == 0 || pos + len > n) continue;
                if (text.compare(pos, len, at.content) != 0) continue;
                if (at.single_word) {
                    if (pos > 0) {
                        uint32_t prev_cp = static_cast<uint8_t>(text[pos - 1]);
                        if (detail::is_word_char(prev_cp)) continue;
                    }
                    if (pos + len < n) {
                        uint32_t next_cp = 0;
                        detail::utf8_next(text, pos + len, next_cp);
                        if (detail::is_word_char(next_cp)) continue;
                    }
                }
                matched = &at;
                break;  // added_tokens_ is sorted longest-first.
            }

            if (matched != nullptr) {
                size_t seg_end = pos;
                if (matched->lstrip) {
                    while (seg_end > chunk_start &&
                           (text[seg_end - 1] == ' ' || text[seg_end - 1] == '\t' ||
                            text[seg_end - 1] == '\n' || text[seg_end - 1] == '\r')) {
                        --seg_end;
                    }
                }
                if (seg_end > chunk_start) {
                    out.push_back(TextSegment{text.substr(chunk_start, seg_end - chunk_start), false, -1});
                }
                out.push_back(TextSegment{matched->content, true, matched->id});
                pos += matched->content.size();
                if (matched->rstrip) {
                    while (pos < n &&
                           (text[pos] == ' ' || text[pos] == '\t' ||
                            text[pos] == '\n' || text[pos] == '\r')) {
                        ++pos;
                    }
                }
                chunk_start = pos;
            } else {
                uint32_t cp = 0;
                pos = detail::utf8_next(text, pos, cp);
            }
        }
        if (chunk_start < n) {
            out.push_back(TextSegment{text.substr(chunk_start), false, -1});
        }
        return out;
    }

    std::string apply_normalizers(std::string text) const {
        for (const auto& step : normalizers_) {
            if (step.type == "Replace" && !step.pattern.empty()) {
                text = detail::replace_all(std::move(text), step.pattern, step.content);
            } else if (step.type == "Prepend" && !text.empty()) {
                text = step.prepend + text;
            } else if (step.type == "Strip") {
                if (step.strip_left) {
                    size_t i = 0;
                    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
                    text.erase(0, i);
                }
                if (step.strip_right) {
                    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\n' || text.back() == '\r')) {
                        text.pop_back();
                    }
                }
            } else if (step.type == "Lowercase") {
                for (char& c : text) {
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                }
            }
        }
        return text;
    }

    std::vector<std::string> apply_pre_tokenizers(const std::string& text) const {
        std::vector<std::string> pieces = {text};
        for (const auto& step : pre_tokenizers_) {
            std::vector<std::string> next_pieces;
            if (step.type == "ByteLevel") {
                for (size_t idx = 0; idx < pieces.size(); ++idx) {
                    std::string s = pieces[idx];
                    if (step.add_prefix_space && !s.empty() && s[0] != ' ') {
                        s.insert(s.begin(), ' ');
                    }
                    if (step.use_regex) {
                        for (const auto& part : detail::gpt2_regex_split(s)) {
                            next_pieces.push_back(encode_bytes_to_unicode(part));
                        }
                    } else {
                        next_pieces.push_back(encode_bytes_to_unicode(s));
                    }
                }
            } else if (step.type == "Metaspace") {
                for (size_t idx = 0; idx < pieces.size(); ++idx) {
                    std::string s = detail::replace_all(pieces[idx], " ", step.replacement);
                    const bool should_prepend =
                        (step.prepend_scheme == "always") ||
                        (step.prepend_scheme == "first" && idx == 0);
                    if (should_prepend && !s.empty() &&
                        s.compare(0, step.replacement.size(), step.replacement) != 0) {
                        s = step.replacement + s;
                    }
                    if (!step.split) {
                        next_pieces.push_back(std::move(s));
                    } else {
                        // Split before each replacement marker except at position 0.
                        size_t start = 0;
                        size_t search_from = 0;
                        if (s.compare(0, step.replacement.size(), step.replacement) == 0) {
                            search_from = step.replacement.size();
                        }
                        while (search_from < s.size()) {
                            const size_t found = s.find(step.replacement, search_from);
                            if (found == std::string::npos) break;
                            if (found > start) {
                                next_pieces.push_back(s.substr(start, found - start));
                            }
                            start = found;
                            search_from = found + step.replacement.size();
                        }
                        if (start < s.size()) {
                            next_pieces.push_back(s.substr(start));
                        }
                    }
                }
            } else if (step.type == "WhitespaceSplit" || step.type == "Whitespace") {
                for (const auto& s : pieces) {
                    size_t i = 0;
                    while (i < s.size()) {
                        uint32_t cp = 0;
                        size_t np = detail::utf8_next(s, i, cp);
                        if (detail::is_unicode_space(cp)) {
                            i = np;
                            continue;
                        }
                        const size_t start = i;
                        i = np;
                        while (i < s.size()) {
                            uint32_t cp2 = 0;
                            const size_t np2 = detail::utf8_next(s, i, cp2);
                            if (detail::is_unicode_space(cp2)) break;
                            i = np2;
                        }
                        next_pieces.push_back(s.substr(start, i - start));
                    }
                }
            } else if (step.type == "Split" && !step.pattern.empty()) {
                for (const auto& s : pieces) {
                    size_t start = 0;
                    while (start < s.size()) {
                        const size_t found = s.find(step.pattern, start);
                        if (found == std::string::npos) {
                            next_pieces.push_back(s.substr(start));
                            break;
                        }
                        if (step.behavior == "Removed") {
                            if (found > start) next_pieces.push_back(s.substr(start, found - start));
                            start = found + step.pattern.size();
                        } else if (step.behavior == "MergedWithPrevious") {
                            next_pieces.push_back(s.substr(start, found + step.pattern.size() - start));
                            start = found + step.pattern.size();
                        } else if (step.behavior == "MergedWithNext") {
                            if (found > start) next_pieces.push_back(s.substr(start, found - start));
                            const size_t next_found = s.find(step.pattern, found + step.pattern.size());
                            if (next_found == std::string::npos) {
                                next_pieces.push_back(s.substr(found));
                                start = s.size();
                            } else {
                                next_pieces.push_back(s.substr(found, next_found - found));
                                start = next_found;
                            }
                        } else {
                            // Isolated
                            if (found > start) next_pieces.push_back(s.substr(start, found - start));
                            next_pieces.push_back(step.pattern);
                            start = found + step.pattern.size();
                        }
                    }
                }
            } else {
                next_pieces = std::move(pieces);
            }
            pieces = std::move(next_pieces);
        }
        return pieces;
    }

    void encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const {
        // Fast path: whole piece already in vocab and no merges needed if single codepoint.
        std::vector<std::string> syms;
        size_t pos = 0;
        while (pos < piece.size()) {
            uint32_t cp = 0;
            const size_t next = detail::utf8_next(piece, pos, cp);
            syms.emplace_back(piece.substr(pos, next - pos));
            pos = next;
        }
        if (syms.empty()) return;

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                const auto it = merge_ranks_.find({syms[i], syms[i + 1]});
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) {
                break;
            }
            const std::string first = syms[best_idx];
            const std::string second = syms[best_idx + 1];
            const std::string merged = first + second;

            std::vector<std::string> next_syms;
            next_syms.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == first && syms[i + 1] == second) {
                    next_syms.push_back(merged);
                    i += 2;
                } else {
                    next_syms.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms = std::move(next_syms);
        }

        for (const auto& sym : syms) {
            const auto it = vocab_.find(sym);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else if (byte_fallback_) {
                for (unsigned char b : sym) {
                    char hex_buf[8];
                    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", static_cast<unsigned>(b));
                    const auto bit = vocab_.find(hex_buf);
                    if (bit != vocab_.end()) {
                        out.push_back(bit->second);
                    } else if (unk_id_ >= 0) {
                        out.push_back(unk_id_);
                    }
                }
            } else if (unk_id_ >= 0) {
                out.push_back(unk_id_);
            }
        }
    }

    void encode_unigram_piece(const std::string& piece, std::vector<int32_t>& out) const {
        const size_t n = piece.size();
        if (n == 0) return;

        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::vector<double> best(n + 1, neg_inf);
        std::vector<size_t> prev(n + 1, 0);
        std::vector<int32_t> best_id(n + 1, unk_id_);
        best[0] = 0.0;

        size_t i = 0;
        while (i < n) {
            uint32_t cp = 0;
            const size_t next_cp = detail::utf8_next(piece, i, cp);
            if (std::isfinite(best[i])) {
                bool has_single = false;
                int32_t node = 0;
                for (size_t j = i; j < n; ++j) {
                    const uint8_t b = static_cast<uint8_t>(piece[j]);
                    int32_t child = -1;
                    for (const auto& edge : trie_[static_cast<size_t>(node)].children) {
                        if (edge.first == b) {
                            child = edge.second;
                            break;
                        }
                    }
                    if (child < 0) break;
                    node = child;
                    const auto& tnode = trie_[static_cast<size_t>(node)];
                    if (tnode.token_id >= 0) {
                        const size_t end_pos = j + 1;
                        if (end_pos == next_cp) {
                            has_single = true;
                        }
                        const double cand = best[i] + tnode.score;
                        if (cand > best[end_pos]) {
                            best[end_pos] = cand;
                            prev[end_pos] = i;
                            best_id[end_pos] = tnode.token_id;
                        }
                    }
                }
                if (!has_single) {
                    const double cand = best[i] + unk_score_;
                    if (cand > best[next_cp]) {
                        best[next_cp] = cand;
                        prev[next_cp] = i;
                        best_id[next_cp] = unk_id_;
                    }
                }
            }
            i = next_cp;
        }

        std::vector<int32_t> rev;
        size_t cur = n;
        while (cur > 0) {
            rev.push_back(best_id[cur]);
            cur = prev[cur];
        }
        // Collapse consecutive unk_id tokens to match SentencePiece / HF Unigram.
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
            if (*it == unk_id_ && !out.empty() && out.back() == unk_id_) {
                continue;
            }
            out.push_back(*it);
        }
    }

    std::string apply_decoders(std::vector<std::string> tokens) const {
        if (decoders_.empty()) {
            std::string joined;
            for (const auto& t : tokens) joined += t;
            return joined;
        }

        for (const auto& step : decoders_) {
            if (step.type == "ByteLevel") {
                std::string joined;
                for (const auto& t : tokens) joined += t;
                tokens = {decode_unicode_to_bytes(joined)};
            } else if (step.type == "Metaspace") {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    tokens[i] = detail::replace_all(std::move(tokens[i]), step.replacement, " ");
                    if (i == 0 && step.prepend_scheme != "never" &&
                        !tokens[i].empty() && tokens[i][0] == ' ') {
                        tokens[i].erase(0, 1);
                    }
                }
            } else if (step.type == "Replace" && !step.pattern.empty()) {
                for (auto& t : tokens) {
                    t = detail::replace_all(std::move(t), step.pattern, step.content);
                }
            } else if (step.type == "Strip") {
                for (auto& t : tokens) {
                    int stripped = 0;
                    while (stripped < step.strip_start && !step.strip_content.empty() &&
                           t.size() >= step.strip_content.size() &&
                           t.compare(0, step.strip_content.size(), step.strip_content) == 0) {
                        t.erase(0, step.strip_content.size());
                        ++stripped;
                    }
                    stripped = 0;
                    while (stripped < step.strip_stop && !step.strip_content.empty() &&
                           t.size() >= step.strip_content.size() &&
                           t.compare(t.size() - step.strip_content.size(),
                                     step.strip_content.size(), step.strip_content) == 0) {
                        t.erase(t.size() - step.strip_content.size());
                        ++stripped;
                    }
                }
            } else if (step.type == "ByteFallback") {
                std::vector<std::string> next_tokens;
                std::string byte_buf;
                auto flush_bytes = [&]() {
                    if (!byte_buf.empty()) {
                        next_tokens.push_back(std::move(byte_buf));
                        byte_buf.clear();
                    }
                };
                for (const auto& t : tokens) {
                    if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
                        char* endp = nullptr;
                        const unsigned long v = std::strtoul(t.c_str() + 3, &endp, 16);
                        if (endp == t.c_str() + 5 && v <= 0xFF) {
                            byte_buf.push_back(static_cast<char>(v));
                            continue;
                        }
                    }
                    flush_bytes();
                    next_tokens.push_back(t);
                }
                flush_bytes();
                tokens = std::move(next_tokens);
            } else if (step.type == "Fuse") {
                std::string joined;
                for (const auto& t : tokens) joined += t;
                tokens = {std::move(joined)};
            }
        }

        std::string out;
        for (const auto& t : tokens) out += t;
        return out;
    }

    std::string model_type_ = "BPE";
    bool byte_fallback_ = false;
    int32_t unk_id_ = -1;
    double unk_score_ = -10.0;

    std::array<std::string, 256> byte_to_unicode_;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_set<int32_t> special_ids_;
    std::vector<AddedToken> added_tokens_;

    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merge_ranks_;
    std::vector<double> unigram_scores_;
    std::vector<TrieNode> trie_;

    std::vector<NormalizerStep> normalizers_;
    std::vector<PreTokStep> pre_tokenizers_;
    std::vector<DecoderStep> decoders_;
    std::vector<PostItem> post_template_;
};

}  // namespace mate::runtime
