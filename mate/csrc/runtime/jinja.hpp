#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mate::runtime {

struct JinjaValue;
using JinjaArray = std::vector<JinjaValue>;
using JinjaObject = std::vector<std::pair<std::string, JinjaValue>>;

struct JinjaNamespace {
    JinjaObject fields;

    JinjaValue* find(std::string_view key) noexcept;
    const JinjaValue* find(std::string_view key) const noexcept;
    void set(const std::string& key, JinjaValue val);
};

struct JinjaValue {
    enum class Kind {
        Undefined,
        Null,
        Bool,
        Int,
        Float,
        String,
        Array,
        Object,
        Namespace,
    };

    Kind kind = Kind::Undefined;
    bool bool_val = false;
    int64_t int_val = 0;
    double float_val = 0.0;
    std::string str_val;
    JinjaArray arr_val;
    JinjaObject obj_val;
    std::shared_ptr<JinjaNamespace> ns_val;

    JinjaValue() = default;

    static JinjaValue undefined() { return JinjaValue{}; }
    static JinjaValue null() {
        JinjaValue v;
        v.kind = Kind::Null;
        return v;
    }
    static JinjaValue from_bool(bool b) {
        JinjaValue v;
        v.kind = Kind::Bool;
        v.bool_val = b;
        return v;
    }
    static JinjaValue from_int(int64_t x) {
        JinjaValue v;
        v.kind = Kind::Int;
        v.int_val = x;
        return v;
    }
    static JinjaValue from_float(double x) {
        JinjaValue v;
        v.kind = Kind::Float;
        v.float_val = x;
        return v;
    }
    static JinjaValue from_string(std::string s) {
        JinjaValue v;
        v.kind = Kind::String;
        v.str_val = std::move(s);
        return v;
    }
    static JinjaValue from_array(JinjaArray arr) {
        JinjaValue v;
        v.kind = Kind::Array;
        v.arr_val = std::move(arr);
        return v;
    }
    static JinjaValue from_object(JinjaObject obj) {
        JinjaValue v;
        v.kind = Kind::Object;
        v.obj_val = std::move(obj);
        return v;
    }
    static JinjaValue make_namespace(JinjaObject fields = {}) {
        JinjaValue v;
        v.kind = Kind::Namespace;
        v.ns_val = std::make_shared<JinjaNamespace>();
        v.ns_val->fields = std::move(fields);
        return v;
    }

    bool is_undefined() const noexcept { return kind == Kind::Undefined; }
    bool is_null() const noexcept { return kind == Kind::Null; }
    bool is_bool() const noexcept { return kind == Kind::Bool; }
    bool is_int() const noexcept { return kind == Kind::Int; }
    bool is_float() const noexcept { return kind == Kind::Float; }
    bool is_number() const noexcept { return kind == Kind::Int || kind == Kind::Float; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_array() const noexcept { return kind == Kind::Array; }
    bool is_object() const noexcept { return kind == Kind::Object; }
    bool is_namespace() const noexcept { return kind == Kind::Namespace; }

    bool is_truthy() const noexcept {
        switch (kind) {
            case Kind::Undefined:
            case Kind::Null: return false;
            case Kind::Bool: return bool_val;
            case Kind::Int: return int_val != 0;
            case Kind::Float: return float_val != 0.0;
            case Kind::String: return !str_val.empty();
            case Kind::Array: return !arr_val.empty();
            case Kind::Object: return !obj_val.empty();
            case Kind::Namespace: return true;
        }
        return false;
    }

    double as_double() const noexcept {
        if (kind == Kind::Float) return float_val;
        if (kind == Kind::Int) return static_cast<double>(int_val);
        if (kind == Kind::Bool) return bool_val ? 1.0 : 0.0;
        return 0.0;
    }

    int64_t as_int() const noexcept {
        if (kind == Kind::Int) return int_val;
        if (kind == Kind::Float) return static_cast<int64_t>(float_val);
        if (kind == Kind::Bool) return bool_val ? 1 : 0;
        return 0;
    }

    const JinjaValue* find_key(std::string_view key) const noexcept {
        if (kind == Kind::Object) {
            for (const auto& kv : obj_val) {
                if (kv.first == key) return &kv.second;
            }
        } else if (kind == Kind::Namespace && ns_val) {
            return ns_val->find(key);
        }
        return nullptr;
    }

    void set_key(const std::string& key, JinjaValue val) {
        if (kind == Kind::Namespace && ns_val) {
            ns_val->set(key, std::move(val));
            return;
        }
        if (kind == Kind::Object) {
            for (auto& kv : obj_val) {
                if (kv.first == key) {
                    kv.second = std::move(val);
                    return;
                }
            }
            obj_val.emplace_back(key, std::move(val));
        }
    }

    std::string to_string() const {
        switch (kind) {
            case Kind::Undefined: return "";
            case Kind::Null: return "None";
            case Kind::Bool: return bool_val ? "True" : "False";
            case Kind::Int: return std::to_string(int_val);
            case Kind::Float: {
                std::ostringstream oss;
                oss << float_val;
                return oss.str();
            }
            case Kind::String: return str_val;
            case Kind::Array: {
                std::string out = "[";
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i > 0) out += ", ";
                    out += arr_val[i].repr();
                }
                out += "]";
                return out;
            }
            case Kind::Object: {
                std::string out = "{";
                for (size_t i = 0; i < obj_val.size(); ++i) {
                    if (i > 0) out += ", ";
                    out += "'" + obj_val[i].first + "': " + obj_val[i].second.repr();
                }
                out += "}";
                return out;
            }
            case Kind::Namespace: return "<Namespace>";
        }
        return "";
    }

    std::string repr() const {
        if (kind == Kind::String) {
            return "'" + str_val + "'";
        }
        return to_string();
    }

    bool equals(const JinjaValue& other) const noexcept {
        if ((is_number() || is_bool()) && (other.is_number() || other.is_bool())) {
            if (kind == Kind::Float || other.kind == Kind::Float) {
                return as_double() == other.as_double();
            }
            return as_int() == other.as_int();
        }
        if (kind != other.kind) return false;
        switch (kind) {
            case Kind::Undefined:
            case Kind::Null: return true;
            case Kind::Bool: return bool_val == other.bool_val;
            case Kind::Int: return int_val == other.int_val;
            case Kind::Float: return float_val == other.float_val;
            case Kind::String: return str_val == other.str_val;
            case Kind::Array:
                if (arr_val.size() != other.arr_val.size()) return false;
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (!arr_val[i].equals(other.arr_val[i])) return false;
                }
                return true;
            case Kind::Object:
                if (obj_val.size() != other.obj_val.size()) return false;
                for (const auto& kv : obj_val) {
                    const auto* ov = other.find_key(kv.first);
                    if (!ov || !kv.second.equals(*ov)) return false;
                }
                return true;
            case Kind::Namespace:
                return ns_val == other.ns_val;
        }
        return false;
    }

    // Parse a JSON string directly into a JinjaValue tree for convenient C++ callers.
    static JinjaValue from_json_string(std::string_view src);
};

inline JinjaValue* JinjaNamespace::find(std::string_view key) noexcept {
    for (auto& kv : fields) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline const JinjaValue* JinjaNamespace::find(std::string_view key) const noexcept {
    for (const auto& kv : fields) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline void JinjaNamespace::set(const std::string& key, JinjaValue val) {
    for (auto& kv : fields) {
        if (kv.first == key) {
            kv.second = std::move(val);
            return;
        }
    }
    fields.emplace_back(key, std::move(val));
}

namespace jinja_detail {

inline void append_utf8(std::string& out, uint32_t cp) {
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

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view s) : src_(s) {}

    JinjaValue parse() {
        skip_ws();
        JinjaValue v = parse_val();
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Trailing characters in JinjaValue JSON");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return src_[pos_];
    }

    uint32_t hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("Bad unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("Bad hex digit");
        }
        return v;
    }

    std::string parse_str() {
        ++pos_;  // '"'
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("Unterminated escape");
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JinjaValue parse_val() {
        skip_ws();
        const char c = peek();
        if (c == '"') return JinjaValue::from_string(parse_str());
        if (c == '{') {
            ++pos_;
            JinjaObject obj;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return JinjaValue::from_object(std::move(obj));
            }
            while (true) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (peek() != ':') throw std::runtime_error("Expected ':'");
                ++pos_;
                obj.emplace_back(std::move(k), parse_val());
                skip_ws();
                if (peek() == '}') {
                    ++pos_;
                    return JinjaValue::from_object(std::move(obj));
                }
                if (peek() != ',') throw std::runtime_error("Expected ','");
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            JinjaArray arr;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return JinjaValue::from_array(std::move(arr));
            }
            while (true) {
                arr.push_back(parse_val());
                skip_ws();
                if (peek() == ']') {
                    ++pos_;
                    return JinjaValue::from_array(std::move(arr));
                }
                if (peek() != ',') throw std::runtime_error("Expected ','");
                ++pos_;
            }
        }
        if (c == 't') {
            if (src_.substr(pos_, 4) != "true") throw std::runtime_error("Expected true");
            pos_ += 4;
            return JinjaValue::from_bool(true);
        }
        if (c == 'f') {
            if (src_.substr(pos_, 5) != "false") throw std::runtime_error("Expected false");
            pos_ += 5;
            return JinjaValue::from_bool(false);
        }
        if (c == 'n') {
            if (src_.substr(pos_, 4) != "null") throw std::runtime_error("Expected null");
            pos_ += 4;
            return JinjaValue::null();
        }
        const size_t start = pos_;
        bool is_flt = false;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_flt = true;
            ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_flt = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string tok(src_.substr(start, pos_ - start));
        if (is_flt) return JinjaValue::from_float(std::strtod(tok.c_str(), nullptr));
        return JinjaValue::from_int(std::strtoll(tok.c_str(), nullptr, 10));
    }

    std::string_view src_;
    size_t pos_ = 0;
};

// Matches Python jinja2 htmlsafe_json_dumps (sorted keys, ", " / ": ", HTML-safe escapes).
inline void serialize_json(const JinjaValue& v, std::string& out, bool htmlsafe, int indent, int depth) {
    auto write_indent = [&](int d) {
        out.push_back('\n');
        out.append(static_cast<size_t>(d * indent), ' ');
    };

    switch (v.kind) {
        case JinjaValue::Kind::Undefined:
        case JinjaValue::Kind::Null:
            out += "null";
            return;
        case JinjaValue::Kind::Bool:
            out += v.bool_val ? "true" : "false";
            return;
        case JinjaValue::Kind::Int:
            out += std::to_string(v.int_val);
            return;
        case JinjaValue::Kind::Float: {
            std::ostringstream oss;
            oss << v.float_val;
            out += oss.str();
            return;
        }
        case JinjaValue::Kind::String: {
            out.push_back('"');
            for (unsigned char c : v.str_val) {
                switch (c) {
                    case '"': out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\b': out += "\\b"; break;
                    case '\f': out += "\\f"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    case '<': out += htmlsafe ? "\\u003c" : "<"; break;
                    case '>': out += htmlsafe ? "\\u003e" : ">"; break;
                    case '&': out += htmlsafe ? "\\u0026" : "&"; break;
                    case '\'': out += htmlsafe ? "\\u0027" : "'"; break;
                    default:
                        if (c < 0x20) {
                            char buf[8];
                            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                            out += buf;
                        } else {
                            out.push_back(static_cast<char>(c));
                        }
                        break;
                }
            }
            out.push_back('"');
            return;
        }
        case JinjaValue::Kind::Array: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out += (indent >= 0 ? "," : ", ");
                if (indent >= 0) write_indent(depth + 1);
                serialize_json(v.arr_val[i], out, htmlsafe, indent, depth + 1);
            }
            if (indent >= 0 && !v.arr_val.empty()) write_indent(depth);
            out.push_back(']');
            return;
        }
        case JinjaValue::Kind::Object:
        case JinjaValue::Kind::Namespace: {
            const JinjaObject& obj =
                (v.kind == JinjaValue::Kind::Namespace && v.ns_val) ? v.ns_val->fields : v.obj_val;
            std::vector<size_t> order(obj.size());
            for (size_t i = 0; i < obj.size(); ++i) order[i] = i;
            if (htmlsafe) {
                std::sort(order.begin(), order.end(),
                          [&](size_t a, size_t b) { return obj[a].first < obj[b].first; });
            }
            out.push_back('{');
            for (size_t i = 0; i < order.size(); ++i) {
                if (i > 0) out += (indent >= 0 ? "," : ", ");
                if (indent >= 0) write_indent(depth + 1);
                serialize_json(JinjaValue::from_string(obj[order[i]].first), out, htmlsafe, -1, 0);
                out += ": ";
                serialize_json(obj[order[i]].second, out, htmlsafe, indent, depth + 1);
            }
            if (indent >= 0 && !order.empty()) write_indent(depth);
            out.push_back('}');
            return;
        }
    }
}

inline std::string strip_str(const std::string& s, const std::string* chars, bool left, bool right) {
    auto is_trim = [&](char c) -> bool {
        if (chars != nullptr) {
            return chars->find(c) != std::string::npos;
        }
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    size_t start = 0;
    size_t end = s.size();
    if (left) {
        while (start < end && is_trim(s[start])) ++start;
    }
    if (right) {
        while (end > start && is_trim(s[end - 1])) --end;
    }
    return s.substr(start, end - start);
}

enum class TokKind {
    Eof,
    Ident,
    Int,
    Float,
    String,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Colon,
    Pipe,
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    FloorDiv,
    Percent,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Assign,
};

struct ExprTok {
    TokKind kind = TokKind::Eof;
    std::string text;
    int64_t int_val = 0;
    double float_val = 0.0;
};

inline std::vector<ExprTok> lex_expr(std::string_view src) {
    std::vector<ExprTok> toks;
    size_t i = 0;
    const size_t n = src.size();

    while (i < n) {
        const char c = src[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++i;
            continue;
        }
        if (c == '\'' || c == '"') {
            const char quote = c;
            ++i;
            std::string val;
            while (i < n && src[i] != quote) {
                if (src[i] == '\\' && i + 1 < n) {
                    const char esc = src[++i];
                    switch (esc) {
                        case 'n': val.push_back('\n'); break;
                        case 'r': val.push_back('\r'); break;
                        case 't': val.push_back('\t'); break;
                        case '\\': val.push_back('\\'); break;
                        case '\'': val.push_back('\''); break;
                        case '"': val.push_back('"'); break;
                        default: val.push_back(esc); break;
                    }
                    ++i;
                } else {
                    val.push_back(src[i++]);
                }
            }
            if (i >= n) throw std::runtime_error("Unterminated string literal in Jinja expression");
            ++i;
            ExprTok t;
            t.kind = TokKind::String;
            t.text = std::move(val);
            toks.push_back(std::move(t));
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            const size_t start = i;
            bool is_flt = false;
            while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
            if (i + 1 < n && src[i] == '.' && std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                is_flt = true;
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
            }
            ExprTok t;
            t.text = std::string(src.substr(start, i - start));
            if (is_flt) {
                t.kind = TokKind::Float;
                t.float_val = std::strtod(t.text.c_str(), nullptr);
            } else {
                t.kind = TokKind::Int;
                t.int_val = std::strtoll(t.text.c_str(), nullptr, 10);
            }
            toks.push_back(std::move(t));
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            const size_t start = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            ExprTok t;
            t.kind = TokKind::Ident;
            t.text = std::string(src.substr(start, i - start));
            toks.push_back(std::move(t));
            continue;
        }
        auto push_op = [&](TokKind k, size_t len) {
            ExprTok t;
            t.kind = k;
            t.text = std::string(src.substr(i, len));
            toks.push_back(std::move(t));
            i += len;
        };
        if (i + 1 < n) {
            const std::string_view two = src.substr(i, 2);
            if (two == "==") { push_op(TokKind::Eq, 2); continue; }
            if (two == "!=") { push_op(TokKind::Ne, 2); continue; }
            if (two == "<=") { push_op(TokKind::Le, 2); continue; }
            if (two == ">=") { push_op(TokKind::Ge, 2); continue; }
            if (two == "//") { push_op(TokKind::FloorDiv, 2); continue; }
        }
        switch (c) {
            case '(': push_op(TokKind::LParen, 1); break;
            case ')': push_op(TokKind::RParen, 1); break;
            case '[': push_op(TokKind::LBracket, 1); break;
            case ']': push_op(TokKind::RBracket, 1); break;
            case '{': push_op(TokKind::LBrace, 1); break;
            case '}': push_op(TokKind::RBrace, 1); break;
            case '.': push_op(TokKind::Dot, 1); break;
            case ',': push_op(TokKind::Comma, 1); break;
            case ':': push_op(TokKind::Colon, 1); break;
            case '|': push_op(TokKind::Pipe, 1); break;
            case '~': push_op(TokKind::Tilde, 1); break;
            case '+': push_op(TokKind::Plus, 1); break;
            case '-': push_op(TokKind::Minus, 1); break;
            case '*': push_op(TokKind::Star, 1); break;
            case '/': push_op(TokKind::Slash, 1); break;
            case '%': push_op(TokKind::Percent, 1); break;
            case '<': push_op(TokKind::Lt, 1); break;
            case '>': push_op(TokKind::Gt, 1); break;
            case '=': push_op(TokKind::Assign, 1); break;
            default:
                throw std::runtime_error(std::string("Unexpected character in Jinja expression: ") + c);
        }
    }
    toks.push_back(ExprTok{TokKind::Eof, "", 0, 0.0});
    return toks;
}

struct Expr {
    enum class Kind {
        Literal,
        Var,
        List,
        Dict,
        Unary,
        Binary,
        Ternary,
        GetAttr,
        GetItem,
        Slice,
        Call,
        MethodCall,
        Filter,
        Test,
    };

    Kind kind = Kind::Literal;
    JinjaValue literal;
    std::string name;
    std::string op;
    bool negated = false;
    std::shared_ptr<Expr> lhs;
    std::shared_ptr<Expr> rhs;
    std::shared_ptr<Expr> third;
    std::vector<std::shared_ptr<Expr>> args;
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> kwargs;
    std::vector<std::pair<std::shared_ptr<Expr>, std::shared_ptr<Expr>>> dict_entries;
};

using ExprPtr = std::shared_ptr<Expr>;

class ExprParser {
public:
    explicit ExprParser(std::vector<ExprTok> toks) : toks_(std::move(toks)) {}

    ExprPtr parse_expression() {
        ExprPtr e = parse_ternary();
        return e;
    }

    bool at_end() const noexcept { return peek().kind == TokKind::Eof; }
    const ExprTok& peek(size_t offset = 0) const noexcept {
        const size_t idx = pos_ + offset;
        return idx < toks_.size() ? toks_[idx] : toks_.back();
    }

    const ExprTok& consume() {
        const ExprTok& t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }

    bool match_ident(std::string_view word) {
        if (peek().kind == TokKind::Ident && peek().text == word) {
            consume();
            return true;
        }
        return false;
    }

    bool match(TokKind k) {
        if (peek().kind == k) {
            consume();
            return true;
        }
        return false;
    }

    void expect(TokKind k, const char* msg) {
        if (!match(k)) throw std::runtime_error(msg);
    }

private:
    ExprPtr parse_ternary() {
        ExprPtr true_expr = parse_or();
        if (match_ident("if")) {
            ExprPtr cond = parse_or();
            ExprPtr false_expr;
            if (match_ident("else")) {
                false_expr = parse_ternary();
            } else {
                false_expr = std::make_shared<Expr>();
                false_expr->kind = Expr::Kind::Literal;
                false_expr->literal = JinjaValue::from_string("");
            }
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Ternary;
            e->lhs = cond;
            e->rhs = true_expr;
            e->third = false_expr;
            return e;
        }
        return true_expr;
    }

    ExprPtr parse_or() {
        ExprPtr left = parse_and();
        while (match_ident("or")) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op = "or";
            e->lhs = left;
            e->rhs = parse_and();
            left = e;
        }
        return left;
    }

    ExprPtr parse_and() {
        ExprPtr left = parse_not();
        while (match_ident("and")) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op = "and";
            e->lhs = left;
            e->rhs = parse_not();
            left = e;
        }
        return left;
    }

    ExprPtr parse_not() {
        if (match_ident("not")) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Unary;
            e->op = "not";
            e->lhs = parse_not();
            return e;
        }
        return parse_compare();
    }

    ExprPtr parse_compare() {
        ExprPtr left = parse_concat();
        while (true) {
            if (match(TokKind::Eq)) {
                left = make_bin("==", left, parse_concat());
            } else if (match(TokKind::Ne)) {
                left = make_bin("!=", left, parse_concat());
            } else if (match(TokKind::Lt)) {
                left = make_bin("<", left, parse_concat());
            } else if (match(TokKind::Le)) {
                left = make_bin("<=", left, parse_concat());
            } else if (match(TokKind::Gt)) {
                left = make_bin(">", left, parse_concat());
            } else if (match(TokKind::Ge)) {
                left = make_bin(">=", left, parse_concat());
            } else if (match_ident("in")) {
                left = make_bin("in", left, parse_concat());
            } else if (peek().kind == TokKind::Ident && peek().text == "not" &&
                       peek(1).kind == TokKind::Ident && peek(1).text == "in") {
                consume();
                consume();
                left = make_bin("not in", left, parse_concat());
            } else if (match_ident("is")) {
                bool neg = match_ident("not");
                const ExprTok& tname = consume();
                if (tname.kind != TokKind::Ident) {
                    throw std::runtime_error("Expected test name after 'is'");
                }
                auto e = std::make_shared<Expr>();
                e->kind = Expr::Kind::Test;
                e->lhs = left;
                e->name = tname.text;
                e->negated = neg;
                if (match(TokKind::LParen)) {
                    parse_call_args(e->args, e->kwargs);
                    expect(TokKind::RParen, "Expected ')' after test arguments");
                }
                left = e;
            } else {
                break;
            }
        }
        return left;
    }

    ExprPtr parse_concat() {
        ExprPtr left = parse_add();
        while (match(TokKind::Tilde)) {
            left = make_bin("~", left, parse_add());
        }
        return left;
    }

    ExprPtr parse_add() {
        ExprPtr left = parse_mul();
        while (true) {
            if (match(TokKind::Plus)) {
                left = make_bin("+", left, parse_mul());
            } else if (match(TokKind::Minus)) {
                left = make_bin("-", left, parse_mul());
            } else {
                break;
            }
        }
        return left;
    }

    ExprPtr parse_mul() {
        ExprPtr left = parse_unary();
        while (true) {
            if (match(TokKind::Star)) {
                left = make_bin("*", left, parse_unary());
            } else if (match(TokKind::Slash)) {
                left = make_bin("/", left, parse_unary());
            } else if (match(TokKind::FloorDiv)) {
                left = make_bin("//", left, parse_unary());
            } else if (match(TokKind::Percent)) {
                left = make_bin("%", left, parse_unary());
            } else {
                break;
            }
        }
        return left;
    }

    ExprPtr parse_unary() {
        if (match(TokKind::Minus)) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Unary;
            e->op = "-";
            e->lhs = parse_unary();
            return e;
        }
        if (match(TokKind::Plus)) {
            return parse_unary();
        }
        return parse_filter();
    }

    ExprPtr parse_filter() {
        ExprPtr left = parse_postfix();
        while (match(TokKind::Pipe)) {
            const ExprTok& fname = consume();
            if (fname.kind != TokKind::Ident) {
                throw std::runtime_error("Expected filter name after '|'");
            }
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Filter;
            e->lhs = left;
            e->name = fname.text;
            if (match(TokKind::LParen)) {
                parse_call_args(e->args, e->kwargs);
                expect(TokKind::RParen, "Expected ')' after filter arguments");
            }
            left = e;
        }
        return left;
    }

    ExprPtr parse_postfix() {
        ExprPtr cur = parse_primary();
        while (true) {
            if (match(TokKind::Dot)) {
                const ExprTok& attr = consume();
                if (attr.kind != TokKind::Ident) {
                    throw std::runtime_error("Expected attribute name after '.'");
                }
                if (match(TokKind::LParen)) {
                    auto e = std::make_shared<Expr>();
                    e->kind = Expr::Kind::MethodCall;
                    e->lhs = cur;
                    e->name = attr.text;
                    parse_call_args(e->args, e->kwargs);
                    expect(TokKind::RParen, "Expected ')' after method arguments");
                    cur = e;
                } else {
                    auto e = std::make_shared<Expr>();
                    e->kind = Expr::Kind::GetAttr;
                    e->lhs = cur;
                    e->name = attr.text;
                    cur = e;
                }
            } else if (match(TokKind::LBracket)) {
                ExprPtr first;
                if (peek().kind != TokKind::Colon) {
                    first = parse_expression();
                }
                if (match(TokKind::Colon)) {
                    ExprPtr second;
                    if (peek().kind != TokKind::RBracket && peek().kind != TokKind::Colon) {
                        second = parse_expression();
                    }
                    ExprPtr step;
                    if (match(TokKind::Colon)) {
                        if (peek().kind != TokKind::RBracket) {
                            step = parse_expression();
                        }
                    }
                    expect(TokKind::RBracket, "Expected ']' after slice");
                    auto e = std::make_shared<Expr>();
                    e->kind = Expr::Kind::Slice;
                    e->lhs = cur;
                    e->rhs = first;
                    e->third = second;
                    if (step) e->args.push_back(step);
                    cur = e;
                } else {
                    expect(TokKind::RBracket, "Expected ']' after subscript");
                    auto e = std::make_shared<Expr>();
                    e->kind = Expr::Kind::GetItem;
                    e->lhs = cur;
                    e->rhs = first;
                    cur = e;
                }
            } else if (match(TokKind::LParen)) {
                auto e = std::make_shared<Expr>();
                e->kind = Expr::Kind::Call;
                e->lhs = cur;
                parse_call_args(e->args, e->kwargs);
                expect(TokKind::RParen, "Expected ')' after call arguments");
                cur = e;
            } else {
                break;
            }
        }
        return cur;
    }

    ExprPtr parse_primary() {
        const ExprTok& t = peek();
        if (t.kind == TokKind::Int) {
            consume();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->literal = JinjaValue::from_int(t.int_val);
            return e;
        }
        if (t.kind == TokKind::Float) {
            consume();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->literal = JinjaValue::from_float(t.float_val);
            return e;
        }
        if (t.kind == TokKind::String) {
            consume();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->literal = JinjaValue::from_string(t.text);
            return e;
        }
        if (t.kind == TokKind::Ident) {
            consume();
            auto e = std::make_shared<Expr>();
            if (t.text == "true" || t.text == "True") {
                e->kind = Expr::Kind::Literal;
                e->literal = JinjaValue::from_bool(true);
            } else if (t.text == "false" || t.text == "False") {
                e->kind = Expr::Kind::Literal;
                e->literal = JinjaValue::from_bool(false);
            } else if (t.text == "none" || t.text == "None") {
                e->kind = Expr::Kind::Literal;
                e->literal = JinjaValue::null();
            } else {
                e->kind = Expr::Kind::Var;
                e->name = t.text;
            }
            return e;
        }
        if (match(TokKind::LParen)) {
            if (match(TokKind::RParen)) {
                auto e = std::make_shared<Expr>();
                e->kind = Expr::Kind::List;
                return e;
            }
            ExprPtr first = parse_expression();
            if (match(TokKind::Comma)) {
                auto e = std::make_shared<Expr>();
                e->kind = Expr::Kind::List;
                e->args.push_back(first);
                if (peek().kind != TokKind::RParen) {
                    do {
                        if (peek().kind == TokKind::RParen) break;
                        e->args.push_back(parse_expression());
                    } while (match(TokKind::Comma));
                }
                expect(TokKind::RParen, "Expected ')' after tuple");
                return e;
            }
            expect(TokKind::RParen, "Expected ')'");
            return first;
        }
        if (match(TokKind::LBracket)) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::List;
            if (peek().kind != TokKind::RBracket) {
                do {
                    if (peek().kind == TokKind::RBracket) break;
                    e->args.push_back(parse_expression());
                } while (match(TokKind::Comma));
            }
            expect(TokKind::RBracket, "Expected ']'");
            return e;
        }
        if (match(TokKind::LBrace)) {
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Dict;
            if (peek().kind != TokKind::RBrace) {
                do {
                    if (peek().kind == TokKind::RBrace) break;
                    ExprPtr k = parse_expression();
                    expect(TokKind::Colon, "Expected ':' in dict literal");
                    ExprPtr v = parse_expression();
                    e->dict_entries.emplace_back(std::move(k), std::move(v));
                } while (match(TokKind::Comma));
            }
            expect(TokKind::RBrace, "Expected '}'");
            return e;
        }
        throw std::runtime_error("Unexpected token in Jinja expression: " + t.text);
    }

    void parse_call_args(std::vector<ExprPtr>& args,
                         std::vector<std::pair<std::string, ExprPtr>>& kwargs) {
        if (peek().kind == TokKind::RParen) return;
        do {
            if (peek().kind == TokKind::RParen) break;
            if (peek().kind == TokKind::Ident && peek(1).kind == TokKind::Assign) {
                std::string k = consume().text;
                consume();  // '='
                kwargs.emplace_back(std::move(k), parse_expression());
            } else {
                args.push_back(parse_expression());
            }
        } while (match(TokKind::Comma));
    }

    static ExprPtr make_bin(std::string op, ExprPtr l, ExprPtr r) {
        auto e = std::make_shared<Expr>();
        e->kind = Expr::Kind::Binary;
        e->op = std::move(op);
        e->lhs = std::move(l);
        e->rhs = std::move(r);
        return e;
    }

    std::vector<ExprTok> toks_;
    size_t pos_ = 0;
};

struct Stmt {
    enum class Kind { Text, Output, If, For, Set, Macro };

    Kind kind = Kind::Text;
    std::string text;
    ExprPtr expr;

    // If: branches = [(cond, body)], else_body
    std::vector<std::pair<ExprPtr, std::vector<std::shared_ptr<Stmt>>>> branches;
    std::vector<std::shared_ptr<Stmt>> else_body;

    // For: target_vars in expr, body, else_body
    std::vector<std::string> target_vars;
    std::vector<std::shared_ptr<Stmt>> body;

    // Set: target_var (optional attr_name for ns.attr = expr)
    std::string target_var;
    std::string attr_name;

    // Macro: name, params, body
    std::vector<std::string> macro_params;
};

using StmtPtr = std::shared_ptr<Stmt>;

struct RawChunk {
    enum class Kind { Text, Output, Tag };
    Kind kind = Kind::Text;
    std::string content;
    bool trim_left = false;
    bool trim_right = false;
};

inline std::vector<RawChunk> tokenize_template(std::string_view src) {
    std::vector<RawChunk> chunks;
    size_t pos = 0;
    const size_t n = src.size();

    while (pos < n) {
        const size_t open = src.find('{', pos);
        if (open == std::string_view::npos || open + 1 >= n) {
            chunks.push_back(RawChunk{RawChunk::Kind::Text, std::string(src.substr(pos)), false, false});
            break;
        }
        const char next = src[open + 1];
        if (next != '{' && next != '%' && next != '#') {
            if (chunks.empty() || chunks.back().kind != RawChunk::Kind::Text) {
                chunks.push_back(RawChunk{RawChunk::Kind::Text, std::string(src.substr(pos, open - pos + 1)), false, false});
            } else {
                chunks.back().content.append(src.substr(pos, open - pos + 1));
            }
            pos = open + 1;
            continue;
        }
        if (open > pos) {
            if (!chunks.empty() && chunks.back().kind == RawChunk::Kind::Text) {
                chunks.back().content.append(src.substr(pos, open - pos));
            } else {
                chunks.push_back(RawChunk{RawChunk::Kind::Text, std::string(src.substr(pos, open - pos)), false, false});
            }
        }

        const char close_ch = (next == '{') ? '}' : next;
        const std::string close_delim = std::string(1, close_ch) + "}";
        size_t inner_start = open + 2;
        bool trim_l = false;
        if (inner_start < n && src[inner_start] == '-') {
            trim_l = true;
            ++inner_start;
        }

        // Scan for close_delim while respecting quoted strings in {{ }} and {% %}.
        size_t scan = inner_start;
        bool in_str = false;
        char str_quote = 0;
        size_t close_pos = std::string_view::npos;
        while (scan + 1 < n) {
            if (next != '#') {
                if (in_str) {
                    if (src[scan] == '\\' && scan + 1 < n) {
                        scan += 2;
                        continue;
                    }
                    if (src[scan] == str_quote) {
                        in_str = false;
                    }
                    ++scan;
                    continue;
                }
                if (src[scan] == '\'' || src[scan] == '"') {
                    in_str = true;
                    str_quote = src[scan++];
                    continue;
                }
            }
            if (src[scan] == close_delim[0] && src[scan + 1] == close_delim[1]) {
                close_pos = scan;
                break;
            }
            ++scan;
        }
        if (close_pos == std::string_view::npos) {
            throw std::runtime_error("Unclosed Jinja delimiter");
        }

        size_t inner_end = close_pos;
        bool trim_r = false;
        if (inner_end > inner_start && src[inner_end - 1] == '-') {
            trim_r = true;
            --inner_end;
        }

        if (next != '#') {
            RawChunk rc;
            rc.kind = (next == '{') ? RawChunk::Kind::Output : RawChunk::Kind::Tag;
            rc.content = std::string(src.substr(inner_start, inner_end - inner_start));
            rc.trim_left = trim_l;
            rc.trim_right = trim_r;
            chunks.push_back(std::move(rc));
        } else {
            // Comment still applies whitespace trimming to adjacent text chunks.
            if (trim_l && !chunks.empty() && chunks.back().kind == RawChunk::Kind::Text) {
                while (!chunks.back().content.empty() &&
                       std::isspace(static_cast<unsigned char>(chunks.back().content.back()))) {
                    chunks.back().content.pop_back();
                }
            }
            if (trim_r) {
                pos = close_pos + 2;
                while (pos < n && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
                continue;
            }
        }
        pos = close_pos + 2;
    }

    // Apply trim_left / trim_right across adjacent text chunks.
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (chunks[i].kind == RawChunk::Kind::Text) continue;
        if (chunks[i].trim_left && i > 0 && chunks[i - 1].kind == RawChunk::Kind::Text) {
            auto& s = chunks[i - 1].content;
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
                s.pop_back();
            }
        }
        if (chunks[i].trim_right && i + 1 < chunks.size() && chunks[i + 1].kind == RawChunk::Kind::Text) {
            auto& s = chunks[i + 1].content;
            size_t k = 0;
            while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
            s.erase(0, k);
        }
    }
    return chunks;
}

class TemplateParser {
public:
    explicit TemplateParser(std::vector<RawChunk> chunks) : chunks_(std::move(chunks)) {}

    std::vector<StmtPtr> parse() {
        std::string stop_tag;
        return parse_block({}, stop_tag);
    }

private:
    static std::string trim_ws(std::string_view s) {
        size_t b = 0;
        size_t e = s.size();
        while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        return std::string(s.substr(b, e - b));
    }

    static std::string first_word(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i])) && s[i] != '(') ++i;
        return s.substr(0, i);
    }

    std::vector<StmtPtr> parse_block(const std::vector<std::string>& stop_words,
                                     std::string& matched_stop) {
        std::vector<StmtPtr> stmts;
        while (pos_ < chunks_.size()) {
            const RawChunk& c = chunks_[pos_];
            if (c.kind == RawChunk::Kind::Text) {
                if (!c.content.empty()) {
                    auto st = std::make_shared<Stmt>();
                    st->kind = Stmt::Kind::Text;
                    st->text = c.content;
                    stmts.push_back(std::move(st));
                }
                ++pos_;
                continue;
            }
            if (c.kind == RawChunk::Kind::Output) {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::Output;
                ExprParser ep(lex_expr(c.content));
                st->expr = ep.parse_expression();
                stmts.push_back(std::move(st));
                ++pos_;
                continue;
            }

            const std::string tag = trim_ws(c.content);
            const std::string kw = first_word(tag);
            for (const auto& sw : stop_words) {
                if (kw == sw) {
                    matched_stop = kw;
                    return stmts;
                }
            }

            if (kw == "if") {
                stmts.push_back(parse_if());
            } else if (kw == "for") {
                stmts.push_back(parse_for());
            } else if (kw == "set") {
                stmts.push_back(parse_set(tag));
                ++pos_;
            } else if (kw == "macro") {
                stmts.push_back(parse_macro());
            } else {
                throw std::runtime_error("Unsupported Jinja tag: " + kw);
            }
        }
        if (!stop_words.empty()) {
            throw std::runtime_error("Unclosed Jinja block, expected " + stop_words.back());
        }
        return stmts;
    }

    StmtPtr parse_if() {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::If;
        while (true) {
            const std::string tag = trim_ws(chunks_[pos_++].content);
            const std::string kw = first_word(tag);
            const std::string cond_src = trim_ws(tag.substr(kw.size()));
            ExprParser ep(lex_expr(cond_src));
            ExprPtr cond = ep.parse_expression();

            std::string stop;
            auto body = parse_block({"elif", "else", "endif"}, stop);
            st->branches.emplace_back(std::move(cond), std::move(body));

            if (stop == "elif") {
                continue;
            }
            if (stop == "else") {
                ++pos_;
                std::string end_stop;
                st->else_body = parse_block({"endif"}, end_stop);
                ++pos_;  // consume endif
                break;
            }
            ++pos_;  // consume endif
            break;
        }
        return st;
    }

    StmtPtr parse_for() {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::For;
        const std::string tag = trim_ws(chunks_[pos_++].content);
        const std::string rest = trim_ws(tag.substr(3));
        ExprParser ep(lex_expr(rest));
        while (true) {
            const ExprTok& v = ep.consume();
            if (v.kind != TokKind::Ident) {
                throw std::runtime_error("Expected loop variable in {% for %}");
            }
            st->target_vars.push_back(v.text);
            if (!ep.match(TokKind::Comma)) break;
        }
        if (!ep.match_ident("in")) {
            throw std::runtime_error("Expected 'in' in {% for %}");
        }
        st->expr = ep.parse_expression();

        std::string stop;
        st->body = parse_block({"else", "endfor"}, stop);
        if (stop == "else") {
            ++pos_;
            std::string end_stop;
            st->else_body = parse_block({"endfor"}, end_stop);
        }
        ++pos_;  // consume endfor
        return st;
    }

    StmtPtr parse_set(const std::string& tag) {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::Set;
        const std::string rest = trim_ws(tag.substr(3));
        ExprParser ep(lex_expr(rest));
        const ExprTok& target = ep.consume();
        if (target.kind != TokKind::Ident) {
            throw std::runtime_error("Expected variable name in {% set %}");
        }
        st->target_var = target.text;
        if (ep.match(TokKind::Dot)) {
            const ExprTok& attr = ep.consume();
            if (attr.kind != TokKind::Ident) {
                throw std::runtime_error("Expected attribute name in {% set ns.attr %}");
            }
            st->attr_name = attr.text;
        }
        ep.expect(TokKind::Assign, "Expected '=' in {% set %}");
        st->expr = ep.parse_expression();
        return st;
    }

    StmtPtr parse_macro() {
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::Macro;
        const std::string tag = trim_ws(chunks_[pos_++].content);
        const std::string rest = trim_ws(tag.substr(5));
        ExprParser ep(lex_expr(rest));
        const ExprTok& mname = ep.consume();
        if (mname.kind != TokKind::Ident) {
            throw std::runtime_error("Expected macro name");
        }
        st->target_var = mname.text;
        ep.expect(TokKind::LParen, "Expected '(' in macro definition");
        if (ep.peek().kind != TokKind::RParen) {
            do {
                const ExprTok& p = ep.consume();
                if (p.kind != TokKind::Ident) throw std::runtime_error("Expected macro parameter");
                st->macro_params.push_back(p.text);
                if (ep.match(TokKind::Assign)) {
                    (void)ep.parse_expression();
                }
            } while (ep.match(TokKind::Comma));
        }
        ep.expect(TokKind::RParen, "Expected ')' in macro definition");
        std::string stop;
        st->body = parse_block({"endmacro"}, stop);
        ++pos_;  // consume endmacro
        return st;
    }

    std::vector<RawChunk> chunks_;
    size_t pos_ = 0;
};

}  // namespace jinja_detail

inline JinjaValue JinjaValue::from_json_string(std::string_view src) {
    return jinja_detail::MiniJsonParser(src).parse();
}

struct JinjaOptions {
    bool htmlsafe_tojson = true;
};

// Header-only C++20 Jinja2 template engine supporting chat templates for
// Qwen3/Qwen3.8 (thinking + tools), Gemma-4 (<|channel>thought), and Inkling.
class JinjaTemplate {
public:
    JinjaTemplate() = default;

    explicit JinjaTemplate(std::string_view source, JinjaOptions opts = {}) : opts_(opts) {
        compile(source);
    }

    void compile(std::string_view source) {
        auto chunks = jinja_detail::tokenize_template(source);
        jinja_detail::TemplateParser parser(std::move(chunks));
        stmts_ = parser.parse();
    }

    std::string render(const JinjaValue& context) const {
        if (!context.is_object() && !context.is_null() && !context.is_undefined()) {
            throw std::invalid_argument("JinjaTemplate::render context must be an Object");
        }
        EvalState state(opts_);
        state.push_scope();
        if (context.is_object()) {
            for (const auto& kv : context.obj_val) {
                state.set_local(kv.first, kv.second);
            }
        }
        std::string out;
        state.exec_block(stmts_, out);
        return out;
    }

    std::string render_json_context(std::string_view json_context) const {
        return render(JinjaValue::from_json_string(json_context));
    }

private:
    class EvalState {
    public:
        explicit EvalState(JinjaOptions opts) : opts_(opts) {}

        void push_scope() { scopes_.emplace_back(); }
        void pop_scope() { scopes_.pop_back(); }

        void set_local(const std::string& name, JinjaValue val) {
            scopes_.back()[name] = std::move(val);
        }

        JinjaValue lookup(const std::string& name) const {
            for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
                const auto found = it->find(name);
                if (found != it->end()) return found->second;
            }
            return JinjaValue::undefined();
        }

        void exec_block(const std::vector<jinja_detail::StmtPtr>& block, std::string& out) {
            for (const auto& st : block) {
                exec_stmt(*st, out);
            }
        }

    private:
        void exec_stmt(const jinja_detail::Stmt& st, std::string& out) {
            using K = jinja_detail::Stmt::Kind;
            switch (st.kind) {
                case K::Text:
                    out += st.text;
                    return;
                case K::Output:
                    out += eval(*st.expr).to_string();
                    return;
                case K::If:
                    for (const auto& br : st.branches) {
                        if (eval(*br.first).is_truthy()) {
                            exec_block(br.second, out);
                            return;
                        }
                    }
                    exec_block(st.else_body, out);
                    return;
                case K::Set: {
                    JinjaValue val = eval(*st.expr);
                    if (st.attr_name.empty()) {
                        set_local(st.target_var, std::move(val));
                    } else {
                        JinjaValue obj = lookup(st.target_var);
                        if (!obj.is_namespace()) {
                            throw std::runtime_error(
                                "Attribute assignment only supported on namespace(): " + st.target_var);
                        }
                        obj.set_key(st.attr_name, std::move(val));
                    }
                    return;
                }
                case K::Macro:
                    macros_[st.target_var] = &st;
                    return;
                case K::For: {
                    const JinjaValue seq = eval(*st.expr);
                    JinjaArray items;
                    if (seq.is_array()) {
                        items = seq.arr_val;
                    } else if (seq.is_object()) {
                        for (const auto& kv : seq.obj_val) {
                            items.push_back(JinjaValue::from_string(kv.first));
                        }
                    } else if (seq.is_string()) {
                        for (char c : seq.str_val) {
                            items.push_back(JinjaValue::from_string(std::string(1, c)));
                        }
                    }
                    if (items.empty()) {
                        exec_block(st.else_body, out);
                        return;
                    }
                    const int64_t len = static_cast<int64_t>(items.size());
                    for (int64_t i = 0; i < len; ++i) {
                        push_scope();
                        if (st.target_vars.size() == 1) {
                            set_local(st.target_vars[0], items[static_cast<size_t>(i)]);
                        } else if (items[static_cast<size_t>(i)].is_array()) {
                            const auto& tup = items[static_cast<size_t>(i)].arr_val;
                            for (size_t k = 0; k < st.target_vars.size(); ++k) {
                                set_local(st.target_vars[k],
                                          k < tup.size() ? tup[k] : JinjaValue::undefined());
                            }
                        }
                        JinjaObject loop_obj;
                        loop_obj.emplace_back("index0", JinjaValue::from_int(i));
                        loop_obj.emplace_back("index", JinjaValue::from_int(i + 1));
                        loop_obj.emplace_back("first", JinjaValue::from_bool(i == 0));
                        loop_obj.emplace_back("last", JinjaValue::from_bool(i + 1 == len));
                        loop_obj.emplace_back("length", JinjaValue::from_int(len));
                        loop_obj.emplace_back("revindex0", JinjaValue::from_int(len - 1 - i));
                        loop_obj.emplace_back("revindex", JinjaValue::from_int(len - i));
                        set_local("loop", JinjaValue::from_object(std::move(loop_obj)));

                        exec_block(st.body, out);
                        pop_scope();
                    }
                    return;
                }
            }
        }

        JinjaValue eval(const jinja_detail::Expr& e) {
            using K = jinja_detail::Expr::Kind;
            switch (e.kind) {
                case K::Literal:
                    return e.literal;
                case K::Var:
                    return lookup(e.name);
                case K::List: {
                    JinjaArray arr;
                    arr.reserve(e.args.size());
                    for (const auto& a : e.args) arr.push_back(eval(*a));
                    return JinjaValue::from_array(std::move(arr));
                }
                case K::Dict: {
                    JinjaObject obj;
                    obj.reserve(e.dict_entries.size());
                    for (const auto& kv : e.dict_entries) {
                        obj.emplace_back(eval(*kv.first).to_string(), eval(*kv.second));
                    }
                    return JinjaValue::from_object(std::move(obj));
                }
                case K::Unary: {
                    const JinjaValue v = eval(*e.lhs);
                    if (e.op == "not") return JinjaValue::from_bool(!v.is_truthy());
                    if (e.op == "-") {
                        if (v.is_float()) return JinjaValue::from_float(-v.float_val);
                        return JinjaValue::from_int(-v.as_int());
                    }
                    return v;
                }
                case K::Ternary:
                    return eval(*e.lhs).is_truthy() ? eval(*e.rhs) : eval(*e.third);
                case K::Binary:
                    return eval_binary(e);
                case K::GetAttr: {
                    const JinjaValue obj = eval(*e.lhs);
                    if (const auto* f = obj.find_key(e.name)) return *f;
                    return JinjaValue::undefined();
                }
                case K::GetItem:
                    return eval_getitem(eval(*e.lhs), eval(*e.rhs));
                case K::Slice:
                    return eval_slice(e);
                case K::Call:
                    return eval_call(e);
                case K::MethodCall:
                    return eval_method_call(e);
                case K::Filter:
                    return eval_filter(e);
                case K::Test:
                    return eval_test(e);
            }
            return JinjaValue::undefined();
        }

        JinjaValue eval_binary(const jinja_detail::Expr& e) {
            if (e.op == "and") {
                const JinjaValue l = eval(*e.lhs);
                return l.is_truthy() ? eval(*e.rhs) : l;
            }
            if (e.op == "or") {
                const JinjaValue l = eval(*e.lhs);
                return l.is_truthy() ? l : eval(*e.rhs);
            }
            const JinjaValue l = eval(*e.lhs);
            const JinjaValue r = eval(*e.rhs);

            if (e.op == "==") return JinjaValue::from_bool(l.equals(r));
            if (e.op == "!=") return JinjaValue::from_bool(!l.equals(r));
            if (e.op == "<" || e.op == "<=" || e.op == ">" || e.op == ">=") {
                if (l.is_string() && r.is_string()) {
                    if (e.op == "<") return JinjaValue::from_bool(l.str_val < r.str_val);
                    if (e.op == "<=") return JinjaValue::from_bool(l.str_val <= r.str_val);
                    if (e.op == ">") return JinjaValue::from_bool(l.str_val > r.str_val);
                    return JinjaValue::from_bool(l.str_val >= r.str_val);
                }
                const double ld = l.as_double();
                const double rd = r.as_double();
                if (e.op == "<") return JinjaValue::from_bool(ld < rd);
                if (e.op == "<=") return JinjaValue::from_bool(ld <= rd);
                if (e.op == ">") return JinjaValue::from_bool(ld > rd);
                return JinjaValue::from_bool(ld >= rd);
            }
            if (e.op == "in" || e.op == "not in") {
                bool found = false;
                if (r.is_string() && l.is_string()) {
                    found = (r.str_val.find(l.str_val) != std::string::npos);
                } else if (r.is_array()) {
                    for (const auto& item : r.arr_val) {
                        if (item.equals(l)) { found = true; break; }
                    }
                } else if (r.is_object() || r.is_namespace()) {
                    found = (r.find_key(l.to_string()) != nullptr);
                }
                return JinjaValue::from_bool(e.op == "in" ? found : !found);
            }
            if (e.op == "~") {
                return JinjaValue::from_string(l.to_string() + r.to_string());
            }
            if (e.op == "+") {
                if (l.is_string() && r.is_string()) {
                    return JinjaValue::from_string(l.str_val + r.str_val);
                }
                if (l.is_array() && r.is_array()) {
                    JinjaArray out = l.arr_val;
                    out.insert(out.end(), r.arr_val.begin(), r.arr_val.end());
                    return JinjaValue::from_array(std::move(out));
                }
                if (l.is_float() || r.is_float()) return JinjaValue::from_float(l.as_double() + r.as_double());
                return JinjaValue::from_int(l.as_int() + r.as_int());
            }
            if (e.op == "-") {
                if (l.is_float() || r.is_float()) return JinjaValue::from_float(l.as_double() - r.as_double());
                return JinjaValue::from_int(l.as_int() - r.as_int());
            }
            if (e.op == "*") {
                if (l.is_string() && r.is_int()) {
                    std::string s;
                    for (int64_t i = 0; i < r.int_val; ++i) s += l.str_val;
                    return JinjaValue::from_string(std::move(s));
                }
                if (l.is_float() || r.is_float()) return JinjaValue::from_float(l.as_double() * r.as_double());
                return JinjaValue::from_int(l.as_int() * r.as_int());
            }
            if (e.op == "/") {
                return JinjaValue::from_float(l.as_double() / r.as_double());
            }
            if (e.op == "//") {
                const int64_t b = r.as_int();
                if (b == 0) throw std::runtime_error("Division by zero in Jinja");
                const int64_t a = l.as_int();
                int64_t q = a / b;
                if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
                return JinjaValue::from_int(q);
            }
            if (e.op == "%") {
                const int64_t b = r.as_int();
                if (b == 0) throw std::runtime_error("Modulo by zero in Jinja");
                int64_t rem = l.as_int() % b;
                if (rem != 0 && ((rem < 0) != (b < 0))) rem += b;
                return JinjaValue::from_int(rem);
            }
            return JinjaValue::undefined();
        }

        static JinjaValue eval_getitem(const JinjaValue& obj, const JinjaValue& key) {
            if (obj.is_object() || obj.is_namespace()) {
                if (const auto* v = obj.find_key(key.to_string())) return *v;
                return JinjaValue::undefined();
            }
            if (obj.is_array()) {
                int64_t idx = key.as_int();
                const int64_t n = static_cast<int64_t>(obj.arr_val.size());
                if (idx < 0) idx += n;
                if (idx >= 0 && idx < n) return obj.arr_val[static_cast<size_t>(idx)];
                return JinjaValue::undefined();
            }
            if (obj.is_string()) {
                int64_t idx = key.as_int();
                const int64_t n = static_cast<int64_t>(obj.str_val.size());
                if (idx < 0) idx += n;
                if (idx >= 0 && idx < n) {
                    return JinjaValue::from_string(std::string(1, obj.str_val[static_cast<size_t>(idx)]));
                }
                return JinjaValue::undefined();
            }
            return JinjaValue::undefined();
        }

        JinjaValue eval_slice(const jinja_detail::Expr& e) {
            const JinjaValue obj = eval(*e.lhs);
            const int64_t step = (!e.args.empty() && e.args[0]) ? eval(*e.args[0]).as_int() : 1;
            if (step == 0) throw std::runtime_error("Slice step cannot be zero");

            auto clamp = [&](int64_t n, int64_t& start, int64_t& stop) {
                if (e.rhs) {
                    start = eval(*e.rhs).as_int();
                    if (start < 0) start += n;
                    start = std::clamp<int64_t>(start, 0, n);
                } else {
                    start = step > 0 ? 0 : n - 1;
                }
                if (e.third) {
                    stop = eval(*e.third).as_int();
                    if (stop < 0) stop += n;
                    stop = std::clamp<int64_t>(stop, -1, n);
                } else {
                    stop = step > 0 ? n : -1;
                }
            };

            if (obj.is_array()) {
                const int64_t n = static_cast<int64_t>(obj.arr_val.size());
                int64_t start = 0, stop = n;
                clamp(n, start, stop);
                JinjaArray out;
                if (step > 0) {
                    for (int64_t i = start; i < stop; i += step) out.push_back(obj.arr_val[static_cast<size_t>(i)]);
                } else {
                    for (int64_t i = start; i > stop; i += step) out.push_back(obj.arr_val[static_cast<size_t>(i)]);
                }
                return JinjaValue::from_array(std::move(out));
            }
            if (obj.is_string()) {
                const int64_t n = static_cast<int64_t>(obj.str_val.size());
                int64_t start = 0, stop = n;
                clamp(n, start, stop);
                std::string out;
                if (step > 0) {
                    for (int64_t i = start; i < stop; i += step) out.push_back(obj.str_val[static_cast<size_t>(i)]);
                } else {
                    for (int64_t i = start; i > stop; i += step) out.push_back(obj.str_val[static_cast<size_t>(i)]);
                }
                return JinjaValue::from_string(std::move(out));
            }
            return JinjaValue::undefined();
        }

        JinjaValue eval_call(const jinja_detail::Expr& e) {
            if (e.lhs->kind != jinja_detail::Expr::Kind::Var) {
                throw std::runtime_error("Unsupported callable expression in Jinja");
            }
            const std::string& fn = e.lhs->name;
            if (fn == "namespace") {
                JinjaObject fields;
                for (const auto& kv : e.kwargs) {
                    fields.emplace_back(kv.first, eval(*kv.second));
                }
                return JinjaValue::make_namespace(std::move(fields));
            }
            if (fn == "range") {
                int64_t start = 0, stop = 0, step = 1;
                if (e.args.size() == 1) {
                    stop = eval(*e.args[0]).as_int();
                } else if (e.args.size() >= 2) {
                    start = eval(*e.args[0]).as_int();
                    stop = eval(*e.args[1]).as_int();
                    if (e.args.size() >= 3) step = eval(*e.args[2]).as_int();
                }
                JinjaArray arr;
                if (step > 0) {
                    for (int64_t i = start; i < stop; i += step) arr.push_back(JinjaValue::from_int(i));
                } else if (step < 0) {
                    for (int64_t i = start; i > stop; i += step) arr.push_back(JinjaValue::from_int(i));
                }
                return JinjaValue::from_array(std::move(arr));
            }
            if (fn == "len") {
                if (e.args.empty()) return JinjaValue::from_int(0);
                return value_length(eval(*e.args[0]));
            }
            if (fn == "dict") {
                JinjaObject obj;
                for (const auto& kv : e.kwargs) obj.emplace_back(kv.first, eval(*kv.second));
                return JinjaValue::from_object(std::move(obj));
            }
            if (fn == "raise_exception") {
                const std::string msg = e.args.empty() ? "Template error" : eval(*e.args[0]).to_string();
                throw std::runtime_error(msg);
            }
            const auto mit = macros_.find(fn);
            if (mit != macros_.end()) {
                const auto* macro = mit->second;
                push_scope();
                for (size_t i = 0; i < macro->macro_params.size(); ++i) {
                    JinjaValue v = (i < e.args.size()) ? eval(*e.args[i]) : JinjaValue::undefined();
                    set_local(macro->macro_params[i], std::move(v));
                }
                for (const auto& kv : e.kwargs) {
                    set_local(kv.first, eval(*kv.second));
                }
                std::string rendered;
                exec_block(macro->body, rendered);
                pop_scope();
                return JinjaValue::from_string(std::move(rendered));
            }
            throw std::runtime_error("Unknown Jinja function: " + fn);
        }

        JinjaValue eval_method_call(const jinja_detail::Expr& e) {
            JinjaValue obj = eval(*e.lhs);
            std::vector<JinjaValue> args;
            args.reserve(e.args.size());
            for (const auto& a : e.args) args.push_back(eval(*a));

            if (obj.is_string()) {
                const std::string& s = obj.str_val;
                if (e.name == "strip" || e.name == "lstrip" || e.name == "rstrip") {
                    const std::string chars = (!args.empty() && args[0].is_string()) ? args[0].str_val : "";
                    const std::string* cp = (!args.empty() && args[0].is_string()) ? &chars : nullptr;
                    return JinjaValue::from_string(jinja_detail::strip_str(
                        s, cp, e.name != "rstrip", e.name != "lstrip"));
                }
                if (e.name == "startswith" && !args.empty()) {
                    auto check_one = [&](const std::string& p) {
                        return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
                    };
                    if (args[0].is_array()) {
                        for (const auto& item : args[0].arr_val) {
                            if (item.is_string() && check_one(item.str_val)) return JinjaValue::from_bool(true);
                        }
                        return JinjaValue::from_bool(false);
                    }
                    return JinjaValue::from_bool(check_one(args[0].to_string()));
                }
                if (e.name == "endswith" && !args.empty()) {
                    auto check_one = [&](const std::string& p) {
                        return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
                    };
                    if (args[0].is_array()) {
                        for (const auto& item : args[0].arr_val) {
                            if (item.is_string() && check_one(item.str_val)) return JinjaValue::from_bool(true);
                        }
                        return JinjaValue::from_bool(false);
                    }
                    return JinjaValue::from_bool(check_one(args[0].to_string()));
                }
                if (e.name == "split") {
                    const int64_t maxsplit = (args.size() >= 2) ? args[1].as_int() : -1;
                    JinjaArray out;
                    if (args.empty() || args[0].is_null()) {
                        size_t i = 0;
                        int64_t splits = 0;
                        while (i < s.size()) {
                            while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                            if (i >= s.size()) break;
                            if (maxsplit >= 0 && splits >= maxsplit) {
                                out.push_back(JinjaValue::from_string(s.substr(i)));
                                break;
                            }
                            const size_t start = i;
                            while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                            out.push_back(JinjaValue::from_string(s.substr(start, i - start)));
                            ++splits;
                        }
                    } else {
                        const std::string sep = args[0].to_string();
                        if (sep.empty()) throw std::runtime_error("empty separator in split()");
                        size_t start = 0;
                        int64_t splits = 0;
                        while (true) {
                            if (maxsplit >= 0 && splits >= maxsplit) {
                                out.push_back(JinjaValue::from_string(s.substr(start)));
                                break;
                            }
                            const size_t found = s.find(sep, start);
                            if (found == std::string::npos) {
                                out.push_back(JinjaValue::from_string(s.substr(start)));
                                break;
                            }
                            out.push_back(JinjaValue::from_string(s.substr(start, found - start)));
                            start = found + sep.size();
                            ++splits;
                        }
                    }
                    return JinjaValue::from_array(std::move(out));
                }
                if (e.name == "rsplit") {
                    const int64_t maxsplit = (args.size() >= 2) ? args[1].as_int() : -1;
                    JinjaArray out;
                    if (!args.empty() && args[0].is_string()) {
                        const std::string& sep = args[0].str_val;
                        if (sep.empty()) throw std::runtime_error("empty separator in rsplit()");
                        size_t end = s.size();
                        int64_t splits = 0;
                        while (true) {
                            if (maxsplit >= 0 && splits >= maxsplit) {
                                out.push_back(JinjaValue::from_string(s.substr(0, end)));
                                break;
                            }
                            if (end < sep.size()) {
                                out.push_back(JinjaValue::from_string(s.substr(0, end)));
                                break;
                            }
                            const size_t found = s.rfind(sep, end - sep.size());
                            if (found == std::string::npos) {
                                out.push_back(JinjaValue::from_string(s.substr(0, end)));
                                break;
                            }
                            out.push_back(JinjaValue::from_string(s.substr(found + sep.size(), end - found - sep.size())));
                            end = found;
                            ++splits;
                        }
                        std::reverse(out.begin(), out.end());
                    }
                    return JinjaValue::from_array(std::move(out));
                }
                if (e.name == "replace" && args.size() >= 2) {
                    const std::string old_s = args[0].to_string();
                    const std::string new_s = args[1].to_string();
                    std::string res = s;
                    if (!old_s.empty()) {
                        size_t p = 0;
                        while ((p = res.find(old_s, p)) != std::string::npos) {
                            res.replace(p, old_s.size(), new_s);
                            p += new_s.size();
                        }
                    }
                    return JinjaValue::from_string(std::move(res));
                }
                if (e.name == "lower") {
                    std::string res = s;
                    for (char& c : res) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    return JinjaValue::from_string(std::move(res));
                }
                if (e.name == "upper") {
                    std::string res = s;
                    for (char& c : res) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                    return JinjaValue::from_string(std::move(res));
                }
                if (e.name == "join" && !args.empty() && args[0].is_array()) {
                    std::string res;
                    for (size_t i = 0; i < args[0].arr_val.size(); ++i) {
                        if (i > 0) res += s;
                        res += args[0].arr_val[i].to_string();
                    }
                    return JinjaValue::from_string(std::move(res));
                }
                if (e.name == "find" && !args.empty()) {
                    const size_t p = s.find(args[0].to_string());
                    return JinjaValue::from_int(p == std::string::npos ? -1 : static_cast<int64_t>(p));
                }
            }

            if (obj.is_object() || obj.is_namespace()) {
                const JinjaObject& o = (obj.is_namespace() && obj.ns_val) ? obj.ns_val->fields : obj.obj_val;
                if (e.name == "get" && !args.empty()) {
                    const auto* found = obj.find_key(args[0].to_string());
                    if (found) return *found;
                    return args.size() >= 2 ? args[1] : JinjaValue::null();
                }
                if (e.name == "items") {
                    JinjaArray arr;
                    for (const auto& kv : o) {
                        arr.push_back(JinjaValue::from_array({JinjaValue::from_string(kv.first), kv.second}));
                    }
                    return JinjaValue::from_array(std::move(arr));
                }
                if (e.name == "keys") {
                    JinjaArray arr;
                    for (const auto& kv : o) arr.push_back(JinjaValue::from_string(kv.first));
                    return JinjaValue::from_array(std::move(arr));
                }
                if (e.name == "values") {
                    JinjaArray arr;
                    for (const auto& kv : o) arr.push_back(kv.second);
                    return JinjaValue::from_array(std::move(arr));
                }
            }

            throw std::runtime_error("Unsupported Jinja method: ." + e.name + "()");
        }

        static JinjaValue value_length(const JinjaValue& v) {
            if (v.is_string()) return JinjaValue::from_int(static_cast<int64_t>(v.str_val.size()));
            if (v.is_array()) return JinjaValue::from_int(static_cast<int64_t>(v.arr_val.size()));
            if (v.is_object()) return JinjaValue::from_int(static_cast<int64_t>(v.obj_val.size()));
            if (v.is_namespace() && v.ns_val) {
                return JinjaValue::from_int(static_cast<int64_t>(v.ns_val->fields.size()));
            }
            return JinjaValue::from_int(0);
        }

        JinjaValue eval_filter(const jinja_detail::Expr& e) {
            const JinjaValue val = eval(*e.lhs);
            if (e.name == "trim") {
                std::string chars;
                const std::string* cp = nullptr;
                if (!e.args.empty()) {
                    chars = eval(*e.args[0]).to_string();
                    cp = &chars;
                }
                return JinjaValue::from_string(jinja_detail::strip_str(val.to_string(), cp, true, true));
            }
            if (e.name == "length") {
                return value_length(val);
            }
            if (e.name == "tojson") {
                int indent = -1;
                if (!e.args.empty()) {
                    indent = static_cast<int>(eval(*e.args[0]).as_int());
                }
                for (const auto& kv : e.kwargs) {
                    if (kv.first == "indent") {
                        const JinjaValue iv = eval(*kv.second);
                        if (!iv.is_null()) indent = static_cast<int>(iv.as_int());
                    }
                }
                std::string out;
                jinja_detail::serialize_json(val, out, opts_.htmlsafe_tojson, indent, 0);
                return JinjaValue::from_string(std::move(out));
            }
            if (e.name == "string") {
                return JinjaValue::from_string(val.to_string());
            }
            if (e.name == "int") {
                if (val.is_string()) return JinjaValue::from_int(std::strtoll(val.str_val.c_str(), nullptr, 10));
                return JinjaValue::from_int(val.as_int());
            }
            if (e.name == "float") {
                if (val.is_string()) return JinjaValue::from_float(std::strtod(val.str_val.c_str(), nullptr));
                return JinjaValue::from_float(val.as_double());
            }
            if (e.name == "lower") {
                std::string s = val.to_string();
                for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                return JinjaValue::from_string(std::move(s));
            }
            if (e.name == "upper") {
                std::string s = val.to_string();
                for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                return JinjaValue::from_string(std::move(s));
            }
            if (e.name == "default" || e.name == "d") {
                const JinjaValue def = e.args.empty() ? JinjaValue::from_string("") : eval(*e.args[0]);
                bool boolean_mode = (e.args.size() >= 2 && eval(*e.args[1]).is_truthy());
                for (const auto& kv : e.kwargs) {
                    if (kv.first == "boolean") boolean_mode = eval(*kv.second).is_truthy();
                }
                if (boolean_mode) return val.is_truthy() ? val : def;
                return val.is_undefined() ? def : val;
            }
            if (e.name == "join") {
                const std::string sep = e.args.empty() ? "" : eval(*e.args[0]).to_string();
                std::string out;
                if (val.is_array()) {
                    for (size_t i = 0; i < val.arr_val.size(); ++i) {
                        if (i > 0) out += sep;
                        out += val.arr_val[i].to_string();
                    }
                }
                return JinjaValue::from_string(std::move(out));
            }
            if (e.name == "first") {
                if (val.is_array() && !val.arr_val.empty()) return val.arr_val.front();
                if (val.is_string() && !val.str_val.empty()) {
                    return JinjaValue::from_string(std::string(1, val.str_val.front()));
                }
                return JinjaValue::undefined();
            }
            if (e.name == "last") {
                if (val.is_array() && !val.arr_val.empty()) return val.arr_val.back();
                if (val.is_string() && !val.str_val.empty()) {
                    return JinjaValue::from_string(std::string(1, val.str_val.back()));
                }
                return JinjaValue::undefined();
            }
            if (e.name == "list") {
                if (val.is_array()) return val;
                if (val.is_string()) {
                    JinjaArray arr;
                    for (char c : val.str_val) arr.push_back(JinjaValue::from_string(std::string(1, c)));
                    return JinjaValue::from_array(std::move(arr));
                }
                if (val.is_object()) {
                    JinjaArray arr;
                    for (const auto& kv : val.obj_val) arr.push_back(JinjaValue::from_string(kv.first));
                    return JinjaValue::from_array(std::move(arr));
                }
                return JinjaValue::from_array({});
            }
            if (e.name == "reverse") {
                if (val.is_array()) {
                    JinjaArray arr = val.arr_val;
                    std::reverse(arr.begin(), arr.end());
                    return JinjaValue::from_array(std::move(arr));
                }
                if (val.is_string()) {
                    std::string s = val.str_val;
                    std::reverse(s.begin(), s.end());
                    return JinjaValue::from_string(std::move(s));
                }
                return val;
            }
            if (e.name == "items") {
                if (val.is_object()) {
                    JinjaArray arr;
                    for (const auto& kv : val.obj_val) {
                        arr.push_back(JinjaValue::from_array({JinjaValue::from_string(kv.first), kv.second}));
                    }
                    return JinjaValue::from_array(std::move(arr));
                }
                return JinjaValue::from_array({});
            }
            throw std::runtime_error("Unsupported Jinja filter: |" + e.name);
        }

        JinjaValue eval_test(const jinja_detail::Expr& e) {
            const JinjaValue v = eval(*e.lhs);
            bool res = false;
            if (e.name == "defined") res = !v.is_undefined();
            else if (e.name == "undefined") res = v.is_undefined();
            else if (e.name == "none") res = v.is_null();
            else if (e.name == "string") res = v.is_string();
            else if (e.name == "mapping") res = v.is_object() || v.is_namespace();
            else if (e.name == "sequence" || e.name == "iterable") {
                res = v.is_array() || v.is_string() || v.is_object();
            } else if (e.name == "number") res = v.is_number();
            else if (e.name == "boolean") res = v.is_bool();
            else if (e.name == "true") res = (v.is_bool() && v.bool_val);
            else if (e.name == "false") res = (v.is_bool() && !v.bool_val);
            else throw std::runtime_error("Unsupported Jinja test: " + e.name);
            return JinjaValue::from_bool(e.negated ? !res : res);
        }

        JinjaOptions opts_;
        std::vector<std::unordered_map<std::string, JinjaValue>> scopes_;
        std::unordered_map<std::string, const jinja_detail::Stmt*> macros_;
    };

    JinjaOptions opts_;
    std::vector<jinja_detail::StmtPtr> stmts_;
};

}  // namespace mate::runtime
