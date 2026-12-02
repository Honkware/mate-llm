#pragma once

#include "scheduler.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mate::runtime {

namespace json {

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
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
    return out;
}

struct Value {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::map<std::string, Value> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const Value* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        return it == obj_val.end() ? nullptr : &it->second;
    }

    std::string get_string(const std::string& key, const std::string& fallback = "") const {
        const Value* v = get(key);
        return (v && v->is_string()) ? v->str_val : fallback;
    }

    bool get_bool(const std::string& key, bool fallback = false) const {
        const Value* v = get(key);
        return (v && v->is_bool()) ? v->bool_val : fallback;
    }

    double get_number(const std::string& key, double fallback = 0.0) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? v->num_val : fallback;
    }

    int32_t get_int(const std::string& key, int32_t fallback = 0) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? static_cast<int32_t>(v->num_val) : fallback;
    }
};

class Parser {
public:
    explicit Parser(const std::string& input) : s_(input), pos_(0) {}

    bool parse(Value& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(Value& out, int depth) {
        if (depth > kMaxDepth || pos_ >= s_.size()) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '"') {
            out.type = Value::Type::String;
            return parse_string(out.str_val);
        }
        if (c == 't') return parse_literal("true", Value::Type::Bool, true, out);
        if (c == 'f') return parse_literal("false", Value::Type::Bool, false, out);
        if (c == 'n') return parse_literal("null", Value::Type::Null, false, out);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_literal(const char* lit, Value::Type t, bool bval, Value& out) {
        const size_t n = std::strlen(lit);
        if (pos_ + n > s_.size() || s_.compare(pos_, n, lit) != 0) return false;
        pos_ += n;
        out.type = t;
        out.bool_val = bval;
        return true;
    }

    bool parse_number(Value& out) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start || !std::isfinite(val)) return false;
        pos_ = static_cast<size_t>(end - s_.c_str());
        out.type = Value::Type::Number;
        out.num_val = val;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else return false;
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                return false;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_array(Value& out, int depth) {
        if (pos_ >= s_.size() || s_[pos_] != '[') return false;
        ++pos_;
        out.type = Value::Type::Array;
        out.arr_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            Value elem;
            if (!parse_value(elem, depth)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_object(Value& out, int depth) {
        if (pos_ >= s_.size() || s_[pos_] != '{') return false;
        ++pos_;
        out.type = Value::Type::Object;
        out.obj_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            Value val;
            if (!parse_value(val, depth)) return false;
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    const std::string& s_;
    size_t pos_;
};

inline bool parse(const std::string& input, Value& out) {
    Parser p(input);
    return p.parse(out);
}

}  // namespace json

class EpollHttpServer {
public:
    EpollHttpServer(BatchScheduler& scheduler, StepBackend& backend)
        : scheduler_(scheduler), backend_(backend) {}

    ~EpollHttpServer() { stop(); }

    EpollHttpServer(const EpollHttpServer&) = delete;
    EpollHttpServer& operator=(const EpollHttpServer&) = delete;

    bool start(const std::string& host, uint16_t port) {
        if (running_.load()) {
            return false;
        }

        listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) {
            return false;
        }

        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            close_fds();
            return false;
        }

        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            close_fds();
            return false;
        }
        if (::listen(listen_fd_, 256) < 0) {
            close_fds();
            return false;
        }

        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port_.store(ntohs(bound.sin_port));
        } else {
            bound_port_.store(port);
        }

        epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
        wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (epoll_fd_ < 0 || wake_fd_ < 0) {
            close_fds();
            return false;
        }

        if (!epoll_add(listen_fd_, EPOLLIN) || !epoll_add(wake_fd_, EPOLLIN)) {
            close_fds();
            return false;
        }

        stop_requested_.store(false);
        running_.store(true);
        loop_thread_ = std::thread([this]() { event_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) {
            return;
        }
        stop_requested_.store(true);
        signal_wake();
        if (loop_thread_.joinable()) {
            loop_thread_.join();
        }
        close_fds();
    }

    uint16_t bound_port() const { return bound_port_.load(); }
    bool is_running() const { return running_.load(); }

    // Thread-safe push of response bytes or SSE chunks to an active client connection.
    void push_bytes(uint64_t conn_id, std::string data, bool close_after_flush) {
        {
            std::lock_guard<std::mutex> lock(write_mu_);
            pending_writes_.push_back(PendingWrite{conn_id, std::move(data), close_after_flush});
        }
        signal_wake();
    }

private:
    struct ConnState {
        int fd = -1;
        uint64_t conn_id = 0;
        std::string read_buf;
        std::string write_buf;
        size_t write_offset = 0;
        bool headers_parsed = false;
        size_t body_offset = 0;
        size_t content_length = 0;
        std::string method;
        std::string path;
        bool handled = false;
        bool close_after_write = false;
        bool want_epollout = false;
        uint64_t active_req_id = 0;
    };

    struct PendingWrite {
        uint64_t conn_id = 0;
        std::string data;
        bool close_after_flush = false;
    };

    static constexpr size_t kMaxRequestBytes = 4u * 1024u * 1024u;

    static const char* cors_headers() {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n";
    }

    static std::string http_json_response(
        int status_code,
        const char* status_text,
        const std::string& body,
        const std::string& extra_headers = ""
    ) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n"
            << cors_headers()
            << extra_headers
            << "\r\n"
            << body;
        return oss.str();
    }

    static std::string http_sse_headers() {
        std::ostringstream oss;
        oss << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Connection: close\r\n"
            << cors_headers()
            << "\r\n";
        return oss.str();
    }

    bool epoll_add(int fd, uint32_t events) {
        epoll_event ev{};
        ev.events = events;
        ev.data.fd = fd;
        return ::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev) == 0;
    }

    void epoll_mod(int fd, uint32_t events) {
        epoll_event ev{};
        ev.events = events;
        ev.data.fd = fd;
        ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
    }

    void signal_wake() {
        if (wake_fd_ < 0) return;
        const uint64_t one = 1;
        const ssize_t n = ::write(wake_fd_, &one, sizeof(one));
        (void)n;
    }

    void drain_wake() {
        uint64_t val = 0;
        while (::read(wake_fd_, &val, sizeof(val)) > 0) {
        }
    }

    void close_fds() {
        for (auto& kv : conns_by_fd_) {
            if (kv.second->active_req_id != 0) {
                scheduler_.cancel(kv.second->active_req_id);
            }
            ::close(kv.first);
        }
        conns_by_fd_.clear();
        fd_by_conn_id_.clear();
        if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        if (wake_fd_ >= 0) { ::close(wake_fd_); wake_fd_ = -1; }
        if (epoll_fd_ >= 0) { ::close(epoll_fd_); epoll_fd_ = -1; }
    }

    void close_connection(int fd) {
        auto it = conns_by_fd_.find(fd);
        if (it == conns_by_fd_.end()) {
            return;
        }
        const uint64_t cid = it->second->conn_id;
        const uint64_t req_id = it->second->active_req_id;
        ::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
        ::close(fd);
        fd_by_conn_id_.erase(cid);
        conns_by_fd_.erase(it);
        if (req_id != 0) {
            scheduler_.cancel(req_id);
        }
    }

    void accept_ready() {
        while (true) {
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            const int cfd = ::accept4(
                listen_fd_,
                reinterpret_cast<sockaddr*>(&caddr),
                &clen,
                SOCK_NONBLOCK | SOCK_CLOEXEC
            );
            if (cfd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                break;
            }
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

            auto st = std::make_unique<ConnState>();
            st->fd = cfd;
            st->conn_id = next_conn_id_++;
            const uint64_t cid = st->conn_id;
            if (!epoll_add(cfd, EPOLLIN | EPOLLRDHUP)) {
                ::close(cfd);
                continue;
            }
            fd_by_conn_id_[cid] = cfd;
            conns_by_fd_[cfd] = std::move(st);
        }
    }

    void flush_pending_writes() {
        std::vector<PendingWrite> batch;
        {
            std::lock_guard<std::mutex> lock(write_mu_);
            batch.swap(pending_writes_);
        }
        for (auto& pw : batch) {
            auto fd_it = fd_by_conn_id_.find(pw.conn_id);
            if (fd_it == fd_by_conn_id_.end()) {
                continue;
            }
            auto conn_it = conns_by_fd_.find(fd_it->second);
            if (conn_it == conns_by_fd_.end()) {
                continue;
            }
            ConnState& c = *conn_it->second;
            c.write_buf.append(pw.data);
            if (pw.close_after_flush) {
                c.close_after_write = true;
                c.active_req_id = 0;
            }
            flush_connection(c);
        }
    }

    void flush_connection(ConnState& c) {
        while (c.write_offset < c.write_buf.size()) {
            const char* ptr = c.write_buf.data() + c.write_offset;
            const size_t rem = c.write_buf.size() - c.write_offset;
            const ssize_t n = ::send(c.fd, ptr, rem, MSG_NOSIGNAL);
            if (n > 0) {
                c.write_offset += static_cast<size_t>(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (!c.want_epollout) {
                    c.want_epollout = true;
                    epoll_mod(c.fd, EPOLLIN | EPOLLOUT | EPOLLRDHUP);
                }
                return;
            } else {
                close_connection(c.fd);
                return;
            }
        }
        c.write_buf.clear();
        c.write_offset = 0;
        if (c.want_epollout) {
            c.want_epollout = false;
            epoll_mod(c.fd, EPOLLIN | EPOLLRDHUP);
        }
        if (c.close_after_write) {
            close_connection(c.fd);
        }
    }

    void handle_readable(int fd) {
        auto it = conns_by_fd_.find(fd);
        if (it == conns_by_fd_.end()) return;
        ConnState& c = *it->second;

        char buf[8192];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                if (c.read_buf.size() + static_cast<size_t>(n) > kMaxRequestBytes) {
                    send_immediate(c, http_json_response(400, "Bad Request", "{\"error\":\"request too large\"}"));
                    return;
                }
                c.read_buf.append(buf, static_cast<size_t>(n));
            } else if (n == 0) {
                if (!c.handled) {
                    close_connection(fd);
                }
                return;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                close_connection(fd);
                return;
            }
        }

        if (c.handled) {
            return;
        }

        if (!c.headers_parsed) {
            const size_t sep = c.read_buf.find("\r\n\r\n");
            if (sep == std::string::npos) {
                return;
            }
            c.body_offset = sep + 4;
            if (!parse_http_headers(c, sep)) {
                send_immediate(c, http_json_response(400, "Bad Request", "{\"error\":\"malformed http request\"}"));
                return;
            }
            c.headers_parsed = true;
        }

        if (c.read_buf.size() < c.body_offset + c.content_length) {
            return;
        }

        c.handled = true;
        const std::string body = c.read_buf.substr(c.body_offset, c.content_length);
        dispatch_request(c, body);
    }

    bool parse_http_headers(ConnState& c, size_t header_end) {
        const size_t line_end = c.read_buf.find("\r\n");
        if (line_end == std::string::npos || line_end > header_end) {
            return false;
        }
        const std::string req_line = c.read_buf.substr(0, line_end);
        const size_t sp1 = req_line.find(' ');
        if (sp1 == std::string::npos) return false;
        const size_t sp2 = req_line.find(' ', sp1 + 1);
        if (sp2 == std::string::npos) return false;

        c.method = req_line.substr(0, sp1);
        std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        const size_t qpos = target.find('?');
        c.path = (qpos == std::string::npos) ? target : target.substr(0, qpos);

        size_t pos = line_end + 2;
        while (pos < header_end) {
            const size_t next = c.read_buf.find("\r\n", pos);
            if (next == std::string::npos || next > header_end) break;
            const size_t colon = c.read_buf.find(':', pos);
            if (colon != std::string::npos && colon < next) {
                std::string key = c.read_buf.substr(pos, colon - pos);
                for (char& ch : key) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                size_t vstart = colon + 1;
                while (vstart < next && (c.read_buf[vstart] == ' ' || c.read_buf[vstart] == '\t')) {
                    ++vstart;
                }
                if (key == "content-length") {
                    const std::string val = c.read_buf.substr(vstart, next - vstart);
                    char* end = nullptr;
                    const unsigned long cl = std::strtoul(val.c_str(), &end, 10);
                    if (end == val.c_str() || cl > kMaxRequestBytes) {
                        return false;
                    }
                    c.content_length = static_cast<size_t>(cl);
                }
            }
            pos = next + 2;
        }
        return true;
    }

    void send_immediate(ConnState& c, std::string response) {
        c.write_buf.append(response);
        c.close_after_write = true;
        flush_connection(c);
    }

    static std::string extract_content_text(const json::Value& v) {
        if (v.is_string()) {
            return v.str_val;
        }
        if (v.is_array()) {
            std::string acc;
            for (const auto& item : v.arr_val) {
                if (item.is_string()) {
                    acc += item.str_val;
                } else if (item.is_object()) {
                    acc += item.get_string("text");
                }
            }
            return acc;
        }
        return "";
    }

    static std::string build_messages_prompt(const json::Value& root) {
        std::ostringstream oss;
        if (const json::Value* sys = root.get("system")) {
            const std::string s = extract_content_text(*sys);
            if (!s.empty()) {
                oss << "system: " << s << "\n";
            }
        }
        if (const json::Value* msgs = root.get("messages"); msgs && msgs->is_array()) {
            for (const auto& m : msgs->arr_val) {
                if (!m.is_object()) continue;
                const std::string role = m.get_string("role", "user");
                const json::Value* content = m.get("content");
                oss << role << ": " << (content ? extract_content_text(*content) : "") << "\n";
            }
        }
        return oss.str();
    }

    void dispatch_request(ConnState& c, const std::string& body) {
        if (c.method == "OPTIONS") {
            std::ostringstream oss;
            oss << "HTTP/1.1 204 No Content\r\n"
                << "Content-Length: 0\r\n"
                << "Connection: close\r\n"
                << cors_headers()
                << "\r\n";
            send_immediate(c, oss.str());
            return;
        }

        if (c.path == "/health") {
            if (c.method != "GET") {
                send_immediate(c, http_json_response(405, "Method Not Allowed", "{\"error\":\"method not allowed\"}", "Allow: GET, OPTIONS\r\n"));
                return;
            }
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"model\":\"" << json::escape(backend_.model_name()) << "\""
                << ",\"active_requests\":" << scheduler_.active_count()
                << ",\"queued_requests\":" << scheduler_.queued_count()
                << ",\"free_kv_pages\":" << scheduler_.free_kv_pages()
                << ",\"max_kv_pages\":" << scheduler_.config().max_kv_pages
                << "}";
            send_immediate(c, http_json_response(200, "OK", oss.str()));
            return;
        }

        if (c.path == "/v1/models" || c.path == "/compatible-mode/v1/models") {
            if (c.method != "GET") {
                send_immediate(c, http_json_response(405, "Method Not Allowed", "{\"error\":\"method not allowed\"}", "Allow: GET, OPTIONS\r\n"));
                return;
            }
            const int64_t now_s = wall_now_s();
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json::escape(backend_.model_name())
                << "\",\"object\":\"model\",\"created\":" << now_s
                << ",\"owned_by\":\"mate\",\"api_styles\":[\"openai\",\"qwen\",\"dashscope\",\"anthropic\"]}]}";
            send_immediate(c, http_json_response(200, "OK", oss.str()));
            return;
        }

        if (c.path == "/v1/chat/completions" ||
            c.path == "/compatible-mode/v1/chat/completions" ||
            c.path == "/v1/completions" ||
            c.path == "/compatible-mode/v1/completions" ||
            c.path == "/v1/messages") {
            if (c.method != "POST") {
                send_immediate(c, http_json_response(405, "Method Not Allowed", "{\"error\":\"method not allowed\"}", "Allow: POST, OPTIONS\r\n"));
                return;
            }
            json::Value root;
            if (!json::parse(body, root) || !root.is_object()) {
                send_immediate(c, http_json_response(400, "Bad Request", "{\"error\":\"invalid JSON body\"}"));
                return;
            }
            if (c.path == "/v1/chat/completions" || c.path == "/compatible-mode/v1/chat/completions") {
                handle_chat_completions(c, root);
            } else if (c.path == "/v1/completions" || c.path == "/compatible-mode/v1/completions") {
                handle_completions(c, root);
            } else {
                handle_anthropic_messages(c, root);
            }
            return;
        }

        send_immediate(c, http_json_response(404, "Not Found", "{\"error\":\"not found\"}"));
    }

    RequestState make_request_state(const json::Value& root, const std::string& prompt) {
        RequestState req;
        req.prompt_tokens = backend_.tokenize(prompt);
        int32_t max_toks = root.get_int("max_tokens", 0);
        if (max_toks <= 0) {
            max_toks = root.get_int("max_completion_tokens", 128);
        }
        req.max_tokens = std::max<int32_t>(1, max_toks);
        req.temperature = static_cast<float>(root.get_number("temperature", 0.0));
        req.top_p = static_cast<float>(root.get_number("top_p", 1.0));
        req.min_p = static_cast<float>(root.get_number("min_p", 0.0));
        req.stream = root.get_bool("stream", false);
        req.eos_token_id = backend_.eos_token_id();
        return req;
    }

    void handle_chat_completions(ConnState& c, const json::Value& root) {
        const json::Value* msgs = root.get("messages");
        if (!msgs || !msgs->is_array()) {
            send_immediate(c, http_json_response(400, "Bad Request", "{\"error\":\"missing messages array\"}"));
            return;
        }
        const std::string prompt = build_messages_prompt(root);
        RequestState req = make_request_state(root, prompt);
        const std::string model = root.get_string("model", backend_.model_name());
        const uint64_t cid = c.conn_id;
        const int64_t created = wall_now_s();
        const int32_t prompt_toks = static_cast<int32_t>(req.prompt_tokens.size());
        const std::string resp_id = "chatcmpl-" + std::to_string(cid) + "-" + std::to_string(created);

        if (req.stream) {
            c.write_buf.append(http_sse_headers());
            std::ostringstream first;
            first << "data: {\"id\":\"" << json::escape(resp_id)
                  << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                  << ",\"model\":\"" << json::escape(model)
                  << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            c.write_buf.append(first.str());
            flush_connection(c);

            req.on_token = [this, cid, resp_id, created, model](
                               int32_t token_id, bool is_final, const std::string& reason) {
                std::ostringstream oss;
                const std::string piece = token_id > 0 ? backend_.detokenize(token_id) : "";
                if (!piece.empty()) {
                    oss << "data: {\"id\":\"" << json::escape(resp_id)
                        << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                        << ",\"model\":\"" << json::escape(model)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                        << json::escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
                }
                if (is_final) {
                    const std::string fr = reason.empty() ? "stop" : reason;
                    oss << "data: {\"id\":\"" << json::escape(resp_id)
                        << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                        << ",\"model\":\"" << json::escape(model)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                        << json::escape(fr) << "\"}]}\n\n"
                        << "data: [DONE]\n\n";
                }
                push_bytes(cid, oss.str(), is_final);
            };
        } else {
            auto acc = std::make_shared<std::pair<std::string, int32_t>>("", 0);
            req.on_token = [this, cid, resp_id, created, model, prompt_toks, acc](
                               int32_t token_id, bool is_final, const std::string& reason) {
                if (token_id > 0) {
                    acc->first += backend_.detokenize(token_id);
                    acc->second += 1;
                }
                if (is_final) {
                    const std::string fr = reason.empty() ? "stop" : reason;
                    std::ostringstream body;
                    body << "{\"id\":\"" << json::escape(resp_id)
                         << "\",\"object\":\"chat.completion\",\"created\":" << created
                         << ",\"model\":\"" << json::escape(model)
                         << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                         << json::escape(acc->first) << "\"},\"finish_reason\":\"" << json::escape(fr)
                         << "\"}],\"usage\":{\"prompt_tokens\":" << prompt_toks
                         << ",\"completion_tokens\":" << acc->second
                         << ",\"total_tokens\":" << (prompt_toks + acc->second) << "}}";
                    push_bytes(cid, http_json_response(200, "OK", body.str()), true);
                }
            };
        }

        c.active_req_id = scheduler_.enqueue(std::move(req));
    }

    void handle_completions(ConnState& c, const json::Value& root) {
        const json::Value* pval = root.get("prompt");
        if (!pval || (!pval->is_string() && !pval->is_array())) {
            send_immediate(c, http_json_response(400, "Bad Request", "{\"error\":\"missing prompt\"}"));
            return;
        }
        const std::string prompt = extract_content_text(*pval);
        RequestState req = make_request_state(root, prompt);
        const std::string model = root.get_string("model", backend_.model_name());
        const uint64_t cid = c.conn_id;
        const int64_t created = wall_now_s();
        const int32_t prompt_toks = static_cast<int32_t>(req.prompt_tokens.size());
        const std::string resp_id = "cmpl-" + std::to_string(cid) + "-" + std::to_string(created);

        if (req.stream) {
            c.write_buf.append(http_sse_headers());
            flush_connection(c);

            req.on_token = [this, cid, resp_id, created, model](
                               int32_t token_id, bool is_final, const std::string& reason) {
                std::ostringstream oss;
                const std::string piece = token_id > 0 ? backend_.detokenize(token_id) : "";
                if (!piece.empty()) {
                    oss << "data: {\"id\":\"" << json::escape(resp_id)
                        << "\",\"object\":\"text_completion\",\"created\":" << created
                        << ",\"model\":\"" << json::escape(model)
                        << "\",\"choices\":[{\"text\":\"" << json::escape(piece)
                        << "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                }
                if (is_final) {
                    const std::string fr = reason.empty() ? "stop" : reason;
                    oss << "data: {\"id\":\"" << json::escape(resp_id)
                        << "\",\"object\":\"text_completion\",\"created\":" << created
                        << ",\"model\":\"" << json::escape(model)
                        << "\",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\""
                        << json::escape(fr) << "\"}]}\n\n"
                        << "data: [DONE]\n\n";
                }
                push_bytes(cid, oss.str(), is_final);
            };
        } else {
            auto acc = std::make_shared<std::pair<std::string, int32_t>>("", 0);
            req.on_token = [this, cid, resp_id, created, model, prompt_toks, acc](
                               int32_t token_id, bool is_final, const std::string& reason) {
                if (token_id > 0) {
                    acc->first += backend_.detokenize(token_id);
                    acc->second += 1;
                }
                if (is_final) {
                    const std::string fr = reason.empty() ? "stop" : reason;
                    std::ostringstream body;
                    body << "{\"id\":\"" << json::escape(resp_id)
                         << "\",\"object\":\"text_completion\",\"created\":" << created
                         << ",\"model\":\"" << json::escape(model)
                         << "\",\"choices\":[{\"text\":\"" << json::escape(acc->first)
                         << "\",\"index\":0,\"logprobs\":null,\"finish_reason\":\""
                         << json::escape(fr) << "\"}],\"usage\":{\"prompt_tokens\":"
                         << prompt_toks << ",\"completion_tokens\":" << acc->second
                         << ",\"total_tokens\":" << (prompt_toks + acc->second) << "}}";
                    push_bytes(cid, http_json_response(200, "OK", body.str()), true);
                }
            };
        }

        c.active_req_id = scheduler_.enqueue(std::move(req));
    }

    static std::string anthropic_stop_reason(const std::string& finish_reason) {
        if (finish_reason == "length") return "max_tokens";
        return "end_turn";
    }

    void handle_anthropic_messages(ConnState& c, const json::Value& root) {
        const json::Value* msgs = root.get("messages");
        if (!msgs || !msgs->is_array()) {
            send_immediate(c, http_json_response(400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"missing messages array\"}}"));
            return;
        }
        const std::string prompt = build_messages_prompt(root);
        RequestState req = make_request_state(root, prompt);
        const std::string model = root.get_string("model", backend_.model_name());
        const uint64_t cid = c.conn_id;
        const int64_t created = wall_now_s();
        const int32_t input_toks = static_cast<int32_t>(req.prompt_tokens.size());
        const std::string msg_id = "msg_" + std::to_string(cid) + "_" + std::to_string(created);

        if (req.stream) {
            std::ostringstream init;
            init << http_sse_headers()
                 << "event: message_start\n"
                 << "data: {\"type\":\"message_start\",\"message\":{\"id\":\"" << json::escape(msg_id)
                 << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" << json::escape(model)
                 << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                 << input_toks << ",\"output_tokens\":0}}}\n\n"
                 << "event: content_block_start\n"
                 << "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            c.write_buf.append(init.str());
            flush_connection(c);

            auto out_toks = std::make_shared<int32_t>(0);
            req.on_token = [this, cid, out_toks](
                               int32_t token_id, bool is_final, const std::string& reason) {
                std::ostringstream oss;
                if (token_id > 0) {
                    const std::string piece = backend_.detokenize(token_id);
                    *out_toks += 1;
                    if (!piece.empty()) {
                        oss << "event: content_block_delta\n"
                            << "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\""
                            << json::escape(piece) << "\"}}\n\n";
                    }
                }
                if (is_final) {
                    const std::string sr = anthropic_stop_reason(reason);
                    oss << "event: content_block_stop\n"
                        << "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
                        << "event: message_delta\n"
                        << "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                        << json::escape(sr) << "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":"
                        << *out_toks << "}}\n\n"
                        << "event: message_stop\n"
                        << "data: {\"type\":\"message_stop\"}\n\n";
                }
                push_bytes(cid, oss.str(), is_final);
            };
        } else {
            auto acc = std::make_shared<std::pair<std::string, int32_t>>("", 0);
            req.on_token = [this, cid, msg_id, model, input_toks, acc](
                               int32_t token_id, bool is_final, const std::string& reason) {
                if (token_id > 0) {
                    acc->first += backend_.detokenize(token_id);
                    acc->second += 1;
                }
                if (is_final) {
                    const std::string sr = anthropic_stop_reason(reason);
                    std::ostringstream body;
                    body << "{\"id\":\"" << json::escape(msg_id)
                         << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                         << json::escape(model)
                         << "\",\"content\":[{\"type\":\"text\",\"text\":\""
                         << json::escape(acc->first) << "\"}],\"stop_reason\":\""
                         << json::escape(sr) << "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                         << input_toks << ",\"output_tokens\":" << acc->second << "}}";
                    push_bytes(cid, http_json_response(200, "OK", body.str()), true);
                }
            };
        }

        c.active_req_id = scheduler_.enqueue(std::move(req));
    }

    void event_loop() {
        constexpr int kMaxEvents = 64;
        epoll_event events[kMaxEvents];

        while (!stop_requested_.load()) {
            const int nfds = ::epoll_wait(epoll_fd_, events, kMaxEvents, 100);
            if (nfds < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < nfds; ++i) {
                const int fd = events[i].data.fd;
                const uint32_t ev = events[i].events;

                if (fd == listen_fd_) {
                    accept_ready();
                } else if (fd == wake_fd_) {
                    drain_wake();
                    if (stop_requested_.load()) {
                        break;
                    }
                    flush_pending_writes();
                } else {
                    if (ev & (EPOLLERR | EPOLLHUP)) {
                        close_connection(fd);
                        continue;
                    }
                    if (ev & EPOLLIN) {
                        handle_readable(fd);
                    }
                    if (ev & EPOLLOUT) {
                        auto it = conns_by_fd_.find(fd);
                        if (it != conns_by_fd_.end()) {
                            flush_connection(*it->second);
                        }
                    }
                }
            }
            flush_pending_writes();
        }
    }

    BatchScheduler& scheduler_;
    StepBackend& backend_;
    int listen_fd_ = -1;
    int epoll_fd_ = -1;
    int wake_fd_ = -1;
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread loop_thread_;

    uint64_t next_conn_id_ = 1;
    std::unordered_map<int, std::unique_ptr<ConnState>> conns_by_fd_;
    std::unordered_map<uint64_t, int> fd_by_conn_id_;

    std::mutex write_mu_;
    std::vector<PendingWrite> pending_writes_;
};

}  // namespace mate::runtime
