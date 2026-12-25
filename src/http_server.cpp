#include "http_server.hpp"
#include "cpu_affinity.hpp"
#include "json_min.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace chonk {

namespace {

int64_t now_epoch_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

int64_t now_steady_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// OpenAI `tool_choice: "required"` / Anthropic `"any"` or a named function
// cannot be expressed by the Mistral v15 chat template alone; steer the final
// turn without altering the cached system/tools prefix.
void apply_forced_tool_choice_directive(std::vector<ChatMessage>& messages,
                                        bool required, const std::string& name) {
    if (!required && name.empty()) return;
    std::string directive = !name.empty()
        ? "You must respond by calling the " + name + " tool. Do not reply with plain text."
        : "You must respond by calling one of the provided tools. Do not reply with plain text.";
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "user" || it->role == "tool") {
            if (!it->content.empty()) it->content += "\n\n";
            it->content += directive;
            return;
        }
    }
    messages.push_back(ChatMessage{"user", directive, "", {}, ""});
}

// ---------------------------------------------------------------------------
// JSON Serialization Helpers
// ---------------------------------------------------------------------------

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    append_json_escaped(out, s);
    return out;
}

void serialize_json_value(const json::Value& v, std::string& out) {
    switch (v.type) {
        case json::Type::Null:
            out += "null";
            break;
        case json::Type::Bool:
            out += v.b_val ? "true" : "false";
            break;
        case json::Type::Int:
            out += std::to_string(v.i_val);
            break;
        case json::Type::Float: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.f_val);
            out += buf;
            break;
        }
        case json::Type::String:
            append_json_escaped(out, v.s_val);
            break;
        case json::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.a_val.size(); ++i) {
                if (i > 0) out += ", ";
                serialize_json_value(v.a_val[i], out);
            }
            out.push_back(']');
            break;
        case json::Type::Object: {
            out.push_back('{');
            std::vector<std::string> keys;
            keys.reserve(v.o_val.size());
            for (const auto& kv : v.o_val) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out += ", ";
                append_json_escaped(out, keys[i]);
                out += ": ";
                serialize_json_value(v.o_val.at(keys[i]), out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string to_json_string(const json::Value& v) {
    std::string out;
    serialize_json_value(v, out);
    return out;
}

// ---------------------------------------------------------------------------
// Low-Level Socket I/O Helpers
// ---------------------------------------------------------------------------

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_response(int fd, int status_code, const char* status_text,
                        const char* content_type, std::string_view body) {
    std::string hdr;
    hdr.reserve(256 + body.size());
    hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + status_text + "\r\n";
    hdr += "Content-Type: ";
    hdr += content_type;
    hdr += "\r\n";
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += "Access-Control-Allow-Origin: *\r\n";
    hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
    hdr += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    hdr += "Connection: close\r\n\r\n";
    hdr.append(body.data(), body.size());
    send_all(fd, hdr);
}

void send_json_error(int fd, int status, const char* status_text,
                     const char* err_type, std::string_view msg) {
    std::string body = "{\"error\":{\"message\":";
    append_json_escaped(body, msg);
    body += ",\"type\":";
    append_json_escaped(body, err_type);
    body += "}}";
    send_http_response(fd, status, status_text, "application/json", body);
}

void send_anthropic_error(int fd, int status, const char* status_text,
                          const char* err_type, std::string_view msg) {
    std::string body = "{\"type\":\"error\",\"error\":{\"type\":";
    append_json_escaped(body, err_type);
    body += ",\"message\":";
    append_json_escaped(body, msg);
    body += "}}";
    send_http_response(fd, status, status_text, "application/json", body);
}

bool begin_sse_response(int fd) {
    static constexpr const char kSseHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, kSseHdr, sizeof(kSseHdr) - 1);
}

bool send_sse_data(int fd, std::string_view json_payload) {
    std::string frame;
    frame.reserve(json_payload.size() + 10);
    frame += "data: ";
    frame.append(json_payload.data(), json_payload.size());
    frame += "\n\n";
    return send_all(fd, frame);
}

bool send_anthropic_sse(int fd, std::string_view event_name, std::string_view json_payload) {
    std::string frame;
    frame.reserve(event_name.size() + json_payload.size() + 20);
    frame += "event: ";
    frame.append(event_name.data(), event_name.size());
    frame += "\ndata: ";
    frame.append(json_payload.data(), json_payload.size());
    frame += "\n\n";
    return send_all(fd, frame);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string size_str = raw.substr(pos, crlf - pos);
        size_t semi = size_str.find(';');
        if (semi != std::string::npos) size_str.resize(semi);
        size_t chunk_len = 0;
        try {
            chunk_len = static_cast<size_t>(std::stoull(size_str, nullptr, 16));
        } catch (...) {
            return false;
        }
        pos = crlf + 2;
        if (chunk_len == 0) return true;
        if (pos + chunk_len + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len + 2;
    }
    return false;
}

bool read_http_request(int fd, HttpRequest& req, size_t max_body_bytes) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        if (buf.size() > 65536) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }

    // Parse request line
    size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = buf.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = target.find('?');
    if (qpos != std::string::npos) {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    } else {
        req.path = target;
    }

    // Parse headers
    size_t p = line_end + 2;
    while (p < header_end) {
        size_t eol = buf.find("\r\n", p);
        if (eol == std::string::npos || eol > header_end) break;
        size_t colon = buf.find(':', p);
        if (colon != std::string::npos && colon < eol) {
            std::string k = to_lower_ascii(std::string_view(buf.data() + p, colon - p));
            size_t vs = colon + 1;
            while (vs < eol && (buf[vs] == ' ' || buf[vs] == '\t')) ++vs;
            size_t ve = eol;
            while (ve > vs && (buf[ve - 1] == ' ' || buf[ve - 1] == '\t')) --ve;
            req.headers[std::move(k)] = buf.substr(vs, ve - vs);
        }
        p = eol + 2;
    }

    const size_t body_start = header_end + 4;
    std::string body_raw = buf.substr(body_start);

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end()
                       && to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        while (body_raw.find("0\r\n\r\n") == std::string::npos) {
            if (body_raw.size() > max_body_bytes) return false;
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            body_raw.append(tmp, static_cast<size_t>(n));
        }
        if (!decode_chunked_body(body_raw, req.body)) return false;
        return true;
    }

    size_t content_length = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        try {
            content_length = static_cast<size_t>(std::stoull(cl_it->second));
        } catch (...) {
            return false;
        }
    }
    if (content_length > max_body_bytes) return false;

    while (body_raw.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        body_raw.append(tmp, static_cast<size_t>(n));
    }
    if (body_raw.size() > content_length) {
        body_raw.resize(content_length);
    }
    req.body = std::move(body_raw);
    return true;
}

// Extract text from string OR OpenAI/Anthropic array of content parts.
std::string extract_text_content(const json::Value& v) {
    if (v.is_string()) return v.s_val;
    if (v.is_array()) {
        std::string out;
        for (const auto& part : v.a_val) {
            if (part.is_string()) {
                out += part.s_val;
            } else if (part.is_object()) {
                std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
                if (ptype == "text" && part.has("text")) {
                    out += part.at("text").as_string_or("");
                }
            }
        }
        return out;
    }
    return {};
}

// Parse a single multimodal image block (OpenAI `image_url` or Anthropic `image`).
bool parse_image_content_part(const json::Value& part, size_t text_offset, ImageAttachment& img_out) {
    if (!part.is_object()) return false;
    std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
    if (ptype == "image_url") {
        const auto* iu = part.get("image_url");
        if (!iu) return false;
        std::string url;
        if (iu->is_string()) {
            url = iu->s_val;
        } else if (iu->is_object() && iu->has("url")) {
            url = iu->at("url").as_string_or("");
        }
        if (url.empty()) return false;
        img_out = ImageAttachment{};
        parse_image_data_uri(url, img_out);
        img_out.text_char_offset = text_offset;
        return true;
    }
    if (ptype == "image") {
        const auto* src = part.get("source");
        if (!src || !src->is_object()) return false;
        std::string stype = src->has("type") ? src->at("type").as_string_or("") : "";
        img_out = ImageAttachment{};
        img_out.text_char_offset = text_offset;
        if (stype == "base64") {
            img_out.media_type = src->has("media_type") ? src->at("media_type").as_string_or("image/png") : "image/png";
            img_out.data_base64 = src->has("data") ? src->at("data").as_string_or("") : "";
            return !img_out.data_base64.empty();
        }
        if (stype == "url") {
            std::string url = src->has("url") ? src->at("url").as_string_or("") : "";
            if (url.empty()) return false;
            parse_image_data_uri(url, img_out);
            return true;
        }
    }
    return false;
}

// Extract interleaved text and multimodal images from string OR OpenAI/Anthropic content array.
void extract_content_and_images(const json::Value& v,
                                std::string& text_out,
                                std::vector<ImageAttachment>& images_out) {
    if (v.is_string()) {
        text_out += v.s_val;
        return;
    }
    if (!v.is_array()) return;
    for (const auto& part : v.a_val) {
        if (part.is_string()) {
            text_out += part.s_val;
        } else if (part.is_object()) {
            std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
            if (ptype == "text" && part.has("text")) {
                text_out += part.at("text").as_string_or("");
            } else {
                ImageAttachment img;
                if (parse_image_content_part(part, text_out.size(), img)) {
                    images_out.push_back(std::move(img));
                }
            }
        }
    }
}

void collect_prompt_images(const std::vector<ChatMessage>& messages,
                           const std::vector<FormattedImageSpan>& spans,
                           std::vector<ImageAttachment>& out_images) {
    out_images.clear();
    out_images.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.message_index < messages.size() &&
            sp.image_index < messages[sp.message_index].images.size()) {
            out_images.push_back(messages[sp.message_index].images[sp.image_index]);
        }
    }
}

// Parse OpenAI/Anthropic reasoning effort & thinking_budget fields cleanly.
void parse_reasoning_and_budget(const json::Value& root,
                                bool is_anthropic,
                                GenerationRequest& req) {
    bool thinking_disabled = false;
    bool has_effort = false;
    std::string raw_effort;

    // 1. Check `thinking` object (Anthropic or OpenAI-compat)
    if (const auto* th = root.get("thinking"); th && th->is_object()) {
        std::string ttype = th->has("type") ? th->at("type").as_string_or("") : "";
        if (ttype == "disabled") {
            thinking_disabled = true;
            req.sampling.thinking_budget = 0;
            req.sampling.reasoning_effort = "none";
            req.format_opts.reasoning_effort = "";
        } else if (ttype == "enabled" || ttype == "adaptive") {
            if (const auto* bt = th->get("budget_tokens"); bt && bt->is_number()) {
                int32_t budget = static_cast<int32_t>(bt->as_int(4096));
                req.sampling.thinking_budget = budget;
                if (is_anthropic) {
                    if (budget <= 1024) raw_effort = "low";
                    else if (budget >= 16384) raw_effort = "max";
                    else raw_effort = "high";
                    has_effort = true;
                }
            } else if (is_anthropic) {
                raw_effort = "high";
                has_effort = true;
            }
        }
    }

    // 2. Check explicit effort fields (OpenAI `reasoning_effort`, `chat_template_kwargs.reasoning_effort`,
    //    `extra_body.reasoning_effort`, Anthropic `output_config.effort`)
    const json::Value* ctk = root.get("chat_template_kwargs");
    if (ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && et->is_bool() && !et->b_val) {
            thinking_disabled = true;
            req.sampling.thinking_budget = 0;
            req.sampling.reasoning_effort = "none";
            req.format_opts.reasoning_effort = "";
        }
    }

    if (!thinking_disabled) {
        std::string found_effort;
        if (const auto* v = root.get("reasoning_effort"); v && v->is_string()) {
            found_effort = v->s_val;
        } else if (ctk && ctk->is_object() && ctk->has("reasoning_effort") && ctk->at("reasoning_effort").is_string()) {
            found_effort = ctk->at("reasoning_effort").s_val;
        } else if (const auto* eb = root.get("extra_body"); eb && eb->is_object() &&
                   eb->has("reasoning_effort") && eb->at("reasoning_effort").is_string()) {
            found_effort = eb->at("reasoning_effort").s_val;
        } else if (const auto* oc = root.get("output_config"); oc && oc->is_object() &&
                   oc->has("effort") && oc->at("effort").is_string()) {
            found_effort = oc->at("effort").s_val;
        }

        if (!found_effort.empty()) {
            raw_effort = found_effort;
            has_effort = true;
        }

        if (has_effort) {
            req.sampling.reasoning_effort = raw_effort;
            std::string norm = normalize_mistral_v15_effort(raw_effort);
            req.format_opts.reasoning_effort = norm;
            if (norm.empty()) {
                thinking_disabled = true;
                if (req.sampling.thinking_budget < 0) req.sampling.thinking_budget = 0;
            }
        }
    }

    // 3. Explicit `thinking_budget` overrides: top-level, `sampling_params.thinking_budget`, `extra_body.thinking_budget`
    if (const auto* v = root.get("thinking_budget"); v && v->is_number()) {
        req.sampling.thinking_budget = static_cast<int32_t>(v->as_int(-1));
    } else if (const auto* sp = root.get("sampling_params"); sp && sp->is_object()) {
        if (const auto* tb = sp->get("thinking_budget"); tb && tb->is_number()) {
            req.sampling.thinking_budget = static_cast<int32_t>(tb->as_int(-1));
        }
    } else if (const auto* eb = root.get("extra_body"); eb && eb->is_object()) {
        if (const auto* tb = eb->get("thinking_budget"); tb && tb->is_number()) {
            req.sampling.thinking_budget = static_cast<int32_t>(tb->as_int(-1));
        }
    }

    if (req.sampling.thinking_budget == 0) {
        req.format_opts.reasoning_effort = "";
        if (req.sampling.reasoning_effort.empty()) req.sampling.reasoning_effort = "none";
    }
}

// Validate JSON string for Anthropic tool_use.input (must be JSON object).
std::string ensure_json_object(std::string_view raw) {
    size_t s = 0;
    while (s < raw.size() && (raw[s] == ' ' || raw[s] == '\t' || raw[s] == '\n' || raw[s] == '\r')) ++s;
    size_t e = raw.size();
    while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\n' || raw[e - 1] == '\r')) --e;
    std::string_view trimmed = raw.substr(s, e - s);
    if (trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}') {
        try {
            auto parsed = json::parse(trimmed);
            if (parsed.is_object()) return std::string(trimmed);
        } catch (...) {
        }
    }
    return "{}";
}

} // namespace

// ---------------------------------------------------------------------------
// HttpServer Lifecycle & Metrics
// ---------------------------------------------------------------------------

HttpServer::HttpServer(const HttpServerConfig& cfg,
                       const TekkenTokenizer& tokenizer,
                       GenerateFn generate_fn)
    : cfg_(cfg),
      tokenizer_(tokenizer),
      generate_fn_(std::move(generate_fn)),
      scheduler_(nullptr),
      start_time_ms_(now_steady_ms()) {}

HttpServer::HttpServer(const HttpServerConfig& cfg,
                       const TekkenTokenizer& tokenizer,
                       IRequestScheduler& scheduler)
    : cfg_(cfg),
      tokenizer_(tokenizer),
      generate_fn_(nullptr),
      scheduler_(&scheduler),
      start_time_ms_(now_steady_ms()) {
    cfg_.serialize_generation = false;
}

HttpServer::~HttpServer() {
    stop();
}

int HttpServer::start(std::string* err) {
    if (running_.load()) return bound_port_;

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err) *err = std::string("socket() failed: ") + std::strerror(errno);
        return -1;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        if (err) *err = "Invalid bind host IPv4 address: " + cfg_.host;
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (err) *err = std::string("bind() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = static_cast<int>(ntohs(bound.sin_port));
    } else {
        bound_port_ = cfg_.port;
    }

    if (::listen(listen_fd_, 128) < 0) {
        if (err) *err = std::string("listen() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    start_time_ms_ = now_steady_ms();
    running_.store(true);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return bound_port_;
}

void HttpServer::wait() {
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void HttpServer::stop() {
    bool was_running = running_.exchange(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (was_running && accept_thread_.joinable()) {
        accept_thread_.join();
    }
    // Wait cleanly for all active client handler threads to finish before destroying HttpServer
    std::unique_lock<std::mutex> lk(inflight_mutex_);
    inflight_cv_.wait(lk, [this]() { return inflight_handlers_ == 0; });
}

void HttpServer::dispatch_generation(const GenerationRequest& req,
                                     const TokenEmitFn& emit_token,
                                     GenerationStats& stats) {
    if (scheduler_ != nullptr) {
        // Concurrent non-blocking continuous batching path (NO gen_mutex_ lock!)
        scheduler_->submit_and_stream_request(req, emit_token, stats);
        return;
    }
    std::unique_lock<std::mutex> gen_lock(gen_mutex_, std::defer_lock);
    if (cfg_.serialize_generation) gen_lock.lock();
    if (generate_fn_) {
        generate_fn_(req, emit_token, stats);
    }
}

bool HttpServer::dispatch_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                          PromptLogprobsResult& out) {
    if (scheduler_ != nullptr) {
        return scheduler_->compute_prompt_logprobs(prompt_ids, out);
    }
    if (prompt_logprobs_fn_) {
        std::unique_lock<std::mutex> gen_lock(gen_mutex_, std::defer_lock);
        if (cfg_.serialize_generation) gen_lock.lock();
        return prompt_logprobs_fn_(prompt_ids, out);
    }
    out.ok = false;
    out.error = "Prompt logprobs not supported by this backend";
    return false;
}

void HttpServer::record_metrics(const GenerationStats& st) {
    std::lock_guard<std::mutex> lk(metrics_mutex_);
    total_requests_ += 1;
    total_prompt_tokens_ += static_cast<uint64_t>(std::max(0, st.prompt_tokens));
    total_cached_prefix_tokens_ += static_cast<uint64_t>(std::max(0, st.cached_prefix_tokens));
    total_completion_tokens_ += static_cast<uint64_t>(std::max(0, st.completion_tokens));
    total_mtp_proposed_ += static_cast<uint64_t>(std::max(0, st.mtp_proposed));
    total_mtp_accepted_ += static_cast<uint64_t>(std::max(0, st.mtp_accepted));
    if (st.prefill_ms > 0.0 && st.prompt_tokens > 0) {
        total_prefill_ms_ += st.prefill_ms;
        last_prefill_tok_s_ = st.prompt_tokens / (st.prefill_ms / 1000.0);
    }
    if (st.decode_ms > 0.0 && st.completion_tokens > 0) {
        total_decode_ms_ += st.decode_ms;
        last_decode_tok_s_ = st.completion_tokens / (st.decode_ms / 1000.0);
    }
}

MetricsSnapshot HttpServer::metrics_snapshot() const {
    MetricsSnapshot s;
    s.active_requests = active_requests_.load();
    s.waiting_requests = scheduler_ ? scheduler_->waiting_count() : 0;
    {
        std::lock_guard<std::mutex> lk(metrics_mutex_);
        s.total_requests = total_requests_;
        s.total_prompt_tokens = total_prompt_tokens_;
        s.total_cached_prefix_tokens = total_cached_prefix_tokens_;
        s.total_completion_tokens = total_completion_tokens_;
        s.total_mtp_proposed = total_mtp_proposed_;
        s.total_mtp_accepted = total_mtp_accepted_;
        s.last_decode_tok_s = last_decode_tok_s_;
        s.last_prefill_tok_s = last_prefill_tok_s_;
        s.avg_decode_tok_s = (total_decode_ms_ > 0.0)
                                 ? (static_cast<double>(total_completion_tokens_) / (total_decode_ms_ / 1000.0))
                                 : 0.0;
        s.avg_prefill_tok_s = (total_prefill_ms_ > 0.0)
                                  ? (static_cast<double>(total_prompt_tokens_) / (total_prefill_ms_ / 1000.0))
                                  : 0.0;
        s.mtp_acceptance_rate = (total_mtp_proposed_ > 0)
                                    ? (static_cast<double>(total_mtp_accepted_) / static_cast<double>(total_mtp_proposed_))
                                    : 0.0;
        s.uptime_seconds = static_cast<double>(now_steady_ms() - start_time_ms_) / 1000.0;
    }
    if (kv_metrics_fn_) {
        KvPoolMetrics km = kv_metrics_fn_();
        s.kv_pool_used_tokens = km.kv_pool_used_tokens;
        s.kv_pool_total_tokens = km.kv_pool_total_tokens;
        s.prefix_cache_entries = km.prefix_cache_entries;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Accept Loop & Connection Dispatch
// ---------------------------------------------------------------------------

void HttpServer::accept_loop() {
    // Isolate HTTP accept + all detached client handler threads onto P-cores [1..N-1],
    // leaving P-core 0 exclusively for ContinuousBatchScheduler GPU dispatch (zero-op on macOS).
    (void)pin_thread_to_http_pcores();

    while (running_.load()) {
        int lfd = listen_fd_;
        if (lfd < 0) break;
        pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, 25);
        if (rc <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        // Drain all simultaneously queued connections in a tight burst without extra poll sleeps.
        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) break;

            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            {
                std::lock_guard<std::mutex> lk(inflight_mutex_);
                ++inflight_handlers_;
            }
            std::thread([this, cfd]() {
                handle_client(cfd);
                ::close(cfd);
                std::lock_guard<std::mutex> lk(inflight_mutex_);
                --inflight_handlers_;
                if (inflight_handlers_ == 0) {
                    inflight_cv_.notify_all();
                }
            }).detach();

            pollfd more{};
            more.fd = lfd;
            more.events = POLLIN;
            if (::poll(&more, 1, 0) <= 0 || !(more.revents & POLLIN)) {
                break;
            }
        }
    }
}

void HttpServer::handle_client(int client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd, req, cfg_.max_body_bytes)) {
        return;
    }

    if (req.method == "OPTIONS") {
        send_http_response(client_fd, 204, "No Content", "text/plain", "");
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        handle_health(client_fd);
        return;
    }
    if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(client_fd);
        return;
    }
    if (req.method == "GET" && req.path == "/metrics") {
        bool want_json = (req.query.find("format=json") != std::string::npos);
        auto it = req.headers.find("accept");
        if (it != req.headers.end() && it->second.find("application/json") != std::string::npos) {
            want_json = true;
        }
        handle_metrics(client_fd, want_json);
        return;
    }
    if (req.method == "POST" && req.path == "/tokenize") {
        handle_tokenize(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/messages") {
        handle_anthropic_messages(client_fd, req.body);
        return;
    }

    send_json_error(client_fd, 404, "Not Found", "not_found_error",
                    "Unknown endpoint: " + req.method + " " + req.path);
}

// ---------------------------------------------------------------------------
// GET /health, GET /v1/models, GET /metrics
// ---------------------------------------------------------------------------

void HttpServer::handle_health(int fd) {
    std::string body = "{\"status\":\"ok\",\"ready\":true,\"model\":" + json_quote(cfg_.model_id) + "}";
    send_http_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_models(int fd) {
    std::string body =
        "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(cfg_.model_id) +
        ",\"object\":\"model\",\"created\":" + std::to_string(now_epoch_sec()) +
        ",\"owned_by\":\"mistralai\",\"max_model_len\":" + std::to_string(cfg_.max_model_len) +
        "}]}";
    send_http_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_metrics(int fd, bool want_json) {
    MetricsSnapshot m = metrics_snapshot();
    char buf[2048];
    if (want_json) {
        std::snprintf(
            buf, sizeof(buf),
            "{\"model\":%s,\"active_requests\":%llu,\"waiting_requests\":%llu,\"total_requests\":%llu,"
            "\"total_prompt_tokens\":%llu,\"total_cached_prefix_tokens\":%llu,\"total_completion_tokens\":%llu,"
            "\"kv_pool_used_tokens\":%lld,\"kv_pool_total_tokens\":%lld,\"prefix_cache_entries\":%lld,"
            "\"decode_tok_s\":%.3f,\"prefill_tok_s\":%.3f,"
            "\"avg_decode_tok_s\":%.3f,\"avg_prefill_tok_s\":%.3f,"
            "\"mtp_acceptance_rate\":%.4f,\"mtp_accepted_tokens\":%llu,"
            "\"mtp_proposed_tokens\":%llu,\"uptime_seconds\":%.2f}",
            json_quote(cfg_.model_id).c_str(),
            static_cast<unsigned long long>(m.active_requests),
            static_cast<unsigned long long>(m.waiting_requests),
            static_cast<unsigned long long>(m.total_requests),
            static_cast<unsigned long long>(m.total_prompt_tokens),
            static_cast<unsigned long long>(m.total_cached_prefix_tokens),
            static_cast<unsigned long long>(m.total_completion_tokens),
            static_cast<long long>(m.kv_pool_used_tokens),
            static_cast<long long>(m.kv_pool_total_tokens),
            static_cast<long long>(m.prefix_cache_entries),
            m.last_decode_tok_s, m.last_prefill_tok_s,
            m.avg_decode_tok_s, m.avg_prefill_tok_s,
            m.mtp_acceptance_rate,
            static_cast<unsigned long long>(m.total_mtp_accepted),
            static_cast<unsigned long long>(m.total_mtp_proposed),
            m.uptime_seconds);
        send_http_response(fd, 200, "OK", "application/json", buf);
        return;
    }

    // Prometheus exposition format (sparkDash + vLLM-compatible metric names)
    std::ostringstream oss;
    oss << "# HELP spark_cu_active_requests Number of currently running inference requests\n"
        << "# TYPE spark_cu_active_requests gauge\n"
        << "spark_cu_active_requests " << m.active_requests << "\n"
        << "vllm:num_requests_running " << m.active_requests << "\n"
        << "# HELP spark_cu_waiting_requests Number of queued inference requests\n"
        << "# TYPE spark_cu_waiting_requests gauge\n"
        << "spark_cu_waiting_requests " << m.waiting_requests << "\n"
        << "vllm:num_requests_waiting " << m.waiting_requests << "\n"
        << "# HELP spark_cu_requests_total Total completed requests\n"
        << "# TYPE spark_cu_requests_total counter\n"
        << "spark_cu_requests_total " << m.total_requests << "\n"
        << "# HELP spark_cu_prompt_tokens_total Total prompt tokens processed\n"
        << "# TYPE spark_cu_prompt_tokens_total counter\n"
        << "spark_cu_prompt_tokens_total " << m.total_prompt_tokens << "\n"
        << "vllm:prompt_tokens_total " << m.total_prompt_tokens << "\n"
        << "# HELP spark_cu_completion_tokens_total Total completion tokens generated\n"
        << "# TYPE spark_cu_completion_tokens_total counter\n"
        << "spark_cu_completion_tokens_total " << m.total_completion_tokens << "\n"
        << "vllm:generation_tokens_total " << m.total_completion_tokens << "\n"
        << "# HELP spark_cu_decode_tokens_per_second Latest request decode throughput (tok/s)\n"
        << "# TYPE spark_cu_decode_tokens_per_second gauge\n"
        << "spark_cu_decode_tokens_per_second " << m.last_decode_tok_s << "\n"
        << "spark_cu_avg_decode_tokens_per_second " << m.avg_decode_tok_s << "\n"
        << "# HELP spark_cu_prefill_tokens_per_second Latest request prefill throughput (tok/s)\n"
        << "# TYPE spark_cu_prefill_tokens_per_second gauge\n"
        << "spark_cu_prefill_tokens_per_second " << m.last_prefill_tok_s << "\n"
        << "spark_cu_avg_prefill_tokens_per_second " << m.avg_prefill_tok_s << "\n"
        << "# HELP spark_cu_mtp_acceptance_rate MTP speculative decoding draft acceptance rate\n"
        << "# TYPE spark_cu_mtp_acceptance_rate gauge\n"
        << "spark_cu_mtp_acceptance_rate " << m.mtp_acceptance_rate << "\n"
        << "vllm:spec_decode_draft_acceptance_rate " << m.mtp_acceptance_rate << "\n"
        << "spark_cu_mtp_accepted_total " << m.total_mtp_accepted << "\n"
        << "spark_cu_mtp_proposed_total " << m.total_mtp_proposed << "\n"
        << "# HELP spark_cu_cached_prefix_tokens_total Total prompt tokens served from prefix cache\n"
        << "# TYPE spark_cu_cached_prefix_tokens_total counter\n"
        << "spark_cu_cached_prefix_tokens_total " << m.total_cached_prefix_tokens << "\n"
        << "# HELP spark_cu_kv_pool_used_tokens Current paged KV pool tokens in use (active slots + prefix snapshots)\n"
        << "# TYPE spark_cu_kv_pool_used_tokens gauge\n"
        << "spark_cu_kv_pool_used_tokens " << m.kv_pool_used_tokens << "\n"
        << "kv_pool_used_tokens " << m.kv_pool_used_tokens << "\n"
        << "# HELP spark_cu_kv_pool_total_tokens Total paged KV pool capacity in tokens\n"
        << "# TYPE spark_cu_kv_pool_total_tokens gauge\n"
        << "spark_cu_kv_pool_total_tokens " << m.kv_pool_total_tokens << "\n"
        << "# HELP spark_cu_prefix_cache_entries Number of active radix/GDP prefix cache snapshots\n"
        << "# TYPE spark_cu_prefix_cache_entries gauge\n"
        << "spark_cu_prefix_cache_entries " << m.prefix_cache_entries << "\n"
        << "chonk_uptime_seconds " << m.uptime_seconds << "\n";
    send_http_response(fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", oss.str());
}

// ---------------------------------------------------------------------------
// POST /tokenize (vLLM-compatible Tekken v15 tokenization endpoint)
// ---------------------------------------------------------------------------

void HttpServer::handle_tokenize(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    const auto* pv = root.get("prompt");
    if (!pv || !pv->is_string()) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt must be a string");
        return;
    }
    bool add_special = true;
    if (const auto* as = root.get("add_special_tokens"); as && as->is_bool()) {
        add_special = as->b_val;
    }

    std::vector<int32_t> tokens = tokenizer_.encode(pv->s_val, /*add_bos=*/add_special, /*add_eos=*/false);
    std::string resp;
    resp.reserve(tokens.size() * 8 + 64);
    resp += "{\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) resp.push_back(',');
        resp += std::to_string(tokens[i]);
    }
    resp += "],\"count\":";
    resp += std::to_string(tokens.size());
    resp += ",\"max_model_len\":";
    resp += std::to_string(cfg_.max_model_len);
    resp += "}";
    send_http_response(fd, 200, "OK", "application/json", resp);
}

// ---------------------------------------------------------------------------
// POST /v1/completions (OpenAI Completions: string/token-ID prompts, SSE,
//                       ignore_eos, and teacher-forced echo/prompt_logprobs)
// ---------------------------------------------------------------------------

void HttpServer::handle_completions(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "cmpl-" + std::to_string(now_epoch_sec()) + "-" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;
    req.enable_think_guard = false; // Raw completions never inject [/THINK] Think-Guard.

    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) req.include_usage = iu->as_bool(true);
    }

    const json::Value* sp_obj = root.get("sampling_params");
    auto get_num = [&](const char* key) -> const json::Value* {
        if (const auto* v = root.get(key); v && v->is_number()) return v;
        if (sp_obj && sp_obj->is_object()) {
            if (const auto* v = sp_obj->get(key); v && v->is_number()) return v;
        }
        return nullptr;
    };

    req.sampling.temperature = 0.0f;
    if (const auto* v = get_num("temperature"))
        req.sampling.temperature = static_cast<float>(v->as_double(0.0));
    if (const auto* v = get_num("top_p"))
        req.sampling.top_p = static_cast<float>(v->as_double(1.0));
    if (const auto* v = get_num("min_p"))
        req.sampling.min_p = static_cast<float>(v->as_double(0.0));
    if (const auto* v = get_num("top_k"))
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));

    req.sampling.max_tokens = 16;
    bool explicit_max_tokens = false;
    if (const auto* v = root.get("max_tokens"); v && v->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(16));
        explicit_max_tokens = true;
    } else if (const auto* v2 = root.get("max_completion_tokens"); v2 && v2->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v2->as_int(16));
        explicit_max_tokens = true;
    }
    if (const auto* v = get_num("seed"))
        req.sampling.seed = v->as_int(-1);
    if (const auto* v = root.get("ignore_eos"); v && v->is_bool()) {
        req.sampling.ignore_eos = v->b_val;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v2 = sp_obj->get("ignore_eos"); v2 && v2->is_bool()) {
            req.sampling.ignore_eos = v2->b_val;
        }
    }

    const bool want_echo = root.has("echo") && root.at("echo").as_bool(false);
    bool want_logprobs = false;
    if (const auto* lp = root.get("logprobs")) {
        if (lp->is_bool()) want_logprobs = lp->b_val;
        else if (lp->is_number()) want_logprobs = (lp->as_int(0) > 0);
    }
    bool want_prompt_logprobs = false;
    if (const auto* plp = root.get("prompt_logprobs")) {
        if (plp->is_number() && plp->as_int(-1) >= 0) want_prompt_logprobs = true;
        else if (plp->is_bool() && plp->b_val) want_prompt_logprobs = true;
    }

    const auto* pv = root.get("prompt");
    if (!pv) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt is required");
        return;
    }

    const bool has_add_special = (root.get("add_special_tokens") != nullptr && root.at("add_special_tokens").is_bool());
    std::string raw_prompt_text;
    if (pv->is_string()) {
        const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : true;
        raw_prompt_text = pv->s_val;
        req.prompt_ids = tokenizer_.encode(pv->s_val, /*add_bos=*/add_special, /*add_eos=*/false);
    } else if (pv->is_array() && !pv->a_val.empty()) {
        if (pv->a_val[0].is_number()) {
            const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : false;
            req.prompt_ids.reserve(pv->a_val.size() + (add_special ? 1u : 0u));
            if (add_special) req.prompt_ids.push_back(tokenizer_.special().bos);
            for (const auto& el : pv->a_val) {
                if (!el.is_number()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt token IDs must be integers");
                    return;
                }
                const int64_t tid = el.as_int(-1);
                if (tid < 0 || tid >= tokenizer_.vocab_size()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                    return;
                }
                req.prompt_ids.push_back(static_cast<int32_t>(tid));
            }
        } else if (pv->a_val[0].is_string()) {
            const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : true;
            raw_prompt_text = pv->a_val[0].s_val;
            req.prompt_ids = tokenizer_.encode(raw_prompt_text, /*add_bos=*/add_special, /*add_eos=*/false);
        } else {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error", "unsupported prompt array element type");
            return;
        }
    } else {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or token-ID array");
        return;
    }

    if (req.prompt_ids.empty()) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt tokenized to zero tokens");
        return;
    }

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (!explicit_max_tokens && prompt_toks < limit &&
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }
    if (prompt_toks >= limit ||
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        std::string msg =
            "This model's maximum context length is " + std::to_string(limit) +
            " tokens. However, your prompt resulted in " + std::to_string(prompt_toks) +
            " tokens (" + std::to_string(prompt_toks) + " + " +
            std::to_string(req.sampling.max_tokens) + " > " + std::to_string(limit) +
            " exceed context limit). Please reduce the length of the prompt or completion.";
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }

    const int64_t created = now_epoch_sec();

    // Teacher-forced prompt logprobs path (`echo=true, logprobs=1` or `prompt_logprobs>=0`)
    if ((want_echo && want_logprobs) || want_prompt_logprobs) {
        PromptLogprobsResult lp_res;
        if (!dispatch_prompt_logprobs(req.prompt_ids, lp_res) || !lp_res.ok) {
            send_json_error(fd, 501, "Not Implemented", "server_error",
                            lp_res.error.empty() ? "prompt logprobs not supported" : lp_res.error);
            return;
        }

        GenerationStats st;
        st.prompt_tokens = prompt_toks;
        st.completion_tokens = 1;
        st.prefill_ms = lp_res.prefill_ms;
        st.finish_reason = "length";
        record_metrics(st);

        std::string first_piece;
        {
            StreamingUtf8Decoder u;
            u.push(tokenizer_.token_bytes(lp_res.first_token, /*skip_special_tokens=*/false), first_piece);
            u.flush(first_piece);
        }
        std::string out_text = want_echo ? (raw_prompt_text + first_piece) : first_piece;

        std::string resp;
        resp.reserve(static_cast<size_t>(prompt_toks) * 24 + out_text.size() + 512);
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"text_completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"text\":";
        append_json_escaped(resp, out_text);
        resp += ",\"logprobs\":{\"tokens\":[";
        std::string safe_tok;
        for (int32_t i = 0; i < prompt_toks; ++i) {
            if (i > 0) resp.push_back(',');
            safe_tok.clear();
            StreamingUtf8Decoder u;
            u.push(tokenizer_.token_bytes(req.prompt_ids[static_cast<size_t>(i)], false), safe_tok);
            u.flush(safe_tok);
            append_json_escaped(resp, safe_tok);
        }
        resp.push_back(',');
        append_json_escaped(resp, first_piece);
        resp += "],\"token_logprobs\":[";
        char numbuf[48];
        for (size_t i = 0; i < lp_res.prompt_logprobs.size(); ++i) {
            if (i > 0) resp.push_back(',');
            float v = lp_res.prompt_logprobs[i];
            if (!std::isfinite(v)) {
                resp += "null";
            } else {
                std::snprintf(numbuf, sizeof(numbuf), "%.7g", static_cast<double>(v));
                resp += numbuf;
            }
        }
        resp.push_back(',');
        if (!std::isfinite(lp_res.first_token_logprob)) {
            resp += "null";
        } else {
            std::snprintf(numbuf, sizeof(numbuf), "%.7g", static_cast<double>(lp_res.first_token_logprob));
            resp += numbuf;
        }
        resp += "]},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":";
        resp += std::to_string(prompt_toks);
        resp += ",\"completion_tokens\":1,\"total_tokens\":";
        resp += std::to_string(prompt_toks + 1);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":0}}}";
        send_http_response(fd, 200, "OK", "application/json", resp);
        return;
    }

    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(1, req.sampling.max_tokens)));
        dispatch_generation(req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            return running_.load(std::memory_order_relaxed);
        }, stats);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        if (stats.error.empty() && stats.completion_tokens == 0 && stats.finish_reason == "stop") {
            // EOS generated on step 1 still counts as 1 completion token in OpenAI /v1/completions.
            stats.completion_tokens = 1;
        }
        record_metrics(stats);

        if (!stats.error.empty()) {
            send_json_error(fd, 500, "Internal Server Error", "server_error", stats.error);
            return;
        }

        std::string text = tokenizer_.decode(generated_ids, /*skip_special_tokens=*/false);
        if (want_echo && !raw_prompt_text.empty()) text = raw_prompt_text + text;

        std::string resp;
        resp.reserve(text.size() + 384);
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"text_completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"text\":";
        append_json_escaped(resp, text);
        resp += ",\"logprobs\":null,\"finish_reason\":" + json_quote(stats.finish_reason);
        resp += "}],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens);
        resp += ",\"completion_tokens\":" + std::to_string(stats.completion_tokens);
        resp += ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens));
        resp += "}}}";
        send_http_response(fd, 200, "OK", "application/json", resp);
        return;
    }

    // Streaming SSE path for /v1/completions (RigMark prefill & OpenAI completions)
    if (!begin_sse_response(fd)) return;

    const std::string chunk_hdr =
        "{\"id\":" + json_quote(req.request_id) +
        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
        ",\"model\":" + json_quote(req.model);

    bool client_ok = true;
    StreamingUtf8Decoder utf8;
    std::string piece;
    std::string sse_buf;
    sse_buf.reserve(chunk_hdr.size() + 256);

    auto emit_text = [&](std::string_view txt) {
        if (!client_ok || txt.empty()) return;
        sse_buf.clear();
        sse_buf += "data: ";
        sse_buf += chunk_hdr;
        sse_buf += ",\"choices\":[{\"text\":";
        append_json_escaped(sse_buf, txt);
        sse_buf += ",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
        client_ok = send_all(fd, sse_buf);
    };

    dispatch_generation(req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        piece.clear();
        utf8.push(tokenizer_.token_bytes(token_id, /*skip_special_tokens=*/false), piece);
        if (!piece.empty()) emit_text(piece);
        return client_ok;
    }, stats);

    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    record_metrics(stats);

    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload =
                "{\"error\":{\"message\":" + json_quote(stats.error) +
                ",\"type\":\"server_error\",\"code\":\"internal_error\"}}";
            send_sse_data(fd, err_payload);
            send_sse_data(fd, "[DONE]");
        }
        return;
    }

    piece.clear();
    utf8.flush(piece);
    if (!piece.empty()) emit_text(piece);

    if (client_ok) {
        std::string finish_chunk =
            chunk_hdr + ",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":" +
            json_quote(stats.finish_reason) + "}]}";
        client_ok = send_sse_data(fd, finish_chunk);

        if (client_ok && req.include_usage) {
            std::string usage_chunk =
                chunk_hdr + ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
                std::to_string(stats.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}}}";
            client_ok = send_sse_data(fd, usage_chunk);
        }

        if (client_ok) {
            send_sse_data(fd, "[DONE]");
        }
    }
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions (OpenAI-Compatible Streaming & Non-Streaming)
// ---------------------------------------------------------------------------

void HttpServer::handle_chat_completions(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "chatcmpl-" + std::to_string(now_epoch_sec()) + "-" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;

    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) req.include_usage = iu->as_bool(true);
    }

    // Sampling parameters (top-level with `sampling_params` fallback)
    const json::Value* sp_obj = root.get("sampling_params");
    auto get_num = [&](const char* key) -> const json::Value* {
        if (const auto* v = root.get(key); v && v->is_number()) return v;
        if (sp_obj && sp_obj->is_object()) {
            if (const auto* v = sp_obj->get(key); v && v->is_number()) return v;
        }
        return nullptr;
    };

    if (const auto* v = get_num("temperature"))
        req.sampling.temperature = static_cast<float>(v->as_double(0.7));
    if (const auto* v = get_num("top_p"))
        req.sampling.top_p = static_cast<float>(v->as_double(0.95));
    if (const auto* v = get_num("min_p"))
        req.sampling.min_p = static_cast<float>(v->as_double(0.0));
    if (const auto* v = get_num("top_k"))
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));

    bool explicit_max_tokens = false;
    if (const auto* v = root.get("max_completion_tokens"); v && v->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(4096));
        explicit_max_tokens = true;
    } else if (const auto* v2 = root.get("max_tokens"); v2 && v2->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v2->as_int(4096));
        explicit_max_tokens = true;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v3 = sp_obj->get("max_new_tokens"); v3 && v3->is_number()) {
            req.sampling.max_tokens = static_cast<int32_t>(v3->as_int(4096));
            explicit_max_tokens = true;
        }
    }

    if (const auto* v = get_num("seed"))
        req.sampling.seed = v->as_int(-1);
    if (const auto* v = root.get("ignore_eos"); v && v->is_bool()) {
        req.sampling.ignore_eos = v->b_val;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v2 = sp_obj->get("ignore_eos"); v2 && v2->is_bool()) {
            req.sampling.ignore_eos = v2->b_val;
        }
    }
    const json::Value* stop_v = root.get("stop");
    if (!stop_v && sp_obj && sp_obj->is_object()) stop_v = sp_obj->get("stop");
    if (stop_v) {
        if (stop_v->is_string()) req.sampling.stop.push_back(stop_v->s_val);
        else if (stop_v->is_array()) {
            for (const auto& s : stop_v->a_val) if (s.is_string()) req.sampling.stop.push_back(s.s_val);
        }
    }

    // Reasoning effort & thinking budget (OpenAI / chat_template_kwargs / extra_body / output_config)
    parse_reasoning_and_budget(root, /*is_anthropic=*/false, req);

    if (const auto* v = root.get("continue_final_message"); v && v->is_bool()) {
        req.format_opts.continue_final_message = v->b_val;
    }

    // Tool choice (`auto`, `none`, `required`, or `{"type":"function","function":{"name":...}}`)
    bool tool_choice_required = false;
    bool tool_choice_named = false;
    std::string tool_choice_name;
    if (const auto* tc = root.get("tool_choice")) {
        if (tc->is_string()) {
            req.format_opts.tool_choice = tc->s_val;
            if (tc->s_val == "required" || tc->s_val == "any") {
                tool_choice_required = true;
            } else if (tc->s_val != "auto" && tc->s_val != "none" && !tc->s_val.empty()) {
                tool_choice_named = true;
                tool_choice_name = tc->s_val;
            }
        } else if (tc->is_object()) {
            std::string ttype = tc->has("type") ? tc->at("type").as_string_or("") : "";
            if (ttype == "function" && tc->has("function") && tc->at("function").is_object()) {
                const auto& fn = tc->at("function");
                req.format_opts.tool_choice = fn.has("name") ? fn.at("name").as_string_or("auto") : "auto";
                tool_choice_named = true;
                tool_choice_name = req.format_opts.tool_choice;
            } else if (ttype == "required" || ttype == "any") {
                req.format_opts.tool_choice = ttype;
                tool_choice_required = true;
            } else if (!ttype.empty()) {
                req.format_opts.tool_choice = ttype;
            }
        }
    }

    // Tools & response_format json_schema
    if (req.format_opts.tool_choice != "none") {
        if (const auto* tools = root.get("tools"); tools && tools->is_array() && !tools->a_val.empty()) {
            if (tool_choice_named) {
                json::Value filtered;
                filtered.type = json::Type::Array;
                for (const auto& tool : tools->a_val) {
                    const auto* fn = tool.get("function");
                    if (fn && fn->is_object() && fn->has("name") &&
                        fn->at("name").as_string_or("") == tool_choice_name) {
                        filtered.a_val.push_back(tool);
                    }
                }
                if (filtered.a_val.empty()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                                    "tool_choice names an unknown function: " + tool_choice_name);
                    return;
                }
                req.format_opts.tools_json = to_json_string(filtered);
            } else {
                req.format_opts.tools_json = to_json_string(*tools);
            }
        } else if (tool_choice_named) {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                            "tool_choice names an unknown function: " + tool_choice_name);
            return;
        }
    }
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
            if (const auto* sch = js->get("schema"); sch && sch->is_object()) {
                req.format_opts.json_schema_json = to_json_string(*sch);
            }
        }
    }

    // Messages (text + multimodal image_url/image + assistant tool_calls + tool name/tool_call_id)
    const auto* msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->a_val.empty()) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "messages must be a non-empty array");
        return;
    }
    for (const auto& m : msgs->a_val) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        cm.role = m.has("role") ? m.at("role").as_string_or("user") : "user";
        if (const auto* c = m.get("content")) {
            extract_content_and_images(*c, cm.content, cm.images);
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->s_val;
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->s_val;
        }
        if (const auto* tcid = m.get("tool_call_id"); tcid && tcid->is_string()) {
            cm.tool_call_id = tcid->s_val;
        }
        if (const auto* nm = m.get("name"); nm && nm->is_string()) {
            cm.name = nm->s_val;
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->a_val) {
                if (!tc.is_object()) continue;
                ToolCall call;
                call.id = tc.has("id") ? tc.at("id").as_string_or("call00001") : "call00001";
                if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                    call.name = fn->has("name") ? fn->at("name").as_string_or("") : "";
                    if (const auto* args = fn->get("arguments")) {
                        call.arguments_json = args->is_string() ? args->s_val : to_json_string(*args);
                    }
                }
                if (!call.name.empty()) cm.tool_calls.push_back(std::move(call));
            }
        }
        req.messages.push_back(std::move(cm));
    }

    apply_forced_tool_choice_directive(req.messages, tool_choice_required,
                                       tool_choice_named ? tool_choice_name : "");

    // Pre-tokenize prompt and validate context window BEFORE queuing generation!
    auto formatted = tokenizer_.format_chat_v15_multimodal(req.messages, req.format_opts);
    req.prompt_ids = std::move(formatted.tokens);
    req.image_spans = std::move(formatted.image_spans);
    collect_prompt_images(req.messages, req.image_spans, req.images);

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (!explicit_max_tokens && prompt_toks < limit &&
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }
    if (limit > 0 &&
        (prompt_toks >= limit ||
         static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit))) {
        std::string msg =
            "This model's maximum context length is " + std::to_string(limit) +
            " tokens. However, your messages resulted in " + std::to_string(prompt_toks) +
            " tokens (" + std::to_string(prompt_toks) + " + " + std::to_string(req.sampling.max_tokens) +
            " > " + std::to_string(limit) +
            " exceed context limit). Please reduce the length of the messages or completion.";
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }

    struct ActiveGuard {
        std::atomic<uint64_t>& c;
        explicit ActiveGuard(std::atomic<uint64_t>& a) : c(a) { c.fetch_add(1); }
        ~ActiveGuard() { c.fetch_sub(1); }
    } active_guard(active_requests_);

    const int64_t created = now_epoch_sec();
    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(16, req.sampling.max_tokens)));
        dispatch_generation(req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            return running_.load(std::memory_order_relaxed);
        }, stats);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        record_metrics(stats);

        if (!stats.error.empty()) {
            send_json_error(fd, 500, "Internal Server Error", "server_error", stats.error);
            return;
        }

        ParsedAssistantOutput parsed = tokenizer_.parse_assistant_output(generated_ids);
        std::string finish_reason = !parsed.tool_calls.empty() ? "tool_calls" : stats.finish_reason;

        std::string resp;
        resp.reserve(512 + parsed.content.size() + parsed.reasoning.size());
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (parsed.content.empty() && !parsed.tool_calls.empty()) {
            resp += "null";
        } else {
            append_json_escaped(resp, parsed.content);
        }
        if (!parsed.reasoning.empty()) {
            resp += ",\"reasoning_content\":";
            append_json_escaped(resp, parsed.reasoning);
            resp += ",\"reasoning\":";
            append_json_escaped(resp, parsed.reasoning);
        }
        if (!parsed.tool_calls.empty()) {
            resp += ",\"tool_calls\":[";
            for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                if (i > 0) resp.push_back(',');
                const auto& tc = parsed.tool_calls[i];
                resp += "{\"id\":" + json_quote(tc.id) + ",\"type\":\"function\",\"function\":{\"name\":";
                append_json_escaped(resp, tc.name);
                resp += ",\"arguments\":";
                append_json_escaped(resp, tc.arguments_json);
                resp += "}}";
            }
            resp.push_back(']');
        }
        resp += "},\"finish_reason\":" + json_quote(finish_reason) + "}],\"usage\":{\"prompt_tokens\":";
        resp += std::to_string(stats.prompt_tokens);
        resp += ",\"completion_tokens\":" + std::to_string(stats.completion_tokens);
        resp += ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}";
        resp += "}}";
        send_http_response(fd, 200, "OK", "application/json", resp);
        return;
    }

    // Streaming SSE path (OpenAI / OpenClaw / Claudio parity)
    if (!begin_sse_response(fd)) return;

    const std::string chunk_hdr =
        "{\"id\":" + json_quote(req.request_id) +
        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
        ",\"model\":" + json_quote(req.model);
    const std::string chunk_prefix = chunk_hdr + ",\"choices\":[{\"index\":0,\"delta\":";

    bool client_ok = send_sse_data(fd, chunk_prefix + "{\"role\":\"assistant\"},\"finish_reason\":null}]}");

    ToolCallStreamParser parser(tokenizer_, seq ^ static_cast<uint64_t>(created));

    std::string sse_buf;
    sse_buf.reserve(chunk_prefix.size() + 256);

    auto emit_event = [&](const StreamEvent& ev) {
        if (!client_ok) return;
        std::string delta_json = ToolCallStreamParser::format_openai_delta(ev);
        if (delta_json.empty()) return;
        sse_buf.clear();
        sse_buf += "data: ";
        sse_buf += chunk_prefix;
        sse_buf += delta_json;
        sse_buf += ",\"finish_reason\":null}]}\n\n";
        client_ok = send_all(fd, sse_buf);
    };

    dispatch_generation(req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        parser.feed_token(token_id, emit_event);
        return client_ok;
    }, stats);

    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    record_metrics(stats);

    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload =
                "{\"error\":{\"message\":" + json_quote(stats.error) +
                ",\"type\":\"server_error\",\"code\":\"internal_error\"}}";
            send_sse_data(fd, err_payload);
            send_sse_data(fd, "[DONE]");
        }
        return;
    }

    parser.finish(emit_event);

    if (client_ok) {
        std::string finish_reason = parser.has_tool_calls() ? "tool_calls" : stats.finish_reason;
        // 1. Final choice chunk with finish_reason
        std::string finish_chunk = chunk_prefix + "{},\"finish_reason\":" + json_quote(finish_reason) + "}]}";
        client_ok = send_sse_data(fd, finish_chunk);

        // 2. Exact OpenAI/OpenClaw final usage-only SSE chunk (`choices: []`) right before `data: [DONE]`
        if (client_ok && req.include_usage) {
            std::string usage_chunk =
                chunk_hdr + ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
                std::to_string(stats.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}}}";
            client_ok = send_sse_data(fd, usage_chunk);
        }

        // 3. Stream terminator
        if (client_ok) {
            send_sse_data(fd, "[DONE]");
        }
    }
}

// ---------------------------------------------------------------------------
// POST /v1/messages (Anthropic Messages API for Claude Code / OpenClaw)
// ---------------------------------------------------------------------------

void HttpServer::handle_anthropic_messages(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "msg_" + std::to_string(now_epoch_sec()) + "_" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;

    // Sampling
    if (const auto* v = root.get("max_tokens"); v && v->is_number())
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(4096));
    if (const auto* v = root.get("temperature"); v && v->is_number())
        req.sampling.temperature = static_cast<float>(v->as_double(0.7));
    if (const auto* v = root.get("top_p"); v && v->is_number())
        req.sampling.top_p = static_cast<float>(v->as_double(0.95));
    if (const auto* v = root.get("top_k"); v && v->is_number())
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));
    if (const auto* v = root.get("stop_sequences"); v && v->is_array()) {
        for (const auto& s : v->a_val) if (s.is_string()) req.sampling.stop.push_back(s.s_val);
    }

    // Anthropic `thinking` + `output_config.effort` + `thinking_budget` + `chat_template_kwargs`
    parse_reasoning_and_budget(root, /*is_anthropic=*/true, req);

    // Anthropic `tool_choice` ({type: "auto"|"none"|"any"|"tool", name?})
    bool tool_choice_required = false;
    bool tool_choice_named = false;
    std::string tool_choice_name;
    if (const auto* tc = root.get("tool_choice"); tc && tc->is_object()) {
        std::string ttype = tc->has("type") ? tc->at("type").as_string_or("auto") : "auto";
        if (ttype == "tool" && tc->has("name")) {
            req.format_opts.tool_choice = tc->at("name").as_string_or("auto");
            tool_choice_named = true;
            tool_choice_name = req.format_opts.tool_choice;
        } else {
            req.format_opts.tool_choice = ttype;
            if (ttype == "any") tool_choice_required = true;
        }
    }

    // Convert Anthropic `tools` [{name, description, input_schema}] -> Mistral/OpenAI tools array
    if (req.format_opts.tool_choice != "none") {
        if (const auto* tools = root.get("tools"); tools && tools->is_array() && !tools->a_val.empty()) {
            std::string tjson = "[";
            bool first = true;
            for (const auto& t : tools->a_val) {
                if (!t.is_object() || !t.has("name")) continue;
                if (tool_choice_named && t.at("name").as_string_or("") != tool_choice_name) continue;
                if (!first) tjson += ", ";
                first = false;
                tjson += "{\"type\": \"function\", \"function\": {\"name\": ";
                append_json_escaped(tjson, t.at("name").as_string_or(""));
                if (const auto* desc = t.get("description"); desc && desc->is_string()) {
                    tjson += ", \"description\": ";
                    append_json_escaped(tjson, desc->s_val);
                }
                if (const auto* sch = t.get("input_schema"); sch && sch->is_object()) {
                    tjson += ", \"parameters\": ";
                    serialize_json_value(*sch, tjson);
                }
                tjson += "}}";
            }
            tjson.push_back(']');
            if (!first) req.format_opts.tools_json = std::move(tjson);
            else if (tool_choice_named) {
                send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error",
                                     "tool_choice names an unknown tool: " + tool_choice_name);
                return;
            }
        } else if (tool_choice_named) {
            send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error",
                                 "tool_choice names an unknown tool: " + tool_choice_name);
            return;
        }
    }

    // Optional top-level `system`
    if (const auto* sys = root.get("system")) {
        std::string sys_text = extract_text_content(*sys);
        if (!sys_text.empty()) {
            req.messages.push_back(ChatMessage{"system", std::move(sys_text), "", {}, ""});
        }
    }

    // Anthropic `messages` (handles text, image, thinking, tool_use, and user tool_result blocks)
    const auto* msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->a_val.empty()) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", "messages must be a non-empty array");
        return;
    }
    for (const auto& m : msgs->a_val) {
        if (!m.is_object()) continue;
        std::string role = m.has("role") ? m.at("role").as_string_or("user") : "user";
        const auto* content = m.get("content");
        if (!content) continue;
        if (content->is_string()) {
            req.messages.push_back(ChatMessage{role, content->s_val, "", {}, ""});
            continue;
        }
        if (!content->is_array()) continue;

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            for (const auto& blk : content->a_val) {
                if (!blk.is_object()) continue;
                std::string bt = blk.has("type") ? blk.at("type").as_string_or("") : "";
                if (bt == "text" && blk.has("text")) {
                    cm.content += blk.at("text").as_string_or("");
                } else if (bt == "thinking" && blk.has("thinking")) {
                    cm.reasoning_content += blk.at("thinking").as_string_or("");
                } else if (bt == "tool_use") {
                    ToolCall tc;
                    tc.id = blk.has("id") ? blk.at("id").as_string_or("call00001") : "call00001";
                    tc.name = blk.has("name") ? blk.at("name").as_string_or("") : "";
                    if (const auto* inp = blk.get("input")) tc.arguments_json = to_json_string(*inp);
                    else tc.arguments_json = "{}";
                    if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                }
            }
            req.messages.push_back(std::move(cm));
        } else {
            // User message may contain `tool_result` blocks (mapped to Mistral "tool" messages),
            // `text` blocks, and/or `image` blocks.
            ChatMessage user_msg;
            user_msg.role = "user";
            for (const auto& blk : content->a_val) {
                if (!blk.is_object()) continue;
                std::string bt = blk.has("type") ? blk.at("type").as_string_or("") : "";
                if (bt == "tool_result") {
                    if (!user_msg.content.empty() || !user_msg.images.empty()) {
                        req.messages.push_back(std::move(user_msg));
                        user_msg = ChatMessage{};
                        user_msg.role = "user";
                    }
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.tool_call_id = blk.has("tool_use_id") ? blk.at("tool_use_id").as_string_or("") : "";
                    if (const auto* tc = blk.get("content")) {
                        extract_content_and_images(*tc, tm.content, tm.images);
                    }
                    req.messages.push_back(std::move(tm));
                } else if (bt == "text" && blk.has("text")) {
                    user_msg.content += blk.at("text").as_string_or("");
                } else {
                    ImageAttachment img;
                    if (parse_image_content_part(blk, user_msg.content.size(), img)) {
                        user_msg.images.push_back(std::move(img));
                    }
                }
            }
            if (!user_msg.content.empty() || !user_msg.images.empty()) {
                req.messages.push_back(std::move(user_msg));
            }
        }
    }

    apply_forced_tool_choice_directive(req.messages, tool_choice_required,
                                       tool_choice_named ? tool_choice_name : "");

    // Pre-tokenize prompt and check Anthropic context overflow BEFORE queuing!
    auto formatted = tokenizer_.format_chat_v15_multimodal(req.messages, req.format_opts);
    req.prompt_ids = std::move(formatted.tokens);
    req.image_spans = std::move(formatted.image_spans);
    collect_prompt_images(req.messages, req.image_spans, req.images);

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (limit > 0 && prompt_toks >= limit) {
        std::string msg =
            "prompt is too long: " + std::to_string(prompt_toks) +
            " tokens > " + std::to_string(limit) + " maximum";
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }
    if (limit > 0 && req.sampling.max_tokens > limit - prompt_toks) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }

    struct ActiveGuard {
        std::atomic<uint64_t>& c;
        explicit ActiveGuard(std::atomic<uint64_t>& a) : c(a) { c.fetch_add(1); }
        ~ActiveGuard() { c.fetch_sub(1); }
    } active_guard(active_requests_);

    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;
    auto map_stop_reason = [](const std::string& fr, bool has_tools) -> const char* {
        if (has_tools) return "tool_use";
        if (fr == "length") return "max_tokens";
        return "end_turn";
    };

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(16, req.sampling.max_tokens)));
        dispatch_generation(req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            return running_.load(std::memory_order_relaxed);
        }, stats);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        record_metrics(stats);

        if (!stats.error.empty()) {
            send_anthropic_error(fd, 500, "Internal Server Error", "api_error", stats.error);
            return;
        }

        ParsedAssistantOutput parsed = tokenizer_.parse_assistant_output(generated_ids);
        const char* stop_reason = map_stop_reason(stats.finish_reason, !parsed.tool_calls.empty());

        std::string resp;
        resp.reserve(512 + parsed.content.size() + parsed.reasoning.size());
        resp += "{\"id\":" + json_quote(req.request_id) +
                ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_quote(req.model) +
                ",\"content\":[";
        bool first_blk = true;
        if (!parsed.reasoning.empty()) {
            resp += "{\"type\":\"thinking\",\"thinking\":";
            append_json_escaped(resp, parsed.reasoning);
            resp.push_back('}');
            first_blk = false;
        }
        if (!parsed.content.empty() || (parsed.reasoning.empty() && parsed.tool_calls.empty())) {
            if (!first_blk) resp.push_back(',');
            resp += "{\"type\":\"text\",\"text\":";
            append_json_escaped(resp, parsed.content);
            resp.push_back('}');
            first_blk = false;
        }
        for (const auto& tc : parsed.tool_calls) {
            if (!first_blk) resp.push_back(',');
            first_blk = false;
            resp += "{\"type\":\"tool_use\",\"id\":" + json_quote("toolu_" + tc.id) +
                    ",\"name\":" + json_quote(tc.name) +
                    ",\"input\":" + ensure_json_object(tc.arguments_json) + "}";
        }
        resp += "],\"stop_reason\":" + json_quote(stop_reason) +
                ",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" + std::to_string(stats.prompt_tokens) +
                ",\"cache_read_input_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) +
                ",\"output_tokens\":" + std::to_string(stats.completion_tokens) + "}}";
        send_http_response(fd, 200, "OK", "application/json", resp);
        return;
    }

    // Anthropic Messages Streaming SSE
    if (!begin_sse_response(fd)) return;

    const std::string msg_start =
        "{\"type\":\"message_start\",\"message\":{\"id\":" + json_quote(req.request_id) +
        ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_quote(req.model) +
        ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
        "\"usage\":{\"input_tokens\":" + std::to_string(prompt_toks) + ",\"output_tokens\":0}}}";
    bool client_ok = send_anthropic_sse(fd, "message_start", msg_start);

    enum class ActiveBlock : uint8_t { None, Thinking, Text, ToolUse };
    ActiveBlock active_blk = ActiveBlock::None;
    int32_t blk_index = -1;

    auto close_block = [&]() {
        if (active_blk != ActiveBlock::None && client_ok) {
            client_ok = send_anthropic_sse(
                fd, "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(blk_index) + "}");
            active_blk = ActiveBlock::None;
        }
    };

    ToolCallStreamParser parser(tokenizer_, seq ^ static_cast<uint64_t>(now_epoch_sec()));

    std::string sse_buf;
    sse_buf.reserve(512);

    auto emit_event = [&](const StreamEvent& ev) {
        if (!client_ok) return;
        switch (ev.kind) {
            case StreamEventKind::Reasoning:
                if (active_blk != ActiveBlock::Thinking) {
                    close_block();
                    ++blk_index;
                    active_blk = ActiveBlock::Thinking;
                    client_ok = send_anthropic_sse(
                        fd, "content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_index) +
                        ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
                }
                if (client_ok) {
                    sse_buf.clear();
                    sse_buf += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
                    sse_buf += std::to_string(blk_index);
                    sse_buf += ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":";
                    append_json_escaped(sse_buf, ev.text);
                    sse_buf += "}}\n\n";
                    client_ok = send_all(fd, sse_buf);
                }
                break;
            case StreamEventKind::Content:
                if (active_blk != ActiveBlock::Text) {
                    close_block();
                    ++blk_index;
                    active_blk = ActiveBlock::Text;
                    client_ok = send_anthropic_sse(
                        fd, "content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_index) +
                        ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
                }
                if (client_ok) {
                    sse_buf.clear();
                    sse_buf += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
                    sse_buf += std::to_string(blk_index);
                    sse_buf += ",\"delta\":{\"type\":\"text_delta\",\"text\":";
                    append_json_escaped(sse_buf, ev.text);
                    sse_buf += "}}\n\n";
                    client_ok = send_all(fd, sse_buf);
                }
                break;
            case StreamEventKind::ToolCallStart:
                close_block();
                ++blk_index;
                active_blk = ActiveBlock::ToolUse;
                client_ok = send_anthropic_sse(
                    fd, "content_block_start",
                    ToolCallStreamParser::format_anthropic_tool_start(blk_index, ev.call_id, ev.text));
                break;
            case StreamEventKind::ToolCallArgsDelta:
                if (active_blk == ActiveBlock::ToolUse) {
                    client_ok = send_anthropic_sse(
                        fd, "content_block_delta",
                        ToolCallStreamParser::format_anthropic_tool_args_delta(blk_index, ev.text));
                }
                break;
            case StreamEventKind::ToolCallEnd:
                close_block();
                break;
        }
    };

    dispatch_generation(req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        parser.feed_token(token_id, emit_event);
        return client_ok;
    }, stats);

    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    record_metrics(stats);

    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload =
                "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":" +
                json_quote(stats.error) + "}}";
            send_anthropic_sse(fd, "error", err_payload);
        }
        return;
    }

    parser.finish(emit_event);
    close_block();

    if (client_ok) {
        const char* stop_reason = map_stop_reason(stats.finish_reason, parser.has_tool_calls());
        std::string md =
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json_quote(stop_reason) +
            ",\"stop_sequence\":null},\"usage\":{\"input_tokens\":" + std::to_string(stats.prompt_tokens) +
            ",\"cache_read_input_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) +
            ",\"output_tokens\":" + std::to_string(stats.completion_tokens) + "}}";
        send_anthropic_sse(fd, "message_delta", md);
        send_anthropic_sse(fd, "message_stop", "{\"type\":\"message_stop\"}");
    }
}

} // namespace chonk
