#include "../src/http_server.hpp"
#include "../src/json_min.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static std::string raw_http_call(int port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return {};
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

static std::string http_body(const std::string& resp) {
    size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? std::string{} : resp.substr(p + 4);
}

int main(int argc, char** argv) {
    const std::string tekken_path =
        (argc > 1) ? std::string(argv[1]) : std::string("../meta/tekken.json");

    TekkenTokenizer tok;
    std::string err;
    CHECK(tok.load(tekken_path, &err));

    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0; // Ephemeral port
    cfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";

    // Deterministic mock inference engine using real Tekken v15 encoding
    auto mock_gen = [&](const GenerationRequest& req,
                        const TokenEmitFn& emit_token,
                        GenerationStats& st) {
        auto prompt_ids = tok.format_chat_v15(req.messages, req.format_opts);
        st.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
        st.prefill_ms = 5.0;
        st.decode_ms = 20.0;
        st.mtp_proposed = 12;
        st.mtp_accepted = 9; // 75% MTP acceptance

        std::vector<int32_t> out_ids;
        out_ids.push_back(tok.special().think);
        tok.encode_into("Reasoning effort=" + req.format_opts.reasoning_effort, out_ids);
        out_ids.push_back(tok.special().think_end);
        tok.encode_into("Hello from spark.cu!", out_ids);
        if (!req.format_opts.tools_json.empty()) {
            out_ids.push_back(tok.special().tool_calls);
            tok.encode_into("get_weather", out_ids);
            out_ids.push_back(tok.special().args);
            tok.encode_into("{\"city\":\"Lisbon\"}", out_ids);
        }
        out_ids.push_back(tok.special().eos);

        int emitted = 0;
        for (int32_t id : out_ids) {
            ++emitted;
            if (!emit_token(id)) break;
        }
        st.completion_tokens = emitted;
        st.finish_reason = "stop";
    };

    HttpServer srv(cfg, tok, mock_gen);
    int port = srv.start(&err);
    CHECK(port > 0);
    std::printf("[PASS] HttpServer listening on 127.0.0.1:%d\n", port);

    // 1. GET /health
    {
        auto r = raw_http_call(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("status").as_string() == "ok");
        CHECK(j.at("ready").as_bool() == true);
        std::printf("[PASS] GET /health\n");
    }

    // 2. GET /v1/models
    {
        auto r = raw_http_call(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("object").as_string() == "list");
        CHECK(j.at("data").as_array().size() == 1);
        CHECK(j.at("data").as_array()[0].at("id").as_string() == cfg.model_id);
        std::printf("[PASS] GET /v1/models\n");
    }

    // 3. POST /v1/chat/completions (non-streaming + reasoning_effort + tools)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\","
            "\"reasoning_effort\":\"max\",\"temperature\":0.2,\"top_p\":0.9,\"min_p\":0.05,\"max_tokens\":128,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        const auto& msg = c0.at("message");
        CHECK(msg.at("content").as_string() == "Hello from spark.cu!");
        CHECK(msg.at("reasoning_content").as_string() == "Reasoning effort=max");
        CHECK(msg.at("reasoning").as_string() == "Reasoning effort=max");
        CHECK(msg.at("tool_calls").as_array().size() == 1);
        CHECK(msg.at("tool_calls").as_array()[0].at("function").at("name").as_string() == "get_weather");
        CHECK(c0.at("finish_reason").as_string() == "tool_calls");
        CHECK(j.at("usage").at("prompt_tokens").as_int() > 0);
        CHECK(j.at("usage").at("completion_tokens").as_int() > 0);
        std::printf("[PASS] POST /v1/chat/completions (non-streaming, reasoning + tool_calls + usage)\n");
    }

    // 4. POST /v1/chat/completions (streaming SSE)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("text/event-stream") != std::string::npos);
        CHECK(r.find("\"reasoning_content\"") != std::string::npos);
        CHECK(r.find("\"content\"") != std::string::npos);
        CHECK(r.find("\"usage\"") != std::string::npos);
        CHECK(r.find("data: [DONE]\n\n") != std::string::npos);
        std::printf("[PASS] POST /v1/chat/completions (streaming SSE)\n");
    }

    // 5. POST /v1/messages (Anthropic Messages API non-streaming)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":256,"
            "\"system\":\"Be concise.\","
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":20000},"
            "\"tools\":[{\"name\":\"get_weather\",\"description\":\"Get weather\",\"input_schema\":{\"type\":\"object\"}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Lisbon?\"}]}]}";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("type").as_string() == "message");
        CHECK(j.at("stop_reason").as_string() == "tool_use");
        const auto& blks = j.at("content").as_array();
        CHECK(blks.size() == 3);
        CHECK(blks[0].at("type").as_string() == "thinking");
        CHECK(blks[0].at("thinking").as_string() == "Reasoning effort=max");
        CHECK(blks[1].at("type").as_string() == "text");
        CHECK(blks[1].at("text").as_string() == "Hello from spark.cu!");
        CHECK(blks[2].at("type").as_string() == "tool_use");
        CHECK(blks[2].at("name").as_string() == "get_weather");
        CHECK(blks[2].at("input").at("city").as_string() == "Lisbon");
        std::printf("[PASS] POST /v1/messages (Anthropic non-streaming: thinking + text + tool_use)\n");
    }

    // 6. POST /v1/messages (Anthropic Messages API streaming SSE)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":256,\"stream\":true,"
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":512},"
            "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":{\"type\":\"object\"}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Lisbon?\"}]}";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("event: message_start\n") != std::string::npos);
        CHECK(r.find("event: content_block_start\n") != std::string::npos);
        CHECK(r.find("\"thinking_delta\"") != std::string::npos);
        CHECK(r.find("\"text_delta\"") != std::string::npos);
        CHECK(r.find("\"input_json_delta\"") != std::string::npos);
        CHECK(r.find("event: content_block_stop\n") != std::string::npos);
        CHECK(r.find("event: message_delta\n") != std::string::npos);
        CHECK(r.find("event: message_stop\n") != std::string::npos);
        std::printf("[PASS] POST /v1/messages (Anthropic streaming SSE)\n");
    }

    // 7. GET /metrics (Prometheus + JSON)
    {
        auto r_prom = raw_http_call(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("200 OK") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_total 4") != std::string::npos);
        CHECK(r_prom.find("spark_cu_mtp_acceptance_rate 0.75") != std::string::npos);
        CHECK(r_prom.find("vllm:spec_decode_draft_acceptance_rate 0.75") != std::string::npos);
        CHECK(r_prom.find("vllm:num_requests_waiting 0") != std::string::npos);

        auto r_json = raw_http_call(port, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_json.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r_json));
        CHECK(j.at("total_requests").as_int() == 4);
        CHECK(j.at("mtp_acceptance_rate").as_double() > 0.74 && j.at("mtp_acceptance_rate").as_double() < 0.76);
        CHECK(j.at("decode_tok_s").as_double() > 0.0);
        CHECK(j.at("prefill_tok_s").as_double() > 0.0);
        std::printf("[PASS] GET /metrics (Prometheus + JSON sparkDash format)\n");
    }

    // 8. OpenClaw stream_options.include_usage (separate final choices:[] usage chunk right before [DONE])
    {
        // include_usage: true
        const std::string body_inc =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body_inc.size()) + "\r\n\r\n" + body_inc;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        // Extract SSE data lines
        std::string sse = http_body(r);
        std::vector<std::string> frames;
        size_t pos = 0;
        while ((pos = sse.find("data: ", pos)) != std::string::npos) {
            size_t eol = sse.find("\n\n", pos);
            if (eol == std::string::npos) break;
            frames.push_back(sse.substr(pos + 6, eol - (pos + 6)));
            pos = eol + 2;
        }
        CHECK(frames.size() >= 4);
        CHECK(frames.back() == "[DONE]");
        // Frame right before [DONE] MUST have choices: [] and exact usage!
        auto usage_frame = json::parse(frames[frames.size() - 2]);
        CHECK(usage_frame.at("choices").as_array().empty());
        CHECK(usage_frame.at("usage").at("prompt_tokens").as_int() > 0);
        CHECK(usage_frame.at("usage").at("completion_tokens").as_int() > 0);
        CHECK(usage_frame.at("usage").at("total_tokens").as_int() ==
              usage_frame.at("usage").at("prompt_tokens").as_int() +
              usage_frame.at("usage").at("completion_tokens").as_int());

        // include_usage: false -> must NOT emit usage chunk
        const std::string body_no =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"stream_options\":{\"include_usage\":false},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
        std::string req_no = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Type: application/json\r\nContent-Length: " +
                             std::to_string(body_no.size()) + "\r\n\r\n" + body_no;
        auto r_no = raw_http_call(port, req_no);
        CHECK(r_no.find("\"usage\"") == std::string::npos);
        CHECK(r_no.find("data: [DONE]\n\n") != std::string::npos);
        std::printf("[PASS] OpenClaw stream_options.include_usage (choices:[] usage chunk right before [DONE])\n");
    }

    srv.stop();

    // 9. OpenAI/vLLM & Anthropic HTTP 400 Context-Overflow Wording + Reasoning/Budget/Multimodal + Concurrent SSE
    {
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        ccfg.max_model_len = 64;
        ccfg.serialize_generation = false; // non-blocking concurrent handlers!

        GenerationRequest last_captured;
        std::mutex cap_mu;
        std::atomic<int> cur_in_gen{0};
        std::atomic<int> peak_in_gen{0};

        auto inspect_gen = [&](const GenerationRequest& req,
                               const TokenEmitFn& emit_token,
                               GenerationStats& st) {
            int cur = cur_in_gen.fetch_add(1) + 1;
            int prev = peak_in_gen.load();
            while (cur > prev && !peak_in_gen.compare_exchange_weak(prev, cur)) {}

            {
                std::lock_guard<std::mutex> lk(cap_mu);
                last_captured = req;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            auto ids = tok.encode("OK");
            for (int32_t id : ids) {
                ++st.completion_tokens;
                if (!emit_token(id)) break;
            }
            emit_token(tok.special().eos);
            st.finish_reason = "stop";
            cur_in_gen.fetch_sub(1);
        };

        HttpServer srv2(ccfg, tok, inspect_gen);
        int port2 = srv2.start(&err);
        CHECK(port2 > 0);

        // 9a. OpenAI HTTP 400 when prompt + max_tokens > max_model_len (64)
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":60,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world!\"}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("400 Bad Request") != std::string::npos);
            auto j = json::parse(http_body(r));
            std::string emsg = j.at("error").at("message").as_string();
            CHECK(emsg.find("This model's maximum context length is 64 tokens. However, your messages resulted in ") == 0);
            CHECK(emsg.find("+ 60 > 64 exceed context limit). Please reduce the length of the messages or completion.") != std::string::npos);
        }

        // 9b. Anthropic HTTP 400 when prompt >= max_model_len (64)
        {
            std::string long_msg;
            for (int i = 0; i < 40; ++i) long_msg += "overflow token sequence ";
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"" + long_msg + "\"}]}";
            std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("400 Bad Request") != std::string::npos);
            auto j = json::parse(http_body(r));
            CHECK(j.at("type").as_string() == "error");
            std::string emsg = j.at("error").at("message").as_string();
            CHECK(emsg.find("prompt is too long: ") == 0);
            CHECK(emsg.find(" tokens > 64 maximum") != std::string::npos);
            std::printf("[PASS] HTTP 400 context-overflow exact OpenAI/vLLM & Anthropic wording\n");
        }

        // 9c. Reasoning effort & thinking budgets (chat_template_kwargs, sampling_params, output_config)
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"},"
                "\"sampling_params\":{\"thinking_budget\":2500},"
                "\"tool_choice\":\"none\","
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"noop\",\"parameters\":{}}}],"
                "\"messages\":[{\"role\":\"user\",\"content\":["
                "{\"type\":\"text\",\"text\":\"See:\"},"
                "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}"
                "]}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("200 OK") != std::string::npos);
            std::lock_guard<std::mutex> lk(cap_mu);
            CHECK(last_captured.sampling.reasoning_effort == "medium");
            CHECK(last_captured.format_opts.reasoning_effort == "high");
            CHECK(last_captured.sampling.thinking_budget == 2500);
            CHECK(last_captured.format_opts.tools_json.empty()); // tool_choice="none" omitted tools!
            CHECK(last_captured.images.size() == 1);
            CHECK(last_captured.images[0].media_type == "image/png");
            CHECK(last_captured.images[0].data_base64 == "AAAA");
            CHECK(last_captured.image_spans.size() == 1);
        }

        // 9d. Anthropic output_config.effort + image block + thinking.budget_tokens
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3333},"
                "\"output_config\":{\"effort\":\"xhigh\"},"
                "\"messages\":[{\"role\":\"user\",\"content\":["
                "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/jpeg\",\"data\":\"BBBB\"}},"
                "{\"type\":\"text\",\"text\":\"Describe\"}"
                "]}]}";
            std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("200 OK") != std::string::npos);
            std::lock_guard<std::mutex> lk(cap_mu);
            CHECK(last_captured.sampling.reasoning_effort == "xhigh");
            CHECK(last_captured.format_opts.reasoning_effort == "max");
            CHECK(last_captured.sampling.thinking_budget == 3333);
            CHECK(last_captured.images.size() == 1);
            CHECK(last_captured.images[0].media_type == "image/jpeg");
            CHECK(last_captured.images[0].data_base64 == "BBBB");
            std::printf("[PASS] Reasoning effort, thinking_budget, tool_choice=none & multimodal OpenAI/Anthropic images\n");
        }

        // 9e. 4 concurrent non-blocking HTTP SSE clients overlap simultaneously
        {
            peak_in_gen.store(0);
            std::vector<std::thread> clients;
            std::atomic<int> ok_count{0};
            for (int i = 0; i < 4; ++i) {
                clients.emplace_back([&, i]() {
                    const std::string body =
                        "{\"model\":\"m\",\"stream\":true,\"max_tokens\":16,"
                        "\"messages\":[{\"role\":\"user\",\"content\":\"Req " + std::to_string(i) + "\"}]}";
                    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                      "Content-Type: application/json\r\nContent-Length: " +
                                      std::to_string(body.size()) + "\r\n\r\n" + body;
                    auto r = raw_http_call(port2, req);
                    if (r.find("200 OK") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos) {
                        ok_count.fetch_add(1);
                    }
                });
            }
            for (auto& th : clients) th.join();
            CHECK(ok_count.load() == 4);
            CHECK(peak_in_gen.load() >= 2); // proves concurrent non-blocking execution!
            std::printf("[PASS] 4 concurrent non-blocking HTTP SSE clients (peak concurrency=%d)\n",
                        peak_in_gen.load());
        }

        // 9f. POST /tokenize + POST /v1/completions (token-ID SSE, ignore_eos, echo+logprobs prompt NLL)
        {
            srv2.set_prompt_logprobs_fn([](const std::vector<int32_t>& pids, PromptLogprobsResult& out) {
                out.ok = true;
                out.prompt_logprobs.assign(pids.size(), -1.25f);
                if (!out.prompt_logprobs.empty()) {
                    out.prompt_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
                }
                out.first_token = 42;
                out.first_token_logprob = -0.5f;
                out.prefill_ms = 2.0;
                return true;
            });

            // /tokenize with add_special_tokens=false
            const std::string t_body = "{\"model\":\"m\",\"prompt\":\"Hello world\",\"add_special_tokens\":false}";
            std::string t_req = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(t_body.size()) + "\r\n\r\n" + t_body;
            auto tr = raw_http_call(port2, t_req);
            CHECK(tr.find("200 OK") != std::string::npos);
            auto tj = json::parse(http_body(tr));
            CHECK(tj.at("count").as_int() == static_cast<int64_t>(tj.at("tokens").as_array().size()));
            CHECK(tj.at("count").as_int() > 0);
            CHECK(tj.at("tokens").as_array()[0].as_int() != tok.special().bos);

            // /v1/completions with token-ID array + stream + ignore_eos
            const std::string c_body =
                "{\"model\":\"m\",\"prompt\":[42,42,42,42],\"add_special_tokens\":false,"
                "\"max_tokens\":8,\"ignore_eos\":true,\"temperature\":0.0,\"stream\":true,"
                "\"stream_options\":{\"include_usage\":true}}";
            std::string c_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(c_body.size()) + "\r\n\r\n" + c_body;
            auto cr = raw_http_call(port2, c_req);
            CHECK(cr.find("200 OK") != std::string::npos);
            CHECK(cr.find("\"object\":\"text_completion\"") != std::string::npos);
            CHECK(cr.find("\"prompt_tokens\":4") != std::string::npos);
            CHECK(cr.find("data: [DONE]\n\n") != std::string::npos);
            {
                std::lock_guard<std::mutex> lk(cap_mu);
                CHECK(last_captured.prompt_ids.size() == 4);
                CHECK(last_captured.sampling.ignore_eos == true);
                CHECK(last_captured.enable_think_guard == false);
            }

            // /v1/completions with echo=true, logprobs=1 (SparkModelBench fidelity lane)
            const std::string f_body =
                "{\"model\":\"m\",\"prompt\":\"Hello world test\",\"max_tokens\":1,"
                "\"temperature\":0,\"echo\":true,\"logprobs\":1}";
            std::string f_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(f_body.size()) + "\r\n\r\n" + f_body;
            auto fr = raw_http_call(port2, f_req);
            CHECK(fr.find("200 OK") != std::string::npos);
            auto fj = json::parse(http_body(fr));
            const auto& lps = fj.at("choices").as_array()[0].at("logprobs").at("token_logprobs").as_array();
            const int64_t ptoks = fj.at("usage").at("prompt_tokens").as_int();
            CHECK(static_cast<int64_t>(lps.size()) == ptoks + 1);
            CHECK(lps[0].type == json::Type::Null);
            CHECK(lps[1].as_double() < -1.2 && lps[1].as_double() > -1.3);
            std::printf("[PASS] POST /tokenize, POST /v1/completions (token-ID SSE, ignore_eos, echo+logprobs)\n");
        }

        srv2.stop();
    }

    std::printf("ALL HTTP/SSE SERVER TESTS PASSED!\n");
    return 0;
}
