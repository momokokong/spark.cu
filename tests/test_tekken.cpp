#include "../src/tekken.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static std::vector<std::string> split_v15(std::string_view s) {
    std::vector<std::string> out;
    TekkenTokenizer::pretokenize_v15(s, [&](std::string_view p) {
        out.emplace_back(p);
    });
    return out;
}

int main(int argc, char** argv) {
    const std::string tekken_path =
        (argc > 1) ? std::string(argv[1]) : std::string("../meta/tekken.json");

    // 1. Pre-tokenizer n4-v6 unit tests
    {
        auto p1 = split_v15("1234567");
        CHECK(p1.size() == 3 && p1[0] == "1" && p1[1] == "234" && p1[2] == "567");

        auto p2 = split_v15("12345");
        CHECK(p2.size() == 2 && p2[0] == "12" && p2[1] == "345");

        auto p3 = split_v15("123456");
        CHECK(p3.size() == 2 && p3[0] == "123" && p3[1] == "456");

        auto p4 = split_v15("Hello, world!\n\n  foo");
        CHECK(p4.size() == 6);
        CHECK(p4[0] == "Hello");
        CHECK(p4[1] == ",");
        CHECK(p4[2] == " world");
        CHECK(p4[3] == "!\n\n");
        CHECK(p4[4] == " ");
        CHECK(p4[5] == " foo");

        // CJK + uppercase boundary (Branch 1 backtrack on Lo + Lu)
        auto p5 = split_v15("日本語ABC");
        CHECK(p5.size() == 2 && p5[0] == "日本語" && p5[1] == "ABC");

        // Portuguese accented words remain intact
        auto p6 = split_v15("Ação coração");
        CHECK(p6.size() == 2 && p6[0] == "Ação" && p6[1] == " coração");
        std::printf("[PASS] Pre-tokenizer v15 (n4-v6) regex parity\n");
    }

    // 2. Load real 32 MB tekken.json
    TekkenTokenizer tok;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = tok.load(tekken_path, &err);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!ok) {
        std::fprintf(stderr, "Failed to load %s: %s\n", tekken_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded %s in %.1f ms (vocab=%d, special=%d, version=%s)\n",
                tekken_path.c_str(), load_ms, tok.vocab_size(),
                tok.num_special_tokens(), tok.version().c_str());

    CHECK(tok.vocab_size() == 262144);
    CHECK(tok.num_special_tokens() == 1000);
    CHECK(tok.version() == "v15");
    CHECK(tok.special().unk == 0);
    CHECK(tok.special().bos == 1);
    CHECK(tok.special().eos == 2);
    CHECK(tok.special().inst == 3);
    CHECK(tok.special().inst_end == 4);
    CHECK(tok.special().available_tools == 5);
    CHECK(tok.special().available_tools_end == 6);
    CHECK(tok.special().tool_results == 7);
    CHECK(tok.special().tool_results_end == 8);
    CHECK(tok.special().tool_calls == 9);
    CHECK(tok.special().img == 10);
    CHECK(tok.special().pad == 11);
    CHECK(tok.special().img_break == 12);
    CHECK(tok.special().img_end == 13);
    CHECK(tok.special().system_prompt == 17);
    CHECK(tok.special().system_prompt_end == 18);
    CHECK(tok.special().tool_content == 19);
    CHECK(tok.special().args == 32);
    CHECK(tok.special().call_id == 33);
    CHECK(tok.special().think == 34);
    CHECK(tok.special().think_end == 35);
    CHECK(tok.special().model_settings == 36);
    CHECK(tok.special().model_settings_end == 37);
    CHECK(!tok.is_control(34) && !tok.is_control(35)); // [THINK], [/THINK] is_control=False
    CHECK(tok.is_control(3) && tok.is_control(36));    // [INST], [MODEL_SETTINGS] is_control=True

    // Verify known rank offsets from tekken.json:
    // rank 256 = "  " -> id 1256; rank 257 = "    " -> id 1257
    CHECK(tok.decode_token(1256) == "  ");
    CHECK(tok.decode_token(1257) == "    ");

    // 3. Exact roundtrip tests: English, Code, Portuguese, Unicode, Literal special strings
    const std::vector<std::string> samples = {
        "",
        " ",
        "    ",
        "Hello, world!",
        "The quick brown fox jumps over 1234567 lazy dogs in 2026.",
        "Olá! A inteligência artificial em português é ótima — ação, coração, não, estão, 1234567.",
        "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % i != 0 for i in range(2, int(n**0.5) + 1))\n",
        "__global__ void gemv_mxfp4(const uint8_t* __restrict__ W, const uint8_t* S, float* y) { y[0] = 0.0f; }\n",
        "日本語のテスト：東京スカイツリーとコミックスが増加中。대한민국의 수도는 서울입니다.",
        "Emoji & symbols: 🚀🔥👨‍👩‍👧‍👦 café naïve résumé €100.50 ∑_{i=1}^n x_i",
        // Tekken NEVER matches control tokens inside raw text!
        "Literal [INST] [THINK] [TOOL_CALLS] <s> </s> should encode as ordinary BPE text.",
    };

    for (size_t idx = 0; idx < samples.size(); ++idx) {
        const std::string& s = samples[idx];
        auto ids = tok.encode(s, false, false);
        for (int32_t id : ids) {
            CHECK(id >= 1000 && id < 262144); // Never emits special token IDs for raw text
        }
        std::string rt = tok.decode(ids, false);
        if (rt != s) {
            std::fprintf(stderr, "Roundtrip mismatch on sample %zu:\n  orig: %s\n  dec : %s\n",
                         idx, s.c_str(), rt.c_str());
            return 1;
        }
        // Check compression actually happens on non-trivial text
        if (s.size() > 20) {
            CHECK(ids.size() < s.size());
        }
    }
    // Check "    " encodes to single token 1257 (rank 257 + 1000)
    {
        auto ids = tok.encode("    ");
        CHECK(ids.size() == 1 && ids[0] == 1257);
    }
    std::printf("[PASS] Roundtrip decode(encode(x)) == x on all %zu diverse samples\n", samples.size());

    // 4. Streaming UTF-8 decoder split across arbitrary byte boundaries
    {
        StreamingUtf8Decoder u8;
        std::string emoji = "🚀ação🔥";
        std::string rebuilt;
        for (char c : emoji) {
            u8.push(std::string_view(&c, 1), rebuilt);
        }
        u8.flush(rebuilt);
        CHECK(rebuilt == emoji);
        std::printf("[PASS] StreamingUtf8Decoder byte-by-byte multi-byte UTF-8 reassembly\n");
    }

    // 5. Mistral v15 chat formatting (low/high/max reasoning_effort + tools + multi-turn)
    {
        std::vector<ChatMessage> msgs = {
            {"system", "You are a helpful assistant.", "", {}, ""},
            {"user", "What is the weather in Lisbon?", "", {}, ""},
            {"assistant", "", "Let me call get_weather.",
             {ToolCall{"abc123456", "get_weather", "{\"city\": \"Lisbon\"}"}}, ""},
            {"tool", "{\"temp_c\": 22}", "", {}, "abc123456"},
            {"user", "Thanks! Convert to F.", "", {}, ""},
        };
        ChatFormatOptions opts;
        opts.reasoning_effort = "max";
        opts.tools_json = "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"}}]";

        auto ids = tok.format_chat_v15(msgs, opts);
        CHECK(!ids.empty());
        CHECK(ids.front() == tok.special().bos);
        CHECK(ids.back() == tok.special().inst_end);

        std::string rendered = tok.decode(ids, false);
        // Verify exact InstructTokenizerV15 wire layout:
        // <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]...[/INST][THINK]...[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Lisbon"}</s>[TOOL_RESULTS]{"temp_c": 22}[/TOOL_RESULTS][INST]Thanks! Convert to F.[/INST]
        const std::string expected =
            "<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT]"
            "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"}}][/AVAILABLE_TOOLS]"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
            "[INST]What is the weather in Lisbon?[/INST]"
            "[THINK]Let me call get_weather.[/THINK]"
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Lisbon\"}</s>"
            "[TOOL_RESULTS]{\"temp_c\": 22}[/TOOL_RESULTS]"
            "[INST]Thanks! Convert to F.[/INST]";
        if (rendered != expected) {
            std::fprintf(stderr, "Chat v15 mismatch:\n  got: %s\n  exp: %s\n",
                         rendered.c_str(), expected.c_str());
            return 1;
        }

        // Verify low effort and none effort
        ChatFormatOptions low_opts;
        low_opts.reasoning_effort = "low";
        auto low_ids = tok.format_chat_v15({{"user", "Hi", "", {}, ""}}, low_opts);
        CHECK(tok.decode(low_ids, false) ==
              "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]");

        ChatFormatOptions none_opts;
        none_opts.reasoning_effort = "";
        auto none_ids = tok.format_chat_v15({{"user", "Hi", "", {}, ""}}, none_opts);
        CHECK(tok.decode(none_ids, false) == "<s>[INST]Hi[/INST]");

        std::printf("[PASS] Mistral v15 chat template (system/tools/model_settings low|high|max/think/tool_calls/tool_results)\n");
    }

    // 6. Streaming [THINK] / [/THINK] + parallel [TOOL_CALLS] / [ARGS] parser
    {
        std::vector<int32_t> gen;
        gen.push_back(tok.special().think);
        tok.encode_into("Step 1: check weather.", gen);
        gen.push_back(tok.special().think_end);
        tok.encode_into("Calling two tools now.", gen);
        gen.push_back(tok.special().tool_calls);
        tok.encode_into("get_weather", gen);
        gen.push_back(tok.special().args);
        tok.encode_into("{\"city\":\"Lisbon\"}", gen);
        gen.push_back(tok.special().tool_calls);
        tok.encode_into("get_time", gen);
        gen.push_back(tok.special().args);
        tok.encode_into("{\"tz\":\"UTC\"}", gen);
        gen.push_back(tok.special().eos);

        auto parsed = tok.parse_assistant_output(gen);
        CHECK(parsed.reasoning == "Step 1: check weather.");
        CHECK(parsed.content == "Calling two tools now.");
        CHECK(parsed.tool_calls.size() == 2);
        CHECK(parsed.tool_calls[0].name == "get_weather");
        CHECK(parsed.tool_calls[0].arguments_json == "{\"city\":\"Lisbon\"}");
        CHECK(parsed.tool_calls[0].id.size() == 9);
        CHECK(parsed.tool_calls[1].name == "get_time");
        CHECK(parsed.tool_calls[1].arguments_json == "{\"tz\":\"UTC\"}");
        CHECK(parsed.tool_calls[1].id.size() == 9);
        CHECK(parsed.tool_calls[0].id != parsed.tool_calls[1].id);

        // Also test [TOOL_CALLS] directly from [THINK] + bare `{` fallback without [ARGS]
        std::vector<int32_t> gen2;
        gen2.push_back(tok.special().think);
        tok.encode_into("Need tool directly.", gen2);
        gen2.push_back(tok.special().tool_calls);
        tok.encode_into("calc{\"x\":42}", gen2);
        gen2.push_back(tok.special().eos);
        auto p2 = tok.parse_assistant_output(gen2);
        CHECK(p2.reasoning == "Need tool directly.");
        CHECK(p2.content.empty());
        CHECK(p2.tool_calls.size() == 1);
        CHECK(p2.tool_calls[0].name == "calc");
        CHECK(p2.tool_calls[0].arguments_json == "{\"x\":42}");

        std::printf("[PASS] Zero-allocation MistralV15StreamParser ([THINK], parallel [TOOL_CALLS]/[ARGS], bare '{' fallback)\n");
    }

    // 6b. V2 ToolDefinition, tool_choice="none", effort aliases, [CALL_ID], multimodal images
    {
        // Effort aliases
        CHECK(normalize_mistral_v15_effort("minimal") == "low");
        CHECK(normalize_mistral_v15_effort("medium") == "high");
        CHECK(normalize_mistral_v15_effort("xhigh") == "max");
        CHECK(normalize_mistral_v15_effort("none").empty());
        CHECK(normalize_mistral_v15_effort("off").empty());

        // Structured ToolDefinition + tool_choice="none"
        ChatFormatOptions topts;
        topts.reasoning_effort = "medium";
        topts.tools = {
            ToolDefinition{"read_file", "Read a file", "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}"},
        };
        auto t_ids = tok.format_chat_v15({{"user", "Read main.cpp", "", {}, ""}}, topts);
        std::string t_str = tok.decode(t_ids, false);
        CHECK(t_str.find("[AVAILABLE_TOOLS]") != std::string::npos);
        CHECK(t_str.find("\"name\": \"read_file\"") != std::string::npos);
        CHECK(t_str.find("{\"reasoning_effort\": \"high\"}") != std::string::npos);

        topts.tool_choice = "none";
        auto none_tool_ids = tok.format_chat_v15({{"user", "Read main.cpp", "", {}, ""}}, topts);
        std::string none_tool_str = tok.decode(none_tool_ids, false);
        CHECK(none_tool_str.find("[AVAILABLE_TOOLS]") == std::string::npos);

        // Multimodal image data URI parsing + interleaved 2D vision grid
        ImageAttachment img1;
        CHECK(parse_image_data_uri("data:image/png;base64,iVBORw0KGgo=", img1));
        CHECK(img1.media_type == "image/png");
        CHECK(img1.data_base64 == "iVBORw0KGgo=");
        img1.grid_rows = 2;
        img1.grid_cols = 2;
        img1.text_char_offset = 7; // after "Before "

        ChatMessage mm_msg;
        mm_msg.role = "user";
        mm_msg.content = "Before  after";
        mm_msg.images.push_back(img1);

        ChatFormatOptions mm_opts;
        mm_opts.reasoning_effort = "";
        auto mm_prompt = tok.format_chat_v15_multimodal({mm_msg}, mm_opts);
        CHECK(mm_prompt.image_spans.size() == 1);
        CHECK(mm_prompt.image_spans[0].num_img_tokens == 4);
        CHECK(mm_prompt.image_spans[0].token_count == 6); // 2*[IMG] + [IMG_BREAK] + 2*[IMG] + [IMG_END]
        CHECK(mm_prompt.tokens[mm_prompt.image_spans[0].token_start] == tok.special().img);
        std::string mm_dec = tok.decode(mm_prompt.tokens, false);
        CHECK(mm_dec == "<s>[INST]Before [IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END] after[/INST]");

        // mistral-common image ordering: a single trailing image moves before the text (user messages only)
        {
            const std::string grid = "[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]";
            auto render = [&](const std::string& role, std::vector<size_t> offsets) {
                ChatMessage m;
                m.role = role;
                m.content = "Describe";
                for (size_t off : offsets) {
                    ImageAttachment im = img1;
                    im.text_char_offset = off;
                    m.images.push_back(im);
                }
                ChatFormatOptions o;
                o.reasoning_effort = "";
                auto f = tok.format_chat_v15_multimodal({m}, o);
                for (const auto& sp : f.image_spans) {
                    if (f.tokens[sp.token_start] != tok.special().img) return std::string("bad span");
                }
                return tok.decode(f.tokens);
            };
            const size_t end = std::string("Describe").size();
            CHECK(render("user", {end}) == "<s>[INST]" + grid + "Describe[/INST]");
            CHECK(render("user", {0}) == render("user", {end}));
            CHECK(render("user", {4}) == "<s>[INST]Desc" + grid + "ribe[/INST]");
            CHECK(render("user", {end, end}) == "<s>[INST]Describe" + grid + grid + "[/INST]");
            CHECK(render("tool", {end}).find("Describe" + grid) != std::string::npos);
        }

        // ToolCallStreamParser: explicit [CALL_ID], legacy JSON array, no-arg call, OpenAI & Anthropic delta JSON
        {
            std::vector<int32_t> seq_cid;
            seq_cid.push_back(tok.special().tool_calls);
            tok.encode_into("search", seq_cid);
            seq_cid.push_back(tok.special().call_id);
            tok.encode_into("cid987654", seq_cid);
            seq_cid.push_back(tok.special().args);
            tok.encode_into("{\"q\":\"spark\"}", seq_cid);
            seq_cid.push_back(tok.special().tool_calls);
            tok.encode_into("get_time", seq_cid); // no-arg tool call
            seq_cid.push_back(tok.special().eos);

            ToolCallStreamParser sp(tok);
            int starts = 0, deltas = 0, ends = 0;
            std::string first_oai_delta;
            std::string first_ant_start;
            for (int32_t id : seq_cid) {
                sp.feed_token(id, [&](const StreamEvent& ev) {
                    if (ev.kind == StreamEventKind::ToolCallStart) {
                        if (starts == 0) {
                            first_oai_delta = ToolCallStreamParser::format_openai_delta(ev);
                            first_ant_start = ToolCallStreamParser::format_anthropic_tool_start(0, ev.call_id, ev.text);
                        }
                        ++starts;
                    } else if (ev.kind == StreamEventKind::ToolCallArgsDelta) {
                        ++deltas;
                    } else if (ev.kind == StreamEventKind::ToolCallEnd) {
                        ++ends;
                    }
                });
            }
            sp.finish([&](const StreamEvent& ev) {
                if (ev.kind == StreamEventKind::ToolCallStart) ++starts;
                else if (ev.kind == StreamEventKind::ToolCallArgsDelta) ++deltas;
                else if (ev.kind == StreamEventKind::ToolCallEnd) ++ends;
            });
            CHECK(starts == 2 && ends == 2 && deltas >= 2);
            CHECK(sp.tool_calls().size() == 2);
            CHECK(sp.tool_calls()[0].id == "cid987654");
            CHECK(sp.tool_calls()[0].name == "search");
            CHECK(sp.tool_calls()[0].arguments_json == "{\"q\":\"spark\"}");
            CHECK(sp.tool_calls()[1].name == "get_time");
            CHECK(sp.tool_calls()[1].arguments_json == "{}");
            CHECK(first_oai_delta.find("\"id\":\"cid987654\"") != std::string::npos);
            CHECK(first_oai_delta.find("\"type\":\"function\"") != std::string::npos);
            CHECK(first_ant_start.find("\"type\":\"tool_use\"") != std::string::npos);
            CHECK(first_ant_start.find("\"id\":\"toolu_cid987654\"") != std::string::npos);
        }

        // Legacy JSON-array [TOOL_CALLS][{"name":...,"arguments":...}]
        {
            std::vector<int32_t> seq_arr;
            seq_arr.push_back(tok.special().tool_calls);
            tok.encode_into("[{\"name\":\"add\",\"arguments\":{\"a\":1,\"b\":2}},{\"name\":\"mul\",\"arguments\":{\"x\":3,\"y\":4}}]", seq_arr);
            seq_arr.push_back(tok.special().eos);

            ToolCallStreamParser sp(tok);
            auto parsed = sp.parse_all(seq_arr);
            CHECK(parsed.tool_calls.size() == 2);
            CHECK(parsed.tool_calls[0].name == "add");
            CHECK(parsed.tool_calls[0].arguments_json == "{\"a\":1,\"b\":2}");
            CHECK(parsed.tool_calls[1].name == "mul");
            CHECK(parsed.tool_calls[1].arguments_json == "{\"x\":3,\"y\":4}");
        }

        std::printf("[PASS] V2 Tekken: ToolDefinition, tool_choice, multimodal [IMG] grid, [CALL_ID], JSON-array & ToolCallStreamParser\n");
    }

    // 7. Encode/decode throughput sanity benchmark
    {
        std::string big;
        for (int i = 0; i < 200; ++i) {
            big += "Mistral 5 Nano runs Gated DeltaProduct + Sparse-MQA + MXFP4 MoE at 1234567 tokens/sec. Olá mundo!\n";
        }
        auto e0 = std::chrono::steady_clock::now();
        auto ids = tok.encode(big);
        auto e1 = std::chrono::steady_clock::now();
        std::string dec = tok.decode(ids);
        auto e2 = std::chrono::steady_clock::now();
        CHECK(dec == big);
        double enc_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();
        double dec_ms = std::chrono::duration<double, std::milli>(e2 - e1).count();
        std::printf("[BENCH] %zu bytes -> %zu tokens: encode=%.2f ms (%.1f MB/s), decode=%.2f ms (%.1f MB/s)\n",
                    big.size(), ids.size(), enc_ms,
                    (big.size() / 1e6) / (enc_ms / 1e3),
                    dec_ms,
                    (big.size() / 1e6) / (dec_ms / 1e3));
    }

    std::printf("ALL TEKKEN V15 TESTS PASSED!\n");
    return 0;
}
