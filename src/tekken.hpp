#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace chonk {

struct SpecialTokenIds {
    int32_t unk                 = 0;
    int32_t bos                 = 1;   // <s>
    int32_t eos                 = 2;   // </s>
    int32_t inst                = 3;   // [INST]
    int32_t inst_end            = 4;   // [/INST]
    int32_t available_tools     = 5;   // [AVAILABLE_TOOLS]
    int32_t available_tools_end = 6;   // [/AVAILABLE_TOOLS]
    int32_t tool_results        = 7;   // [TOOL_RESULTS]
    int32_t tool_results_end    = 8;   // [/TOOL_RESULTS]
    int32_t tool_calls          = 9;   // [TOOL_CALLS]
    int32_t img                 = 10;  // [IMG]
    int32_t pad                 = 11;  // <pad>
    int32_t img_break           = 12;  // [IMG_BREAK]
    int32_t img_end             = 13;  // [IMG_END]
    int32_t prefix              = 14;  // [PREFIX]
    int32_t middle              = 15;  // [MIDDLE]
    int32_t suffix              = 16;  // [SUFFIX]
    int32_t system_prompt       = 17;  // [SYSTEM_PROMPT]
    int32_t system_prompt_end   = 18;  // [/SYSTEM_PROMPT]
    int32_t tool_content        = 19;  // [TOOL_CONTENT]
    int32_t audio               = 24;  // [AUDIO]
    int32_t begin_audio         = 25;  // [BEGIN_AUDIO]
    int32_t args                = 32;  // [ARGS]
    int32_t call_id             = 33;  // [CALL_ID]
    int32_t think               = 34;  // [THINK]
    int32_t think_end           = 35;  // [/THINK]
    int32_t model_settings      = 36;  // [MODEL_SETTINGS]
    int32_t model_settings_end  = 37;  // [/MODEL_SETTINGS]
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json = "{}"; // JSON schema object
};

struct ImageAttachment {
    std::string media_type;              // e.g. "image/png", "image/jpeg", "image/webp"
    std::string data_base64;             // raw base64 payload (data URI prefix stripped)
    std::string url;                     // original URL or data URI
    int32_t placeholder_tokens = 1;      // number of [IMG] tokens when grid_cols == 0
    int32_t grid_rows = 1;               // 2D vision patch grid rows (>1 emits [IMG_BREAK] between rows)
    int32_t grid_cols = 0;               // 2D vision patch grid cols (>0 overrides placeholder_tokens)
    size_t text_char_offset = std::string::npos; // insertion offset in ChatMessage::content (npos => prepend)
};

// Parse `data:<media_type>;base64,<payload>` into an ImageAttachment.
// Returns true if `uri` was a valid base64 data URI; otherwise stores `uri` in `out.url` and returns false.
bool parse_image_data_uri(std::string_view uri, ImageAttachment& out);

// Serialize OpenAI/Mistral function tool definitions into canonical Mistral v15 JSON array.
std::string serialize_tools_json(const std::vector<ToolDefinition>& tools);

// Normalize client reasoning effort ("minimal","low","medium","high","xhigh","max","none","off")
// onto Mistral v15 [MODEL_SETTINGS] levels ("low", "high", "max", or "" for disabled).
std::string normalize_mistral_v15_effort(std::string_view effort);

struct ToolCall {
    std::string id;              // 9-char alphanumeric Mistral ID
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // optional thinking trace on assistant messages
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;       // tool call ID for role == "tool"
    std::string name = {};          // optional tool/function name for role == "tool"
    std::vector<ImageAttachment> images = {}; // multimodal image attachments
};

struct ChatFormatOptions {
    // Mistral v15 `model_settings`: "low", "high", "max", or "" / "none" (omit).
    // Also accepts OpenAI/Anthropic effort aliases ("minimal"->"low", "medium"->"high", "xhigh"->"max").
    std::string reasoning_effort = "high";
    // Pre-serialized JSON array of OpenAI/Mistral tool objects (empty = none).
    std::string tools_json;
    // Structured tool definitions (serialized automatically when `tools_json` is empty).
    std::vector<ToolDefinition> tools = {};
    // Tool choice: "auto" (default), "none" (omit tools), "required"/"any", or specific function name.
    std::string tool_choice = "auto";
    // Pre-serialized JSON schema object for structured outputs (empty = none).
    std::string json_schema_json = {};
    bool add_bos = true;
    // If true and final message is assistant, do not append </s> (prefix continuation).
    bool continue_final_message = false;
    // Optional: include [CALL_ID] token in tool calls/results (false = standard Tekken v15 wire format).
    bool include_call_id = false;
};

struct FormattedImageSpan {
    size_t token_start = 0;    // index of first [IMG] token in `FormattedChatPrompt::tokens`
    size_t token_count = 0;    // total tokens emitted for this image (including [IMG_BREAK]/[IMG_END])
    size_t num_img_tokens = 0; // exact count of [IMG] placeholder tokens for Vision embedding injection
    size_t message_index = 0;
    size_t image_index = 0;
};

struct FormattedChatPrompt {
    std::vector<int32_t> tokens;
    std::vector<FormattedImageSpan> image_spans;
};

// Buffers incomplete trailing UTF-8 byte sequences across consecutive BPE tokens.
class StreamingUtf8Decoder {
public:
    StreamingUtf8Decoder() = default;

    void reset() { pending_len_ = 0; }

    // Appends `raw_bytes` and writes all complete UTF-8 bytes into `out`.
    // Zero heap allocations when `out` has sufficient capacity.
    void push(std::string_view raw_bytes, std::string& out);

    // Flushes any dangling incomplete bytes at EOF (replaces with U+FFFD).
    void flush(std::string& out);

private:
    char pending_[4] = {};
    uint8_t pending_len_ = 0;
};

enum class StreamEventKind : uint8_t {
    Content,
    Reasoning,
    ToolCallStart,     // text = function name, call_id = 9-char id, call_index = 0..N-1
    ToolCallArgsDelta, // text = JSON argument delta, call_index = current
    ToolCallEnd,       // call_index = finished call
};

struct StreamEvent {
    StreamEventKind kind = StreamEventKind::Content;
    std::string_view text;
    std::string_view call_id;
    int32_t call_index = -1;
};

struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Zero-allocation streaming state machine for Mistral v15 [THINK]/[/THINK]
// and [TOOL_CALLS]/[CALL_ID]/[ARGS] (matching vllm/parser/mistral.py + legacy JSON array fallback).
class MistralV15StreamParser {
public:
    using EventCallback = std::function<void(const StreamEvent&)>;

    explicit MistralV15StreamParser(const SpecialTokenIds& ids, uint64_t id_seed = 0x5EED15ULL);

    void reset(uint64_t id_seed = 0x5EED15ULL);

    // Process one generated token ID + its decoded UTF-8 piece (empty for control tokens).
    // Fires zero or more events synchronously; `event.text` views internal scratch buffers.
    void on_token(int32_t token_id, std::string_view utf8_piece, const EventCallback& cb);

    // Flush end-of-stream (closes any active tool call or legacy JSON array tool call).
    void finish(const EventCallback& cb);

    bool in_reasoning() const { return state_ == State::Reasoning; }
    bool in_tool_call() const {
        return state_ == State::ToolName || state_ == State::ToolCallId ||
               state_ == State::ToolArgs || state_ == State::ToolJsonArray;
    }
    int32_t tool_call_count() const { return call_index_ + 1; }

private:
    enum class State : uint8_t {
        Content,
        Reasoning,
        ToolName,
        ToolCallId,
        ToolArgs,
        ToolJsonArray,
    };

    void generate_call_id();
    void flush_pending_tool(const EventCallback& cb);
    void flush_json_array_tools(const EventCallback& cb);

    SpecialTokenIds ids_;
    State state_ = State::Content;
    int32_t call_index_ = -1;
    uint64_t rng_state_ = 0x5EED15ULL;
    char call_id_buf_[10] = {};
    std::string custom_call_id_;
    std::string tool_name_buf_;
    std::string json_array_buf_;
};

class TekkenTokenizer;

// High-level streaming & non-streaming [TOOL_CALLS] / [THINK] parser that wraps
// StreamingUtf8Decoder + MistralV15StreamParser and formats OpenAI / Anthropic SSE deltas.
class ToolCallStreamParser {
public:
    using EventCallback = MistralV15StreamParser::EventCallback;

    explicit ToolCallStreamParser(const TekkenTokenizer& tokenizer, uint64_t id_seed = 0x5EED15ULL);

    void reset(uint64_t id_seed = 0x5EED15ULL);

    // Feed a single raw token ID. Automatically handles UTF-8 multi-byte reassembly and
    // invokes `cb` synchronously with Content / Reasoning / ToolCallStart / ToolCallArgsDelta / ToolCallEnd.
    void feed_token(int32_t token_id, const EventCallback& cb);

    // Flush dangling UTF-8 bytes and finalize any active tool call.
    void finish(const EventCallback& cb);

    // Non-streaming convenience parser over a full token ID vector.
    ParsedAssistantOutput parse_all(const std::vector<int32_t>& ids);

    bool in_reasoning() const { return parser_.in_reasoning(); }
    bool in_tool_call() const { return parser_.in_tool_call(); }
    bool has_tool_calls() const { return !tool_calls_.empty(); }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }

    // Format an OpenAI SSE `delta` JSON object for a StreamEvent (returns empty string for ToolCallEnd).
    // Example ToolCallStart:
    //   {"tool_calls":[{"index":0,"id":"...","type":"function","function":{"name":"...","arguments":""}}]}
    // Example ToolCallArgsDelta:
    //   {"tool_calls":[{"index":0,"function":{"arguments":"..."}}]}
    static std::string format_openai_delta(const StreamEvent& ev);

    // Format Anthropic SSE `content_block_start` JSON payload for a `tool_use` block.
    static std::string format_anthropic_tool_start(int32_t block_index,
                                                   std::string_view call_id,
                                                   std::string_view func_name);

    // Format Anthropic SSE `content_block_delta` JSON payload for an `input_json_delta`.
    static std::string format_anthropic_tool_args_delta(int32_t block_index,
                                                        std::string_view partial_json);

private:
    const TekkenTokenizer& tokenizer_;
    MistralV15StreamParser parser_;
    StreamingUtf8Decoder utf8_;
    std::string piece_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
};

// Native C++17 Mistral Tekken v15 BPE tokenizer (262,144 vocab = 1,000 special + 261,144 BPE).
class TekkenTokenizer {
public:
    TekkenTokenizer() = default;

    // Load `tekken.json` (fast streaming scanner, ~40 ms on 32 MB file).
    bool load(const std::string& path, std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    int32_t vocab_size() const { return vocab_size_; }
    int32_t num_special_tokens() const { return num_special_tokens_; }
    const std::string& version() const { return version_; }
    const SpecialTokenIds& special() const { return special_; }

    bool is_special(int32_t id) const {
        return id >= 0 && id < num_special_tokens_;
    }
    bool is_control(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < special_is_control_.size()
               && special_is_control_[static_cast<size_t>(id)] != 0;
    }

    // Returns -1 if not found.
    int32_t special_token_id(std::string_view name) const;

    // Exact Tekken v15 BPE encoding (never splits control tokens inside raw text).
    // Uses thread-safe per-thread L2 memoization + parallel multi-threaded chunk
    // encoding when text.size() > 8192 bytes (100% bit-exact with single-thread!).
    std::vector<int32_t> encode(std::string_view text,
                                bool add_bos = false,
                                bool add_eos = false) const;
    void encode_into(std::string_view text, std::vector<int32_t>& out) const;

    // Single-threaded uncached reference encode (useful for exact parity verification).
    std::vector<int32_t> encode_single_thread(std::string_view text,
                                              bool add_bos = false,
                                              bool add_eos = false) const;

    // Exact raw-bytes view for a single token ID (empty if out of range or skipped).
    std::string_view token_bytes(int32_t id, bool skip_special_tokens = false) const;

    std::string decode_token(int32_t id, bool skip_special_tokens = false) const {
        return std::string(token_bytes(id, skip_special_tokens));
    }
    std::string decode(const int32_t* ids, size_t n, bool skip_special_tokens = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const {
        return decode(ids.data(), ids.size(), skip_special_tokens);
    }

    // Exact Mistral InstructTokenizerV15 chat formatter (text + tools + images).
    std::vector<int32_t> format_chat_v15(const std::vector<ChatMessage>& messages,
                                         const ChatFormatOptions& opts = {}) const;

    // Multimodal formatter returning token IDs + exact [IMG] span offsets for Vision embedding injection.
    FormattedChatPrompt format_chat_v15_multimodal(const std::vector<ChatMessage>& messages,
                                                   const ChatFormatOptions& opts = {}) const;

    // Convenience non-streaming assistant output parser ([THINK] + [TOOL_CALLS]).
    ParsedAssistantOutput parse_assistant_output(const std::vector<int32_t>& ids) const;

    // Exposed for unit tests: run Tekken v15 n4-v6 Unicode pre-tokenizer regex.
    static void pretokenize_v15(std::string_view text,
                                const std::function<void(std::string_view)>& emit);

private:
    struct ByteSpan {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    struct OpenHashEntry {
        uint64_t hash = 0;
        uint32_t offset = 0;
        uint32_t length = 0;
        int32_t  rank = -1; // -1 = empty slot
    };

    static uint64_t hash_bytes(const char* p, size_t len) noexcept;
    int32_t lookup_rank(const char* p, size_t len) const noexcept;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void bpe_encode_piece_cached(std::string_view piece, std::vector<int32_t>& out) const;
    void encode_into_impl(std::string_view text,
                          bool allow_parallel,
                          bool use_cache,
                          std::vector<int32_t>& out) const;
    void build_hash_table();

    bool loaded_ = false;
    uint64_t cache_gen_id_ = 0;
    int32_t vocab_size_ = 262144;
    int32_t num_special_tokens_ = 1000;
    std::string version_;
    SpecialTokenIds special_;

    // Contiguous arena of decoded bytes for all 262,144 tokens (special + BPE).
    std::string byte_arena_;
    std::vector<ByteSpan> id_to_span_;       // size = vocab_size_
    std::vector<uint8_t> special_is_control_; // size = num_special_tokens_
    std::unordered_map<std::string, int32_t> special_str_to_id_;

    // Open-addressing hash table mapping BPE token bytes -> rank [0..261143].
    std::vector<OpenHashEntry> bpe_table_;
    size_t bpe_mask_ = 0;
};

} // namespace chonk
