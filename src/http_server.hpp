#pragma once

#include "tekken.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace chonk {

struct SamplingParams {
    float temperature = 0.7f;
    float top_p       = 0.95f;
    float min_p       = 0.0f;
    int32_t top_k     = 0;
    int32_t max_tokens = 4096;
    int64_t seed      = -1;
    bool ignore_eos   = false;
    std::vector<std::string> stop;
    // V2 Think-Guard controls:
    //   thinking_budget == -1 => derive from reasoning_effort (or default)
    //   thinking_budget ==  0 => disable thinking
    //   thinking_budget >   0 => explicit thinking token budget
    int32_t thinking_budget = -1;
    // Raw client reasoning effort ("minimal", "low", "medium", "high", "xhigh", "max", "none", "").
    std::string reasoning_effort;
};

struct GenerationRequest {
    std::string request_id;
    std::string model;
    std::vector<ChatMessage> messages;
    ChatFormatOptions format_opts;
    SamplingParams sampling;
    bool stream = false;
    bool include_usage = true;
    bool enable_think_guard = true;
    // Pre-tokenized prompt (populated by HttpServer before context-length check & dispatch).
    std::vector<int32_t> prompt_ids;
    std::vector<FormattedImageSpan> image_spans;
    std::vector<ImageAttachment> images;
};

struct GenerationStats {
    int32_t prompt_tokens        = 0;
    int32_t completion_tokens    = 0;
    int32_t mtp_proposed         = 0;
    int32_t mtp_accepted         = 0;
    double prefill_ms            = 0.0;
    double decode_ms             = 0.0;
    std::string finish_reason    = "stop"; // "stop", "length", "tool_calls", "error"
    std::string error;                     // non-empty => generation failed before/while producing tokens
    int32_t cached_prefix_tokens = 0;
    bool think_guard_closed      = false;
    bool rep_guard_stopped       = false;
};

// Callback invoked by engine for each generated token ID.
// Return false to signal early stop (e.g., client disconnected or stop sequence hit).
using TokenEmitFn = std::function<bool(int32_t token_id)>;

// Inference engine generation callback.
using GenerateFn = std::function<void(const GenerationRequest& req,
                                      const TokenEmitFn& emit_token,
                                      GenerationStats& stats)>;

// Teacher-forced prompt logprob result for `/v1/completions` (`echo=true, logprobs=1` / `prompt_logprobs`).
struct PromptLogprobsResult {
    bool ok = false;
    std::string error;
    // Length == prompt_ids.size(); index 0 is NaN (no conditioning token), index i is log P(tok[i] | tok[0..i-1]).
    std::vector<float> prompt_logprobs;
    int32_t first_token = -1;
    float first_token_logprob = 0.0f;
    double prefill_ms = 0.0;
};

using PromptLogprobsFn = std::function<bool(const std::vector<int32_t>& prompt_ids,
                                            PromptLogprobsResult& out)>;

// Abstract scheduler interface implemented by ContinuousBatchScheduler (scheduler.hpp).
// Allows HttpServer to dispatch concurrently without a hard link dependency on scheduler.cpp.
class IRequestScheduler {
public:
    virtual ~IRequestScheduler() = default;
    virtual void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out) = 0;
    virtual uint64_t waiting_count() const = 0;
    virtual bool compute_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                         PromptLogprobsResult& out) {
        (void)prompt_ids;
        out.ok = false;
        out.error = "Prompt logprobs not supported by this backend";
        return false;
    }
};

struct HttpServerConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    int32_t max_model_len = 1048576;
    // Serialize calls into GenerateFn with a mutex (safe for single-stream GPU engine).
    // Ignored (non-blocking concurrent) when a ContinuousBatchScheduler is attached.
    bool serialize_generation = true;
    // Max incoming HTTP request body size (default 32 MiB to accommodate 1M token-ID completion prompts).
    size_t max_body_bytes = 32u * 1024u * 1024u;
};

struct KvPoolMetrics {
    int64_t kv_pool_used_tokens = 0;
    int64_t kv_pool_total_tokens = 0;
    int64_t prefix_cache_entries = 0;
};

using KvMetricsFn = std::function<KvPoolMetrics()>;

struct MetricsSnapshot {
    uint64_t active_requests = 0;
    uint64_t waiting_requests = 0;
    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_prefix_tokens = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t total_mtp_proposed = 0;
    uint64_t total_mtp_accepted = 0;
    double last_decode_tok_s = 0.0;
    double last_prefill_tok_s = 0.0;
    double avg_decode_tok_s = 0.0;
    double avg_prefill_tok_s = 0.0;
    double mtp_acceptance_rate = 0.0;
    double uptime_seconds = 0.0;
    int64_t kv_pool_used_tokens = 0;
    int64_t kv_pool_total_tokens = 0;
    int64_t prefix_cache_entries = 0;
};

// Zero-dependency POSIX HTTP/1.1 + SSE server for OpenAI & Anthropic APIs.
class HttpServer {
public:
    HttpServer(const HttpServerConfig& cfg,
               const TekkenTokenizer& tokenizer,
               GenerateFn generate_fn);

    // Construct an HttpServer backed directly by a ContinuousBatchScheduler (or any IRequestScheduler):
    // concurrent non-blocking HTTP/SSE clients, no single-request lock!
    HttpServer(const HttpServerConfig& cfg,
               const TekkenTokenizer& tokenizer,
               IRequestScheduler& scheduler);

    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Optionally attach/detach an IRequestScheduler (e.g. ContinuousBatchScheduler) after construction.
    void set_scheduler(IRequestScheduler* scheduler) { scheduler_ = scheduler; }

    // Optionally attach thread-safe KV pool / prefix cache telemetry for /metrics.
    void set_kv_metrics_fn(KvMetricsFn fn) { kv_metrics_fn_ = std::move(fn); }

    // Optionally attach teacher-forced prompt logprobs callback (used when no scheduler is attached).
    void set_prompt_logprobs_fn(PromptLogprobsFn fn) { prompt_logprobs_fn_ = std::move(fn); }

    // Bind & start background accept thread. Returns bound port (>0) or -1 on error.
    // Supports cfg.port == 0 for OS-assigned ephemeral port.
    int start(std::string* err = nullptr);

    // Block in current thread until stop() is called (after start()).
    void wait();

    // Stop accepting new connections and wait for in-flight handler threads.
    void stop();

    int bound_port() const { return bound_port_; }
    bool is_running() const { return running_.load(); }

    MetricsSnapshot metrics_snapshot() const;

private:
    void accept_loop();
    void handle_client(int client_fd);

    void handle_health(int fd);
    void handle_models(int fd);
    void handle_metrics(int fd, bool want_json);
    void handle_tokenize(int fd, const std::string& body);
    void handle_completions(int fd, const std::string& body);
    void handle_chat_completions(int fd, const std::string& body);
    void handle_anthropic_messages(int fd, const std::string& body);

    void dispatch_generation(const GenerationRequest& req,
                             const TokenEmitFn& emit_token,
                             GenerationStats& stats);

    bool dispatch_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                  PromptLogprobsResult& out);

    void record_metrics(const GenerationStats& st);

    HttpServerConfig cfg_;
    const TekkenTokenizer& tokenizer_;
    GenerateFn generate_fn_;
    IRequestScheduler* scheduler_ = nullptr;
    KvMetricsFn kv_metrics_fn_;
    PromptLogprobsFn prompt_logprobs_fn_;

    int listen_fd_ = -1;
    int bound_port_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    std::mutex gen_mutex_;

    // Track detached client threads for clean shutdown without use-after-free
    std::mutex inflight_mutex_;
    std::condition_variable inflight_cv_;
    int32_t inflight_handlers_ = 0;

    // Metrics
    int64_t start_time_ms_ = 0;
    mutable std::mutex metrics_mutex_;
    std::atomic<uint64_t> active_requests_{0};
    uint64_t total_requests_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_cached_prefix_tokens_ = 0;
    uint64_t total_completion_tokens_ = 0;
    uint64_t total_mtp_proposed_ = 0;
    uint64_t total_mtp_accepted_ = 0;
    double total_prefill_ms_ = 0.0;
    double total_decode_ms_ = 0.0;
    double last_prefill_tok_s_ = 0.0;
    double last_decode_tok_s_ = 0.0;

    std::atomic<uint64_t> req_seq_{1};
};

} // namespace chonk
