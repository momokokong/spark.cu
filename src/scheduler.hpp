#pragma once

#include "http_server.hpp"
#include "tekken.hpp"
#include "think_guard.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace chonk {

static constexpr int32_t kDefaultMaxBatch = 4;
static constexpr int32_t kDefaultPrefillChunkTokens = 16384;

// Per-slot state passed into IBatchBackend::step_batch() on every decode iteration.
struct SlotDescriptor {
    int32_t slot_id = -1;                  // physical slot index [0 .. max_batch - 1]
    uint64_t request_seq = 0;              // monotonic unique request ID
    int32_t last_token = -1;               // token to feed into KV/GDP at `kv_pos`
    int32_t kv_pos = 0;                    // current sequence position in KV cache
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    SamplingParams sampling;
    // Think-Guard logit-bias control for this step:
    int32_t think_end_token_id = 35;       // [/THINK]
    float think_end_logit_bias = 0.0f;     // >0 => add logit bias to think_end_token_id before sampling
    bool force_close_think = false;        // true => force emit think_end_token_id on this step
    // Remaining thinking tokens before the hard budget; >=0 caps multi-token rounds before commit
    // so the forced [/THINK] always starts and is fed in its own round. -1 = uncapped.
    int32_t remaining_think_tokens = -1;
};

struct PrefillResult {
    int32_t first_token = -1;              // first sampled token from prefill logits
    int32_t cached_prefix_tokens = 0;      // prefix-cache tokens reused
    int32_t prompt_tokens = 0;             // tokens written to KV after [IMG] expansion (0 = prompt_ids.size())
    double prefill_ms = 0.0;               // backend-measured prefill time (scheduler falls back to wall time if <= 0)
    bool ok = true;
    std::string error;
    // Optional chunked-prefill cursor hint: if >= 0, scheduler advances next chunk_offset to this value
    // (allows chunk 0 to skip directly past a prefix-cache hit).
    int32_t next_chunk_offset = -1;
};

struct BatchStepOutput {
    int32_t slot_id = -1;
    int32_t token_id = -1;                 // primary sampled token
    int32_t mtp_proposed = 0;              // optional speculative draft count
    int32_t mtp_accepted = 0;              // optional accepted draft count
    int32_t extra_tokens[31] = {};         // V9: up to K=31 Suffix Big-Jump extra tokens after token_id!
    int32_t num_extra_tokens = 0;
};

struct BatchPrefillItem {
    int32_t slot_id = -1;
    const std::vector<int32_t>* prompt_ids = nullptr;
    SamplingParams sampling;
};

// Clean backend interface wired by NemoChonkEngine (GPU) or mock backends (CPU unit tests).
class IBatchBackend {
public:
    virtual ~IBatchBackend() = default;

    // Maximum concurrent active slots supported by this backend (dynamically 1..64+).
    virtual int32_t max_batch_size() const = 0;

    // Optional: maximum batch size eligible for batched MTP (defaults to max_batch_size()).
    // Above this threshold, backend routes cleanly to batched M=1 / MTP-1 decode.
    virtual int32_t max_mtp_batch_size() const { return max_batch_size(); }

    // Optional V9 hint: inform backend of current total load (active + prefilling + waiting)
    // so C9..C64 can skip unnecessary MTP KV sync and L43 non-final dense tokens!
    virtual void set_scheduler_load_hint(int32_t active_and_waiting) { (void)active_and_waiting; }

    // Prefill a newly admitted request into physical `slot_id` (may reuse prefix cache).
    virtual PrefillResult prefill_slot(int32_t slot_id,
                                       const std::vector<int32_t>& prompt_ids,
                                       const SamplingParams& sampling,
                                       const std::vector<ImageAttachment>& images) = 0;

    // Optional V9: pack multiple waiting short text prompts (up to T_sum <= 2048) into ONE shared trunk pass!
    virtual bool supports_batch_prefill() const { return false; }
    virtual std::vector<PrefillResult> prefill_batch(const std::vector<BatchPrefillItem>& items) {
        std::vector<PrefillResult> out;
        out.reserve(items.size());
        for (const auto& it : items) {
            out.push_back(prefill_slot(it.slot_id, *it.prompt_ids, it.sampling, {}));
        }
        return out;
    }

    // Optional: return true if this backend implements incremental `prefill_slot_chunk()`
    // so long prompts (> prefill_chunk_tokens) interleave cleanly with active decode steps.
    virtual bool supports_chunked_prefill() const { return false; }

    // Optional: advance prefill for `slot_id` by one chunk `[chunk_offset, chunk_offset + chunk_len)`.
    // When `is_final_chunk == true`, computes logits and returns `PrefillResult::first_token`.
    // Default implementation falls back transparently to `prefill_slot()` on the final chunk.
    virtual PrefillResult prefill_slot_chunk(int32_t slot_id,
                                             const std::vector<int32_t>& prompt_ids,
                                             int32_t chunk_offset,
                                             int32_t chunk_len,
                                             bool is_final_chunk,
                                             const SamplingParams& sampling,
                                             const std::vector<ImageAttachment>& images) {
        (void)chunk_offset;
        (void)chunk_len;
        if (!is_final_chunk) {
            PrefillResult pr;
            pr.ok = true;
            return pr;
        }
        return prefill_slot(slot_id, prompt_ids, sampling, images);
    }

    // Execute ONE batched decode step across all currently active slots (`B = active_slots.size()`).
    // Returns one BatchStepOutput per slot in `active_slots` (matching order / slot_id).
    virtual std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) = 0;

    // Free KV / recurrent state for `slot_id` (and optionally save prefix snapshot).
    virtual void free_slot(int32_t slot_id) = 0;

    // Optional: teacher-forced prompt logprobs for `/v1/completions` (`echo=true, logprobs=1`).
    virtual bool compute_prompt_logprobs(int32_t slot_id,
                                         const std::vector<int32_t>& prompt_ids,
                                         PromptLogprobsResult& out) {
        (void)slot_id;
        (void)prompt_ids;
        out.ok = false;
        out.error = "Prompt logprobs not supported by this backend";
        return false;
    }
};

struct SchedulerConfig {
    // 0 => automatically scale to backend.max_batch_size() (e.g. 16 or 64).
    // >0 => clamp to min(max_batch, backend.max_batch_size()).
    int32_t max_batch = 0;
    SpecialTokenIds special_ids = SpecialTokenIds{};
    bool enable_think_guard = true;
    // Optional paragraph-boundary predicate passed into per-slot ThinkGuardState.
    std::function<bool(int32_t)> is_paragraph_boundary;

    // V8 SRPT (Shortest Remaining Prefill Time) & Non-Blocking Prefill Interleaving:
    bool enable_srpt = true;
    int32_t prefill_chunk_tokens = kDefaultPrefillChunkTokens; // chunk prompts > 4096 tokens
    int32_t prefill_token_budget_per_tick = kDefaultPrefillChunkTokens; // max prefill tokens between decode steps
    double srpt_aging_tokens_per_sec = 4096.0; // prevents starvation of 32K/128K prompts
    bool pin_pcore = true; // pin scheduler thread to dedicated Grace Cortex-X925 P-core (zero-op on macOS)

    // V10 Wave 2B-2: Adaptive sliding-window burst coalescer for short generative prompts (<= 2048 tok, max_tokens > 1).
    // Eliminates solo Request-#0 prefill_slot() serialization on C4/C8/C16/C32 bursts while adding 0.00 ms
    // to long prompts (> 2048 tok, e.g. Cold/Warm 8K) and max_tokens == 1 requests. Set max_us <= 0 to disable.
    int32_t burst_coalesce_probe_us = 1200; // initial probe from cold idle (catches 2nd arrival of concurrent burst)
    int32_t burst_coalesce_gap_us   = 1500; // quiet-gap sliding debounce once >= 2 waiting or recent multi-batch
    int32_t burst_coalesce_max_us   = 8000; // hard ceiling on total coalescing wait per wave
};

struct ScheduledRequest {
    std::string request_id;
    std::vector<int32_t> prompt_ids;
    std::vector<ImageAttachment> images;
    SamplingParams sampling;
    bool enable_think_guard = true;
    bool has_custom_think_guard = false;
    ThinkGuardConfig think_guard_cfg;
    // Optional direct callback invoked from scheduler thread (outside queue mutex).
    // If empty, tokens are buffered in the RequestHandle's per-request queue for `stream()`.
    TokenEmitFn on_token;
};

struct SchedulerStats {
    uint64_t active_slots = 0;
    uint64_t waiting_requests = 0;
    uint64_t total_admitted = 0;
    uint64_t total_completed = 0;
    uint64_t total_cancelled = 0;
    uint64_t total_failed = 0;
    uint64_t total_batch_steps = 0;
    uint64_t max_concurrent_batch_observed = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_prefix_tokens = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t total_think_guard_closes = 0;
    uint64_t total_rep_guard_stops = 0;
    // V8 SRPT / chunked-prefill interleaving telemetry:
    uint64_t prefilling_slots = 0;
    uint64_t total_prefill_chunks = 0;
    uint64_t total_srpt_reorders = 0;
    // V10 Wave 2B-2 burst-coalescing & packed batch-prefill telemetry:
    uint64_t total_batch_prefills = 0;
    uint64_t total_burst_coalesces = 0;
};

// Thread-safe per-request handle returned by ContinuousBatchScheduler::submit().
class RequestHandle {
public:
    struct SharedState {
        uint64_t seq = 0;
        int64_t enqueued_us = 0;
        ScheduledRequest req;
        std::atomic<bool> client_alive{true};
        std::atomic<bool> finished{false};

        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> pending_tokens;
        GenerationStats stats;
        std::string error;
    };

    explicit RequestHandle(std::shared_ptr<SharedState> st,
                           std::function<void()> wake_scheduler);

    // Signal mid-stream client disconnect / cancellation (thread-safe, lock-free atomic flag).
    void cancel();

    bool is_cancelled() const { return !state_->client_alive.load(std::memory_order_acquire); }
    bool is_finished() const { return state_->finished.load(std::memory_order_acquire); }
    uint64_t seq() const { return state_->seq; }

    // Stream tokens on the caller's thread (e.g., HTTP handler thread) immediately as they arrive.
    // If `emit_token(tok)` returns false, cancels the request immediately and returns.
    void stream(const TokenEmitFn& emit_token, GenerationStats& stats_out);

    // Block until request completes (when using direct `ScheduledRequest::on_token` or non-streaming).
    GenerationStats wait();

private:
    friend class ContinuousBatchScheduler;
    std::shared_ptr<SharedState> state_;
    std::function<void()> wake_scheduler_;
};

// Thread-safe, lock-minimized Continuous Batching + SRPT Chunked-Prefill Scheduler
// dynamically scaling from B = 1 up to backend.max_batch_size() (16 / 32 / 64+).
class ContinuousBatchScheduler : public IRequestScheduler {
public:
    explicit ContinuousBatchScheduler(IBatchBackend& backend,
                                      const SchedulerConfig& cfg = {});
    ~ContinuousBatchScheduler() override;

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    void start();
    void stop();

    bool is_running() const { return running_.load(std::memory_order_acquire); }
    int32_t max_batch() const { return max_batch_; }

    // Enqueue a request asynchronously and return its thread-safe RequestHandle.
    std::shared_ptr<RequestHandle> submit(ScheduledRequest req);

    // Convenience synchronous wrapper for HTTP handler threads:
    // submits `req`, streams emitted tokens on caller's thread via `emit_token`, populates `stats_out`.
    void submit_and_stream(ScheduledRequest req,
                           const TokenEmitFn& emit_token,
                           GenerationStats& stats_out);

    // IRequestScheduler overrides for seamless HttpServer concurrent integration.
    void submit_and_stream_request(const GenerationRequest& req,
                                   const TokenEmitFn& emit_token,
                                   GenerationStats& stats_out) override;
    uint64_t waiting_count() const override {
        return waiting_count_.load(std::memory_order_relaxed);
    }
    bool compute_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                 PromptLogprobsResult& out) override;

    SchedulerStats stats() const;

private:
    struct ActiveSlot {
        int32_t slot_id = -1;
        std::shared_ptr<RequestHandle::SharedState> state;
        SlotDescriptor desc;
        ThinkGuardState think_guard;
        bool use_think_guard = true;
        int64_t decode_start_us = 0;
        bool finished = false;
    };

    struct PrefillingSlot {
        int32_t slot_id = -1;
        std::shared_ptr<RequestHandle::SharedState> state;
        int32_t prompt_tokens = 0;
        int32_t chunk_offset = 0;
        int32_t cached_prefix_tokens = 0;
        double accum_prefill_ms = 0.0;
        int64_t started_us = 0;
        bool done = false;
    };

    void scheduler_loop();
    void wake_loop();
    // failed=true marks a backend/server-side failure (counted apart from completed/cancelled).
    void finish_slot(ActiveSlot& slot, const char* reason, bool cancelled, bool failed = false);
    // Fail an active slot with a visible error: finish_reason="error" + GenerationStats::error.
    void fail_slot(ActiveSlot& slot, const std::string& err);
    void cancel_prefilling_slot(PrefillingSlot& ps, const char* reason, bool cancelled, const std::string& err = {});
    void emit_token_to_state(ActiveSlot& slot, int32_t tok);
    int32_t alloc_free_slot();
    double srpt_priority_score(int32_t remaining_tokens, int64_t enqueued_us, int64_t now_us) const;
    std::shared_ptr<RequestHandle::SharedState> pop_next_waiting_srpt(int64_t now_us, double* out_score = nullptr);
    bool peek_best_waiting_score(int64_t now_us, double& out_score) const;

    IBatchBackend& backend_;
    SchedulerConfig cfg_;
    int32_t max_batch_ = kDefaultMaxBatch;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_seq_{1};
    std::thread worker_thread_;

    struct PromptLogprobsTask {
        std::vector<int32_t> prompt_ids;
        PromptLogprobsResult result;
        bool done = false;
        std::mutex mu;
        std::condition_variable cv;
    };

    // Lock-minimized waiting queue (held only during push/pop, NEVER during backend calls!)
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<RequestHandle::SharedState>> waiting_queue_;
    std::deque<std::shared_ptr<PromptLogprobsTask>> prompt_lp_queue_;

    // Slot tracking (owned exclusively by scheduler_loop thread; dynamically sized to max_batch_)
    std::vector<bool> slot_in_use_;

    // Telemetry counters (lock-free atomics for fast /metrics reads)
    std::atomic<uint64_t> active_slots_count_{0};
    std::atomic<uint64_t> prefilling_slots_count_{0};
    std::atomic<uint64_t> waiting_count_{0};
    std::atomic<uint64_t> total_admitted_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_cancelled_{0};
    std::atomic<uint64_t> total_failed_{0};
    std::atomic<uint64_t> total_batch_steps_{0};
    std::atomic<uint64_t> max_concurrent_batch_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_prefix_tokens_{0};
    std::atomic<uint64_t> total_completion_tokens_{0};
    std::atomic<uint64_t> total_think_guard_closes_{0};
    std::atomic<uint64_t> total_rep_guard_stops_{0};
    std::atomic<uint64_t> total_prefill_chunks_{0};
    std::atomic<uint64_t> total_srpt_reorders_{0};
    std::atomic<uint64_t> total_batch_prefills_{0};
    std::atomic<uint64_t> total_burst_coalesces_{0};
};

} // namespace chonk
