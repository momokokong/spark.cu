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
};

struct PrefillResult {
    int32_t first_token = -1;              // first sampled token from prefill logits
    int32_t cached_prefix_tokens = 0;      // prefix-cache tokens reused
    int32_t effective_prompt_tokens = 0;   // expanded prompt length after multimodal [IMG] grid expansion (0 => use prompt_ids.size())
    double prefill_ms = 0.0;               // backend-measured prefill time (scheduler falls back to wall time if <= 0)
    bool ok = true;
    std::string error;
};

struct BatchStepOutput {
    int32_t slot_id = -1;
    int32_t token_id = -1;                 // primary sampled token
    int32_t mtp_proposed = 0;              // optional speculative draft count
    int32_t mtp_accepted = 0;              // optional accepted draft count
    int32_t extra_tokens[16] = {};         // optional additional accepted MTP/PL/DFlash2 tokens (in order after token_id)
    int32_t num_extra_tokens = 0;
};

// Clean backend interface wired by NemoChonkEngine (GPU) or mock backends (CPU unit tests).
class IBatchBackend {
public:
    virtual ~IBatchBackend() = default;

    // Maximum concurrent active slots supported by this backend (e.g., 4).
    virtual int32_t max_batch_size() const = 0;

    // Prefill a newly admitted request into physical `slot_id` (may reuse prefix cache).
    virtual PrefillResult prefill_slot(int32_t slot_id,
                                       const std::vector<int32_t>& prompt_ids,
                                       const SamplingParams& sampling,
                                       const std::vector<ImageAttachment>& images) = 0;

    // Execute ONE batched decode step across all currently active slots (`B = active_slots.size()`).
    // Returns one BatchStepOutput per slot in `active_slots` (matching order / slot_id).
    virtual std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) = 0;

    // Free KV / recurrent state for `slot_id` (and optionally save prefix snapshot).
    virtual void free_slot(int32_t slot_id) = 0;
};

struct SchedulerConfig {
    int32_t max_batch = kDefaultMaxBatch;
    SpecialTokenIds special_ids = SpecialTokenIds{};
    bool enable_think_guard = true;
    // Optional paragraph-boundary predicate passed into per-slot ThinkGuardState.
    std::function<bool(int32_t)> is_paragraph_boundary;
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
    uint64_t total_batch_steps = 0;
    uint64_t max_concurrent_batch_observed = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_prefix_tokens = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t total_think_guard_closes = 0;
    uint64_t total_rep_guard_stops = 0;
};

// Thread-safe per-request handle returned by ContinuousBatchScheduler::submit().
class RequestHandle {
public:
    struct SharedState {
        uint64_t seq = 0;
        ScheduledRequest req;
        std::atomic<bool> client_alive{true};
        std::atomic<bool> finished{false};

        std::mutex mu;
        std::condition_variable cv;
        std::deque<int32_t> pending_tokens;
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

// Thread-safe, lock-minimized Continuous Batching Scheduler (up to MAX_BATCH = 4 concurrent slots).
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

    void scheduler_loop();
    void wake_loop();
    void finish_slot(ActiveSlot& slot, const char* reason, bool cancelled);
    void emit_token_to_state(ActiveSlot& slot, int32_t tok);
    int32_t alloc_free_slot();

    IBatchBackend& backend_;
    SchedulerConfig cfg_;
    int32_t max_batch_ = kDefaultMaxBatch;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_seq_{1};
    std::thread worker_thread_;

    // Lock-minimized waiting queue (held only during push/pop, NEVER during backend calls!)
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<RequestHandle::SharedState>> waiting_queue_;

    // Slot tracking (owned exclusively by scheduler_loop thread)
    std::vector<bool> slot_in_use_;

    // Telemetry counters (lock-free atomics for fast /metrics reads)
    std::atomic<uint64_t> active_slots_count_{0};
    std::atomic<uint64_t> waiting_count_{0};
    std::atomic<uint64_t> total_admitted_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_cancelled_{0};
    std::atomic<uint64_t> total_batch_steps_{0};
    std::atomic<uint64_t> max_concurrent_batch_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_prefix_tokens_{0};
    std::atomic<uint64_t> total_completion_tokens_{0};
    std::atomic<uint64_t> total_think_guard_closes_{0};
    std::atomic<uint64_t> total_rep_guard_stops_{0};
};

} // namespace chonk
