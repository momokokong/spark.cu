#include "scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace chonk {

namespace {

int64_t now_steady_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

} // namespace

// ---------------------------------------------------------------------------
// RequestHandle
// ---------------------------------------------------------------------------

RequestHandle::RequestHandle(std::shared_ptr<SharedState> st,
                             std::function<void()> wake_scheduler)
    : state_(std::move(st)), wake_scheduler_(std::move(wake_scheduler)) {}

void RequestHandle::cancel() {
    bool was_alive = state_->client_alive.exchange(false, std::memory_order_acq_rel);
    if (was_alive) {
        {
            std::lock_guard<std::mutex> lk(state_->mu);
        }
        state_->cv.notify_all();
        if (wake_scheduler_) wake_scheduler_();
    }
}

void RequestHandle::stream(const TokenEmitFn& emit_token, GenerationStats& stats_out) {
    std::vector<int32_t> local_batch;
    local_batch.reserve(16);

    while (true) {
        local_batch.clear();
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(state_->mu);
            state_->cv.wait(lk, [&]() {
                return !state_->pending_tokens.empty() ||
                       state_->finished.load(std::memory_order_acquire) ||
                       !state_->client_alive.load(std::memory_order_acquire);
            });
            while (!state_->pending_tokens.empty()) {
                local_batch.push_back(state_->pending_tokens.front());
                state_->pending_tokens.pop_front();
            }
            done = state_->finished.load(std::memory_order_acquire);
        }

        // Invoke emit_token completely outside ANY lock!
        if (emit_token) {
            for (int32_t tok : local_batch) {
                if (!emit_token(tok)) {
                    cancel();
                    done = true;
                    break;
                }
            }
        }

        if (done) break;
        if (!state_->client_alive.load(std::memory_order_acquire)) break;
    }

    // If we cancelled early, wait briefly or grab current stats snapshot cleanly.
    // Note: if client cancelled mid-stream, we do NOT block waiting for a slow GPU step;
    // the scheduler thread will reap the slot on its next tick and free GPU state!
    std::lock_guard<std::mutex> lk(state_->mu);
    stats_out = state_->stats;
}

GenerationStats RequestHandle::wait() {
    std::unique_lock<std::mutex> lk(state_->mu);
    state_->cv.wait(lk, [&]() {
        return state_->finished.load(std::memory_order_acquire);
    });
    return state_->stats;
}

// ---------------------------------------------------------------------------
// ContinuousBatchScheduler
// ---------------------------------------------------------------------------

ContinuousBatchScheduler::ContinuousBatchScheduler(IBatchBackend& backend,
                                                   const SchedulerConfig& cfg)
    : backend_(backend), cfg_(cfg) {
    int32_t backend_max = std::max<int32_t>(1, backend_.max_batch_size());
    int32_t req_max = std::max<int32_t>(1, cfg_.max_batch);
    max_batch_ = std::min(backend_max, req_max);
    slot_in_use_.assign(static_cast<size_t>(max_batch_), false);
}

ContinuousBatchScheduler::~ContinuousBatchScheduler() {
    stop();
}

void ContinuousBatchScheduler::start() {
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    worker_thread_ = std::thread(&ContinuousBatchScheduler::scheduler_loop, this);
}

void ContinuousBatchScheduler::stop() {
    bool was_running = running_.exchange(false, std::memory_order_acq_rel);
    wake_loop();
    if (was_running && worker_thread_.joinable()) {
        worker_thread_.join();
    }
    // Fail-safe: mark any leftover queued requests cancelled & finished so no caller deadlocks
    std::deque<std::shared_ptr<RequestHandle::SharedState>> leftover;
    {
        std::lock_guard<std::mutex> lk(queue_mutex_);
        leftover.swap(waiting_queue_);
        waiting_count_.store(0, std::memory_order_relaxed);
    }
    for (auto& st : leftover) {
        st->client_alive.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->stats.finish_reason = "stop";
            st->finished.store(true, std::memory_order_release);
        }
        st->cv.notify_all();
    }
}

void ContinuousBatchScheduler::wake_loop() {
    {
        std::lock_guard<std::mutex> lk(queue_mutex_);
    }
    queue_cv_.notify_one();
}

std::shared_ptr<RequestHandle> ContinuousBatchScheduler::submit(ScheduledRequest req) {
    auto st = std::make_shared<RequestHandle::SharedState>();
    st->seq = next_seq_.fetch_add(1, std::memory_order_relaxed);
    st->req = std::move(req);
    st->stats.prompt_tokens = static_cast<int32_t>(st->req.prompt_ids.size());

    auto handle = std::make_shared<RequestHandle>(st, [this]() { wake_loop(); });

    if (!running_.load(std::memory_order_acquire)) {
        // Scheduler not running: fail fast rather than hanging caller
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->error = "scheduler not running";
            st->stats.finish_reason = "stop";
            st->finished.store(true, std::memory_order_release);
        }
        st->cv.notify_all();
        return handle;
    }

    {
        std::lock_guard<std::mutex> lk(queue_mutex_);
        waiting_queue_.push_back(st);
        waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
    }
    queue_cv_.notify_one();
    return handle;
}

void ContinuousBatchScheduler::submit_and_stream(ScheduledRequest req,
                                                 const TokenEmitFn& emit_token,
                                                 GenerationStats& stats_out) {
    // Use per-request queue so HTTP handler thread streams on its own socket without blocking GPU loop
    req.on_token = nullptr;
    auto handle = submit(std::move(req));
    handle->stream(emit_token, stats_out);
}

void ContinuousBatchScheduler::submit_and_stream_request(const GenerationRequest& req,
                                                         const TokenEmitFn& emit_token,
                                                         GenerationStats& stats_out) {
    ScheduledRequest sreq;
    sreq.request_id = req.request_id;
    sreq.prompt_ids = req.prompt_ids;
    sreq.images = req.images;
    sreq.sampling = req.sampling;
    if (sreq.sampling.reasoning_effort.empty()) {
        sreq.sampling.reasoning_effort = req.format_opts.reasoning_effort;
    }
    sreq.enable_think_guard = cfg_.enable_think_guard;
    submit_and_stream(std::move(sreq), emit_token, stats_out);
}

SchedulerStats ContinuousBatchScheduler::stats() const {
    SchedulerStats s;
    s.active_slots = active_slots_count_.load(std::memory_order_relaxed);
    s.waiting_requests = waiting_count_.load(std::memory_order_relaxed);
    s.total_admitted = total_admitted_.load(std::memory_order_relaxed);
    s.total_completed = total_completed_.load(std::memory_order_relaxed);
    s.total_cancelled = total_cancelled_.load(std::memory_order_relaxed);
    s.total_batch_steps = total_batch_steps_.load(std::memory_order_relaxed);
    s.max_concurrent_batch_observed = max_concurrent_batch_.load(std::memory_order_relaxed);
    s.total_prompt_tokens = total_prompt_tokens_.load(std::memory_order_relaxed);
    s.total_cached_prefix_tokens = total_cached_prefix_tokens_.load(std::memory_order_relaxed);
    s.total_completion_tokens = total_completion_tokens_.load(std::memory_order_relaxed);
    s.total_think_guard_closes = total_think_guard_closes_.load(std::memory_order_relaxed);
    s.total_rep_guard_stops = total_rep_guard_stops_.load(std::memory_order_relaxed);
    return s;
}

int32_t ContinuousBatchScheduler::alloc_free_slot() {
    for (int32_t i = 0; i < max_batch_; ++i) {
        if (!slot_in_use_[static_cast<size_t>(i)]) {
            slot_in_use_[static_cast<size_t>(i)] = true;
            return i;
        }
    }
    return -1;
}

void ContinuousBatchScheduler::emit_token_to_state(ActiveSlot& slot, int32_t tok) {
    auto& st = slot.state;
    if (st->req.on_token) {
        bool keep = st->req.on_token(tok);
        if (!keep) {
            st->client_alive.store(false, std::memory_order_release);
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->pending_tokens.push_back(tok);
            st->stats.completion_tokens = slot.desc.generated_tokens;
        }
        st->cv.notify_one();
    }
}

void ContinuousBatchScheduler::finish_slot(ActiveSlot& slot, const char* reason, bool cancelled) {
    if (slot.finished) return;
    slot.finished = true;

    const int64_t elapsed_us = (slot.decode_start_us > 0) ? (now_steady_us() - slot.decode_start_us) : 0;
    const double decode_ms = static_cast<double>(std::max<int64_t>(0, elapsed_us)) / 1000.0;

    auto& st = slot.state;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        st->stats.completion_tokens = slot.desc.generated_tokens;
        st->stats.decode_ms = decode_ms;
        st->stats.finish_reason = reason;
        if (slot.use_think_guard) {
            st->stats.think_guard_closed = slot.think_guard.think_closed_by_guard();
            st->stats.rep_guard_stopped = slot.think_guard.visible_rep_triggered();
        }
        st->finished.store(true, std::memory_order_release);
    }
    st->cv.notify_all();

    if (slot.slot_id >= 0) {
        backend_.free_slot(slot.slot_id);
        slot_in_use_[static_cast<size_t>(slot.slot_id)] = false;
        slot.slot_id = -1;
    }

    if (cancelled) {
        total_cancelled_.fetch_add(1, std::memory_order_relaxed);
    } else {
        total_completed_.fetch_add(1, std::memory_order_relaxed);
    }
    if (slot.use_think_guard) {
        if (slot.think_guard.think_closed_by_guard()) {
            total_think_guard_closes_.fetch_add(1, std::memory_order_relaxed);
        }
        if (slot.think_guard.visible_rep_triggered()) {
            total_rep_guard_stops_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void ContinuousBatchScheduler::scheduler_loop() {
    std::vector<ActiveSlot> active;
    active.reserve(static_cast<size_t>(max_batch_));

    std::vector<SlotDescriptor> batch_descs;
    batch_descs.reserve(static_cast<size_t>(max_batch_));

    const int32_t eos_id = cfg_.special_ids.eos;
    const int32_t think_end_id = cfg_.special_ids.think_end;

    auto process_emitted_token = [&](ActiveSlot& slot, int32_t tok) -> bool {
        if (!slot.state->client_alive.load(std::memory_order_acquire)) {
            finish_slot(slot, "stop", true);
            return false;
        }
        if (tok == eos_id) {
            finish_slot(slot, "stop", false);
            return false;
        }

        slot.desc.generated_tokens += 1;
        slot.desc.last_token = tok;
        total_completion_tokens_.fetch_add(1, std::memory_order_relaxed);

        emit_token_to_state(slot, tok);

        if (!slot.state->client_alive.load(std::memory_order_acquire)) {
            finish_slot(slot, "stop", true);
            return false;
        }

        // Apply per-slot Think-Guard + Tool-Call-Safe Repetition Loop Guard
        if (slot.use_think_guard) {
            ThinkGuardAction act = slot.think_guard.on_token(tok);
            slot.desc.think_end_logit_bias = act.think_end_logit_bias;
            slot.desc.force_close_think = act.force_close_think;
            if (act.force_stop) {
                finish_slot(slot, "stop", false);
                return false;
            }
        } else {
            slot.desc.think_end_logit_bias = 0.0f;
            slot.desc.force_close_think = false;
        }

        if (slot.desc.generated_tokens >= slot.desc.sampling.max_tokens) {
            finish_slot(slot, "length", false);
            return false;
        }
        return true;
    };

    while (true) {
        // 1. Reap any active slots whose client disconnected since the last tick
        if (!active.empty()) {
            for (auto& slot : active) {
                if (!slot.finished && !slot.state->client_alive.load(std::memory_order_acquire)) {
                    finish_slot(slot, "stop", true);
                }
            }
            active.erase(
                std::remove_if(active.begin(), active.end(),
                               [](const ActiveSlot& s) { return s.finished; }),
                active.end());
            active_slots_count_.store(active.size(), std::memory_order_relaxed);
        }

        // 2. Admit waiting requests whenever a slot is free (`active < max_batch_`)
        while (running_.load(std::memory_order_acquire) &&
               static_cast<int32_t>(active.size()) < max_batch_) {
            std::shared_ptr<RequestHandle::SharedState> next_st;
            {
                std::lock_guard<std::mutex> lk(queue_mutex_);
                if (waiting_queue_.empty()) break;
                next_st = std::move(waiting_queue_.front());
                waiting_queue_.pop_front();
                waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
            }

            // Skip already-cancelled request before touching backend
            if (!next_st->client_alive.load(std::memory_order_acquire)) {
                {
                    std::lock_guard<std::mutex> lk(next_st->mu);
                    next_st->stats.finish_reason = "stop";
                    next_st->finished.store(true, std::memory_order_release);
                }
                next_st->cv.notify_all();
                total_cancelled_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            if (next_st->req.prompt_ids.empty() || next_st->req.sampling.max_tokens <= 0) {
                {
                    std::lock_guard<std::mutex> lk(next_st->mu);
                    next_st->stats.prompt_tokens = static_cast<int32_t>(next_st->req.prompt_ids.size());
                    next_st->stats.finish_reason = (next_st->req.sampling.max_tokens <= 0) ? "length" : "stop";
                    next_st->finished.store(true, std::memory_order_release);
                }
                next_st->cv.notify_all();
                total_completed_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            int32_t sid = alloc_free_slot();
            if (sid < 0) {
                // Defensive: push back to front of queue if no slot available
                std::lock_guard<std::mutex> lk(queue_mutex_);
                waiting_queue_.push_front(std::move(next_st));
                waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
                break;
            }

            total_admitted_.fetch_add(1, std::memory_order_relaxed);

            // Run prefill for newly admitted request (outside queue_mutex_!)
            const int64_t t_pre0 = now_steady_us();
            PrefillResult pr = backend_.prefill_slot(
                sid, next_st->req.prompt_ids, next_st->req.sampling, next_st->req.images);
            const int64_t t_pre1 = now_steady_us();
            const double prefill_ms = (pr.prefill_ms > 0.0)
                                          ? pr.prefill_ms
                                          : static_cast<double>(std::max<int64_t>(0, t_pre1 - t_pre0)) / 1000.0;

            const int32_t p_len = (pr.effective_prompt_tokens > 0)
                                      ? pr.effective_prompt_tokens
                                      : static_cast<int32_t>(next_st->req.prompt_ids.size());
            total_prompt_tokens_.fetch_add(static_cast<uint64_t>(p_len), std::memory_order_relaxed);
            total_cached_prefix_tokens_.fetch_add(
                static_cast<uint64_t>(std::max<int32_t>(0, pr.cached_prefix_tokens)),
                std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(next_st->mu);
                next_st->stats.prompt_tokens = p_len;
                next_st->stats.cached_prefix_tokens = std::max<int32_t>(0, pr.cached_prefix_tokens);
                next_st->stats.prefill_ms = prefill_ms;
            }

            if (!pr.ok) {
                backend_.free_slot(sid);
                slot_in_use_[static_cast<size_t>(sid)] = false;
                {
                    std::lock_guard<std::mutex> lk(next_st->mu);
                    next_st->error = pr.error;
                    next_st->stats.finish_reason = "stop";
                    next_st->finished.store(true, std::memory_order_release);
                }
                next_st->cv.notify_all();
                total_completed_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            ActiveSlot slot;
            slot.slot_id = sid;
            slot.state = next_st;
            slot.desc.slot_id = sid;
            slot.desc.request_seq = next_st->seq;
            slot.desc.kv_pos = p_len;
            slot.desc.prompt_tokens = p_len;
            slot.desc.generated_tokens = 0;
            slot.desc.sampling = next_st->req.sampling;
            slot.desc.think_end_token_id = think_end_id;
            slot.use_think_guard = cfg_.enable_think_guard && next_st->req.enable_think_guard;
            slot.decode_start_us = now_steady_us();

            if (slot.use_think_guard) {
                if (next_st->req.has_custom_think_guard) {
                    slot.think_guard.reset(next_st->req.think_guard_cfg);
                } else {
                    const bool starts_in_think =
                        !next_st->req.prompt_ids.empty() &&
                        next_st->req.prompt_ids.back() == cfg_.special_ids.think;
                    ThinkGuardConfig tg_cfg = ThinkGuardState::make_config(
                        next_st->req.sampling.thinking_budget,
                        next_st->req.sampling.reasoning_effort,
                        next_st->req.sampling.max_tokens,
                        cfg_.special_ids.think,
                        cfg_.special_ids.think_end,
                        cfg_.special_ids.tool_calls,
                        cfg_.special_ids.args,
                        cfg_.special_ids.eos,
                        starts_in_think,
                        cfg_.is_paragraph_boundary);
                    slot.think_guard.reset(tg_cfg);
                }
            }

            // Emit prefill's first token immediately
            if (process_emitted_token(slot, pr.first_token)) {
                active.push_back(std::move(slot));
                active_slots_count_.store(active.size(), std::memory_order_relaxed);
            }
        }

        // 3. If no active slots, sleep until work arrives or stop() is requested
        if (active.empty()) {
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            std::unique_lock<std::mutex> lk(queue_mutex_);
            queue_cv_.wait(lk, [&]() {
                return !waiting_queue_.empty() || !running_.load(std::memory_order_acquire);
            });
            continue;
        }

        // If shutdown was requested while slots are active, cancel them cleanly and exit
        if (!running_.load(std::memory_order_acquire)) {
            for (auto& slot : active) {
                finish_slot(slot, "stop", true);
            }
            active.clear();
            active_slots_count_.store(0, std::memory_order_relaxed);
            break;
        }

        // 4. Build batched decode descriptors for all B active slots
        batch_descs.clear();
        for (const auto& slot : active) {
            batch_descs.push_back(slot.desc);
        }

        const uint64_t cur_b = static_cast<uint64_t>(batch_descs.size());
        uint64_t prev_max = max_concurrent_batch_.load(std::memory_order_relaxed);
        while (cur_b > prev_max &&
               !max_concurrent_batch_.compare_exchange_weak(prev_max, cur_b, std::memory_order_relaxed)) {
        }

        // 5. Execute ONE batched decode step across all B active slots!
        std::vector<BatchStepOutput> outputs = backend_.step_batch(batch_descs);
        total_batch_steps_.fetch_add(1, std::memory_order_relaxed);

        // 6. Process each slot's output, apply Think-Guard, stream tokens, free finished slots
        const size_t n_slots = active.size();
        for (size_t i = 0; i < n_slots; ++i) {
            ActiveSlot& slot = active[i];
            if (slot.finished) continue;

            // Match output by index (fast path) or by slot_id
            const BatchStepOutput* out_ptr = nullptr;
            if (i < outputs.size() && outputs[i].slot_id == slot.slot_id) {
                out_ptr = &outputs[i];
            } else {
                for (const auto& o : outputs) {
                    if (o.slot_id == slot.slot_id) {
                        out_ptr = &o;
                        break;
                    }
                }
            }
            if (!out_ptr) {
                finish_slot(slot, "stop", false);
                continue;
            }

            // Advance kv_pos for the `last_token` that step_batch just consumed into KV cache
            slot.desc.kv_pos += 1;

            int32_t batch_toks[17];
            int n_batch = 0;
            const char* finish_reason = nullptr;
            bool finish_cancelled = false;

            auto accept_round_token = [&](int32_t tok) -> bool {
                if (!slot.state->client_alive.load(std::memory_order_acquire)) {
                    finish_reason = "stop";
                    finish_cancelled = true;
                    return false;
                }
                if (tok == eos_id) {
                    finish_reason = "stop";
                    finish_cancelled = false;
                    return false;
                }

                slot.desc.generated_tokens += 1;
                slot.desc.last_token = tok;
                total_completion_tokens_.fetch_add(1, std::memory_order_relaxed);

                if (slot.state->req.on_token) {
                    bool keep = slot.state->req.on_token(tok);
                    if (!keep) {
                        slot.state->client_alive.store(false, std::memory_order_release);
                        finish_reason = "stop";
                        finish_cancelled = true;
                        return false;
                    }
                } else {
                    batch_toks[n_batch++] = tok;
                }

                if (slot.use_think_guard) {
                    ThinkGuardAction act = slot.think_guard.on_token(tok);
                    slot.desc.think_end_logit_bias = act.think_end_logit_bias;
                    slot.desc.force_close_think = act.force_close_think;
                    if (act.force_stop) {
                        finish_reason = "stop";
                        finish_cancelled = false;
                        return false;
                    }
                } else {
                    slot.desc.think_end_logit_bias = 0.0f;
                    slot.desc.force_close_think = false;
                }

                if (slot.desc.generated_tokens >= slot.desc.sampling.max_tokens) {
                    finish_reason = "length";
                    finish_cancelled = false;
                    return false;
                }
                return true;
            };

            // Guarantee [/THINK] emission if Think-Guard demanded hard close on previous token
            const bool forced_close = slot.desc.force_close_think;
            int32_t primary_tok = forced_close ? think_end_id : out_ptr->token_id;

            if (accept_round_token(primary_tok) && !forced_close && out_ptr->num_extra_tokens > 0) {
                const int32_t n_extra = std::min<int32_t>(16, out_ptr->num_extra_tokens);
                for (int32_t e = 0; e < n_extra; ++e) {
                    slot.desc.kv_pos += 1;
                    int32_t etok = slot.desc.force_close_think ? think_end_id : out_ptr->extra_tokens[e];
                    if (!accept_round_token(etok)) {
                        break;
                    }
                }
            }

            // Coalesce all n_emit tokens + MTP telemetry into ONE mutex lock and ONE cv.notify_one()!
            const bool has_mtp_stats = (out_ptr->mtp_proposed > 0 || out_ptr->mtp_accepted > 0);
            if (n_batch > 0 || has_mtp_stats) {
                {
                    std::lock_guard<std::mutex> lk(slot.state->mu);
                    if (has_mtp_stats) {
                        slot.state->stats.mtp_proposed += out_ptr->mtp_proposed;
                        slot.state->stats.mtp_accepted += out_ptr->mtp_accepted;
                    }
                    if (n_batch > 0) {
                        for (int k = 0; k < n_batch; ++k) {
                            slot.state->pending_tokens.push_back(batch_toks[k]);
                        }
                        slot.state->stats.completion_tokens = slot.desc.generated_tokens;
                    }
                }
                if (n_batch > 0 && finish_reason == nullptr) {
                    slot.state->cv.notify_one();
                }
            }

            if (finish_reason != nullptr) {
                finish_slot(slot, finish_reason, finish_cancelled);
            }
        }

        // 7. Compact finished slots immediately so freed slots admit queued requests on next iteration
        active.erase(
            std::remove_if(active.begin(), active.end(),
                           [](const ActiveSlot& s) { return s.finished; }),
            active.end());
        active_slots_count_.store(active.size(), std::memory_order_relaxed);
    }
}

} // namespace chonk
