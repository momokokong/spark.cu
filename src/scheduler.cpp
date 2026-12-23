#include "scheduler.hpp"
#include "cpu_affinity.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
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

    // If client cancelled mid-stream, do NOT block waiting for a GPU step;
    // the scheduler thread reaps the slot on its next tick and frees GPU state!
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
    const int32_t backend_max = std::max<int32_t>(1, backend_.max_batch_size());
    max_batch_ = (cfg_.max_batch > 0) ? std::min(backend_max, cfg_.max_batch) : backend_max;
    if (cfg_.prefill_chunk_tokens <= 0) {
        cfg_.prefill_chunk_tokens = kDefaultPrefillChunkTokens;
    }
    if (cfg_.prefill_token_budget_per_tick <= 0) {
        cfg_.prefill_token_budget_per_tick = cfg_.prefill_chunk_tokens;
    }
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
    st->enqueued_us = now_steady_us();
    st->req = std::move(req);
    st->stats.prompt_tokens = static_cast<int32_t>(st->req.prompt_ids.size());

    auto handle = std::make_shared<RequestHandle>(st, [this]() { wake_loop(); });

    if (!running_.load(std::memory_order_acquire)) {
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->error = "scheduler not running";
            st->stats.error = st->error;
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
    s.prefilling_slots = prefilling_slots_count_.load(std::memory_order_relaxed);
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
    s.total_prefill_chunks = total_prefill_chunks_.load(std::memory_order_relaxed);
    s.total_srpt_reorders = total_srpt_reorders_.load(std::memory_order_relaxed);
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

double ContinuousBatchScheduler::srpt_priority_score(
    int32_t remaining_tokens, int64_t enqueued_us, int64_t now_us) const {
    const double wait_sec = (now_us > enqueued_us)
                                ? static_cast<double>(now_us - enqueued_us) * 1e-6
                                : 0.0;
    const double aging = std::max(0.0, cfg_.srpt_aging_tokens_per_sec) * wait_sec;
    return static_cast<double>(remaining_tokens) - aging;
}

bool ContinuousBatchScheduler::peek_best_waiting_score(int64_t now_us, double& out_score) const {
    std::lock_guard<std::mutex> lk(queue_mutex_);
    if (waiting_queue_.empty()) return false;
    if (!cfg_.enable_srpt) {
        const auto& front = waiting_queue_.front();
        out_score = static_cast<double>(front->req.prompt_ids.size());
        return true;
    }
    double best = std::numeric_limits<double>::infinity();
    for (const auto& st : waiting_queue_) {
        const double sc = srpt_priority_score(
            static_cast<int32_t>(st->req.prompt_ids.size()), st->enqueued_us, now_us);
        if (sc < best) best = sc;
    }
    out_score = best;
    return true;
}

std::shared_ptr<RequestHandle::SharedState> ContinuousBatchScheduler::pop_next_waiting_srpt(
    int64_t now_us, double* out_score) {
    std::lock_guard<std::mutex> lk(queue_mutex_);
    if (waiting_queue_.empty()) return nullptr;

    size_t best_idx = 0;
    double best_score = srpt_priority_score(
        static_cast<int32_t>(waiting_queue_[0]->req.prompt_ids.size()),
        waiting_queue_[0]->enqueued_us, now_us);

    if (cfg_.enable_srpt && waiting_queue_.size() > 1u) {
        for (size_t i = 1u; i < waiting_queue_.size(); ++i) {
            const auto& st = waiting_queue_[i];
            const double sc = srpt_priority_score(
                static_cast<int32_t>(st->req.prompt_ids.size()), st->enqueued_us, now_us);
            if (sc < best_score) {
                best_score = sc;
                best_idx = i;
            }
        }
        if (best_idx != 0u) {
            total_srpt_reorders_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    auto chosen = std::move(waiting_queue_[best_idx]);
    waiting_queue_.erase(waiting_queue_.begin() + static_cast<std::ptrdiff_t>(best_idx));
    waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
    if (out_score) *out_score = best_score;
    return chosen;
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

void ContinuousBatchScheduler::cancel_prefilling_slot(
    PrefillingSlot& ps, const char* reason, bool cancelled, const std::string& err) {
    if (ps.done) return;
    ps.done = true;

    if (ps.slot_id >= 0) {
        backend_.free_slot(ps.slot_id);
        slot_in_use_[static_cast<size_t>(ps.slot_id)] = false;
        ps.slot_id = -1;
    }
    auto& st = ps.state;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        if (!err.empty()) st->error = err;
        st->stats.prompt_tokens = ps.prompt_tokens;
        st->stats.cached_prefix_tokens = std::max<int32_t>(0, ps.cached_prefix_tokens);
        st->stats.prefill_ms = ps.accum_prefill_ms;
        st->stats.finish_reason = reason;
        st->finished.store(true, std::memory_order_release);
    }
    st->cv.notify_all();

    if (cancelled) {
        total_cancelled_.fetch_add(1, std::memory_order_relaxed);
    } else {
        total_completed_.fetch_add(1, std::memory_order_relaxed);
    }
}

void ContinuousBatchScheduler::scheduler_loop() {
    if (cfg_.pin_pcore) {
        // Pin GPU dispatch/scheduler loop to dedicated Grace Cortex-X925 P-core 0 (zero-op on macOS).
        (void)pin_thread_to_pcores(0);
        (void)set_realtime_priority_if_allowed(10);
    }

    std::vector<ActiveSlot> active;
    active.reserve(static_cast<size_t>(max_batch_));

    std::vector<PrefillingSlot> prefilling;
    prefilling.reserve(static_cast<size_t>(max_batch_));

    std::vector<SlotDescriptor> batch_descs;
    batch_descs.reserve(static_cast<size_t>(max_batch_));

    const int32_t eos_id = cfg_.special_ids.eos;
    const int32_t think_end_id = cfg_.special_ids.think_end;
    const bool backend_chunked = backend_.supports_chunked_prefill();
    const bool backend_batch_pf = backend_.supports_batch_prefill();
    const int32_t chunk_sz = std::max<int32_t>(256, cfg_.prefill_chunk_tokens);
    const int32_t tick_budget = std::max<int32_t>(chunk_sz, cfg_.prefill_token_budget_per_tick);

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

    auto promote_prefilled_to_active = [&](int32_t sid,
                                           std::shared_ptr<RequestHandle::SharedState> st,
                                           int32_t p_len,
                                           int32_t cached_prefix,
                                           double prefill_ms,
                                           int32_t first_token) {
        total_prompt_tokens_.fetch_add(static_cast<uint64_t>(p_len), std::memory_order_relaxed);
        total_cached_prefix_tokens_.fetch_add(
            static_cast<uint64_t>(std::max<int32_t>(0, cached_prefix)),
            std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->stats.prompt_tokens = p_len;
            st->stats.cached_prefix_tokens = std::max<int32_t>(0, cached_prefix);
            st->stats.prefill_ms = prefill_ms;
        }

        ActiveSlot slot;
        slot.slot_id = sid;
        slot.state = std::move(st);
        slot.desc.slot_id = sid;
        slot.desc.request_seq = slot.state->seq;
        slot.desc.kv_pos = p_len;
        slot.desc.prompt_tokens = p_len;
        slot.desc.generated_tokens = 0;
        slot.desc.sampling = slot.state->req.sampling;
        slot.desc.think_end_token_id = think_end_id;
        slot.use_think_guard = cfg_.enable_think_guard && slot.state->req.enable_think_guard;
        slot.decode_start_us = now_steady_us();

        if (slot.use_think_guard) {
            if (slot.state->req.has_custom_think_guard) {
                slot.think_guard.reset(slot.state->req.think_guard_cfg);
            } else {
                const bool starts_in_think =
                    !slot.state->req.prompt_ids.empty() &&
                    slot.state->req.prompt_ids.back() == cfg_.special_ids.think;
                ThinkGuardConfig tg_cfg = ThinkGuardState::make_config(
                    slot.state->req.sampling.thinking_budget,
                    slot.state->req.sampling.reasoning_effort,
                    slot.state->req.sampling.max_tokens,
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

        if (process_emitted_token(slot, first_token)) {
            active.push_back(std::move(slot));
            active_slots_count_.store(active.size(), std::memory_order_relaxed);
        }
    };

    auto step_one_prefill_chunk = [&](PrefillingSlot& ps) -> int32_t {
        const int32_t rem = ps.prompt_tokens - ps.chunk_offset;
        const int32_t this_len = std::min(rem, chunk_sz);
        const bool is_final = (ps.chunk_offset + this_len >= ps.prompt_tokens);

        const int64_t tc0 = now_steady_us();
        PrefillResult pr = backend_.prefill_slot_chunk(
            ps.slot_id, ps.state->req.prompt_ids,
            ps.chunk_offset, this_len, is_final,
            ps.state->req.sampling, ps.state->req.images);
        const int64_t tc1 = now_steady_us();
        const double ms = (pr.prefill_ms > 0.0)
                              ? pr.prefill_ms
                              : static_cast<double>(std::max<int64_t>(0, tc1 - tc0)) / 1000.0;
        ps.accum_prefill_ms += ms;
        if (ps.chunk_offset == 0 && pr.cached_prefix_tokens > 0) {
            ps.cached_prefix_tokens = pr.cached_prefix_tokens;
        }
        total_prefill_chunks_.fetch_add(1, std::memory_order_relaxed);

        if (!pr.ok) {
            cancel_prefilling_slot(ps, "stop", false, pr.error);
            return this_len;
        }

        const int32_t next_off = (pr.next_chunk_offset >= ps.chunk_offset + this_len)
                                     ? std::min(pr.next_chunk_offset, ps.prompt_tokens)
                                     : (ps.chunk_offset + this_len);
        ps.chunk_offset = next_off;

        if (is_final || ps.chunk_offset >= ps.prompt_tokens) {
            ps.done = true;
            promote_prefilled_to_active(
                ps.slot_id, std::move(ps.state), ps.prompt_tokens,
                ps.cached_prefix_tokens, ps.accum_prefill_ms, pr.first_token);
            ps.slot_id = -1;
        }
        return this_len;
    };

    while (true) {
        // 1. Reap any cancelled active or in-progress prefilling slots immediately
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
        if (!prefilling.empty()) {
            for (auto& ps : prefilling) {
                if (!ps.done && !ps.state->client_alive.load(std::memory_order_acquire)) {
                    cancel_prefilling_slot(ps, "stop", true);
                }
            }
            prefilling.erase(
                std::remove_if(prefilling.begin(), prefilling.end(),
                               [](const PrefillingSlot& p) { return p.done; }),
                prefilling.end());
            prefilling_slots_count_.store(prefilling.size(), std::memory_order_relaxed);
        }

        // 2. SRPT Admission + Non-Blocking Chunked Prefill Interleaving + V9 Short-Prompt Packed Batch Prefill
        //    Token-budgeted: while active decode slots exist, cap total prefill work per tick
        //    to `tick_budget` (default 4096 tokens) so active C1..C64 decode streams NEVER stall
        //    behind a 32K/128K prefill or a burst of long prompts!
        int32_t prefill_tokens_spent = 0;
        const bool had_active_before = !active.empty();

        // Inform backend of current total load (active + prefilling + waiting) for C9..C64 fast paths
        backend_.set_scheduler_load_hint(
            static_cast<int32_t>(active.size() + prefilling.size() + waiting_count_.load(std::memory_order_relaxed)));

        while (running_.load(std::memory_order_acquire)) {
            if (prefill_tokens_spent >= tick_budget && (!active.empty() || !prefilling.empty())) {
                break;
            }

            const int32_t cur_waiting = static_cast<int32_t>(waiting_count_.load(std::memory_order_relaxed));
            const int32_t cur_total_load = static_cast<int32_t>(active.size() + prefilling.size()) + cur_waiting;
            backend_.set_scheduler_load_hint(cur_total_load);

            // V9 Packed Batch Prefill (evaluated on EVERY admission iteration!):
            //   When total_load >= 9 (C16/C32/C64 where MTP is off) and >= 2 short text-only prompts are waiting
            //   with free slots available, pack up to T_sum <= 4096 tokens into ONE shared trunk pass
            //   (16-32x fewer MoE weight reads -> cuts C32 burst TTFT from 3.36s down to ~0.35s!).
            //   Keep C1..C8 on prefill_slot() so 3-Tap Batched MTP stays 100% seeded!
            if (backend_batch_pf && prefilling.empty() && cur_total_load >= 9 && cur_waiting >= 2) {
                const int32_t free_slots = max_batch_ - static_cast<int32_t>(active.size() + prefilling.size());
                if (free_slots >= 2) {
                    std::vector<std::shared_ptr<RequestHandle::SharedState>> batch_states;
                    int32_t t_sum = 0;
                    const int32_t max_pack_tokens = std::min<int32_t>(4096, std::max<int32_t>(tick_budget, 4096));
                    const int64_t now_us = now_steady_us();
                    {
                        std::lock_guard<std::mutex> lk(queue_mutex_);
                        while (static_cast<int32_t>(batch_states.size()) < free_slots && !waiting_queue_.empty()) {
                            size_t pick_idx = waiting_queue_.size();
                            double best_sc = std::numeric_limits<double>::infinity();
                            for (size_t i = 0; i < waiting_queue_.size(); ++i) {
                                const auto& st = waiting_queue_[i];
                                const int32_t plen = static_cast<int32_t>(st->req.prompt_ids.size());
                                if (!st->client_alive.load(std::memory_order_acquire)) continue;
                                if (!st->req.images.empty() || plen <= 0 || plen > 1024 || st->req.sampling.max_tokens <= 0) continue;
                                if (t_sum + plen > max_pack_tokens) continue;
                                const double sc = cfg_.enable_srpt
                                    ? srpt_priority_score(plen, st->enqueued_us, now_us)
                                    : static_cast<double>(i);
                                if (sc < best_sc) { best_sc = sc; pick_idx = i; }
                            }
                            if (pick_idx >= waiting_queue_.size()) break;
                            t_sum += static_cast<int32_t>(waiting_queue_[pick_idx]->req.prompt_ids.size());
                            batch_states.push_back(std::move(waiting_queue_[pick_idx]));
                            waiting_queue_.erase(waiting_queue_.begin() + static_cast<std::ptrdiff_t>(pick_idx));
                        }
                        waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
                    }

                    if (batch_states.size() >= 2u) {
                        std::vector<int32_t> sids;
                        std::vector<BatchPrefillItem> items;
                        sids.reserve(batch_states.size());
                        items.reserve(batch_states.size());
                        for (auto& st : batch_states) {
                            const int32_t sid = alloc_free_slot();
                            if (sid < 0) break;
                            total_admitted_.fetch_add(1, std::memory_order_relaxed);
                            sids.push_back(sid);
                            BatchPrefillItem it;
                            it.slot_id = sid;
                            it.prompt_ids = &st->req.prompt_ids;
                            it.sampling = st->req.sampling;
                            items.push_back(it);
                        }
                        backend_.set_scheduler_load_hint(
                            static_cast<int32_t>(active.size() + items.size() + waiting_count_.load(std::memory_order_relaxed)));
                        const int64_t tb0 = now_steady_us();
                        std::vector<PrefillResult> prs = backend_.prefill_batch(items);
                        const int64_t tb1 = now_steady_us();
                        const double wall_ms = static_cast<double>(std::max<int64_t>(0, tb1 - tb0)) / 1000.0;
                        total_prefill_chunks_.fetch_add(1, std::memory_order_relaxed);

                        for (size_t i = 0; i < items.size(); ++i) {
                            auto& st = batch_states[i];
                            const int32_t sid = sids[i];
                            const int32_t p_len = static_cast<int32_t>(st->req.prompt_ids.size());
                            const PrefillResult pr = (i < prs.size()) ? prs[i] : PrefillResult{};
                            const double pms = (pr.prefill_ms > 0.0) ? pr.prefill_ms : wall_ms;
                            if (!pr.ok) {
                                backend_.free_slot(sid);
                                slot_in_use_[static_cast<size_t>(sid)] = false;
                                {
                                    std::lock_guard<std::mutex> lk(st->mu);
                                    st->error = pr.error;
                                    st->stats.error = pr.error;
                                    st->stats.prompt_tokens = p_len;
                                    st->stats.prefill_ms = pms;
                                    st->stats.finish_reason = "stop";
                                    st->finished.store(true, std::memory_order_release);
                                }
                                st->cv.notify_all();
                                total_completed_.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                promote_prefilled_to_active(
                                    sid, std::move(st), p_len, pr.cached_prefix_tokens, pms, pr.first_token);
                            }
                        }
                        prefill_tokens_spent += std::max<int32_t>(1, t_sum);
                        continue;
                    } else if (batch_states.size() == 1u) {
                        std::lock_guard<std::mutex> lk(queue_mutex_);
                        waiting_queue_.push_front(std::move(batch_states[0]));
                        waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
                    }
                }
            }

            const int64_t now_us = now_steady_us();
            const bool has_free_slot =
                static_cast<int32_t>(active.size() + prefilling.size()) < max_batch_;

            // Find best in-progress chunked prefill by SRPT (shortest remaining tokens)
            size_t best_pf_idx = prefilling.size();
            double best_pf_score = std::numeric_limits<double>::infinity();
            for (size_t i = 0u; i < prefilling.size(); ++i) {
                if (prefilling[i].done) continue;
                const int32_t rem = std::max<int32_t>(1, prefilling[i].prompt_tokens - prefilling[i].chunk_offset);
                const double sc = cfg_.enable_srpt
                                      ? srpt_priority_score(rem, prefilling[i].state->enqueued_us, now_us)
                                      : static_cast<double>(i);
                if (sc < best_pf_score) {
                    best_pf_score = sc;
                    best_pf_idx = i;
                }
            }

            // Check best waiting request by SRPT
            double best_wait_score = std::numeric_limits<double>::infinity();
            const bool has_waiting = has_free_slot && peek_best_waiting_score(now_us, best_wait_score);

            // Decide: admit a new waiting request (if strictly higher SRPT priority than in-progress
            // prefill, or no prefill in progress), OR advance the highest-priority prefilling chunk.
            const bool pick_waiting =
                has_waiting && (best_pf_idx >= prefilling.size() || best_wait_score <= best_pf_score);

            if (pick_waiting) {
                auto next_st = pop_next_waiting_srpt(now_us);
                if (!next_st) break;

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

                const int32_t sid = alloc_free_slot();
                if (sid < 0) {
                    std::lock_guard<std::mutex> lk(queue_mutex_);
                    waiting_queue_.push_front(std::move(next_st));
                    waiting_count_.store(waiting_queue_.size(), std::memory_order_relaxed);
                    break;
                }

                total_admitted_.fetch_add(1, std::memory_order_relaxed);
                const int32_t p_len = static_cast<int32_t>(next_st->req.prompt_ids.size());

                // Chunk long prompts (> prefill_chunk_tokens) whenever backend supports chunking!
                if (backend_chunked && p_len > chunk_sz && next_st->req.images.empty()) {
                    PrefillingSlot ps;
                    ps.slot_id = sid;
                    ps.state = std::move(next_st);
                    ps.prompt_tokens = p_len;
                    ps.chunk_offset = 0;
                    ps.started_us = now_us;
                    prefilling.push_back(std::move(ps));
                    prefilling_slots_count_.store(prefilling.size(), std::memory_order_relaxed);

                    const int32_t spent = step_one_prefill_chunk(prefilling.back());
                    prefill_tokens_spent += spent;

                    if (prefilling.back().done) {
                        prefilling.pop_back();
                        prefilling_slots_count_.store(prefilling.size(), std::memory_order_relaxed);
                    }
                    // Yield right after one long chunk so active decode slots run without stalling
                    // (or if no active slots yet, loop back to check for shorter SRPT arrivals!).
                    break;
                }

                // Short prompt (<= prefill_chunk_tokens) or non-chunked backend: run single prefill
                const int64_t t_pre0 = now_steady_us();
                PrefillResult pr = backend_.prefill_slot(
                    sid, next_st->req.prompt_ids, next_st->req.sampling, next_st->req.images);
                const int64_t t_pre1 = now_steady_us();
                const double prefill_ms = (pr.prefill_ms > 0.0)
                                              ? pr.prefill_ms
                                              : static_cast<double>(std::max<int64_t>(0, t_pre1 - t_pre0)) / 1000.0;
                total_prefill_chunks_.fetch_add(1, std::memory_order_relaxed);

                if (!pr.ok) {
                    std::fprintf(stderr, "[Scheduler] prefill_slot failed (req=%s, slot=%d): %s\n",
                                 next_st->req.request_id.c_str(), sid, pr.error.c_str());
                    std::fflush(stderr);
                    backend_.free_slot(sid);
                    slot_in_use_[static_cast<size_t>(sid)] = false;
                    {
                        std::lock_guard<std::mutex> lk(next_st->mu);
                        next_st->error = pr.error;
                        next_st->stats.error = pr.error;
                        next_st->stats.prompt_tokens = p_len;
                        next_st->stats.prefill_ms = prefill_ms;
                        next_st->stats.finish_reason = "stop";
                        next_st->finished.store(true, std::memory_order_release);
                    }
                    next_st->cv.notify_all();
                    total_completed_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                const int32_t eff_p_len = (pr.effective_prompt_tokens > 0)
                                              ? pr.effective_prompt_tokens
                                              : p_len;
                promote_prefilled_to_active(
                    sid, std::move(next_st), eff_p_len, pr.cached_prefix_tokens, prefill_ms, pr.first_token);
                prefill_tokens_spent += std::max<int32_t>(1, eff_p_len - std::max<int32_t>(0, pr.cached_prefix_tokens));

                // If we already had active decode slots AND spent our prefill budget, interleave decode now!
                if (had_active_before && prefill_tokens_spent >= tick_budget) {
                    break;
                }
            } else if (best_pf_idx < prefilling.size()) {
                // Advance the highest-priority (shortest remaining) chunked prefill by ONE chunk
                const int32_t spent = step_one_prefill_chunk(prefilling[best_pf_idx]);
                prefill_tokens_spent += spent;

                if (prefilling[best_pf_idx].done) {
                    prefilling.erase(prefilling.begin() + static_cast<std::ptrdiff_t>(best_pf_idx));
                    prefilling_slots_count_.store(prefilling.size(), std::memory_order_relaxed);
                }
                // Always yield after one chunk so active decodes run and new short SRPT arrivals can preempt!
                break;
            } else {
                break;
            }
        }

        // 3. If no active decode slots yet:
        //    - if chunked prefills are still running, loop back immediately (checking cancellations + SRPT arrivals)
        //    - else sleep until work arrives or stop() is requested
        if (active.empty()) {
            if (!running_.load(std::memory_order_acquire)) {
                for (auto& ps : prefilling) {
                    cancel_prefilling_slot(ps, "stop", true);
                }
                prefilling.clear();
                prefilling_slots_count_.store(0, std::memory_order_relaxed);
                break;
            }
            if (!prefilling.empty()) {
                continue;
            }
            std::unique_lock<std::mutex> lk(queue_mutex_);
            queue_cv_.wait(lk, [&]() {
                return !waiting_queue_.empty() || !running_.load(std::memory_order_acquire);
            });
            continue;
        }

        // If shutdown was requested while slots are active/prefilling, cancel cleanly and exit
        if (!running_.load(std::memory_order_acquire)) {
            for (auto& ps : prefilling) {
                cancel_prefilling_slot(ps, "stop", true);
            }
            prefilling.clear();
            prefilling_slots_count_.store(0, std::memory_order_relaxed);
            for (auto& slot : active) {
                finish_slot(slot, "stop", true);
            }
            active.clear();
            active_slots_count_.store(0, std::memory_order_relaxed);
            break;
        }

        // 4. Build batched decode descriptors for all B active slots (B = 1..max_batch_, dynamically sized!)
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

            int32_t batch_toks[32];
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

            const bool forced_close = slot.desc.force_close_think;
            int32_t primary_tok = forced_close ? think_end_id : out_ptr->token_id;

            if (accept_round_token(primary_tok) && !forced_close && out_ptr->num_extra_tokens > 0) {
                const int32_t n_extra = std::min<int32_t>(31, out_ptr->num_extra_tokens);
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
