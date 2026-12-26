#include "../src/scheduler.hpp"
#include "../src/json_min.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

// Deterministic CPU mock backend implementing IBatchBackend for continuous batching stress tests.
class MockBatchBackend : public IBatchBackend {
public:
    struct SlotPlan {
        std::vector<int32_t> tokens_to_emit; // sequence emitted starting from prefill first_token
        size_t cursor = 0;
        bool in_use = false;
        std::vector<int32_t> prompt;
    };

    explicit MockBatchBackend(int32_t max_batch = 4, int step_delay_us = 200)
        : max_batch_(max_batch), step_delay_us_(step_delay_us), slots_(static_cast<size_t>(max_batch)) {}

    void set_plan_for_seed(int64_t seed, std::vector<int32_t> seq) {
        std::lock_guard<std::mutex> lk(mu_);
        plans_by_seed_[seed] = std::move(seq);
    }

    static constexpr size_t kImageExtraTokens = 200;

    int32_t max_batch_size() const override { return max_batch_; }

    PrefillResult prefill_slot(int32_t slot_id,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams& sampling,
                               const std::vector<ImageAttachment>& images) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto& s = slots_[static_cast<size_t>(slot_id)];
        s.in_use = true;
        s.cursor = 0;
        s.prompt = prompt_ids;

        // Simulate prefix-cache lookup against last cached prompt
        int32_t cached = 0;
        if (!last_cached_prompt_.empty()) {
            size_t lim = std::min(last_cached_prompt_.size(), prompt_ids.size());
            while (static_cast<size_t>(cached) < lim &&
                   last_cached_prompt_[static_cast<size_t>(cached)] == prompt_ids[static_cast<size_t>(cached)]) {
                ++cached;
            }
        }
        last_cached_prompt_ = prompt_ids;

        auto it = plans_by_seed_.find(sampling.seed);
        if (it != plans_by_seed_.end()) {
            s.tokens_to_emit = it->second;
        } else {
            // Default deterministic plan derived from seed: 10 unique tokens + EOS
            s.tokens_to_emit.clear();
            int32_t base = static_cast<int32_t>(10000 + (sampling.seed > 0 ? sampling.seed * 100 : 0));
            for (int i = 0; i < 10; ++i) s.tokens_to_emit.push_back(base + i);
            s.tokens_to_emit.push_back(2); // EOS
        }

        PrefillResult pr;
        pr.cached_prefix_tokens = cached;
        pr.prefill_ms = 1.0;
        pr.first_token = s.tokens_to_emit.empty() ? 2 : s.tokens_to_emit[s.cursor++];
        // Like the GPU backend: every image grows the prompt once its placeholder is expanded.
        if (!images.empty()) {
            pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size() + images.size() * kImageExtraTokens);
        }
        pr.ok = true;
        ++prefill_calls_;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        if (step_delay_us_ > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(step_delay_us_));
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (fail_at_step_ > 0 && ++step_calls_ >= fail_at_step_) {
            throw std::runtime_error("Paged KV pool exhausted (test)");
        }
        const int32_t b = static_cast<int32_t>(active_slots.size());
        if (b > peak_batch_) peak_batch_ = b;
        batch_sizes_seen_.push_back(b);

        std::vector<BatchStepOutput> outs;
        outs.reserve(active_slots.size());
        for (const auto& desc : active_slots) {
            kv_pos_seen_.push_back(desc.kv_pos);
            if (desc.think_end_logit_bias > 0.0f) {
                biases_seen_.push_back(desc.think_end_logit_bias);
            }
            if (desc.force_close_think) {
                ++force_close_seen_;
            }
            auto& s = slots_[static_cast<size_t>(desc.slot_id)];
            BatchStepOutput o;
            o.slot_id = desc.slot_id;
            if (s.cursor < s.tokens_to_emit.size()) {
                o.token_id = s.tokens_to_emit[s.cursor++];
            } else {
                o.token_id = 2; // EOS
            }
            outs.push_back(o);
        }
        return outs;
    }

    void fail_at_step(int32_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        fail_at_step_ = n;
        step_calls_ = 0;
    }

    void free_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[static_cast<size_t>(slot_id)].in_use = false;
        ++free_calls_;
    }

    int32_t peak_batch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return peak_batch_;
    }
    int32_t free_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return free_calls_;
    }
    int32_t prefill_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return prefill_calls_;
    }
    int32_t active_in_backend() const {
        std::lock_guard<std::mutex> lk(mu_);
        int32_t n = 0;
        for (const auto& s : slots_) if (s.in_use) ++n;
        return n;
    }
    std::vector<float> biases_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return biases_seen_;
    }
    std::vector<int32_t> kv_pos_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return kv_pos_seen_;
    }
    int32_t force_close_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return force_close_seen_;
    }

private:
    int32_t max_batch_;
    int step_delay_us_;
    mutable std::mutex mu_;
    std::vector<SlotPlan> slots_;
    std::unordered_map<int64_t, std::vector<int32_t>> plans_by_seed_;
    std::vector<int32_t> last_cached_prompt_;
    int32_t peak_batch_ = 0;
    int32_t prefill_calls_ = 0;
    int32_t free_calls_ = 0;
    int32_t force_close_seen_ = 0;
    int32_t fail_at_step_ = -1;
    int32_t step_calls_ = 0;
    std::vector<int32_t> batch_sizes_seen_;
    std::vector<float> biases_seen_;
    std::vector<int32_t> kv_pos_seen_;
};

// Mock backend that emits a multi-token speculative round every step and ignores
// remaining_think_tokens (tests the scheduler's defensive budget clamp + forced [/THINK]).
class MultiTokenThinkMockBackend : public IBatchBackend {
public:
    int32_t max_batch_size() const override { return 1; }

    PrefillResult prefill_slot(int32_t slot_id,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams& sampling,
                               const std::vector<ImageAttachment>&) override {
        (void)slot_id; (void)prompt_ids; (void)sampling;
        PrefillResult pr;
        pr.first_token = 34; // [THINK]
        pr.prompt_tokens = 4;
        pr.ok = true;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        std::lock_guard<std::mutex> lk(mu_);
        const SlotDescriptor& d = active_slots[0];
        last_tokens_.push_back(d.last_token);
        force_flags_.push_back(d.force_close_think);
        remaining_seen_.push_back(d.remaining_think_tokens);
        BatchStepOutput o;
        o.slot_id = d.slot_id;
        o.token_id = next_base_++;
        o.num_extra_tokens = 10;
        for (int i = 0; i < 10; ++i) o.extra_tokens[i] = next_base_++;
        return {o};
    }

    void free_slot(int32_t) override {}
    std::vector<int32_t> last_tokens() const { std::lock_guard<std::mutex> lk(mu_); return last_tokens_; }
    std::vector<bool> force_flags() const { std::lock_guard<std::mutex> lk(mu_); return force_flags_; }
    std::vector<int32_t> remaining_seen() const { std::lock_guard<std::mutex> lk(mu_); return remaining_seen_; }

private:
    mutable std::mutex mu_;
    int32_t next_base_ = 5000;
    std::vector<int32_t> last_tokens_;
    std::vector<bool> force_flags_;
    std::vector<int32_t> remaining_seen_;
};

// Mock backend for ThinkRep: emits 1+4 token rounds with a repeating phrase so the
// think_rep guard can fire at any round position (primary or extra).
class ThinkRepMockBackend : public IBatchBackend {
public:
    int shift = 0;
    int n = 0;
    std::vector<int32_t> fed;
    std::mutex mu;
    int32_t next_tok() {
        int k = n++;
        return k < shift ? 6000 + k : 5000 + (k - shift) % 10;
    }
    int32_t max_batch_size() const override { return 1; }
    PrefillResult prefill_slot(int32_t, const std::vector<int32_t>&, const SamplingParams&,
                               const std::vector<ImageAttachment>&) override {
        PrefillResult p; p.first_token = 34; p.prompt_tokens = 4; p.ok = true; return p;
    }
    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& s) override {
        std::lock_guard<std::mutex> lk(mu);
        fed.push_back(s[0].last_token);
        BatchStepOutput o; o.slot_id = s[0].slot_id; o.token_id = next_tok(); o.num_extra_tokens = 4;
        for (int i = 0; i < 4; ++i) o.extra_tokens[i] = next_tok();
        return {o};
    }
    void free_slot(int32_t) override {}
};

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

int main(int argc, char** argv) {
    const std::string tekken_path =
        (argc > 1) ? std::string(argv[1]) : std::string("../meta/tekken.json");
    // 1. 4 concurrent streaming requests (MAX_BATCH = 4) + prefix cache reuse
    {
        MockBatchBackend backend(4, 1500); // 1.5 ms/step so all 4 overlap cleanly in step_batch!
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        constexpr int kNumReqs = 4;
        std::vector<std::vector<int32_t>> expected(kNumReqs);
        std::vector<std::vector<int32_t>> received(kNumReqs);
        std::vector<GenerationStats> stats(kNumReqs);

        for (int i = 0; i < kNumReqs; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < 15; ++t) plan.push_back(2000 + i * 100 + t);
            expected[i] = plan;
            plan.push_back(2); // EOS
            backend.set_plan_for_seed(100 + i, plan);
        }

        std::vector<std::thread> clients;
        for (int i = 0; i < kNumReqs; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "req-" + std::to_string(i);
                // Shared 8-token prefix so requests 1..3 exercise prefix cache!
                req.prompt_ids = {1, 17, 1001, 1002, 1003, 1004, 18, 3, 1100 + i, 4};
                req.sampling.seed = 100 + i;
                req.sampling.max_tokens = 64;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received[i].push_back(tok);
                    return true;
                }, stats[i]);
            });
        }
        for (auto& th : clients) th.join();

        auto sst = sched.stats();
        CHECK(backend.peak_batch() == 4);
        CHECK(sst.max_concurrent_batch_observed == 4);
        CHECK(sst.total_completed == 4);
        CHECK(sst.total_cached_prefix_tokens >= 24); // at least 3 * 8 shared prefix tokens!
        CHECK(backend.active_in_backend() == 0);
        CHECK(backend.prefill_calls() == backend.free_calls());
        for (int i = 0; i < kNumReqs; ++i) {
            CHECK(received[i] == expected[i]);
            CHECK(stats[i].completion_tokens == 15);
            CHECK(stats[i].finish_reason == "stop");
        }
        sched.stop();
        std::printf("[PASS] 4 concurrent streaming requests (peak batch=4, exact token fidelity, prefix cache=%llu)\n",
                    static_cast<unsigned long long>(sst.total_cached_prefix_tokens));
    }

    // 1b. Image prompts: decode starts at the expanded prompt length, text prompts at prompt_ids.size()
    for (const size_t n_img : {size_t{0}, size_t{1}, size_t{2}}) {
        MockBatchBackend backend(1, 0);
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();
        backend.set_plan_for_seed(7, {2000, 2001, 2002, 2});
        ScheduledRequest req;
        req.request_id = "req-img";
        req.prompt_ids = {1, 3, 10, 13, 1001, 4};
        req.images.resize(n_img);
        req.sampling.seed = 7;
        req.sampling.max_tokens = 16;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
        sched.stop();
        const int32_t want = static_cast<int32_t>(6 + n_img * MockBatchBackend::kImageExtraTokens);
        const auto pos = backend.kv_pos_seen();
        CHECK(pos.size() == 3);
        for (size_t i = 0; i < pos.size(); ++i) CHECK(pos[i] == want + static_cast<int32_t>(i));
        CHECK(st.prompt_tokens == want);
    }
    std::printf("[PASS] Decode position follows the expanded length of image prompts\n");

    // 2. Interleaved admission & completion: 8 queued requests (mix of short & long) on MAX_BATCH=4
    {
        MockBatchBackend backend(4, 300);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        constexpr int kTotal = 8;
        const int lengths[kTotal] = {4, 24, 5, 22, 6, 18, 3, 12};
        std::vector<std::vector<int32_t>> expected(kTotal);
        std::vector<std::vector<int32_t>> received(kTotal);
        std::vector<GenerationStats> stats(kTotal);

        for (int i = 0; i < kTotal; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < lengths[i]; ++t) plan.push_back(3000 + i * 100 + t);
            expected[i] = plan;
            plan.push_back(2);
            backend.set_plan_for_seed(200 + i, plan);
        }

        // Submit all 8 concurrently
        std::vector<std::thread> clients;
        for (int i = 0; i < kTotal; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "interleaved-" + std::to_string(i);
                req.prompt_ids = {1, 3, 1500 + i, 4};
                req.sampling.seed = 200 + i;
                req.sampling.max_tokens = 64;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received[i].push_back(tok);
                    return true;
                }, stats[i]);
            });
        }
        for (auto& th : clients) th.join();

        auto sst = sched.stats();
        CHECK(sst.total_admitted == kTotal);
        CHECK(sst.total_completed == kTotal);
        CHECK(sst.max_concurrent_batch_observed == 4);
        CHECK(backend.active_in_backend() == 0);
        for (int i = 0; i < kTotal; ++i) {
            CHECK(received[i] == expected[i]);
            CHECK(stats[i].completion_tokens == lengths[i]);
        }
        sched.stop();
        std::printf("[PASS] Interleaved admission & completion (8 mixed short/long requests on MAX_BATCH=4)\n");
    }

    // 3. Mid-stream cancellation frees slot cleanly without disrupting peer slots
    {
        MockBatchBackend backend(4, 1000);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        // Request 0: long 100-token stream that client cancels after 3 tokens
        {
            std::vector<int32_t> plan;
            for (int t = 0; t < 100; ++t) plan.push_back(4000 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(300, plan);
        }
        // Requests 1..3: normal 12-token streams that run to completion
        for (int i = 1; i <= 3; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < 12; ++t) plan.push_back(4000 + i * 200 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(300 + i, plan);
        }

        std::atomic<int> r0_got{0};
        std::vector<int> peer_counts(4, 0);
        std::vector<std::thread> clients;

        clients.emplace_back([&]() {
            ScheduledRequest req;
            req.request_id = "cancel-me";
            req.prompt_ids = {1, 3, 1200, 4};
            req.sampling.seed = 300;
            req.sampling.max_tokens = 128;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [&](int32_t /*tok*/) {
                int c = r0_got.fetch_add(1) + 1;
                return c < 3; // disconnect immediately after 3rd token!
            }, st);
        });

        for (int i = 1; i <= 3; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "peer-" + std::to_string(i);
                req.prompt_ids = {1, 3, 1200 + i, 4};
                req.sampling.seed = 300 + i;
                req.sampling.max_tokens = 64;
                GenerationStats st;
                sched.submit_and_stream(std::move(req), [&](int32_t /*tok*/) {
                    peer_counts[i] += 1;
                    return true;
                }, st);
            });
        }
        for (auto& th : clients) th.join();

        // Wait briefly for scheduler to reap cancelled slot if still finishing step
        for (int wait = 0; wait < 100 && backend.active_in_backend() > 0; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        auto sst = sched.stats();
        CHECK(r0_got.load() == 3);
        CHECK(sst.total_cancelled == 1);
        CHECK(sst.total_completed == 3);
        CHECK(backend.active_in_backend() == 0);
        for (int i = 1; i <= 3; ++i) CHECK(peer_counts[i] == 12);
        sched.stop();
        std::printf("[PASS] Mid-stream client cancellation freed slot immediately; 3 peer streams finished 100%%\n");
    }

    // 4. Think-Guard soft-landing bias + hard close + visible repetition stop inside scheduler
    {
        MockBatchBackend backend(4, 100);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        cfg.enable_think_guard = true;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        // Request A: enters [THINK], never emits [/THINK] on its own; budget=20 ->
        // should see soft bias (+2/+6/+14) then forced [/THINK] (35), then emits visible text + EOS!
        {
            std::vector<int32_t> plan;
            plan.push_back(34); // [THINK]
            for (int t = 0; t < 25; ++t) plan.push_back(5000 + t);
            plan.push_back(2);  // EOS
            backend.set_plan_for_seed(401, plan);
        }

        ScheduledRequest reqA;
        reqA.request_id = "tg-budget";
        reqA.prompt_ids = {1, 3, 1300, 4};
        reqA.sampling.seed = 401;
        reqA.sampling.max_tokens = 100;
        reqA.sampling.thinking_budget = 20;

        std::vector<int32_t> outA;
        GenerationStats stA;
        sched.submit_and_stream(std::move(reqA), [&](int32_t tok) {
            outA.push_back(tok);
            return true;
        }, stA);

        CHECK(stA.think_guard_closed);
        CHECK(backend.force_close_seen() >= 1);
        bool saw_forced_think_end = false;
        for (int32_t t : outA) {
            if (t == 35) saw_forced_think_end = true;
        }
        CHECK(saw_forced_think_end);
        auto biases = backend.biases_seen();
        bool saw2 = false, saw6 = false, saw14 = false;
        for (float b : biases) {
            if (b > 1.9f && b < 2.1f) saw2 = true;
            if (b > 5.9f && b < 6.1f) saw6 = true;
            if (b > 13.9f && b < 14.1f) saw14 = true;
        }
        CHECK(saw2 && saw6 && saw14);

        // Request B: infinite visible repetition loop (5-token cycle x 20) -> stopped by ThinkGuard!
        {
            std::vector<int32_t> plan;
            for (int rep = 0; rep < 20; ++rep) {
                for (int t = 0; t < 5; ++t) plan.push_back(6000 + t);
            }
            plan.push_back(2);
            backend.set_plan_for_seed(402, plan);
        }

        ScheduledRequest reqB;
        reqB.request_id = "tg-rep";
        reqB.prompt_ids = {1, 3, 1301, 4};
        reqB.sampling.seed = 402;
        reqB.sampling.max_tokens = 200;
        reqB.sampling.thinking_budget = 4096;

        std::vector<int32_t> outB;
        GenerationStats stB;
        sched.submit_and_stream(std::move(reqB), [&](int32_t tok) {
            outB.push_back(tok);
            return true;
        }, stB);

        CHECK(stB.rep_guard_stopped);
        CHECK(outB.size() == 35); // stopped at exact K=7 * 5 = 35 tokens!
        CHECK(stB.finish_reason == "stop");

        auto sst = sched.stats();
        CHECK(sst.total_think_guard_closes >= 1);
        CHECK(sst.total_rep_guard_stops >= 1);
        sched.stop();
        std::printf("[PASS] Scheduler Think-Guard integration (soft bias +2/+6/+14, forced [/THINK], visible_rep stop)\n");
    }

    // 4b. Issue #10 regression: a multi-token round must not cross the thinking budget.
    //     With budget=5, the round emits primary + 10 extras; scheduler must stop at 5
    //     thinking tokens, then force [/THINK] in its own step, then feed [/THINK] back.
    {
        MultiTokenThinkMockBackend backend;
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.enable_think_guard = true;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        ScheduledRequest req;
        req.request_id = "tg-multitoken-budget";
        req.prompt_ids = {1, 3, 1300, 4};
        req.sampling.seed = 501;
        req.sampling.max_tokens = 100;
        req.sampling.thinking_budget = 5;

        std::vector<int32_t> out;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [&](int32_t tok) {
            out.push_back(tok);
            if (tok == 35) return false; // stop right after forced [/THINK]
            return true;
        }, st);
        sched.stop();

        CHECK(st.think_guard_closed);
        // [THINK] + 5 reasoning tokens + forced [/THINK], no leaked reasoning after it.
        CHECK(out.size() == 7);
        CHECK(out[0] == 34);
        for (int i = 1; i <= 5; ++i) CHECK(out[i] == 4999 + i);
        CHECK(out[6] == 35);
        auto ff = backend.force_flags();
        bool saw_force = false;
        for (bool f : ff) saw_force = saw_force || f;
        CHECK(saw_force);
        // After [/THINK] is emitted, it is the next token fed to the backend.
        auto lt = backend.last_tokens();
        bool fed_think_end = false;
        for (int32_t t : lt) if (t == 35) { fed_think_end = true; break; }
        CHECK(fed_think_end);

        // Tight budget=1: primary token itself reaches the budget; all extras must be
        // discarded and the following round must be the forced [/THINK].
        {
            MultiTokenThinkMockBackend backend1;
            ContinuousBatchScheduler sched1(backend1, cfg);
            sched1.start();
            ScheduledRequest req1;
            req1.request_id = "tg-multitoken-budget-1";
            req1.prompt_ids = {1, 3, 1300, 4};
            req1.sampling.seed = 502;
            req1.sampling.max_tokens = 100;
            req1.sampling.thinking_budget = 1;
            std::vector<int32_t> out1;
            GenerationStats st1;
            sched1.submit_and_stream(std::move(req1), [&](int32_t tok) {
                out1.push_back(tok);
                if (tok == 35) return false;
                return true;
            }, st1);
            sched1.stop();
            CHECK(out1.size() == 3);
            CHECK(out1[0] == 34);
            CHECK(out1[1] == 5000);
            CHECK(out1[2] == 35);
        }
        std::printf("[PASS] Issue #10: multi-token round capped at thinking budget, [/THINK] in own round\n");
    }

    // 4c. Think-repetition guard fires on primary or any extra of a multi-token round:
    //     committed extras stay in reasoning and [/THINK] is fed to the backend.
    {
        int bad = 0;
        for (int shift = 0; shift < 5; ++shift) {
            ThinkRepMockBackend b; b.shift = shift;
            SchedulerConfig cfg; cfg.max_batch = 1; cfg.enable_think_guard = true;
            ContinuousBatchScheduler sched(b, cfg);
            sched.start();
            ScheduledRequest r; r.request_id = "rep"; r.prompt_ids = {1, 3, 1300, 4};
            r.sampling.seed = 1; r.sampling.max_tokens = 4000; r.sampling.thinking_budget = 1000;
            std::vector<int32_t> out; GenerationStats st;
            int close = -1;
            sched.submit_and_stream(std::move(r), [&](int32_t t) {
                out.push_back(t);
                if (t == 35 && close < 0) close = int(out.size()) - 1;
                return !(close >= 0 && int(out.size()) > close + 8);
            }, st);
            sched.stop();
            bool fed = false;
            for (int32_t t : b.fed) fed = fed || t == 35;
            if (close < 0 || !fed) ++bad;
            std::printf("  think_rep shift=%d: close_at=%d, fed_think_end=%s\n",
                        shift, close, fed ? "yes" : "NO");
        }
        CHECK(bad == 0);
        std::printf("[PASS] Think-repetition guard round feeds [/THINK] from primary and every extra position\n");
    }

    // 5. End-to-end HttpServer + ContinuousBatchScheduler: 4 concurrent HTTP/SSE clients batched at B=4!
    {
        TekkenTokenizer tok;
        std::string err;
        CHECK(tok.load(tekken_path, &err));

        MockBatchBackend backend(4, 2000); // 2 ms/step so all 4 HTTP clients overlap in step_batch!
        for (int i = 0; i < 4; ++i) {
            std::vector<int32_t> plan;
            plan.push_back(tok.special().think);
            tok.encode_into("Plan " + std::to_string(i), plan);
            plan.push_back(tok.special().think_end);
            tok.encode_into("Reply " + std::to_string(i), plan);
            plan.push_back(tok.special().tool_calls);
            tok.encode_into("ping", plan);
            plan.push_back(tok.special().args);
            tok.encode_into("{\"id\":" + std::to_string(i) + "}", plan);
            plan.push_back(tok.special().eos);
            backend.set_plan_for_seed(500 + i, plan);
        }

        SchedulerConfig scfg;
        scfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, scfg);
        sched.start();

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        HttpServer srv(hcfg, tok, sched);
        int port = srv.start(&err);
        CHECK(port > 0);

        std::atomic<int> ok_clients{0};
        std::vector<std::thread> clients;
        for (int i = 0; i < 4; ++i) {
            clients.emplace_back([&, i]() {
                const std::string body =
                    "{\"model\":\"m\",\"stream\":true,\"seed\":" + std::to_string(500 + i) +
                    ",\"stream_options\":{\"include_usage\":true},"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"Hello " + std::to_string(i) + "\"}]}";
                std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                  "Content-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\n\r\n" + body;
                auto r = raw_http_call(port, req);
                if (r.find("200 OK") != std::string::npos &&
                    r.find("\"reasoning_content\"") != std::string::npos &&
                    r.find("\"tool_calls\"") != std::string::npos &&
                    r.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
                    r.find("\"choices\":[],\"usage\":") != std::string::npos &&
                    r.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_clients.fetch_add(1);
                }
            });
        }
        for (auto& th : clients) th.join();

        CHECK(ok_clients.load() == 4);
        CHECK(backend.peak_batch() == 4);
        CHECK(sched.stats().max_concurrent_batch_observed == 4);
        CHECK(backend.active_in_backend() == 0);
        srv.stop();
        sched.stop();
        std::printf("[PASS] End-to-end HttpServer + ContinuousBatchScheduler (4 concurrent HTTP/SSE clients -> peak B=4!)\n");
    }

    // 9. A KV/GPU exception inside step_batch must fail the request, not abort the process (#3).
    {
        MockBatchBackend backend(2, 0);
        SchedulerConfig cfg;
        cfg.max_batch = 2;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        backend.set_plan_for_seed(900, std::vector<int32_t>(200, 42));
        backend.fail_at_step(2);

        ScheduledRequest req;
        req.request_id = "kv-abort";
        req.prompt_ids = {1, 2, 3};
        req.sampling.seed = 900;
        req.sampling.max_tokens = 100;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
        CHECK(!st.error.empty());
        CHECK(st.finish_reason == "error");

        // The scheduler thread survived: a fresh request still completes.
        backend.fail_at_step(-1);
        backend.set_plan_for_seed(901, std::vector<int32_t>{5, 6, 7, 2});
        ScheduledRequest req2;
        req2.request_id = "after-kv-error";
        req2.prompt_ids = {1, 2, 3};
        req2.sampling.seed = 901;
        req2.sampling.max_tokens = 10;
        GenerationStats st2;
        sched.submit_and_stream(std::move(req2), [](int32_t) { return true; }, st2);
        CHECK(st2.error.empty());
        CHECK(st2.completion_tokens > 0);
        sched.stop();
        std::printf("[PASS] step_batch exception fails the request and keeps the scheduler alive (#3)\n");
    }

    std::printf("ALL CONTINUOUS BATCHING SCHEDULER TESTS PASSED!\n");
    return 0;
}
