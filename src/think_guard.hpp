#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace chonk {

// ---------------------------------------------------------------------------
// Effort-to-Thinking-Budget Defaults (Verified Nov 28-30 Hibana Think-Guard)
// ---------------------------------------------------------------------------

inline int32_t effort_to_thinking_budget(std::string_view effort) {
    std::string lower;
    lower.reserve(effort.size());
    for (unsigned char c : effort) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lower == "none" || lower == "off" || lower == "disabled") return 0;
    if (lower == "minimal") return 768;
    if (lower == "low")     return 1536;
    if (lower == "medium")  return 3072;
    if (lower == "high")    return 6144;
    if (lower == "xhigh")   return 6144;
    if (lower == "max")     return 8192;
    // Default when unspecified: match Mistral v15 high reasoning effort
    return 6144;
}

// Compute effective thinking token budget:
//   - explicit_budget == 0 => 0 (disabled)
//   - explicit_budget > 0  => explicit_budget
//   - explicit_budget < 0  => effort_to_thinking_budget(effort)
//   - Always capped at floor(0.75 * max_tokens) when max_tokens > 0 (and budget > 0).
inline int32_t compute_effective_thinking_budget(int32_t explicit_budget,
                                                 std::string_view effort,
                                                 int32_t max_tokens) {
    int32_t base = (explicit_budget >= 0)
                       ? explicit_budget
                       : effort_to_thinking_budget(effort);
    if (base <= 0) return 0;
    if (max_tokens > 0) {
        int32_t cap = std::max<int32_t>(1, static_cast<int32_t>(static_cast<double>(max_tokens) * 0.75));
        base = std::min(base, cap);
    }
    return base;
}

enum class GuardTrigger : uint8_t {
    None = 0,
    BudgetSoft1,
    BudgetSoft2,
    BudgetSoft3,
    BudgetHardClose,
    ThinkRepetition,
    VisibleRepetition,
};

struct ThinkGuardAction {
    float think_end_logit_bias = 0.0f;
    bool force_close_think = false;
    bool force_stop = false;
    GuardTrigger trigger = GuardTrigger::None;
};

struct ThinkGuardConfig {
    // Tekken v15 special token IDs
    int32_t think_start_id = 34;       // [THINK]
    int32_t think_end_id   = 35;       // [/THINK]
    int32_t tool_calls_id  = 9;        // [TOOL_CALLS]
    int32_t args_id        = 32;       // [ARGS]
    int32_t eos_id         = 2;        // </s>

    // Effective thinking token budget.
    //   > 0 : enforce soft-landing + hard close at `thinking_budget`
    //   == 0: if `enforce_zero_budget` is true, immediately close [THINK]; else budget disabled
    //   < 0 : budget disabled (repetition guards still active)
    int32_t thinking_budget = 6144;
    bool start_in_thinking = false;
    bool enforce_zero_budget = false;

    // Soft-landing [/THINK] logit bias schedule at 50% / 75% / 92% -> +2.0 / +6.0 / +14.0
    float soft_frac_1 = 0.50f;
    float soft_frac_2 = 0.75f;
    float soft_frac_3 = 0.92f;
    float soft_bias_1 = 2.0f;
    float soft_bias_2 = 6.0f;
    float soft_bias_3 = 14.0f;

    // Thinking repetition detector (`think_rep` -> forces [/THINK] and tightens visible check)
    int32_t think_rep_window = 512;
    int32_t think_rep_min_period = 2;
    int32_t think_rep_max_period = 64;
    int32_t think_rep_repeats = 4;     // K consecutive repeats of period P
    int32_t think_rep_ngram = 16;      // non-contiguous 16-gram K repeats in think window

    // Visible output repetition detector (`visible_rep` -> force_stop, disabled in [TOOL_CALLS])
    // Exact Hibana Nov 28-30 defaults: _LONG_VIS_N=64, K=8; _SHORT_VIS_WIN=256, K=7
    int32_t long_vis_n = 64;
    int32_t long_vis_k = 8;
    int32_t long_vis_k_tight = 4;      // tightened after think_rep fires
    int32_t long_vis_min_stride = 8;   // min token advance between counted long n-gram hits

    int32_t short_vis_win = 256;
    int32_t short_vis_k = 7;
    int32_t short_vis_k_tight = 4;     // tightened after think_rep fires
    int32_t short_vis_min_period = 2;
    int32_t short_vis_max_period = 32;
    int32_t short_vis_ngram = 8;       // non-contiguous 8-gram repeats in 256-tok window
    int32_t single_tok_stutter_k = 32; // consecutive identical single-token threshold (avoids '----' false positives)

    // Optional paragraph-boundary predicate (e.g. token contains "\n\n" or "\n").
    // If empty, soft bias applies steadily across all tokens in each stage.
    // If set, stage 1 (50%) applies at paragraph boundaries, stage 2 (75%) boosts at boundaries
    // with gentle steady pressure between boundaries, and stage 3 (92%) applies steadily!
    std::function<bool(int32_t)> is_paragraph_boundary;
};

// Per-request Think-Guard + Tool-Call-Safe Repetition Loop Guard.
// Zero external dependencies, sub-microsecond per token, deterministic.
class ThinkGuardState {
public:
    ThinkGuardState() = default;
    explicit ThinkGuardState(const ThinkGuardConfig& cfg) : cfg_(cfg) {
        reset(cfg);
    }

    void reset(const ThinkGuardConfig& cfg) {
        cfg_ = cfg;
        in_thinking_ = cfg_.start_in_thinking;
        in_tool_calls_ = false;
        think_tokens_ = 0;
        visible_tokens_ = 0;
        think_rep_triggered_ = false;
        think_closed_by_guard_ = false;
        visible_rep_triggered_ = false;
        think_history_.clear();
        visible_history_.clear();
        long_vis_counts_.clear();
        think_history_.reserve(static_cast<size_t>(std::max(64, cfg_.think_rep_window)));
        visible_history_.reserve(512);
    }

    // Convenience factory from request parameters.
    static ThinkGuardConfig make_config(int32_t explicit_budget,
                                        std::string_view effort,
                                        int32_t max_tokens,
                                        int32_t think_start_id = 34,
                                        int32_t think_end_id = 35,
                                        int32_t tool_calls_id = 9,
                                        int32_t args_id = 32,
                                        int32_t eos_id = 2,
                                        bool start_in_thinking = false,
                                        std::function<bool(int32_t)> boundary_fn = nullptr) {
        ThinkGuardConfig cfg;
        cfg.think_start_id = think_start_id;
        cfg.think_end_id = think_end_id;
        cfg.tool_calls_id = tool_calls_id;
        cfg.args_id = args_id;
        cfg.eos_id = eos_id;
        cfg.start_in_thinking = start_in_thinking;
        cfg.thinking_budget = compute_effective_thinking_budget(explicit_budget, effort, max_tokens);
        cfg.enforce_zero_budget = (cfg.thinking_budget == 0);
        cfg.is_paragraph_boundary = std::move(boundary_fn);
        return cfg;
    }

    // Feed one generated token ID; returns logit-bias / close / stop control action for the NEXT step.
    ThinkGuardAction on_token(int32_t tok) {
        // 1. Control token state transitions
        if (tok == cfg_.eos_id) {
            in_thinking_ = false;
            in_tool_calls_ = false;
            return ThinkGuardAction{};
        }
        if (tok == cfg_.think_start_id) {
            in_thinking_ = true;
            in_tool_calls_ = false;
            if (cfg_.enforce_zero_budget && cfg_.thinking_budget == 0) {
                think_closed_by_guard_ = true;
                return ThinkGuardAction{0.0f, true, false, GuardTrigger::BudgetHardClose};
            }
            return ThinkGuardAction{};
        }
        if (tok == cfg_.think_end_id) {
            in_thinking_ = false;
            return ThinkGuardAction{};
        }
        if (tok == cfg_.tool_calls_id) {
            // Mistral v15 can transition directly from [THINK] or Content into [TOOL_CALLS].
            // Repetition detector is DISABLED inside active [TOOL_CALLS] JSON payloads!
            in_thinking_ = false;
            in_tool_calls_ = true;
            return ThinkGuardAction{};
        }
        if (tok == cfg_.args_id) {
            in_tool_calls_ = true;
            return ThinkGuardAction{};
        }

        // 2. Thinking phase: budget soft-landing + hard close + think_rep
        if (in_thinking_) {
            ++think_tokens_;
            think_history_.push_back(tok);
            const size_t max_think_buf = static_cast<size_t>(std::max(128, cfg_.think_rep_window * 2));
            if (think_history_.size() > max_think_buf) {
                const size_t keep = static_cast<size_t>(std::max(64, cfg_.think_rep_window));
                think_history_.erase(think_history_.begin(),
                                     think_history_.end() - static_cast<std::ptrdiff_t>(keep));
            }

            // Hard budget cap (100%)
            if (cfg_.thinking_budget > 0 && think_tokens_ >= cfg_.thinking_budget) {
                think_closed_by_guard_ = true;
                return ThinkGuardAction{0.0f, true, false, GuardTrigger::BudgetHardClose};
            }
            if (cfg_.enforce_zero_budget && cfg_.thinking_budget == 0) {
                think_closed_by_guard_ = true;
                return ThinkGuardAction{0.0f, true, false, GuardTrigger::BudgetHardClose};
            }

            // Thinking repetition loop check (`think_rep` -> force [/THINK] & tighten visible check)
            if (detect_think_repetition()) {
                think_rep_triggered_ = true;
                think_closed_by_guard_ = true;
                return ThinkGuardAction{0.0f, true, false, GuardTrigger::ThinkRepetition};
            }

            // Soft-landing logit bias schedule (50% / 75% / 92% -> +2.0 / +6.0 / +14.0)
            if (cfg_.thinking_budget > 0) {
                const float frac = static_cast<float>(think_tokens_) /
                                   static_cast<float>(cfg_.thinking_budget);
                const bool has_boundary_fn = static_cast<bool>(cfg_.is_paragraph_boundary);
                const bool at_boundary = !has_boundary_fn || cfg_.is_paragraph_boundary(tok);

                if (frac >= cfg_.soft_frac_3) {
                    // Stage 3 (>= 92%): always apply strong steady bias approaching hard close
                    return ThinkGuardAction{cfg_.soft_bias_3, false, false, GuardTrigger::BudgetSoft3};
                }
                if (frac >= cfg_.soft_frac_2) {
                    // Stage 2 (75%..92%): full +6.0 at boundaries (or steadily when no boundary predicate)
                    float bias = at_boundary ? cfg_.soft_bias_2 : cfg_.soft_bias_1;
                    return ThinkGuardAction{bias, false, false, GuardTrigger::BudgetSoft2};
                }
                if (frac >= cfg_.soft_frac_1) {
                    // Stage 1 (50%..75%): +2.0 at paragraph boundaries (or steadily when no boundary predicate)
                    if (at_boundary) {
                        return ThinkGuardAction{cfg_.soft_bias_1, false, false, GuardTrigger::BudgetSoft1};
                    }
                }
            }
            return ThinkGuardAction{};
        }

        // 3. Tool-call payload phase: repetition guard disabled so JSON arguments never false-trigger
        if (in_tool_calls_) {
            return ThinkGuardAction{};
        }

        // 4. Visible output phase: two-tier repetition detector (`visible_rep` -> force_stop)
        ++visible_tokens_;
        visible_history_.push_back(tok);
        const size_t max_vis_buf = static_cast<size_t>(std::max(cfg_.short_vis_win * 2, cfg_.long_vis_n * 4));
        if (visible_history_.size() > max_vis_buf) {
            const size_t keep = static_cast<size_t>(std::max(cfg_.short_vis_win, cfg_.long_vis_n * 2));
            visible_history_.erase(visible_history_.begin(),
                                   visible_history_.end() - static_cast<std::ptrdiff_t>(keep));
        }

        if (detect_visible_repetition()) {
            visible_rep_triggered_ = true;
            return ThinkGuardAction{0.0f, false, true, GuardTrigger::VisibleRepetition};
        }

        return ThinkGuardAction{};
    }

    // Explicitly transition out of thinking (e.g. if caller forced [/THINK] without re-feeding it).
    void notify_think_closed() { in_thinking_ = false; }

    // Inspection / telemetry getters
    bool in_thinking() const { return in_thinking_; }
    bool in_tool_calls() const { return in_tool_calls_; }
    int32_t think_tokens() const { return think_tokens_; }
    int32_t visible_tokens() const { return visible_tokens_; }
    int32_t thinking_budget() const { return cfg_.thinking_budget; }
    // Maximum thinking tokens that may still be emitted before the hard budget close.
    // INT32_MAX means no cap (not thinking / budget disabled).
    int32_t remaining_think_tokens() const {
        if (!in_thinking_) return std::numeric_limits<int32_t>::max();
        if (cfg_.thinking_budget > 0) {
            return std::max<int32_t>(0, cfg_.thinking_budget - think_tokens_);
        }
        if (cfg_.enforce_zero_budget) return 0;
        return std::numeric_limits<int32_t>::max();
    }
    bool think_rep_triggered() const { return think_rep_triggered_; }
    bool think_closed_by_guard() const { return think_closed_by_guard_; }
    bool visible_rep_triggered() const { return visible_rep_triggered_; }
    const ThinkGuardConfig& config() const { return cfg_; }

private:
    struct LongNgramHit {
        uint64_t hash2 = 0;     // second independent 64-bit hash (128-bit collision resistance)
        int32_t last_pos = -1;  // visible_tokens_ index of last counted occurrence
        int32_t count = 0;
    };

    static std::pair<uint64_t, uint64_t> hash_ngram_128(const int32_t* data, size_t n) {
        uint64_t h1 = 14695981039346656037ULL;
        uint64_t h2 = 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < n; ++i) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(data[i])) + 0x517CC1B727220A95ULL;
            h1 ^= x;
            h1 *= 1099511628211ULL;
            h2 ^= (x * 0xBF58476D1CE4E5B9ULL);
            h2 = (h2 << 13) | (h2 >> 51);
            h2 *= 0x94D049BB133111EBULL;
        }
        h1 ^= h1 >> 33;
        h2 ^= h2 >> 29;
        return {h1, h2};
    }

    // Check if the tail of `hist` ends with `k` consecutive repeats of some period `p` in [min_p, max_p]
    // within at most `max_span` trailing tokens.
    static bool has_tail_cycle(const std::vector<int32_t>& hist,
                               int32_t min_p, int32_t max_p, int32_t k, int32_t max_span) {
        const int32_t len = static_cast<int32_t>(hist.size());
        if (k < 2 || len < min_p * k) return false;
        const int32_t limit_p = std::min(max_p, std::min(len, max_span) / k);
        for (int32_t p = min_p; p <= limit_p; ++p) {
            const int32_t span = p * k;
            const int32_t start = len - span;
            bool match = true;
            for (int32_t i = p; i < span; ++i) {
                if (hist[static_cast<size_t>(start + i)] != hist[static_cast<size_t>(start + i - p)]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    }

    // Check if the trailing `ngram_len` tokens appear >= `k` non-overlapping times
    // inside the last `window_len` tokens of `hist`.
    static bool has_window_ngram_repeat(const std::vector<int32_t>& hist,
                                        int32_t window_len, int32_t ngram_len, int32_t k) {
        const int32_t len = static_cast<int32_t>(hist.size());
        if (ngram_len <= 0 || k < 2 || len < ngram_len * k) return false;
        const int32_t win_start = std::max(0, len - window_len);
        const int32_t tail_start = len - ngram_len;
        if (tail_start < win_start) return false;

        const int32_t* pat = hist.data() + tail_start;
        const int32_t first_tok = pat[0];
        const int32_t last_tok = pat[ngram_len - 1];

        int32_t count = 1; // the trailing occurrence itself
        int32_t pos = tail_start - ngram_len;
        while (pos >= win_start) {
            if (hist[static_cast<size_t>(pos)] == first_tok &&
                hist[static_cast<size_t>(pos + ngram_len - 1)] == last_tok) {
                bool eq = true;
                for (int32_t j = 1; j < ngram_len - 1; ++j) {
                    if (hist[static_cast<size_t>(pos + j)] != pat[j]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    ++count;
                    if (count >= k) return true;
                    pos -= ngram_len; // non-overlapping step
                    continue;
                }
            }
            --pos;
        }
        return false;
    }

    bool detect_think_repetition() const {
        if (has_tail_cycle(think_history_,
                           cfg_.think_rep_min_period,
                           cfg_.think_rep_max_period,
                           cfg_.think_rep_repeats,
                           cfg_.think_rep_window)) {
            return true;
        }
        if (has_window_ngram_repeat(think_history_,
                                    cfg_.think_rep_window,
                                    cfg_.think_rep_ngram,
                                    cfg_.think_rep_repeats)) {
            return true;
        }
        // Also guard against single-token stutter inside thinking
        if (has_tail_cycle(think_history_, 1, 1, cfg_.single_tok_stutter_k, cfg_.think_rep_window)) {
            return true;
        }
        return false;
    }

    bool detect_visible_repetition() {
        const int32_t short_k = think_rep_triggered_ ? cfg_.short_vis_k_tight : cfg_.short_vis_k;
        const int32_t long_k  = think_rep_triggered_ ? cfg_.long_vis_k_tight  : cfg_.long_vis_k;
        const int32_t single_k = think_rep_triggered_
                                     ? std::max(8, cfg_.single_tok_stutter_k / 2)
                                     : cfg_.single_tok_stutter_k;

        // Tier 1: Short-window cycle & n-gram check (_SHORT_VIS_WIN = 256, K = 7 / tight 4)
        if (has_tail_cycle(visible_history_,
                           cfg_.short_vis_min_period,
                           cfg_.short_vis_max_period,
                           short_k,
                           cfg_.short_vis_win)) {
            return true;
        }
        if (has_tail_cycle(visible_history_, 1, 1, single_k, cfg_.short_vis_win)) {
            return true;
        }
        if (has_window_ngram_repeat(visible_history_,
                                    cfg_.short_vis_win,
                                    cfg_.short_vis_ngram,
                                    short_k)) {
            return true;
        }

        // Tier 2: Long n-gram detector (_LONG_VIS_N = 64, K = 8 / tight 4)
        if (cfg_.long_vis_n > 0 && static_cast<int32_t>(visible_history_.size()) >= cfg_.long_vis_n) {
            const size_t n = static_cast<size_t>(cfg_.long_vis_n);
            const int32_t* tail_ptr = visible_history_.data() + (visible_history_.size() - n);
            auto [h1, h2] = hash_ngram_128(tail_ptr, n);
            auto& entry = long_vis_counts_[h1];
            if (entry.count == 0) {
                entry.hash2 = h2;
                entry.last_pos = visible_tokens_;
                entry.count = 1;
            } else if (entry.hash2 == h2) {
                if (visible_tokens_ - entry.last_pos >= cfg_.long_vis_min_stride) {
                    entry.last_pos = visible_tokens_;
                    entry.count += 1;
                    if (entry.count >= long_k) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    ThinkGuardConfig cfg_;
    bool in_thinking_ = false;
    bool in_tool_calls_ = false;
    int32_t think_tokens_ = 0;
    int32_t visible_tokens_ = 0;
    bool think_rep_triggered_ = false;
    bool think_closed_by_guard_ = false;
    bool visible_rep_triggered_ = false;

    std::vector<int32_t> think_history_;
    std::vector<int32_t> visible_history_;
    std::unordered_map<uint64_t, LongNgramHit> long_vis_counts_;
};

} // namespace chonk
