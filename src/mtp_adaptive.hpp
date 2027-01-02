#pragma once

#include "env_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace chonk {

inline int default_mtp_adapt_max_batch() {
    const char* e = std::getenv("SPARK_MTP_ADAPT_MAX_BATCH");
    if (!e || !*e) return 8;
    const int v = std::atoi(e);
    return std::max(1, std::min(32, v));
}

struct MtpAdaptiveConfig {
    float alpha = 0.25f;        // EMA smoothing factor for per-slot draft acceptance
    float k2_threshold = 0.30f; // accepted-fraction EMA to allow depth >= 2
    float k3_threshold = 0.55f; // accepted-fraction EMA to allow depth >= 3
    int max_k = 3;              // engine-supported batched MTP draft depth cap
    int max_raise_batch = default_mtp_adapt_max_batch(); // B<=8 may raise above base_k (SPARK_MTP_ADAPT_MAX_BATCH)
    int max_raise_step = 1;     // raise above base_k by at most +1 (e.g. B=4 base 2 -> max 3, B=8 base 1 -> max 2)
};

struct MtpAcceptanceEma {
    float ema = 0.0f;
    bool valid = false;

    void reset() {
        ema = 0.0f;
        valid = false;
    }

    // observed_fraction = accepted_drafts / proposed_drafts in [0, 1].
    void update(float observed_fraction, float alpha = 0.25f) {
        const float obs = std::clamp(observed_fraction, 0.0f, 1.0f);
        if (!valid) {
            ema = obs;
            valid = true;
        } else {
            ema += alpha * (obs - ema);
        }
    }
};

inline int mtp_desired_k(float ema, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    if (cap <= 1) return 1;
    if (ema >= cfg.k3_threshold) return std::min(3, cap);
    if (ema >= cfg.k2_threshold) return std::min(2, cap);
    return 1;
}

// Uniform batched verify width decision.
// Every active slot proposes a desired depth from its EMA; slots without EMA yet anchor at
// the tuned default base_k so startup behavior matches the fixed-depth path. Shortest-slot
// gating takes the minimum proposed depth across active slots:
//   - lowering below base_k is always allowed (saves wasted verify rows on low-EMA slots);
//   - raising above base_k is allowed only for B <= max_raise_batch (4) and by at most
//     max_raise_step (+1), because B>=5 default k=1 is already bandwidth-tuned and raising
//     there regressed batched throughput.
inline int choose_batched_mtp_k(const float* slot_emas, const bool* slot_valid, int B,
                                int base_k, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    const int anchor = std::max(1, std::min(base_k, cap));
    if (B <= 1) return anchor;
    const int raise_cap = (B <= cfg.max_raise_batch)
                              ? std::min(cap, anchor + std::max(0, cfg.max_raise_step))
                              : anchor;
    int k = raise_cap;
    for (int b = 0; b < B; ++b) {
        int desired = anchor;
        if (slot_valid != nullptr && slot_valid[b] && slot_emas != nullptr) {
            desired = mtp_desired_k(slot_emas[b], raise_cap, cfg);
        }
        desired = std::max(1, std::min(desired, raise_cap));
        k = std::min(k, desired);
    }
    return std::max(1, std::min(k, raise_cap));
}

// ============================================================================
// V11 Unified Renewal-Reward Dual-Drafter (EAGLE-3 DynMorph <-> DFlash2) &
// Zero-Cold-Capture Adaptive Block Size B in {8, 12, 16} Router (0.0000 KL!)
// ============================================================================
struct DualDrafterState {
    bool  prefer_dflash = false;
    int   dflash_cur_block = 8;
    float dflash_ema_acc = 4.0f;
    float eagle_ema_acc = 2.5f;
    int   dflash_cooldown = 0;
    int   dflash_low_streak = 0;
    int   dflash_marginal_streak = 0;
    int   dflash_rounds_in_burst = 0;
    int   dflash_total_rounds = 0;
    int   eagle_high_streak = 0;
    int   dflash_probe_rounds = 0;
    int   dflash_probe_acc = 0;
    bool  dflash_json_burst = false;

    void reset(bool start_dflash = false, int df_B_cfg = 16) {
        prefer_dflash = start_dflash;
        dflash_cur_block = std::min(8, std::max(2, df_B_cfg));
        dflash_ema_acc = 4.0f;
        eagle_ema_acc = 2.5f;
        dflash_cooldown = 0;
        dflash_low_streak = 0;
        dflash_marginal_streak = 0;
        dflash_rounds_in_burst = 0;
        dflash_total_rounds = 0;
        eagle_high_streak = 0;
        dflash_probe_rounds = 0;
        dflash_probe_acc = 0;
        dflash_json_burst = false;
    }
};

// Quantize DFlash2 verify block size to prewarmed buckets {8, 12, 16} (or {4, 6, 8, 12, 16}
// when allow_lean_buckets == true for V12 EVICT; never clamping to arbitrary max_rem like
// 7, 9, 11, 13, 15 which would trigger cold CUDA graph captures; caller's
// n_emit = std::min(n_acc + 1, max_rem) truncates and rolls back GDP cleanly).
// Only clamps to kv_avail + 1 at the absolute end of max_seq_len.
// Returns 0 when max_rem < 2 or kv_avail < 1 or df_B_cfg < 2 (fall back to M=1).
inline int quantize_dflash_block(int target_B, int df_B_cfg, int max_rem, int kv_avail,
                                 bool fixed_block = false, bool allow_lean_buckets = false) {
    if (max_rem < 2 || kv_avail < 1 || df_B_cfg < 2) return 0;
    int b = df_B_cfg;
    if (!fixed_block) {
        if (allow_lean_buckets && df_B_cfg >= 4) {
            if (target_B >= 16 && df_B_cfg >= 16) {
                b = 16;
            } else if (target_B >= 12 && df_B_cfg >= 12) {
                b = 12;
            } else if (target_B >= 8 && df_B_cfg >= 8) {
                b = 8;
            } else if (target_B >= 6 && df_B_cfg >= 6) {
                b = 6;
            } else {
                b = 4;
            }
            if (max_rem <= 4) {
                b = 4;
            } else if (max_rem <= 6 && b > 6) {
                b = 6;
            } else if (max_rem <= 8 && b > 8) {
                b = 8;
            } else if (max_rem <= 12 && b > 12) {
                b = 12;
            }
        } else if (df_B_cfg >= 8) {
            if (target_B >= 16 && df_B_cfg >= 16) {
                b = 16;
            } else if (target_B >= 12 && df_B_cfg >= 12) {
                b = 12;
            } else {
                b = 8;
            }
            // Step down only to smaller prewarmed buckets when max_rem fits cleanly inside them.
            if (max_rem <= 8) {
                b = 8;
            } else if (max_rem <= 12 && b > 12) {
                b = 12;
            }
        }
    }
    b = std::min({b, df_B_cfg, kv_avail + 1});
    return (b >= 2) ? b : 0;
}

// Uncensored confidence-gated EMA + adaptive B in {8, 12, 16} bucket update.
// Returns fwd_e used for blending and demotion checks.
inline float dflash_update_adaptive_block(
    int n_acc, int df_B, int df_B_cfg,
    float e_acc, float tail_surv, float e_acc_proj15,
    float& dflash_ema_acc, int& dflash_cur_block) {
    const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
    float obs_eff = static_cast<float>(n_acc);
    if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
        obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
    }
    dflash_ema_acc = 0.60f * dflash_ema_acc + 0.40f * obs_eff;
    const float blend_e = (fwd_e > 0.0f)
                              ? (0.55f * dflash_ema_acc + 0.45f * fwd_e)
                              : dflash_ema_acc;
    if (df_B_cfg >= 16 && (n_acc >= 10 || (n_acc >= 7 && tail_surv >= 0.30f) || blend_e >= 6.8f)) {
        dflash_cur_block = 16;
    } else if (df_B_cfg >= 12 && (n_acc >= 7 || (n_acc >= 5 && tail_surv >= 0.25f) || blend_e >= 5.0f)) {
        dflash_cur_block = 12;
    } else {
        dflash_cur_block = std::min(8, df_B_cfg);
    }
    return fwd_e;
}

// Update dual-drafter state after a DFlash2 verify round.
// Returns true iff DFlash2 should demote cleanly to EAGLE-3 DynMorph.
inline bool dual_drafter_on_dflash_round(
    DualDrafterState& st,
    int n_acc, int df_B, int df_B_cfg,
    float e_acc, float tail_surv, float e_acc_proj15,
    bool fixed_block, bool hybrid_dflash,
    int probe_sum_limit = 2) {
    float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;

    // 3-round opening probe (PR #28 + v11 unified): keep B=df_B_cfg, update uncensored EMA,
    // skip Round-1 abort and low/marginal streaks, demote only if 3-round sum <= probe_sum_limit.
    if (hybrid_dflash && st.dflash_probe_rounds > 0) {
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        st.dflash_ema_acc = 0.60f * st.dflash_ema_acc + 0.40f * obs_eff;
        st.dflash_cur_block = df_B_cfg;
        ++st.dflash_rounds_in_burst;
        ++st.dflash_total_rounds;
        --st.dflash_probe_rounds;
        st.dflash_probe_acc += n_acc;
        if (st.dflash_probe_rounds == 0 && st.dflash_probe_acc <= probe_sum_limit) {
            st.dflash_cooldown = 10;
            st.prefer_dflash = false;
            st.dflash_json_burst = false;
            st.eagle_ema_acc = 2.0f;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            return true;
        }
        return false;
    }

    // Steady-state post-probe: pin B=df_B_cfg during confirmed JSON bursts (avoids mid-JSON
    // B=16->B=8/12 dips on short random value fields while preserving adaptive {8,12,16} on Code/Prose).
    const bool lock_full_block = fixed_block || st.dflash_json_burst;
    if (!lock_full_block) {
        fwd_e = dflash_update_adaptive_block(
            n_acc, df_B, df_B_cfg, e_acc, tail_surv, e_acc_proj15,
            st.dflash_ema_acc, st.dflash_cur_block);
    } else {
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        st.dflash_ema_acc = 0.60f * st.dflash_ema_acc + 0.40f * obs_eff;
        if (st.dflash_json_burst) {
            st.dflash_cur_block = df_B_cfg;
        }
    }

    if (!hybrid_dflash) return false;

    ++st.dflash_rounds_in_burst;
    ++st.dflash_total_rounds;

    if (n_acc <= 2) {
        ++st.dflash_low_streak;
    } else {
        st.dflash_low_streak = 0;
    }
    if (n_acc <= 3 && st.dflash_ema_acc < 2.7f && fwd_e < 2.8f) {
        ++st.dflash_marginal_streak;
    } else {
        st.dflash_marginal_streak = 0;
    }

    bool demote = false;
    if (st.dflash_rounds_in_burst == 1 && n_acc <= 1 && fwd_e < 2.2f) {
        demote = true;
        st.dflash_cooldown = 5;
    } else if (st.dflash_low_streak >= 2 && st.dflash_ema_acc < 3.0f) {
        demote = true;
        st.dflash_cooldown = 8;
    } else if (st.dflash_marginal_streak >= 3) {
        demote = true;
        st.dflash_cooldown = 8;
    }

    if (demote) {
        st.prefer_dflash = false;
        st.dflash_json_burst = false;
        st.eagle_ema_acc = 2.0f;
        st.eagle_high_streak = 0;
        st.dflash_low_streak = 0;
        st.dflash_marginal_streak = 0;
        st.dflash_rounds_in_burst = 0;
        st.dflash_probe_rounds = 0;
        st.dflash_probe_acc = 0;
    }
    return demote;
}

// Update dual-drafter state after an EAGLE-3 DynMorph verify round.
// promo_mode:
//   0 (default, PR #28 + v11 unified):
//     1) json_promote bypasses cooldown -> direct B=df_B_cfg, 3-round probe, dflash_json_burst=true
//     2) cooldown > 0 -> decrement cooldown, reset eagle_high_streak
//     3) n_acc >= promote_min_acc (8) for promote_streak (2) consecutive rounds -> direct B=df_B_cfg, 3-round probe
//   1 (legacy v11 sat-gated): n_acc >= 5 || (n_acc >= 4 && eagle_ema >= 3.30f)
//   2 (legacy v11 burst-12): n_acc >= 5 -> B=12; n_acc >= 4 && eagle_ema >= 3.50f -> B=8
//   3 (legacy v11 eager): n_acc >= 4 || (n_acc >= 3 && eagle_ema >= 2.75f)
// Returns true iff EAGLE-3 should promote cleanly to DFlash2.
inline bool dual_drafter_on_eagle_round(
    DualDrafterState& st, int n_acc, int df_B_cfg, int promo_mode = 0,
    bool json_promote = false, int promote_min_acc = 8, int promote_streak = 2) {
    st.eagle_ema_acc = 0.65f * st.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);
    if (promo_mode == 0) {
        if (json_promote) {
            st.prefer_dflash = true;
            st.dflash_cur_block = df_B_cfg;
            st.dflash_ema_acc = 6.5f;
            st.dflash_probe_rounds = 3;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = true;
            st.dflash_cooldown = 0;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        if (st.dflash_cooldown > 0) {
            --st.dflash_cooldown;
            st.eagle_high_streak = 0;
            return false;
        }
        if (n_acc >= promote_min_acc) {
            if (++st.eagle_high_streak >= std::max(1, promote_streak)) {
                st.prefer_dflash = true;
                st.dflash_cur_block = df_B_cfg;
                st.dflash_ema_acc = 6.5f;
                st.dflash_probe_rounds = 3;
                st.dflash_probe_acc = 0;
                st.dflash_json_burst = false;
                st.eagle_high_streak = 0;
                st.dflash_low_streak = 0;
                st.dflash_marginal_streak = 0;
                st.dflash_rounds_in_burst = 0;
                return true;
            }
            return false;
        }
        st.eagle_high_streak = 0;
        return false;
    }

    // Legacy v11 eager rules (opt-in via SPARK_V11_EAGLE_PROMO_MODE=1|2|3 for A/B)
    bool can_promote = false;
    if (st.dflash_cooldown > 0) {
        --st.dflash_cooldown;
        if (n_acc >= 5) {
            st.dflash_cooldown = 0;
            can_promote = true;
        }
    } else {
        can_promote = true;
    }
    if (can_promote) {
        if (n_acc >= 6) {
            st.prefer_dflash = true;
            st.dflash_cur_block = df_B_cfg;
            st.dflash_ema_acc = 6.5f;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        if (promo_mode == 2 && n_acc >= 5) {
            st.prefer_dflash = true;
            st.dflash_cur_block = std::min(12, df_B_cfg);
            st.dflash_ema_acc = 5.5f;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        const bool trig = (promo_mode == 1)
            ? (n_acc >= 5 || (n_acc >= 4 && st.eagle_ema_acc >= 3.30f))
            : (promo_mode == 2)
                ? (n_acc >= 4 && st.eagle_ema_acc >= 3.50f)
                : (n_acc >= 4 || (n_acc >= 3 && st.eagle_ema_acc >= 2.75f));
        if (trig) {
            st.prefer_dflash = true;
            st.dflash_cur_block = std::min(8, df_B_cfg);
            st.dflash_ema_acc = std::max(4.0f, static_cast<float>(n_acc) + 0.5f);
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
    }
    return false;
}

// Dynamic SAM preemption thresholds when DFlash2 is the active drafter:
//   B >= 16 -> 16/16; B >= 12 -> 12/12; else 8/8 (floor >= 8 avoids noisy 4/6-token SAM verifications on Code;
//   overridable via env > 0).
inline void dflash_sam_thresholds(int dflash_cur_block, bool v11_router,
                                  int env_match_override, int env_draft_override,
                                  int& out_min_match, int& out_min_draft) {
    int def_val = 16;
    if (v11_router) {
        if (dflash_cur_block >= 16)      def_val = 16;
        else if (dflash_cur_block >= 12) def_val = 12;
        else                             def_val = 8;
    }
    out_min_match = (env_match_override > 0) ? env_match_override : def_val;
    out_min_draft = (env_draft_override > 0) ? env_draft_override : def_val;
}

// ============================================================================
// V12 EVICT: MoE-Cost-Aware Dynamic Block Selector (B in {4, 6, 8, 12, 16}) +
//            PA-Aware Piecewise Latency Model + Measured-Rate Dual-Drafter Bandit
//            (`SPARK_V12_EVICT_DFLASH=1`)
//
// Maximizes expected renewal-reward token throughput (tokens / ms):
//   B* = argmax_{B in {4, 6, 8, 12, 16}, B <= max_b}
//          (1 + sum_{t=1}^{B-1} S_t) / T_ver(B)
// where S_t = prod_{j=1..t} q_j with q_j = top1_probs[j - 1] in [0, 1], and:
//   T_ver(B) = t_draft + t_base + t_per_tok * B                           (pa_sat_b <= 0 or B <= pa_sat_b)
//            = t_draft + t_base + t_per_tok * pa_sat_b + t_hi * (B - pa_sat_b)  (pa_sat_b > 0 and B > pa_sat_b)
// ============================================================================

struct EvictBlockConfig {
    float t_draft_ms          = 1.20f; // DFlash2 draft forward latency (ms)
    float t_base_ms           = 8.50f; // Fixed trunk verify overhead (ms)
    float t_per_tok_ms        = 0.95f; // Marginal MoE DRAM latency per verified token (B <= pa_sat_b)
    int   max_b               = 16;    // Maximum verify block size (<= 16)
    bool  evict_prose_enabled = false; // SPARK_V12_EVICT_DFLASH=1 opt-in lean B in {4, 6, 8} on Prose
    int   pa_sat_b            = 0;     // PA-MoE-Spec saturation knee (0 = linear; 8 with PA-MoE-Spec)
    float t_per_tok_hi_ms     = 0.95f; // Marginal MoE DRAM latency per verified token above pa_sat_b
};

// Map EVICT block size B in {4, 6, 8, 12, 16} -> CUDA 13 Conditional SWITCH bucket index [0..4]
#ifdef __CUDACC__
__host__ __device__
#endif
inline int evict_dflash_block_to_switch_idx(int B) {
    if (B <= 4)  return 0;
    if (B <= 6)  return 1;
    if (B <= 8)  return 2;
    if (B <= 12) return 3;
    return 4;
}

// Host (and __host__ __device__ under NVCC) EVICT dynamic block selector.
// `top1_probs` contains the per-slot top-1 draft probabilities q_1..q_{max_b-1}
// at indices 0..max_b-2 (length >= max_b - 1).
#ifdef __CUDACC__
__host__ __device__
#endif
inline int select_evict_dflash_block(
    const float* top1_probs,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms,
    int pa_sat_b = 0,
    float t_per_tok_hi_ms = -1.0f) {

    if (max_b < 2) return 0;
    if (max_b < 4) return max_b;
    const int eff_max_b = (max_b > 16) ? 16 : max_b;
    if (top1_probs == nullptr) return 4;

    constexpr int kBuckets[5] = {4, 6, 8, 12, 16};
    const float eff_hi = (t_per_tok_hi_ms >= 0.0f) ? t_per_tok_hi_ms : t_per_tok_ms;

    float surv = 1.0f;
    float exp_toks = 1.0f; // anchor token t=0 always emitted
    int best_b = 4;
    float best_rate = -1.0f;
    int t_computed = 0; // highest draft index t (1-based) already folded into exp_toks

    for (int bi = 0; bi < 5; ++bi) {
        const int B = kBuckets[bi];
        if (B > eff_max_b) break;

        while (t_computed < B - 1) {
            float p = top1_probs[t_computed];
            if (!(p > 0.0f)) {
                p = 0.0f;
            } else if (p > 1.0f) {
                p = 1.0f;
            }
            surv *= p;
            exp_toks += surv;
            ++t_computed;
        }

        float denom;
        if (pa_sat_b > 0 && B > pa_sat_b) {
            denom = t_draft_ms + t_base_ms
                  + t_per_tok_ms * static_cast<float>(pa_sat_b)
                  + eff_hi * static_cast<float>(B - pa_sat_b);
        } else {
            denom = t_draft_ms + t_base_ms + t_per_tok_ms * static_cast<float>(B);
        }
        if (!(denom > 1e-6f)) denom = 1e-6f;
        const float rate = exp_toks / denom;
        if (best_rate < 0.0f || rate > best_rate) {
            best_rate = rate;
            best_b = B;
        }
    }
    return best_b;
}

inline int select_evict_dflash_block(const float* top1_probs, const EvictBlockConfig& cfg) {
    return select_evict_dflash_block(
        top1_probs, cfg.max_b, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms,
        cfg.pa_sat_b, cfg.t_per_tok_hi_ms);
}

#ifdef __CUDACC__
// Companion __device__ inline version callable inside CUDA 13 Conditional SWITCH graphs!
__device__ __forceinline__ int select_evict_dflash_block_device(
    const float* __restrict__ top1_probs,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms,
    int pa_sat_b = 0,
    float t_per_tok_hi_ms = -1.0f) {
    return select_evict_dflash_block(
        top1_probs, max_b, t_draft_ms, t_base_ms, t_per_tok_ms, pa_sat_b, t_per_tok_hi_ms);
}

// Device helper reading directly from DFlash2's [max_b - 1, 32] probability table
// (computes max_{k=0..31} per draft slot on the fly for CUDA 13 Conditional SWITCH selector kernels).
__device__ __forceinline__ int select_evict_dflash_block_from_top32_device(
    const float* __restrict__ d_dflash_probs_top32,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms,
    int pa_sat_b = 0,
    float t_per_tok_hi_ms = -1.0f) {
    if (max_b < 2) return 0;
    if (max_b < 4) return max_b;
    const int eff_max_b = (max_b > 16) ? 16 : max_b;
    if (d_dflash_probs_top32 == nullptr) return 4;

    float top1[15];
    for (int j = 0; j < eff_max_b - 1; ++j) {
        const float* row = d_dflash_probs_top32 + static_cast<size_t>(j) * 32;
        float mx = 0.0f;
        for (int k = 0; k < 32; ++k) {
            float v = row[k];
            if (isfinite(v) && v > mx) mx = v;
        }
        top1[j] = (mx > 1.0f) ? 1.0f : mx;
    }
    return select_evict_dflash_block(
        top1, eff_max_b, t_draft_ms, t_base_ms, t_per_tok_ms, pa_sat_b, t_per_tok_hi_ms);
}
#endif

// V12 HybridDrafterController: wraps DualDrafterState + optional EVICT Prose mode
// (`SPARK_V12_EVICT_DFLASH=1`) + PA-Aware Piecewise Latency + Measured-Rate Bandit +
// Unified Multi-Stem Beam-3 Tree mode (`SPARK_V12_MULTISTEM_TREE=1`).
struct HybridDrafterController {
    DualDrafterState state{};
    EvictBlockConfig evict_cfg{};
    bool  evict_prose_enabled    = false; // SPARK_V12_EVICT_DFLASH=1
    bool  multistem_tree_enabled = false; // SPARK_V12_MULTISTEM_TREE=1
    bool  start_eagle_first      = false; // SPARK_V12_START_EAGLE=1
    int   df_B_cfg               = 16;
    bool  fixed_block            = false;
    bool  hybrid_dflash          = true;
    int   promo_mode             = 0;
    int   promote_min_acc        = 8;
    int   promote_streak         = 2;
    int   probe_sum_limit        = 2;
    int   evict_zero_streak      = 0;

    // V12 W6-A: Calibrated per-slot top-1 probability EMA
    float slot_q_ema[15]         = {};
    bool  slot_q_init            = false;
    float df_e_acc_ema           = 4.0f;

    // V12 W6-A: Measured-Rate Dual-Drafter Bandit state
    float dflash_rate_ema        = 0.0f;
    bool  dflash_rate_init       = false;
    float eagle_rate_ema         = 0.0f;
    bool  eagle_rate_init        = false;
    bool  eagle_probe_done       = false;
    int   eagle_probe_rem        = 0;
    int   dflash_recheck_rem     = 0;
    int   dflash_under_streak    = 0;
    int   eagle_under_streak     = 0;
    int   eagle_steady_rounds    = 0;
    int   dflash_bandit_rounds   = 0;

    static bool env_evict_prose_enabled() {
        return env_bool("SPARK_V12_EVICT_DFLASH", false);
    }

    static bool env_multistem_tree_enabled() {
        return env_bool("SPARK_V12_MULTISTEM_TREE", false);
    }

    static bool env_pa_moe_spec_enabled() {
        return env_bool("SPARK_V12_PA_MOE_SPEC", false);
    }

    static bool env_start_eagle_first() {
        const char* e = std::getenv("SPARK_V12_START_EAGLE");
        return (e != nullptr && e[0] != '\0') && (std::atoi(e) != 0);
    }

    static bool parse_env_float(const char* name, float& out_val) {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return false;
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end == e || !std::isfinite(v)) return false;
        out_val = v;
        return true;
    }

    static bool parse_env_int(const char* name, int& out_val) {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return false;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e) return false;
        out_val = static_cast<int>(v);
        return true;
    }

    void configure_from_env(int cfg_df_B = 16) {
        df_B_cfg = cfg_df_B;
        evict_cfg = EvictBlockConfig{};
        evict_cfg.max_b = cfg_df_B;
        evict_prose_enabled = env_evict_prose_enabled();
        multistem_tree_enabled = env_multistem_tree_enabled();
        start_eagle_first = env_start_eagle_first();
        evict_cfg.evict_prose_enabled = evict_prose_enabled;
        // GB10 measured MoE verify saturation knee at B=8 holds for BOTH PA_MOE_SPEC=0 and PA_MOE_SPEC=1
        // (B=6: 26.5ms, B=8: 28.8ms, B=12: 30.4ms, B=16: 32.1ms -> marginal cost drops from ~1.05 to ~0.45ms above B=8!).
        // Always apply the calibrated piecewise model when EVICT is enabled so PA=0 never starves DFlash2 at B=4/6.
        if (evict_prose_enabled || env_pa_moe_spec_enabled()) {
            evict_cfg.t_draft_ms      = 1.65f;
            evict_cfg.t_base_ms       = 16.50f;
            evict_cfg.t_per_tok_ms    = 1.05f;
            evict_cfg.pa_sat_b        = 8;
            evict_cfg.t_per_tok_hi_ms = 0.50f;
        }
        parse_env_float("SPARK_V12_EVICT_T_DRAFT", evict_cfg.t_draft_ms);
        parse_env_float("SPARK_V12_EVICT_T_BASE", evict_cfg.t_base_ms);
        parse_env_float("SPARK_V12_EVICT_T_LO", evict_cfg.t_per_tok_ms);
        parse_env_float("SPARK_V12_EVICT_T_HI", evict_cfg.t_per_tok_hi_ms);
        parse_env_int("SPARK_V12_EVICT_PA_SAT_B", evict_cfg.pa_sat_b);
    }

    void reset(bool start_dflash = false, int cfg_df_B = 16) {
        df_B_cfg = cfg_df_B;
        evict_cfg.max_b = cfg_df_B;
        evict_cfg.evict_prose_enabled = evict_prose_enabled;
        evict_zero_streak = 0;
        for (int i = 0; i < 15; ++i) slot_q_ema[i] = 0.0f;
        slot_q_init = false;
        dflash_rate_ema = 0.0f;
        dflash_rate_init = false;
        eagle_rate_ema = 0.0f;
        eagle_rate_init = false;
        eagle_probe_done = false;
        eagle_probe_rem = 0;
        dflash_recheck_rem = 0;
        dflash_under_streak = 0;
        eagle_under_streak = 0;
        eagle_steady_rounds = 0;
        dflash_bandit_rounds = 0;
        if (multistem_tree_enabled) {
            // Unlock Multi-Stem Beam-3 DFlash2 directly on Prose at B=8 without n_acc >= 8 x 2 lockout!
            state.reset(/*start_dflash=*/true, cfg_df_B);
            state.dflash_cur_block = std::min(8, std::max(4, cfg_df_B));
            state.dflash_ema_acc = start_dflash ? 6.5f : 3.5f;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
        } else if (evict_prose_enabled) {
            if (start_eagle_first) {
                state.reset(/*start_dflash=*/false, cfg_df_B);
                state.dflash_cur_block = (evict_cfg.pa_sat_b > 0)
                    ? std::min(8, std::max(4, cfg_df_B))
                    : std::min(6, std::max(4, cfg_df_B));
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                eagle_probe_done = true; // started in EAGLE-3; no opening DFlash2->EAGLE-3 detour
            } else {
                // Unlock lean DFlash2 directly on Prose without waiting for n_acc >= 8 x 2 lockout!
                state.reset(/*start_dflash=*/true, cfg_df_B);
                state.dflash_cur_block = (evict_cfg.pa_sat_b > 0)
                    ? std::min(8, std::max(4, cfg_df_B))
                    : (start_dflash
                        ? std::min(8, std::max(4, cfg_df_B))
                        : std::min(6, std::max(4, cfg_df_B)));
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
            }
        } else {
            state.reset(start_dflash, cfg_df_B);
        }
        df_e_acc_ema = state.dflash_ema_acc;
    }

    // Called when [/THINK] closes: reset stale thinking-prose bandit EMAs & slot calibration
    // and promote immediately to DFlash2 so post-[/THINK] code/structured output never stays
    // trapped in EAGLE-3 due to low prose EMAs. Returns true iff drafter switched EAGLE-3 -> DFlash2.
    bool on_think_end() {
        if (df_B_cfg < 2) return false;
        const bool was_dflash = state.prefer_dflash;

        for (int i = 0; i < 15; ++i) slot_q_ema[i] = 0.0f;
        slot_q_init = false;
        dflash_rate_ema = 0.0f;
        dflash_rate_init = false;
        eagle_rate_ema = 0.0f;
        eagle_rate_init = false;
        eagle_probe_done = false;
        eagle_probe_rem = 0;
        dflash_recheck_rem = 0;
        dflash_under_streak = 0;
        eagle_under_streak = 0;
        eagle_steady_rounds = 0;
        dflash_bandit_rounds = 0;
        evict_zero_streak = 0;

        state.prefer_dflash = true;
        // In EVICT mode start lean at B=8 right after [/THINK]: catches >=8-token [THINK]->visible
        // SAM copies immediately (vs 16-token gate at B=16), while JSON `{`/`[` still jumps to B=16
        // on token 1 via json_promote_pending and Code scales 8->12->16 via EVICT!
        state.dflash_cur_block = (evict_prose_enabled && !multistem_tree_enabled && !fixed_block)
            ? std::min(8, std::max(4, df_B_cfg))
            : df_B_cfg;
        state.dflash_ema_acc = 6.5f;
        df_e_acc_ema = state.dflash_ema_acc;
        state.dflash_cooldown = 0;
        state.eagle_high_streak = 0;
        state.dflash_low_streak = 0;
        state.dflash_marginal_streak = 0;
        state.dflash_rounds_in_burst = 0;
        state.dflash_json_burst = false;
        if (!evict_prose_enabled && !multistem_tree_enabled) {
            state.dflash_probe_rounds = 3;
            state.dflash_probe_acc = 0;
        } else {
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
        }
        return !was_dflash;
    }

    int select_block(const float* top1_probs, int max_rem, int kv_avail) const {
        if (multistem_tree_enabled) {
            return quantize_dflash_block(
                state.dflash_cur_block, df_B_cfg, max_rem, kv_avail, fixed_block, /*allow_lean_buckets=*/false);
        }
        if (evict_prose_enabled && !fixed_block && top1_probs != nullptr) {
            const int b_star = select_evict_dflash_block(
                top1_probs, df_B_cfg,
                evict_cfg.t_draft_ms, evict_cfg.t_base_ms, evict_cfg.t_per_tok_ms,
                evict_cfg.pa_sat_b, evict_cfg.t_per_tok_hi_ms);
            return quantize_dflash_block(b_star, df_B_cfg, max_rem, kv_avail, false, /*allow_lean_buckets=*/true);
        }
        return quantize_dflash_block(
            state.dflash_cur_block, df_B_cfg, max_rem, kv_avail, fixed_block, evict_prose_enabled);
    }

    // Update controller after a DFlash2 verify round.
    // Returns true iff DFlash2 should demote to EAGLE-3 DynMorph.
    bool on_dflash_round(
        int n_acc, int df_B,
        float e_acc, float tail_surv, float e_acc_proj15,
        const float* next_top1_probs = nullptr,
        int valid_len = 0,
        float round_ms = 0.0f) {
        if (multistem_tree_enabled) {
            const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
            float obs_eff = static_cast<float>(n_acc);
            if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
                obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
            }
            state.dflash_ema_acc = 0.60f * state.dflash_ema_acc + 0.40f * obs_eff;
            ++state.dflash_rounds_in_burst;
            ++state.dflash_total_rounds;

            if (!fixed_block) {
                if (state.dflash_json_burst || (df_B_cfg >= 16 && state.dflash_ema_acc >= 7.5f)) {
                    state.dflash_cur_block = std::min(16, df_B_cfg);
                } else if (df_B_cfg >= 12 && state.dflash_ema_acc >= 4.5f) {
                    state.dflash_cur_block = std::min(12, df_B_cfg);
                } else {
                    state.dflash_cur_block = std::min(8, df_B_cfg);
                }
            }

            if (!hybrid_dflash) return false;

            // Stay active in Multi-Stem DFlash2 on Prose; only demote on sustained total collapse.
            if (n_acc == 0) {
                ++evict_zero_streak;
            } else {
                evict_zero_streak = 0;
            }
            if (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f) {
                state.prefer_dflash = false;
                state.dflash_json_burst = false;
                state.dflash_cooldown = 4;
                state.eagle_ema_acc = 2.0f;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                evict_zero_streak = 0;
                return true;
            }
            state.prefer_dflash = true;
            return false;
        }

        if (!evict_prose_enabled) {
            return dual_drafter_on_dflash_round(
                state, n_acc, df_B, df_B_cfg,
                e_acc, tail_surv, e_acc_proj15,
                fixed_block, hybrid_dflash, probe_sum_limit);
        }

        const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        state.dflash_ema_acc = 0.60f * state.dflash_ema_acc + 0.40f * obs_eff;
        ++state.dflash_rounds_in_burst;
        ++state.dflash_total_rounds;

        // Update calibrated per-slot probability EMA whenever live DFlashConfOut valid_len > 0 is provided
        if (next_top1_probs != nullptr && valid_len > 0) {
            const int eff_valid = std::max(0, std::min(15, valid_len));
            const float pred_eff = (n_acc >= df_B - 1 && fwd_e > 0.0f)
                ? std::min(fwd_e, static_cast<float>(df_B_cfg - 1))
                : ((e_acc > 0.0f) ? e_acc : fwd_e);
            if (!slot_q_init) {
                for (int i = 0; i < 15; ++i) {
                    float p = next_top1_probs[i];
                    if (!(p > 0.0f)) p = 0.0f;
                    else if (p > 1.0f) p = 1.0f;
                    slot_q_ema[i] = p;
                }
                slot_q_init = true;
                if (pred_eff > 0.0f) df_e_acc_ema = pred_eff;
            } else {
                for (int i = 0; i < 15; ++i) {
                    float p = next_top1_probs[i];
                    if (!(p > 0.0f)) p = 0.0f;
                    else if (p > 1.0f) p = 1.0f;
                    const float alpha = (i < eff_valid) ? 0.45f : 0.25f;
                    slot_q_ema[i] += alpha * (p - slot_q_ema[i]);
                }
                if (pred_eff > 0.0f) {
                    df_e_acc_ema = 0.60f * df_e_acc_ema + 0.40f * pred_eff;
                }
            }
        }

        if (!fixed_block && !state.dflash_json_burst) {
            if (next_top1_probs != nullptr && valid_len > 0) {
                const float ratio = (state.dflash_ema_acc + 1.0f) / std::max(0.1f, df_e_acc_ema + 1.0f);
                const float cal = std::clamp(std::sqrt(std::max(0.0f, ratio)), 0.80f, 1.15f);
                float cal_probs[15];
                for (int i = 0; i < 15; ++i) {
                    cal_probs[i] = std::clamp(slot_q_ema[i] * cal, 0.0f, 1.0f);
                }
                state.dflash_cur_block = select_evict_dflash_block(
                    cal_probs, df_B_cfg,
                    evict_cfg.t_draft_ms, evict_cfg.t_base_ms, evict_cfg.t_per_tok_ms,
                    evict_cfg.pa_sat_b, evict_cfg.t_per_tok_hi_ms);
            } else if (next_top1_probs != nullptr) {
                state.dflash_cur_block = select_evict_dflash_block(
                    next_top1_probs, df_B_cfg,
                    evict_cfg.t_draft_ms, evict_cfg.t_base_ms, evict_cfg.t_per_tok_ms,
                    evict_cfg.pa_sat_b, evict_cfg.t_per_tok_hi_ms);
            } else {
                const float blend_e = (fwd_e > 0.0f)
                    ? (0.55f * state.dflash_ema_acc + 0.45f * fwd_e)
                    : state.dflash_ema_acc;
                if (df_B_cfg >= 16 && (n_acc >= 10 || (n_acc >= 7 && tail_surv >= 0.30f) || blend_e >= 6.8f)) {
                    state.dflash_cur_block = 16;
                } else if (df_B_cfg >= 12 && (n_acc >= 7 || (n_acc >= 5 && tail_surv >= 0.25f) || blend_e >= 5.0f)) {
                    state.dflash_cur_block = 12;
                } else if (df_B_cfg >= 8 && (n_acc >= 5 || blend_e >= 3.4f)) {
                    state.dflash_cur_block = 8;
                } else if (df_B_cfg >= 6 && (n_acc >= 3 || blend_e >= 2.0f)) {
                    state.dflash_cur_block = 6;
                } else {
                    state.dflash_cur_block = std::min(4, df_B_cfg);
                }
            }
        } else if (state.dflash_json_burst) {
            state.dflash_cur_block = df_B_cfg;
        }

        if (!hybrid_dflash) return false;

        if (n_acc == 0) {
            ++evict_zero_streak;
        } else {
            evict_zero_streak = 0;
        }

        // V12 W6-A Measured-Rate Dual-Drafter Bandit (active only when round_ms > 0.1f)
        if (round_ms > 0.1f) {
            const float obs_rate = 1000.0f * static_cast<float>(n_acc + 1) / round_ms;
            if (!dflash_rate_init) {
                dflash_rate_ema = obs_rate;
                dflash_rate_init = true;
            } else {
                const float r_alpha = (dflash_recheck_rem > 0) ? 0.50f : 0.35f;
                dflash_rate_ema += r_alpha * (obs_rate - dflash_rate_ema);
            }
            ++dflash_bandit_rounds;

            // Active 2-round periodic DFlash2 re-check from EAGLE-3 steady state
            if (dflash_recheck_rem > 0) {
                --dflash_recheck_rem;
                if (dflash_recheck_rem == 0) {
                    if (!state.dflash_json_burst && dflash_rate_ema < 145.0f &&
                        eagle_rate_init && dflash_rate_ema < eagle_rate_ema * 0.98f) {
                        state.prefer_dflash = false;
                        state.dflash_json_burst = false;
                        state.dflash_cooldown = start_eagle_first ? 12 : 0;
                        state.eagle_high_streak = 0;
                        state.dflash_low_streak = 0;
                        state.dflash_marginal_streak = 0;
                        state.dflash_rounds_in_burst = 0;
                        state.dflash_probe_rounds = 0;
                        state.dflash_probe_acc = 0;
                        evict_zero_streak = 0;
                        dflash_under_streak = 0;
                        eagle_under_streak = 0;
                        eagle_steady_rounds = 0;
                        return true;
                    }
                    dflash_under_streak = 0;
                }
                return false;
            }

            // Opening 4 DFlash2 rounds: skip EAGLE-3 probe on JSON burst or when DFlash2 >= 118 tok/s
            // (zero EAGLE-3 calibration detour on short Tech2Wild prompts where DFlash2 already beats EAGLE-3's ~119 ceiling)
            if (!eagle_probe_done) {
                if (state.dflash_json_burst) {
                    eagle_probe_done = true;
                    return false;
                }
                if (dflash_bandit_rounds >= 4) {
                    if (dflash_rate_ema >= 118.0f) {
                        eagle_probe_done = true;
                        return false;
                    }
                    // Trigger 3-round EAGLE-3 probe
                    eagle_probe_rem = 3;
                    eagle_rate_init = false;
                    eagle_rate_ema = 0.0f;
                    state.prefer_dflash = false;
                    state.dflash_json_burst = false;
                    state.dflash_cooldown = 0;
                    state.eagle_high_streak = 0;
                    state.dflash_low_streak = 0;
                    state.dflash_marginal_streak = 0;
                    state.dflash_rounds_in_burst = 0;
                    state.dflash_probe_rounds = 0;
                    state.dflash_probe_acc = 0;
                    evict_zero_streak = 0;
                    dflash_under_streak = 0;
                    eagle_under_streak = 0;
                    eagle_steady_rounds = 0;
                    return true;
                }
                return false;
            }

            if (start_eagle_first) {
                // Token-1 json_promote may enter DFlash2 before EAGLE-3 ever ran.
                if (!eagle_rate_init) {
                    if (dflash_bandit_rounds >= 4 && dflash_rate_ema < 110.0f) {
                        eagle_probe_rem = 3;
                        eagle_probe_done = false;
                        eagle_rate_init = false;
                        eagle_rate_ema = 0.0f;
                        state.prefer_dflash = false;
                        state.dflash_json_burst = false;
                        state.dflash_cooldown = 0;
                        state.eagle_high_streak = 0;
                        state.dflash_low_streak = 0;
                        state.dflash_marginal_streak = 0;
                        state.dflash_rounds_in_burst = 0;
                        state.dflash_probe_rounds = 0;
                        state.dflash_probe_acc = 0;
                        evict_zero_streak = 0;
                        dflash_under_streak = 0;
                        eagle_under_streak = 0;
                        eagle_steady_rounds = 0;
                        return true;
                    }
                    return false;
                }

                if (state.dflash_json_burst) {
                    if (dflash_rate_ema < eagle_rate_ema * 0.92f && dflash_rate_ema < 110.0f) {
                        ++dflash_under_streak;
                    } else {
                        dflash_under_streak = 0;
                    }
                    if (dflash_under_streak >= 3) {
                        state.prefer_dflash = false;
                        state.dflash_json_burst = false;
                        state.dflash_cooldown = 8;
                        state.eagle_high_streak = 0;
                        state.dflash_low_streak = 0;
                        state.dflash_marginal_streak = 0;
                        state.dflash_rounds_in_burst = 0;
                        state.dflash_probe_rounds = 0;
                        state.dflash_probe_acc = 0;
                        evict_zero_streak = 0;
                        dflash_under_streak = 0;
                        eagle_under_streak = 0;
                        eagle_steady_rounds = 0;
                        return true;
                    }
                    return false;
                }

                if (dflash_rate_ema >= 145.0f) {
                    dflash_under_streak = 0;
                    return false;
                }

                if (dflash_rate_ema < eagle_rate_ema * 0.96f) {
                    ++dflash_under_streak;
                } else {
                    dflash_under_streak = 0;
                }

                const bool rate_demote = (dflash_under_streak >= 3);
                const bool collapse_demote = (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f);
                if (rate_demote || collapse_demote) {
                    state.prefer_dflash = false;
                    state.dflash_json_burst = false;
                    state.dflash_cooldown = collapse_demote ? 4 : 12;
                    state.eagle_high_streak = 0;
                    state.dflash_low_streak = 0;
                    state.dflash_marginal_streak = 0;
                    state.dflash_rounds_in_burst = 0;
                    state.dflash_probe_rounds = 0;
                    state.dflash_probe_acc = 0;
                    evict_zero_streak = 0;
                    dflash_under_streak = 0;
                    eagle_under_streak = 0;
                    eagle_steady_rounds = 0;
                    return true;
                }
                return false;
            }

            // Steady-state DFlash2: never demote during JSON burst or >= 118 tok/s
            if (state.dflash_json_burst || dflash_rate_ema >= 118.0f) {
                dflash_under_streak = 0;
                return false;
            }

            if (eagle_rate_init && dflash_rate_ema < eagle_rate_ema * 0.96f) {
                ++dflash_under_streak;
            } else {
                dflash_under_streak = 0;
            }

            const bool rate_demote = (dflash_under_streak >= 3);
            const bool collapse_demote = (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f);
            if (rate_demote || collapse_demote) {
                state.prefer_dflash = false;
                state.dflash_json_burst = false;
                state.dflash_cooldown = collapse_demote ? 4 : 0;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                evict_zero_streak = 0;
                dflash_under_streak = 0;
                eagle_under_streak = 0;
                eagle_steady_rounds = 0;
                return true;
            }
            return false;
        }

        // Legacy EVICT Prose mode (when round_ms <= 0.1f): stay active on Prose (n_acc = 1..3);
        // only demote to EAGLE-3 on sustained total collapse (n_acc == 0 for 3 rounds).
        if (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f) {
            state.prefer_dflash = false;
            state.dflash_json_burst = false;
            state.dflash_cooldown = 4;
            state.eagle_ema_acc = 2.0f;
            state.eagle_high_streak = 0;
            state.dflash_low_streak = 0;
            state.dflash_marginal_streak = 0;
            state.dflash_rounds_in_burst = 0;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            evict_zero_streak = 0;
            return true;
        }
        return false;
    }

    // Update controller after an EAGLE-3 DynMorph verify round.
    // Returns true iff EAGLE-3 should promote to DFlash2.
    bool on_eagle_round(int n_acc, bool json_promote = false, float round_ms = 0.0f, int max_eagle_acc = 11) {
        if (multistem_tree_enabled) {
            state.eagle_ema_acc = 0.65f * state.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);
            if (json_promote) {
                state.prefer_dflash = true;
                state.dflash_cur_block = std::min(16, df_B_cfg);
                state.dflash_ema_acc = 7.5f;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = true;
                state.dflash_cooldown = 0;
                state.eagle_high_streak = 0;
                evict_zero_streak = 0;
                return true;
            }
            if (state.dflash_cooldown > 0) {
                --state.dflash_cooldown;
                return false;
            }
            // Unlock Multi-Stem Beam-3 DFlash2 at B=8 without n_acc >= 8 x 2 lockout!
            if (n_acc >= 2 || state.eagle_ema_acc >= 1.5f) {
                state.prefer_dflash = true;
                state.dflash_cur_block = (n_acc >= 5 && df_B_cfg >= 12)
                    ? std::min(12, df_B_cfg)
                    : std::min(8, df_B_cfg);
                state.dflash_ema_acc = std::max(3.0f, static_cast<float>(n_acc));
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = false;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                evict_zero_streak = 0;
                return true;
            }
            return false;
        }

        if (!evict_prose_enabled) {
            return dual_drafter_on_eagle_round(
                state, n_acc, df_B_cfg, promo_mode,
                json_promote, promote_min_acc, promote_streak);
        }

        state.eagle_ema_acc = 0.65f * state.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);

        // V12 W6-A Measured-Rate Dual-Drafter Bandit (active only when hybrid_dflash && round_ms > 0.1f)
        if (hybrid_dflash && round_ms > 0.1f) {
            const float obs_rate = 1000.0f * static_cast<float>(n_acc + 1) / round_ms;
            if (!eagle_rate_init) {
                eagle_rate_ema = obs_rate;
                eagle_rate_init = true;
            } else {
                eagle_rate_ema += 0.35f * (obs_rate - eagle_rate_ema);
            }

            if (json_promote) {
                state.prefer_dflash = true;
                state.dflash_cur_block = df_B_cfg;
                state.dflash_ema_acc = 6.5f;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = true;
                state.dflash_cooldown = 0;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                evict_zero_streak = 0;
                eagle_probe_rem = 0;
                eagle_probe_done = true;
                dflash_recheck_rem = 0;
                dflash_under_streak = 0;
                eagle_under_streak = 0;
                eagle_steady_rounds = 0;
                if (start_eagle_first) {
                    dflash_rate_init = false;
                    dflash_bandit_rounds = 0;
                }
                return true;
            }

            // Active 3-round EAGLE-3 opening probe
            if (eagle_probe_rem > 0) {
                --eagle_probe_rem;
                if (eagle_probe_rem == 0) {
                    eagle_probe_done = true;
                    eagle_steady_rounds = 0;
                    eagle_under_streak = 0;
                    if (eagle_rate_ema > dflash_rate_ema * 1.02f) {
                        return false; // EAGLE-3 wins -> stay in EAGLE-3
                    }
                    // DFlash2 wins or ties within 2% -> immediately promote back to DFlash2
                    state.prefer_dflash = true;
                    state.dflash_cur_block = std::max(4, std::min(state.dflash_cur_block, df_B_cfg));
                    state.dflash_probe_rounds = 0;
                    state.dflash_probe_acc = 0;
                    state.dflash_json_burst = false;
                    state.dflash_cooldown = 0;
                    state.eagle_high_streak = 0;
                    state.dflash_low_streak = 0;
                    state.dflash_marginal_streak = 0;
                    state.dflash_rounds_in_burst = 0;
                    evict_zero_streak = 0;
                    dflash_under_streak = 0;
                    return true;
                }
                return false;
            }

            if (start_eagle_first && state.dflash_cooldown > 0) {
                --state.dflash_cooldown;
                state.eagle_high_streak = 0;
                return false;
            }

            // Steady-state EAGLE-3: high-acceptance streak -> promote / probe DFlash2
            if (start_eagle_first && max_eagle_acc <= 3) {
                if (n_acc >= max_eagle_acc) {
                    ++state.eagle_high_streak;
                    if (state.eagle_high_streak >= 3) {
                        state.prefer_dflash = true;
                        state.dflash_cur_block = std::min(8, df_B_cfg);
                        state.dflash_ema_acc = std::max(state.dflash_ema_acc, static_cast<float>(n_acc));
                        state.dflash_probe_rounds = 0;
                        state.dflash_probe_acc = 0;
                        state.dflash_json_burst = false;
                        state.dflash_cooldown = 0;
                        state.eagle_high_streak = 0;
                        state.dflash_low_streak = 0;
                        state.dflash_marginal_streak = 0;
                        state.dflash_rounds_in_burst = 0;
                        evict_zero_streak = 0;
                        dflash_under_streak = 0;
                        eagle_under_streak = 0;
                        eagle_steady_rounds = 0;
                        dflash_recheck_rem = 2;
                        dflash_rate_init = false;
                        return true;
                    }
                } else {
                    state.eagle_high_streak = 0;
                }
            } else if (n_acc >= 7) {
                ++state.eagle_high_streak;
                if (state.eagle_high_streak >= 2) {
                    state.prefer_dflash = true;
                    state.dflash_cur_block = (n_acc >= 9 && df_B_cfg >= 16)
                        ? std::min(16, df_B_cfg)
                        : std::min(12, df_B_cfg);
                    state.dflash_ema_acc = std::max(state.dflash_ema_acc, static_cast<float>(n_acc));
                    state.dflash_probe_rounds = 0;
                    state.dflash_probe_acc = 0;
                    state.dflash_json_burst = false;
                    state.dflash_cooldown = 0;
                    state.eagle_high_streak = 0;
                    state.dflash_low_streak = 0;
                    state.dflash_marginal_streak = 0;
                    state.dflash_rounds_in_burst = 0;
                    evict_zero_streak = 0;
                    dflash_under_streak = 0;
                    eagle_under_streak = 0;
                    eagle_steady_rounds = 0;
                    if (start_eagle_first) {
                        dflash_recheck_rem = 2;
                        dflash_rate_init = false;
                    }
                    return true;
                }
            } else {
                state.eagle_high_streak = 0;
            }

            // Steady-state EAGLE-3: eagle_rate_ema < dflash_rate_ema * 0.98f for 2 consecutive rounds -> promote back to DFlash2
            ++eagle_steady_rounds;
            if (eagle_probe_done && dflash_rate_init && eagle_rate_ema < dflash_rate_ema * 0.98f) {
                ++eagle_under_streak;
            } else {
                eagle_under_streak = 0;
            }
            if (eagle_under_streak >= 2) {
                state.prefer_dflash = true;
                state.dflash_cur_block = std::max(4, std::min(state.dflash_cur_block, df_B_cfg));
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = false;
                state.dflash_cooldown = 0;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                evict_zero_streak = 0;
                dflash_under_streak = 0;
                eagle_under_streak = 0;
                eagle_steady_rounds = 0;
                return true;
            }

            // Every 32 steady EAGLE rounds when EAGLE < 125 tok/s -> 2-round DFlash2 re-check
            // (never interrupts EAGLE-3 cruising at >= 125 tok/s; [/THINK]->Code is handled immediately by on_think_end()).
            if (eagle_steady_rounds >= 32) {
                eagle_steady_rounds = 0;
                if (eagle_rate_ema < 125.0f) {
                    state.prefer_dflash = true;
                    if (state.eagle_ema_acc >= 3.5f && df_B_cfg >= 12) {
                        state.dflash_cur_block = std::min(12, df_B_cfg);
                    } else {
                        state.dflash_cur_block = (evict_cfg.pa_sat_b > 0)
                            ? std::min(8, std::max(4, df_B_cfg))
                            : std::max(4, std::min(state.dflash_cur_block, df_B_cfg));
                    }
                    state.dflash_probe_rounds = 0;
                    state.dflash_probe_acc = 0;
                    state.dflash_json_burst = false;
                    state.dflash_cooldown = 0;
                    state.eagle_high_streak = 0;
                    state.dflash_low_streak = 0;
                    state.dflash_marginal_streak = 0;
                    state.dflash_rounds_in_burst = 0;
                    evict_zero_streak = 0;
                    dflash_under_streak = 0;
                    eagle_under_streak = 0;
                    dflash_recheck_rem = 2;
                    dflash_rate_init = false;
                    return true;
                }
            }
            return false;
        }

        if (json_promote) {
            state.prefer_dflash = true;
            state.dflash_cur_block = df_B_cfg;
            state.dflash_ema_acc = 6.5f;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            state.dflash_json_burst = true;
            state.dflash_cooldown = 0;
            state.eagle_high_streak = 0;
            evict_zero_streak = 0;
            return true;
        }
        if (state.dflash_cooldown > 0) {
            --state.dflash_cooldown;
            return false;
        }
        // Unlock lean B in {4, 6, 8} DFlash2 immediately without n_acc >= 8 x 2 lockout!
        if (n_acc >= 2 || state.eagle_ema_acc >= 1.5f) {
            state.prefer_dflash = true;
            if (n_acc >= 5) {
                state.dflash_cur_block = std::min(8, df_B_cfg);
            } else if (n_acc >= 3) {
                state.dflash_cur_block = std::min(6, df_B_cfg);
            } else {
                state.dflash_cur_block = std::min(4, df_B_cfg);
            }
            state.dflash_ema_acc = std::max(2.0f, static_cast<float>(n_acc));
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            state.dflash_json_burst = false;
            state.eagle_high_streak = 0;
            state.dflash_low_streak = 0;
            state.dflash_marginal_streak = 0;
            state.dflash_rounds_in_burst = 0;
            evict_zero_streak = 0;
            return true;
        }
        return false;
    }

    void sam_thresholds(bool v11_router, int env_match_override, int env_draft_override,
                        int& out_min_match, int& out_min_draft) const {
        dflash_sam_thresholds(
            state.dflash_cur_block, v11_router,
            env_match_override, env_draft_override,
            out_min_match, out_min_draft);
    }
};

// Batched DFlash routing mirrors C1 hybrid gating: allow the initial round to
// seed controller state, then honor prefer_dflash/cooldown (including demotion
// return from on_dflash_round) instead of keeping a demoted batch sticky.
inline bool batch_dflash_router_allows(const DualDrafterState& st,
                                       bool hybrid_dflash,
                                       bool multistem_tree) {
    if (!hybrid_dflash && !multistem_tree) return true;
    if (st.prefer_dflash) return true;
    if (multistem_tree && st.dflash_cooldown == 0) return true;
    return st.dflash_total_rounds == 0;
}

}  // namespace chonk
