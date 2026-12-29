// Standalone Host Unit Tests for V12 EVICT Dynamic Block Selector &
// HybridDrafterController (`SPARK_V12_EVICT_DFLASH=1`)
//
// Build & Run (macOS / Linux):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Isrc tests/test_v12_evict.cpp -o /tmp/test_v12_evict && /tmp/test_v12_evict

#include "content_hint.hpp"
#include "mtp_adaptive.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using chonk::EvictBlockConfig;
using chonk::HybridDrafterController;
using chonk::evict_dflash_block_to_switch_idx;
using chonk::quantize_dflash_block;
using chonk::select_evict_dflash_block;

static float ref_throughput(const float* top1_probs, int B,
                            float t_draft_ms, float t_base_ms, float t_per_tok_ms) {
    float surv = 1.0f;
    float exp_toks = 1.0f;
    for (int t = 1; t < B; ++t) {
        float p = top1_probs[t - 1];
        if (!(p > 0.0f)) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        surv *= p;
        exp_toks += surv;
    }
    float denom = t_draft_ms + t_base_ms + t_per_tok_ms * static_cast<float>(B);
    if (denom < 1e-6f) denom = 1e-6f;
    return exp_toks / denom;
}

static int ref_select_evict(const float* top1_probs, int max_b,
                            float t_draft_ms, float t_base_ms, float t_per_tok_ms) {
    const int buckets[5] = {4, 6, 8, 12, 16};
    int best_b = 4;
    float best_r = -1.0f;
    for (int B : buckets) {
        if (B > max_b) continue;
        float r = ref_throughput(top1_probs, B, t_draft_ms, t_base_ms, t_per_tok_ms);
        if (best_r < 0.0f || r > best_r) {
            best_r = r;
            best_b = B;
        }
    }
    return best_b;
}

static void fill_const(float* arr, int n, float p) {
    for (int i = 0; i < n; ++i) arr[i] = p;
}

struct XorShift32 {
    uint32_t s = 0x12345678u;
    float u01() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return static_cast<float>(s & 0xFFFFFFu) / 16777216.0f;
    }
};

int main() {
    const EvictBlockConfig cfg{}; // t_draft=1.20, t_base=8.50, t_per_tok=0.95, max_b=16

    // 1. Workload profiles: JSON (-> B=16), Code (-> B=8..12), Prose (-> B=4..6)
    {
        float probs[15];

        // JSON: high structural predictability (p = 0.95) -> B = 16
        fill_const(probs, 15, 0.95f);
        const int b_json = select_evict_dflash_block(probs, cfg);
        std::printf("  [JSON  p=0.95] B* = %d\n", b_json);
        assert(b_json == 16);

        // JSON with slight decay (0.98 down to 0.90) -> B = 16
        for (int i = 0; i < 15; ++i) probs[i] = 0.98f - 0.005f * static_cast<float>(i);
        const int b_json_decay = select_evict_dflash_block(probs, cfg);
        std::printf("  [JSON  decay ] B* = %d\n", b_json_decay);
        assert(b_json_decay == 16);

        // Code (moderate-high): p = 0.80 -> B = 8; p = 0.88 -> B = 12
        fill_const(probs, 15, 0.80f);
        const int b_code_80 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Code  p=0.80] B* = %d\n", b_code_80);
        assert(b_code_80 == 8);

        fill_const(probs, 15, 0.88f);
        const int b_code_88 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Code  p=0.88] B* = %d\n", b_code_88);
        assert(b_code_88 == 12);

        // Prose (low-moderate): p = 0.60 -> B = 4; p = 0.72 -> B = 6
        fill_const(probs, 15, 0.60f);
        const int b_prose_60 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Prose p=0.60] B* = %d\n", b_prose_60);
        assert(b_prose_60 == 4);

        fill_const(probs, 15, 0.72f);
        const int b_prose_72 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Prose p=0.72] B* = %d\n", b_prose_72);
        assert(b_prose_72 == 6);

        // Sharp horizon drop: high confidence on tokens 1..5, then uncertainty cliff -> B = 6
        for (int i = 0; i < 15; ++i) probs[i] = (i < 5) ? 0.95f : 0.10f;
        const int b_cliff = select_evict_dflash_block(probs, cfg);
        std::printf("  [Cliff @5    ] B* = %d\n", b_cliff);
        assert(b_cliff == 6);
    }

    // 2. Edge cases: p=0, p=1, max_b=8, small max_b, nullptr, NaN/out-of-range
    {
        float probs[15];

        // p = 0 everywhere -> smallest bucket B = 4
        fill_const(probs, 15, 0.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        assert(select_evict_dflash_block(probs, 8, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);

        // p = 1 everywhere -> largest allowed bucket
        fill_const(probs, 15, 1.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 16);
        assert(select_evict_dflash_block(probs, 12, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 12);
        assert(select_evict_dflash_block(probs, 8,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);
        assert(select_evict_dflash_block(probs, 6,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 6);
        assert(select_evict_dflash_block(probs, 4,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);

        // max_b = 8 on JSON (p = 0.95) -> capped at 8
        fill_const(probs, 15, 0.95f);
        assert(select_evict_dflash_block(probs, 8, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);

        // Non-bucket max_b=10 on p=1 -> largest bucket <= 10 is 8
        fill_const(probs, 15, 1.0f);
        assert(select_evict_dflash_block(probs, 10, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);

        // Tiny / invalid max_b & nullptr
        assert(select_evict_dflash_block(nullptr, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        assert(select_evict_dflash_block(probs, 3, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 3);
        assert(select_evict_dflash_block(probs, 2, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 2);
        assert(select_evict_dflash_block(probs, 1, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 0);
        assert(select_evict_dflash_block(probs, 0, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 0);

        // NaN, negative, >1.0 clamping safety
        fill_const(probs, 15, NAN);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        fill_const(probs, 15, -5.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        fill_const(probs, 15, 3.5f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 16);
    }

    // 3. Brute-force reference parity across 500 random probability profiles & cost regimes
    {
        XorShift32 rng;
        float probs[15];
        for (int trial = 0; trial < 500; ++trial) {
            const float base_p = 0.25f + 0.74f * rng.u01();
            for (int i = 0; i < 15; ++i) {
                float jitter = (rng.u01() - 0.5f) * 0.25f;
                probs[i] = std::max(0.0f, std::min(1.0f, base_p + jitter));
            }
            const int max_bs[4] = {4, 8, 12, 16};
            const int max_b = max_bs[trial & 3];
            const float td = 0.5f + 2.0f * rng.u01();
            const float tb = 4.0f + 10.0f * rng.u01();
            const float tp = 0.2f + 1.8f * rng.u01();
            const int got = select_evict_dflash_block(probs, max_b, td, tb, tp);
            const int ref = ref_select_evict(probs, max_b, td, tb, tp);
            assert(got == ref);
            assert(got == 4 || got == 6 || got == 8 || got == 12 || got == 16);
            assert(got <= max_b);
        }
    }

    // 4. CUDA 13 Conditional SWITCH bucket index mapping & lean bucket quantization
    {
        assert(evict_dflash_block_to_switch_idx(4)  == 0);
        assert(evict_dflash_block_to_switch_idx(6)  == 1);
        assert(evict_dflash_block_to_switch_idx(8)  == 2);
        assert(evict_dflash_block_to_switch_idx(12) == 3);
        assert(evict_dflash_block_to_switch_idx(16) == 4);

        for (int target : {4, 6, 8, 12, 16}) {
            for (int max_rem = 2; max_rem <= 64; ++max_rem) {
                const int b = quantize_dflash_block(target, 16, max_rem, 4096, false, /*allow_lean_buckets=*/true);
                assert(b == 4 || b == 6 || b == 8 || b == 12 || b == 16);
            }
        }
        assert(quantize_dflash_block(16, 16, 4, 4096, false, true) == 4);
        assert(quantize_dflash_block(16, 16, 6, 4096, false, true) == 6);
        assert(quantize_dflash_block(6,  16, 32, 4096, false, true) == 6);
        assert(quantize_dflash_block(4,  16, 32, 4096, false, true) == 4);
    }

    // 5. HybridDrafterController: default v11 lockout vs SPARK_V12_EVICT_DFLASH=1 Prose unlock
    {
        // Default mode (evict_prose_enabled == false): preserves v11 n_acc >= 8 x 2 lockout
        HybridDrafterController ctrl_v11;
        ctrl_v11.evict_prose_enabled = false;
        ctrl_v11.reset(/*start_dflash=*/false, 16);
        assert(!ctrl_v11.state.prefer_dflash);
        for (int acc : {2, 3, 4, 5, 6, 7}) {
            assert(!ctrl_v11.on_eagle_round(acc, false));
            assert(!ctrl_v11.state.prefer_dflash);
        }
        assert(!ctrl_v11.on_eagle_round(8, false));
        assert(ctrl_v11.on_eagle_round(8, false));
        assert(ctrl_v11.state.prefer_dflash && ctrl_v11.state.dflash_cur_block == 16);

        // Opt-in EVICT mode (evict_prose_enabled == true): unlocks lean B in {4, 6, 8} on Prose immediately!
        HybridDrafterController ctrl_v12;
        ctrl_v12.evict_prose_enabled = true;
        ctrl_v12.reset(/*start_dflash=*/false, 16);
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 6);

        // Prose round: stays in DFlash2 at B=4..6 (does NOT demote on n_acc=2!)
        float prose_p[15];
        fill_const(prose_p, 15, 0.62f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/2, /*df_B=*/6, 2.0f, 0.1f, 2.1f, prose_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 4);
        assert(ctrl_v12.select_block(prose_p, 100, 1024) == 4);

        // Transition to Code -> smoothly scales up to B=8
        float code_p[15];
        fill_const(code_p, 15, 0.82f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/5, /*df_B=*/8, 4.5f, 0.2f, 4.8f, code_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 8);

        // Transition to JSON -> smoothly scales up to B=16
        float json_p[15];
        fill_const(json_p, 15, 0.95f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/12, /*df_B=*/16, 11.2f, 0.45f, 11.2f, json_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 16);

        // Sustained n_acc == 0 collapse -> demotes cleanly to EAGLE-3 with cooldown=4
        ctrl_v12.state.dflash_ema_acc = 0.8f;
        assert(!ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(!ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(!ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cooldown == 4);

        // After cooldown expires, EAGLE-3 round with n_acc=3 re-promotes to lean B=6 without n_acc>=8x2 lockout!
        for (int c = 0; c < 4; ++c) {
            assert(!ctrl_v12.on_eagle_round(3, false));
        }
        assert(ctrl_v12.on_eagle_round(3, false));
        assert(ctrl_v12.state.prefer_dflash && ctrl_v12.state.dflash_cur_block == 6);

        // SAM thresholds keep floor >= 8 (avoids noisy 4/6-token SAM verifications on Code)
        int mm = 0, md = 0;
        ctrl_v12.state.dflash_cur_block = 6;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 8 && md == 8);
        ctrl_v12.state.dflash_cur_block = 4;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 8 && md == 8);
        ctrl_v12.state.dflash_cur_block = 12;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 12 && md == 12);
        ctrl_v12.state.dflash_cur_block = 16;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 16 && md == 16);

        // Env flag parsing (`SPARK_V12_EVICT_DFLASH=1` vs `0`)
        setenv("SPARK_V12_EVICT_DFLASH", "true", 1);
        HybridDrafterController env_ctrl;
        env_ctrl.configure_from_env(16);
        assert(env_ctrl.evict_prose_enabled);
        setenv("SPARK_V12_EVICT_DFLASH", "YES", 1);
        env_ctrl.configure_from_env(16);
        assert(env_ctrl.evict_prose_enabled);
        setenv("SPARK_V12_EVICT_DFLASH", "off", 1);
        env_ctrl.configure_from_env(16);
        assert(!env_ctrl.evict_prose_enabled);
        setenv("SPARK_V12_EVICT_DFLASH", "0", 1);
        env_ctrl.configure_from_env(16);
        assert(!env_ctrl.evict_prose_enabled);
        unsetenv("SPARK_V12_EVICT_DFLASH");
    }

    // 6. HybridDrafterController: Unified Multi-Stem Beam-3 mode (`SPARK_V12_MULTISTEM_TREE=1`)
    {
        setenv("SPARK_V12_MULTISTEM_TREE", "1", 1);
        HybridDrafterController ms_ctrl;
        ms_ctrl.configure_from_env(16);
        assert(ms_ctrl.multistem_tree_enabled);
        ms_ctrl.reset(/*start_dflash=*/false, 16);
        assert(ms_ctrl.state.prefer_dflash);
        assert(ms_ctrl.state.dflash_cur_block == 8);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 8);

        // Prose (ema < 4.5): stays active in Multi-Stem DFlash2 at B=8
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/3, /*df_B=*/8, 3.0f, 0.12f, 3.2f));
        assert(ms_ctrl.state.prefer_dflash);
        assert(ms_ctrl.state.dflash_cur_block == 8);

        // Code (4.5 <= ema < 7.5): scales up to B=12
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/7, /*df_B=*/8, 6.2f, 0.25f, 6.8f));
        assert(ms_ctrl.state.dflash_ema_acc >= 4.5f && ms_ctrl.state.dflash_ema_acc < 7.5f);
        assert(ms_ctrl.state.dflash_cur_block == 12);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 12);

        // Struct (ema >= 7.5): scales up to B=16
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/11, /*df_B=*/12, 12.0f, 0.55f, 12.0f));
        assert(ms_ctrl.state.dflash_ema_acc >= 7.5f);
        assert(ms_ctrl.state.dflash_cur_block == 16);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 16);

        // json_burst forces B=16 even if ema < 7.5
        ms_ctrl.state.dflash_ema_acc = 3.0f;
        ms_ctrl.state.dflash_json_burst = true;
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/3, /*df_B=*/16, 3.0f, 0.1f, 3.0f));
        assert(ms_ctrl.state.dflash_cur_block == 16);

        // Sustained n_acc==0 collapse -> demotes with cooldown=4, then quickly re-promotes at B=8
        ms_ctrl.state.dflash_json_burst = false;
        ms_ctrl.state.dflash_ema_acc = 0.8f;
        assert(!ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(!ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(!ms_ctrl.state.prefer_dflash && ms_ctrl.state.dflash_cooldown == 4);
        for (int c = 0; c < 4; ++c) assert(!ms_ctrl.on_eagle_round(2, false));
        assert(ms_ctrl.on_eagle_round(2, false));
        assert(ms_ctrl.state.prefer_dflash && ms_ctrl.state.dflash_cur_block == 8);

        setenv("SPARK_V12_MULTISTEM_TREE", "0", 1);
        ms_ctrl.configure_from_env(16);
        assert(!ms_ctrl.multistem_tree_enabled);
        unsetenv("SPARK_V12_MULTISTEM_TREE");
    }

    // 7. V12 W6-A: PA-Aware Piecewise Latency Model across all 5 buckets {4, 6, 8, 12, 16} + env overrides
    {
        setenv("SPARK_V12_EVICT_DFLASH", "1", 1);
        setenv("SPARK_V12_PA_MOE_SPEC", "1", 1);
        HybridDrafterController pa_ctrl;
        pa_ctrl.configure_from_env(16);
        assert(pa_ctrl.evict_prose_enabled);
        assert(std::fabs(pa_ctrl.evict_cfg.t_draft_ms - 1.65f) < 1e-5f);
        assert(std::fabs(pa_ctrl.evict_cfg.t_base_ms - 16.50f) < 1e-5f);
        assert(std::fabs(pa_ctrl.evict_cfg.t_per_tok_ms - 1.05f) < 1e-5f);
        assert(pa_ctrl.evict_cfg.pa_sat_b == 8);
        assert(std::fabs(pa_ctrl.evict_cfg.t_per_tok_hi_ms - 0.50f) < 1e-5f);

        // Reset with pa_sat_b > 0 starts at B=8 (not B=6)
        pa_ctrl.reset(/*start_dflash=*/false, 16);
        assert(pa_ctrl.state.prefer_dflash);
        assert(pa_ctrl.state.dflash_cur_block == 8);

        // Hit all 5 buckets {4, 6, 8, 12, 16} under PA-aware piecewise cost curve
        float probs[15];
        fill_const(probs, 15, 0.35f);
        assert(select_evict_dflash_block(probs, pa_ctrl.evict_cfg) == 4);

        fill_const(probs, 15, 0.65f);
        assert(select_evict_dflash_block(probs, pa_ctrl.evict_cfg) == 6);

        fill_const(probs, 15, 0.74f);
        assert(select_evict_dflash_block(probs, pa_ctrl.evict_cfg) == 8);

        fill_const(probs, 15, 0.80f);
        assert(select_evict_dflash_block(probs, pa_ctrl.evict_cfg) == 12);

        fill_const(probs, 15, 0.90f);
        assert(select_evict_dflash_block(probs, pa_ctrl.evict_cfg) == 16);

        // Brute-force parity check for piecewise latency across 300 random profiles
        XorShift32 rng;
        for (int trial = 0; trial < 300; ++trial) {
            const float base_p = 0.25f + 0.74f * rng.u01();
            for (int i = 0; i < 15; ++i) {
                float jitter = (rng.u01() - 0.5f) * 0.25f;
                probs[i] = std::max(0.0f, std::min(1.0f, base_p + jitter));
            }
            const int got = select_evict_dflash_block(probs, pa_ctrl.evict_cfg);
            const int buckets[5] = {4, 6, 8, 12, 16};
            int ref_b = 4;
            float best_r = -1.0f;
            for (int B : buckets) {
                float surv = 1.0f, exp_t = 1.0f;
                for (int t = 1; t < B; ++t) { surv *= probs[t - 1]; exp_t += surv; }
                const float denom = (B > pa_ctrl.evict_cfg.pa_sat_b)
                    ? (pa_ctrl.evict_cfg.t_draft_ms + pa_ctrl.evict_cfg.t_base_ms +
                       pa_ctrl.evict_cfg.t_per_tok_ms * static_cast<float>(pa_ctrl.evict_cfg.pa_sat_b) +
                       pa_ctrl.evict_cfg.t_per_tok_hi_ms * static_cast<float>(B - pa_ctrl.evict_cfg.pa_sat_b))
                    : (pa_ctrl.evict_cfg.t_draft_ms + pa_ctrl.evict_cfg.t_base_ms +
                       pa_ctrl.evict_cfg.t_per_tok_ms * static_cast<float>(B));
                const float r = exp_t / denom;
                if (best_r < 0.0f || r > best_r) { best_r = r; ref_b = B; }
            }
            assert(got == ref_b);
        }

        // Env overrides for individual EVICT latency parameters
        setenv("SPARK_V12_EVICT_T_DRAFT", "2.0", 1);
        setenv("SPARK_V12_EVICT_T_BASE", "14.0", 1);
        setenv("SPARK_V12_EVICT_T_LO", "1.2", 1);
        setenv("SPARK_V12_EVICT_T_HI", "0.4", 1);
        setenv("SPARK_V12_EVICT_PA_SAT_B", "6", 1);
        pa_ctrl.configure_from_env(16);
        assert(std::fabs(pa_ctrl.evict_cfg.t_draft_ms - 2.0f) < 1e-5f);
        assert(std::fabs(pa_ctrl.evict_cfg.t_base_ms - 14.0f) < 1e-5f);
        assert(std::fabs(pa_ctrl.evict_cfg.t_per_tok_ms - 1.2f) < 1e-5f);
        assert(std::fabs(pa_ctrl.evict_cfg.t_per_tok_hi_ms - 0.4f) < 1e-5f);
        assert(pa_ctrl.evict_cfg.pa_sat_b == 6);

        unsetenv("SPARK_V12_EVICT_T_DRAFT");
        unsetenv("SPARK_V12_EVICT_T_BASE");
        unsetenv("SPARK_V12_EVICT_T_LO");
        unsetenv("SPARK_V12_EVICT_T_HI");
        unsetenv("SPARK_V12_EVICT_PA_SAT_B");
        unsetenv("SPARK_V12_PA_MOE_SPEC");
        unsetenv("SPARK_V12_EVICT_DFLASH");
    }

    // 8. V12 W6-A: Calibrated slot_q_ema[15] + df_e_acc_ema when valid_len > 0
    {
        setenv("SPARK_V12_EVICT_DFLASH", "1", 1);
        setenv("SPARK_V12_PA_MOE_SPEC", "1", 1);
        HybridDrafterController cal_ctrl;
        cal_ctrl.configure_from_env(16);
        cal_ctrl.hybrid_dflash = false;
        cal_ctrl.reset(false, 16);
        assert(!cal_ctrl.slot_q_init);

        // Initialize with measured slots 0..6 = 0.85, extrapolated 7..14 = 0.85
        float p_over[15];
        fill_const(p_over, 15, 0.85f);
        // Drafter predicts e_acc=5.2 but only 1 token is actually accepted repeatedly -> calibration pulls q down
        for (int r = 0; r < 6; ++r) {
            cal_ctrl.on_dflash_round(/*n_acc=*/1, /*df_B=*/8, /*e_acc=*/5.2f, 0.30f, 5.6f, p_over, /*valid_len=*/7, 0.0f);
        }
        assert(cal_ctrl.slot_q_init);
        // Raw p=0.85 under PA config would pick B=12..16, but calibrated (~0.85 * 0.80 = 0.68) picks leaner B=6!
        assert(select_evict_dflash_block(p_over, cal_ctrl.evict_cfg) >= 12);
        assert(cal_ctrl.state.dflash_cur_block <= 8);

        // Verify different alphas for measured (0..valid_len-1, alpha=0.45) vs extrapolated (valid_len..14, alpha=0.25)
        float p_step[15];
        fill_const(p_step, 15, 0.45f);
        const float before_m = cal_ctrl.slot_q_ema[0];
        const float before_e = cal_ctrl.slot_q_ema[10];
        cal_ctrl.on_dflash_round(/*n_acc=*/1, /*df_B=*/8, /*e_acc=*/2.0f, 0.05f, 2.0f, p_step, /*valid_len=*/7, 0.0f);
        assert(std::fabs(cal_ctrl.slot_q_ema[0]  - (before_m + 0.45f * (0.45f - before_m))) < 1e-5f);
        assert(std::fabs(cal_ctrl.slot_q_ema[10] - (before_e + 0.25f * (0.45f - before_e))) < 1e-5f);

        unsetenv("SPARK_V12_PA_MOE_SPEC");
        unsetenv("SPARK_V12_EVICT_DFLASH");
    }

    // 9. V12 W6-A: Measured-Rate Dual-Drafter Bandit
    {
        auto make_bandit_ctrl = []() {
            HybridDrafterController c;
            c.evict_prose_enabled = true;
            c.multistem_tree_enabled = false;
            c.hybrid_dflash = true;
            c.evict_cfg.t_draft_ms      = 1.65f;
            c.evict_cfg.t_base_ms       = 16.50f;
            c.evict_cfg.t_per_tok_ms    = 1.05f;
            c.evict_cfg.pa_sat_b        = 8;
            c.evict_cfg.t_per_tok_hi_ms = 0.50f;
            c.reset(false, 16);
            return c;
        };

        auto round_ms_for_rate = [](int n_acc, float rate_tok_s) -> float {
            return 1000.0f * static_cast<float>(n_acc + 1) / rate_tok_s;
        };

        // 9a. Prose (df=105, eg=91 -> 3-round EAGLE probe -> returns to & stays in DFlash2)
        {
            auto ctrl = make_bandit_ctrl();
            float p[15]; fill_const(p, 15, 0.65f);
            // Opening 4 DFlash2 rounds at 105 tok/s (< 118.0f) -> triggers 3-round probe on round 4
            for (int r = 0; r < 3; ++r) {
                assert(!ctrl.on_dflash_round(2, ctrl.state.dflash_cur_block, 2.2f, 0.1f, 2.4f, p, 5, round_ms_for_rate(2, 105.0f)));
                assert(ctrl.state.prefer_dflash);
            }
            assert(ctrl.on_dflash_round(2, ctrl.state.dflash_cur_block, 2.2f, 0.1f, 2.4f, p, 5, round_ms_for_rate(2, 105.0f)));
            assert(!ctrl.state.prefer_dflash && ctrl.eagle_probe_rem == 3);

            // 3-round EAGLE-3 probe at 91 tok/s -> immediately promotes back to DFlash2 on round 3!
            for (int r = 0; r < 2; ++r) {
                assert(!ctrl.on_eagle_round(2, false, round_ms_for_rate(2, 91.0f)));
                assert(!ctrl.state.prefer_dflash);
            }
            assert(ctrl.on_eagle_round(2, false, round_ms_for_rate(2, 91.0f)));
            assert(ctrl.state.prefer_dflash && ctrl.eagle_probe_done && ctrl.eagle_probe_rem == 0);

            // Steady state: stays in DFlash2 for 20 rounds
            for (int r = 0; r < 20; ++r) {
                assert(!ctrl.on_dflash_round(2, ctrl.state.dflash_cur_block, 2.2f, 0.1f, 2.4f, p, 5, round_ms_for_rate(2, 105.0f)));
                assert(ctrl.state.prefer_dflash);
            }
            std::puts("  [Bandit Prose df=105 eg=91] -> 3-round probe, stays DFlash2 OK");
        }

        // 9b. tlwu Code (df=114, eg=120 -> 3-round probe -> switches to & stays in EAGLE-3)
        {
            auto ctrl = make_bandit_ctrl();
            float p[15]; fill_const(p, 15, 0.74f);
            for (int r = 0; r < 3; ++r) {
                assert(!ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p, 7, round_ms_for_rate(3, 114.0f)));
            }
            assert(ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p, 7, round_ms_for_rate(3, 114.0f)));
            assert(!ctrl.state.prefer_dflash && ctrl.eagle_probe_rem == 3);

            // 3-round EAGLE-3 probe at 120 tok/s (120 > 114 * 1.02 = 116.28) -> stays in EAGLE-3!
            for (int r = 0; r < 3; ++r) {
                assert(!ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f)));
                assert(!ctrl.state.prefer_dflash);
            }
            assert(ctrl.eagle_probe_done && !ctrl.state.prefer_dflash);

            // Steady-state EAGLE-3 at 120 tok/s stays in EAGLE-3 until 32-round re-check,
            // and 2-round re-check at df=114 returns cleanly to EAGLE-3!
            for (int r = 0; r < 31; ++r) {
                assert(!ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f)));
            }
            // Round 32 triggers 2-round DFlash2 re-check
            assert(ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f)));
            assert(ctrl.state.prefer_dflash && ctrl.dflash_recheck_rem == 2);
            // DFlash2 still at 114 -> after 2 rounds demotes right back to EAGLE-3
            assert(!ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p, 7, round_ms_for_rate(3, 114.0f)));
            assert(ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p, 7, round_ms_for_rate(3, 114.0f)));
            assert(!ctrl.state.prefer_dflash && ctrl.dflash_recheck_rem == 0);
            std::puts("  [Bandit tlwu Code df=114 eg=120] -> switches to EAGLE-3 OK");
        }

        // 9c. Wave 3 Code (df=132 >= 118 -> 0 EAGLE rounds, stays directly in DFlash2!)
        {
            auto ctrl = make_bandit_ctrl();
            float p[15]; fill_const(p, 15, 0.80f);
            int eagle_rounds = 0;
            for (int r = 0; r < 24; ++r) {
                const bool demote = ctrl.on_dflash_round(
                    4, ctrl.state.dflash_cur_block, 4.0f, 0.18f, 4.3f, p, 7, round_ms_for_rate(4, 132.0f));
                assert(!demote);
                assert(ctrl.state.prefer_dflash);
                if (!ctrl.state.prefer_dflash) ++eagle_rounds;
            }
            assert(eagle_rounds == 0);
            assert(ctrl.eagle_probe_done && !ctrl.eagle_rate_init);
            std::puts("  [Bandit Wave3 Code df=132] -> 0 EAGLE rounds, stays DFlash2 OK");
        }

        // 9d. Structured (df=265 -> 0 EAGLE rounds!)
        {
            auto ctrl = make_bandit_ctrl();
            float p[15]; fill_const(p, 15, 0.94f);
            int eagle_rounds = 0;
            for (int r = 0; r < 25; ++r) {
                const bool demote = ctrl.on_dflash_round(
                    10, ctrl.state.dflash_cur_block, 9.5f, 0.45f, 10.5f, p, 11, round_ms_for_rate(10, 265.0f));
                assert(!demote);
                assert(ctrl.state.prefer_dflash);
                if (!ctrl.state.prefer_dflash) ++eagle_rounds;
            }
            assert(eagle_rounds == 0);
            assert(ctrl.eagle_probe_done);
            std::puts("  [Bandit Structured df=265] -> 0 EAGLE rounds OK");
        }

        // 9e. Code -> Prose transition (both immediate eagle<df*0.98 x 2 AND 32-round re-check)
        {
            // Immediate drop: Code (df=114, eg=120) -> Prose (eg=91, df=105)
            auto ctrl = make_bandit_ctrl();
            float p_code[15]; fill_const(p_code, 15, 0.74f);
            float p_prose[15]; fill_const(p_prose, 15, 0.65f);
            for (int r = 0; r < 4; ++r) {
                ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_code, 7, round_ms_for_rate(3, 114.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f));
            }
            assert(!ctrl.state.prefer_dflash);
            // Prose begins: EAGLE drops to 91 (< 114 * 0.98 = 111.72) -> promotes back to DFlash2 in 2 rounds!
            assert(!ctrl.on_eagle_round(2, false, round_ms_for_rate(2, 91.0f)));
            assert(ctrl.on_eagle_round(2, false, round_ms_for_rate(2, 91.0f)));
            assert(ctrl.state.prefer_dflash);
            // Stays in DFlash2 at 105 tok/s
            for (int r = 0; r < 10; ++r) {
                assert(!ctrl.on_dflash_round(2, ctrl.state.dflash_cur_block, 2.2f, 0.1f, 2.4f, p_prose, 5, round_ms_for_rate(2, 105.0f)));
                assert(ctrl.state.prefer_dflash);
            }

            // Subtle shift caught by 32-round periodic re-check:
            // Code (df=105, eg=120) -> new regime where eg=112 (>= 105*0.98) and df=122!
            auto ctrl2 = make_bandit_ctrl();
            for (int r = 0; r < 4; ++r) {
                ctrl2.on_dflash_round(3, ctrl2.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_code, 7, round_ms_for_rate(3, 105.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl2.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f));
            }
            assert(!ctrl2.state.prefer_dflash);
            for (int r = 0; r < 31; ++r) {
                assert(!ctrl2.on_eagle_round(3, false, round_ms_for_rate(3, 112.0f)));
            }
            assert(ctrl2.on_eagle_round(3, false, round_ms_for_rate(3, 112.0f)));
            assert(ctrl2.state.prefer_dflash && ctrl2.dflash_recheck_rem == 2);
            // Re-check measures df=122 >= 112*0.98 -> stays in DFlash2!
            assert(!ctrl2.on_dflash_round(4, ctrl2.state.dflash_cur_block, 4.0f, 0.18f, 4.2f, p_prose, 7, round_ms_for_rate(4, 122.0f)));
            assert(!ctrl2.on_dflash_round(4, ctrl2.state.dflash_cur_block, 4.0f, 0.18f, 4.2f, p_prose, 7, round_ms_for_rate(4, 122.0f)));
            assert(ctrl2.state.prefer_dflash && ctrl2.dflash_recheck_rem == 0);
            std::puts("  [Bandit Code->Prose transition] OK");
        }

        // 9f. [THINK] -> JSON transition (from EAGLE-3 AND from DFlash2) + EAGLE n_acc>=7x2 + DFlash2 steady demotion
        {
            // From EAGLE-3: json_promote immediately jumps to DFlash2 B=16 with dflash_json_burst=true
            auto ctrl = make_bandit_ctrl();
            float p_think[15]; fill_const(p_think, 15, 0.74f);
            float p_json[15];  fill_const(p_json, 15, 0.95f);
            for (int r = 0; r < 4; ++r) {
                ctrl.on_dflash_round(3, ctrl.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_think, 7, round_ms_for_rate(3, 114.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f));
            }
            assert(!ctrl.state.prefer_dflash);
            assert(ctrl.on_eagle_round(2, /*json_promote=*/true, round_ms_for_rate(2, 95.0f)));
            assert(ctrl.state.prefer_dflash);
            assert(ctrl.state.dflash_cur_block == 16);
            assert(ctrl.state.dflash_json_burst);
            // Even on a low-acceptance JSON value field, dflash_json_burst pins B=16 and never demotes!
            for (int r = 0; r < 5; ++r) {
                assert(!ctrl.on_dflash_round(1, 16, 1.5f, 0.02f, 1.5f, p_think, 7, round_ms_for_rate(1, 60.0f)));
                assert(ctrl.state.prefer_dflash && ctrl.state.dflash_cur_block == 16);
            }

            // From DFlash2 during opening rounds: setting dflash_json_burst=true skips EAGLE probe completely!
            auto ctrl_df = make_bandit_ctrl();
            ctrl_df.state.dflash_json_burst = true;
            ctrl_df.state.dflash_cur_block = 16;
            for (int r = 0; r < 10; ++r) {
                assert(!ctrl_df.on_dflash_round(2, 16, 2.5f, 0.1f, 2.5f, p_json, 15, round_ms_for_rate(2, 95.0f)));
                assert(ctrl_df.state.prefer_dflash && ctrl_df.state.dflash_cur_block == 16);
            }
            assert(ctrl_df.eagle_probe_done);

            // In EAGLE-3: n_acc >= 7 for 2 consecutive rounds promotes to DFlash2 B=12/16
            auto ctrl_hi = make_bandit_ctrl();
            for (int r = 0; r < 4; ++r) {
                ctrl_hi.on_dflash_round(3, ctrl_hi.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_think, 7, round_ms_for_rate(3, 114.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl_hi.on_eagle_round(3, false, round_ms_for_rate(3, 120.0f));
            }
            assert(!ctrl_hi.on_eagle_round(7, false, round_ms_for_rate(7, 150.0f)));
            assert(ctrl_hi.on_eagle_round(7, false, round_ms_for_rate(7, 150.0f)));
            assert(ctrl_hi.state.prefer_dflash && ctrl_hi.state.dflash_cur_block == 12);

            // In steady-state DFlash2: sustained drop below eagle_rate_ema * 0.96f for 3 rounds demotes to EAGLE-3
            auto ctrl_drop = make_bandit_ctrl();
            for (int r = 0; r < 4; ++r) {
                ctrl_drop.on_dflash_round(3, ctrl_drop.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_think, 7, round_ms_for_rate(3, 110.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl_drop.on_eagle_round(2, false, round_ms_for_rate(2, 105.0f));
            }
            assert(ctrl_drop.state.prefer_dflash && ctrl_drop.eagle_probe_done);
            // Now DFlash2 drops to 70 tok/s (< 105 * 0.96 = 100.8) -> demotes after 3 consecutive under-threshold rounds!
            bool demoted_steady = false;
            for (int r = 0; r < 6; ++r) {
                demoted_steady = ctrl_drop.on_dflash_round(1, ctrl_drop.state.dflash_cur_block, 1.2f, 0.02f, 1.2f, p_think, 5, round_ms_for_rate(1, 70.0f));
                if (demoted_steady) break;
            }
            assert(demoted_steady && !ctrl_drop.state.prefer_dflash);
            std::puts("  [Bandit [THINK]->JSON + high-acc promo + steady demote] OK");
        }

        // 9g. Tech2Wild short-turn regression: df=135 tok/s triggers 0 EAGLE rounds (zero detour tax!)
        {
            auto ctrl = make_bandit_ctrl();
            float p[15]; fill_const(p, 15, 0.82f);
            int eagle_rounds = 0;
            for (int r = 0; r < 15; ++r) {
                const bool demote = ctrl.on_dflash_round(
                    4, ctrl.state.dflash_cur_block, 4.1f, 0.19f, 4.4f, p, 7, round_ms_for_rate(4, 135.0f));
                assert(!demote);
                assert(ctrl.state.prefer_dflash);
                if (!ctrl.state.prefer_dflash) ++eagle_rounds;
            }
            assert(eagle_rounds == 0);
            assert(ctrl.eagle_probe_done);
            assert(!ctrl.eagle_rate_init);
            std::puts("  [Bandit Tech2Wild short-turn df=135] -> 0 EAGLE rounds OK");
        }

        // 9h. Thinking-ON Bug #2: Thinking-prose -> EAGLE-3 -> [/THINK] -> Code immediately
        //     resets stale prose EMAs and re-promotes to DFlash2! Also verify 16-round re-check
        //     has no 125 tok/s ceiling and probes at B=12 when eagle_ema_acc >= 3.5.
        {
            auto ctrl = make_bandit_ctrl();
            float p_prose[15]; fill_const(p_prose, 15, 0.68f);
            float p_code[15];  fill_const(p_code, 15, 0.88f);

            // Thinking prose phase: DFlash2 ~105 tok/s, EAGLE-3 ~116 tok/s -> bandit picks EAGLE-3
            for (int r = 0; r < 4; ++r) {
                ctrl.on_dflash_round(2, ctrl.state.dflash_cur_block, 2.2f, 0.1f, 2.4f, p_prose, 5, round_ms_for_rate(2, 105.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl.on_eagle_round(3, false, round_ms_for_rate(3, 116.0f));
            }
            assert(!ctrl.state.prefer_dflash);
            assert(ctrl.eagle_probe_done);
            assert(ctrl.dflash_rate_init && ctrl.dflash_rate_ema < 110.0f);
            assert(ctrl.eagle_rate_init && ctrl.eagle_rate_ema > 114.0f);

            // [/THINK] closes -> on_think_end() immediately resets stale prose EMAs and promotes to lean DFlash2 B=8!
            const bool promoted = ctrl.on_think_end();
            assert(promoted);
            assert(ctrl.state.prefer_dflash);
            assert(ctrl.state.dflash_cur_block == 8);
            assert(!ctrl.dflash_rate_init && !ctrl.eagle_rate_init);
            assert(!ctrl.eagle_probe_done && !ctrl.slot_q_init);

            // Post-[/THINK] Code runs at ~165 tok/s in DFlash2 -> stays in DFlash2 with 0 EAGLE-3 rounds!
            for (int r = 0; r < 20; ++r) {
                const bool demoted = ctrl.on_dflash_round(
                    7, ctrl.state.dflash_cur_block, 6.8f, 0.35f, 7.2f, p_code, 11, round_ms_for_rate(7, 165.0f));
                assert(!demoted);
                assert(ctrl.state.prefer_dflash);
            }
            assert(ctrl.eagle_probe_done && !ctrl.eagle_rate_init);

            // Periodic 32-round re-check respects eagle_rate_ema < 125 tok/s ceiling
            // (never interrupts EAGLE-3 cruising at >= 125 tok/s!), and when < 125 tok/s
            // probes at B=12 when eagle_ema_acc >= 3.5!
            auto ctrl_hi = make_bandit_ctrl();
            for (int r = 0; r < 4; ++r) {
                ctrl_hi.on_dflash_round(3, ctrl_hi.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_prose, 7, round_ms_for_rate(3, 110.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl_hi.on_eagle_round(4, false, round_ms_for_rate(4, 140.0f));
            }
            assert(!ctrl_hi.state.prefer_dflash);
            assert(ctrl_hi.eagle_rate_ema >= 135.0f);
            for (int r = 0; r < 40; ++r) {
                assert(!ctrl_hi.on_eagle_round(4, false, round_ms_for_rate(4, 140.0f)));
            }
            assert(!ctrl_hi.state.prefer_dflash);

            // Below 125 tok/s with eagle_ema_acc >= 3.5 -> round 32 probes at B=12!
            auto ctrl_med = make_bandit_ctrl();
            for (int r = 0; r < 4; ++r) {
                ctrl_med.on_dflash_round(3, ctrl_med.state.dflash_cur_block, 3.0f, 0.12f, 3.2f, p_prose, 7, round_ms_for_rate(3, 108.0f));
            }
            for (int r = 0; r < 3; ++r) {
                ctrl_med.on_eagle_round(4, false, round_ms_for_rate(4, 118.0f));
            }
            assert(!ctrl_med.state.prefer_dflash);
            for (int r = 0; r < 31; ++r) {
                assert(!ctrl_med.on_eagle_round(4, false, round_ms_for_rate(4, 118.0f)));
            }
            assert(ctrl_med.state.eagle_ema_acc >= 3.5f);
            assert(ctrl_med.on_eagle_round(4, false, round_ms_for_rate(4, 118.0f)));
            assert(ctrl_med.state.prefer_dflash);
            assert(ctrl_med.state.dflash_cur_block == 12);
            assert(ctrl_med.dflash_recheck_rem == 2);
            // DFlash2 on Code runs at 185 tok/s -> stays in DFlash2!
            assert(!ctrl_med.on_dflash_round(8, 12, 8.0f, 0.4f, 8.5f, p_code, 11, round_ms_for_rate(8, 185.0f)));
            assert(!ctrl_med.on_dflash_round(8, 12, 8.0f, 0.4f, 8.5f, p_code, 11, round_ms_for_rate(8, 185.0f)));
            assert(ctrl_med.state.prefer_dflash && ctrl_med.dflash_recheck_rem == 0);

            // Non-EVICT (v11) mode: on_think_end() also promotes cleanly from EAGLE-3 to DFlash2 B=16 (3-round probe)
            HybridDrafterController ctrl_v11;
            ctrl_v11.evict_prose_enabled = false;
            ctrl_v11.reset(false, 16);
            assert(!ctrl_v11.state.prefer_dflash);
            assert(ctrl_v11.on_think_end());
            assert(ctrl_v11.state.prefer_dflash && ctrl_v11.state.dflash_cur_block == 16);
            assert(ctrl_v11.state.dflash_probe_rounds == 3);
            std::puts("  [Bandit Thinking->EAGLE3->[/THINK]->Code + 32-round B=12 recheck] OK");
        }
    }

    // 10. ContentHintState: JSON ({/[), Markdown code fences (```), and think_just_closed event flag
    {
        auto decode = [](int32_t tk) -> std::string {
            switch (tk) {
                case 100: return "{";
                case 101: return "[";
                case 102: return "```python\n";
                case 103: return "`";
                case 104: return "``";
                case 105: return "code";
                case 106: return " \n";
                default:  return "hello";
            }
        };

        // 10a. Natural [/THINK] after >= 24 think tokens sets think_just_closed and single-token ``` fence triggers promotion
        {
            chonk::ContentHintState h;
            int32_t think_toks[25];
            for (int i = 0; i < 24; ++i) think_toks[i] = 200;
            think_toks[24] = 35;
            h.observe(35, think_toks, 25, decode);
            assert(h.think_ended && h.think_just_closed && !h.checked);
            assert(h.consume_think_just_closed());
            assert(!h.think_just_closed);

            const int32_t fence[] = {106, 102};
            h.observe(35, fence, 2, decode);
            assert(h.checked && !h.json_promote_pending && h.code_fence_promote_pending);
        }

        // 10b. Empty/short (<24 tokens) [THINK][/THINK] does NOT fire think_just_closed,
        //      and split-token ``` fence (` + ``) across rounds sets code_fence_promote_pending
        //      WITHOUT setting json_promote_pending (so EVICT + Bandit stay active on Code).
        {
            chonk::ContentHintState h;
            const int32_t end_and_tick[] = {35, 103};
            h.observe(35, end_and_tick, 2, decode);
            assert(h.think_ended && !h.think_just_closed && !h.checked && !h.json_promote_pending);
            const int32_t two_ticks[] = {104};
            h.observe(35, two_ticks, 1, decode);
            assert(h.checked && !h.json_promote_pending && h.code_fence_promote_pending);
        }

        // 10c. Inline backtick (`code`) does NOT trigger structured/code-fence promotion
        {
            chonk::ContentHintState h;
            const int32_t seq[] = {35, 103, 105};
            h.observe(35, seq, 3, decode);
            assert(h.think_ended && !h.think_just_closed && h.checked);
            assert(!h.json_promote_pending && !h.code_fence_promote_pending);
        }

        // 10d. JSON `{` right after [/THINK] still triggers promotion without code_fence flag
        {
            chonk::ContentHintState h;
            const int32_t seq[] = {35, 106, 100};
            h.observe(35, seq, 3, decode);
            assert(h.think_ended && !h.think_just_closed && h.checked);
            assert(h.json_promote_pending && !h.code_fence_promote_pending);
        }
        std::puts("  [ContentHintState JSON + ``` fence + think_just_closed] OK");
    }

    // 10. Opt-in EAGLE-3 start (`SPARK_V12_START_EAGLE=1`) + T>0 Tree-5 Bandit
    {
        auto round_ms_for_rate = [](int n_acc, float rate_tok_s) {
            return 1000.0f * static_cast<float>(n_acc + 1) / rate_tok_s;
        };
        float p_prose[15]; fill_const(p_prose, 15, 0.62f);
        float p_json[15];  fill_const(p_json, 15, 0.95f);

        setenv("SPARK_V12_EVICT_DFLASH", "1", 1);
        setenv("SPARK_V12_START_EAGLE", "1", 1);

        auto make_start_eagle_ctrl = []() {
            HybridDrafterController ctrl;
            ctrl.configure_from_env(16);
            ctrl.hybrid_dflash = true;
            ctrl.reset(/*start_dflash=*/false, 16);
            return ctrl;
        };

        // 10a. Starts in EAGLE-3 and stays there across 31 prose rounds (0 DFlash2 rounds)
        {
            auto ctrl = make_start_eagle_ctrl();
            assert(ctrl.start_eagle_first);
            assert(!ctrl.state.prefer_dflash);
            assert(ctrl.eagle_probe_done);
            for (int r = 0; r < 31; ++r) {
                assert(!ctrl.on_eagle_round(1, false, round_ms_for_rate(1, 95.0f), /*max_eagle_acc=*/3));
                assert(!ctrl.state.prefer_dflash);
            }
            std::puts("  [StartEagle 31 prose rounds] -> 0 DFlash2 rounds OK");
        }

        // 10b. json_promote jumps to DFlash2 B=16, stays when fast (128 tok/s), demotes if T=1.0 JSON-prose drops
        {
            auto ctrl = make_start_eagle_ctrl();
            assert(!ctrl.on_eagle_round(2, false, round_ms_for_rate(2, 110.0f), 3));
            assert(ctrl.on_eagle_round(2, /*json_promote=*/true, round_ms_for_rate(2, 110.0f), 3));
            assert(ctrl.state.prefer_dflash && ctrl.state.dflash_cur_block == 16 && ctrl.state.dflash_json_burst);
            for (int r = 0; r < 6; ++r) {
                assert(!ctrl.on_dflash_round(6, 16, 6.0f, 0.2f, 6.0f, p_json, 15, round_ms_for_rate(6, 128.0f)));
                assert(ctrl.state.prefer_dflash && ctrl.state.dflash_cur_block == 16);
            }
            // T=1.0 JSON-with-prose drop below 110 * 0.92 (101.2) & < 110 -> demotes on 3rd consecutive round
            bool demoted = false;
            for (int r = 0; r < 10; ++r) {
                demoted = ctrl.on_dflash_round(2, 16, 2.5f, 0.05f, 2.5f, p_prose, 7, round_ms_for_rate(2, 90.0f));
                if (demoted) break;
            }
            assert(demoted && !ctrl.state.prefer_dflash && ctrl.state.dflash_cooldown == 8);
            std::puts("  [StartEagle json_promote keep@128 + demote@90] OK");
        }

        // 10c. T>0 Tree-5 (max_eagle_acc=3): 3 consecutive n_acc==3 rounds trigger 2-round DFlash2 probe
        {
            auto ctrl_win = make_start_eagle_ctrl();
            assert(!ctrl_win.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(!ctrl_win.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(ctrl_win.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(ctrl_win.state.prefer_dflash && ctrl_win.dflash_recheck_rem == 2);
            // Faster DFlash2 (135 > 115) -> stays in DFlash2
            assert(!ctrl_win.on_dflash_round(5, 8, 5.0f, 0.2f, 5.0f, p_json, 7, round_ms_for_rate(5, 135.0f)));
            assert(!ctrl_win.on_dflash_round(5, 8, 5.0f, 0.2f, 5.0f, p_json, 7, round_ms_for_rate(5, 135.0f)));
            assert(ctrl_win.state.prefer_dflash && ctrl_win.dflash_recheck_rem == 0);

            auto ctrl_lose = make_start_eagle_ctrl();
            assert(!ctrl_lose.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(!ctrl_lose.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(ctrl_lose.on_eagle_round(3, false, round_ms_for_rate(3, 115.0f), 3));
            assert(ctrl_lose.state.prefer_dflash && ctrl_lose.dflash_recheck_rem == 2);
            // Slower DFlash2 (95 < 115 * 0.98) -> demotes back to EAGLE-3 with cooldown=12
            assert(!ctrl_lose.on_dflash_round(2, 8, 2.2f, 0.08f, 2.2f, p_prose, 7, round_ms_for_rate(2, 95.0f)));
            assert(ctrl_lose.on_dflash_round(2, 8, 2.2f, 0.08f, 2.2f, p_prose, 7, round_ms_for_rate(2, 95.0f)));
            assert(!ctrl_lose.state.prefer_dflash && ctrl_lose.state.dflash_cooldown == 12);
            std::puts("  [StartEagle T>0 Tree-5 probe win@135 + lose@95] OK");
        }

        unsetenv("SPARK_V12_START_EAGLE");
        unsetenv("SPARK_V12_EVICT_DFLASH");
    }

    std::puts("test_v12_evict: ALL PASSED");
    return 0;
}
