#include "model.hpp"
#include "kv_budget.hpp"
#include "json_min.hpp"
#include "tekken.hpp"
#include "http_server.hpp"
#include "scheduler.hpp"
#include "suffix_automaton.hpp"
#include "batched_suffix.hpp"
#include "mtp_adaptive.hpp"
#include "vision.hpp"
#include "prefix_plan.hpp"
#include "env_utils.hpp"
#include "prefill_chunk.hpp"
#include "content_hint.hpp"
#include "tool_name_guard.hpp"
#include "cpu_affinity.hpp"
// image_decode.hpp carries nvcc-only pragmas that the host pass of this unit would warn about.
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include "image_decode.hpp"
#pragma GCC diagnostic warning "-Wunknown-pragmas"
#include "zh_tw_tables.hpp"

#include <memory>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static std::atomic<bool> g_stop_requested{false};

// Issue #21 safe env parsing helpers live in env_utils.hpp.
using chonk::env_bool;
using chonk::env_int;
using chonk::env_float;

// Cap a decode round to both max_tokens and the remaining Think-Guard budget so a
// multi-token/speculative round can never cross the hard thinking budget. If it
// would, the next round starts with the forced [/THINK] token in its own step.
static inline int effective_max_emit_tokens(const chonk::SlotDescriptor& sd) {
    int rem = std::max(1, sd.sampling.max_tokens - sd.generated_tokens);
    if (sd.remaining_think_tokens >= 0) {
        rem = std::min(rem, std::max(1, sd.remaining_think_tokens));
    }
    return rem;
}

static void signal_handler(int) {
    // Strictly async-signal-safe: only set atomic flag; main thread calls server.stop() cleanly!
    g_stop_requested.store(true, std::memory_order_relaxed);
}

static std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static void compare_and_report(const std::string& name, const std::vector<float>& ref, const std::vector<float>& got) {
    size_t n = std::min(ref.size(), got.size());
    if (n == 0) return;
    double dot = 0.0, nr = 0.0, ng = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = ref[i], g = got[i];
        max_abs = std::max(max_abs, std::abs(r - g));
        dot += r * g; nr += r * r; ng += g * g;
    }
    double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    std::printf("  [GOLDEN %-16s] n=%7zu | cos=%.7f | max_abs=%.4e | %s\n",
                name.c_str(), n, cos, max_abs, (cos > 0.999 ? "MATCH" : "DRIFT!"));
}

static void print_top5(const char* label, const std::vector<float>& logits) {
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    std::printf("  %s top-5:", label);
    for (int i = 0; i < 5; ++i) {
        std::printf(" [%d: %.3f]", idx[i], logits[idx[i]]);
    }
    std::printf("\n");
}

// Fast Exact Top-K / Top-P / Min-P / Temperature distribution builder on GPU-extracted Top-512 candidates!
static void build_top512_probs(
    const int32_t ids[512],
    const float vals[512],
    const chonk::SamplingParams& sp,
    std::vector<std::pair<int32_t, float>>& probs_out) {

    int order[512];
    for (int i = 0; i < 512; ++i) order[i] = i;
    int k = (sp.top_k > 0) ? std::min<int>(512, sp.top_k) : 512;
    std::partial_sort(order, order + k, order + 512,
                      [&](int a, int b) { return vals[a] > vals[b]; });

    const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    const float max_l = vals[order[0]];

    probs_out.resize(k);
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        int idx = order[i];
        float p = std::exp((vals[idx] - max_l) * inv_t);
        probs_out[i] = {ids[idx], p};
        sum_p += p;
    }
    const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (int i = 0; i < k; ++i) probs_out[i].second *= inv_s;

    // Optional min_p filter (relative to top-1 prob)
    int cut = k;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float thresh = probs_out[0].second * sp.min_p;
        cut = 1;
        while (cut < k && probs_out[cut].second >= thresh) ++cut;
    }
    // Optional top_p (nucleus) filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        int pcut = cut;
        for (int i = 0; i < cut; ++i) {
            cum += probs_out[i].second;
            if (cum >= sp.top_p) { pcut = i + 1; break; }
        }
        cut = pcut;
    }
    probs_out.resize(cut);
    float renorm = 0.0f;
    for (const auto& kv : probs_out) renorm += kv.second;
    if (renorm > 0.0f) {
        const float inv_r = 1.0f / renorm;
        for (auto& kv : probs_out) kv.second *= inv_r;
    }
}

static int32_t sample_from_probs(
    const std::vector<std::pair<int32_t, float>>& probs,
    std::mt19937_64& rng) {

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto& kv : probs) {
        acc += kv.second;
        if (r <= acc) return kv.first;
    }
    return probs.back().first;
}

// Mathematically 100% Exact Lossless Leviathan Theorem 1 Speculative Rejection Sampling
// for arbitrary stochastic draft distribution q_draft(x) over K_draft candidates (32 for DFlash2, 512 for MTP):
//   - Accept draft_tok with probability min(1, p_target(draft_tok) / q_draft(draft_tok))
//   - On reject, sample from exact residual normalize(max(0, p_target(x) - q_draft(x)))!
static bool spec_verify_stochastic_draft_k(
    const std::vector<std::pair<int32_t, float>>& target_probs,
    const int32_t* draft_ids,
    const float* draft_probs,
    int K_draft,
    int32_t draft_tok,
    std::mt19937_64& rng,
    int32_t& out_tok) {

    auto lookup_q = [&](int32_t tid) -> float {
        for (int j = 0; j < K_draft; ++j) {
            if (draft_ids[j] == tid) return draft_probs[j];
        }
        return 0.0f;
    };

    float p_t = 0.0f;
    for (const auto& kv : target_probs) {
        if (kv.first == draft_tok) { p_t = kv.second; break; }
    }
    float q_d = lookup_q(draft_tok);
    float accept_prob = (q_d > 0.0f) ? std::min(1.0f, p_t / q_d) : 0.0f;

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(rng) < accept_prob) {
        out_tok = draft_tok;
        return true; // ACCEPTED!
    }

    // REJECTED: sample from exact residual r(x) = normalize(max(0, p_target(x) - q_draft(x)))!
    float res_sum = 0.0f;
    float res_vals[512];
    const int n_t = static_cast<int>(target_probs.size());
    for (int i = 0; i < n_t; ++i) {
        float diff = target_probs[i].second - lookup_q(target_probs[i].first);
        float r = (diff > 0.0f) ? diff : 0.0f;
        res_vals[i] = r;
        res_sum += r;
    }
    if (res_sum <= 1e-12f) {
        out_tok = sample_from_probs(target_probs, rng);
        return false;
    }
    float u = dist(rng) * res_sum;
    float acc = 0.0f;
    int32_t last_valid = target_probs[0].first;
    for (int i = 0; i < n_t; ++i) {
        if (res_vals[i] <= 0.0f) continue;
        last_valid = target_probs[i].first;
        acc += res_vals[i];
        if (u <= acc) { out_tok = target_probs[i].first; return false; }
    }
    out_tok = last_valid;
    return false;
}

static bool spec_verify_stochastic_draft(
    const std::vector<std::pair<int32_t, float>>& target_probs,
    const int32_t draft_ids[512],
    const float draft_probs[512],
    int32_t draft_tok,
    std::mt19937_64& rng,
    int32_t& out_tok) {
    return spec_verify_stochastic_draft_k(target_probs, draft_ids, draft_probs, 512, draft_tok, rng, out_tok);
}

static chonk::WeightDType parse_weight_dtype(const std::string& s) {
    if (s == "fp8") return chonk::WeightDType::FP8;
    if (s == "mxfp4" || s == "fp4") return chonk::WeightDType::MXFP4;
    if (s == "int4" || s == "w4") return chonk::WeightDType::INT4;
    if (s == "w3" || s == "int3") return chonk::WeightDType::W3;
    if (s == "q3nl" || s == "q3_nl") return chonk::WeightDType::Q3NL;
    if (s == "q2nl" || s == "q2_nl") return chonk::WeightDType::Q2NL;
    if (s == "nvfp4" || s == "wht16" || s == "wht16_nvfp4") return chonk::WeightDType::WHT16_NVFP4;
    return chonk::WeightDType::BF16;
}

static const char* weight_dtype_str(chonk::WeightDType dt) {
    switch (dt) {
        case chonk::WeightDType::FP8:         return "fp8";
        case chonk::WeightDType::MXFP4:       return "mxfp4";
        case chonk::WeightDType::INT4:        return "int4";
        case chonk::WeightDType::W3:          return "w3";
        case chonk::WeightDType::Q3NL:        return "q3nl";
        case chonk::WeightDType::Q2NL:        return "q2nl";
        case chonk::WeightDType::WHT16_NVFP4: return "nvfp4";
        default:                              return "bf16";
    }
}

static chonk::MoeQuantMode parse_moe_quant_mode(const std::string& s) {
    if (s == "q3nl" || s == "q3_nl" || s == "w3") return chonk::MoeQuantMode::Q3Nl;
    if (s == "q2nl" || s == "q2_nl" || s == "w2") return chonk::MoeQuantMode::Q2Nl;
    if (s == "file" || s == "wht64") return chonk::MoeQuantMode::Wht64File;
    return chonk::MoeQuantMode::Mxfp4;
}

static const char* moe_quant_mode_str(chonk::MoeQuantMode m) {
    switch (m) {
        case chonk::MoeQuantMode::Q3Nl:      return "q3nl";
        case chonk::MoeQuantMode::Q2Nl:      return "q2nl";
        case chonk::MoeQuantMode::Wht64File: return "wht64_file";
        default:                             return "mxfp4";
    }
}

// Wave 7B + Tier-1-zhTW Band-0 reordering for 3-Tier FR-Spec 32K:
//   0 = Tier-0 ASCII + common typographic punctuation (— – ’ “ ” … €) -> hot 32K draft shortlist
//   1 = Tier-1-zhTW: Traditional/shared CJK (ZERO Simplified-only codepoints!) + CJK Punct /
//       Fullwidth / Bopomofo / Symbols / Emoji / single raw byte >= 0x80 / partial UTF-8 pieces
//   2 = Tier-2 (still in Band-0!): Western Latin + Extended Latin + Simplified-only CJK tokens
//  -1 = Band-1 Other UTF-8 (Japanese Kana, Korean Hangul, Cyrillic, Arabic, Indic -> full-262K fallback!)
static int classify_band0_token(const chonk::TekkenTokenizer& tok, int32_t id) {
    if (id < tok.num_special_tokens()) return 0;
    std::string_view sv = tok.token_bytes(id, false);
    const size_t n = sv.size();
    if (n == 0) return 0;
    if (n == 1) return (static_cast<unsigned char>(sv[0]) < 0x80u) ? 0 : 1;
    bool has_t1 = false;
    bool has_t2 = false;
    for (size_t i = 0; i < n; ) {
        const unsigned char b0 = static_cast<unsigned char>(sv[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) {
                return (b0 >= 0xE2u || (b0 >= 0x80u && b0 <= 0xBFu)) ? 1 : -1;
            }
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(b1 & 0x3Fu));
            if (cp >= 0x0080u && cp <= 0x024Fu) {
                has_t2 = true; i += 2; continue;
            }
            return -1;
        }
        if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(sv[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
                return (b0 >= 0xE2u) ? 1 : -1;
            }
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                 (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b2 & 0x3Fu));
            if (cp < 0x0800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                return (b0 >= 0xE2u) ? 1 : -1;
            }
            if ((cp >= 0x2000u && cp <= 0x206Fu) || cp == 0x20ACu) { i += 3; continue; }
            if ((cp >= 0x2100u && cp <= 0x27BFu) || (cp >= 0x2900u && cp <= 0x2BFFu) ||
                (cp >= 0x2E80u && cp <= 0x2FFFu) || (cp >= 0x3000u && cp <= 0x303Fu) ||
                (cp >= 0x3100u && cp <= 0x312Fu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
                (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
                (cp >= 0xFE00u && cp <= 0xFE4Fu) || (cp >= 0xFF00u && cp <= 0xFFEFu)) {
                if (chonk::is_simp_only_codepoint(cp)) {
                    has_t2 = true;
                } else {
                    has_t1 = true;
                }
                i += 3; continue;
            }
            return -1;
        }
        if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(sv[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(sv[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return (b0 >= 0xE2u) ? 1 : -1;
            }
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                 (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                 (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b3 & 0x3Fu));
            if (cp < 0x10000u || cp > 0x10FFFFu) {
                return (b0 >= 0xE2u) ? 1 : -1;
            }
            if (cp >= 0x1F000u && cp <= 0x1FAFFu) {
                has_t1 = true; i += 4; continue;
            }
            return -1;
        }
        if (b0 >= 0xE2u || (b0 >= 0x80u && b0 <= 0xBFu)) {
            has_t1 = true;
            ++i;
            continue;
        }
        return -1;
    }
    if (has_t2) return 2;
    if (has_t1) return 1;
    return 0;
}

static bool is_ascii_token(const chonk::TekkenTokenizer& tok, int32_t id) {
    return classify_band0_token(tok, id) >= 0;
}

// V10.4: Prompt-level Band-0 eligibility check — detects both raw non-ASCII UTF-8 tokens
// AND JSON-escaped non-Latin codepoints (\uXXXX with cp >= 0x0250 outside 0x2000..0x206F / 0x20AC)
// even when split across BPE token boundaries (e.g. multilingual-evidence Korean JSON tool outputs!).
// Length of the [THINK][/THINK] pair that closes thinking in a fresh prompt when
// thinking is disabled, or 0 when the prompt does not end with it (#88).
static int prefill_think_tail_len(const chonk::TekkenTokenizer& tok, const std::vector<int32_t>& ids) {
    const auto& sp = tok.special();
    const int n = static_cast<int>(ids.size());
    return n >= 3 && ids[n - 2] == sp.think && ids[n - 1] == sp.think_end ? 2 : 0;
}

static bool prompt_allows_shortlist(const chonk::TekkenTokenizer& tok, const std::vector<int32_t>& ids) {
    int esc_state = 0; // 0=idle, 1=saw '\', 2..5=reading 4 hex digits after "\u"
    uint32_t hex_acc = 0u;
    for (int32_t id : ids) {
        if (!is_ascii_token(tok, id)) return false;
        if (id < tok.num_special_tokens()) { esc_state = 0; continue; }
        std::string_view sv = tok.token_bytes(id, false);
        for (unsigned char c : sv) {
            if (esc_state == 0) {
                if (c == '\\') esc_state = 1;
            } else if (esc_state == 1) {
                if (c == 'u' || c == 'U') { esc_state = 2; hex_acc = 0u; }
                else if (c == '\\') esc_state = 1;
                else esc_state = 0;
            } else {
                uint32_t nib = 16u;
                if (c >= '0' && c <= '9') nib = c - '0';
                else if (c >= 'a' && c <= 'f') nib = 10u + (c - 'a');
                else if (c >= 'A' && c <= 'F') nib = 10u + (c - 'A');
                if (nib < 16u) {
                    hex_acc = (hex_acc << 4) | nib;
                    ++esc_state;
                    if (esc_state == 6) {
                        if (hex_acc >= 0x0250u && !(hex_acc >= 0x2000u && hex_acc <= 0x206Fu) && hex_acc != 0x20ACu) {
                            return false;
                        }
                        esc_state = 0;
                    }
                } else {
                    esc_state = (c == '\\') ? 1 : 0;
                }
            }
        }
    }
    return true;
}

static std::vector<int32_t> build_tiered_vocab_shortlist(
    const chonk::TekkenTokenizer& tok,
    int target_tier0_size,
    int& out_band0_size,
    int& out_latin_tier_size) {

    const int V = tok.vocab_size();
    const int n_spec = tok.num_special_tokens();
    std::vector<int32_t> active_spec, dead_spec, tier0_ascii, tier1_west, tier2_ext, band1_utf8;
    active_spec.reserve(64);
    dead_spec.reserve(static_cast<size_t>(n_spec));
    tier0_ascii.reserve(static_cast<size_t>(V / 2));
    tier1_west.reserve(16384);
    tier2_ext.reserve(4096);
    band1_utf8.reserve(static_cast<size_t>(V / 2));

    for (int32_t id = 0; id < V; ++id) {
        if (id < n_spec) {
            std::string_view sv = tok.token_bytes(id, false);
            if (sv.empty() || (sv.size() >= 9 && sv.substr(0, 9) == "<SPECIAL_")) {
                dead_spec.push_back(id);
            } else {
                active_spec.push_back(id);
            }
            continue;
        }
        const int cls = classify_band0_token(tok, id);
        if (cls == 0)      tier0_ascii.push_back(id);
        else if (cls == 1) tier1_west.push_back(id);
        else if (cls == 2) tier2_ext.push_back(id);
        else               band1_utf8.push_back(id);
    }

    const int v_t0 = (target_tier0_size >= 16384 && target_tier0_size <= 65536) ? target_tier0_size : 32768;
    const int n_spec_act = static_cast<int>(active_spec.size());
    const int take_t0 = std::min(static_cast<int>(tier0_ascii.size()), std::max(0, v_t0 - n_spec_act));

    std::vector<int32_t> ids;
    ids.reserve(static_cast<size_t>(V));
    // [0 .. v_t0): 28 active specials + top pure-ASCII + typographic punct in Tekken BPE merge-rank order
    ids.insert(ids.end(), active_spec.begin(), active_spec.end());
    ids.insert(ids.end(), tier0_ascii.begin(), tier0_ascii.begin() + take_t0);
    // [v_t0 .. out_latin_tier_size): ALL ~14.8K Western-Latin accented tokens + next ASCII padded to 256-aligned boundary!
    ids.insert(ids.end(), tier1_west.begin(), tier1_west.end());
    const int lat_target = ((static_cast<int>(ids.size()) + 1536 + 255) & ~255);
    int take_lat_extra = std::min(static_cast<int>(tier0_ascii.size()) - take_t0,
                                  std::max(0, lat_target - static_cast<int>(ids.size())));
    ids.insert(ids.end(), tier0_ascii.begin() + take_t0, tier0_ascii.begin() + take_t0 + take_lat_extra);
    out_latin_tier_size = static_cast<int>(ids.size());

    // [out_latin_tier_size .. out_band0_size): remaining ASCII + Extended Latin + 972 dead <SPECIAL_xxx> placeholders
    ids.insert(ids.end(), tier0_ascii.begin() + take_t0 + take_lat_extra, tier0_ascii.end());
    ids.insert(ids.end(), tier2_ext.begin(), tier2_ext.end());
    ids.insert(ids.end(), dead_spec.begin(), dead_spec.end());
    out_band0_size = static_cast<int>(ids.size());

    // [out_band0_size .. V): Band-1 Non-Latin UTF-8 (exact full 262K permutation -> 0.0000 trunk KL!)
    ids.insert(ids.end(), band1_utf8.begin(), band1_utf8.end());
    return ids;
}

// ============================================================================
// Unified Generation Driver (used by BOTH CLI and HTTP/SSE Server!)
//   - Zero-Recapture CUDA Graphs (M=1, M=4, & Fused 1-Graph MTP-3 Rounds!)
//   - Exact 2-Slot Multi-Turn Prefix Cache (slot 0 = end-of-prefill, slot 1 = end-of-gen!)
//   - Lossless ASCII+Special MTP Draft Shortlist (auto-bypasses on non-ASCII prompts!)
// ============================================================================
static void run_generation_core(
    chonk::NemoChonkEngine& eng,
    const chonk::TekkenTokenizer* tok_opt,
    const std::vector<int32_t>& prompt_ids,
    const chonk::SamplingParams& sp,
    int mtp_depth,
    int32_t eos_id,
    const chonk::TokenEmitFn& emit_token,
    chonk::GenerationStats& stats) {

    stats = chonk::GenerationStats{};
    stats.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
    stats.finish_reason = "length";

    const int L = static_cast<int>(prompt_ids.size());
    if (L == 0) return;

    const bool greedy = (sp.temperature <= 1e-5f);
    const bool use_dflash = (eng.dflash_loaded() && sp.max_tokens > 1 && L < eng.options().max_seq_len - 2);
    const bool use_dflash_v10 = (!use_dflash && eng.dflash_v10_loaded() && greedy &&
                                 sp.max_tokens > 1 && L < eng.options().max_seq_len - 4);
    const bool use_cs = greedy && !use_dflash && !use_dflash_v10 && eng.options().enable_cs_lm_head &&
                        (eng.options().quant_lm_head == chonk::WeightDType::BF16);
    // MTP-3/4/5/6 accelerates BOTH greedy AND temperature>0 (only needed when generating >1 token!)
    const int eff_mtp = (!use_dflash && !use_dflash_v10 && mtp_depth > 0) ? std::max(3, std::min(6, mtp_depth)) : 0;
    const bool use_mtp = (eff_mtp > 0 && sp.max_tokens > 1 && eng.options().load_mtp && eng.config().mtp.enabled);
    bool allow_shortlist = true;
    if (tok_opt != nullptr && tok_opt->is_loaded()) {
        allow_shortlist = prompt_allows_shortlist(*tok_opt, prompt_ids);
    }
    std::mt19937_64 rng(sp.seed >= 0 ? static_cast<uint64_t>(sp.seed)
                                     : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::vector<std::pair<int32_t, float>> probs_buf;
    probs_buf.reserve(512);
    constexpr int kMaxV = chonk::NemoChonkEngine::kMaxVerifySlots;
    std::vector<int32_t> sample_ids(static_cast<size_t>(kMaxV) * 512);
    std::vector<float>   sample_vals(static_cast<size_t>(kMaxV) * 512);
    int32_t draft_ids[6 * 512];
    float   draft_probs[6 * 512];

    auto t_start = std::chrono::steady_clock::now();

    // Check 4-Slot Exact Multi-Turn Prefix Cache (0=end-of-prefill, 1=end-of-gen, 2=tight-tail!)
    bool mtp_snap_ok = false;
    int cached_P = (use_dflash || use_dflash_v10) ? 0 : eng.try_restore_prefix_snapshot(prompt_ids, &mtp_snap_ok);
    if (cached_P > 0 && use_mtp && !mtp_snap_ok) {
        cached_P = 0; // Need clean MTP KV cache from 0 when generating >1 token with MTP
    }
    if (cached_P == 0) {
        eng.reset_state();
    }
    const int suffix_len = L - cached_P;

    // On long cold prompts (L >= 512), snapshot slot 2 near the tail (128-191 tok margin)
    // so Warm 8K follow-ups with a different trailing question hit slot 2 in 0.09 ms -> ~120 ms TTFT!
    int mid_snap_at2 = 0;
    if (!use_dflash && cached_P == 0 && L >= 512 && eng.options().enable_prefix_cache) {
        mid_snap_at2 = (L >= 1024) ? ((L - 128) & ~63) : ((L - 64) & ~63);
    }

    // Prefill only uncached suffix tokens [cached_P .. L-1]
    if (use_dflash || use_dflash_v10) {
        eng.prefill_slot(0, prompt_ids.data(), L, nullptr, nullptr, 0, true, 0, false, false);
    } else {
        eng.forward_trunk(prompt_ids.data() + cached_P, suffix_len, cached_P, !use_cs, true, false,
                          nullptr, mid_snap_at2, 0);
    }
    int32_t next_tok = 0;
    if (use_cs) {
        next_tok = eng.argmax_cauchy_schwarz_hidden(
            eng.d_final_hidden() + static_cast<size_t>(suffix_len - 1) * eng.config().dim);
    } else if (greedy) {
        next_tok = eng.argmax_last_logits();
    } else {
        eng.extract_last_logits_top512(sample_ids.data(), sample_vals.data());
        build_top512_probs(sample_ids.data(), sample_vals.data(), sp, probs_buf);
        next_tok = sample_from_probs(probs_buf, rng);
    }

    auto t_prefill_end = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count();

    std::vector<int32_t> processed_tokens = prompt_ids;
    const __nv_bfloat16* d_last_h = eng.d_final_hidden() + static_cast<size_t>(suffix_len - 1) * eng.config().dim;
    const __nv_bfloat16* d_last_taps = eng.has_eagle3_3tap()
        ? (eng.d_eagle3_taps() + static_cast<size_t>(suffix_len - 1) * 3 * eng.config().dim)
        : nullptr;
    bool mtp_cache_valid = false;

    auto emit_one = [&](int32_t tok) -> bool {
        if (tok == eos_id) {
            stats.finish_reason = "stop";
            return false;
        }
        stats.completion_tokens += 1;
        if (!emit_token(tok)) {
            stats.finish_reason = "stop";
            return false;
        }
        return stats.completion_tokens < sp.max_tokens;
    };

    if (!emit_one(next_tok)) {
        eng.save_prefix_snapshot(0, processed_tokens, d_last_h, false, d_last_taps);
        auto t_end = std::chrono::steady_clock::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill_end).count();
        return;
    }

    int kv_pos = L;

    if (use_dflash_v10) {
        // V10 Pillar 1 CLI Path: 2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + 12 MiB L2 DSpark!
        if (L > 1) {
            eng.forward_mtp_slot(0, prompt_ids.data() + 1, eng.d_final_hidden(), L - 1, 0, false);
        }
        int mtp_pos = L - 1;
        int32_t sync_toks[kMaxV] = {};
        sync_toks[0] = next_tok;
        int n_sync = 1;
        while (stats.completion_tokens < sp.max_tokens) {
            const int kv_avail = eng.options().max_seq_len - kv_pos - 1;
            if (kv_avail < 4 || mtp_pos + n_sync >= eng.options().max_seq_len) {
                int32_t fed_tok = next_tok;
                next_tok = eng.step_trunk_m1_greedy(fed_tok, kv_pos, false);
                processed_tokens.push_back(fed_tok);
                kv_pos += 1;
                if (!emit_one(next_tok)) break;
                continue;
            }
            int m_ver = 0;
            int32_t verify_toks[kMaxV] = {};
            int32_t target[kMaxV] = {};
            eng.step_dflash_v10_c1(
                0, sync_toks, n_sync, next_tok, kv_pos, mtp_pos, allow_shortlist,
                &m_ver, verify_toks, target);
            const int K = std::max(0, m_ver - 1);
            int n_acc = 0;
            while (n_acc < K && target[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
            int32_t emitted[kMaxV] = {};
            for (int i = 0; i < n_acc; ++i) emitted[i] = verify_toks[i + 1];
            emitted[n_acc] = target[n_acc];

            stats.mtp_proposed += K;
            stats.mtp_accepted += n_acc;
            bool keep_going = true;
            int stop_slot = n_acc;
            for (int i = 0; i <= n_acc; ++i) {
                if (tok_opt != nullptr && allow_shortlist && !is_ascii_token(*tok_opt, emitted[i])) {
                    allow_shortlist = false;
                }
                if (!emit_one(emitted[i])) {
                    keep_going = false;
                    stop_slot = i;
                    break;
                }
            }
            const int n_emit = stop_slot + 1;
            eng.commit_gdp_slot(0, stop_slot, m_ver);
            mtp_pos += n_sync;
            for (int i = 0; i < n_emit; ++i) {
                processed_tokens.push_back(verify_toks[i]);
                sync_toks[i] = emitted[i];
            }
            n_sync = n_emit;
            d_last_h = eng.slot_verify_hidden_row(0, stop_slot);
            d_last_taps = eng.slot_verify_taps_row(0, stop_slot);
            kv_pos += n_emit;
            next_tok = emitted[stop_slot];
            if (!keep_going) break;
        }
    } else if (use_dflash) {
        // Native CUDA 13 DFlash 2 Parallel Block-Diffusion Speculative Decode (V11 Adaptive B in {8,12,16} + V12 EVICT B in {4,6,8,12,16}, 100% Lossless!)
        const int df_B_cfg = eng.dflash_block_size();
        static const bool df_fixed_block = env_bool("SPARK_DFLASH_FIXED_BLOCK", false);
        static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
        static const bool v12_evict = chonk::HybridDrafterController::env_evict_prose_enabled();
        chonk::HybridDrafterController df_ctrl{};
        df_ctrl.configure_from_env(df_B_cfg);
        df_ctrl.fixed_block = df_fixed_block;
        df_ctrl.hybrid_dflash = false;
        df_ctrl.reset(/*start_dflash=*/true, df_B_cfg);
        int df_cur_block = v12_evict
            ? df_ctrl.state.dflash_cur_block
            : ((!df_fixed_block && df_B_cfg >= 8) ? std::min(8, df_B_cfg) : df_B_cfg);
        float df_ema_acc = 4.0f;
        int32_t df_cand_ids[kMaxV * 32];
        float   df_cand_probs[kMaxV * 32];
        int df_pending_ingest = 0;
        while (stats.completion_tokens < sp.max_tokens) {
            const int max_rem = std::max(1, sp.max_tokens - stats.completion_tokens);
            const int kv_avail = eng.options().max_seq_len - kv_pos - 1;
            const int B = (v11_df_router || df_fixed_block || v12_evict)
                ? chonk::quantize_dflash_block(df_cur_block, df_B_cfg, max_rem, kv_avail, df_fixed_block, v12_evict)
                : std::min({df_cur_block, df_B_cfg, max_rem, kv_avail + 1});
            if (B < 2 || !eng.dflash_slot_ready(0, kv_pos - df_pending_ingest)) {
                if (df_pending_ingest > 0) {
                    eng.dflash_ingest_from_last_taps(0, df_pending_ingest, kv_pos - df_pending_ingest);
                    df_pending_ingest = 0;
                }
                int32_t fed_tok = next_tok;
                if (greedy) {
                    next_tok = eng.step_trunk_m1_greedy(fed_tok, kv_pos, false);
                } else {
                    eng.step_trunk_m1_sample(fed_tok, kv_pos, sample_ids.data(), sample_vals.data());
                    build_top512_probs(sample_ids.data(), sample_vals.data(), sp, probs_buf);
                    next_tok = sample_from_probs(probs_buf, rng);
                }
                processed_tokens.push_back(fed_tok);
                kv_pos += 1;
                if (!emit_one(next_tok)) break;
                continue;
            }
            const int K = B - 1;
            int32_t verify_toks[kMaxV] = {};
            int32_t target[kMaxV] = {};
            int32_t emitted[kMaxV] = {};
            chonk::DFlashConfOut df_conf{};
            int n_acc = 0;

            const auto df_t0 = std::chrono::steady_clock::now();
            if (greedy) {
                eng.step_dflash_fused_c1(0, next_tok, kv_pos, df_pending_ingest, B, 0.0f, 0ULL, allow_shortlist,
                                         verify_toks, target, nullptr, nullptr, nullptr, nullptr, &df_conf);
                while (n_acc < K && target[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                for (int i = 0; i < n_acc; ++i) emitted[i] = verify_toks[i + 1];
                emitted[n_acc] = target[n_acc];
            } else {
                const uint64_t rseed = rng();
                eng.step_dflash_fused_c1(0, next_tok, kv_pos, df_pending_ingest, B, sp.temperature, rseed, allow_shortlist,
                                         verify_toks, target, df_cand_ids, df_cand_probs,
                                         sample_ids.data(), sample_vals.data(), &df_conf);
                for (int i = 0; i < K; ++i) {
                    build_top512_probs(sample_ids.data() + i * 512, sample_vals.data() + i * 512, sp, probs_buf);
                    int32_t chosen = 0;
                    if (spec_verify_stochastic_draft_k(probs_buf, df_cand_ids + i * 32, df_cand_probs + i * 32,
                                                       32, verify_toks[i + 1], rng, chosen)) {
                        emitted[i] = verify_toks[i + 1];
                        n_acc = i + 1;
                    } else {
                        emitted[i] = chosen;
                        break;
                    }
                }
                if (n_acc == K) {
                    build_top512_probs(sample_ids.data() + K * 512, sample_vals.data() + K * 512, sp, probs_buf);
                    emitted[K] = sample_from_probs(probs_buf, rng);
                }
            }
            const float df_round_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - df_t0).count();

            stats.mtp_proposed += K;
            stats.mtp_accepted += n_acc;
            if (!df_fixed_block) {
                if (v12_evict && df_B_cfg >= 4) {
                    df_ctrl.state.dflash_cur_block = df_cur_block;
                    df_ctrl.state.dflash_ema_acc = df_ema_acc;
                    df_ctrl.on_dflash_round(
                        n_acc, B, df_conf.e_acc, df_conf.tail_surv, df_conf.e_acc_proj15,
                        df_conf.top1_probs, df_conf.valid_len, df_round_ms);
                    df_cur_block = df_ctrl.state.dflash_cur_block;
                    df_ema_acc = df_ctrl.state.dflash_ema_acc;
                } else if (v11_df_router && df_B_cfg >= 8) {
                    chonk::dflash_update_adaptive_block(
                        n_acc, B, df_B_cfg,
                        df_conf.e_acc, df_conf.tail_surv, df_conf.e_acc_proj15,
                        df_ema_acc, df_cur_block);
                } else if (df_B_cfg >= 12) {
                    df_ema_acc = 0.65f * df_ema_acc + 0.35f * static_cast<float>(n_acc);
                    if (B == 5) {
                        if (n_acc >= 3 || df_ema_acc >= 2.6f) df_cur_block = 8;
                    } else if (B == 8) {
                        if (n_acc >= 6 || df_ema_acc >= 4.8f) df_cur_block = df_B_cfg;
                        else if (n_acc <= 2 && df_ema_acc < 2.2f) df_cur_block = 5;
                    } else {
                        if (n_acc <= 4 && df_ema_acc < 4.3f) df_cur_block = 8;
                    }
                }
            }

            bool keep_going = true;
            int stop_slot = n_acc;
            for (int i = 0; i <= n_acc; ++i) {
                if (!emit_one(emitted[i])) {
                    keep_going = false;
                    stop_slot = i;
                    break;
                }
            }
            const int n_emit = stop_slot + 1;
            eng.commit_gdp_slot(0, stop_slot, B);
            eng.update_slot_draft_context(0, emitted, n_emit);
            df_pending_ingest = n_emit;
            for (int i = 0; i < n_emit; ++i) processed_tokens.push_back(verify_toks[i]);
            d_last_h = eng.d_final_hidden() + static_cast<size_t>(stop_slot) * eng.config().dim;
            kv_pos += n_emit;
            next_tok = emitted[stop_slot];
            if (!keep_going) break;
        }
    } else if (!use_mtp) {
        // Save end-of-prefill snapshot (slot 0) before decode so multi-turn chat hits even if [THINK] is stripped!
        eng.save_prefix_snapshot(0, processed_tokens, d_last_h, false);
        while (stats.completion_tokens < sp.max_tokens) {
            int32_t fed_tok = next_tok;
            if (greedy) {
                next_tok = eng.step_trunk_m1_greedy(fed_tok, kv_pos, use_cs);
            } else {
                eng.step_trunk_m1_sample(fed_tok, kv_pos, sample_ids.data(), sample_vals.data());
                build_top512_probs(sample_ids.data(), sample_vals.data(), sp, probs_buf);
                next_tok = sample_from_probs(probs_buf, rng);
            }
            processed_tokens.push_back(fed_tok);
            d_last_h = eng.d_final_hidden();
            kv_pos += 1;
            if (!emit_one(next_tok)) break;
        }
    } else {
        // Exact SPEC.md §5.8 MTP-3/4 Speculative Decode (Fused 1-Graph Rounds for BOTH greedy & temp>0!)
        const int D = eng.config().dim;
        int mtp_start = (cached_P > 0) ? (cached_P - 1) : 0;
        int mtp_len = L - mtp_start;
        std::vector<int32_t> shifted(mtp_len);
        for (int i = 0; i < mtp_len - 1; ++i) shifted[i] = prompt_ids[mtp_start + i + 1];
        shifted[mtp_len - 1] = next_tok;

        __nv_bfloat16* d_h_buf = nullptr;
        __nv_bfloat16* d_taps_buf = nullptr;
        cudaMalloc(&d_h_buf, static_cast<size_t>(std::max(mtp_len, 9)) * D * sizeof(__nv_bfloat16));
        if (eng.has_eagle3_3tap()) {
            cudaMalloc(&d_taps_buf, static_cast<size_t>(std::max(mtp_len, 9)) * 3 * D * sizeof(__nv_bfloat16));
        }
        if (cached_P > 0) {
            cudaMemcpy(d_h_buf, eng.prefix_last_hidden(), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_h_buf + D, eng.d_final_hidden(), static_cast<size_t>(suffix_len) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            if (d_taps_buf != nullptr && eng.prefix_last_taps() != nullptr) {
                cudaMemcpy(d_taps_buf, eng.prefix_last_taps(), static_cast<size_t>(3) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
                cudaMemcpy(d_taps_buf + 3 * D, eng.d_eagle3_taps(), static_cast<size_t>(suffix_len) * 3 * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            }
        } else {
            cudaMemcpy(d_h_buf, eng.d_final_hidden(), static_cast<size_t>(L) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            if (d_taps_buf != nullptr) {
                cudaMemcpy(d_taps_buf, eng.d_eagle3_taps(), static_cast<size_t>(L) * 3 * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            }
        }

        eng.forward_mtp(shifted.data(), d_h_buf, mtp_len, mtp_start, !use_cs, d_taps_buf);
        int mtp_pos = L;
        int last_mtp_idx = mtp_len - 1;
        int32_t d0 = 0;
        if (use_cs) {
            d0 = eng.argmax_cauchy_schwarz_hidden(eng.d_mtp_hidden() + static_cast<size_t>(last_mtp_idx) * D);
        } else if (greedy) {
            d0 = eng.argmax_last_logits();
        } else {
            // Sample d0 ~ p_draft(temp, min_p) and record exact q_0 in draft_ids/draft_probs[0..511]!
            eng.extract_last_logits_top512(sample_ids.data(), sample_vals.data());
            build_top512_probs(sample_ids.data(), sample_vals.data(), sp, probs_buf);
            d0 = sample_from_probs(probs_buf, rng);
            std::fill_n(draft_ids, 512, -1);
            std::fill_n(draft_probs, 512, 0.0f);
            for (size_t j = 0; j < probs_buf.size() && j < 512; ++j) {
                draft_ids[j] = probs_buf[j].first;
                draft_probs[j] = probs_buf[j].second;
            }
        }

        // Save end-of-prefill snapshot (slot 0) WITH valid MTP KV cache (0..L-1 exact!)
        // AND mark mid-prefill snapshot (slot 2) MTP-valid since mtp_dsa_state_[0..mid_snap_at2-1] is now populated!
        eng.save_prefix_snapshot(0, processed_tokens, d_last_h, true, d_last_taps);
        if (mid_snap_at2 > 0) eng.mark_prefix_snapshot_mtp_valid(2);

        bool first_round = true;
        int32_t prev_emitted[9] = {};
        int prev_T_sync = 0;

        while (stats.completion_tokens < sp.max_tokens) {
            int32_t verify_toks[9] = {};
            int32_t target[9] = {};
            int32_t emitted[9] = {};
            int n_acc = 0;

            if (greedy) {
                if (first_round) {
                    eng.step_mtp_round_from_d0(
                        next_tok, d0, eng.d_mtp_hidden() + static_cast<size_t>(last_mtp_idx) * D,
                        kv_pos, mtp_pos, eff_mtp, use_cs, allow_shortlist, verify_toks, target);
                    first_round = false;
                } else {
                    eng.step_mtp_round_fused(
                        prev_emitted, prev_T_sync, next_tok,
                        kv_pos, mtp_pos, eff_mtp, use_cs, allow_shortlist, verify_toks, target);
                    mtp_pos += prev_T_sync;
                }
                while (n_acc < eff_mtp && target[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                for (int i = 0; i < n_acc; ++i) emitted[i] = verify_toks[i + 1];
                emitted[n_acc] = target[n_acc];
            } else {
                // True Leviathan Stochastic Speculative Rejection Sampling (d_i ~ p_draft(temp, min_p))!
                const uint64_t round_seed = rng();
                if (first_round) {
                    eng.step_mtp_round_from_d0_sample(
                        next_tok, d0, eng.d_mtp_hidden() + static_cast<size_t>(last_mtp_idx) * D,
                        kv_pos, mtp_pos, eff_mtp, allow_shortlist,
                        round_seed, sp.temperature, sp.min_p,
                        verify_toks, draft_ids, draft_probs, sample_ids.data(), sample_vals.data());
                    first_round = false;
                } else {
                    eng.step_mtp_round_fused_sample(
                        prev_emitted, prev_T_sync, next_tok,
                        kv_pos, mtp_pos, eff_mtp, allow_shortlist,
                        round_seed, sp.temperature, sp.min_p,
                        verify_toks, draft_ids, draft_probs, sample_ids.data(), sample_vals.data(),
                        sp.top_p, sp.top_k);
                    mtp_pos += prev_T_sync;
                }
                if (eng.options().use_gpu_leviathan) {
                    n_acc = eng.verify_leviathan_gpu(
                        sample_ids.data(), sample_vals.data(),
                        verify_toks + 1, draft_ids, draft_probs,
                        eff_mtp, 256, 512, 512, 512,
                        sp.temperature, sp.min_p, round_seed, static_cast<uint64_t>(kv_pos),
                        emitted, sp.top_p, sp.top_k);
                } else {
                    for (int i = 0; i < eff_mtp; ++i) {
                        build_top512_probs(sample_ids.data() + i * 512, sample_vals.data() + i * 512, sp, probs_buf);
                        int32_t chosen = 0;
                        if (spec_verify_stochastic_draft(probs_buf, draft_ids + i * 512, draft_probs + i * 512,
                                                         verify_toks[i + 1], rng, chosen)) {
                            emitted[i] = verify_toks[i + 1];
                            n_acc = i + 1;
                        } else {
                            emitted[i] = chosen;
                            break;
                        }
                    }
                    if (n_acc == eff_mtp) {
                        build_top512_probs(sample_ids.data() + eff_mtp * 512, sample_vals.data() + eff_mtp * 512, sp, probs_buf);
                        emitted[eff_mtp] = sample_from_probs(probs_buf, rng);
                    }
                }
            }

            stats.mtp_proposed += eff_mtp;
            stats.mtp_accepted += n_acc;

            bool keep_going = true;
            int stop_slot = n_acc;
            for (int i = 0; i <= n_acc; ++i) {
                if (!emit_one(emitted[i])) {
                    keep_going = false;
                    stop_slot = i;
                    break;
                }
            }

            eng.commit_gdp_slot(0, stop_slot, eff_mtp + 1);
            for (int i = 0; i <= stop_slot; ++i) processed_tokens.push_back(verify_toks[i]);
            d_last_h = eng.d_final_hidden() + static_cast<size_t>(stop_slot) * D;
            d_last_taps = eng.has_eagle3_3tap()
                ? (eng.d_eagle3_taps() + static_cast<size_t>(stop_slot) * 3 * D)
                : nullptr;
            kv_pos += (stop_slot + 1);
            next_tok = emitted[n_acc];

            if (!keep_going) {
                if (stop_slot > 0 && eng.options().enable_prefix_cache) {
                    eng.forward_mtp(emitted, eng.d_final_hidden(), stop_slot, mtp_pos, false);
                }
                mtp_cache_valid = true;
                break;
            }

            for (int i = 0; i <= n_acc; ++i) prev_emitted[i] = emitted[i];
            prev_T_sync = n_acc + 1;
        }
        cudaFree(d_h_buf);
        if (d_taps_buf != nullptr) cudaFree(d_taps_buf);
    }

    // Save end-of-generation snapshot (slot 1)
    eng.save_prefix_snapshot(1, processed_tokens, d_last_h, mtp_cache_valid, d_last_taps);

    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill_end).count();
}

static std::vector<int32_t> read_i32_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t bytes = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<int32_t> v(bytes / sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(int32_t)));
    return v;
}

static std::vector<float> read_tensor_bin_as_f32(const std::string& path, size_t expected_count, bool is_fp32) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t bytes = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    // Auto-detect BF16 (2 B/elem) vs FP32 (4 B/elem) from file byte size
    bool file_is_bf16 = (!is_fp32 && bytes == expected_count * sizeof(uint16_t)) ||
                        (bytes == expected_count * sizeof(uint16_t));
    if (file_is_bf16) {
        std::vector<__nv_bfloat16> raw(bytes / sizeof(__nv_bfloat16));
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) out[i] = __bfloat162float(raw[i]);
        return out;
    }
    std::vector<float> v(bytes / sizeof(float));
    ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

static void run_verify_golden(chonk::NemoChonkEngine& eng, const std::string& golden_dir) {
    std::printf("=== Golden Reference Verification: %s ===\n", golden_dir.c_str());

    std::vector<int32_t> prompt_ids = read_i32_bin(golden_dir + "/prompt_ids.bin");
    if (prompt_ids.empty()) {
        std::ifstream ifs(golden_dir + "/manifest.json");
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            auto manifest = chonk::json::parse(oss.str());
            if (auto* ids = manifest.get("input_ids"); ids && ids->is_array()) {
                for (const auto& v : ids->as_array()) prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
            } else if (auto* ids2 = manifest.get("token_ids"); ids2 && ids2->is_array()) {
                for (const auto& v : ids2->as_array()) prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
            }
        }
    }
    if (prompt_ids.empty()) {
        throw std::runtime_error("Could not load prompt_ids.bin or manifest.json from " + golden_dir);
    }
    std::printf("  Prompt (%zu tokens):", prompt_ids.size());
    for (int32_t id : prompt_ids) std::printf(" %d", id);
    std::printf("\n");

    int matched_taps = 0;
    int32_t ref_top1 = -1, got_top1 = -1;

    auto tap = [&](const std::string& tag, const void* d_ptr, bool is_fp32, size_t count) {
        std::string path = golden_dir + "/" + tag + ".bin";
        std::ifstream test(path, std::ios::binary);
        if (!test.good()) return;
        test.close();

        std::vector<float> ref = read_tensor_bin_as_f32(path, count, is_fp32);
        std::vector<float> got(count);
        if (is_fp32) {
            cudaMemcpy(got.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost);
        } else {
            std::vector<__nv_bfloat16> tmp(count);
            cudaMemcpy(tmp.data(), d_ptr, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < count; ++i) got[i] = __bfloat162float(tmp[i]);
        }
        compare_and_report(tag, ref, got);
        matched_taps++;
        if (tag == "prefill_logits_last") {
            print_top5("Ref ", ref);
            print_top5("Got ", got);
            ref_top1 = static_cast<int32_t>(std::max_element(ref.begin(), ref.end()) - ref.begin());
            got_top1 = static_cast<int32_t>(std::max_element(got.begin(), got.end()) - got.begin());
            std::printf("  Top-1 token: ref=%d vs got=%d -> %s\n",
                        ref_top1, got_top1, (ref_top1 == got_top1 ? "EXACT MATCH!" : "MISMATCH!"));
        }
    };

    eng.reset_state();
    eng.forward_trunk(prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0, true, true, false, tap);

    // MTP-3 Draft Parity Verification (if mtp_draft_ids.bin exists!)
    std::vector<int32_t> ref_mtp = read_i32_bin(golden_dir + "/mtp_draft_ids.bin");
    if (!ref_mtp.empty() && eng.options().load_mtp && eng.config().mtp.enabled) {
        const int L = static_cast<int>(prompt_ids.size());
        const int D = eng.config().dim;
        int32_t first_tok = eng.argmax_last_logits();

        std::vector<int32_t> shifted(L);
        for (int i = 0; i < L - 1; ++i) shifted[i] = prompt_ids[i + 1];
        shifted[L - 1] = first_tok;

        __nv_bfloat16* d_h_buf = nullptr;
        cudaMalloc(&d_h_buf, static_cast<size_t>(L) * D * sizeof(__nv_bfloat16));
        cudaMemcpy(d_h_buf, eng.d_final_hidden(), static_cast<size_t>(L) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);

        std::vector<int32_t> got_mtp;
        // Step 0
        eng.forward_mtp(shifted.data(), d_h_buf, L, 0, true,
                        eng.has_eagle3_3tap() ? eng.d_eagle3_taps() : nullptr);
        got_mtp.push_back(eng.argmax_last_logits());
        auto check_mtp_step = [&](int s, int h_row_idx) {
            std::string hpath = golden_dir + "/mtp_step" + std::to_string(s) + "_hidden.bin";
            if (std::ifstream(hpath, std::ios::binary).good()) {
                std::vector<float> ref = read_tensor_bin_as_f32(hpath, D, false);
                std::vector<__nv_bfloat16> tmp(D);
                cudaMemcpy(tmp.data(), eng.d_mtp_hidden() + static_cast<size_t>(h_row_idx) * D,
                           D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
                std::vector<float> got(D);
                for (int i = 0; i < D; ++i) got[i] = __bfloat162float(tmp[i]);
                compare_and_report("mtp_step" + std::to_string(s) + "_hid", ref, got);
            }
            std::string lpath = golden_dir + "/mtp_step" + std::to_string(s) + "_logits.bin";
            if (std::ifstream(lpath, std::ios::binary).good()) {
                std::vector<float> ref = read_tensor_bin_as_f32(lpath, eng.config().vocab_size, true);
                std::vector<float> got;
                eng.copy_last_logits_to_host(got);
                compare_and_report("mtp_step" + std::to_string(s) + "_log", ref, got);
            }
        };
        check_mtp_step(0, L - 1);

        // Steps 1 .. ref_mtp.size() - 1
        cudaMemcpy(d_h_buf, eng.d_mtp_hidden() + static_cast<size_t>(L - 1) * D, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
        for (int s = 1; s < static_cast<int>(ref_mtp.size()); ++s) {
            int32_t prev_d = got_mtp.back();
            eng.forward_mtp(&prev_d, d_h_buf, 1, L + s - 1, true);
            got_mtp.push_back(eng.argmax_last_logits());
            check_mtp_step(s, 0);
            cudaMemcpy(d_h_buf, eng.d_mtp_hidden(), D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
        }
        cudaFree(d_h_buf);

        int m_match = 0;
        for (size_t i = 0; i < std::min(ref_mtp.size(), got_mtp.size()); ++i) {
            if (ref_mtp[i] == got_mtp[i]) ++m_match;
        }
        std::printf("\n  [MTP-3 DRAFT PARITY] %d/%zu draft tokens match exactly!\n", m_match, ref_mtp.size());
        std::printf("    Ref:"); for (int32_t x : ref_mtp) std::printf(" %d", x); std::printf("\n");
        std::printf("    Got:"); for (int32_t x : got_mtp) std::printf(" %d", x); std::printf("\n");
    }

    // Optional greedy rollout parity check if generated_ids.bin exists!
    std::vector<int32_t> ref_gen = read_i32_bin(golden_dir + "/generated_ids.bin");
    if (!ref_gen.empty()) {
        int n_gen = static_cast<int>(ref_gen.size());
        // Re-run prefill cleanly so rollout is independent of MTP check above
        eng.reset_state();
        eng.forward_trunk(prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0, true, true, false);
        std::vector<int32_t> got_gen;
        got_gen.push_back(eng.argmax_last_logits());
        int kv_pos = static_cast<int>(prompt_ids.size());
        int32_t cur = got_gen.back();
        for (int step = 1; step < n_gen; ++step) {
            cur = eng.step_trunk_m1_greedy(cur, kv_pos, false);
            got_gen.push_back(cur);
            kv_pos += 1;
        }
        int exact_prefix = 0;
        while (exact_prefix < n_gen && got_gen[exact_prefix] == ref_gen[exact_prefix]) ++exact_prefix;
        std::printf("\n  [ROLLOUT PARITY] %d/%d greedy tokens match exactly!\n", exact_prefix, n_gen);
        std::printf("    Ref:"); for (int32_t x : ref_gen) std::printf(" %d", x); std::printf("\n");
        std::printf("    Got:"); for (int32_t x : got_gen) std::printf(" %d", x); std::printf("\n");
    }

    std::printf("=== Golden verification complete (%d checkpoints verified) ===\n", matched_taps);
}

static void run_verify_vision(const std::string& model_dir, const std::string& png_path, const std::string& golden_bin) {
    std::printf("=== Vision Golden Verification: img=%s ref=%s ===\n", png_path.c_str(), golden_bin.c_str());
    chonk::SafetensorsLoader loader;
    loader.open(model_dir);
    chonk::PixtralVisionEncoder vis;
    std::string err;
    if (!vis.load(loader, model_dir + "/params.json", &err)) {
        throw std::runtime_error("PixtralVisionEncoder::load failed: " + err);
    }
    std::ifstream ifs(png_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open image: " + png_path);
    std::vector<uint8_t> raw(static_cast<size_t>(ifs.tellg()));
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    chonk::EncodedImage enc;
    auto t0 = std::chrono::steady_clock::now();
    if (!vis.encode_image_bytes(raw.data(), raw.size(), enc, st, &err)) {
        throw std::runtime_error("encode_image_bytes failed: " + err);
    }
    cudaStreamSynchronize(st);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  Encoded %d tokens (grid %dx%d, placeholder_len=%zu) in %.2f ms\n",
                enc.n_tokens, enc.grid_h, enc.grid_w, enc.placeholder_tokens.size(), ms);

    const size_t cnt = static_cast<size_t>(enc.n_tokens) * enc.text_hidden_size;
    std::vector<__nv_bfloat16> got_bf16(cnt);
    cudaMemcpy(got_bf16.data(), enc.d_embeds, cnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    std::vector<float> got_f32(cnt);
    for (size_t i = 0; i < cnt; ++i) got_f32[i] = __bfloat162float(got_bf16[i]);

    if (!golden_bin.empty()) {
        std::vector<float> ref_f32 = read_tensor_bin_as_f32(golden_bin, cnt, false);
        if (ref_f32.empty()) throw std::runtime_error("Cannot read golden vision bin: " + golden_bin);
        compare_and_report("vision_embeds", ref_f32, got_f32);
    }
    cudaStreamDestroy(st);
}

// ============================================================================
// Production Continuous-Batched (B = 1..16) Backend bridging NemoChonkEngine +
// PixtralVisionEncoder into ContinuousBatchScheduler & HttpServer!
// ============================================================================
class NemoChonkBatchBackend : public chonk::IBatchBackend {
public:
    NemoChonkBatchBackend(chonk::NemoChonkEngine& eng,
                          chonk::PixtralVisionEncoder* vision,
                          const chonk::TekkenTokenizer& tok,
                          int max_batch,
                          int mtp_depth,
                          bool default_stoch_tree5 = false)
        : eng_(eng), vision_(vision), tok_(tok),
          max_batch_(std::max(1, std::min(max_batch, chonk::NemoChonkEngine::kMaxBatchSlots))),
          mtp_depth_(mtp_depth),
          default_stoch_tree5_(default_stoch_tree5) {
        for (int s = 0; s < chonk::NemoChonkEngine::kMaxBatchSlots; ++s) {
            slots_[s].rng.seed(0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(s) * 1000003ULL);
            slots_[s].sam.attach_global(eng_.options().enable_global_sam ? &global_sam_ : nullptr);
        }
    }

    bool compute_prompt_logprobs(int32_t slot_id,
                                 const std::vector<int32_t>& prompt_ids,
                                 chonk::PromptLogprobsResult& out) override {
        auto t0 = std::chrono::steady_clock::now();
        try {
            if (slot_id < 0 || slot_id >= max_batch_) {
                out.ok = false;
                out.error = "Invalid slot_id";
                return false;
            }
            if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) > eng_.options().max_seq_len) {
                out.ok = false;
                out.error = "Prompt length out of bounds";
                return false;
            }
            eng_.compute_prompt_logprobs_slot(
                slot_id, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                out.prompt_logprobs, out.first_token, out.first_token_logprob);
            auto t1 = std::chrono::steady_clock::now();
            out.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out.ok = true;
            return true;
        } catch (const std::exception& e) {
            out.ok = false;
            out.error = e.what()[0] ? std::string(e.what()) : std::string("prompt logprobs failed");
            return false;
        } catch (...) {
            out.ok = false;
            out.error = "prompt logprobs failed (unknown exception)";
            return false;
        }
    }

    int32_t max_batch_size() const override { return max_batch_; }
    int32_t max_mtp_batch_size() const override {
        return std::min({max_batch_, eng_.options().batch_mtp_max_b, chonk::NemoChonkEngine::kMaxMtpBatchSlots});
    }
    void set_scheduler_load_hint(int32_t total_load) override { load_hint_ = total_load; }
    bool supports_batch_prefill() const override { return true; }
    bool supports_chunked_prefill() const override { return true; }

    chonk::PrefillResult prefill_slot_chunk(int32_t slot_id,
                                            const std::vector<int32_t>& prompt_ids,
                                            int32_t chunk_offset,
                                            int32_t chunk_len,
                                            bool is_final_chunk,
                                            const chonk::SamplingParams& sampling,
                                            const std::vector<chonk::ImageAttachment>& images) override {
        if (!images.empty()) {
            if (!is_final_chunk) {
                chonk::PrefillResult pr;
                pr.ok = true;
                return pr;
            }
            return prefill_slot(slot_id, prompt_ids, sampling, images);
        }

        chonk::PrefillResult res;
        auto t0 = std::chrono::steady_clock::now();
        try {
            if (slot_id < 0 || slot_id >= max_batch_) {
                res.ok = false; res.error = "Invalid slot_id"; return res;
            }
            const int T_full = static_cast<int>(prompt_ids.size());
            if (T_full <= 0 || T_full >= eng_.options().max_seq_len) {
                res.ok = false; res.error = "Prompt length out of bounds"; return res;
            }

            auto& ss = slots_[slot_id];
            int cur_off = chunk_offset;

            if (cur_off == 0) {
                ss.reset_fields();
                ss.rng.seed(sampling.seed >= 0 ? static_cast<uint64_t>(sampling.seed)
                                          : (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                                             (slot_id * 0x517cc1b727220a95ULL)));

                int initial_cached = 0;
                bool mtp_valid = false;
                if (eng_.options().enable_prefix_cache) {
                    initial_cached = eng_.try_restore_prefix_snapshot_for_slot(slot_id, prompt_ids, &mtp_valid);
                }
                ss.chunk_initial_cached = initial_cached;
                ss.chunk_mtp_cache_valid = mtp_valid;
                if (initial_cached == 0) {
                    eng_.reset_slot(slot_id);
                } else {
                    res.cached_prefix_tokens = initial_cached;
                    cur_off = initial_cached;
                }
            }

            const bool use_peagle3 = (eng_.peagle3_loaded() && slot_id < 4 && sampling.max_tokens > 1 && load_hint_ <= 1);
            const bool use_mtp = (!use_peagle3 && mtp_depth_ >= 3 && eng_.options().load_mtp &&
                                  sampling.max_tokens > 1 && load_hint_ <= max_mtp_batch_size() &&
                                  slot_id < chonk::NemoChonkEngine::kMaxMtpBatchSlots);

            const int end_off = std::min(T_full, cur_off + std::max(1, chunk_len));
            const bool final_now = (end_off >= T_full);
            const bool skip_tail_l43 = (sampling.max_tokens <= 1 || load_hint_ > max_mtp_batch_size());

            // A request with thinking disabled ends with a prefilled [THINK][/THINK] pair
            // (#88). The next turn renders the same history without that pair, so a
            // snapshot taken after it never matches again. Save the snapshot before
            // the pair, then prefill it.
            const int think_tail = final_now && eng_.options().enable_prefix_cache && T_full >= 66
                    ? prefill_think_tail_len(tok_, prompt_ids) : 0;
            bool snapped_before_think_tail = false;
            int pre_seeded_mtp_pos = 0;
            if (cur_off >= T_full) {
                // Exact warm prefix-cache hit (0 tokens to prefill!): compute logits from restored last_hidden!
                eng_.compute_logits_from_slot_last_hidden(slot_id, T_full);
            } else {
                auto prefill_to = [&](int stop) {
                    // Keep DFlash ingestion enabled across both parts of a final span.
                    eng_.prefill_slot(
                        slot_id, prompt_ids.data() + cur_off, stop - cur_off,
                        nullptr, nullptr, 0, /*compute_logits=*/stop == T_full, /*kv_pos_start=*/cur_off,
                        /*skip_tail_l43_hint=*/!final_now || skip_tail_l43,
                        /*save_final_snap=*/false, /*need_full_hidden=*/false);
                };
                // Capture recurrent state at the budget, then finish the same scheduler span.
                static_assert(chonk::kSnapAlign == chonk::NemoChonkEngine::kKvPageSize);
                const auto& opts = eng_.options();
                const int cut = opts.enable_prefix_cache && opts.prefix_cache_slots > 0
                    ? chonk::plan_budget_cut(cur_off, end_off, T_full, eng_.kv_pool_total_tokens()) : 0;
                if (cut) {
                    prefill_to(cut);
                    eng_.save_prefix_snapshot_from_slot(
                        slot_id, std::vector<int32_t>(prompt_ids.begin(), prompt_ids.begin() + cut),
                        eng_.slot_last_hidden(slot_id), /*mtp_valid=*/false, eng_.slot_last_taps(slot_id));
                    cur_off = cut; // Drafter seeding below uses only the last span's hidden rows.
                }
                if (final_now && think_tail > 0 && T_full - think_tail > cur_off && T_full - think_tail >= 64) {
                    const int main_end = T_full - think_tail;
                    const int main_len = main_end - cur_off;
                    prefill_to(main_end);
                    // The drafters read their context window from the hidden rows of the main
                    // span; seed them here, while those rows still exist.
                    const int main_rows = std::min(main_len, eng_.last_prefill_hidden_rows());
                    if (use_peagle3 && main_rows > 0) {
                        const int sync_n = std::min(main_rows, 256);
                        eng_.peagle3_sync_slot(slot_id, sync_n, main_end - sync_n,
                                               eng_.peagle3_is_ar() ? (prompt_ids.data() + main_end - sync_n) : nullptr,
                                               /*from_verify_pool=*/false);
                    }
                    if (use_mtp && main_rows > 1) {
                        const int seed_rows = std::min(main_rows, 512);
                        const int row_off = main_rows - seed_rows;
                        eng_.forward_mtp_slot(
                            slot_id, prompt_ids.data() + (main_end - seed_rows) + 1,
                            eng_.d_final_hidden() + static_cast<size_t>(row_off) * eng_.config().dim,
                            seed_rows - 1, 0, false,
                            eng_.has_eagle3_3tap() ? (eng_.d_eagle3_taps() + static_cast<size_t>(row_off) * 3 * eng_.config().dim) : nullptr);
                        pre_seeded_mtp_pos = seed_rows - 1;
                        // Close the bridge pair (prompt_ids[main_end], h[main_end - 1]) before the tail overwrites slot_last_hidden.
                        eng_.forward_mtp_slot(
                            slot_id, prompt_ids.data() + main_end, eng_.slot_last_hidden(slot_id),
                            1, pre_seeded_mtp_pos, false, eng_.slot_last_taps(slot_id));
                        pre_seeded_mtp_pos += 1;
                    }
                    eng_.save_prefix_snapshot_from_slot(
                        slot_id, std::vector<int32_t>(prompt_ids.begin(), prompt_ids.begin() + main_end),
                        eng_.slot_last_hidden(slot_id), /*mtp_valid=*/false, eng_.slot_last_taps(slot_id));
                    snapped_before_think_tail = true;
                    cur_off = main_end; // Drafter seeding below advances from pre_seeded_mtp_pos.
                }
                if (cur_off < end_off) prefill_to(end_off);
            }

            if (!final_now) {
                auto t1 = std::chrono::steady_clock::now();
                res.ok = true;
                res.prompt_tokens = T_full;
                res.next_chunk_offset = end_off;
                res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return res;
            }

            // Final chunk complete: sample first token and finalize active slot state!
            if (sampling.ban_tool_calls && tok_.special().tool_calls >= 0) {
                eng_.mask_last_logits_token(tok_.special().tool_calls);
            }
            int32_t first_tok = 0;
            if (sampling.temperature <= 0.0f) {
                first_tok = eng_.argmax_last_logits();
            } else {
                int32_t cids[512];
                float cvals[512];
                eng_.extract_last_logits_top512(cids, cvals);
                std::vector<std::pair<int32_t, float>> probs;
                build_top512_probs(cids, cvals, sampling, probs);
                first_tok = sample_from_probs(probs, ss.rng);
            }

            bool prompt_ascii = prompt_allows_shortlist(tok_, prompt_ids);
            ss.allow_shortlist = prompt_ascii;
            ss.dflash_pending_ingest = 0;
            ss.dflash_staged_taps = 0;
            ss.dflash_pending_batch = false;
            eng_.update_slot_draft_context(slot_id, prompt_ids.data(), T_full);
            eng_.update_slot_draft_context(slot_id, &first_tok, 1);

            ss.use_mtp = use_mtp;
            ss.processed_tokens = prompt_ids;
            init_content_hint_after_prefill(ss, ss.processed_tokens, first_tok, sampling);
            ss.last_hidden_row = 0;
            ss.last_snapped_len = 0;
            ss.sam.reset();
            ss.sam.attach_global(eng_.options().enable_global_sam ? &global_sam_ : nullptr);
            if (eng_.options().enable_prompt_lookup) {
                ss.sam.feed(ss.processed_tokens);
                ss.sam.feed_one(first_tok);
            }
            ss.peagle3_ctx_len = 0;
            if (use_peagle3) {
                const int avail = std::min(T_full - cur_off, eng_.last_prefill_hidden_rows());
                const int sync_n = std::min(avail, 256);
                if (sync_n > 0) {
                    const int sync_pos = T_full - sync_n;
                    eng_.peagle3_sync_slot(slot_id, sync_n, sync_pos,
                                           eng_.peagle3_is_ar() ? (ss.processed_tokens.data() + sync_pos) : nullptr,
                                           /*from_verify_pool=*/false);
                } else {
                    const int32_t last_p = ss.processed_tokens.back();
                    eng_.peagle3_sync_slot(slot_id, 1, T_full - 1,
                                           eng_.peagle3_is_ar() ? &last_p : nullptr,
                                           /*from_verify_pool=*/true);
                }
                ss.peagle3_ctx_len = T_full;
            }
            ss.mtp_pos = 0;
            bool mtp_synced_exact = false;
            if (use_mtp) {
                // Fast bounded trailing-window MTP seeding (<= 512 tokens) -> ~3 ms instead of 500+ ms at 32K, 0.0000 KL!
                if (cur_off >= T_full && ss.chunk_mtp_cache_valid) {
                    ss.mtp_pos = T_full - 1;
                    mtp_synced_exact = true;
                } else if (pre_seeded_mtp_pos > 0) {
                    const int avail_rows = std::min(T_full - cur_off, eng_.last_prefill_hidden_rows());
                    if (avail_rows > 1) {
                        eng_.forward_mtp_slot(
                            slot_id,
                            ss.processed_tokens.data() + cur_off + 1,
                            eng_.d_final_hidden(),
                            avail_rows - 1, pre_seeded_mtp_pos, false,
                            eng_.has_eagle3_3tap() ? eng_.d_eagle3_taps() : nullptr);
                        ss.mtp_pos = pre_seeded_mtp_pos + (avail_rows - 1);
                    } else {
                        ss.mtp_pos = pre_seeded_mtp_pos;
                    }
                } else {
                    const int avail_rows = std::min(T_full - cur_off, eng_.last_prefill_hidden_rows());
                    const int seed_rows = std::min(avail_rows, 512);
                    if (seed_rows > 1) {
                        const int row_off = avail_rows - seed_rows;
                        const int tok_start = T_full - seed_rows;
                        eng_.forward_mtp_slot(
                            slot_id,
                            ss.processed_tokens.data() + tok_start + 1,
                            eng_.d_final_hidden() + static_cast<size_t>(row_off) * eng_.config().dim,
                            seed_rows - 1, 0, false,
                            eng_.has_eagle3_3tap() ? (eng_.d_eagle3_taps() + static_cast<size_t>(row_off) * 3 * eng_.config().dim) : nullptr);
                        ss.mtp_pos = seed_rows - 1;
                    } else {
                        ss.mtp_pos = 0;
                    }
                }
                ss.n_sync = 1;
                ss.sync_toks[0] = first_tok;
            }

            if (eng_.options().enable_prefix_cache && T_full >= 64) {
                if (snapped_before_think_tail) {
                    // The snapshot the next turn can match was already saved before the think pair.
                    ss.last_snapped_len = T_full;
                } else if (T_full - ss.chunk_initial_cached >= 32) {
                    if (eng_.save_prefix_snapshot_from_slot(
                            slot_id, ss.cache_key(), eng_.slot_last_hidden(slot_id),
                            use_mtp && mtp_synced_exact, eng_.slot_last_taps(slot_id))) {
                        ss.last_snapped_len = T_full;
                    }
                } else if (cur_off >= T_full) {
                    ss.last_snapped_len = T_full;
                }
            }

            ss.active = true;
            auto t1 = std::chrono::steady_clock::now();
            res.first_token = first_tok;
            res.prompt_tokens = T_full;
            res.next_chunk_offset = T_full;
            res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.ok = true;
        } catch (const std::exception& e) {
            res.ok = false;
            res.error = e.what()[0] ? std::string(e.what()) : "chunked prefill failed";
        } catch (...) {
            res.ok = false;
            res.error = "chunked prefill failed (unknown exception)";
        }
        return res;
    }

    std::vector<chonk::PrefillResult> prefill_batch(
        const std::vector<chonk::BatchPrefillItem>& items) override {
        const int B = static_cast<int>(items.size());
        std::vector<chonk::PrefillResult> out(static_cast<size_t>(B));
        if (B <= 0) return out;
        auto fail_unfinished = [&](const std::string& msg) {
            for (int b = 0; b < B; ++b) {
                if (!out[b].ok && out[b].error.empty()) {
                    out[b].ok = false;
                    out[b].error = msg;
                } else if (out[b].ok && out[b].first_token < 0) {
                    out[b].ok = false;
                    out[b].error = msg;
                }
            }
        };
        try {
            // 1. Partition items into prefix-cache hits (>=64 matched tokens) and cold prompts.
            std::vector<int> hit_indices;
            std::vector<int> cold_indices;
            hit_indices.reserve(static_cast<size_t>(B));
            cold_indices.reserve(static_cast<size_t>(B));
            if (eng_.options().enable_prefix_cache) {
                for (int b = 0; b < B; ++b) {
                    const int match_len = eng_.find_prefix_cache_match_len(*items[b].prompt_ids);
                    if (match_len >= 64) {
                        hit_indices.push_back(b);
                    } else {
                        cold_indices.push_back(b);
                    }
                }
            } else {
                for (int b = 0; b < B; ++b) cold_indices.push_back(b);
            }

            // 2. Prefix-cache hits run directly via prefill_slot() (instant zero-copy KV+GDP restore + tiny suffix!).
            for (int idx : hit_indices) {
                out[idx] = prefill_slot(items[idx].slot_id, *items[idx].prompt_ids, items[idx].sampling, {});
            }

            // 3. Coalesce cold items sharing a common prefix P_shared >= 256 tokens (e.g., concurrent subagents
            //    sharing the same system prompt + tools): prefill P_shared ONCE, snapshot it, and route all
            //    matching cold items through prefill_slot() so they share ref-counted KV pages zero-copy!
            if (eng_.options().enable_prefix_cache && cold_indices.size() >= 2u) {
                std::vector<int> distinct_cold;
                distinct_cold.reserve(cold_indices.size());
                std::vector<bool> consumed(cold_indices.size(), false);
                for (size_t i = 0; i < cold_indices.size(); ++i) {
                    if (consumed[i]) continue;
                    const int bi = cold_indices[i];
                    const auto& pi = *items[bi].prompt_ids;
                    if (pi.size() < 256u) {
                        distinct_cold.push_back(bi);
                        consumed[i] = true;
                        continue;
                    }
                    std::vector<int> grp_idx;
                    grp_idx.push_back(bi);
                    size_t common_len = pi.size();
                    for (size_t j = i + 1; j < cold_indices.size(); ++j) {
                        if (consumed[j]) continue;
                        const int bj = cold_indices[j];
                        const auto& pj = *items[bj].prompt_ids;
                        if (pj.size() < 256u) continue;
                        const size_t lim = std::min(common_len, pj.size());
                        if (lim < 256u) continue;
                        if (!std::equal(pi.begin(), pi.begin() + 256, pj.begin())) continue;
                        size_t lcp = 256u;
                        while (lcp < lim && pi[lcp] == pj[lcp]) ++lcp;
                        common_len = lcp;
                        grp_idx.push_back(bj);
                        consumed[j] = true;
                    }
                    consumed[i] = true;
                    if (grp_idx.size() >= 2u && common_len >= 256u) {
                        const int P_shared = static_cast<int>(common_len);
                        const int lead_b = grp_idx[0];
                        const int lead_slot = items[lead_b].slot_id;
                        auto ts0 = std::chrono::steady_clock::now();
                        eng_.reset_slot(lead_slot);
                        eng_.prefill_slot(
                            lead_slot, pi.data(), P_shared,
                            nullptr, nullptr, 0,
                            /*compute_logits=*/false, /*kv_pos_start=*/0,
                            /*skip_tail_l43_hint=*/false, /*save_final_snap=*/false);
                        bool shared_mtp_ok = false;
                        if (mtp_depth_ >= 3 && eng_.options().load_mtp && load_hint_ <= max_mtp_batch_size() &&
                            lead_slot < chonk::NemoChonkEngine::kMaxMtpBatchSlots && P_shared > 1) {
                            eng_.forward_mtp_slot(lead_slot, pi.data() + 1, eng_.d_final_hidden(), P_shared - 1, 0, false);
                            shared_mtp_ok = true;
                        }
                        std::vector<int32_t> shared_toks(pi.begin(), pi.begin() + P_shared);
                        eng_.save_prefix_snapshot_from_slot(
                            lead_slot, shared_toks, eng_.slot_last_hidden(lead_slot),
                            shared_mtp_ok, eng_.slot_last_taps(lead_slot));
                        const double shared_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

                        for (size_t g = 0; g < grp_idx.size(); ++g) {
                            const int gb = grp_idx[g];
                            out[gb] = prefill_slot(items[gb].slot_id, *items[gb].prompt_ids, items[gb].sampling, {});
                            if (g == 0) {
                                // Lead item paid the cold shared-prefix prefill cost.
                                out[gb].cached_prefix_tokens = 0;
                                out[gb].prefill_ms += shared_ms;
                            }
                        }
                    } else {
                        distinct_cold.push_back(bi);
                    }
                }
                cold_indices = std::move(distinct_cold);
            }

            // 4. Remaining truly distinct cold items: single item via prefill_slot(), >=2 via packed prefill_batch_slots().
            if (cold_indices.size() == 1u) {
                const int idx = cold_indices[0];
                out[idx] = prefill_slot(items[idx].slot_id, *items[idx].prompt_ids, items[idx].sampling, {});
            } else if (cold_indices.size() >= 2u) {
                const int Bc = static_cast<int>(cold_indices.size());
                auto t0 = std::chrono::steady_clock::now();
                int slots_arr[chonk::NemoChonkEngine::kMaxBatchSlots] = {};
                const int32_t* tok_ptrs[chonk::NemoChonkEngine::kMaxBatchSlots] = {};
                int lens_arr[chonk::NemoChonkEngine::kMaxBatchSlots] = {};
                int32_t argmax_out[chonk::NemoChonkEngine::kMaxBatchSlots] = {};
                int32_t ban_toks_arr[chonk::NemoChonkEngine::kMaxBatchSlots];
                bool any_stoch = false;
                bool any_ban = false;
                bool skip_tail = (load_hint_ > max_mtp_batch_size());
                for (int c = 0; c < Bc; ++c) {
                    const int b = cold_indices[c];
                    slots_arr[c] = items[b].slot_id;
                    tok_ptrs[c]  = items[b].prompt_ids->data();
                    lens_arr[c]  = static_cast<int>(items[b].prompt_ids->size());
                    ban_toks_arr[c] = (items[b].sampling.ban_tool_calls && tok_.special().tool_calls >= 0)
                                          ? tok_.special().tool_calls : -1;
                    if (ban_toks_arr[c] >= 0) any_ban = true;
                    if (items[b].sampling.temperature > 0.0f) any_stoch = true;
                }
                std::vector<int32_t> cids;
                std::vector<float>   cvals;
                if (any_stoch) {
                    cids.resize(static_cast<size_t>(Bc) * 512);
                    cvals.resize(static_cast<size_t>(Bc) * 512);
                }
                eng_.prefill_batch_slots(
                    Bc, slots_arr, tok_ptrs, lens_arr, skip_tail, argmax_out,
                    any_stoch ? cids.data() : nullptr, any_stoch ? cvals.data() : nullptr,
                    any_ban ? ban_toks_arr : nullptr);

                auto t1 = std::chrono::steady_clock::now();
                const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(Bc);

                int packed_off = 0;
                for (int c = 0; c < Bc; ++c) {
                    const int b = cold_indices[c];
                    const int s = items[b].slot_id;
                    const auto& pids = *items[b].prompt_ids;
                    const auto& sp = items[b].sampling;
                    auto& ss = slots_[s];
                    ss.reset_fields();
                    ss.sam.attach_global(eng_.options().enable_global_sam ? &global_sam_ : nullptr);
                    ss.rng.seed(sp.seed >= 0 ? static_cast<uint64_t>(sp.seed)
                                        : (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ (s * 0x517cc1b727220a95ULL)));

                    int32_t first_tok = argmax_out[c];
                    if (sp.temperature > 0.0f) {
                        std::vector<std::pair<int32_t, float>> probs;
                        build_top512_probs(cids.data() + static_cast<size_t>(c) * 512,
                                           cvals.data() + static_cast<size_t>(c) * 512, sp, probs);
                        first_tok = sample_from_probs(probs, ss.rng);
                    }
                    bool prompt_ascii = prompt_allows_shortlist(tok_, pids);
                    ss.allow_shortlist = prompt_ascii;
                    ss.dflash_pending_ingest = 0;
                    ss.dflash_staged_taps = 0;
                    ss.dflash_pending_batch = false;
                    eng_.update_slot_draft_context(s, pids.data(), static_cast<int>(pids.size()));
                    eng_.update_slot_draft_context(s, &first_tok, 1);
                    // Wave 5E (Specialist 5): Fix Prompt-Blind MTP in prefill_batch()!
                    // Sync MTP DSA KV cache over each batched prompt using packed d_final_hidden_ + d_eagle3_taps_!
                    const bool use_mtp = (load_hint_ <= max_mtp_batch_size() && mtp_depth_ >= 3 &&
                                          eng_.options().load_mtp && sp.max_tokens > 1 &&
                                          s < chonk::NemoChonkEngine::kMaxMtpBatchSlots);
                    ss.use_mtp = use_mtp;
                    if (use_mtp) {
                        if (lens_arr[c] > 1) {
                            eng_.sync_mtp_slot_from_packed_prefill(s, pids.data(), lens_arr[c], packed_off);
                            ss.mtp_pos = lens_arr[c] - 1;
                        } else {
                            ss.mtp_pos = 0;
                        }
                        ss.n_sync = 1;
                        ss.sync_toks[0] = first_tok;
                    }
                    packed_off += lens_arr[c];
                    ss.processed_tokens = pids;
                    init_content_hint_after_prefill(ss, ss.processed_tokens, first_tok, sp);
                    ss.last_hidden_row = 0;
                    if (eng_.options().enable_prompt_lookup) {
                        ss.sam.feed(ss.processed_tokens);
                        ss.sam.feed_one(first_tok);
                    }
                    if (eng_.options().enable_prefix_cache && pids.size() >= 256u) {
                        if (eng_.save_prefix_snapshot_from_slot(
                                s, ss.processed_tokens, eng_.slot_last_hidden(s), use_mtp && (lens_arr[c] > 1), eng_.slot_last_taps(s))) {
                            ss.last_snapped_len = static_cast<int>(pids.size());
                        }
                    }
                    ss.active = true;

                    out[b].first_token = first_tok;
                    out[b].cached_prefix_tokens = 0;
                    out[b].prompt_tokens = lens_arr[c];
                    out[b].prefill_ms = avg_ms;
                    out[b].ok = true;
                }
            }
        } catch (const std::exception& e) {
            fail_unfinished(e.what()[0] ? std::string(e.what()) : std::string("prefill failed (backend exception)"));
        } catch (...) {
            fail_unfinished("prefill failed (unknown backend exception)");
        }
        return out;
    }

    chonk::PrefillResult prefill_slot(int32_t slot_id,
                                      const std::vector<int32_t>& prompt_ids,
                                      const chonk::SamplingParams& sampling,
                                      const std::vector<chonk::ImageAttachment>& images) override {
        chonk::PrefillResult res;
        auto t0 = std::chrono::steady_clock::now();
        try {
            if (slot_id < 0 || slot_id >= max_batch_) {
                res.ok = false; res.error = "Invalid slot_id"; return res;
            }
            auto& ss = slots_[slot_id];
            ss.reset_fields();
            ss.rng.seed(sampling.seed >= 0
                            ? static_cast<uint64_t>(sampling.seed)
                            : (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                               (slot_id * 0x517cc1b727220a95ULL)));

            // `key_ids` is what the prefix cache compares: `eff_ids` with [IMG] tokens replaced by content ids.
            // Without images it stays empty and `eff_ids` itself is the key.
            std::vector<int32_t> eff_ids;
            std::vector<int32_t> key_ids;
            std::vector<PromptImage> prompt_imgs;
            if (images.empty()) {
                eff_ids = prompt_ids;
            } else {
                if (!vision_ || !vision_->is_loaded()) {
                    res.ok = false; res.error = "Vision encoder not loaded (remove --no-vision)"; return res;
                }
                if (!expand_images(prompt_ids, images, eff_ids, key_ids, prompt_imgs, res.error, res.client_error)) {
                    res.ok = false; return res;
                }
            }
            const auto cache_key = [&](int len) {
                const auto& k = key_ids.empty() ? eff_ids : key_ids;
                return std::vector<int32_t>(k.begin(), k.begin() + len);
            };

            const int T_full = static_cast<int>(eff_ids.size());
            if (T_full <= 0 || T_full >= eng_.options().max_seq_len) {
                res.ok = false; res.error = "Prompt length out of bounds"; return res;
            }

            const bool use_peagle3 = (eng_.peagle3_loaded() && slot_id < 4 && sampling.max_tokens > 1 && load_hint_ <= 1);
            const bool use_mtp = (!use_peagle3 && mtp_depth_ >= 3 && eng_.options().load_mtp &&
                                  sampling.max_tokens > 1 && load_hint_ <= max_mtp_batch_size() &&
                                  slot_id < chonk::NemoChonkEngine::kMaxMtpBatchSlots);

            int initial_cached_prefix = 0;
            int shared_prefix = 0;
            bool mtp_cache_valid = false;
            if (eng_.options().enable_prefix_cache) {
                const auto& key = key_ids.empty() ? eff_ids : key_ids;
                shared_prefix = eng_.longest_shared_prefix(key);
                initial_cached_prefix = eng_.try_restore_prefix_snapshot_for_slot(slot_id, key, &mtp_cache_valid);
            }
            if (initial_cached_prefix == 0) {
                eng_.reset_slot(slot_id);
            }
            int kv_start = initial_cached_prefix;
            // Prefill [kv_start, end) with the embeddings of exactly the [IMG] tokens in that range.
            const auto prefill_to = [&](int end, bool compute_logits, bool skip_tail, bool need_full_hidden = true) {
                DeviceEmbeds embeds;
                std::vector<int32_t> img_positions;
                if (!collect_image_embeds(prompt_imgs, images, kv_start, end, embeds, img_positions, res.error, res.client_error)) return false;
                eng_.prefill_slot(
                    slot_id,
                    eff_ids.data() + kv_start,
                    end - kv_start,
                    embeds.ptr,
                    img_positions.empty() ? nullptr : img_positions.data(),
                    static_cast<int>(img_positions.size()),
                    compute_logits,
                    kv_start,
                    skip_tail,
                    /*save_final_snap=*/false,
                    need_full_hidden);
                return true;
            };
            // Prefill up to `end`, keep the MTP drafter KV in step, and leave a snapshot there.
            // The drafter needs every hidden row, so go in bounded pieces: the hidden buffer is sized to
            // what one call prefills and is never freed, so a long segment in one call pins GiBs of memory.
            const auto prefill_and_snapshot = [&](int end) {
                constexpr int kSnapshotPieceTokens = 32768;
                while (kv_start < end) {
                    const int piece_end = std::min(end, kv_start + kSnapshotPieceTokens);
                    if (use_mtp && kv_start > 0 && mtp_cache_valid) {
                        eng_.forward_mtp_slot(
                            slot_id, eff_ids.data() + kv_start, eng_.slot_last_hidden(slot_id),
                            1, kv_start - 1, false, eng_.slot_last_taps(slot_id));
                    }
                    if (!prefill_to(piece_end, /*compute_logits=*/false, /*skip_tail=*/false)) return false;
                    mtp_cache_valid = use_mtp && (kv_start == 0 || mtp_cache_valid);
                    if (mtp_cache_valid && piece_end - kv_start > 1) {
                        eng_.forward_mtp_slot(slot_id, eff_ids.data() + kv_start + 1, eng_.d_final_hidden(),
                                              piece_end - kv_start - 1, kv_start, false);
                    }
                    kv_start = piece_end;
                }
                eng_.save_prefix_snapshot_from_slot(
                    slot_id, cache_key(end), eng_.slot_last_hidden(slot_id),
                    mtp_cache_valid, eng_.slot_last_taps(slot_id));
                return true;
            };

            // On cold Turn 1, detect static system-prompt / tools / model-settings header boundary and snapshot it
            // BEFORE prefilling the unique user suffix so concurrent subagents sharing the same header hit zero-copy!
            int len_sys = 0;
            if (initial_cached_prefix == 0 && eng_.options().enable_prefix_cache && T_full >= 512) {
                const auto& sp_ids = tok_.special();
                for (int i = T_full - 33; i >= 255; --i) {
                    const int32_t tid = eff_ids[static_cast<size_t>(i)];
                    if (tid == sp_ids.model_settings_end ||
                        tid == sp_ids.available_tools_end ||
                        tid == sp_ids.system_prompt_end) {
                        len_sys = i + 1;
                        break;
                    }
                }
            }
            // Snapshot where this prompt diverges from a cached one: a third prompt will likely share that part too.
            int fork = chonk::plan_fork_cut(initial_cached_prefix, T_full, shared_prefix);
            // Page alignment can land just inside a fully shared image: move to its end, or every hit re-encodes it.
            for (const auto& pi : prompt_imgs) {
                if (pi.positions.empty()) continue;
                const int img_stop = pi.positions.back() + 1;
                if (fork > pi.positions.front() && fork < img_stop && img_stop <= shared_prefix) fork = img_stop;
            }
            const bool fork_first = fork > 0 && fork < len_sys;
            const bool fork_after = fork > 0 && chonk::plan_fork_cut(len_sys, T_full, shared_prefix) > 0;
            if ((fork_first && !prefill_and_snapshot(fork)) ||
                (len_sys > 0 && !prefill_and_snapshot(len_sys)) ||
                (fork_after && !prefill_and_snapshot(fork))) {
                res.ok = false; return res;
            }

            // With thinking disabled the prompt ends with a prefilled [THINK][/THINK] pair, which
            // the next turn does not repeat (#88). Snapshot before the pair, then prefill it.
            // Preserve the bounded 512-row MTP fast path for spans > 2048 so C4 / 8K-16K TTFT is unaffected.
            const int think_tail = eng_.options().enable_prefix_cache && T_full >= 66
                ? prefill_think_tail_len(tok_, eff_ids) : 0;
            const bool skip_tail_l43 = (sampling.max_tokens <= 1 || load_hint_ > max_mtp_batch_size());
            bool snapped_before_think_tail = false;
            int pre_seeded_mtp_pos = 0;
            if (think_tail > 0 && T_full - think_tail > kv_start && T_full - think_tail >= 64) {
                const int main_end = T_full - think_tail;
                const int main_rem = main_end - kv_start;
                if (use_mtp && main_rem <= 2048 && (kv_start == 0 || mtp_cache_valid)) {
                    if (!prefill_and_snapshot(main_end)) {
                        res.ok = false; return res;
                    }
                    if (use_peagle3) {
                        const int sync_n = std::min(std::min(256, kv_start), eng_.last_prefill_hidden_rows());
                        if (sync_n > 0) {
                            eng_.peagle3_sync_slot(slot_id, sync_n, kv_start - sync_n,
                                                   eng_.peagle3_is_ar() ? (eff_ids.data() + kv_start - sync_n) : nullptr,
                                                   /*from_verify_pool=*/false);
                        }
                    }
                } else {
                    if (!prefill_to(main_end, /*compute_logits=*/false, skip_tail_l43, /*need_full_hidden=*/false)) {
                        res.ok = false; return res;
                    }
                    const int main_rows = std::min(main_rem, eng_.last_prefill_hidden_rows());
                    if (use_peagle3 && main_rows > 0) {
                        const int sync_n = std::min(main_rows, 256);
                        eng_.peagle3_sync_slot(slot_id, sync_n, main_end - sync_n,
                                               eng_.peagle3_is_ar() ? (eff_ids.data() + main_end - sync_n) : nullptr,
                                               /*from_verify_pool=*/false);
                    }
                    if (use_mtp && main_rows > 1) {
                        const int seed_rows = std::min(main_rows, 512);
                        const int row_off = main_rows - seed_rows;
                        eng_.forward_mtp_slot(
                            slot_id, eff_ids.data() + (main_end - seed_rows) + 1,
                            eng_.d_final_hidden() + static_cast<size_t>(row_off) * eng_.config().dim,
                            seed_rows - 1, 0, false,
                            eng_.has_eagle3_3tap() ? (eng_.d_eagle3_taps() + static_cast<size_t>(row_off) * 3 * eng_.config().dim) : nullptr);
                        pre_seeded_mtp_pos = seed_rows - 1;
                        eng_.forward_mtp_slot(
                            slot_id, eff_ids.data() + main_end, eng_.slot_last_hidden(slot_id),
                            1, pre_seeded_mtp_pos, false, eng_.slot_last_taps(slot_id));
                        pre_seeded_mtp_pos += 1;
                    }
                    mtp_cache_valid = false;
                    eng_.save_prefix_snapshot_from_slot(
                        slot_id, cache_key(main_end), eng_.slot_last_hidden(slot_id),
                        /*mtp_valid=*/false, eng_.slot_last_taps(slot_id));
                    kv_start = main_end;
                }
                snapped_before_think_tail = true;
            }

            const int T_rem = T_full - kv_start;
            const bool keep_full_hidden = (use_mtp && T_rem <= 2048);
            if (T_rem == 0) {
                // V9 <5 ms Warm Exact Repeat: snapshot already restored KV pages, FP8 GDP state & ps.last_hidden!
                eng_.compute_logits_from_slot_last_hidden(slot_id, T_full);
            } else {
                // Close the exact MTP bridge pair (eff_ids[kv_start], h[kv_start - 1]) at mtp_pos = kv_start - 1
                // BEFORE eng_.prefill_slot() overwrites slot_last_hidden(slot_id)!
                if (use_mtp && kv_start > 0 && mtp_cache_valid && keep_full_hidden) {
                    eng_.forward_mtp_slot(
                        slot_id, eff_ids.data() + kv_start, eng_.slot_last_hidden(slot_id),
                        1, kv_start - 1, false, eng_.slot_last_taps(slot_id));
                }
                if (!prefill_to(T_full, /*compute_logits=*/true, skip_tail_l43, keep_full_hidden)) {
                    res.ok = false; return res;
                }
            }

            // Sample first token from prefill logits
            if (sampling.ban_tool_calls && tok_.special().tool_calls >= 0) {
                eng_.mask_last_logits_token(tok_.special().tool_calls);
            }
            int32_t first_tok = 0;
            if (sampling.temperature <= 0.0f) {
                first_tok = eng_.argmax_last_logits();
            } else {
                int32_t cids[512];
                float cvals[512];
                eng_.extract_last_logits_top512(cids, cvals);
                std::vector<std::pair<int32_t, float>> probs;
                build_top512_probs(cids, cvals, sampling, probs);
                first_tok = sample_from_probs(probs, ss.rng);
            }

            // Track whether prompt is Band-0 eligible (no non-Latin UTF-8 or \uXXXX escapes -> fast MTP/DFlash shortlist; trunk always 262K!)
            bool prompt_ascii = prompt_allows_shortlist(tok_, eff_ids);
            ss.allow_shortlist = prompt_ascii;
            ss.dflash_pending_ingest = 0;
            ss.dflash_staged_taps = 0;
            ss.dflash_pending_batch = false;
            eng_.update_slot_draft_context(slot_id, eff_ids.data(), static_cast<int>(eff_ids.size()));
            eng_.update_slot_draft_context(slot_id, &first_tok, 1);

            ss.use_mtp = use_mtp;
            ss.processed_tokens = std::move(eff_ids);
            init_content_hint_after_prefill(ss, ss.processed_tokens, first_tok, sampling);
            ss.last_hidden_row = 0;
            ss.last_snapped_len = 0;
            ss.sam.reset();
            ss.sam.attach_global(eng_.options().enable_global_sam ? &global_sam_ : nullptr);
            if (eng_.options().enable_prompt_lookup) {
                ss.sam.feed(ss.processed_tokens);
                ss.sam.feed_one(first_tok);
            }
            ss.peagle3_ctx_len = 0;
            if (use_peagle3) {
                // Sync P-EAGLE-3 / AR-EAGLE-3 3-taps from prefill (tail window up to 256 tokens on cold start)
                const int sync_n = std::min(T_rem, 256);
                if (sync_n > 0) {
                    const int sync_pos = kv_start + (T_rem - sync_n);
                    eng_.peagle3_sync_slot(slot_id, sync_n, sync_pos,
                                           eng_.peagle3_is_ar() ? (ss.processed_tokens.data() + sync_pos) : nullptr,
                                           /*from_verify_pool=*/false);
                } else {
                    const int32_t last_p = ss.processed_tokens.back();
                    eng_.peagle3_sync_slot(slot_id, 1, T_full - 1,
                                           eng_.peagle3_is_ar() ? &last_p : nullptr,
                                           /*from_verify_pool=*/true);
                }
                ss.peagle3_ctx_len = T_full;
            }
            ss.mtp_pos = 0;
            bool mtp_synced_exact = false;
            if (use_mtp) {
                // Fast prefill MTP sync: full for short prompts (<=2K), bounded trailing 512-tok window for >2K (saves ~100-700 ms TTFT, 0.0000 KL!).
                if (pre_seeded_mtp_pos > 0) {
                    const int avail_rows = std::min(T_rem, eng_.last_prefill_hidden_rows());
                    if (avail_rows > 1) {
                        eng_.forward_mtp_slot(
                            slot_id, ss.processed_tokens.data() + kv_start + 1,
                            eng_.d_final_hidden(), avail_rows - 1, pre_seeded_mtp_pos, false,
                            eng_.has_eagle3_3tap() ? eng_.d_eagle3_taps() : nullptr);
                        ss.mtp_pos = pre_seeded_mtp_pos + (avail_rows - 1);
                    } else {
                        ss.mtp_pos = pre_seeded_mtp_pos;
                    }
                } else if (!keep_full_hidden && T_rem > 0) {
                    const int avail_rows = std::min(T_rem, eng_.last_prefill_hidden_rows());
                    const int seed_rows = std::min(avail_rows, 512);
                    if (seed_rows > 1) {
                        const int row_off = avail_rows - seed_rows;
                        const int tok_start = T_full - seed_rows;
                        eng_.forward_mtp_slot(
                            slot_id,
                            ss.processed_tokens.data() + tok_start + 1,
                            eng_.d_final_hidden() + static_cast<size_t>(row_off) * eng_.config().dim,
                            seed_rows - 1, 0, false,
                            eng_.has_eagle3_3tap() ? (eng_.d_eagle3_taps() + static_cast<size_t>(row_off) * 3 * eng_.config().dim) : nullptr);
                        ss.mtp_pos = seed_rows - 1;
                    } else {
                        ss.mtp_pos = 0;
                    }
                } else if (kv_start == 0) {
                    if (T_full > 1) {
                        eng_.forward_mtp_slot(slot_id, ss.processed_tokens.data() + 1, eng_.d_final_hidden(), T_full - 1, 0, false);
                    }
                    ss.mtp_pos = T_full - 1;
                    mtp_synced_exact = true;
                } else {
                    // Prefix cache restored up to kv_start; bridge token at kv_start - 1 was synced above when mtp_cache_valid!
                    if (mtp_cache_valid) {
                        if (T_rem > 1) {
                            eng_.forward_mtp_slot(slot_id, ss.processed_tokens.data() + kv_start + 1,
                                                  eng_.d_final_hidden(), T_rem - 1, kv_start, false);
                        }
                        ss.mtp_pos = T_full - 1;
                        mtp_synced_exact = true;
                    } else if (T_rem > 1) {
                        // Fast suffix-only MTP seeding from kv_start (safe: MTP is only a speculative drafter, 0.000 trunk KL!)
                        eng_.forward_mtp_slot(slot_id, ss.processed_tokens.data() + kv_start + 1,
                                              eng_.d_final_hidden(), T_rem - 1, 0, false);
                        ss.mtp_pos = T_rem - 1;
                    } else {
                        ss.mtp_pos = 0;
                    }
                }
                ss.n_sync = 1;
                ss.sync_toks[0] = first_tok;
            }

            ss.prompt_key = std::move(key_ids);
            // Always snapshot the full end-of-prompt state (Turn 1 AND Turn 2+ suffix prefills!) right before decode
            // so [THINK]-stripping multi-turn agent loops hit Turn N-1's full prompt snapshot on EVERY subsequent turn!
            if (eng_.options().enable_prefix_cache && T_full >= 64) {
                if (snapped_before_think_tail) {
                    // The snapshot the next turn can match was already saved before the think pair.
                    ss.last_snapped_len = T_full;
                } else if (T_full - initial_cached_prefix >= 32) {
                    if (eng_.save_prefix_snapshot_from_slot(
                            slot_id, ss.cache_key(), eng_.slot_last_hidden(slot_id),
                            use_mtp && mtp_synced_exact, eng_.slot_last_taps(slot_id))) {
                        ss.last_snapped_len = T_full;
                    }
                } else if (T_rem == 0) {
                    ss.last_snapped_len = T_full;
                }
            }

            ss.active = true;

            auto t1 = std::chrono::steady_clock::now();
            res.first_token = first_tok;
            res.cached_prefix_tokens = initial_cached_prefix;
            res.prompt_tokens = T_full;
            res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.ok = true;
        } catch (const std::exception& e) {
            res.ok = false;
            res.error = e.what()[0] ? e.what() : "prefill failed (backend exception)";
        } catch (...) {
            res.ok = false;
            res.error = "prefill failed (unknown backend exception)";
        }
        return res;
    }

    std::vector<chonk::BatchStepOutput> step_batch(const std::vector<chonk::SlotDescriptor>& active_slots) override {
        const int B = static_cast<int>(active_slots.size());
        std::vector<chonk::BatchStepOutput> results(static_cast<size_t>(B));
        if (B <= 0) return results;
        for (int b = 0; b < B; ++b) {
            if (active_slots[b].force_close_think) {
                slots_[active_slots[b].slot_id].content_hint.mark_forced_think_close();
            }
            if (active_slots[b].generated_tokens <= 1) {
                // First decode step: the token sampled by prefill has not been observed yet.
                auto& ss = slots_[active_slots[b].slot_id];
                ss.tool_guard.reset();
                commit_tool_guard(active_slots[b], ss, &active_slots[b].last_token, 1);
            }
        }

        // Batched DFlash keeps pending taps in the per-slot batch pool; when the decode batch
        // collapses to C1, migrate them into the single-slot DFlash cache (and mirror the batch
        // cache) so C1/DynMorph never interprets batch taps as single-slot T_sync taps.
        if (B == 1 && eng_.dflash_loaded()) {
            const auto& sd0 = active_slots[0];
            auto& ss0 = slots_[sd0.slot_id];
            if (ss0.dflash_pending_batch) {
                bool migrated = true;
                const int pending = ss0.dflash_pending_ingest;
                const int staged = ss0.dflash_staged_taps;
                if (pending > 0) {
                    migrated = eng_.dflash_ingest_batch_pending_to_single(
                        sd0.slot_id, pending, sd0.kv_pos - pending - staged);
                }
                if (chonk::dflash_batch_collapse_clears_pending(pending, migrated)) {
                    ss0.dflash_pending_ingest = 0;
                    ss0.dflash_staged_taps = 0;
                    ss0.dflash_pending_batch = false;
                }
            }
        }

        constexpr int kMaxB = chonk::NemoChonkEngine::kMaxBatchSlots;
        constexpr int kMaxMtpB = chonk::NemoChonkEngine::kMaxMtpBatchSlots;
        constexpr int kMaxV = chonk::NemoChonkEngine::kMaxVerifySlots;
        const int32_t eos_id = tok_.special().eos;

        // ====================================================================
        // V9 C1 Fast Path 1: K=16/24/31 Hybrid Suffix Automaton (Per-Slot + Global Hot Pattern SAM!)
        //   - Removes V8 sa_cap <= 8 limit: supports K=31 big jumps on greedy & K<=16 lossless T>0 SAM!
        //   - Lazy MTP sync: defers MTP sync across consecutive SAM jumps (0 ms stall, 0.0000 KL)!
        // ====================================================================
        if (B == 1 && eng_.options().enable_prompt_lookup) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int max_rem = effective_max_emit_tokens(sd);
            const int kv_avail = eng_.options().max_seq_len - sd.kv_pos - 1;
            const bool is_greedy = (sd.sampling.temperature <= 0.0f);
            const int slot_k_cap = std::max(0, eng_.gdp_rollback_capacity(sd.slot_id) - 1);
            const int sam_hard_cap = is_greedy ? (kMaxV - 1) : 16; // K<=31 greedy, K<=16 lossless T>0 SAM!
            const int max_k = std::min({sam_hard_cap, slot_k_cap, max_rem - 1, kv_avail});
            // V11 + PR #28: Dynamic DFlash2 SAM preemption (B>=16 -> 16/16, B>=12 -> 12/12, B==8 -> 8/8) + zero-overhead tap staging!
            static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
            static const bool df_hybrid_env = env_bool("SPARK_HYBRID_DFLASH", true);
            const bool dflash_active = eng_.dflash_loaded() &&
                                       eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
            static const bool v13_hybrid_stoch_sam = env_bool("SPARK_V13_HYBRID_STOCH", true);
            const bool stoch_tree5_ok_sam = (sd.sampling.temperature > 0.0f && v13_hybrid_stoch_sam &&
                                             eng_.options().use_gpu_leviathan && sd.think_end_logit_bias <= 0.0f &&
                                             !sd.ban_tool_calls && !eng_.options().bushy_tree5 &&
                                             (eng_.options().spec_tree_nodes >= 5 || eng_.options().mtp_morph || default_stoch_tree5_));
            const bool hybrid_dflash_sam = (df_hybrid_env && ss.use_mtp && eng_.options().load_mtp &&
                                            mtp_depth_ >= 3 && eng_.options().v10_dyn_morph &&
                                            (sd.sampling.temperature <= 0.0f || stoch_tree5_ok_sam) &&
                                            eng_.options().spec_tree_nodes == 0 && !eng_.options().mtp_while &&
                                            eng_.options().max_mtp_depth < 2);
            const bool df_pref = dflash_active && (!hybrid_dflash_sam || ss.prefer_dflash);
            const bool eagle_active = (ss.use_mtp && eng_.options().load_mtp && mtp_depth_ >= 3);
            static const int sam_eagle_min_match = std::max(2, env_int("SPARK_SAM_MIN_MATCH", 8));
            static const int sam_eagle_min_draft = std::max(2, env_int("SPARK_SAM_MIN_DRAFT", 6));
            static const int sam_global_min_match = std::max(2, env_int("SPARK_SAM_GLOBAL_MIN_MATCH", 8));
            static const int env_df_sam_min_match = []() {
                const int v = env_int("SPARK_DFLASH_SAM_MIN_MATCH", 0);
                return (v > 0) ? std::max(2, v) : 0;
            }();
            static const int env_df_sam_min_draft = []() {
                const int v = env_int("SPARK_DFLASH_SAM_MIN_DRAFT", 0);
                return (v > 0) ? std::max(2, v) : 0;
            }();
            int df_sam_min_match = 8;
            int df_sam_min_draft = 8;
            chonk::dflash_sam_thresholds(ss.dflash_cur_block, v11_df_router,
                                         env_df_sam_min_match, env_df_sam_min_draft,
                                         df_sam_min_match, df_sam_min_draft);
            const int min_match = df_pref ? df_sam_min_match : (is_greedy ? (eagle_active ? sam_eagle_min_match : 4) : 12);
            const int global_min_match = df_pref ? df_sam_min_match : (is_greedy ? (eagle_active ? sam_global_min_match : 4) : 12);
            const int min_draft_len = df_pref ? df_sam_min_draft : (eagle_active ? sam_eagle_min_draft : 3);
            if (sd.slot_id < kMaxMtpB && !sd.force_close_think && !ss.tool_guard.active() && sd.think_end_logit_bias <= 0.0f && max_k >= min_draft_len && ss.sam.slot_sam().size() >= 6) {
                const int32_t sam_ban_tok = (sd.ban_tool_calls && tok_.special().tool_calls >= 0)
                                                ? tok_.special().tool_calls : -1;
                // V12.1 Wave 1: Per-Request Multi-Branch SamTree (`propose_tree`, strictly `slot_sam_` only — `--no-global-sam` compliant!)
                if (eng_.options().sam_tree_v12 && eng_.options().use_gdp_v8 && is_greedy) {
                    chonk::SamTreeProposal tp;
                    const int n_tree = ss.sam.propose_tree(std::min(15, max_k), min_match, tp);
                    if (n_tree >= min_draft_len && tp.num_branches > 1 && tp.match_len >= min_match) {
                        if (ss.dflash_pending_ingest > 0 &&
                            eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps)) {
                            if (ss.dflash_staged_taps + ss.dflash_pending_ingest >= 512) {
                                eng_.dflash_flush_staged_taps(
                                    sd.slot_id, ss.dflash_staged_taps,
                                    sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
                                ss.dflash_staged_taps = 0;
                            }
                            eng_.dflash_stage_last_taps(sd.slot_id, ss.dflash_pending_ingest, ss.dflash_staged_taps);
                            ss.dflash_staged_taps += ss.dflash_pending_ingest;
                            ss.dflash_pending_ingest = 0;
                        }

                        const int M_ver = n_tree + 1;
                        int32_t verify_toks[16] = {};
                        int32_t target_toks[16] = {};
                        int8_t  par[16]         = {};
                        uint16_t anc_masks[16]  = {};
                        verify_toks[0] = sd.last_token;
                        par[0]         = -1;
                        anc_masks[0]   = 1u;
                        for (int j = 0; j < n_tree; ++j) {
                            verify_toks[j + 1] = tp.tokens[j];
                            const int p = (tp.parent[j] < 0) ? 0 : (tp.parent[j] + 1);
                            par[j + 1] = static_cast<int8_t>(p);
                            anc_masks[j + 1] = static_cast<uint16_t>((1u << (j + 1)) | anc_masks[p]);
                        }
                        const uint64_t pp = tp.pack_for_treewy_with_root();
                        eng_.step_trunk_verify_tree16_c1(
                            sd.slot_id, verify_toks, M_ver, sd.kv_pos,
                            pp, anc_masks, tp.num_branches, ss.allow_shortlist, target_toks, sam_ban_tok);

                        int win_path[16] = {};
                        int plen = 0;
                        int cur = 0;
                        win_path[plen++] = 0;
                        int n_acc = 0;
                        int32_t emitted[16] = {};
                        for (;;) {
                            const int32_t pred = target_toks[cur];
                            int next_child = -1;
                            for (int u = cur + 1; u < M_ver; ++u) {
                                if (par[u] == cur && verify_toks[u] == pred) {
                                    next_child = u;
                                    break;
                                }
                            }
                            if (next_child >= 0) {
                                emitted[n_acc++] = pred;
                                cur = next_child;
                                win_path[plen++] = cur;
                            } else {
                                emitted[n_acc] = pred;
                                break;
                            }
                        }

                        int n_emit = std::min(n_acc + 1, max_rem);
                        for (int j = 0; j < n_emit; ++j) {
                            if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                        }
                        n_emit = chonk::truncate_spec_emit_for_think_budget(
                            emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                        n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                        ss.observe_content_hint(tok_, emitted, n_emit);
                        const bool think_closed_st = handle_think_end_transition(ss);

                        bool path_is_identity = true;
                        uint64_t packed_path = 0ULL;
                        for (int j = 0; j < n_emit; ++j) {
                            if (win_path[j] != j) path_is_identity = false;
                            packed_path |= (static_cast<uint64_t>(win_path[j]) & 0xFULL) << (j * 4);
                        }
                        if (path_is_identity) packed_path = 0ULL;
                        eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, packed_path, win_path[n_emit - 1], M_ver);
                        if (!path_is_identity) {
                            eng_.compact_tree_path_slot(
                                sd.slot_id, sd.kv_pos, n_emit, packed_path,
                                /*compact_dflash_taps=*/eng_.dflash_loaded() && sd.slot_id < 4);
                        }
                        if (eng_.dflash_loaded() && eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_staged_taps)) {
                            eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps);
                            ss.dflash_staged_taps += n_emit;
                            ss.dflash_pending_ingest = 0;
                            ss.dflash_pending_batch = false;
                            if (think_closed_st || ss.dflash_staged_taps >= 512) {
                                eng_.dflash_flush_staged_taps(
                                    sd.slot_id, ss.dflash_staged_taps, sd.kv_pos + n_emit - ss.dflash_staged_taps);
                                ss.dflash_staged_taps = 0;
                            }
                        }
                        if (eng_.peagle3_loaded() && sd.slot_id < 4 && ss.peagle3_ctx_len > 0) {
                            int32_t path_toks[16] = {};
                            for (int j = 0; j < n_emit; ++j) path_toks[j] = verify_toks[win_path[j]];
                            eng_.peagle3_sync_slot(sd.slot_id, n_emit, ss.peagle3_ctx_len,
                                                   eng_.peagle3_is_ar() ? path_toks : nullptr, true);
                            ss.peagle3_ctx_len += n_emit;
                        }
                        for (int j = 0; j < n_emit; ++j) {
                            ss.processed_tokens.push_back(verify_toks[win_path[j]]);
                            ss.sync_toks[j] = emitted[j];
                            ss.sam.feed_one(emitted[j]);
                        }
                        ss.n_sync = n_emit;
                        ss.last_hidden_row = n_emit - 1;

                        chonk::BatchStepOutput bo;
                        bo.slot_id = sd.slot_id;
                        bo.token_id = emitted[0];
                        bo.mtp_proposed = n_tree;
                        bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                        bo.num_extra_tokens = n_emit - 1;
                        for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                        results[0] = bo;
                        return results;
                    }
                }

                const chonk::SamDraft sdraft = ss.sam.propose_split(max_k, min_match, global_min_match);
                const int chosen_min_match = sdraft.from_global ? global_min_match : min_match;
                if (sdraft.match_len >= chosen_min_match && sdraft.len >= min_draft_len) {
                    // Always Zero-Overhead Tap Staging (0.004 ms D2D copy vs +0.52 ms sync ingest!)
                    if (ss.dflash_pending_ingest > 0 &&
                        eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps)) {
                        if (ss.dflash_staged_taps + ss.dflash_pending_ingest >= 512) {
                            eng_.dflash_flush_staged_taps(
                                sd.slot_id, ss.dflash_staged_taps,
                                sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
                            ss.dflash_staged_taps = 0;
                        }
                        eng_.dflash_stage_last_taps(sd.slot_id, ss.dflash_pending_ingest, ss.dflash_staged_taps);
                        ss.dflash_staged_taps += ss.dflash_pending_ingest;
                        ss.dflash_pending_ingest = 0;
                    }
                    const int K = std::min(sdraft.len, max_k);
                    int32_t verify_toks[kMaxV] = {};
                    int32_t target_toks[kMaxV] = {};
                    int32_t emitted[kMaxV] = {};
                    verify_toks[0] = sd.last_token;
                    for (int k = 0; k < K; ++k) verify_toks[k + 1] = sdraft.tokens[k];

                    int n_acc = 0;
                    if (is_greedy) {
                        eng_.step_trunk_verify_c1(sd.slot_id, verify_toks, K + 1, sd.kv_pos,
                                                  ss.allow_shortlist, target_toks, nullptr, nullptr, sam_ban_tok);
                        while (n_acc < K && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                        for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                        emitted[n_acc] = target_toks[n_acc];
                    } else {
                        // V9 Lossless T > 0 Deterministic-Draft SAM Rejection Sampling (0.0000 KL!)
                        std::vector<int32_t> t_ids(static_cast<size_t>(K + 1) * 512);
                        std::vector<float>   t_vals(static_cast<size_t>(K + 1) * 512);
                        eng_.step_trunk_verify_c1(sd.slot_id, verify_toks, K + 1, sd.kv_pos,
                                                  ss.allow_shortlist, target_toks, t_ids.data(), t_vals.data(), sam_ban_tok);
                        std::vector<std::pair<int32_t, float>> probs;
                        probs.reserve(512);
                        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                        for (int j = 0; j < K; ++j) {
                            build_top512_probs(t_ids.data() + static_cast<size_t>(j) * 512,
                                               t_vals.data() + static_cast<size_t>(j) * 512, sd.sampling, probs);
                            const int32_t dtok = verify_toks[j + 1];
                            float pt = 0.0f;
                            for (const auto& kv : probs) { if (kv.first == dtok) { pt = kv.second; break; } }
                            if (udist(ss.rng) < pt) {
                                emitted[j] = dtok;
                                n_acc = j + 1;
                            } else {
                                std::vector<std::pair<int32_t, float>> res_p;
                                float rsum = 0.0f;
                                for (const auto& kv : probs) {
                                    if (kv.first != dtok && kv.second > 0.0f) { res_p.push_back(kv); rsum += kv.second; }
                                }
                                if (rsum > 1e-12f) {
                                    for (auto& kv : res_p) kv.second /= rsum;
                                    emitted[j] = sample_from_probs(res_p, ss.rng);
                                } else {
                                    emitted[j] = sample_from_probs(probs, ss.rng);
                                }
                                break;
                            }
                        }
                        if (n_acc == K) {
                            build_top512_probs(t_ids.data() + static_cast<size_t>(K) * 512,
                                               t_vals.data() + static_cast<size_t>(K) * 512, sd.sampling, probs);
                            emitted[K] = sample_from_probs(probs, ss.rng);
                        }
                    }

                    int n_emit = std::min(n_acc + 1, max_rem);
                    for (int j = 0; j < n_emit; ++j) {
                        if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                    }
                    n_emit = chonk::truncate_spec_emit_for_think_budget(
                        emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                    n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                    ss.observe_content_hint(tok_, emitted, n_emit);
                    const bool think_closed_sam = handle_think_end_transition(ss);
                    eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, K + 1);
                    if (eng_.dflash_loaded() && eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_staged_taps)) {
                        eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps);
                        ss.dflash_staged_taps += n_emit;
                        ss.dflash_pending_ingest = 0;
                        ss.dflash_pending_batch = false;
                        if (think_closed_sam || ss.dflash_staged_taps >= 512) {
                            eng_.dflash_flush_staged_taps(
                                sd.slot_id, ss.dflash_staged_taps, sd.kv_pos + n_emit - ss.dflash_staged_taps);
                            ss.dflash_staged_taps = 0;
                        }
                    }
                    if (eng_.peagle3_loaded() && sd.slot_id < 4 && ss.peagle3_ctx_len > 0) {
                        eng_.peagle3_sync_slot(sd.slot_id, n_emit, ss.peagle3_ctx_len,
                                               eng_.peagle3_is_ar() ? verify_toks : nullptr, true);
                        ss.peagle3_ctx_len += n_emit;
                    }
                    for (int j = 0; j < n_emit; ++j) {
                        ss.processed_tokens.push_back(verify_toks[j]);
                        ss.sync_toks[j] = emitted[j];
                        ss.sam.feed_one(emitted[j]);
                        // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                    }
                    // Lazy MTP sync: leave latest n_emit tokens in ss.sync_toks[] (matches d_slot_verify_hidden_[0..n_emit-1]!)
                    ss.n_sync = n_emit;
                    ss.last_hidden_row = n_emit - 1;

                    chonk::BatchStepOutput bo;
                    bo.slot_id = sd.slot_id;
                    bo.token_id = emitted[0];
                    bo.mtp_proposed = K;
                    bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                    bo.num_extra_tokens = n_emit - 1;
                    for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                    results[0] = bo;
                    return results;
                }
            }
        }

        // ====================================================================
        // V10 Pillar 1 Fast Path 1A-V10: 2L Pretrained-DFlash-MTP + 9.85 MiB L2 DSpark!
        // ====================================================================
        if (B == 1 && eng_.dflash_v10_loaded()) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int max_rem = effective_max_emit_tokens(sd);
            const int kv_avail = eng_.options().max_seq_len - sd.kv_pos - 1;
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature <= 0.0f &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                max_rem >= 2 && kv_avail >= 4) {
                int m_ver = 0;
                int32_t verify_toks[kMaxV] = {};
                int32_t target_toks[kMaxV] = {};
                eng_.step_dflash_v10_c1(
                    sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                    sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                    &m_ver, verify_toks, target_toks);

                const int k_drafted = std::max(0, m_ver - 1);
                int n_acc = 0;
                while (n_acc < k_drafted && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                int32_t emitted[kMaxV] = {};
                for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                emitted[n_acc] = target_toks[n_acc];

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, m_ver);
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(verify_toks[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = k_drafted;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V9 Wave A4 Fast Path 1A: 100% L2-Pinned P-EAGLE-3 / AR-EAGLE-3 Drafter!
        // ====================================================================
        if (B == 1 && eng_.peagle3_loaded()) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int max_rem = effective_max_emit_tokens(sd);
            const int kv_avail = eng_.options().max_seq_len - sd.kv_pos - 1;
            if (sd.slot_id < 4 && ss.peagle3_ctx_len > 0 && !sd.force_close_think && !ss.tool_guard.active() &&
                sd.sampling.temperature <= 0.0f && sd.think_end_logit_bias <= 0.0f &&
                max_rem >= 2 && kv_avail >= 2) {
                int k_drafted = 0;
                int32_t verify_toks[kMaxV] = {};
                int32_t target_toks[kMaxV] = {};
                eng_.step_peagle3_c1(
                    sd.slot_id, sd.last_token, sd.kv_pos, ss.peagle3_ctx_len,
                    ss.allow_shortlist, &k_drafted, verify_toks, target_toks);

                int n_acc = 0;
                while (n_acc < k_drafted && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                int32_t emitted[kMaxV] = {};
                for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                emitted[n_acc] = target_toks[n_acc];

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, k_drafted + 1);
                eng_.peagle3_sync_slot(sd.slot_id, n_emit, ss.peagle3_ctx_len,
                                       eng_.peagle3_is_ar() ? verify_toks : nullptr, true);
                ss.peagle3_ctx_len += n_emit;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(verify_toks[j]);
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = k_drafted;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V5/V10.6 C1 Fast Path 1B: 1-Graph Zero-Sync DFlash 2 Parallel Block-Diffusion (100% Lossless!)
        //   Supports BOTH greedy (T=0) AND stochastic (T>0) in ONE captured CUDA Graph!
        //   V10.6 Unified Dual-Drafter Router: starts greedy C=1 in EAGLE-3 DynMorph (faster on prose/code!)
        //   and seamlessly promotes to DFlash2 B=16 on structured/high-acceptance bursts (and demotes back)!
        // ====================================================================
        if (B == 1 && eng_.dflash_loaded()) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int max_rem = effective_max_emit_tokens(sd);
            const int kv_avail = eng_.options().max_seq_len - sd.kv_pos - 1;
            const int df_B_cfg = eng_.dflash_block_size();
            static const bool df_fixed_block = env_bool("SPARK_DFLASH_FIXED_BLOCK", false);
            static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
            static const bool df_hybrid_env = env_bool("SPARK_HYBRID_DFLASH", true);
            static const bool df_tree_v11 = env_bool("SPARK_V11_TREE_DFLASH", false);
            static const bool df_tree_eagle_alt = env_bool("SPARK_V11_TREE_DFLASH_EAGLE_ALT", false);
            static const bool df_multistem_v12 = env_bool("SPARK_V12_MULTISTEM_TREE", false);
            static const bool df_multistem_eagle_alt = env_bool("SPARK_V12_MULTISTEM_EAGLE_ALT", true);
            static const float df_tree_margin = env_float("SPARK_V11_TREE_DFLASH_MARGIN", 1.5f);
            static const float df_tree_prob = env_float("SPARK_V11_TREE_DFLASH_PROB", 0.55f);
            static const int df_tree_max_forks = std::max(1, std::min(4, env_int("SPARK_V11_TREE_DFLASH_MAX_FORKS", 3)));
            static const float df_tree_struct_bypass_ema = env_float("SPARK_V11_TREE_STRUCT_BYPASS_EMA", 6.0f);
            static const bool v13_hybrid_stoch = env_bool("SPARK_V13_HYBRID_STOCH", true);
            const bool stoch_tree5_ok = (sd.sampling.temperature > 0.0f && v13_hybrid_stoch &&
                                         eng_.options().use_gpu_leviathan && sd.think_end_logit_bias <= 0.0f &&
                                         !sd.ban_tool_calls && !eng_.options().bushy_tree5 &&
                                         (eng_.options().spec_tree_nodes >= 5 || eng_.options().mtp_morph || default_stoch_tree5_));
            const bool hybrid_dflash = (df_hybrid_env && ss.use_mtp && eng_.options().load_mtp &&
                                        mtp_depth_ >= 3 && eng_.options().v10_dyn_morph &&
                                        (sd.sampling.temperature <= 0.0f || stoch_tree5_ok) &&
                                        eng_.options().spec_tree_nodes == 0 && !eng_.options().mtp_while &&
                                        eng_.options().max_mtp_depth < 2);
            const bool v12_evict = ss.hybrid_ctrl.evict_prose_enabled;
            // Only activate Multi-Stem Tree Verify when explicitly opted in via SPARK_V12_MULTISTEM_TREE=1:
            // never silently hijack Linear EVICT + Measured-Rate Bandit just because dspark.* weights are present!
            const bool v12_multistem = df_multistem_v12;
            const bool lean_buckets = v12_evict && !v12_multistem;
            const int df_target_B = (!df_fixed_block && df_B_cfg >= (lean_buckets ? 4 : ((v11_df_router || v12_multistem) ? 8 : 12))) ? ss.dflash_cur_block : df_B_cfg;
            const int df_B = (v11_df_router || df_fixed_block || v12_evict || v12_multistem)
                ? chonk::quantize_dflash_block(df_target_B, df_B_cfg, max_rem, kv_avail, df_fixed_block, lean_buckets)
                : std::min({df_target_B, df_B_cfg, max_rem, kv_avail + 1});
            const bool allow_df_now = (!hybrid_dflash || ss.prefer_dflash ||
                                       (v12_multistem && ss.dflash_cooldown == 0));
            // Thinking-ON Bug #1 Fix: NEVER lock out DFlash2 when sd.think_end_logit_bias > 0.0f!
            // Bias & ban_tok are folded unconditionally into the trunk LM head with 0 graph recapture.
            if (allow_df_now && !sd.force_close_think && !ss.tool_guard.active() &&
                df_B >= 2 && eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps)) {
                if (ss.dflash_staged_taps > 0) {
                    eng_.dflash_flush_staged_taps(
                        sd.slot_id, ss.dflash_staged_taps,
                        sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
                    ss.dflash_staged_taps = 0;
                }
                const int K = df_B - 1;
                const int32_t df_bias_tok = (sd.think_end_logit_bias > 0.0f) ? sd.think_end_token_id : -1;
                const float   df_bias_val = sd.think_end_logit_bias;
                const int32_t df_ban_tok  = (sd.ban_tool_calls && tok_.special().tool_calls >= 0)
                                                ? tok_.special().tool_calls : -1;
                static const bool v13_gpu_verify = env_bool("SPARK_V13_GPU_VERIFY", true);
                int32_t verify_toks[kMaxV] = {};
                int32_t target_toks[kMaxV] = {};
                int32_t emitted[kMaxV] = {};
                chonk::DFlashConfOut df_conf{};
                int     win_path[16] = {};
                for (int j = 0; j < 16; ++j) win_path[j] = j;
                int n_acc = 0;
                int pa_safe_max_acc = K;
                const bool use_tree_now =
                    (v12_multistem && df_B >= 4) ||
                    (df_tree_v11 && df_B >= 4 &&
                     ss.dflash_probe_rounds == 0 && !ss.dflash_json_burst &&
                     !(df_B >= 16 && df_tree_struct_bypass_ema > 0.0f && ss.dflash_ema_acc >= df_tree_struct_bypass_ema));
                bool used_eagle_alt_now = false;
                const auto df_t0 = std::chrono::steady_clock::now();

                if (use_tree_now) {
                    int8_t node_parents[16] = {};
                    const int eff_forks = (df_B <= 8) ? std::min(df_tree_max_forks, 1) : df_tree_max_forks;
                    const bool want_eagle_alt = v12_multistem ? df_multistem_eagle_alt : df_tree_eagle_alt;
                    used_eagle_alt_now = want_eagle_alt && ss.use_mtp && eng_.options().load_mtp &&
                                         ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                                         (ss.mtp_pos == sd.kv_pos - ss.n_sync) &&
                                         (ss.mtp_pos + ss.n_sync < eng_.options().max_seq_len);

                    if (sd.sampling.temperature <= 0.0f) {
                        eng_.step_dflash_tree_fused_c1(
                            sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B, 0.0f, 0ULL,
                            ss.allow_shortlist, df_tree_margin, df_tree_prob, eff_forks,
                            used_eagle_alt_now, used_eagle_alt_now ? ss.sync_toks : nullptr,
                            used_eagle_alt_now ? ss.n_sync : 0, used_eagle_alt_now ? ss.mtp_pos : 0,
                            verify_toks, target_toks, node_parents, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, &df_conf,
                            df_bias_tok, df_bias_val, df_ban_tok, nullptr, nullptr, &pa_safe_max_acc);
                        // Exact topological multi-stem greedy walk (handles arbitrary M<=16 parent trees, 0.0000 KL!)
                        int cur = 0;
                        int plen = 1;
                        win_path[0] = 0;
                        while (true) {
                            const int32_t tgt = target_toks[cur];
                            int matched_child = -1;
                            if (n_acc < pa_safe_max_acc) {
                                for (int c = cur + 1; c < df_B; ++c) {
                                    if (static_cast<int>(node_parents[c]) == cur && verify_toks[c] == tgt) {
                                        matched_child = c;
                                        break;
                                    }
                                }
                            }
                            if (matched_child >= 0 && plen < 16) {
                                emitted[n_acc++] = tgt;
                                cur = matched_child;
                                win_path[plen++] = cur;
                            } else {
                                emitted[n_acc] = tgt;
                                break;
                            }
                        }
                    } else if (v13_gpu_verify) {
                        // V13 GPU Exact Point-Mass Traversal Verification (0 D2H [B*512] copies, 0.0000 KL!)
                        const uint64_t rseed = ss.rng();
                        chonk::DFlashVerifySampleCfg vcfg{};
                        vcfg.rng_seed    = ss.rng();
                        vcfg.temperature = sd.sampling.temperature;
                        vcfg.min_p       = sd.sampling.min_p;
                        vcfg.top_p       = sd.sampling.top_p;
                        vcfg.top_k       = sd.sampling.top_k;
                        chonk::DFlashVerifyResultOut vres{};
                        eng_.step_dflash_tree_fused_c1(
                            sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B,
                            sd.sampling.temperature, rseed, ss.allow_shortlist,
                            df_tree_margin, df_tree_prob, eff_forks,
                            used_eagle_alt_now, used_eagle_alt_now ? ss.sync_toks : nullptr,
                            used_eagle_alt_now ? ss.n_sync : 0, used_eagle_alt_now ? ss.mtp_pos : 0,
                            verify_toks, target_toks, node_parents, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, &df_conf,
                            df_bias_tok, df_bias_val, df_ban_tok, &vcfg, &vres, &pa_safe_max_acc);
                        n_acc = std::max(0, std::min(K, vres.n_accepted));
                        for (int j = 0; j <= n_acc; ++j) {
                            win_path[j] = (vres.accepted_path[j] >= 0 && vres.accepted_path[j] < df_B)
                                              ? vres.accepted_path[j] : 0;
                            emitted[j]  = vres.emitted_tokens[j];
                        }
                    } else {
                        int b_main = df_B;
                        int32_t df_cand_ids[kMaxV * 32];
                        float   df_cand_probs[kMaxV * 32];
                        std::vector<int32_t> t_ids(static_cast<size_t>(df_B) * 512);
                        std::vector<float>   t_vals(static_cast<size_t>(df_B) * 512);
                        const uint64_t rseed = ss.rng();
                        eng_.step_dflash_tree_fused_c1(
                            sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B,
                            sd.sampling.temperature, rseed, ss.allow_shortlist,
                            df_tree_margin, df_tree_prob, eff_forks,
                            used_eagle_alt_now, used_eagle_alt_now ? ss.sync_toks : nullptr,
                            used_eagle_alt_now ? ss.n_sync : 0, used_eagle_alt_now ? ss.mtp_pos : 0,
                            verify_toks, target_toks, node_parents, &b_main, nullptr,
                            df_cand_ids, df_cand_probs, t_ids.data(), t_vals.data(), &df_conf,
                            df_bias_tok, df_bias_val, df_ban_tok, nullptr, nullptr, &pa_safe_max_acc);

                        // Exact multi-child without-replacement stochastic tree verification (0.0000 KL!)
                        std::vector<std::pair<int32_t, float>> probs;
                        probs.reserve(512);
                        int cur = 0;
                        int plen = 1;
                        int depth = 0;
                        bool on_stem0 = true;
                        win_path[0] = 0;
                        while (true) {
                            build_top512_probs(t_ids.data() + static_cast<size_t>(cur) * 512,
                                               t_vals.data() + static_cast<size_t>(cur) * 512, sd.sampling, probs);
                            int children[16];
                            int n_children = 0;
                            for (int c = cur + 1; c < df_B && n_children < 16; ++c) {
                                if (static_cast<int>(node_parents[c]) == cur) {
                                    children[n_children++] = c;
                                }
                            }
                            if (n_children > 0 && plen < 16) {
                                const int prim_child = (on_stem0 && depth < K &&
                                                        (v12_multistem || (cur + 1 < b_main && children[0] == cur + 1)))
                                    ? children[0] : -1;
                                if (prim_child >= 0) {
                                    int32_t chosen = 0;
                                    if (spec_verify_stochastic_draft_k(
                                            probs, df_cand_ids + depth * 32, df_cand_probs + depth * 32,
                                            32, verify_toks[prim_child], ss.rng, chosen)) {
                                        emitted[n_acc++] = verify_toks[prim_child];
                                        cur = prim_child;
                                        win_path[plen++] = cur;
                                        ++depth;
                                        continue;
                                    }
                                    int alt_child = -1;
                                    for (int ci = 0; ci < n_children; ++ci) {
                                        const int c = children[ci];
                                        if (c != prim_child && verify_toks[c] == chosen) {
                                            alt_child = c;
                                            break;
                                        }
                                    }
                                    if (alt_child >= 0) {
                                        emitted[n_acc++] = chosen;
                                        cur = alt_child;
                                        win_path[plen++] = cur;
                                        ++depth;
                                        on_stem0 = false;
                                        continue;
                                    }
                                    emitted[n_acc] = chosen;
                                    break;
                                } else {
                                    const int32_t chosen = sample_from_probs(probs, ss.rng);
                                    int matched_child = -1;
                                    for (int ci = 0; ci < n_children; ++ci) {
                                        const int c = children[ci];
                                        if (verify_toks[c] == chosen) {
                                            matched_child = c;
                                            break;
                                        }
                                    }
                                    if (matched_child >= 0) {
                                        emitted[n_acc++] = chosen;
                                        cur = matched_child;
                                        win_path[plen++] = cur;
                                        ++depth;
                                        continue;
                                    }
                                    emitted[n_acc] = chosen;
                                    break;
                                }
                            } else {
                                emitted[n_acc] = sample_from_probs(probs, ss.rng);
                                break;
                            }
                        }
                    }
                    if (used_eagle_alt_now) {
                        ss.mtp_pos += ss.n_sync;
                    }
                } else if (sd.sampling.temperature <= 0.0f) {
                    eng_.step_dflash_fused_c1(
                        sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B, 0.0f, 0ULL,
                        ss.allow_shortlist, verify_toks, target_toks,
                        nullptr, nullptr, nullptr, nullptr, &df_conf,
                        df_bias_tok, df_bias_val, df_ban_tok, nullptr, nullptr, &pa_safe_max_acc);
                    const int max_acc_lim = std::min(K, pa_safe_max_acc);
                    while (n_acc < max_acc_lim && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                    for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                    emitted[n_acc] = target_toks[n_acc];
                } else if (v13_gpu_verify) {
                    // V13 GPU Exact Block Verification (arXiv:2403.10444, 0 D2H [B*512] copies, 0.0000 KL!)
                    const uint64_t rseed = ss.rng();
                    chonk::DFlashVerifySampleCfg vcfg{};
                    vcfg.rng_seed    = ss.rng();
                    vcfg.temperature = sd.sampling.temperature;
                    vcfg.min_p       = sd.sampling.min_p;
                    vcfg.top_p       = sd.sampling.top_p;
                    vcfg.top_k       = sd.sampling.top_k;
                    chonk::DFlashVerifyResultOut vres{};
                    eng_.step_dflash_fused_c1(
                        sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B,
                        sd.sampling.temperature, rseed, ss.allow_shortlist,
                        verify_toks, target_toks, nullptr, nullptr,
                        nullptr, nullptr, &df_conf,
                        df_bias_tok, df_bias_val, df_ban_tok, &vcfg, &vres, &pa_safe_max_acc);
                    n_acc = std::max(0, std::min(K, vres.n_accepted));
                    for (int j = 0; j <= n_acc; ++j) {
                        emitted[j] = vres.emitted_tokens[j];
                    }
                } else {
                    int32_t df_cand_ids[kMaxV * 32];
                    float   df_cand_probs[kMaxV * 32];
                    std::vector<int32_t> t_ids(static_cast<size_t>(df_B) * 512);
                    std::vector<float>   t_vals(static_cast<size_t>(df_B) * 512);
                    const uint64_t rseed = ss.rng();
                    eng_.step_dflash_fused_c1(
                        sd.slot_id, sd.last_token, sd.kv_pos, ss.dflash_pending_ingest, df_B,
                        sd.sampling.temperature, rseed, ss.allow_shortlist,
                        verify_toks, target_toks, df_cand_ids, df_cand_probs,
                        t_ids.data(), t_vals.data(), &df_conf,
                        df_bias_tok, df_bias_val, df_ban_tok, nullptr, nullptr, &pa_safe_max_acc);

                    const int max_acc_lim = std::min(K, pa_safe_max_acc);
                    std::vector<std::pair<int32_t, float>> probs;
                    probs.reserve(512);
                    for (int j = 0; j < max_acc_lim; ++j) {
                        build_top512_probs(t_ids.data() + j * 512, t_vals.data() + j * 512, sd.sampling, probs);
                        int32_t chosen = 0;
                        if (spec_verify_stochastic_draft_k(
                                probs, df_cand_ids + j * 32, df_cand_probs + j * 32,
                                32, verify_toks[j + 1], ss.rng, chosen)) {
                            emitted[j] = verify_toks[j + 1];
                            n_acc = j + 1;
                        } else {
                            emitted[j] = chosen;
                            break;
                        }
                    }
                    if (n_acc == max_acc_lim) {
                        build_top512_probs(t_ids.data() + max_acc_lim * 512, t_vals.data() + max_acc_lim * 512, sd.sampling, probs);
                        emitted[max_acc_lim] = sample_from_probs(probs, ss.rng);
                    }
                }
                const float df_round_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - df_t0).count();

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                const bool think_just_closed_df = ss.content_hint.consume_think_just_closed();
                if (think_just_closed_df) {
                    ss.sync_to_hybrid_ctrl();
                    ss.hybrid_ctrl.df_B_cfg = df_B_cfg;
                    ss.hybrid_ctrl.evict_cfg.max_b = df_B_cfg;
                    ss.hybrid_ctrl.multistem_tree_enabled = v12_multistem;
                    ss.hybrid_ctrl.on_think_end();
                    ss.sync_from_hybrid_ctrl();
                }
                if (ss.content_hint.json_promote_pending) {
                    ss.content_hint.json_promote_pending = false;
                    ss.dflash_json_burst = true;
                    ss.dflash_cur_block = df_B_cfg;
                    ss.sync_to_hybrid_ctrl();
                }
                if (use_tree_now) {
                    bool path_is_identity = true;
                    uint64_t packed_path = 0ULL;
                    for (int j = 0; j < n_emit; ++j) {
                        if (win_path[j] != j) path_is_identity = false;
                        packed_path |= (static_cast<uint64_t>(win_path[j]) & 0xFULL) << (j * 4);
                    }
                    if (path_is_identity) packed_path = 0ULL;
                    eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, packed_path, win_path[n_emit - 1], df_B);
                    if (!path_is_identity) {
                        eng_.compact_tree_path_slot(sd.slot_id, sd.kv_pos, n_emit, packed_path, /*compact_dflash_taps=*/true);
                    }
                } else {
                    eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, df_B);
                }
                ss.dflash_pending_ingest = n_emit;
                ss.dflash_pending_batch = false;
                static const int probe_sum_limit = env_int("SPARK_HYBRID_PROBE_SUM", 2);
                if (v11_df_router || v12_evict || v12_multistem) {
                    if (hybrid_dflash || (v12_multistem && ss.use_mtp && eng_.options().load_mtp)) {
                        // Keep EAGLE-3 verify hidden/taps & sync_toks warm for instant demotion or EAGLE-3 d0 alt-arm!
                        ss.n_sync = n_emit;
                        for (int j = 0; j < n_emit; ++j) ss.sync_toks[j] = emitted[j];
                    }
                    if (!think_just_closed_df) {
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = df_B_cfg;
                        ss.hybrid_ctrl.evict_cfg.max_b = df_B_cfg;
                        ss.hybrid_ctrl.multistem_tree_enabled = v12_multistem;
                        ss.hybrid_ctrl.fixed_block = df_fixed_block;
                        ss.hybrid_ctrl.hybrid_dflash = hybrid_dflash;
                        ss.hybrid_ctrl.probe_sum_limit = probe_sum_limit;
                        const bool demote_df = ss.hybrid_ctrl.on_dflash_round(
                            n_acc, df_B,
                            df_conf.e_acc, df_conf.tail_surv, df_conf.e_acc_proj15,
                            df_conf.top1_probs, df_conf.valid_len, df_round_ms);
                        ss.sync_from_hybrid_ctrl();
                        if (demote_df) {
                            // Always zero-overhead tap staging (0.004 ms) & NEVER reset ss.mtp_pos (100% NoPE KV preserved!)
                            eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps);
                            ss.dflash_staged_taps += n_emit;
                            ss.dflash_pending_ingest = 0;
                            ss.dflash_pending_batch = false;
                        } else if (!hybrid_dflash) {
                            if (used_eagle_alt_now) {
                                ss.n_sync = n_emit;
                                for (int j = 0; j < n_emit; ++j) ss.sync_toks[j] = emitted[j];
                            } else if (!v12_multistem) {
                                ss.use_mtp = false;
                            }
                        }
                    }
                } else {
                    if (!df_fixed_block && df_B_cfg >= 12) {
                        ss.dflash_ema_acc = 0.65f * ss.dflash_ema_acc + 0.35f * static_cast<float>(n_acc);
                        if (!(hybrid_dflash && ss.dflash_probe_rounds > 0)) {
                            if (df_B == 5) {
                                if (n_acc >= 3 || ss.dflash_ema_acc >= 2.5f) ss.dflash_cur_block = 8;
                            } else if (df_B == 8) {
                                if (n_acc >= 6 || ss.dflash_ema_acc >= 4.5f) ss.dflash_cur_block = df_B_cfg;
                                else if (n_acc <= 2 && ss.dflash_ema_acc < 2.2f) ss.dflash_cur_block = 5;
                            } else {
                                if (n_acc <= 4 && ss.dflash_ema_acc < 4.0f) ss.dflash_cur_block = 8;
                            }
                        }
                    }
                    if (hybrid_dflash) {
                        // Keep EAGLE-3 verify hidden/taps & sync_toks warm for instant demotion or B>=2 transition!
                        ss.n_sync = n_emit;
                        for (int j = 0; j < n_emit; ++j) ss.sync_toks[j] = emitted[j];
                        ++ss.dflash_rounds_in_burst;
                        ++ss.dflash_total_rounds;
                        bool demote_df = false;
                        if (ss.dflash_probe_rounds > 0) {
                            --ss.dflash_probe_rounds;
                            ss.dflash_probe_acc += n_acc;
                            // PR #28 3-round probe: demote only if cumulative accepted tokens stay <= probe limit.
                            if (ss.dflash_probe_rounds == 0 && ss.dflash_probe_acc <= probe_sum_limit) {
                                demote_df = true;
                                ss.dflash_cooldown = 10;
                            }
                        } else if (n_acc <= 3) {
                            if (++ss.dflash_low_streak >= 2 && ss.dflash_ema_acc < 3.8f) {
                                demote_df = true;
                                ss.dflash_cooldown = 8;
                            }
                        } else {
                            ss.dflash_low_streak = 0;
                        }
                        if (demote_df) {
                            eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps);
                            ss.dflash_staged_taps += n_emit;
                            ss.dflash_pending_ingest = 0;
                            ss.dflash_pending_batch = false;
                            ss.prefer_dflash = false;
                            ss.dflash_json_burst = false;
                            // V11 Surgeon L: EAGLE-3 mtp_dsa_state_ is 100% NoPE -> NEVER reset ss.mtp_pos!
                            ss.eagle_high_streak = 0;
                            ss.dflash_low_streak = 0;
                            ss.dflash_marginal_streak = 0;
                            ss.dflash_probe_rounds = 0;
                            ss.dflash_probe_acc = 0;
                            ss.dflash_rounds_in_burst = 0;
                        }
                    } else if (used_eagle_alt_now) {
                        ss.n_sync = n_emit;
                        for (int j = 0; j < n_emit; ++j) ss.sync_toks[j] = emitted[j];
                    } else {
                        ss.use_mtp = false;
                    }
                }
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(verify_toks[win_path[j]]);
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                }
                eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = K;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V4/V7 Track C Fast Path 2A: 1-Graph Tree-5 (M=5) or Tree-6 Deep (M=6, ZERO extra drafts over MTP-4!) (0.0000 KL!)
        //   Tree5:      0=root -> 1=a0(top1) -> 2=a1 -> 3=a2,        and 0 -> 4=b0(top2(d0) FREE!)
        //   Tree6 Deep: 0=root -> 1=a0(top1) -> 2=a1 -> 3=a2 -> 4=a3, and 0 -> 5=b0(top2(d0) FREE!)
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp && eng_.options().spec_tree_nodes >= 5) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int tree_n = (eng_.options().spec_tree_nodes >= 6) ? 6 : 5;
            const int mtp_extra = (tree_n == 6) ? 3 : 2;
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature <= 0.0f &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + tree_n < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + mtp_extra < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                int32_t verify_toks[6] = {};
                int32_t target_toks[6] = {};
                if (tree_n == 5) {
                    eng_.step_mtp_tree5_c1(
                        sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                        sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                        verify_toks, target_toks);
                } else {
                    eng_.step_mtp_tree6_c1(
                        sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                        sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                        verify_toks, target_toks);
                }

                // Tree5:      [0:root, 1:a0, 2:a1, 3:a2, 4:b0]
                // Tree6 Deep: [0:root, 1:a0, 2:a1, 3:a2, 4:a3, 5:b0]
                const int alt_idx = (tree_n == 6) ? 5 : 4;
                int32_t emitted[5] = {};
                int32_t path_fed[5] = {};
                int n_acc = 0;
                bool alt_won = false;

                if (target_toks[0] == verify_toks[1]) {
                    // Case 1: Main branch hit (Tree5: 0->1->2->3; Tree6 Deep: 0->1->2->3->4)
                    n_acc = 1;
                    emitted[0] = verify_toks[1];
                    path_fed[0] = verify_toks[0];
                    path_fed[1] = verify_toks[1];
                    if (target_toks[1] == verify_toks[2]) {
                        n_acc = 2;
                        emitted[1] = verify_toks[2];
                        path_fed[2] = verify_toks[2];
                        if (target_toks[2] == verify_toks[3]) {
                            n_acc = 3;
                            emitted[2] = verify_toks[3];
                            path_fed[3] = verify_toks[3];
                            if (tree_n == 6 && target_toks[3] == verify_toks[4]) {
                                n_acc = 4;
                                emitted[3] = verify_toks[4];
                                emitted[4] = target_toks[4];
                                path_fed[4] = verify_toks[4];
                            } else {
                                emitted[3] = target_toks[3];
                            }
                        } else {
                            emitted[2] = target_toks[2];
                        }
                    } else {
                        emitted[1] = target_toks[1];
                    }
                } else if (target_toks[0] == verify_toks[alt_idx]) {
                    // Case 2: Alt branch rescue (0 -> alt_idx [4 for Tree5, 5 for Tree6 Deep])!
                    alt_won = true;
                    n_acc = 1;
                    emitted[0] = verify_toks[alt_idx];
                    emitted[1] = target_toks[alt_idx];
                    path_fed[0] = verify_toks[0];
                    path_fed[1] = verify_toks[alt_idx];
                } else {
                    // Case 3: Both branches missed -> emit exact trunk target[0]
                    n_acc = 0;
                    emitted[0] = target_toks[0];
                    path_fed[0] = verify_toks[0];
                }

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);

                int win_node = alt_won ? ((n_emit >= 2) ? alt_idx : 0) : (n_emit - 1);
                const uint32_t tree_path = (alt_won && n_emit >= 2) ? (static_cast<uint32_t>(alt_idx) << 4) : 0u;
                eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, tree_path, win_node, tree_n);
                if (alt_won && n_emit >= 2) {
                    eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, n_emit - 1, alt_idx);
                }
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(path_fed[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = (tree_n == 6) ? 4 : 3;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V10 Pillar 4 Fast Path 2A-Bushy: 1-Graph Exact T>0 Bushy Stochastic Tree-5 (Block+SpecTr-WOR!)
        //   Topology: 0 -> {1:a0, 2:b0, 3:c0}, 1:a0 -> 4:a1 (M=5, ONLY 1 extra MTP draft step, 0.0000 KL!)
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp && eng_.options().use_gpu_leviathan &&
            eng_.options().bushy_tree5) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature > 0.0f &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + 5 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + 2 < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                int32_t verify_toks[5] = {};
                int32_t emitted[4] = {};
                int32_t commit_idx[3] = {0, -1, -1};
                uint32_t accepted_path = 0u;
                const uint64_t rseed = ss.rng();
                const int n_acc = eng_.step_mtp_bushy_tree5_c1_sample_gpu(
                    sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                    sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                    rseed, static_cast<uint32_t>(sd.kv_pos),
                    sd.sampling.temperature, sd.sampling.min_p, sd.sampling.top_p, sd.sampling.top_k,
                    verify_toks, emitted, commit_idx, &accepted_path);

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                const int win_node = (n_emit >= 1 && commit_idx[n_emit - 1] >= 0) ? commit_idx[n_emit - 1] : 0;
                // Truncate accepted_path to n_emit nibbles if clamped by max_rem/EOS
                const uint32_t trunc_mask = (n_emit >= 3) ? 0xFFFu : ((n_emit == 2) ? 0xFFu : 0xFu);
                const uint32_t eff_path = accepted_path & trunc_mask;
                eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, eff_path, win_node, 5);
                if (n_emit == 2 && commit_idx[1] > 1) {
                    // Winning branch is b0 (node 2) or c0 (node 3) -> compact into slot 1!
                    eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, 1, commit_idx[1], 1);
                } else if (n_emit == 3 && commit_idx[2] == 4) {
                    // Winning path is 0 -> 1(a0) -> 4(a1) -> node 0 & 1 are contiguous, compact node 4 into slot 2!
                    eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, 1, 4, 2);
                }
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    const int node_j = (commit_idx[j] >= 0) ? commit_idx[j] : 0;
                    ss.processed_tokens.push_back(verify_toks[node_j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = 2;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V9 Pillar 2D Fast Path 2A-Stoch: 1-Graph Lossless Stochastic Tree-5 (T > 0, ALL top_p/top_k!)
        //   Without-replacement b0 + in-graph launch_leviathan_tree_gpu (48 B D2H, 1 sync, 0.0000 KL!)
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp && eng_.options().use_gpu_leviathan &&
            (eng_.options().spec_tree_nodes >= 5 || eng_.options().mtp_morph || default_stoch_tree5_)) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature > 0.0f &&
                sd.think_end_logit_bias <= 0.0f && !sd.ban_tool_calls && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + 5 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + 2 < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                static const bool v13_hybrid_stoch_st = env_bool("SPARK_V13_HYBRID_STOCH", true);
                static const bool df_hybrid_env_st = env_bool("SPARK_HYBRID_DFLASH", true);
                if (v13_hybrid_stoch_st && ss.dflash_pending_ingest > 0 && !ss.dflash_pending_batch &&
                    eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps)) {
                    if (ss.dflash_staged_taps + ss.dflash_pending_ingest >= 512) {
                        eng_.dflash_flush_staged_taps(
                            sd.slot_id, ss.dflash_staged_taps,
                            sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
                        ss.dflash_staged_taps = 0;
                    }
                    eng_.dflash_stage_last_taps(sd.slot_id, ss.dflash_pending_ingest, ss.dflash_staged_taps);
                    ss.dflash_staged_taps += ss.dflash_pending_ingest;
                    ss.dflash_pending_ingest = 0;
                    ss.dflash_pending_batch = false;
                }
                int32_t verify_toks[5] = {};
                int32_t emitted[5] = {};
                bool alt_won = false;
                const uint64_t rseed = ss.rng();
                const auto eg_t0 = std::chrono::steady_clock::now();
                const int n_acc = eng_.step_mtp_tree5_c1_sample_gpu(
                    sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                    sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                    rseed, static_cast<uint32_t>(sd.kv_pos),
                    sd.sampling.temperature, sd.sampling.min_p, sd.sampling.top_p, sd.sampling.top_k,
                    verify_toks, emitted, &alt_won);
                const float eg_round_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - eg_t0).count();

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                const bool think_just_closed_st = ss.content_hint.consume_think_just_closed();
                int win_node = alt_won ? ((n_emit >= 2) ? 4 : 0) : (n_emit - 1);
                const uint32_t tree_path = (alt_won && n_emit >= 2) ? (4u << 4) : 0u;
                eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, tree_path, win_node, 5);
                if (alt_won && n_emit >= 2) {
                    eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, n_emit - 1, 4);
                }
                if (v13_hybrid_stoch_st && eng_.dflash_loaded() &&
                    eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_staged_taps)) {
                    const int alt_r = (alt_won && n_emit >= 2) ? 4 : -1;
                    eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps, alt_r);
                    ss.dflash_staged_taps += n_emit;
                    ss.dflash_pending_ingest = 0;
                    ss.dflash_pending_batch = false;
                    static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
                    static const int promote_min_acc = env_int("SPARK_HYBRID_PROMOTE_MIN_ACC", 8);
                    static const int promote_streak = env_int("SPARK_HYBRID_PROMOTE_STREAK", 2);
                    const bool json_promote = ss.content_hint.json_promote_pending;
                    ss.content_hint.json_promote_pending = false;
                    bool promote_df = false;
                    if (think_just_closed_st) {
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                        ss.hybrid_ctrl.hybrid_dflash = df_hybrid_env_st;
                        promote_df = ss.hybrid_ctrl.on_think_end();
                        ss.sync_from_hybrid_ctrl();
                    } else if (v11_df_router || ss.hybrid_ctrl.evict_prose_enabled) {
                        static const int eagle_promo_mode = env_int("SPARK_V11_EAGLE_PROMO_MODE", 0);
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                        ss.hybrid_ctrl.hybrid_dflash = df_hybrid_env_st;
                        ss.hybrid_ctrl.promo_mode = eagle_promo_mode;
                        ss.hybrid_ctrl.promote_min_acc = promote_min_acc;
                        ss.hybrid_ctrl.promote_streak = promote_streak;
                        promote_df = ss.hybrid_ctrl.on_eagle_round(n_acc, json_promote, eg_round_ms);
                        ss.sync_from_hybrid_ctrl();
                    }
                    if (promote_df || ss.dflash_staged_taps >= 512) {
                        eng_.dflash_flush_staged_taps(
                            sd.slot_id, ss.dflash_staged_taps,
                            sd.kv_pos + n_emit - ss.dflash_staged_taps);
                        ss.dflash_staged_taps = 0;
                    }
                } else if (think_just_closed_st) {
                    ss.sync_to_hybrid_ctrl();
                    ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                    ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                    ss.hybrid_ctrl.on_think_end();
                    ss.sync_from_hybrid_ctrl();
                }
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    const int32_t fed = (j == 0) ? verify_toks[0] : (alt_won ? verify_toks[4] : verify_toks[j]);
                    ss.processed_tokens.push_back(fed);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = 3;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // Wave 5E / V10.6 Fast Path 2A-DynMorph: Zero-Sync CUDA 13 4-Way Dynamic Morph!
        //   Auto-switches {Tree-5 (M=5), Chain-4 (M=5), Chain-6 (M=7), Chain-11 (M=12)} inside 1 CUDA Graph!
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp && eng_.options().v10_dyn_morph &&
            eng_.options().spec_tree_nodes == 0 && !eng_.options().mtp_while && eng_.options().max_mtp_depth < 2) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            // Thinking-ON Bug #1 Fix: NEVER lock out DynMorph when sd.think_end_logit_bias > 0.0f!
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature <= 0.0f &&
                ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + 7 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + 5 < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                const int32_t dm_bias_tok = (sd.think_end_logit_bias > 0.0f) ? sd.think_end_token_id : -1;
                const float   dm_bias_val = sd.think_end_logit_bias;
                const int32_t dm_ban_tok  = (sd.ban_tool_calls && tok_.special().tool_calls >= 0)
                                                ? tok_.special().tool_calls : -1;
                if (ss.dflash_pending_ingest > 0 && !ss.dflash_pending_batch &&
                    eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps)) {
                    if (ss.dflash_staged_taps + ss.dflash_pending_ingest >= 512) {
                        eng_.dflash_flush_staged_taps(
                            sd.slot_id, ss.dflash_staged_taps,
                            sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps);
                        ss.dflash_staged_taps = 0;
                    }
                    eng_.dflash_stage_last_taps(sd.slot_id, ss.dflash_pending_ingest, ss.dflash_staged_taps);
                    ss.dflash_staged_taps += ss.dflash_pending_ingest;
                    ss.dflash_pending_ingest = 0;
                    ss.dflash_pending_batch = false;
                }
                int dyn_mode = 0;
                int m_ver = 5;
                int32_t verify_toks[12] = {};
                int32_t target_toks[12] = {};
                const auto eg_t0 = std::chrono::steady_clock::now();
                eng_.step_mtp_dyn_morph_c1(
                    sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                    sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                    &dyn_mode, &m_ver, verify_toks, target_toks,
                    dm_bias_tok, dm_bias_val, dm_ban_tok);
                const float eg_round_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - eg_t0).count();

                int32_t emitted[12] = {};
                int32_t path_fed[12] = {};
                int n_acc = 0;
                bool alt_won = false;
                if (dyn_mode == 1) {
                    // Tree-5: 0 -> 1 -> 2 -> 3, and 0 -> 4(b0)
                    if (target_toks[0] == verify_toks[1]) {
                        n_acc = 1; emitted[0] = verify_toks[1]; path_fed[0] = verify_toks[0]; path_fed[1] = verify_toks[1];
                        if (target_toks[1] == verify_toks[2]) {
                            n_acc = 2; emitted[1] = verify_toks[2]; path_fed[2] = verify_toks[2];
                            if (target_toks[2] == verify_toks[3]) {
                                n_acc = 3; emitted[2] = verify_toks[3]; emitted[3] = target_toks[3]; path_fed[3] = verify_toks[3];
                            } else {
                                emitted[2] = target_toks[2];
                            }
                        } else {
                            emitted[1] = target_toks[1];
                        }
                    } else if (target_toks[0] == verify_toks[4]) {
                        alt_won = true; n_acc = 1;
                        emitted[0] = verify_toks[4]; emitted[1] = target_toks[4];
                        path_fed[0] = verify_toks[0]; path_fed[1] = verify_toks[4];
                    } else {
                        n_acc = 0; emitted[0] = target_toks[0]; path_fed[0] = verify_toks[0];
                    }
                } else {
                    const int k_ch = (dyn_mode == 3) ? 11 : ((dyn_mode == 2) ? 6 : 4);
                    while (n_acc < k_ch && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                    for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                    emitted[n_acc] = target_toks[n_acc];
                    for (int j = 0; j <= n_acc; ++j) path_fed[j] = verify_toks[j];
                }

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                const bool think_just_closed_dm = ss.content_hint.consume_think_just_closed();
                if (dyn_mode == 1) {
                    int win_node = alt_won ? ((n_emit >= 2) ? 4 : 0) : (n_emit - 1);
                    const uint32_t tree_path = (alt_won && n_emit >= 2) ? (4u << 4) : 0u;
                    eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, tree_path, win_node, 5);
                    if (alt_won && n_emit >= 2) {
                        eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, n_emit - 1, 4);
                    }
                } else {
                    eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, m_ver);
                }
                if (eng_.dflash_loaded() && eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_staged_taps)) {
                    // V10.6 / Wave 1A Zero-Overhead Buffered Tap Staging (0.004 ms D2D copy vs 0.52 ms per-round ingest!):
                    // Only flush into DFlash2 KV cache when buffer reaches 512 tokens OR right on promotion!
                    const int alt_r = (dyn_mode == 1 && alt_won && n_emit >= 2) ? 4 : -1;
                    eng_.dflash_stage_last_taps(sd.slot_id, n_emit, ss.dflash_staged_taps, alt_r);
                    ss.dflash_staged_taps += n_emit;
                    ss.dflash_pending_ingest = 0;
                    ss.dflash_pending_batch = false;
                    static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
                    static const int promote_min_acc = env_int("SPARK_HYBRID_PROMOTE_MIN_ACC", 8);
                    static const int promote_streak = env_int("SPARK_HYBRID_PROMOTE_STREAK", 2);
                    const bool json_promote = ss.content_hint.json_promote_pending;
                    ss.content_hint.json_promote_pending = false;
                    bool promote_df = false;
                    if (think_just_closed_dm) {
                        // Thinking-ON Bug #2 Fix: Reset stale thinking EMAs and immediately promote to DFlash2 at [/THINK]!
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                        promote_df = ss.hybrid_ctrl.on_think_end();
                        ss.sync_from_hybrid_ctrl();
                    } else if (v11_df_router || ss.hybrid_ctrl.evict_prose_enabled) {
                        static const int eagle_promo_mode = env_int("SPARK_V11_EAGLE_PROMO_MODE", 0);
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                        ss.hybrid_ctrl.promo_mode = eagle_promo_mode;
                        ss.hybrid_ctrl.promote_min_acc = promote_min_acc;
                        ss.hybrid_ctrl.promote_streak = promote_streak;
                        promote_df = ss.hybrid_ctrl.on_eagle_round(n_acc, json_promote, eg_round_ms);
                        ss.sync_from_hybrid_ctrl();
                    } else {
                        if (ss.dflash_cooldown > 0 && !json_promote) {
                            --ss.dflash_cooldown;
                            ss.eagle_high_streak = 0;
                        } else if (json_promote) {
                            promote_df = true;
                            ss.dflash_ema_acc = 5.5f;
                            ss.eagle_high_streak = 0;
                            ss.dflash_cooldown = 0;
                            ss.dflash_json_burst = true;
                        } else if (n_acc >= promote_min_acc) {
                            ++ss.eagle_high_streak;
                            if (ss.eagle_high_streak >= std::max(1, promote_streak)) {
                                promote_df = true;
                                ss.dflash_ema_acc = 5.5f;
                                ss.dflash_json_burst = false;
                            }
                        } else {
                            ss.eagle_high_streak = 0;
                        }
                        if (promote_df) {
                            ss.prefer_dflash = true;
                            ss.dflash_cur_block = eng_.dflash_block_size();
                            ss.eagle_high_streak = 0;
                            ss.dflash_low_streak = 0;
                            ss.dflash_marginal_streak = 0;
                            ss.dflash_probe_rounds = 3;
                            ss.dflash_probe_acc = 0;
                            ss.dflash_rounds_in_burst = 0;
                        }
                    }
                    if (promote_df || ss.dflash_staged_taps >= 512) {
                        eng_.dflash_flush_staged_taps(
                            sd.slot_id, ss.dflash_staged_taps, sd.kv_pos + n_emit - ss.dflash_staged_taps);
                        ss.dflash_staged_taps = 0;
                    }
                } else if (think_just_closed_dm) {
                    ss.sync_to_hybrid_ctrl();
                    ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                    ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                    ss.hybrid_ctrl.on_think_end();
                    ss.sync_from_hybrid_ctrl();
                }
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(path_fed[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = (dyn_mode == 3) ? 11 : ((dyn_mode == 2) ? 6 : ((dyn_mode == 1) ? 3 : 4));
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V9 Pillar 2A Fast Path 2A-Morph: 1-Graph CUDA 13 IF/ELSE Dynamic Chain-4 <-> Tree-5!
        //   ONE trunk copy, ZERO host sync: auto-switches Chain-4 (confident) <-> Tree-5 (uncertain)!
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp && eng_.options().mtp_morph &&
            eng_.options().spec_tree_nodes == 0 && !eng_.options().mtp_while && eng_.options().max_mtp_depth < 2) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature <= 0.0f &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + 5 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + 3 < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                int used_tree = 0;
                int32_t verify_toks[5] = {};
                int32_t target_toks[5] = {};
                eng_.step_mtp_morph_c1(
                    sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                    sd.kv_pos, ss.mtp_pos, ss.allow_shortlist,
                    &used_tree, verify_toks, target_toks);

                int32_t emitted[5] = {};
                int32_t path_fed[5] = {};
                int n_acc = 0;
                bool alt_won = false;
                if (used_tree == 0) {
                    // Chain-4: 0 -> 1 -> 2 -> 3 -> 4
                    while (n_acc < 4 && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                    for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                    emitted[n_acc] = target_toks[n_acc];
                    for (int j = 0; j <= n_acc; ++j) path_fed[j] = verify_toks[j];
                } else {
                    // Tree-5: 0 -> 1 -> 2 -> 3, and 0 -> 4(b0)
                    if (target_toks[0] == verify_toks[1]) {
                        n_acc = 1; emitted[0] = verify_toks[1]; path_fed[0] = verify_toks[0]; path_fed[1] = verify_toks[1];
                        if (target_toks[1] == verify_toks[2]) {
                            n_acc = 2; emitted[1] = verify_toks[2]; path_fed[2] = verify_toks[2];
                            if (target_toks[2] == verify_toks[3]) {
                                n_acc = 3; emitted[2] = verify_toks[3]; emitted[3] = target_toks[3]; path_fed[3] = verify_toks[3];
                            } else {
                                emitted[2] = target_toks[2];
                            }
                        } else {
                            emitted[1] = target_toks[1];
                        }
                    } else if (target_toks[0] == verify_toks[4]) {
                        alt_won = true; n_acc = 1;
                        emitted[0] = verify_toks[4]; emitted[1] = target_toks[4];
                        path_fed[0] = verify_toks[0]; path_fed[1] = verify_toks[4];
                    } else {
                        n_acc = 0; emitted[0] = target_toks[0]; path_fed[0] = verify_toks[0];
                    }
                }

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                if (used_tree == 0) {
                    eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, 5);
                } else {
                    int win_node = alt_won ? ((n_emit >= 2) ? 4 : 0) : (n_emit - 1);
                    const uint32_t tree_path = (alt_won && n_emit >= 2) ? (4u << 4) : 0u;
                    eng_.commit_gdp_tree_slot(sd.slot_id, n_emit, tree_path, win_node, 5);
                    if (alt_won && n_emit >= 2) {
                        eng_.compact_tree_alt_branch_slot(sd.slot_id, sd.kv_pos, n_emit - 1, 4);
                    }
                }
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(path_fed[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = (used_tree == 0) ? 4 : 3;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V3/V7/V9 C1 Fast Path 2: Cumulative-Product Dynamic MTP-1..6 (Live CUDA 13 WHILE or Host!)
        //   Active whenever user sets --mtp-while OR --max-mtp 2..8!
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 1 && eng_.options().load_mtp &&
            (eng_.options().mtp_while || eng_.options().max_mtp_depth >= 2)) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() && sd.sampling.temperature <= 0.0f &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + 2 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + 2 < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                const int cfg_max = (eng_.options().max_mtp_depth >= 2) ? eng_.options().max_mtp_depth : 5;
                const int max_k = std::max(1, std::min({cfg_max, kMaxV - 1, std::max(1, max_rem - 1)}));
                int k_drafted = 0;
                int32_t verify_toks[kMaxV] = {};
                int32_t target_toks[kMaxV] = {};
                if (eng_.options().mtp_while) {
                    eng_.step_mtp_while_c1(
                        sd.slot_id, sd.last_token, ss.sync_toks, ss.n_sync,
                        sd.kv_pos, ss.mtp_pos, max_k, eng_.options().mtp_conf_thresh,
                        ss.allow_shortlist, &k_drafted, verify_toks, target_toks);
                } else {
                    eng_.step_mtp_dynamic_c1(
                        sd.slot_id, sd.last_token, ss.sync_toks, ss.n_sync,
                        sd.kv_pos, ss.mtp_pos, max_k, eng_.options().mtp_conf_thresh,
                        ss.allow_shortlist, &k_drafted, verify_toks, target_toks);
                }

                int n_acc = 0;
                while (n_acc < k_drafted && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                int32_t emitted[kMaxV] = {};
                for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                emitted[n_acc] = target_toks[n_acc];

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, k_drafted + 1);
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(verify_toks[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = k_drafted;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V3 C1 Fast Path 2B: Zero-Sync 1-Graph Fused MTP-3/4/5/6 (0.0000 KL!)
        //   Exact T_sync (no padding!), K-1 chained drafts + M=K+1 verify in ONE CUDA Graph!
        // ====================================================================
        if (B == 1 && mtp_depth_ >= 3 && eng_.options().load_mtp) {
            const auto& sd = active_slots[0];
            auto& ss = slots_[sd.slot_id];
            const int eff_k = std::max(3, std::min(6, mtp_depth_));
            if (ss.use_mtp && !sd.force_close_think && !ss.tool_guard.active() &&
                sd.think_end_logit_bias <= 0.0f && ss.n_sync >= 1 && ss.n_sync <= kMaxV &&
                sd.kv_pos + eff_k + 1 < eng_.options().max_seq_len &&
                ss.mtp_pos + ss.n_sync + eff_k < eng_.options().max_seq_len) {
                const int max_rem = effective_max_emit_tokens(sd);
                int32_t verify_toks[kMaxV] = {};
                int32_t emitted[kMaxV] = {};
                int n_acc = 0;

                if (sd.sampling.temperature <= 0.0f) {
                    int32_t target_toks[kMaxV] = {};
                    eng_.step_mtp_fused_c1(
                        sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                        sd.kv_pos, ss.mtp_pos, eff_k, ss.allow_shortlist,
                        verify_toks, target_toks);
                    while (n_acc < eff_k && target_toks[n_acc] == verify_toks[n_acc + 1]) ++n_acc;
                    for (int j = 0; j < n_acc; ++j) emitted[j] = verify_toks[j + 1];
                    emitted[n_acc] = target_toks[n_acc];
                } else if (eng_.options().use_gpu_leviathan) {
                    // V9 Pillar 2D: 1-Graph Zero-Ping-Pong Stochastic MTP + In-Graph GPU Leviathan (48 B D2H, 1 sync, ALL top_p/top_k!)
                    const uint64_t rseed = ss.rng();
                    n_acc = eng_.step_mtp_fused_c1_sample_gpu(
                        sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                        sd.kv_pos, ss.mtp_pos, eff_k, ss.allow_shortlist,
                        rseed, static_cast<uint32_t>(sd.kv_pos),
                        sd.sampling.temperature, sd.sampling.min_p, sd.sampling.top_p, sd.sampling.top_k,
                        verify_toks, emitted);
                } else {
                    // Host fallback when --no-gpu-leviathan is explicitly set
                    int32_t draft_ids[kMaxV * 512];
                    float draft_probs[kMaxV * 512];
                    int32_t sample_ids[kMaxV * 512];
                    float sample_vals[kMaxV * 512];
                    const uint64_t rseed = ss.rng();
                    eng_.step_mtp_fused_c1_sample(
                        sd.slot_id, ss.sync_toks, ss.n_sync, sd.last_token,
                        sd.kv_pos, ss.mtp_pos, eff_k, ss.allow_shortlist,
                        rseed, sd.sampling.temperature, sd.sampling.min_p,
                        verify_toks, draft_ids, draft_probs, sample_ids, sample_vals);
                    std::vector<std::pair<int32_t, float>> probs_buf;
                    for (int j = 0; j < eff_k; ++j) {
                        build_top512_probs(sample_ids + j * 512, sample_vals + j * 512, sd.sampling, probs_buf);
                        int32_t chosen = 0;
                        if (spec_verify_stochastic_draft(probs_buf, draft_ids + j * 512, draft_probs + j * 512,
                                                         verify_toks[j + 1], ss.rng, chosen)) {
                            emitted[j] = verify_toks[j + 1];
                            n_acc = j + 1;
                        } else {
                            emitted[j] = chosen;
                            break;
                        }
                    }
                    if (n_acc == eff_k) {
                        build_top512_probs(sample_ids + eff_k * 512, sample_vals + eff_k * 512, sd.sampling, probs_buf);
                        emitted[eff_k] = sample_from_probs(probs_buf, ss.rng);
                    }
                }

                int n_emit = std::min(n_acc + 1, max_rem);
                for (int j = 0; j < n_emit; ++j) {
                    if (emitted[j] == eos_id) { n_emit = j + 1; break; }
                }
                n_emit = chonk::truncate_spec_emit_for_think_budget(
                    emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                n_emit = commit_tool_guard(sd, ss, emitted, n_emit);
                ss.observe_content_hint(tok_, emitted, n_emit);
                eng_.commit_gdp_slot(sd.slot_id, n_emit - 1, eff_k + 1);
                ss.mtp_pos += ss.n_sync;
                for (int j = 0; j < n_emit; ++j) {
                    ss.processed_tokens.push_back(verify_toks[j]);
                    ss.sync_toks[j] = emitted[j];
                    if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[j]);
                    // Band-1 hysteresis handled by eng_.update_slot_draft_context (DynOOV-512 + >=3 Band-1 tier expansion)
                }
                eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                ss.n_sync = n_emit;
                ss.last_hidden_row = n_emit - 1;

                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                bo.token_id = emitted[0];
                bo.mtp_proposed = eff_k;
                bo.mtp_accepted = std::min(n_acc, n_emit - 1);
                bo.num_extra_tokens = n_emit - 1;
                for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                results[0] = bo;
                return results;
            }
        }

        // ====================================================================
        // V12 Front 1 Phase 3: Batched Multi-Slot DFlash2 (`SPARK_V12_BATCH_DFLASH=1`, default 0!)
        //   B = 2..8, blk = 4..8 (M = B * blk <= 32), 1-Graph [Ingest -> 5L DFlash2 -> Verify -> LM Head]
        //   0.0000 KL lossless for BOTH T=0 greedy AND T>0 Leviathan rejection sampling!
        // ====================================================================
        if (B >= 2 && B <= chonk::NemoChonkEngine::kMaxDflashBatchSlots && eng_.dflash_batch_enabled()) {
            static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
            static const bool df_fixed_block = env_bool("SPARK_DFLASH_FIXED_BLOCK", false);
            static const bool df_hybrid_env = env_bool("SPARK_HYBRID_DFLASH", true);
            static const bool df_multistem_v12 = env_bool("SPARK_V12_MULTISTEM_TREE", false);
            const int df_blk = eng_.dflash_batch_block_size(B);
            const int df_K   = df_blk - 1;
            const int df_max_ctx = eng_.dflash_batch_max_ctx();
            bool can_batch_dflash = (df_blk >= 2 && B * df_blk <= chonk::NemoChonkEngine::kMaxDflashBatchM);
            for (int b = 0; b < B && can_batch_dflash; ++b) {
                const auto& sd = active_slots[b];
                if (sd.slot_id < 0 || sd.slot_id >= chonk::NemoChonkEngine::kMaxDflashBatchSlots ||
                    sd.kv_pos + df_blk >= eng_.options().max_seq_len ||
                    sd.kv_pos >= df_max_ctx ||
                    df_blk > eng_.gdp_rollback_capacity(sd.slot_id)) {
                    can_batch_dflash = false;
                    break;
                }
                auto& ss = slots_[sd.slot_id];
                ss.sync_to_hybrid_ctrl();
                const int df_state_pos = sd.kv_pos - ss.dflash_pending_ingest - ss.dflash_staged_taps;
                const bool has_single_state = ss.dflash_staged_taps > 0 ||
                    (ss.dflash_pending_ingest > 0 && !ss.dflash_pending_batch);
                // Gate batched DFlash on slot state readiness: single-slot taps must either be
                // aligned with the single-slot cache (dflash_slot_ready) or be migratable into
                // the per-slot batch cache before the batched step runs.
                if (has_single_state && (df_state_pos < 0 || df_state_pos + ss.dflash_pending_ingest +
                                         ss.dflash_staged_taps > df_max_ctx)) {
                    can_batch_dflash = false;
                }
                const bool batch_hybrid_dflash = (df_hybrid_env && ss.use_mtp && eng_.options().load_mtp &&
                                                  mtp_depth_ >= 3 && eng_.options().v10_dyn_morph &&
                                                  sd.sampling.temperature <= 0.0f &&
                                                  eng_.options().spec_tree_nodes == 0 &&
                                                  !eng_.options().mtp_while &&
                                                  eng_.options().max_mtp_depth < 2);
                if (!chonk::batch_dflash_router_allows(ss.hybrid_ctrl.state, batch_hybrid_dflash,
                                                        df_multistem_v12)) {
                    can_batch_dflash = false;
                }
            }
            if (can_batch_dflash) {
                constexpr int kMaxDfB   = chonk::NemoChonkEngine::kMaxDflashBatchSlots;
                constexpr int kMaxDfBlk = chonk::NemoChonkEngine::kMaxDflashBatchBlk;
                int slot_arr[kMaxDfB] = {};
                chonk::NemoChonkEngine::DFlashBatchSlotIn  df_in[kMaxDfB]{};
                chonk::NemoChonkEngine::DFlashBatchSlotOut df_out[kMaxDfB]{};
                bool any_stoch = false;
                for (int b = 0; b < B; ++b) {
                    if (active_slots[b].sampling.temperature > 0.0f ||
                        slots_[active_slots[b].slot_id].tool_guard.active()) any_stoch = true;
                }
                std::vector<int32_t> df_cids;
                std::vector<float>   df_cprobs;
                std::vector<int32_t> t_cids;
                std::vector<float>   t_cvals;
                if (any_stoch) {
                    df_cids.resize(static_cast<size_t>(B) * df_K * 32);
                    df_cprobs.resize(static_cast<size_t>(B) * df_K * 32);
                    t_cids.resize(static_cast<size_t>(B) * df_blk * 512);
                    t_cvals.resize(static_cast<size_t>(B) * df_blk * 512);
                }

                for (int b = 0; b < B; ++b) {
                    const auto& sd = active_slots[b];
                    auto& ss = slots_[sd.slot_id];
                    slot_arr[b] = sd.slot_id;
                    // Flush/migrate any single-slot staged taps or C1 pending taps before the
                    // batched step so they are never discarded by the pending=n_emit overwrite.
                    if (ss.dflash_staged_taps > 0) {
                        const int staged = ss.dflash_staged_taps;
                        const int staged_pos = sd.kv_pos - ss.dflash_pending_ingest - staged;
                        if (eng_.dflash_slot_ready(sd.slot_id, staged_pos)) {
                            eng_.dflash_flush_staged_taps(sd.slot_id, staged, staged_pos);
                        } else {
                            eng_.dflash_flush_staged_taps_to_batch(sd.slot_id, staged, staged_pos);
                        }
                        ss.dflash_staged_taps = 0;
                    }
                    if (ss.dflash_pending_ingest > 0 && !ss.dflash_pending_batch) {
                        const int pending_single = ss.dflash_pending_ingest;
                        eng_.dflash_ingest_from_last_taps_to_batch(
                            sd.slot_id, pending_single, sd.kv_pos - pending_single);
                        ss.dflash_pending_ingest = 0;
                    }
                    // Guard against cross-request stale KV on a reused slot whose first step wasn't prefill-seeded!
                    if (sd.generated_tokens <= 1 && ss.dflash_pending_ingest == 0 &&
                        ss.dflash_staged_taps == 0 &&
                        !eng_.dflash_batch_slot_prefill_seeded(sd.slot_id)) {
                        eng_.dflash_batch_reset_slot(sd.slot_id);
                    }
                    const int pending = ss.dflash_pending_ingest;
                    const int cached_len = eng_.dflash_batch_slot_ctx_len(sd.slot_id);
                    df_in[b].anchor_tok      = sd.last_token;
                    df_in[b].kv_pos          = sd.kv_pos;
                    df_in[b].n_sync          = (pending > 0 && cached_len == sd.kv_pos - pending) ? pending : 0;
                    df_in[b].temperature     = sd.sampling.temperature;
                    df_in[b].rng_seed        = (sd.sampling.temperature > 0.0f) ? ss.rng() : 0ULL;
                    df_in[b].allow_shortlist = ss.allow_shortlist;
                    df_in[b].bias_token_id   = (sd.think_end_logit_bias > 0.0f) ? sd.think_end_token_id : -1;
                    df_in[b].bias_value      = sd.think_end_logit_bias;
                    df_in[b].ban_token_id    = (sd.ban_tool_calls && tok_.special().tool_calls >= 0)
                                                   ? tok_.special().tool_calls : -1;
                    if (sd.sampling.temperature > 0.0f) {
                        df_out[b].out_df_cand_ids   = df_cids.data() + static_cast<size_t>(b) * df_K * 32;
                        df_out[b].out_df_cand_probs = df_cprobs.data() + static_cast<size_t>(b) * df_K * 32;
                    }
                    if (sd.sampling.temperature > 0.0f || ss.tool_guard.active()) {
                        df_out[b].out_t_cand_ids    = t_cids.data() + static_cast<size_t>(b) * df_blk * 512;
                        df_out[b].out_t_cand_vals   = t_cvals.data() + static_cast<size_t>(b) * df_blk * 512;
                    }
                }

                const auto dfb_t0 = std::chrono::steady_clock::now();
                eng_.step_dflash_batch(B, df_blk, slot_arr, df_in, df_out);
                const float df_round_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - dfb_t0).count();

                int cgb_acc[kMaxDfB]  = {};
                int cgb_mver[kMaxDfB] = {};
                std::vector<std::pair<int32_t, float>> probs;
                if (any_stoch) probs.reserve(512);

                for (int b = 0; b < B; ++b) {
                    const auto& sd = active_slots[b];
                    auto& ss = slots_[sd.slot_id];
                    int32_t emitted[kMaxDfBlk] = {};
                    int n_acc = 0;

                    const bool in_tool_name = ss.tool_guard.active();
                    if (sd.force_close_think) {
                        emitted[0] = sd.think_end_token_id;
                        n_acc = 0;
                    } else if (in_tool_name) {
                        emitted[0] = pick_tool_name_token(
                            sd, ss, df_out[b].out_t_cand_ids, df_out[b].out_t_cand_vals);
                    } else if (sd.sampling.temperature <= 0.0f) {
                        while (n_acc < df_K && df_out[b].target_toks[n_acc] == df_out[b].verify_toks[n_acc + 1]) ++n_acc;
                        for (int i = 0; i < n_acc; ++i) emitted[i] = df_out[b].verify_toks[i + 1];
                        emitted[n_acc] = df_out[b].target_toks[n_acc];
                    } else {
                        const int32_t* b_df_ids   = df_out[b].out_df_cand_ids;
                        const float*   b_df_probs = df_out[b].out_df_cand_probs;
                        const int32_t* b_t_ids    = df_out[b].out_t_cand_ids;
                        const float*   b_t_vals   = df_out[b].out_t_cand_vals;
                        for (int i = 0; i < df_K; ++i) {
                            build_top512_probs(b_t_ids + i * 512, b_t_vals + i * 512, sd.sampling, probs);
                            int32_t chosen = 0;
                            if (spec_verify_stochastic_draft_k(
                                    probs, b_df_ids + i * 32, b_df_probs + i * 32,
                                    32, df_out[b].verify_toks[i + 1], ss.rng, chosen)) {
                                emitted[i] = df_out[b].verify_toks[i + 1];
                                n_acc = i + 1;
                            } else {
                                emitted[i] = chosen;
                                break;
                            }
                        }
                        if (n_acc == df_K) {
                            build_top512_probs(b_t_ids + df_K * 512, b_t_vals + df_K * 512, sd.sampling, probs);
                            emitted[df_K] = sample_from_probs(probs, ss.rng);
                        }
                    }

                    const int max_rem = effective_max_emit_tokens(sd);
                    int n_emit = std::min(n_acc + 1, max_rem);
                    for (int i = 0; i < n_emit; ++i) {
                        if (emitted[i] == eos_id) { n_emit = i + 1; break; }
                    }
                    n_emit = chonk::truncate_spec_emit_for_think_budget(
                        emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
                    n_emit = commit_tool_guard(sd, ss, emitted, n_emit);

                    ss.observe_content_hint(tok_, emitted, n_emit);
                    const bool think_closed_dfb = handle_think_end_transition(ss);
                    cgb_acc[b]  = n_emit - 1;
                    cgb_mver[b] = df_blk;
                    // A batched DFlash round never runs EAGLE-3 MTP, so ss.mtp_pos stays where it
                    // is: the pending ss.n_sync tokens are still consumed from there by MTP later.
                    ss.dflash_pending_ingest = n_emit;
                    ss.dflash_pending_batch  = true;
                    ss.dflash_staged_taps    = 0;
                    for (int i = 0; i < n_emit; ++i) {
                        ss.processed_tokens.push_back(df_out[b].verify_toks[i]);
                        ss.sync_toks[i] = emitted[i];
                        if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[i]);
                    }
                    eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
                    ss.n_sync = n_emit;
                    ss.last_hidden_row = n_emit - 1;
                    static const int batch_probe_sum_limit = env_int("SPARK_HYBRID_PROBE_SUM", 2);
                    if (!think_closed_dfb && !in_tool_name && (v11_df_router || ss.hybrid_ctrl.evict_prose_enabled || df_multistem_v12)) {
                        const bool hybrid_dflash = (df_hybrid_env && ss.use_mtp && eng_.options().load_mtp &&
                                                    mtp_depth_ >= 3 && eng_.options().v10_dyn_morph &&
                                                    sd.sampling.temperature <= 0.0f &&
                                                    eng_.options().spec_tree_nodes == 0 &&
                                                    !eng_.options().mtp_while &&
                                                    eng_.options().max_mtp_depth < 2);
                        if (hybrid_dflash || (df_multistem_v12 && ss.use_mtp && eng_.options().load_mtp)) {
                            ss.n_sync = n_emit;
                            for (int i = 0; i < n_emit; ++i) ss.sync_toks[i] = emitted[i];
                        }
                        ss.sync_to_hybrid_ctrl();
                        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                        ss.hybrid_ctrl.multistem_tree_enabled = df_multistem_v12;
                        ss.hybrid_ctrl.fixed_block = df_fixed_block;
                        ss.hybrid_ctrl.hybrid_dflash = hybrid_dflash;
                        ss.hybrid_ctrl.probe_sum_limit = batch_probe_sum_limit;
                        if (ss.hybrid_ctrl.state.dflash_total_rounds == 0 &&
                            !ss.hybrid_ctrl.state.prefer_dflash &&
                            (hybrid_dflash || (df_multistem_v12 && ss.use_mtp && eng_.options().load_mtp))) {
                            ss.hybrid_ctrl.state.prefer_dflash = true;
                        }
                        const auto& df_conf = df_out[b].conf;
                        const bool demote_df = ss.hybrid_ctrl.on_dflash_round(
                            n_acc, df_blk,
                            df_conf.e_acc, df_conf.tail_surv, df_conf.e_acc_proj15,
                            df_conf.top1_probs, df_conf.valid_len, df_round_ms);
                        ss.sync_from_hybrid_ctrl();
                        if (demote_df) {
                            // Honor batched demotion on the next routing loop: prefer_dflash is now
                            // false/cooldown active. Keep pending batch taps in the slot pool so a
                            // later C1 collapse can migrate them (or batch can resume cleanly).
                            ss.dflash_pending_batch = true;
                            ss.dflash_staged_taps = 0;
                        }
                    }

                    chonk::BatchStepOutput bo;
                    bo.slot_id          = sd.slot_id;
                    bo.token_id         = emitted[0];
                    bo.mtp_proposed     = in_tool_name ? 0 : df_K;
                    bo.mtp_accepted     = std::min(n_acc, n_emit - 1);
                    bo.num_extra_tokens = n_emit - 1;
                    for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
                    results[b] = bo;
                }
                eng_.commit_gdp_batch(B, slot_arr, cgb_acc, cgb_mver);
                return results;
            }
        }

        // Check if all active slots can run Batched 1-Graph MTP together (B = 1..batch_mtp_max_b, up to 16/32!)
        // V10.4: Single-source-of-truth k_draft + sync_stride shared with model.cu
        int max_batch_kv_pos = 0;
        for (int b = 0; b < B; ++b) {
            if (active_slots[b].kv_pos > max_batch_kv_pos) max_batch_kv_pos = active_slots[b].kv_pos;
        }
        const int base_k_draft = eng_.batch_mtp_k_draft(B, max_batch_kv_pos);
        const int max_mtp_b = std::max(1, std::min(eng_.options().batch_mtp_max_b, kMaxMtpB));
        // Wave 5E / V10.4: Dynamic Tail MTP Re-Promotion (also promotes slots that started C1 under DFlash2 when B grows to >= 2!)
        // Thinking-ON Bug #1 Fix: NEVER re-promote or wipe DFlash2 staged/pending taps at B==1 (single-slot force_close_think
        // routes to step_m1_batch(B=1) which preserves DFlash2 taps via cap_dflash_m1!).
        if (B <= max_mtp_b && mtp_depth_ >= 3 && eng_.options().load_mtp) {
            for (int b = 0; b < B; ++b) {
                const auto& sd = active_slots[b];
                auto& ss = slots_[sd.slot_id];
                if (B == 1 && (sd.force_close_think || ss.tool_guard.active())) continue;
                if (!ss.use_mtp && sd.slot_id < kMaxMtpB &&
                    (sd.sampling.max_tokens - sd.generated_tokens) >= 8 &&
                    sd.kv_pos + base_k_draft + 1 < eng_.options().max_seq_len) {
                    ss.use_mtp = true;
                    ss.mtp_accept_ema.reset();
                    if (B > 1) {
                        ss.dflash_pending_ingest = 0;
                        ss.dflash_staged_taps = 0;
                        ss.dflash_pending_batch = false;
                    }
                    ss.mtp_pos = 0;
                    ss.n_sync = 1;
                    ss.sync_toks[0] = sd.last_token;
                }
            }
        }
        bool all_mtp = (B <= max_mtp_b && mtp_depth_ >= 3 && eng_.options().load_mtp);
        if (B == 1 && (active_slots[0].force_close_think || slots_[active_slots[0].slot_id].tool_guard.active())) {
            // Single-slot force_close_think -> step_m1_batch(B=1) preserves DFlash2 taps via cap_dflash_m1!
            all_mtp = false;
        }
        for (int b = 0; b < B; ++b) {
            const auto& sd = active_slots[b];
            // V9 Wave A3: Keep force_close_think per-slot WITHOUT kicking B>1 batches out of step_mtp_batch!
            if (!slots_[sd.slot_id].use_mtp ||
                sd.kv_pos + base_k_draft + 1 >= eng_.options().max_seq_len) {
                all_mtp = false;
            }
        }

        if (!all_mtp) {
            // Batched M=1 decode (handles B=1..16 with per-slot Think-Guard logit bias & fast/TC LM head!)
            int32_t tok_ids[kMaxB] = {}, kv_pos[kMaxB] = {}, bias_tok[kMaxB], ban_tok[kMaxB], argmax_out[kMaxB] = {};
            float bias_val[kMaxB] = {};
            for (int i = 0; i < kMaxB; ++i) { bias_tok[i] = -1; ban_tok[i] = -1; }
            int32_t cand_ids[kMaxB * 512]; float cand_vals[kMaxB * 512];
            bool any_stoch = false;
            bool all_shortlist = true;
            int slot_arr[kMaxB] = {};
            for (int b = 0; b < B; ++b) {
                const auto& sd = active_slots[b];
                slot_arr[b] = sd.slot_id;
                tok_ids[b] = sd.last_token;
                kv_pos[b] = sd.kv_pos;
                bias_tok[b] = (sd.think_end_logit_bias > 0.0f) ? sd.think_end_token_id : -1;
                bias_val[b] = sd.think_end_logit_bias;
                ban_tok[b]  = (sd.ban_tool_calls && tok_.special().tool_calls >= 0) ? tok_.special().tool_calls : -1;
                if (sd.sampling.temperature > 0.0f || slots_[sd.slot_id].tool_guard.active()) any_stoch = true;
                if (!slots_[sd.slot_id].allow_shortlist) all_shortlist = false;
            }
            if (B == 1 && eng_.dflash_loaded()) {
                const auto& sd0 = active_slots[0];
                auto& ss0 = slots_[sd0.slot_id];
                if (ss0.dflash_staged_taps > 0 && !ss0.dflash_pending_batch &&
                    eng_.dflash_slot_ready(sd0.slot_id, sd0.kv_pos - ss0.dflash_pending_ingest - ss0.dflash_staged_taps)) {
                    eng_.dflash_flush_staged_taps(
                        sd0.slot_id, ss0.dflash_staged_taps,
                        sd0.kv_pos - ss0.dflash_pending_ingest - ss0.dflash_staged_taps);
                    ss0.dflash_staged_taps = 0;
                }
                if (ss0.dflash_pending_ingest > 0 && !ss0.dflash_pending_batch &&
                    eng_.dflash_slot_ready(sd0.slot_id, sd0.kv_pos - ss0.dflash_pending_ingest)) {
                    eng_.dflash_ingest_from_last_taps(
                        sd0.slot_id, ss0.dflash_pending_ingest, sd0.kv_pos - ss0.dflash_pending_ingest);
                    ss0.dflash_pending_ingest = 0;
                    ss0.dflash_pending_batch = false;
                }
            }
            eng_.step_m1_batch(B, slot_arr, tok_ids, kv_pos, bias_tok, bias_val, argmax_out,
                               any_stoch ? cand_ids : nullptr, any_stoch ? cand_vals : nullptr, all_shortlist, ban_tok);
            for (int b = 0; b < B; ++b) {
                const auto& sd = active_slots[b];
                auto& ss = slots_[sd.slot_id];
                chonk::BatchStepOutput bo;
                bo.slot_id = sd.slot_id;
                int32_t chosen = argmax_out[b];
                if (sd.force_close_think) {
                    chosen = sd.think_end_token_id;
                } else if (ss.tool_guard.active()) {
                    chosen = pick_tool_name_token(sd, ss, cand_ids + b * 512, cand_vals + b * 512);
                } else if (sd.sampling.temperature > 0.0f) {
                    std::vector<std::pair<int32_t, float>> probs;
                    build_top512_probs(cand_ids + b * 512, cand_vals + b * 512, sd.sampling, probs);
                    chosen = sample_from_probs(probs, ss.rng);
                }
                bo.token_id = chosen;
                commit_tool_guard(sd, ss, &chosen, 1);
                ss.observe_content_hint(tok_, &chosen, 1);
                const bool think_closed_m1 = handle_think_end_transition(ss);
                ss.processed_tokens.push_back(sd.last_token);
                ss.last_hidden_row = 0;
                if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(chosen);
                eng_.update_slot_draft_context(sd.slot_id, &chosen, 1);
                if (B == 1 && eng_.dflash_loaded() &&
                    eng_.dflash_slot_ready(sd.slot_id, sd.kv_pos - ss.dflash_staged_taps)) {
                    if (ss.dflash_staged_taps > 0) {
                        eng_.dflash_stage_last_taps(sd.slot_id, 1, ss.dflash_staged_taps, -1);
                        ss.dflash_staged_taps += 1;
                        if (think_closed_m1 || ss.dflash_staged_taps >= 512) {
                            eng_.dflash_flush_staged_taps(
                                sd.slot_id, ss.dflash_staged_taps, sd.kv_pos + 1 - ss.dflash_staged_taps);
                            ss.dflash_staged_taps = 0;
                        }
                    } else {
                        ss.dflash_pending_ingest = 1;
                        ss.dflash_pending_batch = false;
                    }
                }
                // Keep MTP alive on ALL slots! step_m1_batch updated d_slot_verify_hidden_[slot, 0],
                // so resetting sync_toks[0]=chosen resumes Batched 1-Graph MTP on the very next step!
                if (ss.use_mtp) {
                    ss.n_sync = 1;
                    ss.sync_toks[0] = chosen;
                }
                results[b] = bo;
            }
            return results;
        }

        // Per-slot acceptance-EMA adaptive MTP depth (opt-in): choose a uniform batch width
        // from active slot EMAs, clamped to engine limits and slot capacity.
        int adaptive_target_k = base_k_draft;
        if (B > 1 && eng_.options().block_mtp_adaptive) {
            float slot_emas[kMaxMtpB] = {};
            bool slot_valid[kMaxMtpB] = {};
            for (int b = 0; b < B; ++b) {
                const auto& ss = slots_[active_slots[b].slot_id];
                slot_emas[b] = ss.mtp_accept_ema.ema;
                slot_valid[b] = ss.mtp_accept_ema.valid;
            }
            const int max_k = eng_.batch_mtp_max_k(B);
            int k_adapt = chonk::choose_batched_mtp_k(
                slot_emas, slot_valid, B, base_k_draft, max_k, chonk::MtpAdaptiveConfig{});
            if (k_adapt > base_k_draft) {
                const int stride_c = eng_.batch_mtp_sync_stride(B, k_adapt);
                const int max_seq = eng_.options().max_seq_len;
                bool fits = true;
                for (int b = 0; b < B; ++b) {
                    const auto& sd = active_slots[b];
                    const auto& ss = slots_[sd.slot_id];
                    int mtp_pos_after = ss.mtp_pos;
                    int n_sync_after = ss.n_sync;
                    if (n_sync_after > stride_c) {
                        mtp_pos_after += n_sync_after;
                        n_sync_after = 0;
                    }
                    const int slen = std::min(stride_c, n_sync_after);
                    if (sd.kv_pos + k_adapt + 1 > max_seq ||
                        mtp_pos_after + slen + k_adapt > max_seq) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) k_adapt = base_k_draft;
            }
            adaptive_target_k = k_adapt;
        }

        // Per-slot suffix drafting for batched decode: mix suffix drafts with MTP drafts and
        // truncate all active slots to the uniform minimum draft length k.
        int k_draft = adaptive_target_k;
        int sync_stride = eng_.batch_mtp_sync_stride(B, k_draft);
        int suffix_len[kMaxB] = {};
        int32_t suffix_toks[kMaxB][chonk::kMaxBatchedDraftTokens] = {};
        chonk::BatchedSuffixPlan suffix_plan{};
        if (B > 1 && eng_.options().enable_prompt_lookup) {
            for (int b = 0; b < B; ++b) {
                const auto& sd = active_slots[b];
                auto& ss = slots_[sd.slot_id];
                if (sd.slot_id >= kMaxMtpB || sd.force_close_think || sd.think_end_logit_bias > 0.0f ||
                    ss.tool_guard.active()) continue;
                if (ss.sam.slot_sam().size() < 6) continue;
                const int max_rem = effective_max_emit_tokens(sd);
                const int target_k = std::min(adaptive_target_k, chonk::kMaxBatchedDraftTokens);
                if (max_rem - 1 < target_k) continue;
                const bool is_greedy = (sd.sampling.temperature <= 0.0f);
                const bool eagle_active = (ss.use_mtp && eng_.options().load_mtp && mtp_depth_ >= 3);
                static const int batched_sam_eagle_min_match = std::max(2, env_int("SPARK_SAM_MIN_MATCH", 8));
                static const int batched_sam_global_min_match = std::max(2, env_int("SPARK_SAM_GLOBAL_MIN_MATCH", 8));
                const int min_match = is_greedy ? (eagle_active ? batched_sam_eagle_min_match : 4) : 12;
                const int global_min_match = is_greedy ? (eagle_active ? batched_sam_global_min_match : 4) : 12;
                const chonk::SamDraft sdraft = ss.sam.propose_split(target_k, min_match, global_min_match);
                const int chosen_min_match = sdraft.from_global ? global_min_match : min_match;
                if (sdraft.match_len < chosen_min_match || sdraft.len < target_k) continue;
                const int len = target_k;
                suffix_len[b] = len;
                for (int k = 0; k < len; ++k) suffix_toks[b][k] = sdraft.tokens[k];
            }
            suffix_plan = chonk::plan_batched_suffix_drafts(suffix_len, B, adaptive_target_k);
            if (suffix_plan.any_suffix && suffix_plan.uniform_k >= 1) {
                k_draft = suffix_plan.uniform_k;
                sync_stride = eng_.batch_mtp_sync_stride(B, k_draft);
            }
        }

        // Fast Path 3: 1-Graph Fused Batched MTP across all B=1..8 concurrent slots!
        int slot_arr[kMaxMtpB] = {};
        chonk::BatchStepIn bin[kMaxMtpB];
        chonk::BatchStepOut bout[kMaxMtpB];
        int32_t cand_ids[kMaxMtpB][4 * 512];
        float   cand_vals[kMaxMtpB][4 * 512];
        for (int b = 0; b < B; ++b) {
            const auto& sd = active_slots[b];
            auto& ss = slots_[sd.slot_id];
            slot_arr[b] = sd.slot_id;
            // If slot transitioned from C1 dynamic MTP-8 / Prompt-Lookup or smaller B with n_sync > sync_stride,
            // flush-sync MTP cleanly and seed exact d0 + h_d0 into [slot, 0]!
            if (ss.n_sync > sync_stride) {
                bin[b].d0 = eng_.seed_slot_mtp_d0(sd.slot_id, ss.sync_toks, ss.n_sync, ss.mtp_pos);
                ss.mtp_pos += ss.n_sync;
                ss.n_sync = 0;
            }
            bin[b].next_tok = sd.last_token;
            bin[b].n_sync = ss.n_sync;
            for (int k = 0; k < ss.n_sync; ++k) bin[b].sync_toks[k] = ss.sync_toks[k];
            bin[b].kv_pos = sd.kv_pos;
            bin[b].mtp_pos = ss.mtp_pos;
            bin[b].temperature = sd.sampling.temperature;
            bin[b].min_p = sd.sampling.min_p;
            bin[b].allow_shortlist = ss.allow_shortlist;
            bin[b].bias_token_id = (sd.think_end_logit_bias > 0.0f) ? sd.think_end_token_id : -1;
            bin[b].bias_value = sd.think_end_logit_bias;
            bin[b].ban_token_id = (sd.ban_tool_calls && tok_.special().tool_calls >= 0) ? tok_.special().tool_calls : -1;
            bin[b].n_draft_override = 0;
            if (suffix_len[b] > 0) {
                std::memset(bin[b].draft_override, 0, sizeof(bin[b].draft_override));
                bin[b].n_draft_override = chonk::fill_batched_suffix_override(
                    bin[b].draft_override, suffix_toks[b], suffix_len[b], k_draft);
            }
            if (sd.sampling.temperature > 0.0f || ss.tool_guard.active()) {
                bout[b].out_cand_ids = cand_ids[b];
                bout[b].out_cand_vals = cand_vals[b];
            }
        }

        const bool need_k_override = suffix_plan.any_suffix || (k_draft != base_k_draft);
        eng_.step_mtp_batch(B, slot_arr, bin, bout, need_k_override ? k_draft : 0);

        int cgb_acc[kMaxMtpB] = {};
        int cgb_mver[kMaxMtpB] = {};
        for (int b = 0; b < B; ++b) {
            const auto& sd = active_slots[b];
            auto& ss = slots_[sd.slot_id];
            int32_t emitted[4] = {};
            int n_acc = 0;

            const bool in_tool_name = ss.tool_guard.active();
            if (sd.force_close_think) {
                // V9 Wave A3: Per-slot force_close_think override without kicking sibling slots out of MTP!
                emitted[0] = sd.think_end_token_id;
                n_acc = 0;
            } else if (in_tool_name) {
                emitted[0] = pick_tool_name_token(sd, ss, cand_ids[b], cand_vals[b]);
            } else if (sd.sampling.temperature <= 0.0f) {
                while (n_acc < k_draft && bout[b].target_toks[n_acc] == bout[b].verify_toks[n_acc + 1]) ++n_acc;
                for (int i = 0; i < n_acc; ++i) emitted[i] = bout[b].verify_toks[i + 1];
                emitted[n_acc] = bout[b].target_toks[n_acc];
            } else {
                // Exact Lossless Leviathan Rejection Sampling for deterministic drafts (q(d_i) = 1.0)
                std::vector<std::pair<int32_t, float>> probs;
                std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                for (int i = 0; i < k_draft; ++i) {
                    build_top512_probs(cand_ids[b] + i * 512, cand_vals[b] + i * 512, sd.sampling, probs);
                    int32_t dtok = bout[b].verify_toks[i + 1];
                    float pt = 0.0f;
                    for (const auto& kv : probs) { if (kv.first == dtok) { pt = kv.second; break; } }
                    if (udist(ss.rng) < pt) {
                        emitted[i] = dtok;
                        n_acc = i + 1;
                    } else {
                        // Sample from exact residual normalize(p_target - 1_{dtok})
                        std::vector<std::pair<int32_t, float>> res_p;
                        float rsum = 0.0f;
                        for (const auto& kv : probs) {
                            if (kv.first != dtok && kv.second > 0.0f) { res_p.push_back(kv); rsum += kv.second; }
                        }
                        if (rsum > 1e-12f) {
                            for (auto& kv : res_p) kv.second /= rsum;
                            emitted[i] = sample_from_probs(res_p, ss.rng);
                        } else {
                            emitted[i] = sample_from_probs(probs, ss.rng);
                        }
                        break;
                    }
                }
                if (n_acc == k_draft) {
                    build_top512_probs(cand_ids[b] + k_draft * 512, cand_vals[b] + k_draft * 512, sd.sampling, probs);
                    emitted[k_draft] = sample_from_probs(probs, ss.rng);
                }
            }

            // Clamp emitted count to remaining max_tokens and stop on EOS so GDP rollback matches scheduler 100%!
            const int max_rem = effective_max_emit_tokens(sd);
            int n_emit = std::min(n_acc + 1, max_rem);
            for (int i = 0; i < n_emit; ++i) {
                if (emitted[i] == eos_id) { n_emit = i + 1; break; }
            }
            n_emit = chonk::truncate_spec_emit_for_think_budget(
                emitted, n_emit, sd.think_start_token_id, sd.think_budget_on_start);
            n_emit = commit_tool_guard(sd, ss, emitted, n_emit);

            ss.observe_content_hint(tok_, emitted, n_emit);
            const bool think_closed_bmtp = handle_think_end_transition(ss);

            // Raw accepted/proposed is draft-quality signal: continuing rounds have
            // n_emit == n_acc + 1 (emitted and raw acceptance match); truncation only occurs on
            // terminal EOS/max_tokens rounds and force_close_think rounds are skipped above.
            if (eng_.options().block_mtp_adaptive && !sd.force_close_think && !in_tool_name && k_draft > 0 &&
                n_emit == n_acc + 1) {
                ss.mtp_accept_ema.update(static_cast<float>(n_acc) / static_cast<float>(k_draft));
            }
            cgb_acc[b]  = n_emit - 1;
            cgb_mver[b] = k_draft + 1;
            ss.mtp_pos += ss.n_sync;
            // Batched-MTP rounds drive the hybrid router like the C1 EAGLE round does, so a slot
            // demoted out of batched DFlash counts its cooldown down and can be re-promoted here.
            if (!think_closed_bmtp && !in_tool_name) {
                static const bool b_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
                static const int b_promote_min_acc = env_int("SPARK_HYBRID_PROMOTE_MIN_ACC", 8);
                static const int b_promote_streak = env_int("SPARK_HYBRID_PROMOTE_STREAK", 2);
                const bool b_json_promote = ss.content_hint.json_promote_pending;
                ss.content_hint.json_promote_pending = false;
                if (b_df_router || ss.hybrid_ctrl.evict_prose_enabled) {
                    ss.sync_to_hybrid_ctrl();
                    ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
                    ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
                    ss.hybrid_ctrl.promote_min_acc = b_promote_min_acc;
                    ss.hybrid_ctrl.promote_streak = b_promote_streak;
                    ss.hybrid_ctrl.on_eagle_round(n_acc, b_json_promote, 0.0f);
                    ss.sync_from_hybrid_ctrl();
                } else if (ss.dflash_cooldown > 0 && !b_json_promote) {
                    --ss.dflash_cooldown;
                    ss.eagle_high_streak = 0;
                } else if (b_json_promote) {
                    ss.prefer_dflash = true;
                    ss.dflash_json_burst = true;
                    ss.dflash_cooldown = 0;
                    ss.eagle_high_streak = 0;
                }
            }
            for (int i = 0; i < n_emit; ++i) {
                ss.processed_tokens.push_back(bout[b].verify_toks[i]);
                ss.sync_toks[i] = emitted[i];
                if (eng_.options().enable_prompt_lookup) ss.sam.feed_one(emitted[i]);
            }
            eng_.update_slot_draft_context(sd.slot_id, emitted, n_emit);
            ss.n_sync = n_emit;
            ss.last_hidden_row = n_emit - 1;

            chonk::BatchStepOutput bo;
            bo.slot_id = sd.slot_id;
            bo.token_id = emitted[0];
            bo.mtp_proposed = in_tool_name ? 0 : k_draft;
            bo.mtp_accepted = std::min(n_acc, n_emit - 1);
            bo.num_extra_tokens = n_emit - 1;
            for (int e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
            results[b] = bo;
        }
        // V9 Wave A2/A3: 1-Launch Batched GDP Commit across all B slots (replaces B sequential launches!)
        eng_.commit_gdp_batch(B, slot_arr, cgb_acc, cgb_mver);
        return results;
    }

    void free_slot(int32_t slot_id) override {
        if (slot_id < 0 || slot_id >= max_batch_) return;
        auto& ss = slots_[slot_id];
        if (eng_.options().enable_prompt_lookup && eng_.options().enable_global_sam && ss.processed_tokens.size() >= 16) {
            const size_t n = ss.processed_tokens.size();
            const size_t take = std::min<size_t>(n, 2048);
            chonk::HybridSuffixDrafter::feed_global(global_sam_, ss.processed_tokens.data() + (n - take), static_cast<int>(take));
        }
        const int proc_len = static_cast<int>(ss.processed_tokens.size());
        // Wave 5E (Specialist 5): Skip short end-of-gen snapshots under high concurrency (load_hint >= 4 && proc_len < 512)
        const bool skip_short_burst_snap = (load_hint_ >= 4 && proc_len < 512);
        if (ss.active && eng_.options().enable_prefix_cache && !skip_short_burst_snap &&
            proc_len >= 64 && proc_len == eng_.slot_seq_len(slot_id) && proc_len != ss.last_snapped_len) {
            if (eng_.save_prefix_snapshot_from_slot(
                    slot_id,
                    ss.cache_key(),
                    eng_.slot_verify_hidden_row(slot_id, ss.last_hidden_row),
                    false,
                    eng_.slot_verify_taps_row(slot_id, ss.last_hidden_row))) {
                ss.last_snapped_len = proc_len;
            }
        }
        ss.active = false;
        ss.processed_tokens.clear();
        ss.prompt_key.clear();
        ss.mtp_accept_ema.reset();
        ss.sam.reset();
        ss.tool_guard.reset();
        eng_.free_slot(slot_id);
    }

private:
    struct PromptImage {
        chonk::ImageDigest digest;
        std::vector<int32_t> positions; // indices of its [IMG] tokens in the expanded prompt
        chonk::EncodedImage enc;        // empty while the encoder has not run
    };

    struct DeviceEmbeds {
        __nv_bfloat16* ptr = nullptr;
        DeviceEmbeds() = default;
        DeviceEmbeds(const DeviceEmbeds&) = delete;
        DeviceEmbeds& operator=(const DeviceEmbeds&) = delete;
        ~DeviceEmbeds() { if (ptr) cudaFree(ptr); }
    };

    bool encode_image(const chonk::ImageAttachment& img, chonk::EncodedImage& enc, std::string& err,
                      bool& client_error) {
        client_error = false;
        std::string verr;
        bool ok = false;
        if (!img.data_base64.empty()) {
            const std::string uri = "data:" + (img.media_type.empty() ? std::string("image/png") : img.media_type) +
                                    ";base64," + img.data_base64;
            ok = vision_->encode_data_uri(uri, enc, eng_.stream(), &verr);
        } else if (!img.url.empty()) {
            ok = vision_->encode_data_uri(img.url, enc, eng_.stream(), &verr);
        }
        if (!ok) {
            err = "Vision encode failed: " + verr;
            client_error = chonk::image_error_is_client_input(verr);
        }
        return ok;
    }

    // Images seen before are expanded from their remembered layout, so a cached image is never encoded again.
    bool expand_images(const std::vector<int32_t>& prompt_ids, const std::vector<chonk::ImageAttachment>& images,
                       std::vector<int32_t>& eff_ids, std::vector<int32_t>& key_ids,
                       std::vector<PromptImage>& out, std::string& err, bool& client_error) {
        client_error = false;
        if (image_layouts_.size() > 1024) image_layouts_.clear();
        std::vector<const std::vector<int32_t>*> layouts;
        for (const auto& img : images) {
            PromptImage pi;
            pi.digest = chonk::digest_image(img.data_base64.empty() ? img.url : img.data_base64);
            auto it = image_layouts_.find(pi.digest);
            if (it == image_layouts_.end()) {
                if (!encode_image(img, pi.enc, err, client_error)) return false;
                it = image_layouts_.emplace(pi.digest, pi.enc.placeholder_tokens).first;
            }
            layouts.push_back(&it->second);
            out.push_back(std::move(pi));
        }

        const int32_t img_tok = tok_.special().img;
        const int32_t img_break = tok_.special().img_break;
        const int32_t img_end = tok_.special().img_end;
        size_t img_idx = 0;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] != img_tok || img_idx >= out.size()) {
                eff_ids.push_back(prompt_ids[i]);
                key_ids.push_back(prompt_ids[i]);
                continue;
            }
            // Skip any existing placeholder tokens up through img_end
            while (i + 1 < prompt_ids.size() && (prompt_ids[i + 1] == img_tok || prompt_ids[i + 1] == img_break ||
                                                 prompt_ids[i + 1] == img_end)) {
                ++i;
                if (prompt_ids[i] == img_end) break;
            }
            auto& pi = out[img_idx];
            for (int32_t pt : *layouts[img_idx]) {
                if (pt == img_tok) {
                    key_ids.push_back(chonk::image_key_token(pi.digest, static_cast<uint32_t>(pi.positions.size())));
                    pi.positions.push_back(static_cast<int32_t>(eff_ids.size()));
                } else {
                    key_ids.push_back(pt);
                }
                eff_ids.push_back(pt);
            }
            ++img_idx;
        }
        return true;
    }

    // Gather embeddings of all [IMG] tokens in [begin, end); `positions` are relative to `begin`.
    bool collect_image_embeds(std::vector<PromptImage>& imgs, const std::vector<chonk::ImageAttachment>& images,
                              int begin, int end, DeviceEmbeds& out, std::vector<int32_t>& positions,
                              std::string& err, bool& client_error) {
        client_error = false;
        struct Range { size_t img; size_t first; size_t count; };
        std::vector<Range> ranges;
        for (size_t i = 0; i < imgs.size(); ++i) {
            const auto& p = imgs[i].positions;
            const size_t lo = std::lower_bound(p.begin(), p.end(), begin) - p.begin();
            const size_t hi = std::lower_bound(p.begin(), p.end(), end) - p.begin();
            if (lo == hi) continue;
            if (imgs[i].enc.d_embeds == nullptr && !encode_image(images[i], imgs[i].enc, err, client_error)) return false;
            if (static_cast<size_t>(imgs[i].enc.n_tokens) != p.size()) {
                err = "Vision encode failed: image layout mismatch";
                return false;
            }
            ranges.push_back({i, lo, hi - lo});
            for (size_t k = lo; k < hi; ++k) positions.push_back(p[k] - begin);
        }
        if (positions.empty()) return true;

        const size_t row = static_cast<size_t>(eng_.config().dim) * sizeof(__nv_bfloat16);
        if (cudaMalloc(&out.ptr, positions.size() * row) != cudaSuccess) {
            err = "Out of GPU memory for image embeddings";
            return false;
        }
        size_t off = 0;
        for (const auto& r : ranges) {
            cudaMemcpyAsync(reinterpret_cast<char*>(out.ptr) + off * row,
                            reinterpret_cast<const char*>(imgs[r.img].enc.d_embeds) + r.first * row,
                            r.count * row, cudaMemcpyDeviceToDevice, eng_.stream());
            off += r.count;
        }
        return true;
    }

    std::map<chonk::ImageDigest, std::vector<int32_t>> image_layouts_;

    struct SlotRunState {
        bool active = false;
        bool use_mtp = false;
        bool allow_shortlist = true;
        int mtp_pos = 0;
        int peagle3_ctx_len = 0;
        int dflash_pending_ingest = 0;
        int dflash_staged_taps = 0;
        bool dflash_pending_batch = false; // pending taps live in the per-slot batch pool
        int dflash_cur_block = 8;
        float dflash_ema_acc = 4.0f;
        float eagle_ema_acc = 2.5f;
        bool prefer_dflash = false;
        int eagle_high_streak = 0;
        int dflash_low_streak = 0;
        int dflash_marginal_streak = 0;
        int dflash_probe_rounds = 0;
        int dflash_probe_acc = 0;
        int dflash_rounds_in_burst = 0;
        int dflash_total_rounds = 0;
        int dflash_cooldown = 0;
        int n_sync = 0;
        int last_hidden_row = 0;
        int last_snapped_len = 0;
        int chunk_initial_cached = 0;
        bool chunk_mtp_cache_valid = false;
        bool dflash_json_burst = false;
        chonk::ContentHintState content_hint;
        chonk::ToolNameGuard tool_guard;
        chonk::HybridDrafterController hybrid_ctrl;
        chonk::MtpAcceptanceEma mtp_accept_ema;
        int32_t sync_toks[chonk::NemoChonkEngine::kMaxVerifySlots] = {};
        std::vector<int32_t> processed_tokens;
        std::vector<int32_t> prompt_key; // cache key of a prompt with images (empty: the tokens are the key)
        chonk::HybridSuffixDrafter sam{chonk::SuffixAutomaton::kDefaultMaxTokens};
        std::mt19937_64 rng;

        void sync_to_hybrid_ctrl() {
            auto& dst = hybrid_ctrl.state;
            dst.prefer_dflash          = prefer_dflash;
            dst.dflash_cur_block       = dflash_cur_block;
            dst.dflash_ema_acc         = dflash_ema_acc;
            dst.eagle_ema_acc          = eagle_ema_acc;
            dst.dflash_cooldown        = dflash_cooldown;
            dst.dflash_low_streak      = dflash_low_streak;
            dst.dflash_marginal_streak = dflash_marginal_streak;
            dst.dflash_rounds_in_burst = dflash_rounds_in_burst;
            dst.dflash_total_rounds    = dflash_total_rounds;
            dst.eagle_high_streak      = eagle_high_streak;
            dst.dflash_probe_rounds    = dflash_probe_rounds;
            dst.dflash_probe_acc       = dflash_probe_acc;
            dst.dflash_json_burst      = dflash_json_burst;
        }

        void sync_from_hybrid_ctrl() {
            const auto& dst = hybrid_ctrl.state;
            prefer_dflash          = dst.prefer_dflash;
            dflash_cur_block       = dst.dflash_cur_block;
            dflash_ema_acc         = dst.dflash_ema_acc;
            eagle_ema_acc          = dst.eagle_ema_acc;
            dflash_cooldown        = dst.dflash_cooldown;
            dflash_low_streak      = dst.dflash_low_streak;
            dflash_marginal_streak = dst.dflash_marginal_streak;
            dflash_rounds_in_burst = dst.dflash_rounds_in_burst;
            dflash_total_rounds    = dst.dflash_total_rounds;
            eagle_high_streak      = dst.eagle_high_streak;
            dflash_probe_rounds    = dst.dflash_probe_rounds;
            dflash_probe_acc       = dst.dflash_probe_acc;
            dflash_json_burst      = dst.dflash_json_burst;
        }

        void observe_content_hint(const chonk::TekkenTokenizer& tok, const int32_t* emitted, int n_emit) {
            content_hint.observe(tok.special().think_end, emitted, n_emit,
                                 [&](int32_t tk) { return tok.decode(&tk, 1, true); });
        }

        void reset_fields() {
            active = false;
            tool_guard.reset();
            use_mtp = false;
            allow_shortlist = true;
            mtp_pos = 0;
            peagle3_ctx_len = 0;
            dflash_pending_ingest = 0;
            dflash_staged_taps = 0;
            dflash_pending_batch = false;
            static const bool v11_df_router = env_bool("SPARK_V11_DFLASH_ROUTER", true);
            static const bool df_start_on = env_bool("SPARK_HYBRID_START_DFLASH", false);
            hybrid_ctrl.configure_from_env(16);
            hybrid_ctrl.reset(df_start_on, 16);
            if (hybrid_ctrl.evict_prose_enabled) {
                sync_from_hybrid_ctrl();
            } else {
                dflash_cur_block = df_start_on ? 16 : 8;
                dflash_ema_acc = df_start_on ? (v11_df_router ? 6.5f : 5.5f) : (v11_df_router ? 4.0f : 3.5f);
                eagle_ema_acc = v11_df_router ? 2.5f : 2.0f;
                prefer_dflash = df_start_on;
                eagle_high_streak = 0;
                dflash_low_streak = 0;
                dflash_marginal_streak = 0;
                dflash_probe_rounds = df_start_on ? 3 : 0;
                dflash_probe_acc = 0;
                dflash_rounds_in_burst = 0;
                dflash_total_rounds = 0;
                dflash_cooldown = 0;
                dflash_json_burst = false;
                sync_to_hybrid_ctrl();
            }
            n_sync = 0;
            last_hidden_row = 0;
            last_snapped_len = 0;
            chunk_initial_cached = 0;
            chunk_mtp_cache_valid = false;
            dflash_json_burst = false;
            content_hint.reset();
            mtp_accept_ema.reset();
            std::memset(sync_toks, 0, sizeof(sync_toks));
            processed_tokens.clear();
            prompt_key.clear();
            sam.reset();
        }

        std::vector<int32_t> cache_key() const {
            std::vector<int32_t> key = processed_tokens;
            std::copy(prompt_key.begin(), prompt_key.end(), key.begin());
            return key;
        }
    };

    int commit_tool_guard(const chonk::SlotDescriptor& sd, SlotRunState& ss, const int32_t* emitted, int n_emit) {
        if (!sd.sampling.tool_names) return n_emit;
        const auto& sp = tok_.special();
        return ss.tool_guard.commit_round(
            emitted, n_emit, sd.sampling.tool_names, sp.tool_calls, sp.args,
            [&](int32_t id) { return tok_.token_bytes(id, true); });
    }

    // Next token inside a [TOOL_CALLS]..[ARGS] span. The request's own sample is kept when it fits a
    // declared name; otherwise the most likely fitting token is used. Resampling the fitting tail
    // at temperature instead would inflate unlikely names exactly when the model has drifted, and
    // turn a rejectable call into a valid call of the wrong tool.
    int32_t pick_tool_name_token(const chonk::SlotDescriptor& sd, SlotRunState& ss,
                                 const int32_t* ids, const float* vals) {
        const auto& sp = tok_.special();
        auto piece_of = [&](int32_t id) { return tok_.token_bytes(id, true); };
        int32_t own = ids[std::max_element(vals, vals + 512) - vals];
        if (sd.sampling.temperature > 0.0f) {
            std::vector<std::pair<int32_t, float>> probs;
            build_top512_probs(ids, vals, sd.sampling, probs);
            own = sample_from_probs(probs, ss.rng);
        }
        if (ss.tool_guard.allows(own, piece_of(own), sp.args)) return own;
        if (!ss.tool_guard.may_redirect()) return own; // releases the guard
        const int32_t best = ss.tool_guard.best(ids, vals, 512, sp.args, piece_of);
        if (best >= 0) return best;
        // No candidate fits. With one name left the continuation is known; otherwise keep the
        // model's own token, which releases the guard.
        std::string rest;
        if (ss.tool_guard.unique_remainder(rest)) {
            if (rest.empty()) return sp.args;
            std::vector<int32_t> enc;
            tok_.encode_into(rest, enc);
            if (!enc.empty()) return enc[0];
        }
        return own;
    }

    bool handle_think_end_transition(SlotRunState& ss) const {
        if (!ss.content_hint.consume_think_just_closed()) return false;
        if (!eng_.dflash_loaded()) return false;
        ss.sync_to_hybrid_ctrl();
        ss.hybrid_ctrl.df_B_cfg = eng_.dflash_block_size();
        ss.hybrid_ctrl.evict_cfg.max_b = eng_.dflash_block_size();
        const bool switched = ss.hybrid_ctrl.on_think_end();
        ss.sync_from_hybrid_ctrl();
        return switched;
    }

    void init_content_hint_after_prefill(SlotRunState& ss,
                                         const std::vector<int32_t>& prompt_toks,
                                         int32_t first_tok,
                                         const chonk::SamplingParams& sampling) const {
        const bool prompt_ends_with_think =
            !prompt_toks.empty() && prompt_toks.back() == tok_.special().think;
        if (!prompt_ends_with_think && first_tok != tok_.special().think) {
            ss.content_hint.mark_forced_think_close();
        }
        ss.observe_content_hint(tok_, &first_tok, 1);
        static const bool df_hybrid_env = env_bool("SPARK_HYBRID_DFLASH", true);
        static const bool v13_hybrid_stoch_init = env_bool("SPARK_V13_HYBRID_STOCH", true);
        const bool stoch_init_ok = (sampling.temperature > 0.0f && v13_hybrid_stoch_init &&
                                    eng_.options().use_gpu_leviathan && !eng_.options().bushy_tree5 &&
                                    (eng_.options().spec_tree_nodes >= 5 || eng_.options().mtp_morph || default_stoch_tree5_));
        const bool hybrid_dflash = (df_hybrid_env && ss.use_mtp && eng_.options().load_mtp &&
                                    mtp_depth_ >= 3 && eng_.options().v10_dyn_morph &&
                                    (sampling.temperature <= 0.0f || stoch_init_ok) &&
                                    eng_.options().spec_tree_nodes == 0 && !eng_.options().mtp_while &&
                                    eng_.options().max_mtp_depth < 2);
        if (ss.content_hint.json_promote_pending && hybrid_dflash && eng_.dflash_loaded()) {
            ss.prefer_dflash = true;
            ss.dflash_cur_block = eng_.dflash_block_size();
            ss.dflash_ema_acc = 6.5f;
            ss.dflash_probe_rounds = ss.hybrid_ctrl.evict_prose_enabled ? 0 : 3;
            ss.dflash_probe_acc = 0;
            ss.dflash_json_burst = true;
            ss.dflash_cooldown = 0;
            ss.eagle_high_streak = 0;
            ss.dflash_low_streak = 0;
            ss.dflash_marginal_streak = 0;
            ss.dflash_rounds_in_burst = 0;
            ss.sync_to_hybrid_ctrl();
            ss.content_hint.json_promote_pending = false;
        }
    }

    chonk::NemoChonkEngine& eng_;
    chonk::PixtralVisionEncoder* vision_;
    const chonk::TekkenTokenizer& tok_;
    int max_batch_;
    int mtp_depth_;
    bool default_stoch_tree5_ = false;
    int32_t load_hint_ = 1;
    chonk::SuffixAutomaton global_sam_{chonk::SuffixAutomaton::kDefaultMaxTokens};
    SlotRunState slots_[chonk::NemoChonkEngine::kMaxBatchSlots];
};

int main(int argc, char** argv) {
    std::string model_dir;
    std::string golden_dir;
    std::string vision_img_path;
    std::string vision_golden_bin;
    std::string eval_kl_corpus_jsonl;
    std::string eval_kl_logp_path;
    bool eval_kl_write_ref = false;
    std::string dump_teacher_3tap_tokens;
    std::string dump_teacher_3tap_out;
    std::string dump_dflash2_5tap_tokens;
    std::string dump_dflash2_5tap_out;
    int dump_dflash2_topk = 0;
    std::string prompt_text;
    std::vector<int32_t> prompt_ids;
    int max_tokens = 64;
    int mtp_depth = 0;
    bool set_mtp = false;
    bool set_max_seq = false;
    int max_batch = 4;
    float temperature = 0.0f;
    bool serve_mode = false;
    bool enable_stream_telemetry = false;
    bool profile_mode = false;
    bool profile_prefill_mode = false;
    bool use_draft_shortlist = true;
    bool enable_vision = true;
    bool enable_think_guard = true;
    float zh_tw_bias = 0.0f;
    std::string host = "0.0.0.0";
    int port = 8091;
    std::string model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    std::string metrics_namespace = "spark_cu";
    bool metrics_model_label = false;
    std::string api_key = []() {
        const char* e = std::getenv("SPARK_API_KEY");
        return (e != nullptr) ? std::string(e) : std::string();
    }();
    chonk::EngineOptions opts;
    std::vector<std::string> reordered_args_storage;
    std::vector<char*> reordered_argv_storage;
    bool set_fast_lm = false, val_fast_lm = false;
    bool set_max_mtp = false; int val_max_mtp = 0;
    bool set_mtp_conf = false; float val_mtp_conf = 0.38f;
    bool set_prompt_lookup = false, val_prompt_lookup = false;
    bool set_moe_k_min = false; int val_moe_k_min = 10;
    bool set_moe_mass = false; float val_moe_mass = 1.0f;
    bool set_moe_tail = false; float val_moe_tail = 0.090f;
    bool set_moe_k_sched = false; int val_moe_k_sched = 0;
    bool set_quant_moe = false; chonk::MoeQuantMode val_quant_moe = chonk::MoeQuantMode::Mxfp4;
    bool set_moe_file = false; std::string val_moe_file;
    bool set_nonmoe_file = false; std::string val_nonmoe_file;
    bool set_keep_mxfp4_pf = false; bool val_keep_mxfp4_pf = true;
    bool set_quant_gdp = false; chonk::WeightDType val_quant_gdp = chonk::WeightDType::BF16;
    bool set_quant_dsa = false; chonk::WeightDType val_quant_dsa = chonk::WeightDType::BF16;
    bool set_quant_shared = false; chonk::WeightDType val_quant_shared = chonk::WeightDType::BF16;
    bool set_quant_dense = false; chonk::WeightDType val_quant_dense = chonk::WeightDType::BF16;
    bool set_quant_latent = false; chonk::WeightDType val_quant_latent = chonk::WeightDType::BF16;
    bool set_quant_lm = false; chonk::WeightDType val_quant_lm = chonk::WeightDType::BF16;
    bool set_quant_router = false; chonk::WeightDType val_quant_router = chonk::WeightDType::BF16;
    bool set_quant_mtp = false; chonk::WeightDType val_quant_mtp = chonk::WeightDType::BF16;
    bool set_mtp_moe_k = false; int val_mtp_moe_k = 10;
    bool set_mtp_moe_quant = false; chonk::MoeQuantMode val_mtp_moe_quant = chonk::MoeQuantMode::Mxfp4;
    bool set_mtp_fp8_kv = false; bool val_mtp_fp8_kv = false;
    bool set_dual_stream_moe = false; bool val_dual_stream_moe = false;
    bool set_mxfp4_s2 = false; bool val_mxfp4_s2 = false;
    bool set_sym_int4 = false; bool val_sym_int4 = false;
    bool set_draft_vocab = false; int val_draft_vocab = 0;
    bool set_spec_tree = false; int val_spec_tree = 0;
    bool set_dflash_dir = false; std::string val_dflash_dir;
    bool set_dflash_block = false; int val_dflash_block = 8;
    bool set_quant_dflash = false; chonk::WeightDType val_quant_dflash = chonk::WeightDType::INT4;
    bool set_eagle3_mtp = false; std::string val_eagle3_mtp;
    // V8 CLI overrides (preserved across --preset!)
    bool set_sparse_w2 = false; bool val_sparse_w2 = false;
    bool set_relu2_tau = false; float val_relu2_tau = 0.0f;
    bool set_gdp_v8 = false; bool val_gdp_v8 = false;
    bool set_pdl = false; bool val_pdl = false;
    bool set_prefill_v8 = false; bool val_prefill_v8 = false;
    bool set_dsa_v8 = false; bool val_dsa_v8 = false;
    bool set_vmm_kv = false; bool val_vmm_kv = false;
    bool set_vision_fp8 = false; bool val_vision_fp8 = false;
    bool set_keep_gdp_wo_fp8 = false; bool val_keep_gdp_wo_fp8 = false;
    bool set_keep_last_dense_fp8 = false; bool val_keep_last_dense_fp8 = false;
    bool set_mtp_kv_refresh = false; bool val_mtp_kv_refresh = false;
    bool set_gpu_leviathan = false; bool val_gpu_leviathan = false;
    // V9 CLI overrides (preserved across --preset!)
    bool set_w1_spec_c = false; float val_w1_spec_c = 0.0f;
    bool set_w1_spec_tau = false; float val_w1_spec_tau = 0.0f;
    bool set_w1_spec_r1 = false; bool val_w1_spec_r1 = false;
    bool set_w1_spec_hfile = false; std::string val_w1_spec_hfile;
    bool set_v9_kl_arb = false; bool val_v9_kl_arb = false;
    bool set_v9_wo_topk = false; int val_v9_wo_topk = 8;
    bool set_v9_sh_w2_fp8 = false; bool val_v9_sh_w2_fp8 = true;
    bool set_moe_ratio = false; float val_moe_ratio = 0.0f;
    bool set_gdp_fp8 = false; bool val_gdp_fp8 = false;
    bool set_fuse_onorm = false; bool val_fuse_onorm = false;
    bool set_w2_cluster4 = false; bool val_w2_cluster4 = false;
    bool set_w2_mlp768 = false; bool val_w2_mlp768 = false;
    bool set_mtp_morph = false; bool val_mtp_morph = false;
    bool set_mtp_morph_tau = false; float val_mtp_morph_tau = 0.437f;
    bool set_mtp_while = false; bool val_mtp_while = false;
    bool set_peagle3 = false; std::string val_peagle3;
    // V10 CLI overrides (preserved across --preset!)
    bool set_w1_bp_c = false; float val_w1_bp_c = 0.0f;
    bool set_w1_bp_csign = false; float val_w1_bp_csign = 0.0f;
    bool set_w1_bp_inplace = false; bool val_w1_bp_inplace = false;
    bool set_gdp_fp16 = false; bool val_gdp_fp16 = false;
    bool set_shared_w2_v10 = false; bool val_shared_w2_v10 = false;
    bool set_w2_mlp768_det = false; bool val_w2_mlp768_det = false;
    bool set_bushy_tree5 = false; bool val_bushy_tree5 = false;
    bool set_bushy_draft_inv_t = false; float val_bushy_draft_inv_t = 0.0f;
    bool set_dosa_v10 = false; bool val_dosa_v10 = false;
    bool set_prefill_sp24 = false; bool val_prefill_sp24 = false;
    bool set_dflash_v10 = false; std::string val_dflash_v10;
    bool set_batch_mtp_max_b = false; int val_batch_mtp_max_b = 8;
    bool set_block_mtp_adaptive = false; bool val_block_mtp_adaptive = false;
    bool set_qtip_eora_w1 = false; std::string val_qtip_eora_w1;
    bool set_qtip_eora_c = false; float val_qtip_eora_c = 0.45f;
    bool set_fitq_eora = false; std::string val_fitq_eora;
    bool set_fitq_c = false; float val_fitq_c = 0.45f;
    bool set_fitq_nonmoe = false; bool val_fitq_nonmoe = true;
    bool set_fitq_w1 = false; bool val_fitq_w1 = true;
    bool set_fitq_w2 = false; bool val_fitq_w2 = true;
    bool set_fitq_max_m = false; int val_fitq_max_m = 16;
    bool set_v10_turbo_adaptive = false; bool val_v10_turbo_adaptive = false;
    bool set_v10_dyn_morph = false; bool val_v10_dyn_morph = false;
    bool set_v10_dyn_morph_c11 = false; bool val_v10_dyn_morph_c11 = true;
    bool set_global_sam = false; bool val_global_sam = true;
    bool set_stoch_draft_t_scale = false; float val_stoch_draft_t_scale = 0.80f;
    bool set_v11_pf_wht16_shadows = false; bool val_v11_pf_wht16_shadows = false;
    bool set_sam_tree_v12 = false; bool val_sam_tree_v12 = false;
    bool set_gdp_pingpong_swap_v12 = false; bool val_gdp_pingpong_swap_v12 = false;
    bool set_c1_l2_persist_mib = false; int val_c1_l2_persist_mib = 0;
    bool canonical_tools = false; bool set_canonical_tools = false;

    // Apply --preset before all other flags regardless of argument order. Validate every
    // preset name up front and move only the final preset pair to the front (last wins).
    {
        int last_preset = -1;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--preset" && i + 1 < argc) {
                try {
                    (void)chonk::EngineOptions::from_preset(argv[i + 1]);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ERROR: %s\n", e.what());
                    return 1;
                }
                last_preset = i;
                ++i;
            }
        }
        if (last_preset > 0) {
            std::vector<std::string> reordered;
            reordered.reserve(static_cast<size_t>(argc) + 1);
            reordered.emplace_back(argv[0]);
            reordered.emplace_back("--preset");
            reordered.emplace_back(argv[last_preset + 1]);
            for (int i = 1; i < argc; ++i) {
                if (i == last_preset || i == last_preset + 1) continue;
                if (std::string_view(argv[i]) == "--preset" && i + 1 < argc) { ++i; continue; }
                reordered.emplace_back(argv[i]);
            }
            reordered_args_storage = std::move(reordered);
            reordered_argv_storage.clear();
            reordered_argv_storage.reserve(reordered_args_storage.size() + 1);
            for (auto& arg : reordered_args_storage) reordered_argv_storage.push_back(arg.data());
            reordered_argv_storage.push_back(nullptr);
            argc = static_cast<int>(reordered_args_storage.size());
            argv = reordered_argv_storage.data();
        }
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--verify-golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--verify-vision" && i + 2 < argc) { vision_img_path = argv[++i]; vision_golden_bin = argv[++i]; }
        else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids = parse_csv_ints(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) { mtp_depth = std::stoi(argv[++i]); set_mtp = true; }
        else if (a == "--batch-mtp" && i + 1 < argc) {
            int bm = std::stoi(argv[++i]);
            if (bm >= 4) {
                opts.batch_mtp_max_b = std::min(bm, chonk::NemoChonkEngine::kMaxMtpBatchSlots);
                set_batch_mtp_max_b = true;
                val_batch_mtp_max_b = opts.batch_mtp_max_b;
            } else {
                opts.batch_mtp_depth = bm;
            }
        }
        else if (a == "--batch-mtp-max-b" && i + 1 < argc) {
            opts.batch_mtp_max_b = std::max(1, std::min(std::stoi(argv[++i]), chonk::NemoChonkEngine::kMaxMtpBatchSlots));
            set_batch_mtp_max_b = true;
            val_batch_mtp_max_b = opts.batch_mtp_max_b;
        }
        else if (a == "--max-batch" && i + 1 < argc) max_batch = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) { opts.max_seq_len = std::stoi(argv[++i]); set_max_seq = true; }
        else if (a == "--kv-tokens" && i + 1 < argc) opts.kv_pool_tokens = std::stoi(argv[++i]);
        else if (a == "--draft-vocab" && i + 1 < argc) { opts.draft_vocab_size = std::stoi(argv[++i]); set_draft_vocab = true; val_draft_vocab = opts.draft_vocab_size; }
        else if (a == "--preset" && i + 1 < argc) {
            int saved_max_seq = opts.max_seq_len;
            int saved_kv = opts.kv_pool_tokens;
            int saved_bmtp = opts.batch_mtp_depth;
            const std::string preset_name = argv[++i];
            opts = chonk::EngineOptions::from_preset(preset_name);
            if (preset_name == "v10-lossless" || preset_name == "v10-exact" ||
                preset_name == "v10-crown" || preset_name == "v10-lossless-turbo" ||
                preset_name == "v10-turbo" || preset_name == "v10-fitq-turbo" ||
                preset_name == "v11-lossless" || preset_name == "v11-crown" || preset_name == "v11-turbo" ||
                preset_name == "v12-lossless" || preset_name == "v12-crown" || preset_name == "v12-turbo") {
                // Wave 2C: v9 depth-3 Tree-5 (0->a0->a1->a2, 0->b0, max_emitted=4, draft_top_p=1.0)
                // beats Bushy Tree-5 (max_emitted=3) on eagle3_v9_stock_20k at T=1.0 top_p=0.95;
                // keep --bushy-tree5 opt-in for high-entropy T>=1.0 top_p=1.0!
                opts.bushy_tree5 = false;
            }
            if (preset_name == "v12-lossless" || preset_name == "v12-crown" || preset_name == "v12-turbo") {
                // Bake proven V12 silicon winners natively (overwrite=0 so explicit user env vars always win!)
                setenv("SPARK_V11_PF_DSA_DROP_NORM", "1", 0);
                setenv("SPARK_V11_PF_FUSED_GDP_BD", "2", 0);
                setenv("SPARK_V11_PF_WHT16_SHW2", "0", 0);
                setenv("SPARK_V12_DOSA_BALL", "0", 0);
                setenv("SPARK_V11_DFLASH_FC_NV4", "1", 0);
                setenv("SPARK_V11_DFLASH_FP8_KV", "1", 0);
                // v12.1-crown enables PA-MoE-Spec for T>=8 (SPARK_V12_PA_MIN_T=8 default):
                // T<=7 (EAGLE-3, lean B=4/6 Prose/Thinking-ON) stays 100% exact k=10 + unbroken 28L fused dedup PDL,
                // while B=8/12/16 unlocks 148+ tok/s Decode GM and 196/200 (98.0%) GSM8K-200!
                setenv("SPARK_V12_PA_MOE_SPEC", (preset_name == "v12-crown" || preset_name == "v12-turbo") ? "1" : "0", 0);
                setenv("SPARK_V12_PA_MIN_T", "8", 0);
                setenv("SPARK_V12_EVICT_DFLASH", (preset_name == "v12-crown" || preset_name == "v12-turbo") ? "1" : "0", 0);
            }
            if (set_max_seq) opts.max_seq_len = saved_max_seq;
            if (saved_kv != 0) opts.kv_pool_tokens = saved_kv;
            if (set_draft_vocab) opts.draft_vocab_size = val_draft_vocab;
            if (saved_bmtp != 2) opts.batch_mtp_depth = saved_bmtp;
            if (set_fast_lm) opts.fast_lm_head = val_fast_lm;
            if (set_max_mtp) opts.max_mtp_depth = val_max_mtp;
            if (set_mtp_conf) opts.mtp_conf_thresh = val_mtp_conf;
            if (set_prompt_lookup) opts.enable_prompt_lookup = val_prompt_lookup;
            if (set_moe_k_min) opts.moe_k_min = val_moe_k_min;
            if (set_moe_mass) opts.moe_mass_thresh = val_moe_mass;
            if (set_moe_tail) opts.moe_tail_thresh = val_moe_tail;
            if (set_moe_k_sched) opts.moe_k_schedule = val_moe_k_sched;
            if (set_quant_moe) opts.quant_moe = val_quant_moe;
            if (set_moe_file) { opts.moe_wht64_file = val_moe_file; opts.quant_moe = chonk::MoeQuantMode::Wht64File; }
            if (set_nonmoe_file) opts.nonmoe_wht64_file = val_nonmoe_file;
            if (set_keep_mxfp4_pf) opts.keep_mxfp4_prefill = val_keep_mxfp4_pf;
            if (set_quant_gdp) opts.quant_gdp = val_quant_gdp;
            if (set_quant_dsa) opts.quant_dsa = val_quant_dsa;
            if (set_quant_shared) opts.quant_shared = val_quant_shared;
            if (set_quant_dense) opts.quant_dense = val_quant_dense;
            if (set_quant_latent) opts.quant_latent = val_quant_latent;
            if (set_quant_lm) opts.quant_lm_head = val_quant_lm;
            if (set_quant_router) opts.quant_router = val_quant_router;
            if (set_quant_mtp) opts.quant_mtp = val_quant_mtp;
            if (set_mtp_moe_k) opts.mtp_moe_k = val_mtp_moe_k;
            if (set_mtp_moe_quant) opts.mtp_moe_quant = val_mtp_moe_quant;
            if (set_mtp_fp8_kv) opts.mtp_fp8_kv = val_mtp_fp8_kv;
            if (set_dual_stream_moe) opts.dual_stream_moe = val_dual_stream_moe;
            if (set_mxfp4_s2) opts.use_mxfp4_s2 = val_mxfp4_s2;
            if (set_sym_int4) opts.sym_int4 = val_sym_int4;
            if (set_spec_tree) opts.spec_tree_nodes = val_spec_tree;
            if (set_dflash_dir) opts.dflash_dir = val_dflash_dir;
            if (set_dflash_block) opts.dflash_block_size = val_dflash_block;
            if (set_quant_dflash) opts.quant_dflash = val_quant_dflash;
            if (set_eagle3_mtp) opts.eagle3_mtp_patch = val_eagle3_mtp;
            if (set_sparse_w2) opts.use_sparse_w2 = val_sparse_w2;
            if (set_relu2_tau) opts.relu2_tau = val_relu2_tau;
            if (set_gdp_v8) opts.use_gdp_v8 = val_gdp_v8;
            if (set_pdl) opts.enable_pdl = val_pdl;
            if (set_prefill_v8) opts.use_prefill_v8 = val_prefill_v8;
            if (set_dsa_v8) opts.use_dsa_v8 = val_dsa_v8;
            if (set_vmm_kv) opts.use_vmm_kv = val_vmm_kv;
            if (set_vision_fp8) opts.vision_fp8 = val_vision_fp8;
            if (set_keep_gdp_wo_fp8) opts.keep_gdp_wo_fp8 = val_keep_gdp_wo_fp8;
            if (set_keep_last_dense_fp8) opts.keep_last_dense_fp8 = val_keep_last_dense_fp8;
            if (set_mtp_kv_refresh) opts.use_mtp_kv_refresh = val_mtp_kv_refresh;
            if (set_gpu_leviathan) opts.use_gpu_leviathan = val_gpu_leviathan;
            if (set_w1_spec_c) opts.w1_spectral_c = val_w1_spec_c;
            if (set_w1_spec_tau) opts.w1_spectral_tau = val_w1_spec_tau;
            if (set_w1_spec_r1) opts.w1_spectral_r1 = val_w1_spec_r1;
            if (set_w1_spec_hfile) opts.w1_spectral_hfile = val_w1_spec_hfile;
            if (set_v9_kl_arb) opts.v9_kl_arbitrage = val_v9_kl_arb;
            if (set_v9_wo_topk) opts.v9_kl_arb_wo_topk = val_v9_wo_topk;
            if (set_v9_sh_w2_fp8) opts.v9_shared_w2_fp8 = val_v9_sh_w2_fp8;
            if (set_moe_ratio) opts.moe_adaptive_ratio = val_moe_ratio;
            if (set_gdp_fp8) opts.gdp_state_fp8 = val_gdp_fp8;
            if (set_fuse_onorm) opts.fuse_onorm_gated = val_fuse_onorm;
            if (set_w2_cluster4) opts.w2_cluster4 = val_w2_cluster4;
            if (set_w2_mlp768) opts.w2_mlp768 = val_w2_mlp768;
            if (set_mtp_morph) opts.mtp_morph = val_mtp_morph;
            if (set_mtp_morph_tau) opts.mtp_morph_tau = val_mtp_morph_tau;
            if (set_mtp_while) opts.mtp_while = val_mtp_while;
            if (set_peagle3) opts.peagle3_path = val_peagle3;
            if (set_w1_bp_c) opts.w1_bitplane_c = val_w1_bp_c;
            if (set_w1_bp_csign) opts.w1_bitplane_csign = val_w1_bp_csign;
            if (set_w1_bp_inplace) opts.w1_bitplane_inplace = val_w1_bp_inplace;
            if (set_gdp_fp16) { opts.gdp_state_fp16 = val_gdp_fp16; if (val_gdp_fp16) opts.gdp_state_fp8 = false; }
            if (set_shared_w2_v10) opts.shared_w2_sparse_v10 = val_shared_w2_v10;
            if (set_w2_mlp768_det) opts.w2_mlp768_det = val_w2_mlp768_det;
            if (set_bushy_tree5) opts.bushy_tree5 = val_bushy_tree5;
            if (set_bushy_draft_inv_t) opts.bushy_draft_inv_temp = val_bushy_draft_inv_t;
            if (set_dosa_v10) opts.dosa_v10 = val_dosa_v10;
            if (set_prefill_sp24) opts.prefill_sp24 = val_prefill_sp24;
            if (set_dflash_v10) opts.dflash_v10_path = val_dflash_v10;
            if (set_batch_mtp_max_b) opts.batch_mtp_max_b = val_batch_mtp_max_b;
            if (set_block_mtp_adaptive) opts.block_mtp_adaptive = val_block_mtp_adaptive;
            if (set_qtip_eora_w1) opts.qtip_eora_w1_file = val_qtip_eora_w1;
            if (set_qtip_eora_c) opts.qtip_eora_c = val_qtip_eora_c;
            if (set_fitq_eora) opts.fitq_eora_file = val_fitq_eora;
            if (set_fitq_c) opts.fitq_eora_c = val_fitq_c;
            if (set_fitq_nonmoe) opts.fitq_nonmoe = val_fitq_nonmoe;
            if (set_fitq_w1) opts.fitq_w1 = val_fitq_w1;
            if (set_fitq_w2) opts.fitq_w2 = val_fitq_w2;
            if (set_fitq_max_m) opts.fitq_max_m = val_fitq_max_m;
            if (set_v10_dyn_morph) opts.v10_dyn_morph = val_v10_dyn_morph;
            if (set_v10_dyn_morph_c11) opts.v10_dyn_morph_c11 = val_v10_dyn_morph_c11;
            if (set_global_sam) opts.enable_global_sam = val_global_sam;
            if (set_stoch_draft_t_scale) opts.stoch_draft_temp_scale = val_stoch_draft_t_scale;
            if (set_v11_pf_wht16_shadows) opts.v11_pf_wht16_shadows = val_v11_pf_wht16_shadows;
            if (set_sam_tree_v12) opts.sam_tree_v12 = val_sam_tree_v12;
            if (set_gdp_pingpong_swap_v12) opts.gdp_pingpong_swap_v12 = val_gdp_pingpong_swap_v12;
            if (set_c1_l2_persist_mib) opts.c1_l2_persist_mib = val_c1_l2_persist_mib;
            if (set_v10_turbo_adaptive && val_v10_turbo_adaptive) {
                if (!set_moe_k_min) opts.moe_k_min = 6;
                if (!set_moe_k_sched) opts.moe_k_schedule = 6;
                if (!set_moe_mass) opts.moe_mass_thresh = 0.955f;
                if (!set_moe_ratio) opts.moe_adaptive_ratio = 0.045f;
                if (!set_moe_tail) opts.moe_tail_thresh = 0.09f;
            }
        }
        else if (a == "--qtip-eora-w1" && i + 1 < argc) { opts.qtip_eora_w1_file = argv[++i]; set_qtip_eora_w1 = true; val_qtip_eora_w1 = opts.qtip_eora_w1_file; }
        else if (a == "--qtip-eora-c" && i + 1 < argc) { opts.qtip_eora_c = std::stof(argv[++i]); set_qtip_eora_c = true; val_qtip_eora_c = opts.qtip_eora_c; }
        else if (a == "--fitq-eora" && i + 1 < argc) { opts.fitq_eora_file = argv[++i]; set_fitq_eora = true; val_fitq_eora = opts.fitq_eora_file; }
        else if (a == "--fitq-c" && i + 1 < argc) { opts.fitq_eora_c = std::stof(argv[++i]); set_fitq_c = true; val_fitq_c = opts.fitq_eora_c; }
        else if (a == "--fitq-nonmoe" && i + 1 < argc) { opts.fitq_nonmoe = (std::stoi(argv[++i]) != 0); set_fitq_nonmoe = true; val_fitq_nonmoe = opts.fitq_nonmoe; }
        else if (a == "--fitq-w1" && i + 1 < argc) { opts.fitq_w1 = (std::stoi(argv[++i]) != 0); set_fitq_w1 = true; val_fitq_w1 = opts.fitq_w1; }
        else if (a == "--fitq-w2" && i + 1 < argc) { opts.fitq_w2 = (std::stoi(argv[++i]) != 0); set_fitq_w2 = true; val_fitq_w2 = opts.fitq_w2; }
        else if (a == "--fitq-max-m" && i + 1 < argc) { opts.fitq_max_m = std::max(1, std::min(16, std::stoi(argv[++i]))); set_fitq_max_m = true; val_fitq_max_m = opts.fitq_max_m; }
        else if (a == "--v10-turbo-adaptive") {
            opts.moe_k_min = 6; opts.moe_k_schedule = 6; opts.moe_mass_thresh = 0.955f;
            opts.moe_adaptive_ratio = 0.045f; opts.moe_tail_thresh = 0.09f;
            set_v10_turbo_adaptive = true; val_v10_turbo_adaptive = true;
        }
        else if (a == "--v10-dyn-morph") { opts.v10_dyn_morph = true; set_v10_dyn_morph = true; val_v10_dyn_morph = true; }
        else if (a == "--no-v10-dyn-morph") { opts.v10_dyn_morph = false; set_v10_dyn_morph = true; val_v10_dyn_morph = false; }
        else if (a == "--dyn-morph-c11") { opts.v10_dyn_morph_c11 = true; set_v10_dyn_morph_c11 = true; val_v10_dyn_morph_c11 = true; }
        else if (a == "--no-dyn-morph-c11") { opts.v10_dyn_morph_c11 = false; set_v10_dyn_morph_c11 = true; val_v10_dyn_morph_c11 = false; }
        else if (a == "--global-sam") { opts.enable_global_sam = true; set_global_sam = true; val_global_sam = true; }
        else if (a == "--no-global-sam") { opts.enable_global_sam = false; set_global_sam = true; val_global_sam = false; }
        else if (a == "--stoch-draft-temp-scale" && i + 1 < argc) { opts.stoch_draft_temp_scale = std::stof(argv[++i]); set_stoch_draft_t_scale = true; val_stoch_draft_t_scale = opts.stoch_draft_temp_scale; }
        else if (a == "--v11-pf-wht16-shadows") { opts.v11_pf_wht16_shadows = true; set_v11_pf_wht16_shadows = true; val_v11_pf_wht16_shadows = true; }
        else if (a == "--no-v11-pf-wht16-shadows") { opts.v11_pf_wht16_shadows = false; set_v11_pf_wht16_shadows = true; val_v11_pf_wht16_shadows = false; }
        else if (a == "--sam-tree-v12") { opts.sam_tree_v12 = true; set_sam_tree_v12 = true; val_sam_tree_v12 = true; }
        else if (a == "--no-sam-tree-v12") { opts.sam_tree_v12 = false; set_sam_tree_v12 = true; val_sam_tree_v12 = false; }
        else if (a == "--gdp-pingpong-swap-v12") { opts.gdp_pingpong_swap_v12 = true; set_gdp_pingpong_swap_v12 = true; val_gdp_pingpong_swap_v12 = true; }
        else if (a == "--no-gdp-pingpong-swap-v12") { opts.gdp_pingpong_swap_v12 = false; set_gdp_pingpong_swap_v12 = true; val_gdp_pingpong_swap_v12 = false; }
        else if (a == "--c1-l2-persist-mib" && i + 1 < argc) { opts.c1_l2_persist_mib = std::max(0, std::min(4, std::stoi(argv[++i]))); set_c1_l2_persist_mib = true; val_c1_l2_persist_mib = opts.c1_l2_persist_mib; }
        else if (a == "--w1-bitplane-c" && i + 1 < argc) { opts.w1_bitplane_c = std::stof(argv[++i]); set_w1_bp_c = true; val_w1_bp_c = opts.w1_bitplane_c; }
        else if (a == "--w1-bitplane-csign" && i + 1 < argc) { opts.w1_bitplane_csign = std::stof(argv[++i]); set_w1_bp_csign = true; val_w1_bp_csign = opts.w1_bitplane_csign; }
        else if (a == "--w1-bitplane-inplace") { opts.w1_bitplane_inplace = true; set_w1_bp_inplace = true; val_w1_bp_inplace = true; }
        else if (a == "--no-w1-bitplane-inplace") { opts.w1_bitplane_inplace = false; set_w1_bp_inplace = true; val_w1_bp_inplace = false; }
        else if (a == "--gdp-state-fp16") { opts.gdp_state_fp16 = true; opts.gdp_state_fp8 = false; set_gdp_fp16 = true; val_gdp_fp16 = true; set_gdp_fp8 = true; val_gdp_fp8 = false; }
        else if (a == "--no-gdp-state-fp16") { opts.gdp_state_fp16 = false; set_gdp_fp16 = true; val_gdp_fp16 = false; }
        else if (a == "--shared-w2-sparse-v10") { opts.shared_w2_sparse_v10 = true; set_shared_w2_v10 = true; val_shared_w2_v10 = true; }
        else if (a == "--no-shared-w2-sparse-v10") { opts.shared_w2_sparse_v10 = false; set_shared_w2_v10 = true; val_shared_w2_v10 = false; }
        else if (a == "--w2-mlp768-det") { opts.w2_mlp768_det = true; set_w2_mlp768_det = true; val_w2_mlp768_det = true; }
        else if (a == "--no-w2-mlp768-det") { opts.w2_mlp768_det = false; set_w2_mlp768_det = true; val_w2_mlp768_det = false; }
        else if (a == "--bushy-tree5") { opts.bushy_tree5 = true; set_bushy_tree5 = true; val_bushy_tree5 = true; }
        else if (a == "--no-bushy-tree5") { opts.bushy_tree5 = false; set_bushy_tree5 = true; val_bushy_tree5 = false; }
        else if (a == "--bushy-draft-inv-temp" && i + 1 < argc) { opts.bushy_draft_inv_temp = std::stof(argv[++i]); set_bushy_draft_inv_t = true; val_bushy_draft_inv_t = opts.bushy_draft_inv_temp; }
        else if (a == "--dosa-v10") { opts.dosa_v10 = true; set_dosa_v10 = true; val_dosa_v10 = true; }
        else if (a == "--no-dosa-v10") { opts.dosa_v10 = false; set_dosa_v10 = true; val_dosa_v10 = false; }
        else if (a == "--prefill-sp24") { opts.prefill_sp24 = true; set_prefill_sp24 = true; val_prefill_sp24 = true; }
        else if (a == "--no-prefill-sp24") { opts.prefill_sp24 = false; set_prefill_sp24 = true; val_prefill_sp24 = false; }
        else if (a == "--dflash-v10" && i + 1 < argc) { opts.dflash_v10_path = argv[++i]; set_dflash_v10 = true; val_dflash_v10 = opts.dflash_v10_path; }
        else if (a == "--w1-spectral-c" && i + 1 < argc) { opts.w1_spectral_c = std::stof(argv[++i]); set_w1_spec_c = true; val_w1_spec_c = opts.w1_spectral_c; }
        else if (a == "--w1-spectral-tau" && i + 1 < argc) { opts.w1_spectral_tau = std::stof(argv[++i]); set_w1_spec_tau = true; val_w1_spec_tau = opts.w1_spectral_tau; }
        else if (a == "--w1-spectral-r1") { opts.w1_spectral_r1 = true; set_w1_spec_r1 = true; val_w1_spec_r1 = true; }
        else if (a == "--w1-spectral-hfile" && i + 1 < argc) { opts.w1_spectral_hfile = argv[++i]; set_w1_spec_hfile = true; val_w1_spec_hfile = opts.w1_spectral_hfile; }
        else if (a == "--v9-kl-arbitrage") { opts.v9_kl_arbitrage = true; set_v9_kl_arb = true; val_v9_kl_arb = true; }
        else if (a == "--no-v9-kl-arbitrage") { opts.v9_kl_arbitrage = false; set_v9_kl_arb = true; val_v9_kl_arb = false; }
        else if (a == "--v9-wo-topk" && i + 1 < argc) { opts.v9_kl_arb_wo_topk = std::stoi(argv[++i]); set_v9_wo_topk = true; val_v9_wo_topk = opts.v9_kl_arb_wo_topk; }
        else if (a == "--v9-shared-w2-fp8") { opts.v9_shared_w2_fp8 = true; set_v9_sh_w2_fp8 = true; val_v9_sh_w2_fp8 = true; }
        else if (a == "--no-v9-shared-w2-fp8") { opts.v9_shared_w2_fp8 = false; set_v9_sh_w2_fp8 = true; val_v9_sh_w2_fp8 = false; }
        else if (a == "--moe-adaptive-ratio" && i + 1 < argc) { opts.moe_adaptive_ratio = std::stof(argv[++i]); set_moe_ratio = true; val_moe_ratio = opts.moe_adaptive_ratio; }
        else if (a == "--moe-adaptive-mass" && i + 1 < argc) { opts.moe_mass_thresh = std::stof(argv[++i]); set_moe_mass = true; val_moe_mass = opts.moe_mass_thresh; }
        else if (a == "--gdp-state-fp8") { opts.gdp_state_fp8 = true; opts.gdp_state_fp16 = false; set_gdp_fp8 = true; val_gdp_fp8 = true; set_gdp_fp16 = true; val_gdp_fp16 = false; }
        else if (a == "--gdp-state-fp32") { opts.gdp_state_fp8 = false; opts.gdp_state_fp16 = false; set_gdp_fp8 = true; val_gdp_fp8 = false; set_gdp_fp16 = true; val_gdp_fp16 = false; }
        else if (a == "--fuse-onorm-gated") { opts.fuse_onorm_gated = true; set_fuse_onorm = true; val_fuse_onorm = true; }
        else if (a == "--no-fuse-onorm-gated") { opts.fuse_onorm_gated = false; set_fuse_onorm = true; val_fuse_onorm = false; }
        else if (a == "--w2-cluster4") { opts.w2_cluster4 = true; set_w2_cluster4 = true; val_w2_cluster4 = true; }
        else if (a == "--no-w2-cluster4") { opts.w2_cluster4 = false; set_w2_cluster4 = true; val_w2_cluster4 = false; }
        else if (a == "--w2-mlp768") { opts.w2_mlp768 = true; set_w2_mlp768 = true; val_w2_mlp768 = true; }
        else if (a == "--no-w2-mlp768") { opts.w2_mlp768 = false; set_w2_mlp768 = true; val_w2_mlp768 = false; }
        else if (a == "--mtp-morph") { opts.mtp_morph = true; set_mtp_morph = true; val_mtp_morph = true; }
        else if (a == "--no-mtp-morph") { opts.mtp_morph = false; set_mtp_morph = true; val_mtp_morph = false; }
        else if (a == "--mtp-morph-tau" && i + 1 < argc) { opts.mtp_morph_tau = std::stof(argv[++i]); set_mtp_morph_tau = true; val_mtp_morph_tau = opts.mtp_morph_tau; }
        else if (a == "--mtp-while") { opts.mtp_while = true; set_mtp_while = true; val_mtp_while = true; }
        else if (a == "--no-mtp-while") { opts.mtp_while = false; set_mtp_while = true; val_mtp_while = false; }
        else if (a == "--peagle3" && i + 1 < argc) { opts.peagle3_path = argv[++i]; set_peagle3 = true; val_peagle3 = opts.peagle3_path; }
        else if (a == "--sparse-w2") { opts.use_sparse_w2 = true; set_sparse_w2 = true; val_sparse_w2 = true; }
        else if (a == "--no-sparse-w2") { opts.use_sparse_w2 = false; set_sparse_w2 = true; val_sparse_w2 = false; }
        else if (a == "--relu2-tau" && i + 1 < argc) { opts.relu2_tau = std::stof(argv[++i]); set_relu2_tau = true; val_relu2_tau = opts.relu2_tau; }
        else if (a == "--gdp-v8") { opts.use_gdp_v8 = true; set_gdp_v8 = true; val_gdp_v8 = true; }
        else if (a == "--no-gdp-v8") { opts.use_gdp_v8 = false; set_gdp_v8 = true; val_gdp_v8 = false; }
        else if (a == "--pdl") { opts.enable_pdl = true; set_pdl = true; val_pdl = true; }
        else if (a == "--no-pdl") { opts.enable_pdl = false; set_pdl = true; val_pdl = false; }
        else if (a == "--prefill-v8") { opts.use_prefill_v8 = true; set_prefill_v8 = true; val_prefill_v8 = true; }
        else if (a == "--no-prefill-v8") { opts.use_prefill_v8 = false; set_prefill_v8 = true; val_prefill_v8 = false; }
        else if (a == "--dsa-v8") { opts.use_dsa_v8 = true; set_dsa_v8 = true; val_dsa_v8 = true; }
        else if (a == "--no-dsa-v8") { opts.use_dsa_v8 = false; set_dsa_v8 = true; val_dsa_v8 = false; }
        else if (a == "--vmm-kv") { opts.use_vmm_kv = true; set_vmm_kv = true; val_vmm_kv = true; }
        else if (a == "--no-vmm-kv") { opts.use_vmm_kv = false; set_vmm_kv = true; val_vmm_kv = false; }
        else if (a == "--vision-fp8") { opts.vision_fp8 = true; set_vision_fp8 = true; val_vision_fp8 = true; }
        else if (a == "--no-vision-fp8") { opts.vision_fp8 = false; set_vision_fp8 = true; val_vision_fp8 = false; }
        else if (a == "--keep-gdp-wo-fp8") { opts.keep_gdp_wo_fp8 = true; set_keep_gdp_wo_fp8 = true; val_keep_gdp_wo_fp8 = true; }
        else if (a == "--no-keep-gdp-wo-fp8") { opts.keep_gdp_wo_fp8 = false; set_keep_gdp_wo_fp8 = true; val_keep_gdp_wo_fp8 = false; }
        else if (a == "--keep-last-dense-fp8") { opts.keep_last_dense_fp8 = true; set_keep_last_dense_fp8 = true; val_keep_last_dense_fp8 = true; }
        else if (a == "--no-keep-last-dense-fp8") { opts.keep_last_dense_fp8 = false; set_keep_last_dense_fp8 = true; val_keep_last_dense_fp8 = false; }
        else if (a == "--block-mtp-adaptive") { opts.block_mtp_adaptive = true; set_block_mtp_adaptive = true; val_block_mtp_adaptive = true; }
        else if (a == "--no-block-mtp-adaptive") { opts.block_mtp_adaptive = false; set_block_mtp_adaptive = true; val_block_mtp_adaptive = false; }
        else if (a == "--mtp-kv-refresh") { opts.use_mtp_kv_refresh = true; set_mtp_kv_refresh = true; val_mtp_kv_refresh = true; }
        else if (a == "--no-mtp-kv-refresh") { opts.use_mtp_kv_refresh = false; set_mtp_kv_refresh = true; val_mtp_kv_refresh = false; }
        else if (a == "--gpu-leviathan") { opts.use_gpu_leviathan = true; set_gpu_leviathan = true; val_gpu_leviathan = true; }
        else if (a == "--no-gpu-leviathan") { opts.use_gpu_leviathan = false; set_gpu_leviathan = true; val_gpu_leviathan = false; }
        else if (a == "--eagle3-mtp" && i + 1 < argc) { opts.eagle3_mtp_patch = argv[++i]; set_eagle3_mtp = true; val_eagle3_mtp = opts.eagle3_mtp_patch; }
        else if (a == "--dump-teacher-3tap" && i + 2 < argc) { dump_teacher_3tap_tokens = argv[++i]; dump_teacher_3tap_out = argv[++i]; }
        else if (a == "--dump-dflash2-5tap" && i + 2 < argc) { dump_dflash2_5tap_tokens = argv[++i]; dump_dflash2_5tap_out = argv[++i]; }
        else if (a == "--dump-dflash2-topk" && i + 1 < argc) { dump_dflash2_topk = std::stoi(argv[++i]); }
        else if (a == "--dflash" && i + 1 < argc) { opts.dflash_dir = argv[++i]; set_dflash_dir = true; val_dflash_dir = opts.dflash_dir; }
        else if (a == "--dflash-block" && i + 1 < argc) { opts.dflash_block_size = std::stoi(argv[++i]); set_dflash_block = true; val_dflash_block = opts.dflash_block_size; }
        else if (a == "--quant-dflash" && i + 1 < argc) { opts.quant_dflash = parse_weight_dtype(argv[++i]); set_quant_dflash = true; val_quant_dflash = opts.quant_dflash; }
        else if (a == "--eval-kl-ref" && i + 2 < argc) { eval_kl_corpus_jsonl = argv[++i]; eval_kl_logp_path = argv[++i]; eval_kl_write_ref = true; }
        else if (a == "--eval-kl-cmp" && i + 2 < argc) { eval_kl_corpus_jsonl = argv[++i]; eval_kl_logp_path = argv[++i]; eval_kl_write_ref = false; }
        else if (a == "--quant-gdp" && i + 1 < argc) { opts.quant_gdp = parse_weight_dtype(argv[++i]); set_quant_gdp = true; val_quant_gdp = opts.quant_gdp; }
        else if (a == "--quant-dsa" && i + 1 < argc) { opts.quant_dsa = parse_weight_dtype(argv[++i]); set_quant_dsa = true; val_quant_dsa = opts.quant_dsa; }
        else if (a == "--quant-shared" && i + 1 < argc) { opts.quant_shared = parse_weight_dtype(argv[++i]); set_quant_shared = true; val_quant_shared = opts.quant_shared; }
        else if (a == "--quant-dense" && i + 1 < argc) { opts.quant_dense = parse_weight_dtype(argv[++i]); set_quant_dense = true; val_quant_dense = opts.quant_dense; }
        else if (a == "--quant-latent" && i + 1 < argc) { opts.quant_latent = parse_weight_dtype(argv[++i]); set_quant_latent = true; val_quant_latent = opts.quant_latent; }
        else if (a == "--quant-lm-head" && i + 1 < argc) { opts.quant_lm_head = parse_weight_dtype(argv[++i]); set_quant_lm = true; val_quant_lm = opts.quant_lm_head; }
        else if (a == "--quant-mtp" && i + 1 < argc) { opts.quant_mtp = parse_weight_dtype(argv[++i]); set_quant_mtp = true; val_quant_mtp = opts.quant_mtp; }
        else if (a == "--mtp-moe-k" && i + 1 < argc) { opts.mtp_moe_k = std::stoi(argv[++i]); set_mtp_moe_k = true; val_mtp_moe_k = opts.mtp_moe_k; }
        else if (a == "--mtp-moe-quant" && i + 1 < argc) { opts.mtp_moe_quant = parse_moe_quant_mode(argv[++i]); set_mtp_moe_quant = true; val_mtp_moe_quant = opts.mtp_moe_quant; }
        else if (a == "--mtp-fp8-kv") { opts.mtp_fp8_kv = true; set_mtp_fp8_kv = true; val_mtp_fp8_kv = true; }
        else if (a == "--no-mtp-fp8-kv") { opts.mtp_fp8_kv = false; set_mtp_fp8_kv = true; val_mtp_fp8_kv = false; }
        else if (a == "--dual-stream-moe") { opts.dual_stream_moe = true; set_dual_stream_moe = true; val_dual_stream_moe = true; }
        else if (a == "--no-dual-stream-moe") { opts.dual_stream_moe = false; set_dual_stream_moe = true; val_dual_stream_moe = false; }
        else if (a == "--mxfp4-s2") { opts.use_mxfp4_s2 = true; set_mxfp4_s2 = true; val_mxfp4_s2 = true; }
        else if (a == "--no-mxfp4-s2") { opts.use_mxfp4_s2 = false; set_mxfp4_s2 = true; val_mxfp4_s2 = false; }
        else if (a == "--sym-int4") { opts.sym_int4 = true; set_sym_int4 = true; val_sym_int4 = true; }
        else if (a == "--no-sym-int4") { opts.sym_int4 = false; set_sym_int4 = true; val_sym_int4 = false; }
        else if (a == "--quant-router" && i + 1 < argc) { opts.quant_router = parse_weight_dtype(argv[++i]); set_quant_router = true; val_quant_router = opts.quant_router; }
        else if (a == "--draft-head" && i + 1 < argc) {
            std::string dm = argv[++i];
            if (dm == "mxfp4") opts.draft_head = chonk::DraftHeadMode::Mxfp4;
            else if (dm == "w2") opts.draft_head = chonk::DraftHeadMode::W2;
            else if (dm == "int4") opts.draft_head = chonk::DraftHeadMode::Int4;
            else opts.draft_head = chonk::DraftHeadMode::None;
        }
        else if (a == "--fast-lm-head") { opts.fast_lm_head = true; set_fast_lm = true; val_fast_lm = true; }
        else if (a == "--no-fast-lm-head") { opts.fast_lm_head = false; set_fast_lm = true; val_fast_lm = false; }
        else if (a == "--max-mtp" && i + 1 < argc) { opts.max_mtp_depth = std::stoi(argv[++i]); set_max_mtp = true; val_max_mtp = opts.max_mtp_depth; }
        else if (a == "--mtp-conf" && i + 1 < argc) { opts.mtp_conf_thresh = std::stof(argv[++i]); set_mtp_conf = true; val_mtp_conf = opts.mtp_conf_thresh; }
        else if (a == "--prompt-lookup") { opts.enable_prompt_lookup = true; set_prompt_lookup = true; val_prompt_lookup = true; }
        else if (a == "--no-prompt-lookup") { opts.enable_prompt_lookup = false; set_prompt_lookup = true; val_prompt_lookup = false; }
        else if (a == "--spec-tree") {
            int n_nodes = 5; // default 5-Node Zero-Extra-Draft Tree (M=5, ~26 ms/round!)
            if (i + 1 < argc) {
                std::string nxt = argv[i + 1];
                if (nxt == "5" || nxt == "6" || nxt == "0") {
                    n_nodes = std::stoi(nxt);
                    ++i;
                }
            }
            opts.spec_tree_nodes = n_nodes; set_spec_tree = true; val_spec_tree = n_nodes;
        }
        else if (a == "--no-spec-tree") { opts.spec_tree_nodes = 0; set_spec_tree = true; val_spec_tree = 0; }
        else if (a == "--moe-k-min" && i + 1 < argc) { opts.moe_k_min = std::stoi(argv[++i]); set_moe_k_min = true; val_moe_k_min = opts.moe_k_min; }
        else if (a == "--moe-mass" && i + 1 < argc) { opts.moe_mass_thresh = std::stof(argv[++i]); set_moe_mass = true; val_moe_mass = opts.moe_mass_thresh; }
        else if (a == "--moe-tail-thresh" && i + 1 < argc) { opts.moe_tail_thresh = std::stof(argv[++i]); set_moe_tail = true; val_moe_tail = opts.moe_tail_thresh; }
        else if ((a == "--moe-k-schedule" || a == "--moe-layer-schedule") && i + 1 < argc) { opts.moe_k_schedule = std::stoi(argv[++i]); set_moe_k_sched = true; val_moe_k_sched = opts.moe_k_schedule; }
        else if (a == "--quant-moe" && i + 1 < argc) { opts.quant_moe = parse_moe_quant_mode(argv[++i]); set_quant_moe = true; val_quant_moe = opts.quant_moe; }
        else if (a == "--moe-wht64-file" && i + 1 < argc) { opts.moe_wht64_file = argv[++i]; opts.quant_moe = chonk::MoeQuantMode::Wht64File; set_moe_file = true; val_moe_file = opts.moe_wht64_file; }
        else if (a == "--nonmoe-wht64-file" && i + 1 < argc) { opts.nonmoe_wht64_file = argv[++i]; set_nonmoe_file = true; val_nonmoe_file = opts.nonmoe_wht64_file; }
        else if (a == "--free-mxfp4-prefill") { opts.keep_mxfp4_prefill = false; set_keep_mxfp4_pf = true; val_keep_mxfp4_pf = false; }
        else if (a == "--no-draft-shortlist") use_draft_shortlist = false;
        else if (a == "--cs-lm-head") opts.enable_cs_lm_head = true;
        else if (a == "--h2-moe") opts.use_h2_moe = true;
        else if (a == "--no-h2-fp8") opts.use_h2_fp8 = false;
        else if (a == "--fp8-prefill") opts.use_fp8_prefill = true;
        else if (a == "--no-fp8-prefill") opts.use_fp8_prefill = false;
        else if (a == "--nvfp4-prefill") opts.use_nvfp4_prefill = true;
        else if (a == "--no-nvfp4-prefill") opts.use_nvfp4_prefill = false;
        else if (a == "--w4a4-prefill") opts.use_w4a4_moe_prefill = true;
        else if (a == "--no-w4a4-prefill") opts.use_w4a4_moe_prefill = false;
        else if (a == "--no-cuda-graph") opts.enable_cuda_graph = false;
        else if (a == "--no-prefix-cache") opts.enable_prefix_cache = false;
        else if (a == "--no-mtp-load") opts.load_mtp = false;
        else if (a == "--no-vision") enable_vision = false;
        else if (a == "--no-think-guard") enable_think_guard = false;
        else if (a == "--zh-tw-bias" && i + 1 < argc) zh_tw_bias = std::stof(argv[++i]);
        else if (a == "--profile") profile_mode = true;
        else if (a == "--profile-prefill") profile_prefill_mode = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--enable-stream-telemetry") enable_stream_telemetry = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) model_id = argv[++i];
        else if (a == "--canonical-tools") { canonical_tools = true; set_canonical_tools = true; }
        else if (a == "--no-canonical-tools") { canonical_tools = false; set_canonical_tools = true; }
        else if (a == "--metrics-model-label") metrics_model_label = true;
        else if (a == "--metrics-namespace" && i + 1 < argc) metrics_namespace = argv[++i];
        else {
            const bool is_help = (a == "--help" || a == "-h");
            std::fprintf(is_help ? stdout : stderr,
                "Usage: %s --model <dir> [--preset exact|fp8|turbo|e32|ultra|hyper|v4|v6-lossless|v6-lossless-k10|v6-crown|v6-turbo|v7-lossless|v7-lossless-k10|v8-lossless|v8-lossless-k10|v8-lossless-turbo|v9-exact|v9-lossless|v9-lossless-turbo|v10-exact|v10-lossless|v10-crown|v10-turbo|v10-fitq-turbo|v11-lossless|v11-crown|v11-turbo|v12-lossless|v12-crown|v12-turbo] [--serve --port 8091]\n"
                "       [--fitq-eora <path.bin>] [--fitq-c <f>] [--fitq-nonmoe 0|1] [--fitq-w1 0|1] [--fitq-w2 0|1] [--fitq-max-m 1..16]\n"
                "       [--qtip-eora-w1 <path.bin>] [--qtip-eora-c <f>] [--v10-turbo-adaptive]\n"
                "       [--w1-bitplane-c <f>] [--w1-bitplane-csign <f>] [--w1-bitplane-inplace] [--gdp-state-fp16] [--shared-w2-sparse-v10] [--w2-mlp768-det]\n"
                "       [--bushy-tree5] [--bushy-draft-inv-temp <f>] [--dosa-v10] [--prefill-sp24] [--dflash-v10 <path.safetensors>] [--batch-mtp 1..16] [--block-mtp-adaptive|--no-block-mtp-adaptive]\n"
                "       [--w1-spectral-c <f>] [--w1-spectral-tau <f>] [--w1-spectral-r1] [--w1-spectral-hfile <path>] [--v9-kl-arbitrage|--no-v9-kl-arbitrage] [--v9-wo-topk 5|8] [--v9-shared-w2-fp8|--no-v9-shared-w2-fp8]\n"
                "       [--gdp-state-fp8|--gdp-state-fp32] [--fuse-onorm-gated|--no-fuse-onorm-gated] [--w2-cluster4] [--w2-mlp768] [--mtp-morph|--no-mtp-morph] [--mtp-morph-tau <f>] [--mtp-while] [--peagle3 <path.safetensors>]\n"
                "       [--moe-adaptive-ratio <f>] [--moe-layer-schedule 0..6] [--moe-adaptive-mass 0..1]\n"
                "       [--max-batch 1..64] [--max-seq N (runtime up to 1048576, no rebuild; default 131072 --serve / 8192 CLI)] [--kv-tokens N (runtime FP8 KV pool, e.g. 2097152)]\n"
                "       [--draft-vocab N] [--no-vision] [--vision-fp8|--no-vision-fp8] [--no-think-guard (default budgets: low=1536, med=3072, high=8192, xhigh=16384, max=32768)]\n"
                "       [--metrics-namespace <name> (default spark_cu)]\n"
                "       [--metrics-model-label (add model_name to the bare vllm:* metrics)]\n"
                "       [--enable-stream-telemetry (loopback-only GET /v1/streams; default off)]\n"
                "       [--sparse-w2|--no-sparse-w2] [--relu2-tau <f>] [--gdp-v8|--no-gdp-v8] [--pdl|--no-pdl]\n"
                "       [--prefill-v8|--no-prefill-v8] [--dsa-v8|--no-dsa-v8] [--vmm-kv|--no-vmm-kv]\n"
                "       [--keep-gdp-wo-fp8|--no-keep-gdp-wo-fp8] [--keep-last-dense-fp8|--no-keep-last-dense-fp8]\n"
                "       [--mtp-kv-refresh|--no-mtp-kv-refresh] [--gpu-leviathan|--no-gpu-leviathan]\n"
                "       [--fast-lm-head|--no-fast-lm-head] [--max-mtp 2..8] [--mtp-conf 0.26] [--prompt-lookup|--no-prompt-lookup] [--spec-tree [5|6]|--no-spec-tree]\n"
                "       [--moe-k-min 6..10] [--moe-k-schedule 0..5] [--moe-mass 0..1] [--moe-tail-thresh 0.09] [--dual-stream-moe|--no-dual-stream-moe] [--mxfp4-s2|--no-mxfp4-s2]\n"
                "       [--quant-mtp bf16|fp8|int4|nvfp4|q3nl|q2nl] [--mtp-moe-quant mxfp4|q3nl|q2nl] [--mtp-moe-k 1..10] [--mtp-fp8-kv|--no-mtp-fp8-kv]\n"
                "       [--eagle3-mtp <patch.safetensors>] [--dump-teacher-3tap <tokens.bin> <out_3tap.bin>]\n"
                "       [--dump-dflash2-5tap <tokens.bin> <out_5tap.bin>] [--dump-dflash2-topk 0..32]\n"
                "       [--quant-{gdp,dsa,shared,dense,latent,lm-head} bf16|fp8|mxfp4|int4|nvfp4|w3|q3nl|q2nl] [--sym-int4|--no-sym-int4]\n"
                "       [--quant-moe mxfp4|q3nl|q2nl] [--moe-wht64-file <path>] [--free-mxfp4-prefill]\n"
                "       [--dflash <dir>] [--dflash-block 4..16 (default 8; 16 on v11-*)] [--quant-dflash bf16|fp8|int4|q3nl]\n"
                "       [--canonical-tools|--no-canonical-tools] [--api-key <key> (or env SPARK_API_KEY)]\n"
                "       [--sam-tree-v12|--no-sam-tree-v12] [--gdp-pingpong-swap-v12|--no-gdp-pingpong-swap-v12] [--c1-l2-persist-mib 0..4]\n"
                "       [--verify-golden <dir>] [--verify-vision <png> <bin>] [--profile] [--profile-prefill]\n"
                "       [--mtp 0|3|4|5|6] [--prompt \"Hello\"] [--max-tokens 64]\n", argv[0]);
            return is_help ? 0 : 1;
        }
    }

    if (!set_mtp && mtp_depth == 0) {
        if (opts.v9_kl_arbitrage || opts.gdp_state_fp8 || opts.gdp_state_fp16) {
            mtp_depth = 4;
        } else if (opts.spec_tree_nodes >= 5 || opts.max_mtp_depth >= 2 || opts.mtp_morph || opts.mtp_while) {
            mtp_depth = 3;
        }
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required.\n");
        return 1;
    }

    try {
        // V8: Pin GPU dispatch / main thread to Grace Cortex-X925 P-cores (zero-op on macOS/homogeneous CPUs!)
        const bool pinned_pcore = chonk::pin_thread_to_pcores();
        if (opts.verbose) {
            const auto& topo = chonk::cached_pcore_topology();
            std::printf("[CpuAffinity] Topology: %s | main_thread_pinned=%d\n",
                        topo.summary().c_str(), int(pinned_pcore));
        }

        if (!vision_img_path.empty()) {
            run_verify_vision(model_dir, vision_img_path, vision_golden_bin);
            return 0;
        }

        chonk::TekkenTokenizer tokenizer;
        std::string tok_err;
        bool has_tok = tokenizer.load(model_dir + "/tekken.json", &tok_err);
        if (has_tok) {
            std::printf("[Tekken] Loaded %s/tekken.json (vocab=%d, version=%s)\n",
                        model_dir.c_str(), tokenizer.vocab_size(), tokenizer.version().c_str());
            if (use_draft_shortlist && opts.draft_head != chonk::DraftHeadMode::None) {
                opts.draft_shortlist_ids = build_tiered_vocab_shortlist(
                    tokenizer, opts.draft_vocab_size, opts.draft_shortlist_band0_size, opts.draft_shortlist_latin_size);
            }
            if (zh_tw_bias != 0.0f) {
                const int V_tok = tokenizer.vocab_size();
                const int n_spec = tokenizer.num_special_tokens();
                opts.static_logit_bias.assign(static_cast<size_t>(V_tok), 0.0f);
                int n_simp = 0, n_phrase = 0;
                for (int32_t id = n_spec; id < V_tok; ++id) {
                    const int cls = chonk::classify_zh_tw_bias_token(tokenizer.token_bytes(id, false));
                    if (cls == 2) {
                        opts.static_logit_bias[id] = zh_tw_bias;
                        ++n_simp;
                    } else if (cls == 1) {
                        opts.static_logit_bias[id] = 0.5f * zh_tw_bias;
                        ++n_phrase;
                    }
                }
                std::printf("[zh-TW Bias] Enabled: simp_char_bias=%.2f (%d tokens), cn_it_phrase_bias=%.2f (%d tokens)\n",
                            zh_tw_bias, n_simp, 0.5f * zh_tw_bias, n_phrase);
            }
        } else if (serve_mode || !prompt_text.empty()) {
            throw std::runtime_error("tekken.json required for --serve / --prompt: " + tok_err);
        }

        if (!dump_teacher_3tap_tokens.empty()) {
            // Peek CHTK0001 header so max_seq_len auto-fits and skip unneeded MTP/draft/prefix VRAM!
            std::ifstream tifs(dump_teacher_3tap_tokens, std::ios::binary);
            if (!tifs) throw std::runtime_error("Cannot open --dump-teacher-3tap tokens file: " + dump_teacher_3tap_tokens);
            char magic[8] = {};
            uint32_t n_seqs = 0, seq_len = 0;
            tifs.read(magic, 8);
            tifs.read(reinterpret_cast<char*>(&n_seqs), sizeof(uint32_t));
            tifs.read(reinterpret_cast<char*>(&seq_len), sizeof(uint32_t));
            if (!tifs || std::memcmp(magic, "CHTK0001", 8) != 0 || n_seqs == 0 || seq_len == 0) {
                throw std::runtime_error("Invalid CHTK0001 header in " + dump_teacher_3tap_tokens);
            }
            if (static_cast<int>(seq_len) > opts.max_seq_len) {
                opts.max_seq_len = static_cast<int>(seq_len) + 64;
            }
            opts.load_mtp = false;
            opts.enable_prefix_cache = false;
            opts.draft_head = chonk::DraftHeadMode::None;
            opts.fast_lm_head = false;
        }

        if (!dump_dflash2_5tap_tokens.empty()) {
            if (dump_dflash2_topk < 0 || dump_dflash2_topk > 32) {
                throw std::runtime_error("--dump-dflash2-topk must be in [0, 32], got " + std::to_string(dump_dflash2_topk));
            }
            std::ifstream tifs(dump_dflash2_5tap_tokens, std::ios::binary);
            if (!tifs) throw std::runtime_error("Cannot open --dump-dflash2-5tap tokens file: " + dump_dflash2_5tap_tokens);
            char magic[8] = {};
            uint32_t n_seqs = 0, seq_len = 0;
            tifs.read(magic, 8);
            tifs.read(reinterpret_cast<char*>(&n_seqs), sizeof(uint32_t));
            tifs.read(reinterpret_cast<char*>(&seq_len), sizeof(uint32_t));
            if (!tifs || std::memcmp(magic, "CHTK0001", 8) != 0 || n_seqs == 0 || seq_len == 0) {
                throw std::runtime_error("Invalid CHTK0001 header in " + dump_dflash2_5tap_tokens);
            }
            if (static_cast<int>(seq_len) > opts.max_seq_len) {
                opts.max_seq_len = static_cast<int>(seq_len) + 64;
            }
            opts.load_mtp = false;
            opts.enable_prefix_cache = false;
            opts.draft_head = chonk::DraftHeadMode::None;
            opts.fast_lm_head = false;
        }

        // In --serve mode, default max_seq_len to 131072 (128K; raise up to 1048576 at runtime
        // with --max-seq N --kv-tokens M, no rebuild needed) while keeping CLI mode at 8192.
        if (serve_mode && !set_max_seq) {
            opts.max_seq_len = 131072;
        }

        auto eng_storage = std::make_unique<chonk::NemoChonkEngine>();
        chonk::NemoChonkEngine& eng = *eng_storage;
        chonk::PixtralVisionEncoder vision_enc;
        std::string vision_err;
        std::thread vision_thread;
        struct VisionJoinGuard {
            std::thread& t;
            ~VisionJoinGuard() { if (t.joinable()) t.join(); }
        } vision_join_guard{vision_thread};
        const bool vision_async = serve_mode && enable_vision &&
                                  !env_bool("SPARK_VISION_SYNC", false);
        if (vision_async) {
            vision_thread = std::thread([&]() {
                chonk::SafetensorsLoader vloader;
                vloader.open(model_dir);
                if (vision_enc.load(vloader, model_dir + "/params.json", &vision_err, opts.vision_fp8)) {
                    std::printf("[PixtralVision] Loaded 276 tensors (%.2f GiB VRAM, fp8=%d) -> multimodal [IMG] ready!\n",
                                static_cast<double>(vision_enc.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                                int(vision_enc.is_fp8()));
                } else {
                    std::fprintf(stderr, "[PixtralVision] Warning: failed to load (%s); continuing text-only.\n", vision_err.c_str());
                }
                std::fflush(stdout);
            });
        }
        eng.load(model_dir, opts);
        if (vision_thread.joinable()) {
            vision_thread.join();
        }

        if (!dump_teacher_3tap_tokens.empty()) {
            eng.dump_teacher_3tap(dump_teacher_3tap_tokens, dump_teacher_3tap_out);
            return 0;
        }
        if (!dump_dflash2_5tap_tokens.empty()) {
            eng.dump_dflash2_5tap(dump_dflash2_5tap_tokens, dump_dflash2_5tap_out, dump_dflash2_topk);
            return 0;
        }

        if (!vision_async && serve_mode && enable_vision) {
            chonk::SafetensorsLoader vloader;
            vloader.open(model_dir);
            if (vision_enc.load(vloader, model_dir + "/params.json", &vision_err, opts.vision_fp8)) {
                std::printf("[PixtralVision] Loaded 276 tensors (%.2f GiB VRAM, fp8=%d) -> multimodal [IMG] ready!\n",
                            static_cast<double>(vision_enc.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                            int(vision_enc.is_fp8()));
            } else {
                std::fprintf(stderr, "[PixtralVision] Warning: failed to load (%s); continuing text-only.\n", vision_err.c_str());
            }
        }

        if (!eval_kl_corpus_jsonl.empty()) {
            if (!has_tok) throw std::runtime_error("tekken.json required for --eval-kl-ref / --eval-kl-cmp");
            std::ifstream cifs(eval_kl_corpus_jsonl);
            if (!cifs) throw std::runtime_error("Cannot open KL corpus JSONL: " + eval_kl_corpus_jsonl);
            std::vector<std::vector<int32_t>> seqs;
            std::vector<std::string> names;
            std::string line;
            while (std::getline(cifs, line)) {
                if (line.empty()) continue;
                auto obj = chonk::json::parse(line);
                std::string nm = obj.get("name") ? obj.get("name")->as_string() : ("seq_" + std::to_string(seqs.size()));
                std::string txt = obj.get("text") ? obj.get("text")->as_string() : "";
                int max_l = obj.get("max_tokens") ? static_cast<int>(obj.get("max_tokens")->as_int()) : 512;
                if (txt.empty()) continue;
                std::vector<int32_t> ids;
                ids.push_back(tokenizer.special().bos);
                auto enc = tokenizer.encode(txt);
                ids.insert(ids.end(), enc.begin(), enc.end());
                if (static_cast<int>(ids.size()) > max_l) ids.resize(max_l);
                seqs.push_back(std::move(ids));
                names.push_back(std::move(nm));
            }
            eng.eval_kl_decode_path(seqs, names, eval_kl_logp_path, eval_kl_write_ref);
            return 0;
        }

        if (!golden_dir.empty()) {
            run_verify_golden(eng, golden_dir);
            return 0;
        }

        if (profile_prefill_mode) {
            eng.run_profile_prefill(2048);
            eng.run_profile_prefill(4096);
            eng.run_profile_prefill(7680);
            eng.run_profile_prefill(16384);
            return 0;
        }

        if (profile_mode) {
            std::vector<int32_t> pids = prompt_ids;
            if (!prompt_text.empty() && has_tok) {
                chonk::ChatMessage msg; msg.role = "user"; msg.content = prompt_text;
                pids = tokenizer.format_chat_v15({msg});
            } else if (pids.empty()) {
                pids = {1, 22177, 1047};
            }
            eng.run_profile_breakdown(pids);
            return 0;
        }

        if (serve_mode) {
            chonk::HttpServerConfig scfg;
            scfg.host = host;
            scfg.port = port;
            scfg.model_id = model_id;
            scfg.api_key = api_key;
            scfg.metrics_namespace = metrics_namespace;
            scfg.metrics_model_label = metrics_model_label;
            scfg.enable_stream_telemetry = enable_stream_telemetry;
            scfg.max_model_len = opts.max_seq_len;
            scfg.serialize_generation = (max_batch <= 1);
            scfg.canonical_tools = canonical_tools;
            if (set_canonical_tools) {
                chonk::set_canonical_tools_enabled(scfg.canonical_tools);
            }

            chonk::SchedulerConfig sched_cfg;
            sched_cfg.max_batch = std::max(1, std::min(max_batch, chonk::NemoChonkEngine::kMaxBatchSlots));
            {
                const auto kv_check = chonk::check_kv_headroom(
                    eng.kv_pool_total_tokens(), sched_cfg.max_batch, opts.max_seq_len);
                if (kv_check.warn) {
                    std::fprintf(stderr, "[spark.cu] WARNING: %s\n", kv_check.message.c_str());
                }
            }
            sched_cfg.special_ids = tokenizer.special();
            sched_cfg.enable_think_guard = enable_think_guard;
            sched_cfg.prefill_chunk_tokens = chonk::kDefaultPrefillChunkTokens;
            if (const int v = chonk::parse_prefill_chunk_env(); v > 0) {
                sched_cfg.prefill_chunk_tokens = v;
            }
            sched_cfg.prefill_token_budget_per_tick = sched_cfg.prefill_chunk_tokens;
            sched_cfg.is_paragraph_boundary = [&](int32_t tok) {
                std::string_view b = tokenizer.token_bytes(tok, false);
                return b.find('\n') != std::string_view::npos;
            };

            const bool default_stoch_tree5 = (!set_spec_tree && (opts.gdp_state_fp16 || opts.w1_bitplane_c > 0.0f));
            // Wave 5E (Specialist 5): Pre-warm batch CUDA Graphs at startup (eliminates 2.4-3.5s lazy capture storms at C16/C32!)
            if (sched_cfg.max_batch >= 2 && opts.enable_cuda_graph &&
                !env_bool("SPARK_SKIP_GRAPH_PREWARM", false)) {
                eng.prewarm_batch_graphs(sched_cfg.max_batch);
            }
            NemoChonkBatchBackend backend(eng, vision_enc.is_loaded() ? &vision_enc : nullptr,
                                          tokenizer, sched_cfg.max_batch, mtp_depth, default_stoch_tree5);
            chonk::ContinuousBatchScheduler sched(backend, sched_cfg);
            sched.start();

            chonk::HttpServer server(scfg, tokenizer, sched);
            server.set_kv_metrics_fn([&eng]() {
                chonk::KvPoolMetrics km;
                km.kv_pool_used_tokens = eng.kv_pool_used_tokens();
                km.kv_pool_total_tokens = eng.kv_pool_total_tokens();
                km.prefix_cache_entries = eng.prefix_cache_count();
                return km;
            });
            chonk::set_prefix_match_probe_fn([&eng](const std::vector<int32_t>& prompt_ids) -> int32_t {
                return static_cast<int32_t>(eng.find_prefix_cache_match_len(prompt_ids));
            });
            g_stop_requested.store(false);
            std::signal(SIGINT, signal_handler);
            std::signal(SIGTERM, signal_handler);
#ifdef SIGPIPE
            std::signal(SIGPIPE, SIG_IGN);
#endif

            std::string serr;
            int bound = server.start(&serr);
            if (bound <= 0) { sched.stop(); throw std::runtime_error("HttpServer start failed: " + serr); }
            std::printf("[spark.cu v12.2.0] Serving %s on http://%s:%d\n"
                        "  Engine  : B=1..%d continuous batch | MTP=%d (eagle3_3tap=%d, dyn_morph=%d, morph=%d(tau=%.2f), while=%d, spec_tree=%d, dyn_max=%d, conf=%.2f, sam=K31:%d, bmtp_max=%d) | PEagle3=%d(B=%d,ar=%d) | DFlash2=%d(B=%d,%s) | DFlashV10=%d | max_seq=%d | kv_pool=%d tok | prefix_slots=%d\n"
                        "  Weights : gdp=%s(wo_fp8=%d,kl_arb=%d) dsa=%s sh=%s dn=%s lat=%s lm=%s(fast=%d) router=%s sym_int4=%d mtp=%s(moe=%s,k=%d,fp8kv=%d) moe=%s(k_min=%d,sched=%d,mass=%.3f,ratio=%.3f,dual=%d,mxfp4_s2=%d,keep_pf=%d) | draft=%d(vocab=%d)\n"
                        "  V9/V10  : fitq=%d(nm=%d,w1=%d,w2=%d,c=%.2f,maxM=%d) qtip_w1=%d(c=%.2f) w1_bp_c=%.2f(cs=%.2f,inp=%d) gdp_fp16=%d sh_w2_v10=%d w2_det=%d bushy5=%d dosa10=%d sp24=%d | w1_spec_c=%.2f(tau=%.2f,r1=%d) wo_topk=%d gdp_fp8s=%d(fuse_on=%d) w2_c4=%d w2_mlp768=%d | sparse_w2=%d(tau=%.3f) gdp_v8=%d pdl=%d prefill_v8=%d dsa_v8=%d vmm_kv=%d mtp_kv_ref=%d gpu_lev=%d | fp8_pf=%d nvfp4_pf=%d w4a4_pf=%d\n"
                        "  Features: vision=%d(fp8=%d) | think_guard=%d | auth=%d | sam_tree=%d | gdp_pp=%d | c1_l2=%dMiB | v13_moe_split=%d | [TOOL_CALLS]=1 | include_usage=1\n"
                        "  Endpoints: /v1/chat/completions, /v1/completions, /v1/messages, /tokenize, /v1/tokenize, /v1/models, /health, /metrics\n",
                        model_id.c_str(), host.c_str(), bound,
                        sched_cfg.max_batch, mtp_depth, int(eng.has_eagle3_3tap()), int(opts.v10_dyn_morph), int(opts.mtp_morph), opts.mtp_morph_tau, int(opts.mtp_while), opts.spec_tree_nodes, opts.max_mtp_depth, opts.mtp_conf_thresh, int(opts.enable_prompt_lookup), opts.batch_mtp_max_b,
                        int(eng.peagle3_loaded()), eng.peagle3_block_size(), int(eng.peagle3_is_ar()),
                        int(eng.dflash_loaded()), eng.dflash_block_size(), weight_dtype_str(opts.quant_dflash), int(eng.dflash_v10_loaded()),
                        opts.max_seq_len, eng.kv_pool_total_tokens(), opts.prefix_cache_slots,
                        weight_dtype_str(opts.quant_gdp), int(opts.keep_gdp_wo_fp8), int(opts.v9_kl_arbitrage), weight_dtype_str(opts.quant_dsa), weight_dtype_str(opts.quant_shared),
                        weight_dtype_str(opts.quant_dense), weight_dtype_str(opts.quant_latent),
                        weight_dtype_str(opts.quant_lm_head), int(opts.fast_lm_head), weight_dtype_str(opts.quant_router), int(opts.sym_int4),
                        weight_dtype_str(opts.quant_mtp), moe_quant_mode_str(opts.mtp_moe_quant), opts.mtp_moe_k, int(opts.mtp_fp8_kv),
                        moe_quant_mode_str(opts.quant_moe), opts.moe_k_min, opts.moe_k_schedule, opts.moe_mass_thresh, opts.moe_adaptive_ratio, int(opts.dual_stream_moe), int(opts.use_mxfp4_s2), int(opts.keep_mxfp4_prefill),
                        int(opts.draft_head), opts.draft_vocab_size,
                        int(!opts.fitq_eora_file.empty()), int(opts.fitq_nonmoe), int(opts.fitq_w1), int(opts.fitq_w2), opts.fitq_eora_c, opts.fitq_max_m,
                        int(!opts.qtip_eora_w1_file.empty()), opts.qtip_eora_c,
                        opts.w1_bitplane_c, opts.w1_bitplane_csign, int(opts.w1_bitplane_inplace), int(opts.gdp_state_fp16), int(opts.shared_w2_sparse_v10), int(opts.w2_mlp768_det), int(opts.bushy_tree5), int(opts.dosa_v10), int(opts.prefill_sp24),
                        opts.w1_spectral_c, opts.w1_spectral_tau, int(opts.w1_spectral_r1), opts.v9_kl_arb_wo_topk, int(opts.gdp_state_fp8), int(opts.fuse_onorm_gated), int(opts.w2_cluster4), int(opts.w2_mlp768),
                        int(opts.use_sparse_w2), opts.relu2_tau, int(opts.use_gdp_v8), int(opts.enable_pdl), int(opts.use_prefill_v8), int(opts.use_dsa_v8), int(opts.use_vmm_kv), int(opts.use_mtp_kv_refresh), int(opts.use_gpu_leviathan),
                        int(opts.use_fp8_prefill), int(opts.use_nvfp4_prefill), int(opts.use_w4a4_moe_prefill),
                        int(vision_enc.is_loaded()), int(vision_enc.is_fp8()), int(enable_think_guard),
                        int(!scfg.api_key.empty()), int(opts.sam_tree_v12), int(opts.gdp_pingpong_swap_v12),
                        eng.effective_c1_l2_persist_mib(), int(opts.v13_mxfp4_split));
            std::fflush(stdout);
            while (!g_stop_requested.load(std::memory_order_relaxed) && server.is_running()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            std::printf("[spark.cu] Shutdown requested, stopping HTTP server & scheduler cleanly...\n");
            std::fflush(stdout);
            server.stop();
            chonk::set_prefix_match_probe_fn(nullptr);
            sched.stop();
            return 0;
        }

        // CLI Generation mode
        if (!prompt_text.empty()) {
            chonk::ChatMessage msg;
            msg.role = "user";
            msg.content = prompt_text;
            prompt_ids = tokenizer.format_chat_v15({msg});
        } else if (prompt_ids.empty()) {
            prompt_ids = {1, 22177, 1047};
        }

        chonk::SamplingParams sp;
        sp.temperature = temperature;
        sp.max_tokens = max_tokens;
        int32_t eos_id = has_tok ? tokenizer.special().eos : 2;

        std::vector<int32_t> generated;
        chonk::StreamingUtf8Decoder utf8_dec;
        std::string utf8_buf;
        chonk::GenerationStats stats;

        run_generation_core(eng, has_tok ? &tokenizer : nullptr, prompt_ids, sp, mtp_depth, eos_id, [&](int32_t tok) {
            generated.push_back(tok);
            if (has_tok) {
                utf8_buf.clear();
                utf8_dec.push(tokenizer.token_bytes(tok, false), utf8_buf);
                if (!utf8_buf.empty()) {
                    std::fwrite(utf8_buf.data(), 1, utf8_buf.size(), stdout);
                    std::fflush(stdout);
                }
            }
            return true;
        }, stats);

        double dec_toks = std::max(0, stats.completion_tokens - 1);
        double tps = (stats.decode_ms > 0.0 && dec_toks > 0) ? (dec_toks / (stats.decode_ms / 1e3)) : 0.0;
        std::printf("\n\n=== Generation Report (MTP=%d, graph=%d, gdp=%s, sh=%s, dn=%s, lat=%s, lm=%s, draft=%d[%zu], h2_moe=%d) ===\n",
                    mtp_depth, int(opts.enable_cuda_graph),
                    weight_dtype_str(opts.quant_gdp), weight_dtype_str(opts.quant_shared),
                    weight_dtype_str(opts.quant_dense), weight_dtype_str(opts.quant_latent),
                    weight_dtype_str(opts.quant_lm_head), int(opts.draft_head),
                    opts.draft_shortlist_ids.size(), int(opts.use_h2_moe));
        std::printf("  Prefill: %d tok in %.2f ms (%.1f tok/s)\n",
                    stats.prompt_tokens, stats.prefill_ms, stats.prompt_tokens / (stats.prefill_ms / 1e3));
        std::printf("  Decode : %d tok in %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
                    static_cast<int>(dec_toks), stats.decode_ms, tps,
                    dec_toks > 0 ? stats.decode_ms / dec_toks : 0.0);
        if (stats.mtp_proposed > 0) {
            if (eng.dflash_loaded()) {
                int df_k = std::max(1, eng.dflash_block_size() - 1);
                int rounds = std::max(1, (stats.mtp_proposed + df_k - 1) / df_k);
                std::printf("  DFlash2 : B=%d (%s), ~%d rounds, avg emitted=%.2f tok/round (draft acc=%.1f%%, acc=%d/%d)\n",
                            eng.dflash_block_size(), weight_dtype_str(opts.quant_dflash), rounds,
                            dec_toks / rounds,
                            100.0 * static_cast<double>(stats.mtp_accepted) / stats.mtp_proposed,
                            stats.mtp_accepted, stats.mtp_proposed);
            } else {
                int eff_mtp = std::max(3, std::min(6, mtp_depth));
                int rounds = stats.mtp_proposed / eff_mtp;
                std::printf("  MTP-%d  : %d rounds, avg emitted=%.2f tok/round (draft acc=%.1f%%)\n",
                            eff_mtp, rounds, dec_toks / std::max(1, rounds),
                            100.0 * static_cast<double>(stats.mtp_accepted) / stats.mtp_proposed);
            }
        }
        std::printf("  Token IDs:");
        for (int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
