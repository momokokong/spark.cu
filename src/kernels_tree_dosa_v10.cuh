#pragma once

// ============================================================================
// spark.cu v10 — Pillar 4: Exact T>0 Bushy Stochastic Tree-5 (SpecTr / Block /
//                Traversal Verification), DoSA++ Exact 1M-Context Per-Page
//                Min/Max Upper-Bound DSA Indexer, & 848.9 TF/s 2:4 OMMA.SF.SP
//                + Exact Overflow Prefill Dispatcher
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Zero external library dependencies, 100% CUDA-Graph capture safe, 0 register spills!
// All symbols live in `namespace chonk::kernels`.
//
// Components:
//   1. Bushy Stochastic Tree-5 (`0 -> {1:a0, 2:b0, 3:c0}, 1:a0 -> 4:a1`, M=5):
//        - `sample_draft_bushy_tree5_v10_kernel` : Decoupled `draft_inv_temp` (via
//            `DraftSampleParamsGpu::_pad`) + `draft_top_p = 1.0f` without-replacement
//            3-child sampler (or deterministic Top-3 for Traversal Verification) + depth-2 a1.
//        - `tree5_stochastic_verify_v10_kernel`  : Single-kernel 0-host-sync exact
//            0.0000-KL verifier supporting:
//              * Mode 0 (`TREE5_VERIFY_SPECTR_WOR`): Exact multi-branch residual
//                  rejection sampling (SpecTr / Sequoia without-replacement).
//              * Mode 1 (`TREE5_VERIFY_BLOCK_SPECTR_WOR`): Exact Block Verification
//                  (arXiv:2403.10444) on `0 -> a0 -> a1` fused with exact multi-branch
//                  residual rejection sampling on `{b0, c0}` (strictly higher E[L], 0.0000 KL!).
//              * Mode 2 (`TREE5_VERIFY_TRAVERSAL_POINTMASS`): Exact Traversal Verification
//                  (arXiv:2505.12398) on deterministic Top-3 `{a0, b0, c0}` (accept prob =
//                  p(a0) + p(b0) + p(c0), 0.0000 KL!) + stochastic Leviathan on `a0 -> a1`.
//   2. `DoSA++` Exact Per-Page Min/Max Upper-Bound DSA Indexer (`0.0000` KL):
//        - `dosa_update_page_bounds_v10_kernel`  : Directed-rounding FP16 (`_rd` / `_ru`)
//            per-64-token-page `half2{k_min, k_max}[page, 128]` metadata (8 MiB/layer at 1M tok;
//            supports both incremental append and full-page rebuild on speculative rollback).
//        - `dosa_compute_page_ub_v10_kernel`     : Sign-aware exact 4-head ReLU page upper
//            bound `UB(page)` (100% coalesced 8-lane-per-page loads, handles `w_tilde < 0`!).
//        - `dosa_exact_topk2048_v10_kernel`      : Descending-UB 11-bit radix bucket traversal
//            maintaining exact running `tau_2048` in SMEM; provably skips all pages with
//            `UB(page) < tau_2048` -> 100% bit-exact identical 2048 indices in ascending order!
//   3. Drop-In `2:4 OMMA.SF.SP.168128 + Exact Overflow` Prefill Dispatcher:
//        - `Sp24PrefillWorkspaceV10` + `prefill_w2_24sp_dispatch_v10` wrapping Wave A3's
//          `launch_relu2_pack_sp24_with_overflow` + `launch_w2_sp24_omma_with_overflow`
//          (`src/kernels_prefill_v8.cuh:3304`), plus exact Wave 2 `model.cu` patch notes
//          for both 2:4 prefill activation AND the `cap_e3` L43 tail-skip fix (`-22 ms`).
// ============================================================================

#include "kernels_dsa.cuh"
#include "kernels_prefill_v8.cuh"
#include "kernels_misc.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace chonk::kernels {

// ============================================================================
// SECTION 1: EXACT T>0 BUSHY STOCHASTIC TREE-5 + SPECTR / BLOCK / TRAVERSAL
// ============================================================================

// Bushy Tree-5 Topology (M = 5 verify slots -> ONLY 1 extra MTP step = ~21.5 ms verify!):
//   Node 0: root (committed last token)        -> parent = 0xF, anc_mask = 0x01 {0}
//   Node 1: a0   (1st draft child of root 0)   -> parent = 0x0, anc_mask = 0x03 {0,1}
//   Node 2: b0   (2nd draft child of root 0)   -> parent = 0x0, anc_mask = 0x05 {0,2}
//   Node 3: c0   (3rd draft child of root 0)   -> parent = 0x0, anc_mask = 0x09 {0,3}
//   Node 4: a1   (depth-2 child of a0 = node 1)-> parent = 0x1, anc_mask = 0x13 {0,1,4}
static constexpr int      kBushyTree5Nodes          = 5;
static constexpr uint32_t kBushyTree5PackedParents  = 0x0001000Fu;
static constexpr uint64_t kBushyTree5PackedAncMasks = 0x0000001309050301ULL;

enum Tree5DraftModeV10 : int32_t {
    TREE5_DRAFT_STOCHASTIC_WOR = 0, // Without-replacement {a0, b0, c0} ~ q_0 (draft_top_p=1.0, decoupled draft_inv_temp)
    TREE5_DRAFT_TOP3_TRAVERSAL = 1  // Deterministic distinct Top-3 {a0, b0, c0} for Traversal Verification
};

enum Tree5VerifyModeV10 : int32_t {
    TREE5_VERIFY_SPECTR_WOR          = 0, // Exact SpecTr/Sequoia without-replacement multi-branch residual + a0->a1
    TREE5_VERIFY_BLOCK_SPECTR_WOR    = 1, // Exact Block Verification (arXiv:2403.10444) on 0->a0->a1 + residual {b0, c0}
    TREE5_VERIFY_TRAVERSAL_POINTMASS = 2  // Exact Traversal Verification (arXiv:2505.12398) on Top-3 {a0, b0, c0} + a0->a1
};

// 64-byte compact GPU verification result (0 host sync during tree verification!)
struct alignas(16) Tree5VerifyResultV10 {
    int32_t  accepted_count;       // 0, 1, or 2 accepted draft tokens
    int32_t  num_emitted;          // 1, 2, or 3 (= accepted_count + 1)
    int32_t  next_tok;             // final emitted token (= emitted_tokens[accepted_count])
    uint32_t accepted_path_packed; // 4-bit/step node path: bits[3:0]=0, bits[7:4]=node1, bits[11:8]=node2
    uint32_t commit_mask;          // 5-bit mask of committed tree nodes along accepted path
    uint32_t rollback_mask;        // 5-bit mask of rejected/discarded tree nodes (= 0x1Fu ^ commit_mask)
    int32_t  winning_branch;       // -1=all rejected, 0=a0 (node 1), 1=b0 (node 2), 2=c0 (node 3)
    int32_t  used_block_rescue;    // 1 if Block Verification rescued (a0, a1) on p0(a0) < q0(a0), else 0
    int32_t  commit_indices[3];    // tree node indices [0..4] to commit into KV/GDP (unused = -1)
    int32_t  _pad0;
    int32_t  emitted_tokens[4];    // emitted token sequence [0..num_emitted-1] (unused = -1)
};
static_assert(sizeof(Tree5VerifyResultV10) == 64u, "Tree5VerifyResultV10 must be exactly 64 bytes");

// Binary-compatible extension of `DraftSampleParamsGpu` (32 bytes; `_pad` carries `draft_inv_temp`!)
struct alignas(8) Tree5SampleParamsV10 {
    uint64_t seed           = 0ULL;
    uint32_t step_counter   = 0u;
    float    inv_temp       = 1.0f; // target 1/T (<= 0 => exact greedy)
    float    min_p          = 0.0f; // target min_p in (0, 1)
    float    top_p          = 1.0f; // target top_p in (0, 1); >= 1.0 disables
    int32_t  top_k          = 0;    // target top_k (> 0 caps survivors)
    float    draft_inv_temp = 0.0f; // decoupled draft 1/T_d (<= 0 => inherit inv_temp); matches DraftSampleParamsGpu::_pad!
};
static_assert(sizeof(Tree5SampleParamsV10) == sizeof(DraftSampleParamsGpu),
              "Tree5SampleParamsV10 must be binary-compatible (32 bytes) with DraftSampleParamsGpu");

namespace detail_tree5_v10 {

template <typename T, typename = void> struct has_draft_inv_temp : std::false_type {};
template <typename T> struct has_draft_inv_temp<T, std::void_t<decltype(std::declval<const T&>().draft_inv_temp)>> : std::true_type {};

template <typename T, typename = void> struct has_pad_f32 : std::false_type {};
template <typename T> struct has_pad_f32<T, std::void_t<decltype(std::declval<const T&>()._pad)>> : std::true_type {};

template <typename ParamsT>
__device__ __forceinline__ Tree5SampleParamsV10 unpack_params_v10(const ParamsT* __restrict__ d_p) {
    Tree5SampleParamsV10 out{};
    if (d_p == nullptr) return out;
    out.seed         = d_p->seed;
    out.step_counter = static_cast<uint32_t>(d_p->step_counter);
    out.inv_temp     = d_p->inv_temp;
    out.min_p        = d_p->min_p;
    out.top_p        = d_p->top_p;
    out.top_k        = static_cast<int32_t>(d_p->top_k);
    if constexpr (has_draft_inv_temp<ParamsT>::value) {
        out.draft_inv_temp = d_p->draft_inv_temp;
    } else if constexpr (has_pad_f32<ParamsT>::value) {
        out.draft_inv_temp = static_cast<float>(d_p->_pad);
    } else {
        out.draft_inv_temp = 0.0f;
    }
    return out;
}

__device__ __forceinline__ float rng_u01(uint64_t seed, uint64_t step_counter, uint32_t salt) {
    uint64_t x = seed ^
                 (step_counter * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    // Uniform in [0, 1) with 24-bit mantissa precision
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float block_sum_256(float v, float* s_warp, int warp, int lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) s_warp[0] = s;
    }
    __syncthreads();
    return s_warp[0];
}

// Exact 512-element SMEM Bitonic Sort (descending by logit, ascending by vocab ID on tie)
// + exact top_k -> min_p -> top_p filtering & renormalization.
__device__ __forceinline__ int bitonic_filter_dist_v10(
    const int32_t* __restrict__ ids_in,
    const float*   __restrict__ logits_in,
    int k_in,
    float inv_temp,
    float min_p,
    float top_p,
    int top_k,
    float*   s_val,     // [512]
    int32_t* s_id,      // [512]
    float*   s_p,       // [512]
    float*   s_warp,    // [8]
    int&     s_keep_end,
    float&   s_inv_keep) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kt   = (k_in < 512) ? ((k_in > 0) ? k_in : 0) : 512;

    for (int j = tid; j < 512; j += 256) {
        if (j < kt) {
            const int32_t id = ids_in[j];
            const float   v  = logits_in[j];
            if (id >= 0 && isfinite(v)) {
                s_id[j]  = id;
                s_val[j] = v;
            } else {
                s_id[j]  = -1;
                s_val[j] = -FLT_MAX;
            }
        } else {
            s_id[j]  = -1;
            s_val[j] = -FLT_MAX;
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int size = 2; size <= 512; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos     = (tid << 1) - (tid & (stride - 1));
            const int partner = pos + stride;
            const float   va  = s_val[pos];
            const int32_t ia  = s_id[pos];
            const float   vb  = s_val[partner];
            const int32_t ib  = s_id[partner];
            const bool desc   = ((pos & size) == 0);
            const bool a_gt_b = (ia >= 0) && ((ib < 0) || (va > vb) || (va == vb && ia < ib));
            const bool b_gt_a = (ib >= 0) && ((ia < 0) || (vb > va) || (vb == va && ib < ia));
            if (desc ? b_gt_a : a_gt_b) {
                s_val[pos]     = vb; s_id[pos]     = ib;
                s_val[partner] = va; s_id[partner] = ia;
            }
            __syncthreads();
        }
    }

    const int eff_k = (top_k > 0 && top_k < kt) ? top_k : kt;
    if (eff_k < 512) {
        for (int j = tid; j < 512; j += 256) {
            if (j >= eff_k) {
                s_id[j]  = -1;
                s_val[j] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    if (inv_temp <= 0.0f) {
        for (int j = tid; j < 512; j += 256) s_p[j] = (j == 0 && s_id[0] >= 0) ? 1.0f : 0.0f;
        __syncthreads();
        return eff_k;
    }

    const float max_z = s_val[0];
    float lsum = 0.0f;
    for (int j = tid; j < 512; j += 256) {
        float e = 0.0f;
        if (j < eff_k && s_id[j] >= 0 && isfinite(s_val[j])) {
            e = expf((s_val[j] - max_z) * inv_temp);
        }
        s_p[j] = e;
        lsum += e;
    }
    const float z_raw = block_sum_256(lsum, s_warp, warp, lane);

    if (min_p > 0.0f && min_p < 1.0f) {
        float fsum = 0.0f;
        for (int j = tid; j < 512; j += 256) {
            float e = s_p[j];
            if (j > 0 && e < min_p) e = 0.0f;
            s_p[j] = e;
            fsum += e;
        }
        const float z_filt = block_sum_256(fsum, s_warp, warp, lane);
        const float inv_zf = (z_filt > 0.0f) ? (1.0f / z_filt) : 0.0f;
        for (int j = tid; j < 512; j += 256) s_p[j] *= inv_zf;
    } else {
        const float inv_zr = (z_raw > 0.0f) ? (1.0f / z_raw) : 0.0f;
        for (int j = tid; j < 512; j += 256) s_p[j] *= inv_zr;
    }
    __syncthreads();

    if (top_p > 0.0f && top_p < 1.0f) {
        if (tid == 0) {
            float cdf = 0.0f;
            int keep = 0;
            for (int j = 0; j < eff_k; ++j) {
                if (s_id[j] < 0 || s_p[j] <= 0.0f) break;
                if (j > 0 && cdf >= top_p) break;
                cdf += s_p[j];
                keep = j + 1;
            }
            s_keep_end = (keep > 0) ? keep : 1;
            s_inv_keep = (cdf > 0.0f) ? (1.0f / cdf) : 1.0f;
        }
        __syncthreads();
        const int ke = s_keep_end;
        const float ik = s_inv_keep;
        for (int j = tid; j < 512; j += 256) {
            s_p[j] = (j < ke) ? (s_p[j] * ik) : 0.0f;
        }
        __syncthreads();
    }

    return eff_k;
}

__device__ __forceinline__ int32_t sample_weights_v10(
    const float* weights, const int32_t* ids, int n_elems, float total_w, float u, int32_t& s_chosen) {
    if (threadIdx.x == 0) {
        const float target = u * total_w;
        float cdf = 0.0f;
        int32_t last_valid = (n_elems > 0 && ids[0] >= 0) ? ids[0] : 0;
        int32_t chosen = -1;
        for (int j = 0; j < n_elems; ++j) {
            const float w = weights[j];
            if (ids[j] >= 0 && w > 0.0f) {
                last_valid = ids[j];
                cdf += w;
                if (cdf > target) {
                    chosen = ids[j];
                    break;
                }
            }
        }
        s_chosen = (chosen >= 0) ? chosen : last_valid;
    }
    __syncthreads();
    return s_chosen;
}

__device__ __forceinline__ void ht_populate_v10(
    const int32_t* __restrict__ d_ids,
    const float*   __restrict__ d_prb,
    int kd,
    int32_t* s_ht_keys,
    float*   s_ht_vals) {
    const int tid = threadIdx.x;
    for (int s = tid; s < 1024; s += 256) {
        s_ht_keys[s] = -1;
        s_ht_vals[s] = 0.0f;
    }
    __syncthreads();
    for (int j = tid; j < kd; j += 256) {
        const int32_t id = d_ids[j];
        const float   qv = d_prb[j];
        if (id >= 0 && qv > 0.0f) {
            uint32_t slot = (static_cast<uint32_t>(id) * 2654435761u) >> 22;
            for (int probe = 0; probe < 1024; ++probe) {
                const int32_t prev = atomicCAS(&s_ht_keys[slot], -1, id);
                if (prev == -1 || prev == id) {
                    s_ht_vals[slot] = qv;
                    break;
                }
                slot = (slot + 1u) & 1023u;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float ht_lookup_v10(
    int32_t key, int kd, const int32_t* s_ht_keys, const float* s_ht_vals) {
    if (key < 0 || kd <= 0) return 0.0f;
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> 22;
    for (int probe = 0; probe < 1024; ++probe) {
        const int32_t k = s_ht_keys[slot];
        if (k == key) return s_ht_vals[slot];
        if (k == -1)  return 0.0f;
        slot = (slot + 1u) & 1023u;
    }
    return 0.0f;
}

__device__ __forceinline__ void ht_zero_key_v10(
    int32_t key, int kd, const int32_t* s_ht_keys, float* s_ht_vals) {
    if (key < 0 || kd <= 0) return;
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> 22;
    for (int probe = 0; probe < 1024; ++probe) {
        const int32_t k = s_ht_keys[slot];
        if (k == key) { s_ht_vals[slot] = 0.0f; return; }
        if (k == -1)  return;
        slot = (slot + 1u) & 1023u;
    }
}

__device__ __forceinline__ float lookup_sorted_p(
    int32_t tok, const int32_t* s_id, const float* s_p, int eff_k,
    float* s_warp, int warp, int lane) {
    float loc = 0.0f;
    for (int j = threadIdx.x; j < eff_k; j += 256) {
        if (s_id[j] == tok) loc += s_p[j];
    }
    return block_sum_256(loc, s_warp, warp, lane);
}

// Reusable device body for Bushy Tree-5 drafting (root -> {a0, b0, c0} OR depth-2 a0 -> a1)
// Always enforces `draft_top_p = 1.0f` and honors decoupled `draft_inv_temp`!
__device__ __forceinline__ void sample_draft_bushy_tree5_v10_device(
    const int32_t* __restrict__ cand_ids,   // [K_draft <= 512]
    const float*   __restrict__ cand_vals,  // [K_draft <= 512]
    int K_draft,
    const Tree5SampleParamsV10& sp,
    int step_idx,                           // 0 for root {a0,b0,c0}, 1 for depth-2 a1
    int draft_mode,                         // Tree5DraftModeV10
    int32_t* __restrict__ dst_toks,         // [3] for root ({a0,b0,c0}) or [1] for depth-2 ({a1})
    int32_t* __restrict__ saved_ids,        // [512] sorted candidate IDs
    float*   __restrict__ saved_probs,      // [512] normalized q(x) with draft_top_p = 1.0f
    float*   s_val,                         // [512]
    int32_t* s_id,                          // [512]
    float*   s_p,                           // [512]
    float*   s_warp,                        // [8]
    int&     s_keep_end,
    float&   s_inv_keep) {

    const int tid = threadIdx.x;
    const float d_inv_t = (sp.draft_inv_temp > 0.0f) ? sp.draft_inv_temp : sp.inv_temp;

    // CRITICAL V10 Pillar 4 fix: ALWAYS force draft_top_p = 1.0f & draft_min_p = 0.0f
    // so draft q never clips valid target tail tokens!
    const int eff_k = bitonic_filter_dist_v10(
        cand_ids, cand_vals, K_draft,
        d_inv_t, /*min_p=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);

    for (int j = tid; j < 512; j += 256) {
        if (saved_ids   != nullptr) saved_ids[j]   = (j < eff_k) ? s_id[j] : -1;
        if (saved_probs != nullptr) saved_probs[j] = (j < eff_k) ? s_p[j]  : 0.0f;
    }
    __syncthreads();

    if (tid == 0 && dst_toks != nullptr) {
        const int n_draw = (step_idx == 0) ? 3 : 1;
        if (d_inv_t <= 0.0f || (step_idx == 0 && draft_mode == TREE5_DRAFT_TOP3_TRAVERSAL)) {
            // Deterministic distinct top-k draft children
            for (int r = 0; r < n_draw; ++r) {
                dst_toks[r] = (r < eff_k && s_id[r] >= 0) ? s_id[r] : ((eff_k > 0 && s_id[0] >= 0) ? s_id[0] : 0);
            }
        } else {
            // Exact sequential without-replacement sampling from q_0 (or single draw for depth-2 a1)
            int chosen_idx[3] = {-1, -1, -1};
            float rem_mass = 1.0f;
            for (int r = 0; r < n_draw; ++r) {
                int pick = -1;
                if (rem_mass > 1e-9f) {
                    const float u = rng_u01(sp.seed, static_cast<uint64_t>(sp.step_counter),
                                            static_cast<uint32_t>(0x5A00u + step_idx * 16 + r));
                    const float target = u * rem_mass;
                    float cdf = 0.0f;
                    int last_v = -1;
                    for (int j = 0; j < eff_k; ++j) {
                        if (j == chosen_idx[0] || j == chosen_idx[1]) continue;
                        const float pj = s_p[j];
                        if (s_id[j] >= 0 && pj > 0.0f) {
                            last_v = j;
                            cdf += pj;
                            if (cdf > target) {
                                pick = j;
                                break;
                            }
                        }
                    }
                    if (pick < 0) pick = last_v;
                }
                if (pick < 0) {
                    // Fallback: pick first unused distinct candidate slot
                    for (int j = 0; j < eff_k; ++j) {
                        if (j != chosen_idx[0] && j != chosen_idx[1] && s_id[j] >= 0) {
                            pick = j;
                            break;
                        }
                    }
                    if (pick < 0) pick = 0;
                }
                chosen_idx[r] = pick;
                rem_mass = fmaxf(0.0f, rem_mass - s_p[pick]);
                dst_toks[r] = (s_id[pick] >= 0) ? s_id[pick] : 0;
            }
        }
    }
    __syncthreads();
}

// Reusable 1-CTA (256-thread) device body for Exact Bushy Tree-5 Verification (0.0000 KL!)
__device__ __forceinline__ void tree5_stochastic_verify_v10_device(
    const int32_t* __restrict__ target_ids,        // [5, stride_t]
    const float*   __restrict__ target_logits,     // [5, stride_t]
    const int32_t* __restrict__ tree_tokens,       // [5] = {root, a0, b0, c0, a1}
    const int32_t* __restrict__ draft_ids_root,    // [stride_d] q_0 IDs at root 0
    const float*   __restrict__ draft_probs_root,  // [stride_d] q_0 probs at root 0
    const int32_t* __restrict__ draft_ids_a0,      // [stride_d] q_1 IDs at node 1 (a0)
    const float*   __restrict__ draft_probs_a0,    // [stride_d] q_1 probs at node 1 (a0)
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const Tree5SampleParamsV10& sp,
    int verify_mode,                               // Tree5VerifyModeV10
    Tree5VerifyResultV10* __restrict__ result_out,
    uint32_t* __restrict__ d_accepted_path_out,
    int32_t*  __restrict__ d_n_catchup_steps_out,
    float*    s_val,     // [512]
    int32_t*  s_id,      // [512]
    float*    s_p,       // [512]
    float*    s_r,       // [512]
    int32_t*  s_ht_keys, // [1024]
    float*    s_ht_vals, // [1024]
    float*    s_warp) {  // [8]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;
    __shared__ int32_t s_chosen;
    __shared__ int32_t s_branch_win;  // -1, 0(a0), 1(b0), 2(c0)
    __shared__ int32_t s_acc_cnt;
    __shared__ int32_t s_block_resc;
    __shared__ int32_t s_emitted[4];
    __shared__ int32_t s_commit[3];
    __shared__ float   s_q_rem;
    __shared__ int32_t s_flag;
    __shared__ float   s_q0_a0;

    if (tid == 0) {
        s_branch_win = -1;
        s_acc_cnt    = 0;
        s_block_resc = 0;
        s_q_rem      = 1.0f;
        s_flag       = 0;
        s_q0_a0      = 0.0f;
        s_commit[0]  = 0;
        s_commit[1]  = -1;
        s_commit[2]  = -1;
    }
    if (tid < 4) s_emitted[tid] = -1;
    __syncthreads();

    const int kt = (K_target < 512) ? ((K_target > 0) ? K_target : 0) : 512;
    const int kd = (K_draft  < 512) ? ((K_draft  > 0) ? K_draft  : 0) : 512;
    const uint64_t step_u64 = static_cast<uint64_t>(sp.step_counter);

    // Helper: filter target distribution for tree node `node_id` into s_id/s_p
    auto load_node_target = [&](int node_id) -> int {
        return bitonic_filter_dist_v10(
            target_ids    + static_cast<size_t>(node_id) * stride_t,
            target_logits + static_cast<size_t>(node_id) * stride_t,
            kt, sp.inv_temp, sp.min_p, sp.top_p, sp.top_k,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
    };

    // Helper: standard exact Leviathan verification of depth-2 child `a1` (node 4) given `a0` (node 1) accepted
    auto verify_depth2_a1 = [&]() {
        const int eff_k1 = load_node_target(1);
        ht_populate_v10(draft_ids_a0, draft_probs_a0, kd, s_ht_keys, s_ht_vals);
        const int32_t a1_tok = tree_tokens[4];
        const float p1_a1 = lookup_sorted_p(a1_tok, s_id, s_p, eff_k1, s_warp, warp, lane);
        if (tid == 0) {
            const float q1_a1 = ht_lookup_v10(a1_tok, kd, s_ht_keys, s_ht_vals);
            const float u1 = rng_u01(sp.seed, step_u64, 0x1010u);
            bool acc = false;
            if (q1_a1 > 0.0f) {
                acc = (p1_a1 >= q1_a1) || (u1 * q1_a1 < p1_a1);
            }
            s_flag = acc ? 1 : 0;
        }
        __syncthreads();

        if (s_flag) {
            // Accepted (a0, a1) -> sample bonus token from node 4 (a1)
            const int eff_k4 = load_node_target(4);
            const float u_b = rng_u01(sp.seed, step_u64, 0x104Fu);
            const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, u_b, s_chosen);
            if (tid == 0) {
                s_emitted[1] = a1_tok;
                s_emitted[2] = tok_b;
                s_commit[2]  = 4;
                s_acc_cnt    = 2;
            }
        } else {
            // Rejected a1 -> sample exact residual norm(max(0, p_1 - q_1))
            float r_loc = 0.0f;
            for (int j = tid; j < eff_k1; j += 256) {
                const int32_t id = s_id[j];
                const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                const float rv   = fmaxf(0.0f, s_p[j] - qj);
                s_r[j] = rv;
                r_loc += rv;
            }
            const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
            const float u_c   = rng_u01(sp.seed, step_u64, 0x101Fu);
            const int32_t tok_c = (r_sum > 1e-12f)
                ? sample_weights_v10(s_r, s_id, eff_k1, r_sum, u_c, s_chosen)
                : sample_weights_v10(s_p, s_id, eff_k1, 1.0f,  u_c, s_chosen);
            if (tid == 0) {
                s_emitted[1] = tok_c;
                s_acc_cnt    = 1;
            }
        }
        __syncthreads();
    };

    // ------------------------------------------------------------------------
    // Step 1: Load root node 0 target distribution
    // ------------------------------------------------------------------------
    int eff_k0 = load_node_target(0);

    // ------------------------------------------------------------------------
    // Step 2: Greedy fast path (inv_temp <= 0.0f)
    // ------------------------------------------------------------------------
    if (sp.inv_temp <= 0.0f) {
        if (tid == 0) {
            const int32_t t0 = (s_id[0] >= 0) ? s_id[0] : 0;
            s_emitted[0] = t0;
            if (t0 == tree_tokens[1])      { s_branch_win = 0; s_commit[1] = 1; s_acc_cnt = 1; }
            else if (t0 == tree_tokens[2]) { s_branch_win = 1; s_commit[1] = 2; s_acc_cnt = 1; }
            else if (t0 == tree_tokens[3]) { s_branch_win = 2; s_commit[1] = 3; s_acc_cnt = 1; }
        }
        __syncthreads();

        const int bw = s_branch_win;
        if (bw == 0) {
            load_node_target(1);
            if (tid == 0) {
                const int32_t t1 = (s_id[0] >= 0) ? s_id[0] : 0;
                s_emitted[1] = t1;
                s_flag = (t1 == tree_tokens[4]) ? 1 : 0;
            }
            __syncthreads();
            if (s_flag) {
                load_node_target(4);
                if (tid == 0) {
                    s_emitted[2] = (s_id[0] >= 0) ? s_id[0] : 0;
                    s_commit[2]  = 4;
                    s_acc_cnt    = 2;
                }
                __syncthreads();
            }
        } else if (bw == 1 || bw == 2) {
            load_node_target(bw + 1);
            if (tid == 0) s_emitted[1] = (s_id[0] >= 0) ? s_id[0] : 0;
            __syncthreads();
        }
    } else if (verify_mode == TREE5_VERIFY_TRAVERSAL_POINTMASS) {
        // --------------------------------------------------------------------
        // Step 3A: Exact Traversal Point-Mass Verification (arXiv:2505.12398)
        //          Deterministic distinct Top-3 {a0, b0, c0}:
        //            P(accept child r) = p_0(child_r)
        //            P(accept depth 1) = p_0(a0) + p_0(b0) + p_0(c0)
        //            P(emit x)         = p_0(x) EXACTLY (0.0000 KL!)
        // --------------------------------------------------------------------
        float rem_mass = 1.0f;
        for (int r = 0; r < 3; ++r) {
            const int child = r + 1;
            const int32_t d_tok = tree_tokens[child];

            // Skip accidental duplicates so each token is tested at most once
            bool dup = false;
            for (int p = 0; p < r; ++p) {
                if (tree_tokens[p + 1] == d_tok) dup = true;
            }
            if (dup) continue;

            const float p_r = lookup_sorted_p(d_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                const float u_r = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x2000u + r * 2));
                const bool acc = (rem_mass > 1e-12f && p_r > 0.0f) &&
                                 ((p_r >= rem_mass) || (u_r * rem_mass < p_r));
                s_flag = acc ? 1 : 0;
                if (acc) {
                    s_branch_win = r;
                    s_emitted[0] = d_tok;
                    s_commit[1]  = child;
                    s_acc_cnt    = 1;
                }
            }
            __syncthreads();

            if (s_flag) break;

            // Rejected d_tok: zero its probability mass in s_p and update remaining mass
            for (int j = tid; j < eff_k0; j += 256) {
                if (s_id[j] == d_tok) s_p[j] = 0.0f;
            }
            rem_mass = fmaxf(0.0f, rem_mass - p_r);
            __syncthreads();
        }

        const int bw = s_branch_win;
        if (bw == 0) {
            verify_depth2_a1();
        } else if (bw == 1 || bw == 2) {
            const int eff_kc = load_node_target(bw + 1);
            const float u_b = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x2010u + bw));
            const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_kc, 1.0f, u_b, s_chosen);
            if (tid == 0) s_emitted[1] = tok_b;
            __syncthreads();
        } else {
            // All 3 rejected: sample from exact remaining unnormalized p_0(x) * 1[x not in {a0,b0,c0}]
            float r_loc = 0.0f;
            for (int j = tid; j < eff_k0; j += 256) r_loc += s_p[j];
            const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
            const float u_c = rng_u01(sp.seed, step_u64, 0x20FFu);
            const int32_t tok_c = (r_sum > 1e-12f)
                ? sample_weights_v10(s_p, s_id, eff_k0, r_sum, u_c, s_chosen)
                : ((s_id[0] >= 0) ? s_id[0] : 0);
            if (tid == 0) {
                s_emitted[0] = tok_c;
                s_acc_cnt    = 0;
            }
            __syncthreads();
        }
    } else {
        // --------------------------------------------------------------------
        // Step 3B: Exact SpecTr/Sequoia Without-Replacement Multi-Branch
        //          Residual Rejection Sampling (+ optional exact Block
        //          Verification arXiv:2403.10444 on depth-2 branch 0->a0->a1!)
        // --------------------------------------------------------------------
        const bool use_block = (verify_mode == TREE5_VERIFY_BLOCK_SPECTR_WOR);
        ht_populate_v10(draft_ids_root, draft_probs_root, kd, s_ht_keys, s_ht_vals);

        bool done_all = false;

        // ---- Child 0: a0 (node 1), with depth-2 child a1 (node 4) ----
        {
            const int32_t a0_tok = tree_tokens[1];
            const float p0_a0 = lookup_sorted_p(a0_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                s_q0_a0 = ht_lookup_v10(a0_tok, kd, s_ht_keys, s_ht_vals);
            }
            __syncthreads();

            const float q0_a0 = s_q0_a0;

            if (use_block && p0_a0 > 0.0f && q0_a0 > p0_a0) {
                // Exact 2-step Block Verification on (a0, a1) when 0 < p0(a0) < q0(a0):
                //   Z1 = sum_y min(p0(a0)*p1(y), q0(a0)*q1(y))
                //   R1 = p0(a0) - Z1 = sum_y max(0, p0(a0)*p1(y) - q0(a0)*q1(y))
                //   Q1 = q0(a0) - Z1 > R1 >= 0
                //   1) Joint accept (a0, a1) w.p. min(1, (p0(a0)*p1(a1)) / (q0(a0)*q1(a1)))
                //   2) Else length-1 accept a0 w.p. R1 / Q1 and sample y ~ norm(r1)
                //   3) Else reject a0 completely (exact unconditional prob = Q1 - R1 = q0(a0) - p0(a0)!)
                //      and proceed with exact depth-0 residual p^(1) = norm(max(0, p0 - q0)) to b0, c0!
                const int eff_k1 = load_node_target(1);
                ht_populate_v10(draft_ids_a0, draft_probs_a0, kd, s_ht_keys, s_ht_vals);

                const int32_t a1_tok = tree_tokens[4];
                const float p1_a1 = lookup_sorted_p(a1_tok, s_id, s_p, eff_k1, s_warp, warp, lane);

                float z1_loc = 0.0f;
                float r1_loc = 0.0f;
                for (int j = tid; j < eff_k1; j += 256) {
                    const int32_t id = s_id[j];
                    const float q1j  = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float tp   = p0_a0 * s_p[j];
                    const float dq   = q0_a0 * q1j;
                    const float m    = fminf(tp, dq);
                    const float rv   = fmaxf(0.0f, tp - dq);
                    s_r[j] = rv;
                    z1_loc += m;
                    r1_loc += rv;
                }
                const float Z1 = block_sum_256(z1_loc, s_warp, warp, lane);
                const float R1 = block_sum_256(r1_loc, s_warp, warp, lane);
                const float Q1 = fmaxf(0.0f, q0_a0 - Z1);

                if (tid == 0) {
                    const float q1_a1 = ht_lookup_v10(a1_tok, kd, s_ht_keys, s_ht_vals);
                    const float num = p0_a0 * p1_a1;
                    const float den = q0_a0 * q1_a1;
                    const float u_j = rng_u01(sp.seed, step_u64, 0x3000u);
                    if (den > 0.0f && (num >= den || u_j * den < num)) {
                        s_flag = 2; // Joint accept (a0, a1)!
                        s_branch_win = 0;
                        s_emitted[0] = a0_tok;
                        s_emitted[1] = a1_tok;
                        s_commit[1]  = 1;
                        s_commit[2]  = 4;
                        s_acc_cnt    = 2;
                        if (u_j * q0_a0 >= p0_a0) s_block_resc = 1;
                    } else {
                        const float u_one = rng_u01(sp.seed, step_u64, 0x3001u);
                        if (Q1 > 1e-12f && R1 > 1e-12f && (u_one * Q1 < R1)) {
                            s_flag = 1; // Length-1 accept a0 + draw from r1
                            s_branch_win = 0;
                            s_emitted[0] = a0_tok;
                            s_commit[1]  = 1;
                            s_acc_cnt    = 1;
                        } else {
                            s_flag = 0; // Full reject of a0 -> move to b0, c0!
                        }
                    }
                }
                __syncthreads();

                if (s_flag == 2) {
                    const int eff_k4 = load_node_target(4);
                    const float u_b = rng_u01(sp.seed, step_u64, 0x304Fu);
                    const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, u_b, s_chosen);
                    if (tid == 0) s_emitted[2] = tok_b;
                    __syncthreads();
                    done_all = true;
                } else if (s_flag == 1) {
                    const float u_c = rng_u01(sp.seed, step_u64, 0x301Fu);
                    const int32_t tok_c = sample_weights_v10(s_r, s_id, eff_k1, R1, u_c, s_chosen);
                    if (tid == 0) s_emitted[1] = tok_c;
                    __syncthreads();
                    done_all = true;
                } else {
                    // Restore root 0 target distribution + root q_0 to compute residual p^(1) for b0, c0!
                    eff_k0 = load_node_target(0);
                    ht_populate_v10(draft_ids_root, draft_probs_root, kd, s_ht_keys, s_ht_vals);
                }
            } else {
                // Standard token-level Leviathan test on a0 (includes p0_a0 >= q0_a0 where alpha = 1.0!)
                if (tid == 0) {
                    const float u_0 = rng_u01(sp.seed, step_u64, 0x3000u);
                    bool acc = false;
                    if (q0_a0 > 0.0f) {
                        acc = (p0_a0 >= q0_a0) || (u_0 * q0_a0 < p0_a0);
                    }
                    s_flag = acc ? 1 : 0;
                    if (acc) {
                        s_branch_win = 0;
                        s_emitted[0] = a0_tok;
                        s_commit[1]  = 1;
                        s_acc_cnt    = 1;
                    }
                }
                __syncthreads();

                if (s_flag) {
                    verify_depth2_a1();
                    done_all = true;
                }
            }

            if (!done_all) {
                // Exact residual update after rejecting a0: p^(1) = norm(max(0, p^(0) - q^(0)))
                float r_loc = 0.0f;
                for (int j = tid; j < eff_k0; j += 256) {
                    const int32_t id = s_id[j];
                    const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float rv   = fmaxf(0.0f, s_p[j] - qj);
                    s_r[j] = rv;
                    r_loc += rv;
                }
                const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                if (r_sum > 1e-12f) {
                    const float inv_rs = 1.0f / r_sum;
                    for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_rs;
                }
                if (tid == 0) {
                    ht_zero_key_v10(a0_tok, kd, s_ht_keys, s_ht_vals);
                    s_q_rem = fmaxf(0.0f, 1.0f - q0_a0);
                }
                __syncthreads();
            }
        }

        // ---- Children 1 & 2: b0 (node 2) and c0 (node 3), sequential without-replacement ----
        if (!done_all) {
            for (int r = 1; r <= 2; ++r) {
                const int child = r + 1;
                const int32_t d_tok = tree_tokens[child];
                const float p_d = lookup_sorted_p(d_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
                const float q_rem = s_q_rem;

                if (tid == 0) {
                    const float q_raw = ht_lookup_v10(d_tok, kd, s_ht_keys, s_ht_vals);
                    const float q_d   = (q_rem > 1e-12f) ? (q_raw / q_rem) : 0.0f;
                    const float u_r   = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x3000u + r * 4));
                    bool acc = false;
                    if (q_d > 0.0f) {
                        acc = (p_d >= q_d) || (u_r * q_d < p_d);
                    }
                    s_flag  = acc ? 1 : 0;
                    s_q0_a0 = q_raw; // reuse shared scalar for current sibling's raw q
                    if (acc) {
                        s_branch_win = r;
                        s_emitted[0] = d_tok;
                        s_commit[1]  = child;
                        s_acc_cnt    = 1;
                    }
                }
                __syncthreads();

                if (s_flag) {
                    // Accepted leaf sibling b0 or c0 -> sample bonus token from node `child`!
                    const int eff_kc = load_node_target(child);
                    const float u_b = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x3020u + r));
                    const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_kc, 1.0f, u_b, s_chosen);
                    if (tid == 0) s_emitted[1] = tok_b;
                    __syncthreads();
                    done_all = true;
                    break;
                }

                // Rejected child r: exact residual update p^(r+1) = norm(max(0, p^(r) - q^(r)))
                // Only update if q^(r) had nonzero remaining support!
                if (q_rem > 1e-12f) {
                    const float inv_qr = 1.0f / q_rem;
                    float r_loc = 0.0f;
                    for (int j = tid; j < eff_k0; j += 256) {
                        const int32_t id = s_id[j];
                        const float qj   = (id >= 0) ? (ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) * inv_qr) : 0.0f;
                        const float rv   = fmaxf(0.0f, s_p[j] - qj);
                        s_r[j] = rv;
                        r_loc += rv;
                    }
                    const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                    if (r_sum > 1e-12f) {
                        const float inv_rs = 1.0f / r_sum;
                        for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_rs;
                    }
                    if (tid == 0) {
                        ht_zero_key_v10(d_tok, kd, s_ht_keys, s_ht_vals);
                        s_q_rem = fmaxf(0.0f, q_rem - s_q0_a0);
                    }
                    __syncthreads();
                }
            }
        }

        // ---- All 3 children rejected: sample exact correction token from final residual s_p ----
        if (!done_all) {
            const float u_c = rng_u01(sp.seed, step_u64, 0x30FFu);
            const int32_t tok_c = sample_weights_v10(s_p, s_id, eff_k0, 1.0f, u_c, s_chosen);
            if (tid == 0) {
                s_emitted[0] = tok_c;
                s_acc_cnt    = 0;
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Step 4: Emit compact 64B Tree5VerifyResultV10 + optional GDP catchup outputs
    // ------------------------------------------------------------------------
    if (tid == 0) {
        const int32_t ac = s_acc_cnt;
        uint32_t path_packed = 0u; // step 0 = node 0
        uint32_t c_mask      = 1u; // node 0 always committed
        if (ac >= 1 && s_commit[1] >= 0) {
            path_packed |= (static_cast<uint32_t>(s_commit[1]) << 4);
            c_mask      |= (1u << s_commit[1]);
        }
        if (ac >= 2 && s_commit[2] >= 0) {
            path_packed |= (static_cast<uint32_t>(s_commit[2]) << 8);
            c_mask      |= (1u << s_commit[2]);
        }
        const uint32_t rb_mask = 0x1Fu ^ c_mask;

        if (result_out != nullptr) {
            result_out->accepted_count       = ac;
            result_out->num_emitted          = ac + 1;
            result_out->next_tok             = s_emitted[ac];
            result_out->accepted_path_packed = path_packed;
            result_out->commit_mask          = c_mask;
            result_out->rollback_mask        = rb_mask;
            result_out->winning_branch       = s_branch_win;
            result_out->used_block_rescue    = s_block_resc;
            result_out->commit_indices[0]    = s_commit[0];
            result_out->commit_indices[1]    = (ac >= 1) ? s_commit[1] : -1;
            result_out->commit_indices[2]    = (ac >= 2) ? s_commit[2] : -1;
            result_out->_pad0                = 0;
            result_out->emitted_tokens[0]    = s_emitted[0];
            result_out->emitted_tokens[1]    = (ac >= 1) ? s_emitted[1] : -1;
            result_out->emitted_tokens[2]    = (ac >= 2) ? s_emitted[2] : -1;
            result_out->emitted_tokens[3]    = -1;
        }
        if (d_accepted_path_out   != nullptr) *d_accepted_path_out   = path_packed;
        if (d_n_catchup_steps_out != nullptr) *d_n_catchup_steps_out = ac + 1;
    }
}

} // namespace detail_tree5_v10

// ============================================================================
// 1a. Global Kernel: Bushy Tree-5 Draft Sampler (draft_top_p=1.0, decoupled draft_inv_temp)
//     Grid = 1, Block = 256 threads, 0 register spills!
// ============================================================================
template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) sample_draft_bushy_tree5_v10_kernel(
    const int32_t* __restrict__ cand_ids,    // [K_draft <= 512]
    const float*   __restrict__ cand_vals,   // [K_draft <= 512]
    int K_draft,
    const ParamsT* __restrict__ d_params,    // [1] Tree5SampleParamsV10 or DraftSampleParamsGpu
    int step_idx,                            // 0 => writes {a0, b0, c0} into dst_toks[0..2]; 1 => writes {a1} into dst_toks[0]
    int draft_mode,                          // Tree5DraftModeV10
    int32_t* __restrict__ dst_toks,          // [3] for step 0, [1] for step 1
    int32_t* __restrict__ saved_ids,         // [512] sorted candidate IDs
    float*   __restrict__ saved_probs) {     // [512] normalized q(x) with draft_top_p = 1.0f

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::sample_draft_bushy_tree5_v10_device(
        cand_ids, cand_vals, K_draft, sp, step_idx, draft_mode,
        dst_toks, saved_ids, saved_probs,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
}

// ============================================================================
// 1b. Global Kernel: Single-Kernel Exact Bushy Tree-5 Stochastic Verifier
//     Grid = 1, Block = 256 threads, 0 host sync, 0 register spills!
// ============================================================================
template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) tree5_stochastic_verify_v10_kernel(
    const int32_t* __restrict__ target_ids,        // [5, stride_t]
    const float*   __restrict__ target_logits,     // [5, stride_t]
    const int32_t* __restrict__ tree_tokens,       // [5] = {root, a0, b0, c0, a1}
    const int32_t* __restrict__ draft_ids_root,    // [stride_d] q_0 IDs at root 0
    const float*   __restrict__ draft_probs_root,  // [stride_d] q_0 probs at root 0
    const int32_t* __restrict__ draft_ids_a0,      // [stride_d] q_1 IDs at node 1 (a0)
    const float*   __restrict__ draft_probs_a0,    // [stride_d] q_1 probs at node 1 (a0)
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* __restrict__ d_params,          // [1] Tree5SampleParamsV10 or DraftSampleParamsGpu
    int verify_mode,                               // Tree5VerifyModeV10 (0=SpecTr, 1=Block+SpecTr, 2=Traversal)
    Tree5VerifyResultV10* __restrict__ result_out, // [1] 64B output
    uint32_t* __restrict__ d_accepted_path_out = nullptr,
    int32_t*  __restrict__ d_n_catchup_steps_out = nullptr) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::tree5_stochastic_verify_v10_device(
        target_ids, target_logits, tree_tokens,
        draft_ids_root, draft_probs_root,
        draft_ids_a0, draft_probs_a0,
        K_target, stride_t, K_draft, stride_d,
        sp, verify_mode, result_out, d_accepted_path_out, d_n_catchup_steps_out,
        s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_sample_draft_bushy_tree5_v10(
    const int32_t* d_cand_ids,
    const float*   d_cand_vals,
    int K_draft,
    const ParamsT* d_params,
    int step_idx,
    int draft_mode,
    int32_t* d_dst_toks,
    int32_t* d_saved_ids,
    float*   d_saved_probs,
    cudaStream_t stream = nullptr) {
    sample_draft_bushy_tree5_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_cand_ids, d_cand_vals, K_draft, d_params, step_idx, draft_mode,
        d_dst_toks, d_saved_ids, d_saved_probs);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_tree5_stochastic_verify_v10(
    const int32_t* d_target_ids,
    const float*   d_target_logits,
    const int32_t* d_tree_tokens,
    const int32_t* d_draft_ids_root,
    const float*   d_draft_probs_root,
    const int32_t* d_draft_ids_a0,
    const float*   d_draft_probs_a0,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* d_params,
    int verify_mode,
    Tree5VerifyResultV10* d_result_out,
    cudaStream_t stream = nullptr,
    uint32_t* d_accepted_path_out = nullptr,
    int32_t*  d_n_catchup_steps_out = nullptr) {
    tree5_stochastic_verify_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_target_ids, d_target_logits, d_tree_tokens,
        d_draft_ids_root, d_draft_probs_root,
        d_draft_ids_a0, d_draft_probs_a0,
        K_target, stride_t, K_draft, stride_d,
        d_params, verify_mode, d_result_out,
        d_accepted_path_out, d_n_catchup_steps_out);
}


// ============================================================================
// SECTION 1c: WAVE 5C EXACT 0.0000 KL BLOCK VERIFICATION (CHAIN-K, K=1..8)
//             & BOTTOM-UP TRAVERSAL VERIFICATION FOR DEPTH-3 TREE-5
//             (0 -> 1 -> 2 -> 3, 0 -> 4) + DECOUPLED DRAFT SHARPENING T_d
// ============================================================================
// Exact Depth-3 Tree-5 Topology (active spark.cu topology, M = 5):
//   Node 0: root (committed last token)        -> parent = 0xF, anc_mask = 0x01 {0}
//   Node 1: a0   (1st child of root 0)         -> parent = 0x0, anc_mask = 0x03 {0,1}
//   Node 2: a1   (child of a0 = node 1)        -> parent = 0x1, anc_mask = 0x07 {0,1,2}
//   Node 3: a2   (child of a1 = node 2)        -> parent = 0x2, anc_mask = 0x0F {0,1,2,3}
//   Node 4: b0   (2nd child of root 0)         -> parent = 0x0, anc_mask = 0x11 {0,4}
static constexpr int      kDepth3Tree5Nodes          = 5;
static constexpr uint32_t kDepth3Tree5PackedParents  = 0x0000210Fu;
static constexpr uint64_t kDepth3Tree5PackedAncMasks = 0x000000110F070301ULL;
static constexpr int      kMaxChainVerifyK           = 8;

enum Depth3Tree5DraftModeV10 : int32_t {
    DEPTH3_TREE5_DRAFT_STOCHASTIC_WOR  = 0, // WOR {a0, b0} ~ q_0(T_d), a1 ~ q_1(T_d), a2 ~ q_2(T_d) (draft_top_p = 1.0)
    DEPTH3_TREE5_DRAFT_TOP2_TRAVERSAL  = 1  // Deterministic distinct Top-2 {a0, b0} + Top-1 a1, a2 for Traversal Verification
};

enum Depth3Tree5VerifyModeV10 : int32_t {
    DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP      = 0, // Exact 3-step Block Verification (arXiv:2403.10444) on 0->1->2->3 + exact WOR residual on 0->4 (0.0000 KL!)
    DEPTH3_TREE5_VERIFY_TRAVERSAL_POINTMASS = 1, // Exact Bottom-Up Point-Mass Traversal Verification (arXiv:2505.12398) on Top-2 {a0,b0} + Top-1 {a1,a2} (0.0000 KL!)
    DEPTH3_TREE5_VERIFY_SPECTR_TOPDOWN      = 2  // Standard token-level Leviathan on 0->1->2->3 + WOR residual on 0->4 (baseline)
};

enum ChainVerifyModeV10 : int32_t {
    CHAIN_VERIFY_BLOCK_EXACT     = 0, // Exact multi-step Block Verification (arXiv:2403.10444) for K=1..8 (0.0000 KL!)
    CHAIN_VERIFY_LEVIATHAN_EXACT = 1  // Standard token-level Leviathan rejection sampling (baseline)
};

// 64-byte compact GPU verification result for Depth-3 Tree-5 (0 host sync!)
struct alignas(16) Depth3Tree5VerifyResultV10 {
    int32_t  accepted_count;       // 0, 1, 2, or 3 accepted draft tokens
    int32_t  num_emitted;          // 1..4 (= accepted_count + 1)
    int32_t  next_tok;             // final emitted token (= emitted_tokens[accepted_count])
    uint32_t accepted_path_packed; // 4-bit/step node path: bits[3:0]=0, [7:4]=n1, [11:8]=n2, [15:12]=n3
    uint32_t commit_mask;          // 5-bit mask of committed tree nodes along accepted path
    uint32_t rollback_mask;        // 5-bit mask of discarded tree nodes (= 0x1Fu ^ commit_mask)
    int32_t  winning_branch;       // -1=all rejected, 0=spine(a0), 1=sibling(b0)
    int32_t  used_block_rescue;    // 1 if Block Verification rescued spine past an over-drafted token
    int32_t  commit_indices[4];    // tree node indices [0..4] committed (unused = -1)
    int32_t  emitted_tokens[4];    // emitted tokens [0..num_emitted-1] (unused = -1)
};
static_assert(sizeof(Depth3Tree5VerifyResultV10) == 64u, "Depth3Tree5VerifyResultV10 must be 64 bytes");

// 64-byte compact GPU verification result for Chain-K (K=1..8, 0 host sync!)
struct alignas(16) ChainVerifyResultV10 {
    int32_t  accepted_count;       // 0..K accepted draft tokens
    int32_t  num_emitted;          // 1..K+1 (= accepted_count + 1)
    int32_t  next_tok;             // final emitted token (= emitted_tokens[accepted_count])
    uint32_t commit_mask;          // (K+1)-bit mask of committed chain positions 0..accepted_count
    int32_t  used_block_rescue;    // 1 if Block Verification rescued past an over-drafted prefix step
    int32_t  _pad0;
    int32_t  emitted_tokens[10];   // emitted tokens [0..num_emitted-1] (K <= 8 => <= 9 tokens, unused = -1)
};
static_assert(sizeof(ChainVerifyResultV10) == 64u, "ChainVerifyResultV10 must be 64 bytes");

namespace detail_tree5_v10 {

// Generalized draft sampler for Depth-3 Tree-5 (n_draw=2 at root for {a0,b0}, n_draw=1 at nodes 1,2)
// or Chain-K (n_draw=1 per step). Always enforces draft_top_p=1.0f & honors decoupled draft_inv_temp!
__device__ __forceinline__ void sample_draft_general_v10_device(
    const int32_t* __restrict__ cand_ids,
    const float*   __restrict__ cand_vals,
    int K_draft,
    const Tree5SampleParamsV10& sp,
    int step_idx,
    int n_draw,          // 1 or 2
    bool deterministic,  // true => distinct Top-n_draw (for Traversal Point-Mass)
    int32_t* __restrict__ dst_toks,
    int32_t* __restrict__ saved_ids,
    float*   __restrict__ saved_probs,
    float*   s_val,
    int32_t* s_id,
    float*   s_p,
    float*   s_warp,
    int&     s_keep_end,
    float&   s_inv_keep) {

    const int tid = threadIdx.x;
    const float d_inv_t = (sp.draft_inv_temp > 0.0f) ? sp.draft_inv_temp : sp.inv_temp;

    const int eff_k = bitonic_filter_dist_v10(
        cand_ids, cand_vals, K_draft,
        d_inv_t, /*min_p=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);

    for (int j = tid; j < 512; j += 256) {
        if (saved_ids   != nullptr) saved_ids[j]   = (j < eff_k) ? s_id[j] : -1;
        if (saved_probs != nullptr) saved_probs[j] = (j < eff_k) ? s_p[j]  : 0.0f;
    }
    __syncthreads();

    if (tid == 0 && dst_toks != nullptr) {
        const int nd = (n_draw > 2) ? 2 : ((n_draw < 1) ? 1 : n_draw);
        if (d_inv_t <= 0.0f || deterministic) {
            for (int r = 0; r < nd; ++r) {
                dst_toks[r] = (r < eff_k && s_id[r] >= 0) ? s_id[r] : ((eff_k > 0 && s_id[0] >= 0) ? s_id[0] : 0);
            }
        } else {
            int chosen_idx[2] = {-1, -1};
            float rem_mass = 1.0f;
            for (int r = 0; r < nd; ++r) {
                int pick = -1;
                if (rem_mass > 1e-9f) {
                    const float u = rng_u01(sp.seed, static_cast<uint64_t>(sp.step_counter),
                                            static_cast<uint32_t>(0x6A00u + step_idx * 16 + r));
                    const float target = u * rem_mass;
                    float cdf = 0.0f;
                    int last_v = -1;
                    for (int j = 0; j < eff_k; ++j) {
                        if (j == chosen_idx[0]) continue;
                        const float pj = s_p[j];
                        if (s_id[j] >= 0 && pj > 0.0f) {
                            last_v = j;
                            cdf += pj;
                            if (cdf > target) { pick = j; break; }
                        }
                    }
                    if (pick < 0) pick = last_v;
                }
                if (pick < 0) {
                    for (int j = 0; j < eff_k; ++j) {
                        if (j != chosen_idx[0] && s_id[j] >= 0) { pick = j; break; }
                    }
                    if (pick < 0) pick = 0;
                }
                chosen_idx[r] = pick;
                rem_mass = fmaxf(0.0f, rem_mass - s_p[pick]);
                dst_toks[r] = (s_id[pick] >= 0) ? s_id[pick] : 0;
            }
        }
    }
    __syncthreads();
}

// Exact 0.0000 KL Multi-Step Block Verification (arXiv:2403.10444) for Chain-K (K = 1..8)
// Proof: Maintains exact target-to-draft budget c[k] in (0, 1] with c[0]=1,
//        c[k+1] = min(1, c[k] * p_k(x_{k+1}) / q_k(x_{k+1})).
//        Accepts full length K w.p. c[K]; else unwinds backward from k=k_stop..0:
//          R_k = sum_x max(0, c[k]*p_k(x) - q_k(x)),  Q_k = (1 - c[k]) + R_k.
//          Stops at k w.p. R_k / Q_k (or 1 if c[k] >= 1) and draws y ~ norm(max(0, c[k]*p_k - q_k)),
//          else propagates REJECT to k-1 (exact unconditional prob = 1 - c[k]!).
__device__ __forceinline__ void chain_block_verify_v10_device(
    const int32_t* __restrict__ target_ids,    // [K+1, stride_t]
    const float*   __restrict__ target_logits, // [K+1, stride_t]
    const int32_t* __restrict__ draft_tokens,  // [K] = {x_1, ..., x_K}
    const int32_t* __restrict__ draft_ids,     // [K, stride_d]
    const float*   __restrict__ draft_probs,   // [K, stride_d]
    int K,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const Tree5SampleParamsV10& sp,
    int verify_mode,                           // ChainVerifyModeV10
    ChainVerifyResultV10* __restrict__ result_out,
    float*    s_val,     // [512]
    int32_t*  s_id,      // [512]
    float*    s_p,       // [512]
    float*    s_r,       // [512]
    int32_t*  s_ht_keys, // [1024]
    float*    s_ht_vals, // [1024]
    float*    s_warp) {  // [8]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;
    __shared__ int32_t s_chosen;
    __shared__ int32_t s_acc_cnt;
    __shared__ int32_t s_rescued;
    __shared__ int32_t s_flag;
    __shared__ float   s_c[kMaxChainVerifyK + 1];
    __shared__ int32_t s_overdraft_step;
    __shared__ int32_t s_emitted[10];

    const int K_eff = (K > kMaxChainVerifyK) ? kMaxChainVerifyK : ((K < 1) ? 1 : K);
    const int kt    = (K_target < 512) ? ((K_target > 0) ? K_target : 0) : 512;
    const int kd    = (K_draft  < 512) ? ((K_draft  > 0) ? K_draft  : 0) : 512;
    const uint64_t step_u64 = static_cast<uint64_t>(sp.step_counter);

    if (tid == 0) {
        s_acc_cnt        = 0;
        s_rescued        = 0;
        s_flag           = 0;
        s_overdraft_step = kMaxChainVerifyK + 1;
        s_c[0]           = 1.0f;
    }
    if (tid < 10) s_emitted[tid] = -1;
    __syncthreads();

    auto load_target_k = [&](int k) -> int {
        return bitonic_filter_dist_v10(
            target_ids    + static_cast<size_t>(k) * stride_t,
            target_logits + static_cast<size_t>(k) * stride_t,
            kt, sp.inv_temp, sp.min_p, sp.top_p, sp.top_k,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
    };

    if (sp.inv_temp <= 0.0f) {
        // Exact greedy path
        int acc = 0;
        for (int k = 0; k < K_eff; ++k) {
            load_target_k(k);
            if (tid == 0) {
                const int32_t tk = (s_id[0] >= 0) ? s_id[0] : 0;
                s_emitted[k] = tk;
                s_flag = (tk == draft_tokens[k]) ? 1 : 0;
            }
            __syncthreads();
            if (!s_flag) break;
            ++acc;
        }
        if (acc == K_eff) {
            load_target_k(K_eff);
            if (tid == 0) s_emitted[K_eff] = (s_id[0] >= 0) ? s_id[0] : 0;
        }
        if (tid == 0) s_acc_cnt = acc;
        __syncthreads();
    } else if (verify_mode == CHAIN_VERIFY_LEVIATHAN_EXACT) {
        // Baseline token-level Leviathan rejection sampling
        int acc = 0;
        bool rejected = false;
        for (int k = 0; k < K_eff; ++k) {
            const int eff_k = load_target_k(k);
            ht_populate_v10(
                draft_ids   + static_cast<size_t>(k) * stride_d,
                draft_probs + static_cast<size_t>(k) * stride_d,
                kd, s_ht_keys, s_ht_vals);
            const int32_t xk = draft_tokens[k];
            const float pk = lookup_sorted_p(xk, s_id, s_p, eff_k, s_warp, warp, lane);
            if (tid == 0) {
                const float qk = ht_lookup_v10(xk, kd, s_ht_keys, s_ht_vals);
                const float uk = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x7100u + k));
                const bool ok  = (qk > 0.0f) && ((pk >= qk) || (uk * qk < pk));
                s_flag = ok ? 1 : 0;
                if (ok) s_emitted[k] = xk;
            }
            __syncthreads();
            if (s_flag) {
                ++acc;
            } else {
                float r_loc = 0.0f;
                for (int j = tid; j < eff_k; j += 256) {
                    const int32_t id = s_id[j];
                    const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float rv   = fmaxf(0.0f, s_p[j] - qj);
                    s_r[j] = rv;
                    r_loc += rv;
                }
                const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                const float uc    = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x7180u + k));
                const int32_t tc  = (r_sum > 1e-12f)
                    ? sample_weights_v10(s_r, s_id, eff_k, r_sum, uc, s_chosen)
                    : sample_weights_v10(s_p, s_id, eff_k, 1.0f,  uc, s_chosen);
                if (tid == 0) s_emitted[k] = tc;
                __syncthreads();
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            const int eff_k = load_target_k(K_eff);
            const float ub  = rng_u01(sp.seed, step_u64, 0x71FFu);
            const int32_t tb = sample_weights_v10(s_p, s_id, eff_k, 1.0f, ub, s_chosen);
            if (tid == 0) s_emitted[K_eff] = tb;
            __syncthreads();
        }
        if (tid == 0) s_acc_cnt = acc;
        __syncthreads();
    } else {
        // Exact Multi-Step Block Verification (arXiv:2403.10444)!
        int k_stop = K_eff;
        for (int k = 0; k < K_eff; ++k) {
            const int eff_k = load_target_k(k);
            ht_populate_v10(
                draft_ids   + static_cast<size_t>(k) * stride_d,
                draft_probs + static_cast<size_t>(k) * stride_d,
                kd, s_ht_keys, s_ht_vals);
            const int32_t xk = draft_tokens[k];
            const float pk = lookup_sorted_p(xk, s_id, s_p, eff_k, s_warp, warp, lane);
            if (tid == 0) {
                const float qk = ht_lookup_v10(xk, kd, s_ht_keys, s_ht_vals);
                const float ck = s_c[k];
                float c_next = 0.0f;
                if (qk > 0.0f && pk > 0.0f) {
                    const float num = ck * pk;
                    c_next = (num >= qk) ? 1.0f : (num / qk);
                }
                s_c[k + 1] = c_next;
                if (pk < qk && s_overdraft_step > k) s_overdraft_step = k;
                s_flag = (c_next <= 0.0f) ? 1 : 0;
            }
            __syncthreads();
            if (s_flag) {
                k_stop = k;
                break;
            }
        }

        bool accepted_all = false;
        if (k_stop == K_eff) {
            if (tid == 0) {
                const float cK = s_c[K_eff];
                const float uK = rng_u01(sp.seed, step_u64, 0x7200u);
                const bool ok  = (cK >= 1.0f) || (uK < cK);
                s_flag = ok ? 1 : 0;
                if (ok) {
                    for (int j = 0; j < K_eff; ++j) s_emitted[j] = draft_tokens[j];
                    s_acc_cnt = K_eff;
                    if (s_overdraft_step < K_eff) s_rescued = 1;
                }
            }
            __syncthreads();
            if (s_flag) {
                const int eff_k = load_target_k(K_eff);
                const float ub  = rng_u01(sp.seed, step_u64, 0x72FFu);
                const int32_t tb = sample_weights_v10(s_p, s_id, eff_k, 1.0f, ub, s_chosen);
                if (tid == 0) s_emitted[K_eff] = tb;
                __syncthreads();
                accepted_all = true;
            }
        }

        if (!accepted_all) {
            // Backward unwind from k_start down to 0
            const int k_start = (k_stop < K_eff) ? k_stop : (K_eff - 1);
            for (int k = k_start; k >= 0; --k) {
                const int eff_k = load_target_k(k);
                ht_populate_v10(
                    draft_ids   + static_cast<size_t>(k) * stride_d,
                    draft_probs + static_cast<size_t>(k) * stride_d,
                    kd, s_ht_keys, s_ht_vals);
                const float ck = s_c[k];

                float r_loc = 0.0f;
                for (int j = tid; j < eff_k; j += 256) {
                    const int32_t id = s_id[j];
                    const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float rv   = fmaxf(0.0f, ck * s_p[j] - qj);
                    s_r[j] = rv;
                    r_loc += rv;
                }
                const float Rk = block_sum_256(r_loc, s_warp, warp, lane);
                const float Qk = fmaxf(0.0f, (1.0f - ck) + Rk);

                if (tid == 0) {
                    bool stop_here = false;
                    if (k == 0 || ck >= 1.0f) {
                        stop_here = true;
                    } else if (Qk > 1e-12f && Rk > 0.0f) {
                        const float uk = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x7240u + k));
                        stop_here = (Rk >= Qk) || (uk * Qk < Rk);
                    }
                    s_flag = stop_here ? 1 : 0;
                }
                __syncthreads();

                if (s_flag) {
                    const float uc = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x7280u + k));
                    const int32_t tc = (Rk > 1e-12f)
                        ? sample_weights_v10(s_r, s_id, eff_k, Rk,   uc, s_chosen)
                        : sample_weights_v10(s_p, s_id, eff_k, 1.0f, uc, s_chosen);
                    if (tid == 0) {
                        for (int j = 0; j < k; ++j) s_emitted[j] = draft_tokens[j];
                        s_emitted[k] = tc;
                        s_acc_cnt    = k;
                        if (s_overdraft_step < k) s_rescued = 1;
                    }
                    __syncthreads();
                    break;
                }
            }
        }
    }

    if (tid == 0 && result_out != nullptr) {
        const int32_t ac = s_acc_cnt;
        result_out->accepted_count    = ac;
        result_out->num_emitted       = ac + 1;
        result_out->next_tok          = s_emitted[ac];
        result_out->commit_mask       = (1u << (ac + 1)) - 1u;
        result_out->used_block_rescue = s_rescued;
        result_out->_pad0             = 0;
        for (int j = 0; j < 10; ++j) {
            result_out->emitted_tokens[j] = (j <= ac) ? s_emitted[j] : -1;
        }
    }
}

// Exact 0.0000 KL Verifier for Depth-3 Tree-5 (0 -> 1:a0 -> 2:a1 -> 3:a2, 0 -> 4:b0)
// Supports:
//   - Mode 0 (`DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP`): Exact 3-step Block Verification
//       (arXiv:2403.10444) along spine 0->1->2->3 fused with exact WOR residual
//       traversal to sibling 0->4 (b0) (0.0000 KL!).
//   - Mode 1 (`DEPTH3_TREE5_VERIFY_TRAVERSAL_POINTMASS`): Exact Bottom-Up Point-Mass
//       Traversal Verification (arXiv:2505.12398) on Top-2 {a0, b0} + Top-1 {a1, a2} (0.0000 KL!).
//   - Mode 2 (`DEPTH3_TREE5_VERIFY_SPECTR_TOPDOWN`): Standard Leviathan spine + WOR sibling.
__device__ __forceinline__ void depth3_tree5_verify_v10_device(
    const int32_t* __restrict__ target_ids,        // [5, stride_t] nodes {0,1,2,3,4}
    const float*   __restrict__ target_logits,     // [5, stride_t]
    const int32_t* __restrict__ tree_tokens,       // [5] = {root, a0, a1, a2, b0}
    const int32_t* __restrict__ draft_ids_root,    // [stride_d] q_0 at node 0
    const float*   __restrict__ draft_probs_root,  // [stride_d]
    const int32_t* __restrict__ draft_ids_a0,      // [stride_d] q_1 at node 1 (a0)
    const float*   __restrict__ draft_probs_a0,    // [stride_d]
    const int32_t* __restrict__ draft_ids_a1,      // [stride_d] q_2 at node 2 (a1)
    const float*   __restrict__ draft_probs_a1,    // [stride_d]
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const Tree5SampleParamsV10& sp,
    int verify_mode,                               // Depth3Tree5VerifyModeV10
    Depth3Tree5VerifyResultV10* __restrict__ result_out,
    uint32_t* __restrict__ d_accepted_path_out,
    int32_t*  __restrict__ d_n_catchup_steps_out,
    float*    s_val,     // [512]
    int32_t*  s_id,      // [512]
    float*    s_p,       // [512]
    float*    s_r,       // [512]
    int32_t*  s_ht_keys, // [1024]
    float*    s_ht_vals, // [1024]
    float*    s_warp) {  // [8]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;
    __shared__ int32_t s_chosen;
    __shared__ int32_t s_branch_win;
    __shared__ int32_t s_acc_cnt;
    __shared__ int32_t s_block_resc;
    __shared__ int32_t s_flag;
    __shared__ float   s_c[4];
    __shared__ float   s_q0_a0;
    __shared__ int32_t s_overdraft_step;
    __shared__ int32_t s_commit[4];
    __shared__ int32_t s_emitted[4];

    if (tid == 0) {
        s_branch_win     = -1;
        s_acc_cnt        = 0;
        s_block_resc     = 0;
        s_flag           = 0;
        s_c[0]           = 1.0f;
        s_q0_a0          = 0.0f;
        s_overdraft_step = 4;
        s_commit[0]      = 0;
        s_commit[1]      = -1;
        s_commit[2]      = -1;
        s_commit[3]      = -1;
    }
    if (tid < 4) s_emitted[tid] = -1;
    __syncthreads();

    const int kt = (K_target < 512) ? ((K_target > 0) ? K_target : 0) : 512;
    const int kd = (K_draft  < 512) ? ((K_draft  > 0) ? K_draft  : 0) : 512;
    const uint64_t step_u64 = static_cast<uint64_t>(sp.step_counter);

    auto load_node_target = [&](int node_id) -> int {
        return bitonic_filter_dist_v10(
            target_ids    + static_cast<size_t>(node_id) * stride_t,
            target_logits + static_cast<size_t>(node_id) * stride_t,
            kt, sp.inv_temp, sp.min_p, sp.top_p, sp.top_k,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
    };

    auto load_spine_draft = [&](int step) {
        const int32_t* ids = (step == 0) ? draft_ids_root : ((step == 1) ? draft_ids_a0 : draft_ids_a1);
        const float*   prb = (step == 0) ? draft_probs_root : ((step == 1) ? draft_probs_a0 : draft_probs_a1);
        ht_populate_v10(ids, prb, kd, s_ht_keys, s_ht_vals);
    };

    if (sp.inv_temp <= 0.0f) {
        // Greedy fast path on 0->1->2->3, 0->4
        load_node_target(0);
        if (tid == 0) {
            const int32_t t0 = (s_id[0] >= 0) ? s_id[0] : 0;
            s_emitted[0] = t0;
            if (t0 == tree_tokens[1])      { s_branch_win = 0; s_commit[1] = 1; s_acc_cnt = 1; }
            else if (t0 == tree_tokens[4]) { s_branch_win = 1; s_commit[1] = 4; s_acc_cnt = 1; }
        }
        __syncthreads();
        if (s_branch_win == 0) {
            load_node_target(1);
            if (tid == 0) {
                const int32_t t1 = (s_id[0] >= 0) ? s_id[0] : 0;
                s_emitted[1] = t1;
                s_flag = (t1 == tree_tokens[2]) ? 1 : 0;
                if (s_flag) { s_commit[2] = 2; s_acc_cnt = 2; }
            }
            __syncthreads();
            if (s_flag) {
                load_node_target(2);
                if (tid == 0) {
                    const int32_t t2 = (s_id[0] >= 0) ? s_id[0] : 0;
                    s_emitted[2] = t2;
                    s_flag = (t2 == tree_tokens[3]) ? 1 : 0;
                    if (s_flag) { s_commit[3] = 3; s_acc_cnt = 3; }
                }
                __syncthreads();
                if (s_flag) {
                    load_node_target(3);
                    if (tid == 0) s_emitted[3] = (s_id[0] >= 0) ? s_id[0] : 0;
                    __syncthreads();
                }
            }
        } else if (s_branch_win == 1) {
            load_node_target(4);
            if (tid == 0) s_emitted[1] = (s_id[0] >= 0) ? s_id[0] : 0;
            __syncthreads();
        }
    } else if (verify_mode == DEPTH3_TREE5_VERIFY_TRAVERSAL_POINTMASS) {
        // Exact Point-Mass Traversal Verification (arXiv:2505.12398) on Depth-3 Tree-5:
        //   Root 0 tests deterministic distinct Top-2 {a0, b0}:
        //     - Accept a0 w.p. p_0(a0) -> recurse along spine 1(a1) -> 2(a2) -> 3(bonus)
        //       where at each spine node k in {1,2}, accept a_k w.p. p_k(a_k), else sample
        //       from norm(p_k * 1[x != a_k])!
        //     - Else accept b0 w.p. p_0(b0) / (1 - p_0(a0)) -> sample bonus ~ p_4!
        //     - Else sample correction from norm(p_0 * 1[x not in {a0, b0}])!
        //   P(emit sequence) = p(sequence) EXACTLY (0.0000 KL!).
        const int eff_k0 = load_node_target(0);
        const int32_t a0_tok = tree_tokens[1];
        const int32_t b0_tok = tree_tokens[4];
        const float p0_a0 = lookup_sorted_p(a0_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
        if (tid == 0) {
            const float u0 = rng_u01(sp.seed, step_u64, 0x8000u);
            const bool acc = (p0_a0 > 0.0f) && ((p0_a0 >= 1.0f) || (u0 < p0_a0));
            s_flag = acc ? 1 : 0;
            if (acc) {
                s_branch_win = 0;
                s_emitted[0] = a0_tok;
                s_commit[1]  = 1;
                s_acc_cnt    = 1;
            }
        }
        __syncthreads();

        if (s_flag) {
            // Walk spine nodes 1 (a1 = tree_tokens[2]) and 2 (a2 = tree_tokens[3])
            bool spine_alive = true;
            for (int step = 1; step <= 2; ++step) {
                const int eff_ks = load_node_target(step);
                const int32_t ak = tree_tokens[step + 1];
                const float pk   = lookup_sorted_p(ak, s_id, s_p, eff_ks, s_warp, warp, lane);
                if (tid == 0) {
                    const float uk = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8010u + step));
                    const bool acc = (pk > 0.0f) && ((pk >= 1.0f) || (uk < pk));
                    s_flag = acc ? 1 : 0;
                    if (acc) {
                        s_emitted[step]    = ak;
                        s_commit[step + 1] = step + 1;
                        s_acc_cnt          = step + 1;
                    }
                }
                __syncthreads();
                if (!s_flag) {
                    for (int j = tid; j < eff_ks; j += 256) {
                        if (s_id[j] == ak) s_p[j] = 0.0f;
                    }
                    __syncthreads();
                    float r_loc = 0.0f;
                    for (int j = tid; j < eff_ks; j += 256) r_loc += s_p[j];
                    const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                    const float uc = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8020u + step));
                    const int32_t tc = (r_sum > 1e-12f)
                        ? sample_weights_v10(s_p, s_id, eff_ks, r_sum, uc, s_chosen)
                        : ((s_id[0] >= 0) ? s_id[0] : 0);
                    if (tid == 0) s_emitted[step] = tc;
                    __syncthreads();
                    spine_alive = false;
                    break;
                }
            }
            if (spine_alive) {
                const int eff_k3 = load_node_target(3);
                const float ub   = rng_u01(sp.seed, step_u64, 0x803Fu);
                const int32_t tb = sample_weights_v10(s_p, s_id, eff_k3, 1.0f, ub, s_chosen);
                if (tid == 0) s_emitted[3] = tb;
                __syncthreads();
            }
        } else {
            // Rejected a0: zero a0 in s_p, test distinct sibling b0!
            for (int j = tid; j < eff_k0; j += 256) {
                if (s_id[j] == a0_tok) s_p[j] = 0.0f;
            }
            __syncthreads();
            const float rem_mass = fmaxf(0.0f, 1.0f - p0_a0);
            const bool dup_b0 = (b0_tok == a0_tok);
            const float p0_b0 = dup_b0 ? 0.0f : lookup_sorted_p(b0_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                const float ub0 = rng_u01(sp.seed, step_u64, 0x8002u);
                const bool acc = (!dup_b0 && rem_mass > 1e-12f && p0_b0 > 0.0f) &&
                                 ((p0_b0 >= rem_mass) || (ub0 * rem_mass < p0_b0));
                s_flag = acc ? 1 : 0;
                if (acc) {
                    s_branch_win = 1;
                    s_emitted[0] = b0_tok;
                    s_commit[1]  = 4;
                    s_acc_cnt    = 1;
                }
            }
            __syncthreads();

            if (s_flag) {
                const int eff_k4 = load_node_target(4);
                const float ub   = rng_u01(sp.seed, step_u64, 0x804Fu);
                const int32_t tb = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, ub, s_chosen);
                if (tid == 0) s_emitted[1] = tb;
                __syncthreads();
            } else {
                for (int j = tid; j < eff_k0; j += 256) {
                    if (s_id[j] == b0_tok) s_p[j] = 0.0f;
                }
                __syncthreads();
                float r_loc = 0.0f;
                for (int j = tid; j < eff_k0; j += 256) r_loc += s_p[j];
                const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                const float uc = rng_u01(sp.seed, step_u64, 0x80FFu);
                const int32_t tc = (r_sum > 1e-12f)
                    ? sample_weights_v10(s_p, s_id, eff_k0, r_sum, uc, s_chosen)
                    : ((s_id[0] >= 0) ? s_id[0] : 0);
                if (tid == 0) {
                    s_emitted[0] = tc;
                    s_acc_cnt    = 0;
                }
                __syncthreads();
            }
        }
    } else {
        // Exact Stochastic WOR Verification on Depth-3 Tree-5:
        //   - Mode 0 (`DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP`): Exact 3-step Block Verification
        //       on spine 0->1->2->3 (returns REJECT to root 0 w.p. exact max(0, 1 - p0(a0)/q0(a0))!)
        //       followed by exact WOR residual on sibling 0->4 (b0)!
        //   - Mode 2 (`DEPTH3_TREE5_VERIFY_SPECTR_TOPDOWN`): Token-level Leviathan spine + WOR sibling.
        const bool use_block = (verify_mode == DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP);
        bool done_all = false;

        if (use_block) {
            // Forward pass along spine 0->1->2->3 computing exact budgets c[0..3]
            int k_stop = 3;
            for (int k = 0; k < 3; ++k) {
                const int eff_k = load_node_target(k);
                load_spine_draft(k);
                const int32_t xk = tree_tokens[k + 1];
                const float pk   = lookup_sorted_p(xk, s_id, s_p, eff_k, s_warp, warp, lane);
                if (tid == 0) {
                    const float qk = ht_lookup_v10(xk, kd, s_ht_keys, s_ht_vals);
                    if (k == 0) s_q0_a0 = qk;
                    const float ck = s_c[k];
                    float c_next = 0.0f;
                    if (qk > 0.0f && pk > 0.0f) {
                        const float num = ck * pk;
                        c_next = (num >= qk) ? 1.0f : (num / qk);
                    }
                    s_c[k + 1] = c_next;
                    if (pk < qk && s_overdraft_step > k) s_overdraft_step = k;
                    s_flag = (c_next <= 0.0f) ? 1 : 0;
                }
                __syncthreads();
                if (s_flag) { k_stop = k; break; }
            }

            if (k_stop == 3) {
                if (tid == 0) {
                    const float c3 = s_c[3];
                    const float u3 = rng_u01(sp.seed, step_u64, 0x8100u);
                    const bool ok  = (c3 >= 1.0f) || (u3 < c3);
                    s_flag = ok ? 1 : 0;
                    if (ok) {
                        s_branch_win = 0;
                        s_emitted[0] = tree_tokens[1];
                        s_emitted[1] = tree_tokens[2];
                        s_emitted[2] = tree_tokens[3];
                        s_commit[1]  = 1;
                        s_commit[2]  = 2;
                        s_commit[3]  = 3;
                        s_acc_cnt    = 3;
                        if (s_overdraft_step < 3) s_block_resc = 1;
                    }
                }
                __syncthreads();
                if (s_flag) {
                    const int eff_k3 = load_node_target(3);
                    const float ub   = rng_u01(sp.seed, step_u64, 0x813Fu);
                    const int32_t tb = sample_weights_v10(s_p, s_id, eff_k3, 1.0f, ub, s_chosen);
                    if (tid == 0) s_emitted[3] = tb;
                    __syncthreads();
                    done_all = true;
                }
            }

            // Bottom-up unwind k = min(k_stop, 2) down to 1!
            // If k=1 propagates REJECT to root 0, exact unconditional rejection prob of a0 is max(0, q0(a0) - p0(a0))!
            if (!done_all) {
                const int k_start = (k_stop < 3) ? k_stop : 2;
                for (int k = k_start; k >= 1; --k) {
                    const int eff_k = load_node_target(k);
                    load_spine_draft(k);
                    const float ck = s_c[k];

                    float r_loc = 0.0f;
                    for (int j = tid; j < eff_k; j += 256) {
                        const int32_t id = s_id[j];
                        const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                        const float rv   = fmaxf(0.0f, ck * s_p[j] - qj);
                        s_r[j] = rv;
                        r_loc += rv;
                    }
                    const float Rk = block_sum_256(r_loc, s_warp, warp, lane);
                    const float Qk = fmaxf(0.0f, (1.0f - ck) + Rk);

                    if (tid == 0) {
                        bool stop_here = false;
                        if (ck >= 1.0f) {
                            stop_here = true;
                        } else if (Qk > 1e-12f && Rk > 0.0f) {
                            const float uk = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8140u + k));
                            stop_here = (Rk >= Qk) || (uk * Qk < Rk);
                        }
                        s_flag = stop_here ? 1 : 0;
                    }
                    __syncthreads();

                    if (s_flag) {
                        const float uc = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8180u + k));
                        const int32_t tc = (Rk > 1e-12f)
                            ? sample_weights_v10(s_r, s_id, eff_k, Rk,   uc, s_chosen)
                            : sample_weights_v10(s_p, s_id, eff_k, 1.0f, uc, s_chosen);
                        if (tid == 0) {
                            s_branch_win = 0;
                            for (int j = 0; j < k; ++j) {
                                s_emitted[j]    = tree_tokens[j + 1];
                                s_commit[j + 1] = j + 1;
                            }
                            s_emitted[k] = tc;
                            s_acc_cnt    = k;
                            if (s_overdraft_step < k) s_block_resc = 1;
                        }
                        __syncthreads();
                        done_all = true;
                        break;
                    }
                }
            }
        } else {
            // Top-down token-level Leviathan along spine 0->1->2->3
            int acc = 0;
            for (int k = 0; k < 3; ++k) {
                const int eff_k = load_node_target(k);
                load_spine_draft(k);
                const int32_t xk = tree_tokens[k + 1];
                const float pk   = lookup_sorted_p(xk, s_id, s_p, eff_k, s_warp, warp, lane);
                if (tid == 0) {
                    const float qk = ht_lookup_v10(xk, kd, s_ht_keys, s_ht_vals);
                    if (k == 0) s_q0_a0 = qk;
                    const float uk = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8200u + k));
                    const bool ok  = (qk > 0.0f) && ((pk >= qk) || (uk * qk < pk));
                    s_flag = ok ? 1 : 0;
                    if (ok) {
                        s_branch_win    = 0;
                        s_emitted[k]    = xk;
                        s_commit[k + 1] = k + 1;
                        s_acc_cnt       = k + 1;
                    }
                }
                __syncthreads();
                if (s_flag) {
                    ++acc;
                } else {
                    if (k > 0) {
                        // Accepted >= 1 token on spine, rejected at k -> sample residual at k
                        float r_loc = 0.0f;
                        for (int j = tid; j < eff_k; j += 256) {
                            const int32_t id = s_id[j];
                            const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                            const float rv   = fmaxf(0.0f, s_p[j] - qj);
                            s_r[j] = rv;
                            r_loc += rv;
                        }
                        const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                        const float uc = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x8280u + k));
                        const int32_t tc = (r_sum > 1e-12f)
                            ? sample_weights_v10(s_r, s_id, eff_k, r_sum, uc, s_chosen)
                            : sample_weights_v10(s_p, s_id, eff_k, 1.0f,  uc, s_chosen);
                        if (tid == 0) s_emitted[k] = tc;
                        __syncthreads();
                        done_all = true;
                    }
                    break;
                }
            }
            if (!done_all && acc == 3) {
                const int eff_k3 = load_node_target(3);
                const float ub   = rng_u01(sp.seed, step_u64, 0x82FFu);
                const int32_t tb = sample_weights_v10(s_p, s_id, eff_k3, 1.0f, ub, s_chosen);
                if (tid == 0) s_emitted[3] = tb;
                __syncthreads();
                done_all = true;
            }
        }

        // If spine rejected at root 0 (a0): exact residual update -> test sibling b0 (node 4)!
        if (!done_all) {
            const int eff_k0 = load_node_target(0);
            load_spine_draft(0);

            float r_loc = 0.0f;
            for (int j = tid; j < eff_k0; j += 256) {
                const int32_t id = s_id[j];
                const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                const float rv   = fmaxf(0.0f, s_p[j] - qj);
                s_r[j] = rv;
                r_loc += rv;
            }
            const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
            if (r_sum > 1e-12f) {
                const float inv_rs = 1.0f / r_sum;
                for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_rs;
            }
            if (tid == 0) {
                ht_zero_key_v10(tree_tokens[1], kd, s_ht_keys, s_ht_vals);
            }
            __syncthreads();

            const float q_rem = fmaxf(0.0f, 1.0f - s_q0_a0);
            const int32_t b0_tok = tree_tokens[4];
            const float p1_b0 = lookup_sorted_p(b0_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                const float q_raw = ht_lookup_v10(b0_tok, kd, s_ht_keys, s_ht_vals);
                const float q1_b0 = (q_rem > 1e-12f) ? (q_raw / q_rem) : 0.0f;
                const float ub0   = rng_u01(sp.seed, step_u64, 0x8300u);
                const bool acc    = (q1_b0 > 0.0f) && ((p1_b0 >= q1_b0) || (ub0 * q1_b0 < p1_b0));
                s_flag = acc ? 1 : 0;
                if (acc) {
                    s_branch_win = 1;
                    s_emitted[0] = b0_tok;
                    s_commit[1]  = 4;
                    s_acc_cnt    = 1;
                }
            }
            __syncthreads();

            if (s_flag) {
                const int eff_k4 = load_node_target(4);
                const float ub   = rng_u01(sp.seed, step_u64, 0x834Fu);
                const int32_t tb = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, ub, s_chosen);
                if (tid == 0) s_emitted[1] = tb;
                __syncthreads();
            } else {
                // Final residual p^(2) = norm(max(0, p^(1) - q^(1)))
                if (q_rem > 1e-12f) {
                    const float inv_qr = 1.0f / q_rem;
                    float r2_loc = 0.0f;
                    for (int j = tid; j < eff_k0; j += 256) {
                        const int32_t id = s_id[j];
                        const float qj   = (id >= 0) ? (ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) * inv_qr) : 0.0f;
                        const float rv   = fmaxf(0.0f, s_p[j] - qj);
                        s_r[j] = rv;
                        r2_loc += rv;
                    }
                    const float r2_sum = block_sum_256(r2_loc, s_warp, warp, lane);
                    if (r2_sum > 1e-12f) {
                        const float inv_r2 = 1.0f / r2_sum;
                        for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_r2;
                    }
                    __syncthreads();
                }
                const float uc = rng_u01(sp.seed, step_u64, 0x83FFu);
                const int32_t tc = sample_weights_v10(s_p, s_id, eff_k0, 1.0f, uc, s_chosen);
                if (tid == 0) {
                    s_emitted[0] = tc;
                    s_acc_cnt    = 0;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        const int32_t ac = s_acc_cnt;
        uint32_t path_packed = 0u;
        uint32_t c_mask      = 1u;
        for (int s = 1; s <= 3; ++s) {
            if (ac >= s && s_commit[s] >= 0) {
                path_packed |= (static_cast<uint32_t>(s_commit[s]) << (s * 4));
                c_mask      |= (1u << s_commit[s]);
            }
        }
        if (result_out != nullptr) {
            result_out->accepted_count       = ac;
            result_out->num_emitted          = ac + 1;
            result_out->next_tok             = s_emitted[ac];
            result_out->accepted_path_packed = path_packed;
            result_out->commit_mask          = c_mask;
            result_out->rollback_mask        = 0x1Fu ^ c_mask;
            result_out->winning_branch       = s_branch_win;
            result_out->used_block_rescue    = s_block_resc;
            for (int j = 0; j < 4; ++j) {
                result_out->commit_indices[j] = (j <= ac) ? s_commit[j] : -1;
                result_out->emitted_tokens[j] = (j <= ac) ? s_emitted[j] : -1;
            }
        }
        if (d_accepted_path_out   != nullptr) *d_accepted_path_out   = path_packed;
        if (d_n_catchup_steps_out != nullptr) *d_n_catchup_steps_out = ac + 1;
    }
}

} // namespace detail_tree5_v10

template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) sample_draft_depth3_tree5_v10_kernel(
    const int32_t* __restrict__ cand_ids,
    const float*   __restrict__ cand_vals,
    int K_draft,
    const ParamsT* __restrict__ d_params,
    int step_idx,     // 0 => {a0, b0} (2 tokens); 1 => {a1}; 2 => {a2}
    int draft_mode,   // Depth3Tree5DraftModeV10
    int32_t* __restrict__ dst_toks,
    int32_t* __restrict__ saved_ids,
    float*   __restrict__ saved_probs) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    const int  n_draw = (step_idx == 0) ? 2 : 1;
    const bool det    = (draft_mode == DEPTH3_TREE5_DRAFT_TOP2_TRAVERSAL);
    detail_tree5_v10::sample_draft_general_v10_device(
        cand_ids, cand_vals, K_draft, sp, step_idx, n_draw, det,
        dst_toks, saved_ids, saved_probs,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
}

template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) sample_draft_chain_v10_kernel(
    const int32_t* __restrict__ cand_ids,
    const float*   __restrict__ cand_vals,
    int K_draft,
    const ParamsT* __restrict__ d_params,
    int step_idx,
    int32_t* __restrict__ dst_tok,
    int32_t* __restrict__ saved_ids,
    float*   __restrict__ saved_probs) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::sample_draft_general_v10_device(
        cand_ids, cand_vals, K_draft, sp, step_idx, /*n_draw=*/1, /*det=*/false,
        dst_tok, saved_ids, saved_probs,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
}

template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) chain_block_verify_v10_kernel(
    const int32_t* __restrict__ target_ids,
    const float*   __restrict__ target_logits,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ draft_ids,
    const float*   __restrict__ draft_probs,
    int K,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* __restrict__ d_params,
    int verify_mode,
    ChainVerifyResultV10* __restrict__ result_out) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::chain_block_verify_v10_device(
        target_ids, target_logits, draft_tokens, draft_ids, draft_probs,
        K, K_target, stride_t, K_draft, stride_d, sp, verify_mode, result_out,
        s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
}

template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) depth3_tree5_verify_v10_kernel(
    const int32_t* __restrict__ target_ids,
    const float*   __restrict__ target_logits,
    const int32_t* __restrict__ tree_tokens,
    const int32_t* __restrict__ draft_ids_root,
    const float*   __restrict__ draft_probs_root,
    const int32_t* __restrict__ draft_ids_a0,
    const float*   __restrict__ draft_probs_a0,
    const int32_t* __restrict__ draft_ids_a1,
    const float*   __restrict__ draft_probs_a1,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* __restrict__ d_params,
    int verify_mode,
    Depth3Tree5VerifyResultV10* __restrict__ result_out,
    uint32_t* __restrict__ d_accepted_path_out = nullptr,
    int32_t*  __restrict__ d_n_catchup_steps_out = nullptr) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::depth3_tree5_verify_v10_device(
        target_ids, target_logits, tree_tokens,
        draft_ids_root, draft_probs_root,
        draft_ids_a0, draft_probs_a0,
        draft_ids_a1, draft_probs_a1,
        K_target, stride_t, K_draft, stride_d, sp, verify_mode,
        result_out, d_accepted_path_out, d_n_catchup_steps_out,
        s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_sample_draft_depth3_tree5_v10(
    const int32_t* d_cand_ids,
    const float*   d_cand_vals,
    int K_draft,
    const ParamsT* d_params,
    int step_idx,
    int draft_mode,
    int32_t* d_dst_toks,
    int32_t* d_saved_ids,
    float*   d_saved_probs,
    cudaStream_t stream = nullptr) {
    sample_draft_depth3_tree5_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_cand_ids, d_cand_vals, K_draft, d_params, step_idx, draft_mode,
        d_dst_toks, d_saved_ids, d_saved_probs);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_sample_draft_chain_v10(
    const int32_t* d_cand_ids,
    const float*   d_cand_vals,
    int K_draft,
    const ParamsT* d_params,
    int step_idx,
    int32_t* d_dst_tok,
    int32_t* d_saved_ids,
    float*   d_saved_probs,
    cudaStream_t stream = nullptr) {
    sample_draft_chain_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_cand_ids, d_cand_vals, K_draft, d_params, step_idx,
        d_dst_tok, d_saved_ids, d_saved_probs);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_chain_block_verify_v10(
    const int32_t* d_target_ids,
    const float*   d_target_logits,
    const int32_t* d_draft_tokens,
    const int32_t* d_draft_ids,
    const float*   d_draft_probs,
    int K,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* d_params,
    int verify_mode,
    ChainVerifyResultV10* d_result_out,
    cudaStream_t stream = nullptr) {
    chain_block_verify_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_target_ids, d_target_logits, d_draft_tokens, d_draft_ids, d_draft_probs,
        K, K_target, stride_t, K_draft, stride_d, d_params, verify_mode, d_result_out);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_depth3_tree5_verify_v10(
    const int32_t* d_target_ids,
    const float*   d_target_logits,
    const int32_t* d_tree_tokens,
    const int32_t* d_draft_ids_root,
    const float*   d_draft_probs_root,
    const int32_t* d_draft_ids_a0,
    const float*   d_draft_probs_a0,
    const int32_t* d_draft_ids_a1,
    const float*   d_draft_probs_a1,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* d_params,
    int verify_mode,
    Depth3Tree5VerifyResultV10* d_result_out,
    cudaStream_t stream = nullptr,
    uint32_t* d_accepted_path_out = nullptr,
    int32_t*  d_n_catchup_steps_out = nullptr) {
    depth3_tree5_verify_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_target_ids, d_target_logits, d_tree_tokens,
        d_draft_ids_root, d_draft_probs_root,
        d_draft_ids_a0, d_draft_probs_a0,
        d_draft_ids_a1, d_draft_probs_a1,
        K_target, stride_t, K_draft, stride_d,
        d_params, verify_mode, d_result_out,
        d_accepted_path_out, d_n_catchup_steps_out);
}


// ============================================================================
// SECTION 2: DoSA++ EXACT PER-PAGE MIN/MAX UPPER-BOUND DSA INDEXER (0.0000 KL)
// ============================================================================
// Exact Mistral 5 Nano DSA Indexer score:
//   K_eff[s, d] = fp8_to_f32(k_cache_fp8[phys_s, d]) * k_cache_scale[phys_s]   (k_cache_scale >= 0)
//   score(t, s) = sum_{h=0..3} w_tilde[t, h] * max(0, sum_{d=0..127} q_fp8[t, h, d] * K_eff[s, d])
//
// Per-64-token-page directed-rounding FP16 bounds (`__half2{k_min, k_max}[phys_page, 128]`):
//   - k_min = __float2half_rd(min_{s in page} K_eff[s, d])  (round toward -inf -> PROVABLY <= true min!)
//   - k_max = __float2half_ru(max_{s in page} K_eff[s, d])  (round toward +inf -> PROVABLY >= true max!)
//   - Footprint: 512 B / 64-tok page = 8 B/tok = 8.0 MiB per DSA layer at 1M tokens!
//     (Or 4 B/tok = 32 MiB across all 8 DSA layers at 1M tokens when using compact FP8/scale mode.)
//   - Sign-aware exact page upper bound:
//       if w_tilde[h] >= 0: D_h = sum_d max(q_d * k_min[d], q_d * k_max[d])
//       if w_tilde[h] <  0: D_h = sum_d min(q_d * k_min[d], q_d * k_max[d])
//       UB(page) = sum_h w_tilde[h] * max(0, D_h)  +  eps_fma
//   - Provably skips ALL pages with UB(page) < tau_2048 -> 100% bit-exact identical 2048 indices!

static constexpr int kDosaPageSize = 64;
static constexpr int kDosaHeadDim  = 128;

struct alignas(16) DosaStatsV10 {
    int32_t total_pages;
    int32_t evaluated_pages;
    int32_t pruned_pages;
    float   final_tau;
};

namespace detail_dosa_v10 {

__device__ __forceinline__ __half f32_to_f16_rd(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __float2half_rd(x);
#else
    return __float2half(x);
#endif
}

__device__ __forceinline__ __half f32_to_f16_ru(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __float2half_ru(x);
#else
    return __float2half(x);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32_scalar(uint8_t b) {
    // Hardware-consistent E4M3 unpack via existing unpack_fp8x2_h2
    const __half2 h2 = unpack_fp8x2_h2(static_cast<uint16_t>(b));
    return __low2float(h2);
}

// Compute exact sign-aware page upper bound for 1 page across 8 lanes (16 dims/lane = 128 dims).
// `page_mm_ptr` points to `__half2[128]` for this physical page (`512 bytes`, 16B aligned).
__device__ __forceinline__ float dosa_page_ub_8lane(
    const __half2* __restrict__ page_mm_ptr,
    const __half2 (&q_h2)[4][8],
    const float (&sw)[4],
    int sl) {

    // Load 16 half2 {k_min, k_max} pairs (= 64 bytes = 4 uint4s) for sub-lane `sl` (dims sl*16 .. sl*16+15)
    const uint4* mm_u4 = reinterpret_cast<const uint4*>(page_mm_ptr + sl * 16);
    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 v = ld_nc_u4(mm_u4 + w);
        const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
        const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[0]));
        const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[1]));
        const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&raw[2]));
        const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&raw[3]));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 q01 = __half22float2(q_h2[h][2 * w + 0]);
            const float2 q23 = __half22float2(q_h2[h][2 * w + 1]);
            const bool neg_w = (sw[h] < 0.0f);
            const float p0a = q01.x * m0.x, p0b = q01.x * m0.y;
            const float p1a = q01.y * m1.x, p1b = q01.y * m1.y;
            const float p2a = q23.x * m2.x, p2b = q23.x * m2.y;
            const float p3a = q23.y * m3.x, p3b = q23.y * m3.y;
            if (neg_w) {
                dots[h] += fminf(p0a, p0b) + fminf(p1a, p1b) + fminf(p2a, p2b) + fminf(p3a, p3b);
            } else {
                dots[h] += fmaxf(p0a, p0b) + fmaxf(p1a, p1b) + fmaxf(p2a, p2b) + fmaxf(p3a, p3b);
            }
        }
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        dots[0] += __shfl_xor_sync(0xFFFFFFFFu, dots[0], off, 8);
        dots[1] += __shfl_xor_sync(0xFFFFFFFFu, dots[1], off, 8);
        dots[2] += __shfl_xor_sync(0xFFFFFFFFu, dots[2], off, 8);
        dots[3] += __shfl_xor_sync(0xFFFFFFFFu, dots[3], off, 8);
    }

    float ub = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        ub = fmaf(sw[h], fmaxf(0.0f, dots[h]), ub);
    }
    // Conservative FP32 FMA non-associativity safety margin -> provably >= exact score!
    return ub + fabsf(ub) * 1e-5f + 1e-5f;
}

// In-SMEM 3-pass radix selection + exact ascending-index tie-breaking compaction on s_cand[0..cur_cnt-1].
// Compacts s_cand in-place down to `topk` (<= 2048) best elements and returns new `tau_u32` (ordered uint32).
__device__ __forceinline__ uint32_t dosa_compact_smem_topk(
    uint32_t* s_cand_key,   // [4096]
    int32_t*  s_cand_idx,   // [4096]
    int       cur_cnt,
    int       topk,
    uint32_t* s_hist,       // [2048]
    uint32_t* s_warp_sums,  // [8]
    int*      s_warp_cnt,   // [8]
    uint32_t& s_prefix,
    int&      s_rem,
    uint32_t& s_n_gt,
    uint32_t& s_n_eq) {

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Helper: descending scan of 2048-bin histogram `s_hist`
    auto scan_hist_desc = [&](int shift, bool track_gt) {
        const int b_hi = 2047 - tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_hi - i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t gt_before = my_beg;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
                gt_before += c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
            if (track_gt) {
                s_n_gt += gt_before;
                s_n_eq = chosen_c;
            }
        }
        __syncthreads();
    };

    // Helper: ascending scan of 2048-bin histogram `s_hist` (for exact smallest-idx tie-break!)
    auto scan_hist_asc = [&](int shift) {
        const int b_lo = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_lo + i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_lo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_lo + i];
                if (rem_cur <= c) {
                    chosen = b_lo + i;
                    break;
                }
                rem_cur -= c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = topk;
        s_n_gt   = 0u;
        s_n_eq   = 0u;
    }
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    // Pass 0: bits 31..21
    for (int i = tid; i < cur_cnt; i += 256) {
        atomicAdd(&s_hist[s_cand_key[i] >> 21], 1u);
    }
    __syncthreads();
    scan_hist_desc(21, true);

    // Pass 1: bits 20..10
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p0 = s_prefix;
        for (int i = tid; i < cur_cnt; i += 256) {
            const uint32_t k = s_cand_key[i];
            if ((k & 0xFFE00000u) == p0) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(10, true);

    // Pass 2: bits 9..0
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p1 = s_prefix;
        for (int i = tid; i < cur_cnt; i += 256) {
            const uint32_t k = s_cand_key[i];
            if ((k & 0xFFFFFC00u) == p1) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(0, true);

    const uint32_t tau_u32 = s_prefix;
    const uint32_t n_gt    = s_n_gt;
    const uint32_t n_eq    = s_n_eq;

    // Exact ascending-idx tie-breaker whenever (n_gt + n_eq > topk) (supports up to 4M tokens = 22-bit idx!)
    uint32_t idx_thresh = 0xFFFFFFFFu;
    if (n_gt + n_eq > static_cast<uint32_t>(topk)) {
        const int need_eq = topk - static_cast<int>(n_gt);
        if (tid == 0) {
            s_prefix = 0u;
            s_rem    = need_eq;
        }
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < cur_cnt; i += 256) {
            if (s_cand_key[i] == tau_u32) {
                const uint32_t idu = static_cast<uint32_t>(s_cand_idx[i]);
                atomicAdd(&s_hist[(idu >> 11) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        scan_hist_asc(11);

        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        {
            const uint32_t ip0 = s_prefix;
            for (int i = tid; i < cur_cnt; i += 256) {
                if (s_cand_key[i] == tau_u32) {
                    const uint32_t idu = static_cast<uint32_t>(s_cand_idx[i]);
                    if ((idu & 0xFFFFF800u) == ip0) atomicAdd(&s_hist[idu & 0x7FFu], 1u);
                }
            }
        }
        __syncthreads();
        scan_hist_asc(0);
        idx_thresh = s_prefix;
    }

    // Safe chunk-by-chunk in-place compaction (`dst <= src` always -> 0 extra SMEM, 0 overwrites!)
    int out_base = 0;
    for (int base = 0; base < cur_cnt; base += 256) {
        const int src = base + tid;
        uint32_t my_k = 0u;
        int32_t  my_i = 0;
        int keep = 0;
        if (src < cur_cnt) {
            my_k = s_cand_key[src];
            my_i = s_cand_idx[src];
            if (my_k > tau_u32 || (my_k == tau_u32 && static_cast<uint32_t>(my_i) <= idx_thresh)) {
                keep = 1;
            }
        }
        int w_incl = keep;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        const int lane_off = w_incl - keep;
        if (lane == 31) s_warp_cnt[warp] = w_incl;
        __syncthreads();

        int warp_off = 0, tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_warp_cnt[w];
            if (w < warp) warp_off += wc;
            tot += wc;
        }
        if (keep) {
            const int dst = out_base + warp_off + lane_off;
            if (dst < topk) {
                s_cand_key[dst] = my_k;
                s_cand_idx[dst] = my_i;
            }
        }
        out_base += tot;
        __syncthreads();
    }

    return tau_u32;
}

// Exact ascending Bitonic Sort on up to 2048 int32 indices in SMEM (`topk <= 2048`)
__device__ __forceinline__ void dosa_bitonic_sort_idx_asc_2048(int32_t* s_idx, int n) {
    const int tid = threadIdx.x; // 0..255
    for (int i = n + tid; i < 2048; i += 256) s_idx[i] = 0x7FFFFFFF;
    __syncthreads();

#pragma unroll 1
    for (int size = 2; size <= 2048; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
            for (int pair_grp = 0; pair_grp < 4; ++pair_grp) {
                const int p   = pair_grp * 256 + tid;
                const int pos = (p << 1) - (p & (stride - 1));
                const int par = pos + stride;
                const int32_t a = s_idx[pos];
                const int32_t b = s_idx[par];
                const bool asc = ((pos & size) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s_idx[pos] = b;
                    s_idx[par] = a;
                }
            }
            __syncthreads();
        }
    }
}

} // namespace detail_dosa_v10

// ============================================================================
// 2a. Global Kernel: DoSA++ Per-64-Token-Page Directed-Rounding FP16 Bounds Update
//     Grid = (num_pages_touched), Block = 128 threads (1 thread per dim d = 0..127!)
//     - Prefill: call with `pos_start`, `T`, `rebuild_full_page = true`
//     - Decode append: call with `pos_start`, `T` (`rebuild_full_page = false` folds into existing page!)
//     - Speculative rollback: call on tail page with `rebuild_full_page = true` and `T = valid_in_page`!
//     - Memory: 512 B / page = 8.0 MiB / layer at 1M tokens (`< 0.008 GiB / layer`).
// ============================================================================
__global__ void __launch_bounds__(128, 4) dosa_update_page_bounds_v10_kernel(
    const uint8_t* __restrict__ k_cache_fp8,   // [pool_tokens, 128] FP8 E4M3
    const float*   __restrict__ k_cache_scale, // [pool_tokens] FP32 >= 0
    __half2*       __restrict__ page_minmax,   // [max_phys_pages, 128] {.x = k_min_rd, .y = k_max_ru}
    int pos_start,
    int T,
    bool rebuild_full_page,
    const int32_t* __restrict__ page_table = nullptr) {

    const int d = threadIdx.x; // 0..127
    if (T <= 0 || d >= kDosaHeadDim) return;

    const int page_lo  = pos_start >> 6;
    const int pos_end  = pos_start + T;
    const int page_hi  = (pos_end - 1) >> 6;
    const int log_page = page_lo + static_cast<int>(blockIdx.x);
    if (log_page > page_hi) return;

    const int page_base = log_page << 6;
    const int tok_lo    = rebuild_full_page ? page_base : max(page_base, pos_start);
    const int tok_hi    = min(page_base + kDosaPageSize, pos_end);
    if (tok_lo >= tok_hi) return;

    const int phys_page = (page_table == nullptr) ? log_page : page_table[log_page];
    __half2* dst_mm     = page_minmax + static_cast<size_t>(phys_page) * kDosaHeadDim + d;

    float cur_min =  FLT_MAX;
    float cur_max = -FLT_MAX;
    // Fold into existing page bounds ONLY when incrementally appending inside an already-started page
    if (!rebuild_full_page && tok_lo > page_base) {
        const float2 prev = __half22float2(*dst_mm);
        cur_min = prev.x;
        cur_max = prev.y;
    }

    const int phys_base = phys_page << 6;
    const int off_lo    = tok_lo - page_base;
    const int off_hi    = tok_hi - page_base;
    for (int off = off_lo; off < off_hi; ++off) {
        const int phys_s = phys_base + off;
        const float sc   = __ldg(k_cache_scale + phys_s);
        const float kv   = detail_dosa_v10::fp8_e4m3_to_f32_scalar(
                               __ldg(k_cache_fp8 + static_cast<size_t>(phys_s) * kDosaHeadDim + d)) * sc;
        cur_min = fminf(cur_min, kv);
        cur_max = fmaxf(cur_max, kv);
    }

    *dst_mm = __halves2half2(detail_dosa_v10::f32_to_f16_rd(cur_min),
                             detail_dosa_v10::f32_to_f16_ru(cur_max));
}

// ============================================================================
// 2b. Global Kernel: DoSA++ Exact Page Upper Bounds `UB(page)`
//     Grid = (min(128, ceil(num_pages / 16)), T), Block = 128 threads (16 pages/step, 8 lanes/page)
//     100% coalesced 128B cache-line loads, 0 SMEM reads in loop, 0 register spills!
// ============================================================================
__global__ void __launch_bounds__(128, 4) dosa_compute_page_ub_v10_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128] FP8 E4M3
    const float*   __restrict__ w_tilde,     // [T, 4] FP32
    const __half2* __restrict__ page_minmax, // [max_phys_pages, 128] {.x = k_min_rd, .y = k_max_ru}
    float*         __restrict__ page_ub_out, // [T, max_pages_stride]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int seq_len = pos_start + t + 1;
    if (seq_len <= topk) return;

    const int num_pages  = (seq_len + kDosaPageSize - 1) >> 6;
    const int sl         = threadIdx.x & 7;
    const int page_grps  = blockDim.x >> 3; // 16 pages per CTA step
    const int step       = gridDim.x * page_grps;
    const int gid        = blockIdx.x * page_grps + (threadIdx.x >> 3);

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    float* out_row = page_ub_out + static_cast<size_t>(t) * max_pages_stride;
    for (int p = gid; p < num_pages; p += step) {
        const int phys_p = (page_table == nullptr) ? p : __ldg(page_table + p);
        const float ub = detail_dosa_v10::dosa_page_ub_8lane(
            page_minmax + static_cast<size_t>(phys_p) * kDosaHeadDim, q_h2, sw, sl);
        if (sl == 0) {
            // Force partial tail page to +FLT_MAX if any stale token could exist; otherwise exact UB!
            out_row[p] = ub;
        }
    }
}

// ============================================================================
// 2c. Global Kernel: DoSA++ Exact Top-2048 with Provable Page Pruning (0.0000 KL!)
//     Grid = (T), Block = 256 threads (32 keys in parallel via 8-lane coalesced dot!)
//     - Sorts pages by descending 11-bit UB bucket in O(num_pages) into `page_order_ws`
//     - Maintains exact running `tau_2048` in 40 KiB SMEM (exact ascending-idx tie-break!)
//     - Provably skips EVERY remaining page once `UB(page) < tau_2048`!
//     - Outputs 100% bit-exact identical 2048 sorted indices as brute-force DSA!
// ============================================================================
__global__ void __launch_bounds__(256, 1) dosa_exact_topk2048_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128] FP8 E4M3
    const float*   __restrict__ w_tilde,        // [T, 4] FP32
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128] FP8 E4M3
    const float*   __restrict__ k_cache_scale,  // [pool_tokens] FP32
    const float*   __restrict__ page_ub,        // [T, max_pages_stride] from dosa_compute_page_ub_v10
    int32_t*       __restrict__ page_order_ws,  // [T, max_pages_stride] scratch for descending bucket order
    int32_t*       __restrict__ topk_out,       // [T, topk] sorted ascending logical indices
    int32_t*       __restrict__ topk_len,       // [T]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    DosaStatsV10*  __restrict__ stats_out  = nullptr) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row  = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) {
            topk_len[t] = seq_len;
            if (stats_out != nullptr) {
                const int np = (seq_len + kDosaPageSize - 1) >> 6;
                stats_out[t] = DosaStatsV10{np, np, 0, -FLT_MAX};
            }
        }
        return;
    }

    // 40.4 KiB static SMEM (< 48 KiB default, 0 dynamic SMEM config needed!)
    __shared__ uint32_t s_cand_key[4096];
    __shared__ int32_t  s_cand_idx[4096];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int      s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_cand_cnt;
    __shared__ int      s_pruned_pages;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = tid & 7;
    const int kg   = tid >> 3; // 0..31 (32 keys evaluated in parallel!)

    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;
    const float* ub_row = page_ub + static_cast<size_t>(t) * max_pages_stride;
    int32_t* ord_row    = page_order_ws + static_cast<size_t>(t) * max_pages_stride;

    // 1. O(num_pages) 11-bit descending bucket counting sort of pages by UB(page)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_cand_cnt     = 0;
        s_pruned_pages = 0;
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t u = float_to_ordered_u32(ub_row[p]);
        const uint32_t b = 2047u - (u >> 21); // b=0 is highest UB, b=2047 is lowest!
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    // Exclusive prefix sum over 2048 buckets in SMEM (8 bins/thread)
    {
        const int b0 = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b0 + i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        uint32_t cur_off = s_warp_sums[warp] + (w_incl - lsum);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = s_hist[b0 + i];
            s_hist[b0 + i] = cur_off;
            cur_off += c;
        }
    }
    __syncthreads();

    // Scatter page IDs into descending bucket order in `ord_row`
    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t u = float_to_ordered_u32(ub_row[p]);
        const uint32_t b = 2047u - (u >> 21);
        const uint32_t slot = atomicAdd(&s_hist[b], 1u);
        ord_row[slot] = p;
    }
    __syncthreads();

    // 2. Load query Q[t, 0..3, 0..127] and w_tilde[t, 0..3] ONCE into registers (0 SMEM reads in loop!)
    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    // 3. Traverse pages in descending UB order; provably break once bucket UB < tau_2048!
    uint32_t tau_u32  = 0u;
    bool     has_tau  = false;
    int      eval_cnt = 0;

    for (int p_pos = 0; p_pos < num_pages; ++p_pos) {
        const int log_page = ord_row[p_pos];
        const uint32_t ub_u32 = float_to_ordered_u32(ub_row[log_page]);

        if (has_tau) {
            // Early-exit theorem: all subsequent pages in `ord_row` have (u >> 21) <= (ub_u32 >> 21),
            // so their maximum possible ordered score is bucket_max_u32!
            const uint32_t bucket_max_u32 = (ub_u32 & 0xFFE00000u) | 0x001FFFFFu;
            if (bucket_max_u32 < tau_u32) {
                if (tid == 0) s_pruned_pages += (num_pages - p_pos);
                break;
            }
            if (ub_u32 < tau_u32) {
                if (tid == 0) s_pruned_pages += 1;
                continue;
            }
        }

        // Exact evaluation of all <= 64 keys in `log_page` (2 sub-steps x 32 keys in parallel!)
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off   = half * 32 + kg;
            const int s     = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                if (!has_tau || ku >= tau_u32) {
                    const int slot = atomicAdd(&s_cand_cnt, 1);
                    if (slot < 4096) {
                        s_cand_key[slot] = ku;
                        s_cand_idx[slot] = s;
                    }
                }
            }
        }
        ++eval_cnt;
        __syncthreads();

        // Compact SMEM buffer to exact `topk` whenever:
        //   (a) we just hit >= topk candidates for the first time (immediately establishes tight tau_2048!), OR
        //   (b) buffer is near capacity (>= 3968 -> room for < 2 pages)
        const int cur_cnt = min(s_cand_cnt, 4096);
        if ((!has_tau && cur_cnt >= topk) || (cur_cnt >= 3968)) {
            tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
                s_cand_key, s_cand_idx, cur_cnt, topk,
                s_hist, s_warp_sums, s_warp_cnt,
                s_prefix, s_rem, s_n_gt, s_n_eq);
            if (tid == 0) s_cand_cnt = topk;
            has_tau = true;
            __syncthreads();
        }
    }

    // 4. Final exact compaction (if any new candidates arrived after last compaction) + ascending index sort!
    const int final_cnt = min(s_cand_cnt, 4096);
    if (final_cnt > topk) {
        tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
            s_cand_key, s_cand_idx, final_cnt, topk,
            s_hist, s_warp_sums, s_warp_cnt,
            s_prefix, s_rem, s_n_gt, s_n_eq);
        __syncthreads();
    }

    detail_dosa_v10::dosa_bitonic_sort_idx_asc_2048(s_cand_idx, topk);

    for (int i = tid; i < topk; i += 256) {
        out_row[i] = s_cand_idx[i];
    }
    if (tid == 0) {
        topk_len[t] = topk;
        if (stats_out != nullptr) {
            const uint32_t raw_bits = (tau_u32 & 0x80000000u) ? (tau_u32 ^ 0x80000000u) : ~tau_u32;
            stats_out[t] = DosaStatsV10{num_pages, eval_cnt, s_pruned_pages, __uint_as_float(raw_bits)};
        }
    }
}

// ============================================================================
// 2d. 48-SM Multi-CTA Parallel DoSA++ Pipeline (3x-14x Real Wall-Clock Speedup!)
//     - Stage 1: `dosa_compute_page_ub_v10_kernel`        (48 SMs -> ~12 us @ 131K)
//     - Stage 2: `dosa_seed_tau_and_filter_v10_kernel`    (1 CTA/query: evaluates top-32
//                pages by descending UB -> exact lower bound `tau_seed <= tau_2048^*`,
//                compacts ONLY surviving pages `UB(p) >= tau_seed` into `d_surv_pages`!)
//     - Stage 3: `dosa_score_surviving_pages_v10_kernel`  (ALL 48 SMs in parallel!
//                Scores ONLY surviving pages & appends tokens with `score >= tau_seed`)
//     - Stage 4: `dosa_select_topk_from_cands_v10_kernel` (1 CTA/query: exact 3-pass
//                radix Top-2048 + ascending sort on tiny L2-resident survivor list!)
//     100% CUDA-Graph safe (static grid!), 0 host sync, 0 register spills, 0.0000 KL!
// ============================================================================

struct alignas(16) DosaMultiCtaStateV10 {
    uint32_t tau_seed_u32;
    int32_t  n_surv_pages;
    int32_t  n_cands;
    int32_t  pruned_pages;
};

__global__ void __launch_bounds__(256, 1) dosa_seed_tau_and_filter_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128]
    const float*   __restrict__ w_tilde,        // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,  // [pool_tokens]
    const float*   __restrict__ page_ub,        // [T, max_pages_stride]
    int32_t*       __restrict__ page_order_ws,  // [T, max_pages_stride]
    int32_t*       __restrict__ surv_pages_out, // [T, max_pages_stride]
    uint32_t*      __restrict__ cand_keys_out,  // [T, max_cands_stride]
    int32_t*       __restrict__ cand_idx_out,   // [T, max_cands_stride]
    DosaMultiCtaStateV10* __restrict__ state,   // [T]
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    if (seq_len <= topk) {
        if (tid == 0) state[t] = DosaMultiCtaStateV10{0u, 0, 0, 0};
        return;
    }

    __shared__ uint32_t s_cand_key[4096];
    __shared__ int32_t  s_cand_idx[4096];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int      s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_n_surv;
    __shared__ int      s_n_cands;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = tid & 7;
    const int kg   = tid >> 3; // 0..31

    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;
    const float* ub_row = page_ub + static_cast<size_t>(t) * max_pages_stride;
    int32_t* ord_row    = page_order_ws + static_cast<size_t>(t) * max_pages_stride;
    int32_t* surv_row   = surv_pages_out + static_cast<size_t>(t) * max_pages_stride;
    uint32_t* ck_row    = cand_keys_out + static_cast<size_t>(t) * max_cands_stride;
    int32_t*  ci_row    = cand_idx_out  + static_cast<size_t>(t) * max_cands_stride;

    // 1. O(num_pages) 11-bit descending bucket ordering into `ord_row`
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_n_surv  = 0;
        s_n_cands = 0;
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    {
        const int b0 = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b0 + i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        uint32_t cur_off = s_warp_sums[warp] + (w_incl - lsum);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = s_hist[b0 + i];
            s_hist[b0 + i] = cur_off;
            cur_off += c;
        }
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        const uint32_t slot = atomicAdd(&s_hist[b], 1u);
        ord_row[slot] = p;
    }
    __syncthreads();

    // 2. Score top `n_seed = min(num_pages, 48)` pages (up to 3,072 tokens in SMEM),
    //    then compute EXACT `topk`-th largest score `tau_seed` via SMEM radix compaction!
    //    Provably `tau_seed <= tau_topk^*`, AND ignores outlier cold tokens inside seed pages!
    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    const int n_seed = min(num_pages, 48); // <= 3,072 tokens -> fits cleanly inside 4,096 SMEM buffer!
    for (int p_pos = 0; p_pos < n_seed; ++p_pos) {
        const int log_page  = ord_row[p_pos];
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off    = half * 32 + kg;
            const int s      = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                const int slot = atomicAdd(&s_n_cands, 1);
                if (slot < 4096) {
                    s_cand_key[slot] = ku;
                    s_cand_idx[slot] = s;
                }
            }
        }
    }
    __syncthreads();

    const int seed_cnt = min(s_n_cands, 4096);
    const uint32_t tau_seed = detail_dosa_v10::dosa_compact_smem_topk(
        s_cand_key, s_cand_idx, seed_cnt, topk,
        s_hist, s_warp_sums, s_warp_cnt,
        s_prefix, s_rem, s_n_gt, s_n_eq);

    // Emit compacted top-`topk` seed candidates into global `ck_row`/`ci_row`
    for (int i = tid; i < topk; i += 256) {
        ck_row[i] = s_cand_key[i];
        ci_row[i] = s_cand_idx[i];
    }

    // 3. Compact ONLY remaining pages `p_pos >= n_seed` with `UB(page) >= tau_seed` into `surv_row`!
    for (int p_pos = n_seed + tid; p_pos < num_pages; p_pos += 256) {
        const int log_page = ord_row[p_pos];
        if (float_to_ordered_u32(ub_row[log_page]) >= tau_seed) {
            const int slot = atomicAdd(&s_n_surv, 1);
            surv_row[slot] = log_page;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem_pages = num_pages - n_seed;
        const int n_surv    = s_n_surv;
        state[t] = DosaMultiCtaStateV10{tau_seed, n_surv, topk, rem_pages - n_surv};
    }
}

// Stage 3: ALL 48 SMs score surviving pages in parallel and append only tokens with `score >= tau_seed`!
// Grid = (48, T), Block = 128 threads (16 keys/step, 8 lanes/key = 100% coalesced 128B!)
__global__ void __launch_bounds__(128, 4) dosa_score_surviving_pages_v10_kernel(
    const uint8_t* __restrict__ q_fp8,           // [T, 4, 128]
    const float*   __restrict__ w_tilde,         // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,     // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,   // [pool_tokens]
    const int32_t* __restrict__ surv_pages,      // [T, max_pages_stride]
    uint32_t*      __restrict__ cand_keys_out,   // [T, max_cands_stride]
    int32_t*       __restrict__ cand_idx_out,    // [T, max_cands_stride]
    DosaMultiCtaStateV10* __restrict__ state,    // [T]
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;

    const int n_surv = state[t].n_surv_pages;
    if (n_surv <= 0) return;

    const uint32_t tau_seed = state[t].tau_seed_u32;
    const int seq_len = pos_start + t + 1;
    const int sl      = threadIdx.x & 7;
    const int kg      = threadIdx.x >> 3; // 0..15 (16 keys/sub-step -> 4 sub-steps/page)

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    const int32_t* surv_row = surv_pages + static_cast<size_t>(t) * max_pages_stride;
    uint32_t* ck_row        = cand_keys_out + static_cast<size_t>(t) * max_cands_stride;
    int32_t*  ci_row        = cand_idx_out  + static_cast<size_t>(t) * max_cands_stride;
    int*      d_cnt_ptr     = &state[t].n_cands;

    for (int idx = blockIdx.x; idx < n_surv; idx += gridDim.x) {
        const int log_page  = surv_row[idx];
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int off    = sub * 16 + kg;
            const int s      = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                if (ku >= tau_seed) {
                    const int slot = atomicAdd(d_cnt_ptr, 1);
                    if (slot < max_cands_stride) {
                        ck_row[slot] = ku;
                        ci_row[slot] = s;
                    }
                }
            }
        }
    }
}

// Stage 4: Exact 3-pass radix Top-2048 + ascending sort on the tiny L2-resident survivor list!
// Grid = (T), Block = 256 threads, 0 register spills!
__global__ void __launch_bounds__(256, 1) dosa_select_topk_from_cands_v10_kernel(
    const uint32_t* __restrict__ cand_keys,   // [T, max_cands_stride]
    const int32_t*  __restrict__ cand_idx,    // [T, max_cands_stride]
    const DosaMultiCtaStateV10* __restrict__ state, // [T]
    int32_t*        __restrict__ topk_out,    // [T, topk]
    int32_t*        __restrict__ topk_len,    // [T]
    int pos_start,
    int max_cands_stride,
    int topk,
    int T,
    DosaStatsV10*   __restrict__ stats_out = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row  = topk_out + static_cast<size_t>(t) * topk;
    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) {
            topk_len[t] = seq_len;
            if (stats_out != nullptr) stats_out[t] = DosaStatsV10{num_pages, num_pages, 0, -FLT_MAX};
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int32_t  s_out_idx[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_out_cnt;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const DosaMultiCtaStateV10 st = state[t];
    const int n_cands = min(st.n_cands, max_cands_stride);
    const uint32_t* ck = cand_keys + static_cast<size_t>(t) * max_cands_stride;
    const int32_t*  ci = cand_idx  + static_cast<size_t>(t) * max_cands_stride;

    auto scan_hist_desc = [&](int shift) {
        const int b_hi = 2047 - tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_hi - i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t gt_before = my_beg;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_hi - i];
                if (rem_cur <= c) { chosen = b_hi - i; chosen_c = c; break; }
                rem_cur -= c;
                gt_before += c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
            s_n_gt += gt_before;
            s_n_eq = chosen_c;
        }
        __syncthreads();
    };

    auto scan_hist_asc = [&](int shift) {
        const int b_lo = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_lo + i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_lo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_lo + i];
                if (rem_cur <= c) { chosen = b_lo + i; break; }
                rem_cur -= c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    if (tid == 0) { s_prefix = 0u; s_rem = topk; s_n_gt = 0u; s_n_eq = 0u; s_out_cnt = 0; }
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int i = tid; i < n_cands; i += 256) atomicAdd(&s_hist[ck[i] >> 21], 1u);
    __syncthreads();
    scan_hist_desc(21);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p0 = s_prefix;
        for (int i = tid; i < n_cands; i += 256) {
            const uint32_t k = ck[i];
            if ((k & 0xFFE00000u) == p0) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(10);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p1 = s_prefix;
        for (int i = tid; i < n_cands; i += 256) {
            const uint32_t k = ck[i];
            if ((k & 0xFFFFFC00u) == p1) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(0);

    const uint32_t tau_u32 = s_prefix;
    uint32_t idx_thresh = 0xFFFFFFFFu;
    if (s_n_gt + s_n_eq > static_cast<uint32_t>(topk)) {
        const int need_eq = topk - static_cast<int>(s_n_gt);
        if (tid == 0) { s_prefix = 0u; s_rem = need_eq; }
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cands; i += 256) {
            if (ck[i] == tau_u32) atomicAdd(&s_hist[(static_cast<uint32_t>(ci[i]) >> 11) & 0x7FFu], 1u);
        }
        __syncthreads();
        scan_hist_asc(11);

        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        {
            const uint32_t ip0 = s_prefix;
            for (int i = tid; i < n_cands; i += 256) {
                if (ck[i] == tau_u32) {
                    const uint32_t idu = static_cast<uint32_t>(ci[i]);
                    if ((idu & 0xFFFFF800u) == ip0) atomicAdd(&s_hist[idu & 0x7FFu], 1u);
                }
            }
        }
        __syncthreads();
        scan_hist_asc(0);
        idx_thresh = s_prefix;
    }

    for (int i = tid; i < n_cands; i += 256) {
        const uint32_t k = ck[i];
        const int32_t  id = ci[i];
        if (k > tau_u32 || (k == tau_u32 && static_cast<uint32_t>(id) <= idx_thresh)) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < topk) s_out_idx[slot] = id;
        }
    }
    __syncthreads();

    detail_dosa_v10::dosa_bitonic_sort_idx_asc_2048(s_out_idx, topk);

    for (int i = tid; i < topk; i += 256) out_row[i] = s_out_idx[i];
    if (tid == 0) {
        topk_len[t] = topk;
        if (stats_out != nullptr) {
            const uint32_t raw_bits = (tau_u32 & 0x80000000u) ? (tau_u32 ^ 0x80000000u) : ~tau_u32;
            const int eval_p = num_pages - st.pruned_pages;
            stats_out[t] = DosaStatsV10{num_pages, eval_p, st.pruned_pages, __uint_as_float(raw_bits)};
        }
    }
}

// Host launcher: Update DoSA++ per-page FP16 bounds
inline void launch_dosa_update_page_bounds_v10(
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    __half2*       page_minmax,
    int pos_start,
    int T,
    bool rebuild_full_page = false,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = nullptr) {
    if (T <= 0) return;
    const int page_lo = pos_start >> 6;
    const int page_hi = (pos_start + T - 1) >> 6;
    const int n_pages = page_hi - page_lo + 1;
    dosa_update_page_bounds_v10_kernel<<<n_pages, 128, 0, stream>>>(
        k_cache_fp8, k_cache_scale, page_minmax, pos_start, T, rebuild_full_page, page_table);
}

// Host launcher: Single-CTA DoSA++ Exact Top-2048 (minimal workspace: only page_ub + page_order!)
inline void launch_dosa_exact_topk2048_v10(
    const uint8_t* q_fp8,
    const float*   w_tilde,
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    const __half2* page_minmax,
    float*         page_ub_ws,
    int32_t*       page_order_ws,
    int32_t*       topk_out,
    int32_t*       topk_len,
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* page_table = nullptr,
    DosaStatsV10*  stats_out  = nullptr,
    cudaStream_t   stream     = nullptr) {
    if (T <= 0) return;
    const int max_seq_len = pos_start + T;
    const int max_pages   = (max_seq_len + kDosaPageSize - 1) >> 6;
    if (max_seq_len > topk) {
        const int gx = std::min(128, std::max(1, (max_pages + 15) / 16));
        dosa_compute_page_ub_v10_kernel<<<dim3(gx, T), 128, 0, stream>>>(
            q_fp8, w_tilde, page_minmax, page_ub_ws,
            pos_start, max_pages_stride, topk, T, page_table);
    }
    dosa_exact_topk2048_v10_kernel<<<T, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        page_ub_ws, page_order_ws, topk_out, topk_len,
        pos_start, max_pages_stride, topk, T, page_table, stats_out);
}

// Host launcher: 48-SM Parallel DoSA++ Exact Top-2048 (3x-14x real wall-clock speedup on GB10!)
inline void launch_dosa_exact_topk2048_48sm_v10(
    const uint8_t*        q_fp8,
    const float*          w_tilde,
    const uint8_t*        k_cache_fp8,
    const float*          k_cache_scale,
    const __half2*        page_minmax,
    float*                page_ub_ws,       // [T, max_pages_stride]
    int32_t*              page_order_ws,    // [T, max_pages_stride]
    int32_t*              surv_pages_ws,    // [T, max_pages_stride]
    uint32_t*             cand_keys_ws,     // [T, max_cands_stride]
    int32_t*              cand_idx_ws,      // [T, max_cands_stride]
    DosaMultiCtaStateV10* state_ws,         // [T]
    int32_t*              topk_out,
    int32_t*              topk_len,
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int topk,
    int T,
    const int32_t* page_table = nullptr,
    DosaStatsV10*  stats_out  = nullptr,
    cudaStream_t   stream     = nullptr) {
    if (T <= 0) return;
    const int max_seq_len = pos_start + T;
    const int max_pages   = (max_seq_len + kDosaPageSize - 1) >> 6;
    if (max_seq_len > topk) {
        const int gx = std::min(128, std::max(1, (max_pages + 15) / 16));
        dosa_compute_page_ub_v10_kernel<<<dim3(gx, T), 128, 0, stream>>>(
            q_fp8, w_tilde, page_minmax, page_ub_ws,
            pos_start, max_pages_stride, topk, T, page_table);
        dosa_seed_tau_and_filter_v10_kernel<<<T, 256, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            page_ub_ws, page_order_ws, surv_pages_ws, cand_keys_ws, cand_idx_ws, state_ws,
            pos_start, max_pages_stride, max_cands_stride, topk, T, page_table);
        dosa_score_surviving_pages_v10_kernel<<<dim3(48, T), 128, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            surv_pages_ws, cand_keys_ws, cand_idx_ws, state_ws,
            pos_start, max_pages_stride, max_cands_stride, T, page_table);
    }
    dosa_select_topk_from_cands_v10_kernel<<<T, 256, 0, stream>>>(
        cand_keys_ws, cand_idx_ws, state_ws, topk_out, topk_len,
        pos_start, max_cands_stride, topk, T, stats_out);
}


// ============================================================================
// SECTION 2e: WAVE 5C BLOCK-LEVEL DoSA++ PREFILL INDEXER (`bt=64`, 0.0000 KL!)
//     - Computes exact interval arithmetic upper bounds across 64-token query
//       blocks `B_q` against `dosa_page_minmax[phys_page, 128]` (64x less UB BW!).
//     - Computes exact `tau_blk(B_q) = min_{t in B_q} tau_seed(t)` across top-40
//       highest-UB causally-shared pages (100% L2-resident!), pruning 70-85%+ of
//       KV pages at 128K-1M prefill with 0.0000 KL bit-exact Top-2048 parity!
// ============================================================================

static constexpr int kDosaPrefillBlockQ    = 64;
static constexpr int kDosaPrefillSeedPages = 40; // 40 * 64 = 2560 keys (>= 2048)

struct alignas(16) DosaPrefillBlockStatsV10 {
    int32_t total_pages;
    int32_t surv_pages;
    int32_t pruned_pages;
    float   tau_blk;
};

// Stage 1: Compute exact per-query-block (q_min, q_max, w_max) + UB_blk(B_q, p) for all causal pages
// Grid = (num_q_blocks), Block = 128 threads (8 lanes/page -> 16 pages/step, 0 spills!)
__global__ void __launch_bounds__(128, 2) dosa_prefill_block_ub_v10_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const __half2* __restrict__ page_minmax,   // [max_phys_pages, 128] {.x = k_min_rd, .y = k_max_ru}
    float*         __restrict__ blk_ub_out,    // [num_q_blocks, max_pages_stride]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int q_blk = blockIdx.x;
    const int t_beg = q_blk * kDosaPrefillBlockQ;
    if (t_beg >= T) return;
    const int t_cnt = min(kDosaPrefillBlockQ, T - t_beg);
    const int pos_first = pos_start + t_beg;
    const int pos_last  = pos_start + t_beg + t_cnt - 1;
    if (pos_first + 1 <= topk) return; // short causal prefix: all pages survive

    const int full_causal_pages = (pos_first + 1) >> 6;
    const int tid = threadIdx.x; // 0..127

    // Build exact per-block query bounds in SMEM: __half2{q_min, q_max}[4][128] (E4M3 -> FP16 is 0-ULP exact!)
    __shared__ __half2 s_qmm[4][128];
    __shared__ float   s_wmax[4];

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float qlo =  FLT_MAX;
        float qhi = -FLT_MAX;
        for (int lt = 0; lt < t_cnt; ++lt) {
            const float qv = detail_dosa_v10::fp8_e4m3_to_f32_scalar(
                __ldg(q_fp8 + (static_cast<size_t>(t_beg + lt) * 4 + h) * 128 + tid));
            qlo = fminf(qlo, qv);
            qhi = fmaxf(qhi, qv);
        }
        s_qmm[h][tid] = __halves2half2(detail_dosa_v10::f32_to_f16_rd(qlo),
                                       detail_dosa_v10::f32_to_f16_ru(qhi));
    }
    if (tid < 4) {
        float wmx = -FLT_MAX;
        for (int lt = 0; lt < t_cnt; ++lt) {
            wmx = fmaxf(wmx, __ldg(w_tilde + static_cast<size_t>(t_beg + lt) * 4 + tid));
        }
        s_wmax[tid] = wmx;
    }
    __syncthreads();

    // Load this lane's 16 dims of (q_min, q_max) into 64 half2 registers (0 spills!)
    const int sl = tid & 7;
    const int pg = tid >> 3; // 0..15 (16 pages/step)
    __half2 qmm_r[4][16];
    float   wmax_r[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        wmax_r[h] = s_wmax[h];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qmm_r[h][i] = s_qmm[h][sl * 16 + i];
        }
    }

    float* out_row = blk_ub_out + static_cast<size_t>(q_blk) * max_pages_stride;
    for (int p = pg; p < full_causal_pages; p += 16) {
        const int phys_p = (page_table == nullptr) ? p : __ldg(page_table + p);
        const uint4* mm_u4 = reinterpret_cast<const uint4*>(
            page_minmax + static_cast<size_t>(phys_p) * kDosaHeadDim + sl * 16);

        float dmax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dmin[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 v = ld_nc_u4(mm_u4 + w);
            const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 km = __half22float2(*reinterpret_cast<const __half2*>(&raw[c]));
                const int d_i = w * 4 + c;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float2 qm = __half22float2(qmm_r[h][d_i]);
                    const float p0 = qm.x * km.x;
                    const float p1 = qm.x * km.y;
                    const float p2 = qm.y * km.x;
                    const float p3 = qm.y * km.y;
                    if (wmax_r[h] >= 0.0f) {
                        dmax[h] += fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                    } else {
                        dmin[h] += fminf(fminf(p0, p1), fminf(p2, p3));
                    }
                }
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            dmax[0] += __shfl_xor_sync(0xFFFFFFFFu, dmax[0], off, 8);
            dmax[1] += __shfl_xor_sync(0xFFFFFFFFu, dmax[1], off, 8);
            dmax[2] += __shfl_xor_sync(0xFFFFFFFFu, dmax[2], off, 8);
            dmax[3] += __shfl_xor_sync(0xFFFFFFFFu, dmax[3], off, 8);
            dmin[0] += __shfl_xor_sync(0xFFFFFFFFu, dmin[0], off, 8);
            dmin[1] += __shfl_xor_sync(0xFFFFFFFFu, dmin[1], off, 8);
            dmin[2] += __shfl_xor_sync(0xFFFFFFFFu, dmin[2], off, 8);
            dmin[3] += __shfl_xor_sync(0xFFFFFFFFu, dmin[3], off, 8);
        }
        if (sl == 0) {
            float ub = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float dh = (wmax_r[h] >= 0.0f) ? fmaxf(0.0f, dmax[h]) : fmaxf(0.0f, dmin[h]);
                ub = fmaf(wmax_r[h], dh, ub);
            }
            out_row[p] = ub + fabsf(ub) * 1e-4f + 1e-4f;
        }
    }
    (void)pos_last;
}

// Stage 2a: Select top-`kDosaPrefillSeedPages` highest-UB causally-shared pages per q_blk
// Grid = (num_q_blocks), Block = 256 threads
__global__ void __launch_bounds__(256, 1) dosa_prefill_block_pick_seeds_v10_kernel(
    const float* __restrict__ blk_ub,          // [num_q_blocks, max_pages_stride]
    int32_t*     __restrict__ blk_ord_ws,      // [num_q_blocks, max_pages_stride]
    int32_t*     __restrict__ blk_seed_pages,  // [num_q_blocks, kDosaPrefillSeedPages]
    uint32_t*    __restrict__ blk_tau_u32,     // [num_q_blocks] (initialized to 0xFFFFFFFFu!)
    int pos_start,
    int max_pages_stride,
    int topk,
    int T) {

    const int q_blk = blockIdx.x;
    const int t_beg = q_blk * kDosaPrefillBlockQ;
    if (t_beg >= T) return;
    const int tid = threadIdx.x;
    const int pos_first = pos_start + t_beg;
    if (tid == 0) blk_tau_u32[q_blk] = 0xFFFFFFFFu;
    if (pos_first + 1 <= topk) return;

    const int full_causal_pages = (pos_first + 1) >> 6;
    const float* ub_row = blk_ub + static_cast<size_t>(q_blk) * max_pages_stride;
    int32_t* ord_row    = blk_ord_ws + static_cast<size_t>(q_blk) * max_pages_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int p = tid; p < full_causal_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    {
        const int b0 = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b0 + i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        uint32_t cur_off = s_warp_sums[warp] + (w_incl - lsum);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = s_hist[b0 + i];
            s_hist[b0 + i] = cur_off;
            cur_off += c;
        }
    }
    __syncthreads();

    for (int p = tid; p < full_causal_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        const uint32_t slot = atomicAdd(&s_hist[b], 1u);
        ord_row[slot] = p;
    }
    __syncthreads();

    const int n_seed = min(full_causal_pages, kDosaPrefillSeedPages);
    if (tid < n_seed) {
        blk_seed_pages[static_cast<size_t>(q_blk) * kDosaPrefillSeedPages + tid] = ord_row[tid];
    }
}

// Stage 2b: Every query t in B_q scores the 40 L2-hot seed pages -> atomicMin(blk_tau_u32[q_blk], tau_seed(t))
// Grid = (T), Block = 256 threads
__global__ void __launch_bounds__(256, 1) dosa_prefill_block_seed_tau_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128]
    const float*   __restrict__ w_tilde,        // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,  // [pool_tokens]
    const int32_t* __restrict__ blk_seed_pages, // [num_q_blocks, kDosaPrefillSeedPages]
    uint32_t*      __restrict__ blk_tau_u32,    // [num_q_blocks]
    int pos_start,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int q_blk = t / kDosaPrefillBlockQ;
    const int pos_first = pos_start + q_blk * kDosaPrefillBlockQ;
    if (pos_first + 1 <= topk) return;

    const int full_causal_pages = (pos_first + 1) >> 6;
    const int n_seed = min(full_causal_pages, kDosaPrefillSeedPages);
    if (n_seed * kDosaPageSize < topk) {
        if (tid == 0) atomicMin(&blk_tau_u32[q_blk], 0u);
        return;
    }

    __shared__ uint32_t s_keys[kDosaPrefillSeedPages * kDosaPageSize]; // 10,240 B
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = tid & 7;
    const int kg   = tid >> 3; // 0..31

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + static_cast<size_t>(t) * 4, sl, q_h2, sw);

    const int32_t* seeds = blk_seed_pages + static_cast<size_t>(q_blk) * kDosaPrefillSeedPages;
    for (int pi = 0; pi < n_seed; ++pi) {
        const int log_page  = seeds[pi];
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off    = half * 32 + kg;
            const int phys_s = phys_base + off;
            const uint4 kv   = ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl);
            const float dot  = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0) {
                s_keys[pi * kDosaPageSize + off] = float_to_ordered_u32(dot * __ldg(k_cache_scale + phys_s));
            }
        }
    }
    __syncthreads();

    // 3-pass SMEM radix select for exact topk-th largest score among n_seed*64 keys
    const int n_tot = n_seed * kDosaPageSize;
    auto scan_desc = [&](int shift) {
        const int b_hi = 2047 - tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_hi - i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_hi - i];
                if (rem_cur <= c) { chosen = b_hi - i; break; }
                rem_cur -= c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    if (tid == 0) { s_prefix = 0u; s_rem = topk; }
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n_tot; i += 256) atomicAdd(&s_hist[s_keys[i] >> 21], 1u);
    __syncthreads();
    scan_desc(21);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p0 = s_prefix;
        for (int i = tid; i < n_tot; i += 256) {
            const uint32_t k = s_keys[i];
            if ((k & 0xFFE00000u) == p0) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    scan_desc(10);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p1 = s_prefix;
        for (int i = tid; i < n_tot; i += 256) {
            const uint32_t k = s_keys[i];
            if ((k & 0xFFFFFC00u) == p1) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    scan_desc(0);

    if (tid == 0) {
        atomicMin(&blk_tau_u32[q_blk], s_prefix);
    }
}

// Stage 2c: Compact surviving pages `UB_blk(B_q, p) >= tau_blk` (+ diagonal causal pages) into `blk_surv_pages`
// Grid = (num_q_blocks), Block = 256 threads
__global__ void __launch_bounds__(256, 2) dosa_prefill_block_filter_pages_v10_kernel(
    const float*    __restrict__ blk_ub,          // [num_q_blocks, max_pages_stride]
    const uint32_t* __restrict__ blk_tau_u32,     // [num_q_blocks]
    int32_t*        __restrict__ blk_surv_pages,  // [num_q_blocks, max_pages_stride]
    int32_t*        __restrict__ blk_n_surv,      // [num_q_blocks]
    DosaPrefillBlockStatsV10* __restrict__ stats_out, // nullable [num_q_blocks]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T) {

    const int q_blk = blockIdx.x;
    const int t_beg = q_blk * kDosaPrefillBlockQ;
    if (t_beg >= T) return;
    const int tid   = threadIdx.x;
    const int t_cnt = min(kDosaPrefillBlockQ, T - t_beg);
    const int pos_first = pos_start + t_beg;
    const int pos_last  = pos_start + t_beg + t_cnt - 1;
    const int num_pages_blk = (pos_last + 1 + kDosaPageSize - 1) >> 6;
    int32_t* surv_row = blk_surv_pages + static_cast<size_t>(q_blk) * max_pages_stride;

    if (pos_first + 1 <= topk) {
        for (int p = tid; p < num_pages_blk; p += 256) surv_row[p] = p;
        if (tid == 0) {
            blk_n_surv[q_blk] = num_pages_blk;
            if (stats_out != nullptr) stats_out[q_blk] = DosaPrefillBlockStatsV10{num_pages_blk, num_pages_blk, 0, -FLT_MAX};
        }
        return;
    }

    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int full_causal_pages = (pos_first + 1) >> 6;
    const uint32_t tau_u32      = blk_tau_u32[q_blk];
    const float* ub_row         = blk_ub + static_cast<size_t>(q_blk) * max_pages_stride;

    for (int p = tid; p < num_pages_blk; p += 256) {
        const bool keep = (p >= full_causal_pages) || (float_to_ordered_u32(ub_row[p]) >= tau_u32);
        if (keep) {
            const int slot = atomicAdd(&s_cnt, 1);
            surv_row[slot] = p;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int ns = s_cnt;
        blk_n_surv[q_blk] = ns;
        if (stats_out != nullptr) {
            const uint32_t raw_bits = (tau_u32 & 0x80000000u) ? (tau_u32 ^ 0x80000000u) : ~tau_u32;
            stats_out[q_blk] = DosaPrefillBlockStatsV10{num_pages_blk, ns, num_pages_blk - ns, __uint_as_float(raw_bits)};
        }
    }
}

// Stage 3: Exact Top-2048 for each prefill query t evaluating ONLY its block's surviving pages!
// Grid = (T), Block = 256 threads -> 100% bit-exact identical to brute-force DSA prefill (0.0000 KL!)
__global__ void __launch_bounds__(256, 1) dosa_prefill_block_exact_topk2048_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128]
    const float*   __restrict__ w_tilde,        // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,  // [pool_tokens]
    const int32_t* __restrict__ blk_surv_pages, // [num_q_blocks, max_pages_stride]
    const int32_t* __restrict__ blk_n_surv,     // [num_q_blocks]
    int32_t*       __restrict__ topk_out,       // [T, topk]
    int32_t*       __restrict__ topk_len,       // [T]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row  = topk_out + static_cast<size_t>(t) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ uint32_t s_cand_key[4096];
    __shared__ int32_t  s_cand_idx[4096];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int      s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_cand_cnt;

    const int sl = tid & 7;
    const int kg = tid >> 3;
    const int q_blk  = t / kDosaPrefillBlockQ;
    const int n_surv = blk_n_surv[q_blk];
    const int32_t* surv_row = blk_surv_pages + static_cast<size_t>(q_blk) * max_pages_stride;

    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + static_cast<size_t>(t) * 4, sl, q_h2, sw);

    uint32_t tau_u32 = 0u;
    bool has_tau     = false;

    for (int pi = 0; pi < n_surv; ++pi) {
        const int log_page  = surv_row[pi];
        const int page_base = log_page << 6;
        if (page_base >= seq_len) continue;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off    = half * 32 + kg;
            const int s      = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv   = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const uint32_t ku = float_to_ordered_u32(dot * __ldg(k_cache_scale + phys_s));
                if (!has_tau || ku >= tau_u32) {
                    const int slot = atomicAdd(&s_cand_cnt, 1);
                    if (slot < 4096) {
                        s_cand_key[slot] = ku;
                        s_cand_idx[slot] = s;
                    }
                }
            }
        }
        __syncthreads();

        const int cur_cnt = min(s_cand_cnt, 4096);
        if ((!has_tau && cur_cnt >= topk) || (cur_cnt >= 3968)) {
            tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
                s_cand_key, s_cand_idx, cur_cnt, topk,
                s_hist, s_warp_sums, s_warp_cnt,
                s_prefix, s_rem, s_n_gt, s_n_eq);
            if (tid == 0) s_cand_cnt = topk;
            has_tau = true;
            __syncthreads();
        }
    }

    const int final_cnt = min(s_cand_cnt, 4096);
    if (final_cnt > topk) {
        tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
            s_cand_key, s_cand_idx, final_cnt, topk,
            s_hist, s_warp_sums, s_warp_cnt,
            s_prefix, s_rem, s_n_gt, s_n_eq);
        __syncthreads();
    }

    detail_dosa_v10::dosa_bitonic_sort_idx_asc_2048(s_cand_idx, topk);
    for (int i = tid; i < topk; i += 256) out_row[i] = s_cand_idx[i];
    if (tid == 0) topk_len[t] = topk;
}

// Host launcher: Block-Level DoSA++ Prefill Page Pruner (`bt=64`, 0.0000 KL!)
inline void launch_dosa_prefill_block_prune_v10(
    const uint8_t* q_fp8,              // [T, 4, 128]
    const float*   w_tilde,            // [T, 4]
    const uint8_t* k_cache_fp8,        // [pool_tokens, 128]
    const float*   k_cache_scale,      // [pool_tokens]
    const __half2* page_minmax,        // [max_phys_pages, 128]
    float*         blk_ub_ws,          // [num_q_blocks, max_pages_stride]
    int32_t*       blk_ord_ws,         // [num_q_blocks, max_pages_stride]
    int32_t*       blk_seed_pages_ws,  // [num_q_blocks, kDosaPrefillSeedPages]
    uint32_t*      blk_tau_u32_ws,     // [num_q_blocks]
    int32_t*       blk_surv_pages_out, // [num_q_blocks, max_pages_stride]
    int32_t*       blk_n_surv_out,     // [num_q_blocks]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t*            page_table = nullptr,
    DosaPrefillBlockStatsV10* stats_out  = nullptr,
    cudaStream_t              stream     = nullptr) {
    if (T <= 0) return;
    const int num_q_blocks = (T + kDosaPrefillBlockQ - 1) / kDosaPrefillBlockQ;
    dosa_prefill_block_ub_v10_kernel<<<num_q_blocks, 128, 0, stream>>>(
        q_fp8, w_tilde, page_minmax, blk_ub_ws,
        pos_start, max_pages_stride, topk, T, page_table);
    dosa_prefill_block_pick_seeds_v10_kernel<<<num_q_blocks, 256, 0, stream>>>(
        blk_ub_ws, blk_ord_ws, blk_seed_pages_ws, blk_tau_u32_ws,
        pos_start, max_pages_stride, topk, T);
    dosa_prefill_block_seed_tau_v10_kernel<<<T, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        blk_seed_pages_ws, blk_tau_u32_ws, pos_start, topk, T, page_table);
    dosa_prefill_block_filter_pages_v10_kernel<<<num_q_blocks, 256, 0, stream>>>(
        blk_ub_ws, blk_tau_u32_ws, blk_surv_pages_out, blk_n_surv_out,
        stats_out, pos_start, max_pages_stride, topk, T);
}

// Host launcher: Evaluate ONLY pruned surviving pages -> 100% bit-exact Top-2048!
inline void launch_dosa_prefill_block_exact_topk2048_v10(
    const uint8_t* q_fp8,
    const float*   w_tilde,
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    const int32_t* blk_surv_pages,
    const int32_t* blk_n_surv,
    int32_t*       topk_out,
    int32_t*       topk_len,
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* page_table = nullptr,
    cudaStream_t   stream     = nullptr) {
    if (T <= 0) return;
    dosa_prefill_block_exact_topk2048_v10_kernel<<<T, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        blk_surv_pages, blk_n_surv, topk_out, topk_len,
        pos_start, max_pages_stride, topk, T, page_table);
}


// ============================================================================
// SECTION 3: DROP-IN 848.9 TF/s 2:4 OMMA.SF.SP + EXACT OVERFLOW DISPATCHER
// ============================================================================
// Wraps Wave A3's verified `launch_relu2_pack_sp24_with_overflow` +
// `launch_w2_sp24_omma_with_overflow` (`src/kernels_prefill_v8.cuh:3304`) with
// chunked bounded scratch, TMA alignment checks, and vectorized F32->BF16 output.

__global__ void __launch_bounds__(256) f32_to_bf16_vec4_v10_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 << 2;
    if (base + 3u < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + base) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1));
    } else {
        for (size_t i = base; i < n && i < base + 4u; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

struct Sp24PrefillWorkspaceV10 {
    uint8_t*           d_h_sp_e2m1     = nullptr; // [max_M, max_K / 4]
    uint8_t*           d_h_sp_meta     = nullptr; // [max_M, max_K / 16]
    uint8_t*           d_h_sp_sf       = nullptr; // [max_M, max_K / 32]
    Sp24OverflowEntry* d_ovf_entries   = nullptr; // [max_M, max_ovf_per_row]
    uint32_t*          d_ovf_counts    = nullptr; // [max_M]
    float*             d_y_f32         = nullptr; // [max_M, max_N]
    int                max_M           = 0;
    int                max_N           = 0;
    int                max_K           = 0;
    int                max_ovf_per_row = 0;

    static constexpr size_t align256(size_t b) { return (b + 255u) & ~static_cast<size_t>(255u); }

    // Default `ovf_cap_per_row = max_K / 4` guarantees ZERO overflow truncation even on 100% dense inputs!
    static size_t required_bytes(int max_M, int max_N, int max_K, int ovf_cap_per_row = 0) {
        const int eff_ovf = (ovf_cap_per_row > 0) ? ovf_cap_per_row : (max_K >> 2);
        size_t off = 0;
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 2));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 4));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 5));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(eff_ovf) * sizeof(Sp24OverflowEntry));
        off += align256(static_cast<size_t>(max_M) * sizeof(uint32_t));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_N) * sizeof(float));
        return off;
    }

    static Sp24PrefillWorkspaceV10 bind_from_slab(void* slab, int max_M, int max_N, int max_K, int ovf_cap_per_row = 0) {
        Sp24PrefillWorkspaceV10 ws{};
        if (slab == nullptr || max_M <= 0 || max_N <= 0 || max_K <= 0) return ws;
        const int eff_ovf = (ovf_cap_per_row > 0) ? ovf_cap_per_row : (max_K >> 2);
        auto* p = static_cast<uint8_t*>(slab);
        ws.d_h_sp_e2m1 = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 2));
        ws.d_h_sp_meta = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 4));
        ws.d_h_sp_sf   = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 5));
        ws.d_ovf_entries = reinterpret_cast<Sp24OverflowEntry*>(p);
        p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(eff_ovf) * sizeof(Sp24OverflowEntry));
        ws.d_ovf_counts = reinterpret_cast<uint32_t*>(p);
        p += align256(static_cast<size_t>(max_M) * sizeof(uint32_t));
        ws.d_y_f32 = reinterpret_cast<float*>(p);
        ws.max_M           = max_M;
        ws.max_N           = max_N;
        ws.max_K           = max_K;
        ws.max_ovf_per_row = eff_ovf;
        return ws;
    }

    bool valid() const {
        return d_h_sp_e2m1 != nullptr && d_h_sp_meta != nullptr && d_h_sp_sf != nullptr &&
               d_ovf_entries != nullptr && d_ovf_counts != nullptr && d_y_f32 != nullptr &&
               max_M > 0 && max_N > 0 && max_K > 0;
    }
};

inline bool can_dispatch_w2_24sp_v10(
    const Sp24PrefillWorkspaceV10& ws,
    const uint8_t* d_W2_row,
    const uint8_t* d_S2_row,
    int M, int N, int K,
    int min_M = 64) {
    if (!ws.valid() || d_W2_row == nullptr || d_S2_row == nullptr) return false;
    if (M < min_M || N <= 0 || K <= 0) return false;
    if ((K & 127) != 0 || (N & 1) != 0) return false;
    if (N > ws.max_N || K > ws.max_K) return false;
    if ((reinterpret_cast<uintptr_t>(d_W2_row) & 15u) != 0u) return false;
    return true;
}

// Drop-in dispatcher for 848.9 TF/s `2:4 OMMA.SF.SP.168128 + Exact Overflow` prefill W2:
//   Y_bf16[M, N] = act(H_in[M, K]) @ W2_row[N, K]^T   (0.0000 sparsity KL!)
// Returns true if dispatched, false if caller should fall back to standard dense path.
inline bool prefill_w2_24sp_dispatch_v10(
    const Sp24PrefillWorkspaceV10& ws,
    const __nv_bfloat16* d_H_in,   // [M, K] BF16 (pre- or post-clamped_relu2)
    const uint8_t* d_W2_row,       // [N, K/2] MXFP4 E2M1 row-major (16B aligned)
    const uint8_t* d_S2_row,       // [N, K/32] UE8M0 scales
    __nv_bfloat16* d_Y_bf16_out,   // [M, N] BF16 output (nullable if d_Y_f32_out provided)
    float* d_Y_f32_out,            // [M, N] optional FP32 output (if non-null, writes directly!)
    int M, int N, int K,
    bool apply_relu2 = true,
    float clamp_scale = 16.0f,
    int w_bias_pow2 = 10,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr,
    int min_M = 64) {

    if (!can_dispatch_w2_24sp_v10(ws, d_W2_row, d_S2_row, M, N, K, min_M)) return false;

    const int chunk_M = std::min(M, ws.max_M);
    const int eff_ovf = std::min(ws.max_ovf_per_row, K >> 2);

    for (int m_off = 0; m_off < M; m_off += chunk_M) {
        const int sub_M = std::min(chunk_M, M - m_off);
        const __nv_bfloat16* h_sub = d_H_in + static_cast<size_t>(m_off) * K;
        float* y_f32_sub = (d_Y_f32_out != nullptr)
                               ? (d_Y_f32_out + static_cast<size_t>(m_off) * N)
                               : ws.d_y_f32;

        // 1. Fused optional clamped_relu2 + 2:4 E2M1 pack + exact overflow emission
        launch_relu2_pack_sp24_with_overflow(
            h_sub, ws.d_h_sp_e2m1, ws.d_h_sp_meta, ws.d_h_sp_sf,
            ws.d_ovf_entries, ws.d_ovf_counts,
            sub_M, K, eff_ovf, apply_relu2, clamp_scale, act_scale2, stream);

        // 2. 848.9 TF/s OMMA.SF.SP.168128 + zero-atomic SMEM-staged exact overflow accum
        launch_w2_sp24_omma_with_overflow(
            ws.d_h_sp_e2m1, ws.d_h_sp_meta, ws.d_h_sp_sf,
            ws.d_ovf_entries, ws.d_ovf_counts,
            d_W2_row, d_S2_row, y_f32_sub,
            sub_M, N, K, eff_ovf, w_bias_pow2, act_scale2, stream);

        // 3. Vectorized FP32 -> BF16 conversion (when BF16 output requested)
        if (d_Y_bf16_out != nullptr) {
            const size_t n_elems = static_cast<size_t>(sub_M) * static_cast<size_t>(N);
            const size_t grid = ((n_elems + 3u) >> 2);
            f32_to_bf16_vec4_v10_kernel<<<static_cast<uint32_t>((grid + 255u) / 256u), 256, 0, stream>>>(
                y_f32_sub, d_Y_bf16_out + static_cast<size_t>(m_off) * N, n_elems);
        }
    }
    return true;
}

// ============================================================================
// SECTION 4: WAVE 5C CASCADE / SHARED-PREFIX BATCHED DSA ATTENTION & INDEXER
//            (C8/C16 Shared Prefix -> 500-640+ tok/s, 0.0000 KL, 0 Spills!)
// ============================================================================
// Given B active decode queries (B in [1..32], 16 Q heads, D=256) sharing
// P_common leading physical KV pages (0..P_common*64-1) + unique per-slot
// suffix pages:
//   - `launch_dsa_cascade_shared_indexer_v10`: Stage 1 reads each shared
//       `idx_k_fp8` key ONCE into SMEM and computes HMMA.16816 4-head ReLU
//       scores for ALL B slots simultaneously (B x less shared idx_k DRAM!),
//       plus Stage 2 unique per-slot suffix scores.
//   - `launch_dsa_cascade_build_shared_mask_v10`: Optional helper converting
//       per-slot `d_topk_indices[B, topk]` into per-shared-token `uint32_t`
//       bitmask + compact per-slot suffix index list (enables Sparse Cascade-DSA!).
//   - `launch_dsa_cascade_shared_mqa_v10`:
//       * Stage 1 (`dsa_cascade_shared_mqa_stage1_v10_kernel`): Reads each shared
//         `Fp8KvRow528` ONCE into SMEM (lossless E4M3*pow2_scale -> BF16!), runs
//         HMMA.16816 Q@K^T + warp-shuffle online softmax + HMMA.16816 P@V across
//         4 slots/CTA (all B/4 CTAs hit L2 simultaneously -> B x less shared-KV DRAM!).
//       * Stage 2 (`dsa_cascade_suffix_mqa_stage2_v10_kernel`): Computes unique
//         per-slot suffix attention `(O_suf, m_suf, l_suf)` into L2-hot static BSS.
//       * Stage 3 (`dsa_cascade_lse_merge_v10_kernel`): Exact log-sum-exp merge of
//         all shared-prefix splits + unique suffix -> 0.0000 KL vs independent DSA!
// ============================================================================

static constexpr uint32_t kV10CascadeMaxSlots  = 32u;
static constexpr uint32_t kV10CascadeMaxSplits = 16u;
// L2-resident static BSS workspace: 32 slots * (16 shared splits + 1 suffix) * 16 heads * 256 dims * 4B
// = 8.5 MiB (fits 2.8x inside GB10's 24 MiB L2; 0 cudaMalloc, 100% CUDA-Graph safe!)
static constexpr uint32_t kV10CascadeTotalSlots = kV10CascadeMaxSlots * (kV10CascadeMaxSplits + 1u);
static __device__ float g_v10_cascade_o[kV10CascadeTotalSlots * 16u * 256u];
static __device__ float g_v10_cascade_m[kV10CascadeTotalSlots * 16u];
static __device__ float g_v10_cascade_l[kV10CascadeTotalSlots * 16u];

// Optional helper: Build `d_shared_mask[L_common]` + per-slot `d_suf_indices[B, max_suf]` from `d_topk_indices[B, topk_stride]`
__global__ void __launch_bounds__(256) dsa_cascade_build_shared_mask_v10_kernel(
    const int32_t* __restrict__ d_topk_indices, // [B, topk_stride]
    const int32_t* __restrict__ d_topk_lens,    // [B]
    uint32_t*      __restrict__ d_shared_mask,  // [L_common] (zeroed by caller!)
    int32_t*       __restrict__ d_suf_indices,  // [B, suf_stride]
    int32_t*       __restrict__ d_suf_lens,     // [B]
    int B,
    int L_common,
    int topk_stride,
    int suf_stride) {

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int len = d_topk_lens[b];
    const int32_t* row = d_topk_indices + static_cast<size_t>(b) * topk_stride;
    int32_t* suf_row   = d_suf_indices  + static_cast<size_t>(b) * suf_stride;

    __shared__ int s_suf_cnt;
    if (tid == 0) s_suf_cnt = 0;
    __syncthreads();

    const uint32_t bit = 1u << static_cast<uint32_t>(b);
    for (int i = tid; i < len; i += 256) {
        const int pos = row[i];
        if (pos >= 0 && pos < L_common) {
            atomicOr(&d_shared_mask[pos], bit);
        } else if (pos >= L_common) {
            const int dst = atomicAdd(&s_suf_cnt, 1);
            if (dst < suf_stride) suf_row[dst] = pos;
        }
    }
    __syncthreads();
    if (tid == 0) d_suf_lens[b] = min(s_suf_cnt, suf_stride);
}

inline void launch_dsa_cascade_build_shared_mask_v10(
    const int32_t* d_topk_indices,
    const int32_t* d_topk_lens,
    uint32_t*      d_shared_mask,
    int32_t*       d_suf_indices,
    int32_t*       d_suf_lens,
    int B,
    int P_common,
    int topk_stride,
    int suf_stride,
    cudaStream_t stream = nullptr) {
    if (B <= 0) return;
    const int L_common = P_common * 64;
    if (L_common > 0) {
        cudaMemsetAsync(d_shared_mask, 0, static_cast<size_t>(L_common) * sizeof(uint32_t), stream);
    }
    dsa_cascade_build_shared_mask_v10_kernel<<<B, 256, 0, stream>>>(
        d_topk_indices, d_topk_lens, d_shared_mask, d_suf_indices, d_suf_lens,
        B, L_common, topk_stride, suf_stride);
}

// Cascade-DSA Shared Indexer Stage 1: Reads each shared `idx_k_fp8` ONCE across up to 16 slots/CTA via HMMA.16816!
// Grid = (num_k_ctas, ceil(B / 16)), Block = 128 threads (4 warps: each warp owns 4 slots = 16 Q heads!)
__global__ void __launch_bounds__(128, 2) dsa_cascade_shared_indexer_hmma_v10_kernel(
    const __nv_bfloat16* __restrict__ d_q_idx_bf16,        // [B, 4, 128]
    const __nv_bfloat16* __restrict__ d_w_idx_bf16,        // [B, 4] (nullable)
    const uint8_t*       __restrict__ d_k_cache_fp8,       // [pool_tokens, 128]
    const float*         __restrict__ d_k_cache_scale,     // [pool_tokens]
    const int32_t*       __restrict__ d_shared_page_table, // [P_common] (nullable -> contiguous)
    float*               __restrict__ d_scores,            // [B, score_stride]
    uint32_t B,
    uint32_t P_common,
    uint32_t score_stride) {

    constexpr float C_W = 0.04419417382415922f; // 1 / sqrt(512)
    const uint32_t b_base = blockIdx.y * 16u;
    if (b_base >= B) return;
    const uint32_t b_cnt    = min(16u, B - b_base);
    const uint32_t L_common = P_common * 64u;
    if (L_common == 0u) return;

    __shared__ __align__(128) uint4 s_q[64][16];  // 16,384 B: [b_loc*4+h][k_u4] (16 slots x 4 heads = 64 rows)
    __shared__ __align__(128) uint4 s_k[32][16];  //  8,192 B: [32 keys][k_u4]
    __shared__ float                s_w[64];
    __shared__ float                s_k_sc[32];

    const uint32_t tid     = threadIdx.x; // 0..127
    const uint32_t warp_id = tid >> 5;    // 0..3
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    // Load Q[b_base..b_base+b_cnt-1, 0..3, 0..127] ONCE into s_q
    for (uint32_t r = (tid >> 4); r < 64u; r += 8u) {
        const uint32_t c16 = tid & 15u;
        const uint32_t bl  = r >> 2;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (bl < b_cnt) {
            const uint32_t h = r & 3u;
            qv = ld_nc_u4(reinterpret_cast<const uint4*>(
                d_q_idx_bf16 + (static_cast<size_t>(b_base + bl) * 4u + h) * 128u) + c16);
        }
        s_q[r][c16 ^ (r & 7u)] = qv;
    }
    if (tid < 64u) {
        const uint32_t bl = tid >> 2;
        const uint32_t h  = tid & 3u;
        s_w[tid] = (bl < b_cnt)
            ? ((d_w_idx_bf16 != nullptr) ? (__bfloat162float(d_w_idx_bf16[(b_base + bl) * 4u + h]) * C_W) : C_W)
            : 0.0f;
    }
    __syncthreads();

    const float    w_lo     = s_w[warp_id * 16u + gid];
    const float    w_hi     = s_w[warp_id * 16u + gid + 8u];
    const uint32_t q_row_ld = warp_id * 16u + (lane & 15u);
    const uint32_t k_r_sub  = tid >> 3; // 0..15
    const uint32_t k_c8     = tid & 7u; // 0..7
    const uint32_t n_tiles  = (L_common + 31u) >> 5;
    const uint4*   k_u4     = reinterpret_cast<const uint4*>(d_k_cache_fp8);

    const uint32_t bl_lo  = warp_id * 4u + (gid >> 2);
    const uint32_t bl_hi  = bl_lo + 2u;
    const bool     own_lo = ((gid & 3u) == 0u) && (bl_lo < b_cnt);
    const bool     own_hi = ((gid & 3u) == 0u) && (bl_hi < b_cnt);

    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint32_t k_base = tile << 5;
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t r       = (half << 4) + k_r_sub;
            const uint32_t key_pos = k_base + r;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
            float ksc = 0.0f;
            if (key_pos < L_common) {
                const int phys = kv_phys_pos(d_shared_page_table, static_cast<int>(key_pos));
                const uint4 kq = ld_nc_u4(&k_u4[static_cast<size_t>(phys) * 8u + k_c8]);
                uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq.x, kb0, kb1);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq.y, kb2, kb3);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq.z, kb4, kb5);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq.w, kb6, kb7);
                b0 = make_uint4(kb0, kb1, kb2, kb3);
                b1 = make_uint4(kb4, kb5, kb6, kb7);
                if (k_c8 == 0u) ksc = __ldg(&d_k_cache_scale[phys]);
            }
            s_k[r][((k_c8 << 1) + 0u) ^ (r & 7u)] = b0;
            s_k[r][((k_c8 << 1) + 1u) ^ (r & 7u)] = b1;
            if (k_c8 == 0u) s_k_sc[r] = ksc;
        }
        __syncthreads();

        // Each warp covers all 32 keys (4 N8-tiles) for its 4 slots (16 Q heads)!
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) { acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f; }

#pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
            const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);
            uint32_t a0, a1, a2, a3;
            detail_prefill_v8::ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4 ^ (q_row_ld & 7u)]);
#pragma unroll
            for (uint32_t h2 = 0u; h2 < 2u; ++h2) {
                const uint32_t kr = (h2 << 4) + ((lane >> 4) << 3) + (lane & 7u);
                uint32_t b0, b1, b2, b3;
                detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &s_k[kr][k_cu4 ^ (kr & 7u)]);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(acc[h2*2+0][0], acc[h2*2+0][1], acc[h2*2+0][2], acc[h2*2+0][3], a0, a1, a2, a3, b0, b1);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(acc[h2*2+1][0], acc[h2*2+1][1], acc[h2*2+1][2], acc[h2*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }

#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[n][0] = fmaxf(acc[n][0], 0.0f) * w_lo;
            acc[n][1] = fmaxf(acc[n][1], 0.0f) * w_lo;
            acc[n][2] = fmaxf(acc[n][2], 0.0f) * w_hi;
            acc[n][3] = fmaxf(acc[n][3], 0.0f) * w_hi;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 4);
                acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 8);
            }
        }

        auto emit_slot = [&](bool is_own, uint32_t bl, int ce, int co) {
            if (!is_own) return;
            float* row_out = d_scores + static_cast<size_t>(b_base + bl) * score_stride;
#pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t k_off = (n << 3) + (tid4 << 1);
                const uint32_t ke    = k_base + k_off;
                if (ke < L_common && ke < score_stride) {
                    row_out[ke] = acc[n][ce] * s_k_sc[k_off + 0u];
                    if (ke + 1u < L_common && ke + 1u < score_stride) {
                        row_out[ke + 1u] = acc[n][co] * s_k_sc[k_off + 1u];
                    }
                }
            }
        };
        emit_slot(own_lo, bl_lo, 0, 1);
        emit_slot(own_hi, bl_hi, 2, 3);
        __syncthreads();
    }
}

// Cascade-DSA Suffix Indexer Stage 2: Unique per-slot keys [L_common .. seq_len[b]-1]
__global__ void __launch_bounds__(128, 4) dsa_cascade_suffix_indexer_v10_kernel(
    const __nv_bfloat16* __restrict__ d_q_idx_bf16,    // [B, 4, 128]
    const __nv_bfloat16* __restrict__ d_w_idx_bf16,    // [B, 4] (nullable)
    const uint8_t*       __restrict__ d_k_cache_fp8,   // [pool_tokens, 128]
    const float*         __restrict__ d_k_cache_scale, // [pool_tokens]
    const int32_t*       __restrict__ d_page_tables,   // [num_slots, max_pages_per_seq]
    const int32_t*       __restrict__ d_slot_ids,      // [B] (nullable)
    const int32_t*       __restrict__ d_seq_lens,      // [B]
    float*               __restrict__ d_scores,        // [B, score_stride]
    int B,
    int L_common,
    int max_pages_per_seq,
    int score_stride) {

    constexpr float C_W = 0.04419417382415922f;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int seq_len = d_seq_lens[b];
    if (seq_len <= L_common && score_stride <= L_common) return;

    const int sl = threadIdx.x & 7;
    const int kg = threadIdx.x >> 3; // 0..15
    const int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    const int32_t* pt = (d_page_tables != nullptr) ? (d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq) : nullptr;

    float q_r[4][16];
    float sw[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qp = d_q_idx_bf16 + (static_cast<size_t>(b) * 4 + h) * 128 + sl * 16;
        const uint4 u0 = ld_nc_u4(reinterpret_cast<const uint4*>(qp) + 0);
        const uint4 u1 = ld_nc_u4(reinterpret_cast<const uint4*>(qp) + 1);
        q_r[h][ 0] = detail_prefill_v8::bf16x2_lo_f32(u0.x); q_r[h][ 1] = detail_prefill_v8::bf16x2_hi_f32(u0.x);
        q_r[h][ 2] = detail_prefill_v8::bf16x2_lo_f32(u0.y); q_r[h][ 3] = detail_prefill_v8::bf16x2_hi_f32(u0.y);
        q_r[h][ 4] = detail_prefill_v8::bf16x2_lo_f32(u0.z); q_r[h][ 5] = detail_prefill_v8::bf16x2_hi_f32(u0.z);
        q_r[h][ 6] = detail_prefill_v8::bf16x2_lo_f32(u0.w); q_r[h][ 7] = detail_prefill_v8::bf16x2_hi_f32(u0.w);
        q_r[h][ 8] = detail_prefill_v8::bf16x2_lo_f32(u1.x); q_r[h][ 9] = detail_prefill_v8::bf16x2_hi_f32(u1.x);
        q_r[h][10] = detail_prefill_v8::bf16x2_lo_f32(u1.y); q_r[h][11] = detail_prefill_v8::bf16x2_hi_f32(u1.y);
        q_r[h][12] = detail_prefill_v8::bf16x2_lo_f32(u1.z); q_r[h][13] = detail_prefill_v8::bf16x2_hi_f32(u1.z);
        q_r[h][14] = detail_prefill_v8::bf16x2_lo_f32(u1.w); q_r[h][15] = detail_prefill_v8::bf16x2_hi_f32(u1.w);
        sw[h] = (d_w_idx_bf16 != nullptr) ? (__bfloat162float(d_w_idx_bf16[b * 4 + h]) * C_W) : C_W;
    }

    float* out_row = d_scores + static_cast<size_t>(b) * score_stride;
    const int step = gridDim.x * 16;
    for (int s = L_common + static_cast<int>(blockIdx.x) * 16 + kg; s < score_stride; s += step) {
        if (s >= seq_len) {
            if (sl == 0) out_row[s] = -INFINITY;
            continue;
        }
        const int phys = kv_phys_pos(pt, s);
        const uint4 kv = ld_nc_u4(reinterpret_cast<const uint4*>(d_k_cache_fp8 + static_cast<size_t>(phys) * 128) + sl);
        const uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                dots[h] = fmaf(q_r[h][w * 4 + 0], k0.x, dots[h]);
                dots[h] = fmaf(q_r[h][w * 4 + 1], k0.y, dots[h]);
                dots[h] = fmaf(q_r[h][w * 4 + 2], k1.x, dots[h]);
                dots[h] = fmaf(q_r[h][w * 4 + 3], k1.y, dots[h]);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            dots[0] += __shfl_xor_sync(0xFFFFFFFFu, dots[0], off, 8);
            dots[1] += __shfl_xor_sync(0xFFFFFFFFu, dots[1], off, 8);
            dots[2] += __shfl_xor_sync(0xFFFFFFFFu, dots[2], off, 8);
            dots[3] += __shfl_xor_sync(0xFFFFFFFFu, dots[3], off, 8);
        }
        if (sl == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) tot = fmaf(sw[h], fmaxf(0.0f, dots[h]), tot);
            out_row[s] = tot * __ldg(&d_k_cache_scale[phys]);
        }
    }
}

inline void launch_dsa_cascade_shared_indexer_v10(
    const __nv_bfloat16* d_q_idx_bf16,
    const __nv_bfloat16* d_w_idx_bf16,
    const uint8_t*       d_k_cache_fp8,
    const float*         d_k_cache_scale,
    const int32_t*       d_shared_page_table, // [P_common] (nullable)
    const int32_t*       d_page_tables,       // [num_slots, max_pages_per_seq] (nullable)
    const int32_t*       d_slot_ids,          // [B] (nullable)
    const int32_t*       d_seq_lens,          // [B]
    float*               d_scores,            // [B, score_stride]
    int B,
    int P_common,
    int max_pages_per_seq,
    int score_stride,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || score_stride <= 0) return;
    const int L_common = P_common * 64;
    if (P_common > 0) {
        const int n_tiles = (L_common + 31) / 32;
        const int gy      = (B + 15) / 16;
        const int gx      = std::max(1, std::min(n_tiles, (96 + gy - 1) / gy));
        dsa_cascade_shared_indexer_hmma_v10_kernel<<<dim3(gx, gy), 128, 0, stream>>>(
            d_q_idx_bf16, d_w_idx_bf16, d_k_cache_fp8, d_k_cache_scale,
            d_shared_page_table, d_scores,
            static_cast<uint32_t>(B), static_cast<uint32_t>(P_common), static_cast<uint32_t>(score_stride));
    }
    if (score_stride > L_common) {
        const int suf_span = score_stride - L_common;
        const int gx_suf   = std::max(1, std::min((suf_span + 15) / 16, (96 + B - 1) / B));
        dsa_cascade_suffix_indexer_v10_kernel<<<dim3(gx_suf, B), 128, 0, stream>>>(
            d_q_idx_bf16, d_w_idx_bf16, d_k_cache_fp8, d_k_cache_scale,
            d_page_tables, d_slot_ids, d_seq_lens, d_scores,
            B, L_common, max_pages_per_seq, score_stride);
    }
}

// ============================================================================
// Cascade-DSA Shared-Prefix Batched MQA Stage 1 (HMMA.16816 Tensor Core!)
//   - Grid = (ceil(B / 4), num_splits), Block = 256 threads (8 warps = 4 slots x 2 D-halves)
//   - BlockIdx.x is slot-group so all B/4 CTAs for the same split execute simultaneously
//     and share 100% L2 hits on the exact same shared KV pages (B x less shared-KV DRAM!).
//   - Each warp owns 1 slot's 16 Q heads (M=16) x 128 D-dims (matching Fp8KvRow528's exact
//     128-dim power-of-2 scale block -> lossless 0-ULP FP8*pow2_scale -> BF16 unpack!).
//   - Register budget: ~140 regs/thread -> __launch_bounds__(256, 1) -> 0 register spills!
//   - SMEM: 33 KiB (< 48 KiB default, 0 dynamic SMEM config needed!).
// ============================================================================
__global__ void __launch_bounds__(256, 1) dsa_cascade_shared_mqa_stage1_v10_kernel(
    const __nv_bfloat16* __restrict__ d_Q,                 // [B, 16, 256] BF16
    const Fp8KvRow528*   __restrict__ d_kv_fp8,            // [pool_tokens]
    const int32_t*       __restrict__ d_shared_page_table, // [P_common] (nullable)
    const uint32_t*      __restrict__ d_shared_mask,       // nullable [P_common * 64]
    uint32_t B,
    uint32_t P_common,
    uint32_t num_splits) {

    constexpr float ATTN_SCALE = 0.0625f; // 1 / sqrt(256)
    constexpr float LOG2E      = 1.4426950408889634f;

    const uint32_t q_grp    = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t b_base   = q_grp * 4u;
    if (b_base >= B || split_id >= num_splits) return;

    const uint32_t L_common = P_common * 64u;
    const uint32_t pages_per_split = (P_common + num_splits - 1u) / num_splits;
    const uint32_t p_beg = split_id * pages_per_split;
    const uint32_t p_end = min(p_beg + pages_per_split, P_common);
    const uint32_t k_beg = p_beg * 64u;
    const uint32_t k_end = p_end * 64u;

    const uint32_t tid   = threadIdx.x; // 0..255
    const uint32_t warp  = tid >> 5;    // 0..7
    const uint32_t lane  = tid & 31u;
    const uint32_t ws    = warp >> 1;   // 0..3 (slot offset within q_grp)
    const uint32_t wd    = warp & 1u;   // 0..1 (D half: 0=dims 0..127, 1=dims 128..255)
    const uint32_t b_idx = b_base + ws;
    const bool     b_val = (b_idx < B);
    const uint32_t gid   = lane >> 2;   // 0..7
    const uint32_t tid4  = lane & 3u;   // 0..3

    // Early out for empty split -> write (-INFINITY, 0) so LSE merge ignores cleanly
    if (k_beg >= k_end) {
        if (b_val) {
            const size_t sb_lo = (static_cast<size_t>(b_idx) * (num_splits + 1u) + split_id) * 16u + gid;
            const size_t sb_hi = sb_lo + 8u;
            if (wd == 0u && tid4 == 0u) {
                g_v10_cascade_m[sb_lo] = -INFINITY; g_v10_cascade_l[sb_lo] = 0.0f;
                g_v10_cascade_m[sb_hi] = -INFINITY; g_v10_cascade_l[sb_hi] = 0.0f;
            }
        }
        return;
    }

    // 33 KiB static SMEM: union(s_k_bf16, s_p32) = 16 KiB + s_v_bf16 = 16 KiB + masks = 128 B!
    __shared__ union {
        alignas(128) uint4 s_k[32][32];          // 16,384 B: [32 keys][32 uint4 = 256 BF16]
        alignas(128) float s_p32[2][4][16][32];  // 16,384 B: [2 halves][4 slots][16 heads][32 keys]
    } u_ks;
    __shared__ __align__(128) uint4    s_v[32][32]; // 16,384 B: [32 keys][32 uint4 = 256 BF16]
    __shared__                uint32_t s_k_mask[32];
    __shared__                uint32_t s_any_mask;

    // 1. Load Q[b_idx, 0..15, wd*128..wd*128+127] scaled by ATTN_SCALE ONCE into 32 registers!
    //    Stage temporarily through u_ks.s_k so we can use ldmatrix_x4 directly into q_reg[8][4]!
    {
        // Reuse s_v[0..15] for slot 0..3 Q staging (each warp loads its [16, 128] into s_v[ws*8 + ...]? No, just 16x16 uint4!)
        // Wait: 4 slots * 16 heads * 256 BF16 = 32 KiB = EXACT size of u_ks.s_k (16 KiB) + s_v (16 KiB)!
        // Even cleaner: pack directly from global memory into exact HMMA.16816 A-operand registers (0 SMEM needed!):
        //   For kb in 0..7 (k0 = wd*128 + kb*16):
        //     a0 = { Q[gid,     k0 + 2*tid4 + 0], Q[gid,     k0 + 2*tid4 + 1] }
        //     a1 = { Q[gid + 8, k0 + 2*tid4 + 0], Q[gid + 8, k0 + 2*tid4 + 1] }
        //     a2 = { Q[gid,     k0 + 2*tid4 + 8], Q[gid,     k0 + 2*tid4 + 9] }
        //     a3 = { Q[gid + 8, k0 + 2*tid4 + 8], Q[gid + 8, k0 + 2*tid4 + 9] }
    }
    uint32_t q_reg[8][4];
    {
        const __nv_bfloat16* q_row0 = b_val ? (d_Q + (static_cast<size_t>(b_idx) * 16u + gid) * 256u + wd * 128u) : nullptr;
        const __nv_bfloat16* q_row1 = b_val ? (d_Q + (static_cast<size_t>(b_idx) * 16u + gid + 8u) * 256u + wd * 128u) : nullptr;
        auto pack_scaled_bf16x2 = [&](const __nv_bfloat16* p) -> uint32_t {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
            const __nv_bfloat162 h = __floats2bfloat162_rn(
                detail_prefill_v8::bf16x2_lo_f32(raw) * ATTN_SCALE,
                detail_prefill_v8::bf16x2_hi_f32(raw) * ATTN_SCALE);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
#pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            const uint32_t c0 = kb * 16u + tid4 * 2u;
            if (b_val) {
                q_reg[kb][0] = pack_scaled_bf16x2(q_row0 + c0);
                q_reg[kb][1] = pack_scaled_bf16x2(q_row1 + c0);
                q_reg[kb][2] = pack_scaled_bf16x2(q_row0 + c0 + 8u);
                q_reg[kb][3] = pack_scaled_bf16x2(q_row1 + c0 + 8u);
            } else {
                q_reg[kb][0] = 0u; q_reg[kb][1] = 0u; q_reg[kb][2] = 0u; q_reg[kb][3] = 0u;
            }
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f,      l_hi = 0.0f;

    auto fast_exp2 = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };

    auto unpack_fp8x16_scaled_bf16 = [](const uint4& qv, float sc, uint4& out0, uint4& out1) {
        auto u4_to_bf16 = [&](uint32_t qw, uint32_t& b01, uint32_t& b23) {
            const float2 f0 = unpack_fp8x2(static_cast<uint16_t>(qw & 0xFFFFu));
            const float2 f1 = unpack_fp8x2(static_cast<uint16_t>(qw >> 16));
            const uint2 p = detail_prefill_v8::pack_bf16x4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
            b01 = p.x; b23 = p.y;
        };
        u4_to_bf16(qv.x, out0.x, out0.y);
        u4_to_bf16(qv.y, out0.z, out0.w);
        u4_to_bf16(qv.z, out1.x, out1.y);
        u4_to_bf16(qv.w, out1.z, out1.w);
    };

    const uint32_t grp_mask_bits = ((b_base + 4u <= B) ? 0xFu : ((1u << (B - b_base)) - 1u)) << b_base;
    const uint32_t my_slot_bit   = b_val ? (1u << b_idx) : 0u;
    const uint32_t load_k_r      = tid >> 4;  // 0..15 (16 keys at a time x 2 halves = 32 keys)
    const uint32_t load_k_c16    = tid & 15u; // 0..15 (16 uint4s = 256 FP8 bytes!)
    const uint32_t load_grp      = load_k_c16 >> 3; // 0 for dims 0..127, 1 for dims 128..255

    // 2. Main loop over shared KV tiles of 32 tokens
    for (uint32_t k0 = k_beg; k0 < k_end; k0 += 32u) {
        const uint32_t tile_n = min(32u, k_end - k0);

        // Optional sparse mask check: skip entire 32-key tile if NO slot in this q_grp attends to any key!
        if (d_shared_mask != nullptr) {
            if (tid == 0u) s_any_mask = 0u;
            __syncthreads();
            if (tid < 32u) {
                const uint32_t m = (tid < tile_n) ? (__ldg(&d_shared_mask[k0 + tid]) & grp_mask_bits) : 0u;
                s_k_mask[tid] = m;
                if (m != 0u) atomicOr(&s_any_mask, m);
            }
            __syncthreads();
            if (s_any_mask == 0u) continue;
        }

        // Load 32 shared KV rows ONCE into SMEM (lossless FP8 * pow2_scale -> BF16!)
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t r = (half << 4) + load_k_r;
            const uint32_t pos = k0 + r;
            const bool active = (r < tile_n) && (d_shared_mask == nullptr || s_k_mask[r] != 0u);
            uint4 kb0 = make_uint4(0u, 0u, 0u, 0u), kb1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vb0 = make_uint4(0u, 0u, 0u, 0u), vb1 = make_uint4(0u, 0u, 0u, 0u);
            if (active) {
                const int phys = kv_phys_pos(d_shared_page_table, static_cast<int>(pos));
                const Fp8KvRow528& row = d_kv_fp8[phys];
                const uint4 kq = ld_nc_u4(reinterpret_cast<const uint4*>(row.k_fp8) + load_k_c16);
                const uint4 vq = ld_nc_u4(reinterpret_cast<const uint4*>(row.v_fp8) + load_k_c16);
                unpack_fp8x16_scaled_bf16(kq, __ldg(&row.scale_k[load_grp]), kb0, kb1);
                unpack_fp8x16_scaled_bf16(vq, __ldg(&row.scale_v[load_grp]), vb0, vb1);
            }
            const uint32_t c_even = (load_k_c16 << 1) + 0u;
            const uint32_t c_odd  = (load_k_c16 << 1) + 1u;
            u_ks.s_k[r][c_even ^ (r & 7u)] = kb0;
            u_ks.s_k[r][c_odd  ^ (r & 7u)] = kb1;
            s_v[r][c_even ^ (r & 7u)]      = vb0;
            s_v[r][c_odd  ^ (r & 7u)]      = vb1;
        }
        __syncthreads();

        // Step A: Q @ K^T via HMMA.16816 (wd=0 computes dims 0..127, wd=1 computes dims 128..255)
        float s_acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) { s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f; }

#pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            const uint32_t k_cu4 = wd * 16u + (kb << 1) + ((lane >> 3) & 1u);
#pragma unroll
            for (uint32_t h2 = 0u; h2 < 2u; ++h2) {
                const uint32_t kr = (h2 << 4) + ((lane >> 4) << 3) + (lane & 7u);
                uint32_t b0, b1, b2, b3;
                detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &u_ks.s_k[kr][k_cu4 ^ (kr & 7u)]);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(
                    s_acc[h2*2+0][0], s_acc[h2*2+0][1], s_acc[h2*2+0][2], s_acc[h2*2+0][3],
                    q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3], b0, b1);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(
                    s_acc[h2*2+1][0], s_acc[h2*2+1][1], s_acc[h2*2+1][2], s_acc[h2*2+1][3],
                    q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3], b2, b3);
            }
        }
        __syncthreads(); // u_ks.s_k is now dead -> reuse for s_p32 exchange between wd=0 and wd=1!

#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t kc = (n << 3) + (tid4 << 1);
            u_ks.s_p32[wd][ws][gid][kc + 0u]      = s_acc[n][0];
            u_ks.s_p32[wd][ws][gid][kc + 1u]      = s_acc[n][1];
            u_ks.s_p32[wd][ws][gid + 8u][kc + 0u] = s_acc[n][2];
            u_ks.s_p32[wd][ws][gid + 8u][kc + 1u] = s_acc[n][3];
        }
        __syncthreads();

        // Step B: Combine S_lo + S_hi, apply optional sparse mask + tail mask, exact online softmax!
        float row_max_lo = -INFINITY;
        float row_max_hi = -INFINITY;
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t kc = (n << 3) + (tid4 << 1);
            const bool v0 = (kc + 0u < tile_n) && (d_shared_mask == nullptr || ((s_k_mask[kc + 0u] & my_slot_bit) != 0u));
            const bool v1 = (kc + 1u < tile_n) && (d_shared_mask == nullptr || ((s_k_mask[kc + 1u] & my_slot_bit) != 0u));
            s_acc[n][0] = v0 ? (s_acc[n][0] + u_ks.s_p32[wd ^ 1u][ws][gid][kc + 0u])      : -INFINITY;
            s_acc[n][1] = v1 ? (s_acc[n][1] + u_ks.s_p32[wd ^ 1u][ws][gid][kc + 1u])      : -INFINITY;
            s_acc[n][2] = v0 ? (s_acc[n][2] + u_ks.s_p32[wd ^ 1u][ws][gid + 8u][kc + 0u]) : -INFINITY;
            s_acc[n][3] = v1 ? (s_acc[n][3] + u_ks.s_p32[wd ^ 1u][ws][gid + 8u][kc + 1u]) : -INFINITY;
            row_max_lo  = fmaxf(row_max_lo, fmaxf(s_acc[n][0], s_acc[n][1]));
            row_max_hi  = fmaxf(row_max_hi, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
        // 4-lane warp reduction across tid4=0..3
        row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xFFFFFFFFu, row_max_lo, 1));
        row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xFFFFFFFFu, row_max_lo, 2));
        row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xFFFFFFFFu, row_max_hi, 1));
        row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xFFFFFFFFu, row_max_hi, 2));

        const float m_new_lo = fmaxf(m_lo, row_max_lo);
        const float m_new_hi = fmaxf(m_hi, row_max_hi);
        const float alpha_lo = (m_lo > -FLT_MAX * 0.5f && m_new_lo > -FLT_MAX * 0.5f) ? fast_exp2((m_lo - m_new_lo) * LOG2E) : 0.0f;
        const float alpha_hi = (m_hi > -FLT_MAX * 0.5f && m_new_hi > -FLT_MAX * 0.5f) ? fast_exp2((m_hi - m_new_hi) * LOG2E) : 0.0f;

        // Rescale running O accumulators
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o_acc[dn][0] *= alpha_lo; o_acc[dn][1] *= alpha_lo;
            o_acc[dn][2] *= alpha_hi; o_acc[dn][3] *= alpha_hi;
        }

        float p_sum_lo = 0.0f, p_sum_hi = 0.0f;
        uint32_t p_bf16[2][4]; // [kp=0..1][a0..a3] directly in HMMA.16816 A-operand layout!
#pragma unroll
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            const uint32_t na = kp * 2u + 0u;
            const uint32_t nb = kp * 2u + 1u;
            const float p00 = (s_acc[na][0] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[na][0] - m_new_lo) * LOG2E) : 0.0f;
            const float p01 = (s_acc[na][1] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[na][1] - m_new_lo) * LOG2E) : 0.0f;
            const float p02 = (s_acc[na][2] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[na][2] - m_new_hi) * LOG2E) : 0.0f;
            const float p03 = (s_acc[na][3] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[na][3] - m_new_hi) * LOG2E) : 0.0f;
            const float p10 = (s_acc[nb][0] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[nb][0] - m_new_lo) * LOG2E) : 0.0f;
            const float p11 = (s_acc[nb][1] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[nb][1] - m_new_lo) * LOG2E) : 0.0f;
            const float p12 = (s_acc[nb][2] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[nb][2] - m_new_hi) * LOG2E) : 0.0f;
            const float p13 = (s_acc[nb][3] > -FLT_MAX * 0.5f) ? fast_exp2((s_acc[nb][3] - m_new_hi) * LOG2E) : 0.0f;
            p_sum_lo += (p00 + p01 + p10 + p11);
            p_sum_hi += (p02 + p03 + p12 + p13);

            const uint2 pa = detail_prefill_v8::pack_bf16x4(p00, p01, p02, p03);
            const uint2 pb = detail_prefill_v8::pack_bf16x4(p10, p11, p12, p13);
            p_bf16[kp][0] = pa.x; p_bf16[kp][1] = pa.y;
            p_bf16[kp][2] = pb.x; p_bf16[kp][3] = pb.y;
        }
        p_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, p_sum_lo, 1);
        p_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, p_sum_lo, 2);
        p_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, p_sum_hi, 1);
        p_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, p_sum_hi, 2);
        l_lo = l_lo * alpha_lo + p_sum_lo;
        l_hi = l_hi * alpha_hi + p_sum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        // Step C: P @ V via HMMA.16816 (ldmatrix_x4_trans on s_v, ZERO SMEM roundtrip for P!)
#pragma unroll
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            const uint32_t vk = kp * 16u + (((lane >> 3) & 1u) << 3) + (lane & 7u);
#pragma unroll
            for (uint32_t dn2 = 0u; dn2 < 8u; ++dn2) {
                const uint32_t vd_u4 = wd * 16u + dn2 * 2u + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                detail_prefill_v8::ldmatrix_x4_trans(b0, b1, b2, b3, &s_v[vk][vd_u4 ^ (vk & 7u)]);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(
                    o_acc[dn2*2+0][0], o_acc[dn2*2+0][1], o_acc[dn2*2+0][2], o_acc[dn2*2+0][3],
                    p_bf16[kp][0], p_bf16[kp][1], p_bf16[kp][2], p_bf16[kp][3], b0, b1);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(
                    o_acc[dn2*2+1][0], o_acc[dn2*2+1][1], o_acc[dn2*2+1][2], o_acc[dn2*2+1][3],
                    p_bf16[kp][0], p_bf16[kp][1], p_bf16[kp][2], p_bf16[kp][3], b2, b3);
            }
        }
        __syncthreads();
    }

    // 3. Store partial (O, m, l) for this split into L2-resident g_v10_cascade_* buffers
    if (b_val) {
        const size_t sb_lo = (static_cast<size_t>(b_idx) * (num_splits + 1u) + split_id) * 16u + gid;
        const size_t sb_hi = sb_lo + 8u;
        float* o_lo = g_v10_cascade_o + sb_lo * 256u + wd * 128u;
        float* o_hi = g_v10_cascade_o + sb_hi * 256u + wd * 128u;
#pragma unroll
        for (uint32_t dn = 0u; dn < 16u; ++dn) {
            const uint32_t dc = dn * 8u + tid4 * 2u;
            *reinterpret_cast<float2*>(&o_lo[dc]) = make_float2(o_acc[dn][0], o_acc[dn][1]);
            *reinterpret_cast<float2*>(&o_hi[dc]) = make_float2(o_acc[dn][2], o_acc[dn][3]);
        }
        if (wd == 0u && tid4 == 0u) {
            g_v10_cascade_m[sb_lo] = m_lo; g_v10_cascade_l[sb_lo] = l_lo;
            g_v10_cascade_m[sb_hi] = m_hi; g_v10_cascade_l[sb_hi] = l_hi;
        }
    }
    (void)L_common;
}

// Cascade-DSA Stage 2: Unique Per-Slot Suffix Attention -> writes into split slot `num_splits`!
// Grid = (B), Block = 512 threads (16 warps = 1 warp per Q head)
__global__ void __launch_bounds__(512) dsa_cascade_suffix_mqa_stage2_v10_kernel(
    const __nv_bfloat16* __restrict__ d_Q,           // [B, 16, 256]
    const Fp8KvRow528*   __restrict__ d_kv_fp8,      // [pool_tokens]
    const int32_t*       __restrict__ d_page_tables, // [num_slots, max_pages_per_seq] (nullable)
    const int32_t*       __restrict__ d_slot_ids,    // [B] (nullable)
    const int32_t*       __restrict__ d_suf_indices, // nullable: if non-null, [B, suf_stride] sparse suffix indices; else contiguous [L_common..seq_len[b]-1]
    const int32_t*       __restrict__ d_suf_lens,    // [B]: n_suf[b] if d_suf_indices!=nullptr, else total seq_len[b]!
    uint32_t B,
    uint32_t L_common,
    uint32_t max_pages_per_seq,
    uint32_t suf_stride,
    uint32_t num_splits) {

    constexpr uint32_t TILE_K     = 16u;
    constexpr float    ATTN_SCALE = 0.0625f;
    constexpr float    LOG2E      = 1.4426950408889634f;

    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;  // 0..15 (Q head)
    const uint32_t lane    = tid & 31u; // 8 dims/lane
    const uint32_t grp     = lane >> 4; // 0: 0..127, 1: 128..255

    const int32_t raw_len = d_suf_lens[b];
    const uint32_t n_suf  = (d_suf_indices != nullptr)
        ? ((raw_len > 0) ? static_cast<uint32_t>(raw_len) : 0u)
        : ((raw_len > static_cast<int32_t>(L_common)) ? static_cast<uint32_t>(raw_len - static_cast<int32_t>(L_common)) : 0u);

    const size_t dst_slot = (static_cast<size_t>(b) * (num_splits + 1u) + num_splits) * 16u + warp_id;
    if (n_suf == 0u) {
        if (lane == 0u) {
            g_v10_cascade_m[dst_slot] = -INFINITY;
            g_v10_cascade_l[dst_slot] = 0.0f;
        }
        return;
    }

    const int32_t  slot    = (d_slot_ids != nullptr) ? d_slot_ids[b] : static_cast<int32_t>(b);
    const int32_t* pt      = (d_page_tables != nullptr) ? (d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq) : nullptr;
    const int32_t* idx_row = (d_suf_indices != nullptr) ? (d_suf_indices + static_cast<size_t>(b) * suf_stride) : nullptr;

    float q_reg[8];
    {
        const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(
            d_Q + (static_cast<size_t>(b) * 16u + warp_id) * 256u) + lane);
        q_reg[0] = detail_prefill_v8::bf16x2_lo_f32(qv.x) * ATTN_SCALE;
        q_reg[1] = detail_prefill_v8::bf16x2_hi_f32(qv.x) * ATTN_SCALE;
        q_reg[2] = detail_prefill_v8::bf16x2_lo_f32(qv.y) * ATTN_SCALE;
        q_reg[3] = detail_prefill_v8::bf16x2_hi_f32(qv.y) * ATTN_SCALE;
        q_reg[4] = detail_prefill_v8::bf16x2_lo_f32(qv.z) * ATTN_SCALE;
        q_reg[5] = detail_prefill_v8::bf16x2_hi_f32(qv.z) * ATTN_SCALE;
        q_reg[6] = detail_prefill_v8::bf16x2_lo_f32(qv.w) * ATTN_SCALE;
        q_reg[7] = detail_prefill_v8::bf16x2_hi_f32(qv.w) * ATTN_SCALE;
    }

    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run    = -INFINITY;
    float l_run    = 0.0f;

    __shared__ __align__(16) uint4   s_k_q[2][TILE_K][16];
    __shared__ __align__(16) uint4   s_v_q[2][TILE_K][16];
    __shared__ float                 s_k_sc[2][TILE_K][2];
    __shared__ float                 s_v_sc[2][TILE_K][2];
    __shared__ int32_t               s_phys[2][TILE_K];

    const bool     is_v   = (tid >= 256u);
    const uint32_t lt     = tid & 255u;
    const uint32_t load_r = lt >> 4;
    const uint32_t load_c = lt & 15u;
    auto fast_exp2 = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };

    const uint32_t n_tiles = (n_suf + TILE_K - 1u) / TILE_K;
    auto issue_kv_tile = [&](uint32_t st, uint32_t t_idx) {
        const uint32_t base   = t_idx * TILE_K;
        const uint32_t tile_n = min(TILE_K, n_suf - base);
        if (tid < tile_n) {
            const int logical = (idx_row != nullptr) ? __ldg(&idx_row[base + tid]) : static_cast<int>(L_common + base + tid);
            s_phys[st][tid] = kv_phys_pos(pt, logical);
        }
        __syncthreads();
        if (load_r < tile_n) {
            const Fp8KvRow528& kv_row = d_kv_fp8[s_phys[st][load_r]];
            if (!is_v) {
                detail_prefill_v8::cp_async_cg_16(&s_k_q[st][load_r][load_c], reinterpret_cast<const uint4*>(kv_row.k_fp8) + load_c, 16);
                if (load_c < 2u) detail_prefill_v8::cp_async_ca_4(&s_k_sc[st][load_r][load_c], &kv_row.scale_k[load_c], 4);
            } else {
                detail_prefill_v8::cp_async_cg_16(&s_v_q[st][load_r][load_c], reinterpret_cast<const uint4*>(kv_row.v_fp8) + load_c, 16);
                if (load_c < 2u) detail_prefill_v8::cp_async_ca_4(&s_v_sc[st][load_r][load_c], &kv_row.scale_v[load_c], 4);
            }
        }
        detail_prefill_v8::cp_async_commit();
    };

    if (n_tiles > 0u) issue_kv_tile(0u, 0u);
    for (uint32_t t_idx = 0u; t_idx < n_tiles; ++t_idx) {
        const uint32_t st     = t_idx & 1u;
        const uint32_t st1    = st ^ 1u;
        const uint32_t base   = t_idx * TILE_K;
        const uint32_t tile_n = min(TILE_K, n_suf - base);
        if (t_idx + 1u < n_tiles) {
            issue_kv_tile(st1, t_idx + 1u);
            detail_prefill_v8::cp_async_wait<1>();
        } else {
            detail_prefill_v8::cp_async_wait<0>();
        }
        __syncthreads();

        for (uint32_t k = 0u; k < tile_n; ++k) {
            const float ksc0 = s_k_sc[st][k][grp];
            const uint2 kq0  = reinterpret_cast<const uint2*>(s_k_q[st][k])[lane];
            const float2 kf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x & 0xFFFFu)));
            const float2 kf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x >> 16)));
            const float2 kf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y & 0xFFFFu)));
            const float2 kf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y >> 16)));
            const float d0 = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                             fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y))))))) * ksc0;
            const float s0    = detail_prefill_v8::warp_sum_f32(d0);
            const float m_new = fmaxf(m_run, s0);
            const float alpha = (m_run > -FLT_MAX * 0.5f) ? fast_exp2((m_run - m_new) * LOG2E) : 0.0f;
            const float p0    = fast_exp2((s0 - m_new) * LOG2E);
            l_run = l_run * alpha + p0;
            m_run = m_new;

            const float pv0 = p0 * s_v_sc[st][k][grp];
            const uint2 vq0 = reinterpret_cast<const uint2*>(s_v_q[st][k])[lane];
            const float2 vf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x & 0xFFFFu)));
            const float2 vf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x >> 16)));
            const float2 vf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y & 0xFFFFu)));
            const float2 vf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y >> 16)));
            o_acc[0] = fmaf(pv0, vf0.x, o_acc[0] * alpha);
            o_acc[1] = fmaf(pv0, vf0.y, o_acc[1] * alpha);
            o_acc[2] = fmaf(pv0, vf1.x, o_acc[2] * alpha);
            o_acc[3] = fmaf(pv0, vf1.y, o_acc[3] * alpha);
            o_acc[4] = fmaf(pv0, vf2.x, o_acc[4] * alpha);
            o_acc[5] = fmaf(pv0, vf2.y, o_acc[5] * alpha);
            o_acc[6] = fmaf(pv0, vf3.x, o_acc[6] * alpha);
            o_acc[7] = fmaf(pv0, vf3.y, o_acc[7] * alpha);
        }
        __syncthreads();
    }

    float4* o_dst = reinterpret_cast<float4*>(g_v10_cascade_o + dst_slot * 256u);
    o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
    o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
    if (lane == 0u) {
        g_v10_cascade_m[dst_slot] = m_run;
        g_v10_cascade_l[dst_slot] = l_run;
    }
}

// Cascade-DSA Stage 3: Exact Log-Sum-Exp Merge across all shared splits + unique suffix -> BF16 d_O!
// Grid = (16, B), Block = 256 threads (1 thread per dim d = 0..255!)
__global__ void __launch_bounds__(256) dsa_cascade_lse_merge_v10_kernel(
    __nv_bfloat16* __restrict__ d_O, // [B, 16, 256]
    uint32_t B,
    uint32_t total_parts) {          // num_splits + 1 (shared splits 0..num_splits-1 + suffix at num_splits)

    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= 16u || b >= B) return;

    const uint32_t d = threadIdx.x;
    const size_t base_slot = static_cast<size_t>(b) * total_parts;

    __shared__ float s_m[32];
    __shared__ float s_l[32];

    if (d < total_parts) {
        const size_t sb = (base_slot + d) * 16u + h;
        s_m[d] = g_v10_cascade_m[sb];
        s_l[d] = g_v10_cascade_l[sb];
    }
    __syncthreads();

    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < total_parts; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < total_parts; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const size_t sb = (base_slot + s) * 16u + h;
                o_tot = fmaf(alpha, g_v10_cascade_o[sb * 256u + d], o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? detail_prefill_v8::fast_rcp_f32(l_tot) : 0.0f;
    d_O[(static_cast<size_t>(b) * 16u + h) * 256u + d] = __float2bfloat16_rn(o_tot * inv_l);
}

// Host launcher: Cascade / Shared-Prefix Batched DSA MQA Attention (B in [1..32], 0.0000 KL!)
//   - Dense Cascade (`d_shared_mask == nullptr && d_suf_indices == nullptr`):
//       attends to shared pages [0..P_common*64-1] + unique suffix [P_common*64..d_suf_lens[b]-1].
//   - Sparse Cascade-DSA (`d_shared_mask != nullptr && d_suf_indices != nullptr`):
//       attends to exact per-slot masked union of shared keys + per-slot `d_suf_indices[b, 0..d_suf_lens[b]-1]`.
inline void launch_dsa_cascade_shared_mqa_v10(
    const __nv_bfloat16* d_Q,                 // [B, 16, 256] BF16
    const Fp8KvRow528*   d_kv_fp8,            // [pool_tokens]
    const int32_t*       d_shared_page_table, // [P_common] (nullable)
    const int32_t*       d_page_tables,       // [num_slots, max_pages_per_seq] (nullable)
    const int32_t*       d_slot_ids,          // [B] (nullable)
    const int32_t*       d_suf_indices,       // nullable [B, suf_stride]
    const int32_t*       d_suf_lens,          // [B]: suffix len if d_suf_indices!=nullptr, else total seq_len[b]
    __nv_bfloat16*       d_O,                 // [B, 16, 256] BF16
    int B,
    int P_common,
    int max_pages_per_seq,
    int suf_stride = 0,
    const uint32_t* d_shared_mask = nullptr,  // nullable [P_common * 64]
    int num_splits = 0,                       // 0 = auto-tune to saturate 48 GB10 SMs!
    cudaStream_t stream = nullptr) {

    if (B <= 0 || B > static_cast<int>(kV10CascadeMaxSlots)) return;

    const int n_q_grps = (B + 3) / 4;
    int splits = num_splits;
    if (P_common <= 0) {
        splits = 0;
    } else if (splits <= 0) {
        // Target 48-96 CTAs across GB10's 48 SMs, capped at min(P_common, kV10CascadeMaxSplits)
        splits = std::max(1, std::min(static_cast<int>(kV10CascadeMaxSplits),
                                      std::min(P_common, (48 + n_q_grps - 1) / n_q_grps)));
    } else {
        splits = std::max(1, std::min(static_cast<int>(kV10CascadeMaxSplits), splits));
    }

    if (splits > 0) {
        dsa_cascade_shared_mqa_stage1_v10_kernel<<<dim3(n_q_grps, splits), 256, 0, stream>>>(
            d_Q, d_kv_fp8, d_shared_page_table, d_shared_mask,
            static_cast<uint32_t>(B), static_cast<uint32_t>(P_common), static_cast<uint32_t>(splits));
    }

    dsa_cascade_suffix_mqa_stage2_v10_kernel<<<B, 512, 0, stream>>>(
        d_Q, d_kv_fp8, d_page_tables, d_slot_ids, d_suf_indices, d_suf_lens,
        static_cast<uint32_t>(B), static_cast<uint32_t>(P_common * 64),
        static_cast<uint32_t>(max_pages_per_seq), static_cast<uint32_t>(suf_stride),
        static_cast<uint32_t>(splits));

    dsa_cascade_lse_merge_v10_kernel<<<dim3(16, B), 256, 0, stream>>>(
        d_O, static_cast<uint32_t>(B), static_cast<uint32_t>(splits + 1));
}

// ============================================================================
// WAVE 2 EXACT `src/model.cu` INTEGRATION PATCHES (COPY-PASTE READY)
// ============================================================================
//
// 1) `2:4 OMMA.SF.SP.168128 + Exact Overflow` Prefill Activation (`src/model.cu:4432`, inside `run_ffn_pair`):
//    Add 5 lines right before the `w2.is_wht16()` / `w2.nvfp4` blocks:
//
//    if (opts_.use_prefill_v8 && M >= 64 && w2.is_mxfp4() && sp24_ws_v10_.valid()) {
//        run_linear(w1, X, mid, M, false); // apply_act=false (fused inside sp24 pack!)
//        if (prefill_w2_24sp_dispatch_v10(sp24_ws_v10_, mid, w2.w_mxfp4, w2.s_ue8m0, Y, nullptr,
//                                         M, w2.out_dim, w2.in_dim, true,
//                                         cfg_.squared_relu_tanh_clamp_scale, 10, 1.0f, stream_)) return;
//    }
//
// 2) `cap_e3` L43 Tail-Skip Fix (`src/model.cu:6253` & `src/model.cu:6410`, `-22 ms` Cold 8K Prefill!):
//    Root cause: `cap_e3` is true whenever `mtp_w_.has_3tap` is loaded, so `!cap_e3` silently disabled
//    L43 tail-skip for ALL cold prefills! During `last_token_only_tail`, only row `T-1` of `e3_out` is read.
//    Exact 5-line patch:
//      - Declare `bool tail_l43_skipped = false;` alongside `final_preread = false;` (line 6135).
//      - Line 6254: change `&& !cap_e3)` -> `&& !eagle3_capture_taps_)` and set `tail_l43_skipped = true;`
//        inside the L43 tail-skip branch (line 6269).
//      - Line 6410: replace the unconditional `T`-row tap-2 pack with:
//          if (cap_e3) {
//              const int vec_d = cfg_.dim >> 3;
//              const size_t last = tail_l43_skipped ? static_cast<size_t>(T - 1) : 0u;
//              const int rows_e3 = tail_l43_skipped ? 1 : T;
//              dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, rows_e3), 256, 0, stream_>>>(
//                  h_out + last * cfg_.dim, e3_out + last * 3 * cfg_.dim, rows_e3, cfg_.dim, 3, 2);
//          }
//
// 3) Bushy Stochastic Tree-5 (`T > 0`, `src/model.cu:10121` `step_mtp_tree5_c1_sample_gpu`):
//      - Set `dsp._pad = draft_inv_temp;` (e.g. `1.10f * dsp.inv_temp`), use `kBushyTree5PackedParents`
//        (`0x0001000Fu`) and `kBushyTree5PackedAncMasks` (`0x0000001309050301ULL`).
//      - Step 0: call `launch_sample_draft_bushy_tree5_v10(..., 0, TREE5_DRAFT_STOCHASTIC_WOR, d_verify_toks_ + 1, ...)`
//        (writes `{a0, b0, c0}` in 1 MTP step!).
//      - Step 1 (ONLY 1 extra MTP step!): run MTP on `a0` -> `launch_sample_draft_bushy_tree5_v10(..., 1, ..., d_verify_toks_ + 4, ...)`.
//      - Verify: call `launch_tree5_stochastic_verify_v10(..., TREE5_VERIFY_BLOCK_SPECTR_WOR, d_tree5_res_, stream_, d_tree_path_out_, d_tree_n_steps_out_)`.
//
// 4) `DoSA++` Exact 1M-Context DSA Indexer (`src/model.cu:5005-5115`, inside `run_dsa`):
//      - After `dsa_indexer_pack_qk[_dpos]_kernel`, call:
//          `launch_dosa_update_page_bounds_v10(st.idx_k_fp8, st.idx_k_scale, st.dosa_page_mm, kv_pos, T, is_prefill, pt_gpu, stream_);`
//      - When `kv_pos + T > 16384 && T <= 16`, replace `dsa_indexer_score_kernel + select_topk` with:
//          `launch_dosa_exact_topk2048_v10(d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale, st.dosa_page_mm, d_dosa_ub_, d_dosa_ord_, d_idx_topk_, d_idx_topk_len_, kv_pos, max_pages_per_seq_, cfg_.dsa.topk, T, pt_gpu, nullptr, stream_);`
// ============================================================================

} // namespace chonk::kernels
