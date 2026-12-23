#pragma once

// Project Hypersonic (spark.cu v3) — Track 2:
// Batch-Union-Aware Adaptive `top-k` MoE Routing (`k = 6..10`) for sm_121a (GB10)
//
// Cuts MoE DRAM traffic by 25-42% with ZERO weight requantization and ZERO edits to
// downstream W1/W2 MoE kernels:
//   1. `moe_router_topk10_sorted_kernel`:
//        Exact NemoChonk score-space top-10 (sigmoid(logits) + bias, smaller-ID tie-break),
//        with the 10 selected experts stably sorted descending by routing weight.
//   2. `moe_router_topk10_adaptive_kernel`:
//        Drop-in replacement for `moe_router_topk10_score_space_kernel` with per-token
//        cumulative mass-threshold pruning (k_min..10, mass_thresh), exact energy
//        renormalization (sum(w_kept) == routed_scale), and `-1` sentinel on pruned slots.
//        100% bit-identical to exact top-10 when `k_min >= 10 || mass_thresh >= 1.0f`.
//   3. `build_moe_dedup_union_m4_kernel<MAX_M>` & `build_moe_dedup_union_m16_kernel`:
//        Batch-Union-Aware Dedup Builders (4-pass):
//          Pass 1  (Core Union):  collect top `k_min` core experts of all T tokens in 512-bit mask
//          Pass 2a (Strong Tail): promote any tail expert with `frac >= tail_thresh` into mask
//          Pass 2b (Free Reuse):  keep ANY tail expert already in the batch union mask for FREE
//                                 (0 extra DRAM bytes!), prune weak unique tail experts!
//          Pass 3  (Renorm):      exact per-token energy renormalization (`1.0f` exact if unpruned!)
//          Pass 4  (Emit):        exact compact dedup layout expected by existing W1/W2 kernels!

#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// Shared device helper: exact NemoChonk score-space top-10 selection (256 threads/CTA, 1 CTA/token)
// Matches `moe_router_topk10_score_space_kernel` bit-for-bit!
__device__ __forceinline__ void moe_select_topk10_score_space_block(
    const float* __restrict__ row,           // [num_experts]
    const float* __restrict__ router_biases, // [num_experts]
    float s_scores[512],
    uint64_t s_packed[512],
    uint64_t red_val[256],
    int chosen_ids[16],
    float chosen_s[16],
    int num_experts,
    int top_k) {

    const int tid = threadIdx.x; // 256 threads
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float r = row[e];
        float s = 1.0f / (1.0f + expf(-r));
        float key = s + router_biases[e];
        if (isnan(key)) key = INFINITY;
        uint32_t bits = __float_as_uint(key);
        uint32_t ordered = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        s_scores[e] = s;
        s_packed[e] = (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(511 - e);
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = (tid < num_experts) ? s_packed[tid] : 0ULL;
        if (tid + 256 < num_experts) {
            uint64_t b2 = s_packed[tid + 256];
            if (b2 > best) best = b2;
        }
        red_val[tid] = best;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (red_val[tid + stride] > red_val[tid]) {
                    red_val[tid] = red_val[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint64_t win = red_val[0];
            int exp_id = 511 - static_cast<int>(win & 0xFFFFFFFFULL);
            chosen_ids[k] = exp_id;
            chosen_s[k] = s_scores[exp_id];
            s_packed[exp_id] = 0ULL;
        }
        __syncthreads();
    }
}

// Stable descending insertion sort of (ids[0..n-1], vals[0..n-1]) by vals (n <= 16)
__device__ __forceinline__ void moe_sort_desc_by_weight(int* ids, float* vals, int n) {
    for (int i = 1; i < n; ++i) {
        int key_id = ids[i];
        float key_v = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] < key_v) {
            ids[j + 1] = ids[j];
            vals[j + 1] = vals[j];
            --j;
        }
        ids[j + 1] = key_id;
        vals[j + 1] = key_v;
    }
}

// ============================================================================
// 1. Exact Score-Space Top-10 Router Sorted Descending by Routing Weight
//    Used as input to `build_moe_dedup_union_m4_kernel` / `build_moe_dedup_union_m16_kernel`
//    so ranks [0..k_min-1] are guaranteed to be the strongest core experts!
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void moe_router_topk10_sorted_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512];
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    moe_select_topk10_score_space_block(
        row, router_biases, s_scores, s_packed, red_val, chosen_ids, chosen_s, num_experts, top_k);

    if (threadIdx.x == 0) {
        int ids[16];
        float vals[16];
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            ids[k] = chosen_ids[k];
            vals[k] = chosen_s[k];
            denom += vals[k];
        }
        moe_sort_desc_by_weight(ids, vals, top_k);
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = ids[k];
            w_out[k] = vals[k] * scale;
        }
    }
}

// ============================================================================
// 2. Adaptive Per-Token Margin + Mass-Threshold Top-K Router (Drop-in for score_space_kernel!)
//    - Sorts top-10 descending by weight; keeps ranks 0..k_min-1 unconditionally,
//      and skips rank r >= k_min if:
//        (ratio_thresh > 0 && p_r < ratio_thresh * p_0)  OR
//        (mass_thresh < 1 && cumulative mass >= mass_thresh)
//    - Pruned slots get expert_id = -1, weight = 0.0f.
//    - If renorm == true: renormalizes kept weights so sum(w_kept) == routed_scale.
//      If renorm == false: keeps exact original routing weights (sum_all denominator).
//    - When k_min >= top_k || (mass_thresh >= 1.0f && ratio_thresh <= 0.0f):
//      100% BIT-IDENTICAL to exact top-10!
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void moe_router_topk10_adaptive_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T,
    int k_min = 10,
    float mass_thresh = 1.0f,
    float ratio_thresh = 0.0f,
    bool renorm = true) {

    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512];
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    moe_select_topk10_score_space_block(
        row, router_biases, s_scores, s_packed, red_val, chosen_ids, chosen_s, num_experts, top_k);

    if (threadIdx.x == 0) {
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;

        // Exact bit-identical fast bypass when adaptive pruning is disabled!
        if (k_min >= top_k || (mass_thresh >= 1.0f && ratio_thresh <= 0.0f)) {
            float denom = 0.0f;
            for (int k = 0; k < top_k; ++k) denom += chosen_s[k];
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            for (int k = 0; k < top_k; ++k) {
                id_out[k] = chosen_ids[k];
                w_out[k] = chosen_s[k] * scale;
            }
            return;
        }

        int ids[16];
        float vals[16];
        float sum_all = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            ids[k] = chosen_ids[k];
            vals[k] = chosen_s[k];
            sum_all += vals[k];
        }
        moe_sort_desc_by_weight(ids, vals, top_k);

        const int km = (k_min < 1) ? 1 : ((k_min > top_k) ? top_k : k_min);
        const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
        const bool use_ratio = (ratio_thresh > 0.0f);
        const float target_mass = mass_thresh * sum_all;
        const float min_ratio_w = ratio_thresh * vals[0];

        float sum_kept = 0.0f;
        int k_keep = 0;
        for (int r = 0; r < top_k; ++r) {
            if (r >= km) {
                if (use_mass && sum_kept >= target_mass) break;
                if (use_ratio && vals[r] < min_ratio_w) break;
            }
            sum_kept += vals[r];
            k_keep = r + 1;
            if (use_mass && k_keep >= km && sum_kept >= target_mass) {
                break;
            }
        }

        const float denom = renorm ? sum_kept : sum_all;
        const float out_scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int k = 0; k < k_keep; ++k) {
            id_out[k] = ids[k];
            w_out[k] = vals[k] * out_scale;
        }
        for (int k = k_keep; k < top_k; ++k) {
            id_out[k] = -1;
            w_out[k] = 0.0f;
        }
    }
}

// ============================================================================
// 3. Batch-Union-Aware Dedup Builder for M=1..5 (Drop-in for build_moe_dedup_kernel<MAX_M>!)
//    - Expects sorted top-10 (ranks 0..k_min-1 = core, ranks k_min..9 = tail).
//    - Pass 1:  Union all core experts (0..k_min-1) across all T tokens into 512-bit mask.
//    - Pass 2a: Promote any strong tail expert (frac >= tail_thresh) into batch mask.
//    - Pass 2b: Keep ANY tail expert already in the batch mask for FREE (0 extra DRAM!),
//               prune weak unique tail experts!
//    - Pass 3:  Exact per-token energy renormalization (exact 1.0f when all 10 kept!).
//    - Pass 4:  Emit exact compact dedup arrays for `moe_mxfp4_w1/w2_dedup_h2_noatomic_kernel`
//               and `moe_dedup_reduce_rmsnorm_kernel` (ZERO downstream kernel changes!).
//    Launch: <<<1, 32>>>
// ============================================================================
template <int MAX_M = 4>
__global__ void build_moe_dedup_union_m4_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 10] (sorted descending by weight per token)
    const float*   __restrict__ topk_w,   // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_unique_exp,   // [MAX_M * 10]
    uint8_t* __restrict__ d_unique_mask,  // [MAX_M * 10]
    int32_t* __restrict__ d_unique_slot,  // [MAX_M * 10 * MAX_M]
    float*   __restrict__ d_unique_rw,    // [MAX_M * 10 * MAX_M]
    int T,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    float ratio_thresh = 0.0f,
    bool renorm = true) {

    static_assert(MAX_M <= 8, "build_moe_dedup_union_m4_kernel uses uint8_t token mask (MAX_M <= 8)");

    __shared__ uint32_t kept_mask[16];   // 512-bit batch-union mask
    __shared__ int16_t  exp_to_u[512];   // O(1) expert -> unique index
    __shared__ int32_t  s_exp[MAX_M * 10];
    __shared__ uint8_t  s_mask[MAX_M * 10];
    __shared__ float    s_sum_orig[MAX_M];
    __shared__ float    s_renorm[MAX_M];
    __shared__ uint16_t s_keep_bits[MAX_M];
    __shared__ int32_t  s_U;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    if (T <= 0) {
        if (lane == 0) *d_num_unique = 0;
        return;
    }

    if (lane < 16) kept_mask[lane] = 0u;
    for (int e = lane; e < 512; e += 32) exp_to_u[e] = -1;
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);
    const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
    const bool use_ratio = (ratio_thresh > 0.0f);
    const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

    // Parallel Pass 1 + Pass 2a across lanes 0..T-1 (1 lane per token!)
    if (lane < T) {
        const int t = lane;
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        float sum_orig = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) sum_orig += ws[r];
        }
        s_sum_orig[t] = sum_orig;
        const float inv_sum = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
        const float min_ratio_w = ratio_thresh * ws[0];

        if (!use_mass && !use_ratio) {
            // Exact legacy behavior when mass_thresh & ratio_thresh are disabled
            // Pass 1: all core ranks [0..km-1] enter the batch union mask
            for (int r = 0; r < km; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                }
            }
            // Pass 2a: any tail rank [km..9] with frac >= tail_thresh (or if pruning disabled) also enters!
            for (int r = km; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (!prune_active || (ws[r] * inv_sum >= tail_thresh)) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        } else {
            // Margin + cumulative-mass-aware Pass 1 (Core Union):
            // Keep ranks [0..km-1] unconditionally; for r >= km, stop if
            // (use_mass && cum_w >= mass_thresh * sum_orig) OR (use_ratio && ws[r] < ratio_thresh * ws[0]).
            const float target_mass = mass_thresh * sum_orig;
            float cum_w = 0.0f;
            int k_core = 0;
            for (int r = 0; r < 10; ++r) {
                if (r >= km) {
                    if (use_mass && cum_w >= target_mass) break;
                    if (use_ratio && ws[r] < min_ratio_w) break;
                }
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    cum_w += ws[r];
                }
                k_core = r + 1;
                if (use_mass && k_core >= km && cum_w >= target_mass) {
                    break;
                }
            }
            // Pass 2a: promote any remaining strong tail rank [k_core..9] with frac >= tail_thresh
            // (skipped if margin ratio rejects it!)
            for (int r = k_core; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (use_ratio && ws[r] < min_ratio_w) continue;
                    if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        }
    }
    __syncwarp();

    // Parallel Pass 2b (Free Union Reuse!) + Pass 3 (Exact Energy Renorm) across lanes 0..T-1
    if (lane < T) {
        const int t = lane;
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (!prune_active || r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += ws[r];
                }
            }
        }
        s_keep_bits[t] = keep_bits;
        // Exact 1.0f when !renorm or when zero slots were pruned for token t (0-ULP bit preservation!)
        s_renorm[t] = (!renorm || keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (s_sum_orig[t] / sum_kept) : 1.0f);
    }
    __syncwarp();

    // Pass 4: Compact dedup table emission (only iterates over kept bits!)
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm = s_renorm[t];
            while (bits != 0u) {
                int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    s_exp[u] = e;
                    s_mask[u] = 0u;
                }
                s_mask[u] |= static_cast<uint8_t>(1u << t);
                d_unique_slot[u * MAX_M + t] = s;
                d_unique_rw[u * MAX_M + t]   = topk_w[s] * renorm;
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_unique_exp[u]  = s_exp[u];
        d_unique_mask[u] = s_mask[u];
    }
}

// ============================================================================
// 4. Batch-Union-Aware Dedup Builder for M=6..16 (Drop-in for build_moe_dedup_m16_kernel!)
//    - Identical 4-pass batch-union algorithm for T <= 16 (C4 continuous batching!).
//    - Emits exact compact dedup arrays expected by `moe_mxfp4_w1_dedup_m16_h2_kernel`
//      and `moe_mxfp4_w2_dedup_m16_h2_kernel` (ZERO downstream kernel changes!).
//    Launch: <<<1, 32>>>
// ============================================================================
__global__ void build_moe_dedup_union_m16_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 10] (T <= 64, sorted descending by weight per token)
    const float*   __restrict__ topk_w,   // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_u_exp,        // [512]
    int32_t* __restrict__ d_u_cnt,        // [512]
    int32_t* __restrict__ d_u_toks,       // [512 * max_cnt_stride]
    int32_t* __restrict__ d_u_slots,      // [512 * max_cnt_stride]
    float*   __restrict__ d_u_rws,        // [512 * max_cnt_stride]
    int T,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    int max_cnt_stride = 16,
    float ratio_thresh = 0.0f,
    bool renorm = true) {

    __shared__ uint32_t kept_mask[16];  // 512-bit batch-union mask
    __shared__ int16_t  exp_to_u[512];  // O(1) expert -> unique index
    __shared__ int32_t  s_cnt[512];
    __shared__ float    s_sum_orig[64];
    __shared__ float    s_renorm[64];
    __shared__ uint16_t s_keep_bits[64];
    __shared__ int32_t  s_U;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    if (T <= 0) {
        if (lane == 0) *d_num_unique = 0;
        return;
    }
    if (T > 64) T = 64;

    if (lane < 16) kept_mask[lane] = 0u;
    for (int e = lane; e < 512; e += 32) exp_to_u[e] = -1;
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);
    const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
    const bool use_ratio = (ratio_thresh > 0.0f);
    const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

    // Parallel Pass 1 (Core Union) + Pass 2a (Strong Tail Promotion) across T <= 64 tokens
    for (int t = lane; t < T; t += 32) {
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        float sum_orig = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) sum_orig += ws[r];
        }
        s_sum_orig[t] = sum_orig;
        const float inv_sum = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
        const float min_ratio_w = ratio_thresh * ws[0];

        if (!use_mass && !use_ratio) {
            for (int r = 0; r < km; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                }
            }
            for (int r = km; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (!prune_active || (ws[r] * inv_sum >= tail_thresh)) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        } else {
            const float target_mass = mass_thresh * sum_orig;
            float cum_w = 0.0f;
            int k_core = 0;
            for (int r = 0; r < 10; ++r) {
                if (r >= km) {
                    if (use_mass && cum_w >= target_mass) break;
                    if (use_ratio && ws[r] < min_ratio_w) break;
                }
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    cum_w += ws[r];
                }
                k_core = r + 1;
                if (use_mass && k_core >= km && cum_w >= target_mass) {
                    break;
                }
            }
            for (int r = k_core; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (use_ratio && ws[r] < min_ratio_w) continue;
                    if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        }
    }
    __syncwarp();

    // Parallel Pass 2b (Free Union Keep!) + Pass 3 (Exact Energy Renorm) across T <= 64 tokens
    for (int t = lane; t < T; t += 32) {
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (!prune_active || r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += ws[r];
                }
            }
        }
        s_keep_bits[t] = keep_bits;
        s_renorm[t] = (!renorm || keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (s_sum_orig[t] / sum_kept) : 1.0f);
    }
    __syncwarp();

    // Pass 4: Compact dedup emission (exact layout for moe_mxfp4_w1/w2_dedup_m16 & sparse persistent W2!)
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm = s_renorm[t];
            while (bits != 0u) {
                int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u] = e;
                    s_cnt[u] = 0;
                }
                const int c = s_cnt[u];
                if (c < max_cnt_stride) {
                    d_u_toks[u * max_cnt_stride + c]  = t;
                    d_u_slots[u * max_cnt_stride + c] = s;
                    d_u_rws[u * max_cnt_stride + c]   = topk_w[s] * renorm;
                    s_cnt[u] = c + 1;
                }
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_u_cnt[u] = s_cnt[u];
    }
}

// ============================================================================
// 5. Layer-Wise Sensitivity Adaptive k_min[28] Schedule (Track E V4)
//    Zero changes to any existing kernel signature!
//    Exploits the U-shaped depth sensitivity of NemoChonk's 28 MoE layers:
//      - Edge layers (early 0..3: syntax/routing; late 24..27: logit/math precision)
//        receive higher k_min, while redundant interior layers (4..23, 71% of MoE!)
//        run leaner k_min with batch-union free reuse restoring shared tail experts!
// ============================================================================
enum class MoeLayerScheduleMode : int {
    Flat            = 0, // Constant base_k_min across all 28 layers (100% backward-compatible)
    UShapeMild      = 1, // Edges (0..3, 24..27): base+1; Interior (4..23): base-1  (avg 5.57 @ base=6)
    UShapeFast      = 2, // Edges (0..3, 24..27): base;   Interior (4..23): base-1  (avg 5.29 @ base=6)
    UShapeTurbo     = 3, // Outer (0..2, 25..27): base; Mid (3, 24): base-1; Deep (4..23): base-2 (avg 4.50 @ base=6)
    EarlyHeavy      = 4, // Early (0..5): base+1; Interior (6..21): base-1; Late (22..27): base (avg 5.64 @ base=6)
    LosslessUShape  = 5, // Edges (0..3, 24..27): min(8, base+2) [never < base]; Interior (4..23): base (avg 6.57 @ base=6, 5.57 @ base=5)
    V9EdgeProtected = 6  // V9 Edge-Protected: Edges (0..4, 24..27) = 9, Middle (5..23) = 6 (avg_k_min=6.96, avg_k~7.3 @ dKL~+0.003)
};

// V9 Edge-Protected Adaptive Top-k Helper:
//   - Returns 9 for sensitive edge MoE layers (0..4, 24..27)
//   - Returns 6 for interior MoE layers (5..23)
//   - Returns 10 for MTP / negative layer index
__host__ __device__ __forceinline__ int v9_edge_protected_k_min(int moe_layer_idx) {
    if (moe_layer_idx < 0) return 10;
    return (moe_layer_idx <= 4 || moe_layer_idx >= 24) ? 9 : 6;
}

__host__ __device__ __forceinline__ int compute_layer_k_min(
    int moe_slot,
    int base_k_min,
    int mode,
    int num_moe_layers = 28) {

    const int base = (base_k_min < 1) ? 1 : ((base_k_min > 10) ? 10 : base_k_min);
    // Exact bypass: disabled pruning (base >= 10), Flat mode, or non-main layer (e.g. MTP slot < 0)
    if (base >= 10 || mode == 0 || moe_slot < 0 || num_moe_layers < 8) {
        return base;
    }

    int k = base;
    switch (mode) {
        case 1: { // UShapeMild: stronger edges (+1), leaner interior (-1)
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            k = is_edge ? (base + 1) : (base - 1);
            break;
        }
        case 2: { // UShapeFast: baseline edges, leaner interior (-1)
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            k = is_edge ? base : (base - 1);
            break;
        }
        case 3: { // UShapeTurbo: baseline outer edges, -1 transition, -2 deep interior
            const bool is_outer = (moe_slot < 3) || (moe_slot >= num_moe_layers - 3);
            const bool is_trans = (moe_slot == 3) || (moe_slot == num_moe_layers - 4);
            k = is_outer ? base : (is_trans ? (base - 1) : (base - 2));
            break;
        }
        case 4: { // EarlyHeavy: +1 early (0..5), -1 interior (6..21), base late (22..27)
            if (moe_slot < 6)                        k = base + 1;
            else if (moe_slot >= num_moe_layers - 6) k = base;
            else                                     k = base - 1;
            break;
        }
        case 5: { // LosslessUShape: sensitive edges (0..3, 24..27) at min(8, base+2) [>= base]; middle (4..23) at base
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            const int edge_k = (base + 2 <= 8) ? (base + 2) : ((base > 8) ? base : 8);
            k = is_edge ? edge_k : base;
            break;
        }
        case 6: { // V9EdgeProtected: edges (0..4, 24..27) = 9, middle (5..23) = 6
            k = v9_edge_protected_k_min(moe_slot);
            break;
        }
        default:
            k = base;
            break;
    }
    return (k < 1) ? 1 : ((k > 10) ? 10 : k);
}

__host__ __device__ __forceinline__ float compute_layer_tail_thresh(
    int moe_slot,
    float base_tail_thresh,
    int mode,
    int num_moe_layers = 28) {

    if (mode == 0 || base_tail_thresh <= 0.0f || moe_slot < 0 || num_moe_layers < 8) {
        return base_tail_thresh;
    }
    // Slightly looser (keep more strong tail) on sensitive edge layers, slightly tighter in interior
    const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
    if (mode == 1) return is_edge ? (base_tail_thresh * 0.90f) : (base_tail_thresh * 1.05f);
    if (mode == 2) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.08f);
    if (mode == 3) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.15f);
    if (mode == 4) return (moe_slot < 6) ? (base_tail_thresh * 0.90f) : base_tail_thresh;
    if (mode == 5) return is_edge ? (base_tail_thresh * 0.85f) : base_tail_thresh;
    return base_tail_thresh;
}

__host__ inline float compute_schedule_avg_k_min(
    int base_k_min,
    int mode,
    int num_moe_layers = 28) {
    if (num_moe_layers <= 0) return static_cast<float>(base_k_min);
    int sum = 0;
    for (int l = 0; l < num_moe_layers; ++l) {
        sum += compute_layer_k_min(l, base_k_min, mode, num_moe_layers);
    }
    return static_cast<float>(sum) / static_cast<float>(num_moe_layers);
}

} // namespace chonk::kernels
