#pragma once

// Single-kernel 8-layer Trunk (FP8 KV) + 1-layer MTP (BF16 KV) Sparse-MQA (DSA)
// + 4-head FP8 Lightning Indexer for sm_121a (GB10).
// Exact SPEC.md §4.3 & §5.4 math:
//   - 16 Q heads, 1 KV head, head_dim = 256, NoPE, scale = 1/sqrt(256) = 0.0625f
//   - Trunk KV cache: 528-byte fp8_ds_mla row ([K_fp8(256) | V_fp8(256) | sk0 | sk1 | sv0 | sv1])
//   - MTP KV cache: BF16 ([K(256) | V(256)])
//   - Indexer: 4 heads, dim = 128, topk = 2048, upward power-of-2 FP32 scales, c_w = 1/sqrt(512)

#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// Exact 528-byte Trunk FP8 KV cache entry (SPEC.md §4.3)
struct alignas(16) Fp8KvRow528 {
    uint8_t k_fp8[256];
    uint8_t v_fp8[256];
    float scale_k[2]; // [0]: dims 0..127, [1]: dims 128..255
    float scale_v[2]; // [0]: dims 0..127, [1]: dims 128..255
};
static_assert(sizeof(Fp8KvRow528) == 528, "Fp8KvRow528 must be exactly 528 bytes");

// Paged KV Pool (PAGE_SIZE = 64 tokens): maps logical_pos [0..1M-1] -> physical pool slot
// Zero overhead when page_table == nullptr (contiguous fast path)!
static constexpr int kKvPageSize = 64;
__device__ __forceinline__ int kv_phys_pos(const int32_t* __restrict__ page_table, int logical_pos) {
    return (page_table == nullptr) ? logical_pos : ((page_table[logical_pos >> 6] << 6) | (logical_pos & 63));
}

// Exact SPEC.md §4.3 upward power-of-2 FP32 scale
__device__ __forceinline__ float dsa_upward_pow2_scale(float amax) {
    float scale_raw = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(scale_raw) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// ============================================================================
// 1. Write KV Cache (Trunk FP8 528B/tok OR MTP BF16)
//    Grid = (T), Block = 128 threads (4 warps: warp 0=K0, warp 1=K1, warp 2=V0, warp 3=V1)
// ============================================================================
__global__ void dsa_kv_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ K_in, // [T, 256]
    const __nv_bfloat16* __restrict__ V_in, // [T, 256]
    Fp8KvRow528* __restrict__ kv_cache,     // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31

    // Each warp handles 128 elements (4 elements per lane)!
    const bool is_v = (warp >= 2);
    const int grp = warp & 1; // 0: [0..127], 1: [128..255]
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(t) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const int phys = kv_phys_pos(page_table, pos_start + t);
    Fp8KvRow528& row = kv_cache[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ K_in, // [T, 256]
    const __nv_bfloat16* __restrict__ V_in, // [T, 256]
    __nv_bfloat16* __restrict__ K_cache,    // [pool_tokens, 256]
    __nv_bfloat16* __restrict__ V_cache,    // [pool_tokens, 256]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T || tid >= 256) return;
    const int phys = kv_phys_pos(page_table, pos_start + t);
    K_cache[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(t) * 256 + tid];
    V_cache[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(t) * 256 + tid];
}

// ============================================================================
// 2. 4-Head FP8 Lightning Indexer: Pack Q/K + Compute Effective Head Weights
//    Grid = (T), Block = 160 threads (5 warps: warps 0..3 = Q heads 0..3, warp 4 = K)
// ============================================================================
__global__ void dsa_indexer_pack_qk_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,  // [T, 4, 128]
    const __nv_bfloat16* __restrict__ k_idx_in,  // [T, 128] (post k_norm LayerNorm)
    const __nv_bfloat16* __restrict__ w_idx_in,  // [T, 4]
    uint8_t* __restrict__ q_fp8_out,             // [T, 4, 128]
    float* __restrict__ w_tilde_out,             // [T, 4]
    uint8_t* __restrict__ k_cache_fp8,           // [pool_tokens, 128]
    float* __restrict__ k_cache_scale,           // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr float C_W = 0.04419417382415922f; // 1.0f / sqrtf(512.0f) (SPEC.md §5.4)
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5; // 0..4
    const int lane = threadIdx.x & 31; // 0..31

    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(t) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const int phys = kv_phys_pos(page_table, pos_start + t);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_cache_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }

    if (lane == 0) {
        if (warp < 4) {
            float w = __bfloat162float(w_idx_in[t * 4 + warp]);
            w_tilde_out[t * 4 + warp] = w * scale * C_W;
        } else {
            k_cache_scale[phys] = scale;
        }
    }
}

// ============================================================================
// 3. Shared High-BW 8-Lane-Coalesced FP8 Lightning Indexer Core (Hypersonic V5)
//    - 8 lanes per key -> 100% coalesced 128B cache-line uint4 loads (8x less DRAM traffic!)
//    - Register-resident lossless __half2 q_h2[4][8] -> ZERO SMEM reads inside 256K loop!
//    - 2-stage key prefetch (kv_cur/kv_nxt) + 4-way interleaved 8-lane warp reduction!
//    - Ping-pong L2 reuse across even/odd query tokens -> up to 3.4x less DRAM at 256K M=16!
// ============================================================================
__device__ __forceinline__ void dsa_indexer_load_q_reg(
    const uint8_t* __restrict__ q_tok, // [4, 128] FP8
    const float* __restrict__ w_tok,   // [4] FP32
    int sl,                            // sub-lane 0..7
    __half2 (&q_h2)[4][8],
    float (&sw)[4]) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(q_tok + h * 128) + sl);
        q_h2[h][0] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.x & 0xFFFFu));
        q_h2[h][1] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.x >> 16));
        q_h2[h][2] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.y & 0xFFFFu));
        q_h2[h][3] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.y >> 16));
        q_h2[h][4] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.z & 0xFFFFu));
        q_h2[h][5] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.z >> 16));
        q_h2[h][6] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.w & 0xFFFFu));
        q_h2[h][7] = unpack_fp8x2_h2(static_cast<uint16_t>(qv.w >> 16));
        sw[h] = __ldg(w_tok + h);
    }
}

__device__ __forceinline__ float dsa_indexer_dot_key_8lane(
    const uint4& kv,
    const __half2 (&q_h2)[4][8],
    const float (&sw)[4]) {
    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 q0 = __half22float2(q_h2[h][2 * w + 0]);
            const float2 q1 = __half22float2(q_h2[h][2 * w + 1]);
            dots[h] = fmaf(q0.x, k0.x, dots[h]);
            dots[h] = fmaf(q0.y, k0.y, dots[h]);
            dots[h] = fmaf(q1.x, k1.x, dots[h]);
            dots[h] = fmaf(q1.y, k1.y, dots[h]);
        }
    }
    // 4-way interleaved 8-lane warp reduction (100% converged across all 32 lanes!)
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        dots[0] += __shfl_xor_sync(0xFFFFFFFFu, dots[0], off, 8);
        dots[1] += __shfl_xor_sync(0xFFFFFFFFu, dots[1], off, 8);
        dots[2] += __shfl_xor_sync(0xFFFFFFFFu, dots[2], off, 8);
        dots[3] += __shfl_xor_sync(0xFFFFFFFFu, dots[3], off, 8);
    }
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        total = fmaf(sw[h], fmaxf(0.0f, dots[h]), total);
    }
    return total;
}

template <bool HAS_TREE_MASK>
__device__ __forceinline__ void dsa_indexer_score_gridstride_impl(
    const uint8_t* __restrict__ q_tok,       // [4, 128]
    const float* __restrict__ w_tok,         // [4]
    const uint8_t* __restrict__ k_cache_fp8, // [pool_tokens, 128]
    const float* __restrict__ k_cache_scale, // [pool_tokens]
    float* __restrict__ out_row,             // [score_stride]
    int pos_start,
    int pos_t,
    int t_parity,
    uint32_t mask_t,
    const int32_t* __restrict__ page_table) {

    const int sl = threadIdx.x & 7;
    const int key_groups = blockDim.x >> 3;
    const int step = gridDim.x * key_groups;
    const int gid = blockIdx.x * key_groups + (threadIdx.x >> 3);

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_tok, w_tok, sl, q_h2, sw);

    const int n_iters = (pos_t + step) / step;
    const bool rev = ((t_parity & 1) != 0);
    const int it_start = rev ? (n_iters - 1) : 0;
    const int it_delta = rev ? -1 : 1;

    auto fetch_key = [&](int it, int& s_out, bool& valid_s, bool& valid_anc, int& phys_s, uint4& kv) {
        s_out = it * step + gid;
        valid_s = (s_out <= pos_t);
        if constexpr (HAS_TREE_MASK) {
            valid_anc = valid_s && ((s_out < pos_start) || (((mask_t >> (s_out - pos_start)) & 1u) != 0u));
        } else {
            valid_anc = valid_s;
        }
        phys_s = valid_anc ? kv_phys_pos(page_table, s_out) : 0;
        kv = valid_anc
            ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    int s_cur = 0, phys_cur = 0;
    bool vs_cur = false, va_cur = false;
    uint4 kv_cur = make_uint4(0u, 0u, 0u, 0u);
    if (n_iters > 0) fetch_key(it_start, s_cur, vs_cur, va_cur, phys_cur, kv_cur);

    for (int k = 0; k < n_iters; ++k) {
        int s_nxt = 0, phys_nxt = 0;
        bool vs_nxt = false, va_nxt = false;
        uint4 kv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (k + 1 < n_iters) {
            fetch_key(it_start + (k + 1) * it_delta, s_nxt, vs_nxt, va_nxt, phys_nxt, kv_nxt);
        }

        const float total = dsa_indexer_dot_key_8lane(kv_cur, q_h2, sw);
        if (sl == 0 && vs_cur) {
            out_row[s_cur] = va_cur ? (total * __ldg(k_cache_scale + phys_cur)) : -INFINITY;
        }

        s_cur = s_nxt; phys_cur = phys_nxt;
        vs_cur = vs_nxt; va_cur = va_nxt;
        kv_cur = kv_nxt;
    }
}

// ============================================================================
// 3b. Lightning Indexer Causal Scoring (when seq_len > 2048)
//     Grid = (ceil(max_seq_len / 128), T), Block = 128 threads
//     Each CTA processes its 128 keys in 8 sub-steps of 16 keys (8 lanes/key = 100% coalesced 128B!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) dsa_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128]
    const float* __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8, // [pool_tokens, 128]
    const float* __restrict__ k_cache_scale, // [pool_tokens]
    float* __restrict__ scores_out,          // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_t = pos_start + t;
    const int sl = threadIdx.x & 7;
    const int local_k = threadIdx.x >> 3; // 0..15 (16 keys per sub-step)
    const int s_base = blockIdx.x * 128;

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    float* out_row = scores_out + static_cast<size_t>(t) * score_stride;
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int s = s_base + sub * 16 + local_k;
        const bool in_stride = (s < score_stride);
        const bool valid = in_stride && (s <= pos_t);
        const int phys_s = valid ? kv_phys_pos(page_table, s) : 0;
        const uint4 kv = valid
            ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
            : make_uint4(0u, 0u, 0u, 0u);
        const float total = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
        if (sl == 0 && in_stride) {
            out_row[s] = valid ? (total * __ldg(k_cache_scale + phys_s)) : -INFINITY;
        }
    }
}

// ============================================================================
// 4. Unified 3-Pass (11+11+10 bit) Parallel-Scanned Deterministic Top-K Core (Hypersonic V5)
//    - seq_len <= 8192: 1 DRAM read -> SMEM s_keys[8192] for all 3 passes + emit!
//    - seq_len > 8192 (up to 256K+):
//        * Vectorized float4 loads across all DRAM passes!
//        * Pass 1 caches P0-matching candidates (when p0_count <= 8192) into SMEM -> 0 DRAM reads in Pass 2!
//        * Deterministic ascending-order compaction: 1024 elems/iter, 1 __syncthreads() per 1024 elems!
// ============================================================================
template <bool HAS_TREE_MASK, int SMEM_CAP = 8192>
__device__ __forceinline__ void dsa_select_topk_impl(
    const float* __restrict__ srow,
    int32_t* __restrict__ out_row,
    int seq_len,
    int topk,
    int pos_start,
    uint32_t mask_t,
    uint32_t* s_keys,
    uint32_t* hist,
    uint32_t* warp_sums,
    int (*warp_cnt)[8],
    uint32_t& prefix_val,
    uint32_t& p0_count,
    uint32_t& cand_cnt,
    int& remaining) {

    const int tid = threadIdx.x; // 256 threads (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto is_valid = [&](int s) -> bool {
        if constexpr (!HAS_TREE_MASK) return true;
        else return (s < pos_start) || (((mask_t >> (s - pos_start)) & 1u) != 0u);
    };

    const bool use_smem = (seq_len <= SMEM_CAP);
    const bool f4_aligned = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);

    if (tid == 0) {
        prefix_val = 0u;
        p0_count = 0u;
        cand_cnt = 0u;
        remaining = topk;
    }
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();

    auto scan_hist_select = [&](int shift, bool record_p0) {
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];

        uint32_t w_incl = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) warp_sums[warp] = w_incl;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t v = warp_sums[w];
                warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(remaining);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t c = hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
            }
            remaining = static_cast<int>(rem_cur);
            prefix_val |= (static_cast<uint32_t>(chosen) << shift);
            if (record_p0) p0_count = chosen_c;
        }
        __syncthreads();
    };

    // Pass 0 (bits 31..21, 11-bit): vectorized float4 loads + optional SMEM cache (seq_len <= 8192)
    if (f4_aligned) {
        const int n_f4 = seq_len >> 2;
        const float4* srow_f4 = reinterpret_cast<const float4*>(srow);
        for (int i = tid; i < n_f4; i += 256) {
            const int s0 = i << 2;
            const float4 fv = ld_nc_f4(srow_f4 + i);
            const uint32_t k0 = float_to_ordered_u32(fv.x);
            const uint32_t k1 = float_to_ordered_u32(fv.y);
            const uint32_t k2 = float_to_ordered_u32(fv.z);
            const uint32_t k3 = float_to_ordered_u32(fv.w);
            if (!HAS_TREE_MASK || (s0 + 3 < pos_start)) {
                if (use_smem) {
                    s_keys[s0 + 0] = k0; s_keys[s0 + 1] = k1;
                    s_keys[s0 + 2] = k2; s_keys[s0 + 3] = k3;
                }
                atomicAdd(&hist[k0 >> 21], 1u);
                atomicAdd(&hist[k1 >> 21], 1u);
                atomicAdd(&hist[k2 >> 21], 1u);
                atomicAdd(&hist[k3 >> 21], 1u);
            } else {
                const uint32_t ks[4] = {k0, k1, k2, k3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (is_valid(s0 + q)) {
                        if (use_smem) s_keys[s0 + q] = ks[q];
                        atomicAdd(&hist[ks[q] >> 21], 1u);
                    }
                }
            }
        }
        const int rem_s = (n_f4 << 2) + tid;
        if (rem_s < seq_len && is_valid(rem_s)) {
            const uint32_t k = float_to_ordered_u32(srow[rem_s]);
            if (use_smem) s_keys[rem_s] = k;
            atomicAdd(&hist[k >> 21], 1u);
        }
    } else {
        for (int s = tid; s < seq_len; s += 256) {
            if (!is_valid(s)) continue;
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if (use_smem) s_keys[s] = k;
            atomicAdd(&hist[k >> 21], 1u);
        }
    }
    __syncthreads();
    scan_hist_select(21, true);

    // Pass 1 (bits 20..10, 11-bit): caches P0 candidates into SMEM s_keys when p0_count <= 8192!
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    if (tid == 0) cand_cnt = 0u;
    __syncthreads();
    {
        const uint32_t cur_prefix = prefix_val;
        const bool cache_cand = (!use_smem) && (p0_count <= static_cast<uint32_t>(SMEM_CAP));
        auto proc_p1 = [&](uint32_t key) {
            if ((key & 0xFFE00000u) == cur_prefix) {
                atomicAdd(&hist[(key >> 10) & 0x7FFu], 1u);
                if (cache_cand) {
                    const uint32_t slot = atomicAdd(&cand_cnt, 1u);
                    if (slot < static_cast<uint32_t>(SMEM_CAP)) s_keys[slot] = key;
                }
            }
        };
        if (use_smem) {
            for (int s = tid; s < seq_len; s += 256) {
                if (is_valid(s)) proc_p1(s_keys[s]);
            }
        } else if (f4_aligned) {
            const int n_f4 = seq_len >> 2;
            const float4* srow_f4 = reinterpret_cast<const float4*>(srow);
            for (int i = tid; i < n_f4; i += 256) {
                const int s0 = i << 2;
                const float4 fv = ld_nc_f4(srow_f4 + i);
                if (!HAS_TREE_MASK || (s0 + 3 < pos_start)) {
                    proc_p1(float_to_ordered_u32(fv.x));
                    proc_p1(float_to_ordered_u32(fv.y));
                    proc_p1(float_to_ordered_u32(fv.z));
                    proc_p1(float_to_ordered_u32(fv.w));
                } else {
                    const float fs[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (is_valid(s0 + q)) proc_p1(float_to_ordered_u32(fs[q]));
                    }
                }
            }
            const int rem_s = (n_f4 << 2) + tid;
            if (rem_s < seq_len && is_valid(rem_s)) proc_p1(float_to_ordered_u32(srow[rem_s]));
        } else {
            for (int s = tid; s < seq_len; s += 256) {
                if (is_valid(s)) proc_p1(float_to_ordered_u32(srow[s]));
            }
        }
    }
    __syncthreads();
    scan_hist_select(10, false);

    // Pass 2 (bits 9..0, 10-bit): ZERO DRAM reads whenever use_smem || p0_count <= 8192!
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t cur_prefix = prefix_val;
        if (use_smem) {
            for (int s = tid; s < seq_len; s += 256) {
                if (!is_valid(s)) continue;
                const uint32_t key = s_keys[s];
                if ((key & 0xFFFFFC00u) == cur_prefix) atomicAdd(&hist[key & 0x3FFu], 1u);
            }
        } else if (p0_count <= static_cast<uint32_t>(SMEM_CAP)) {
            const uint32_t n_cand = min(cand_cnt, static_cast<uint32_t>(SMEM_CAP));
            for (uint32_t i = tid; i < n_cand; i += 256) {
                const uint32_t key = s_keys[i];
                if ((key & 0xFFFFFC00u) == cur_prefix) atomicAdd(&hist[key & 0x3FFu], 1u);
            }
        } else if (f4_aligned) {
            const int n_f4 = seq_len >> 2;
            const float4* srow_f4 = reinterpret_cast<const float4*>(srow);
            for (int i = tid; i < n_f4; i += 256) {
                const int s0 = i << 2;
                const float4 fv = ld_nc_f4(srow_f4 + i);
                const uint32_t ks[4] = {
                    float_to_ordered_u32(fv.x), float_to_ordered_u32(fv.y),
                    float_to_ordered_u32(fv.z), float_to_ordered_u32(fv.w)
                };
                const bool all_valid = !HAS_TREE_MASK || (s0 + 3 < pos_start);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if ((all_valid || is_valid(s0 + q)) && ((ks[q] & 0xFFFFFC00u) == cur_prefix)) {
                        atomicAdd(&hist[ks[q] & 0x3FFu], 1u);
                    }
                }
            }
            const int rem_s = (n_f4 << 2) + tid;
            if (rem_s < seq_len && is_valid(rem_s)) {
                const uint32_t key = float_to_ordered_u32(srow[rem_s]);
                if ((key & 0xFFFFFC00u) == cur_prefix) atomicAdd(&hist[key & 0x3FFu], 1u);
            }
        } else {
            for (int s = tid; s < seq_len; s += 256) {
                if (!is_valid(s)) continue;
                const uint32_t key = float_to_ordered_u32(srow[s]);
                if ((key & 0xFFFFFC00u) == cur_prefix) atomicAdd(&hist[key & 0x3FFu], 1u);
            }
        }
    }
    __syncthreads();
    scan_hist_select(0, false);

    // Deterministic ascending-order compaction: 1024 elems/iter, 1 __syncthreads() per 1024 elems!
    const uint32_t thresh = prefix_val;
    int cur_write = 0;
    int buf = 0;

    auto emit_pass = [&](bool emit_gt) {
        for (int base = 0; base < seq_len; base += 1024) {
            if (!emit_gt && cur_write >= topk) break;
            const int s0 = base + (tid << 2);
            uint32_t m4 = 0u;
            if (use_smem) {
                if (s0 + 3 < seq_len) {
                    const bool all_valid = !HAS_TREE_MASK || (s0 + 3 < pos_start);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (all_valid || is_valid(s0 + q)) {
                            const uint32_t key = s_keys[s0 + q];
                            if (emit_gt ? (key > thresh) : (key == thresh)) m4 |= (1u << q);
                        }
                    }
                } else {
                    for (int q = 0; q < 4 && (s0 + q) < seq_len; ++q) {
                        if (is_valid(s0 + q)) {
                            const uint32_t key = s_keys[s0 + q];
                            if (emit_gt ? (key > thresh) : (key == thresh)) m4 |= (1u << q);
                        }
                    }
                }
            } else if (f4_aligned && (s0 + 3 < seq_len)) {
                const float4 fv = ld_nc_f4(reinterpret_cast<const float4*>(srow) + (s0 >> 2));
                const uint32_t ks[4] = {
                    float_to_ordered_u32(fv.x), float_to_ordered_u32(fv.y),
                    float_to_ordered_u32(fv.z), float_to_ordered_u32(fv.w)
                };
                const bool all_valid = !HAS_TREE_MASK || (s0 + 3 < pos_start);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (all_valid || is_valid(s0 + q)) {
                        if (emit_gt ? (ks[q] > thresh) : (ks[q] == thresh)) m4 |= (1u << q);
                    }
                }
            } else {
                for (int q = 0; q < 4 && (s0 + q) < seq_len; ++q) {
                    if (is_valid(s0 + q)) {
                        const uint32_t key = float_to_ordered_u32(srow[s0 + q]);
                        if (emit_gt ? (key > thresh) : (key == thresh)) m4 |= (1u << q);
                    }
                }
            }

            const int c = __popc(m4);
            int w_incl = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (lane >= off) w_incl += up;
            }
            const int lane_off = w_incl - c;
            if (lane == 31) warp_cnt[buf][warp] = w_incl;
            __syncthreads();

            int warp_off = 0;
            int tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wc = warp_cnt[buf][w];
                if (w < warp) warp_off += wc;
                tot += wc;
            }
            if (m4 != 0u) {
                int out_idx = cur_write + warp_off + lane_off;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if ((m4 >> q) & 1u) {
                        if (out_idx < topk) out_row[out_idx] = s0 + q;
                        ++out_idx;
                    }
                }
            }
            cur_write += tot;
            buf ^= 1;
        }
    };

    emit_pass(true);
    emit_pass(false);
}

__global__ void dsa_indexer_select_topk_kernel(
    const float* __restrict__ scores, // [T, score_stride] (unused when seq_len <= topk)
    int32_t* __restrict__ topk_out,   // [T, topk]
    int32_t* __restrict__ topk_len,   // [T] actual count = min(topk, pos_t + 1)
    int pos_start,
    int score_stride,
    int topk,
    int T) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<false, 8192>(
        scores + static_cast<size_t>(t) * score_stride, out_row,
        seq_len, topk, pos_start, 0u,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[t] = topk;
}

// High-occupancy 4-CTA/SM (24.5 KiB SMEM vs 41 KiB) exact FP32 Top-K for seq_len <= 4096!
__global__ void __launch_bounds__(256, 4) dsa_indexer_select_topk_4k_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ uint32_t s_keys[4096];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<false, 4096>(
        scores + static_cast<size_t>(t) * score_stride, out_row,
        seq_len, topk, pos_start, 0u,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[t] = topk;
}

inline void launch_dsa_indexer_select_topk(
    const float* scores,
    int32_t* topk_out,
    int32_t* topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    if (pos_start + T <= 4096) {
        dsa_indexer_select_topk_4k_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else {
        dsa_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    }
}

// ============================================================================
// 5. Vectorized High-BW Sparse-MQA Attention Core (Hypersonic V5)
//    - Grid = (T), Block = 512 threads (16 warps -> 1 warp per Q head!)
//    - 16B uint4 FP8 loads + HW unpack_fp8x2_h2 (1 uint4/thread!) + exact FP32 scale!
//    - Zero-bank-conflict XOR-swizzled float4 (LDS.128) SMEM sK4/sV4 + pre-loaded sIdx!
//    - 2-way interleaved dot + warp-reduce + online softmax (2x fewer expf/rescale FMAs!)
// ============================================================================
template <bool FP8_KV>
__device__ __forceinline__ void dsa_sparse_mqa_impl(
    const __nv_bfloat16* __restrict__ q_ptr,   // [256] for this (tok, head h)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens]
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256]
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256]
    const int32_t* __restrict__ idx_row,       // [n_keys]
    int n_keys,
    __nv_bfloat16* __restrict__ o_ptr,         // [256] for this (tok, head h)
    const int32_t* __restrict__ page_table,
    float4 (*sK4)[64],
    float4 (*sV4)[64],
    int32_t* sIdx) {

    constexpr int HEAD_DIM = 256;
    constexpr int TILE_K = 16;
    constexpr float ATTN_SCALE = 0.0625f; // 1.0f / sqrtf(256.0f)

    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31;   // 0..31

    // Vectorized 16B Q load (8 BF16s -> 2 float4s)
    float4 q0, q1;
    {
        const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(q_ptr) + lane);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.w));
        q0 = make_float4(f0.x * ATTN_SCALE, f0.y * ATTN_SCALE, f1.x * ATTN_SCALE, f1.y * ATTN_SCALE);
        q1 = make_float4(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE, f3.x * ATTN_SCALE, f3.y * ATTN_SCALE);
    }

    auto swiz = [](int c) -> int { return c ^ ((c >> 3) & 1); };
    const int c0 = swiz(lane << 1);
    const int c1 = swiz((lane << 1) | 1);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (n_keys > 0 && tid < min(TILE_K, n_keys)) {
        sIdx[tid] = kv_phys_pos(page_table, idx_row[tid]);
    }
    __syncthreads();

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);

        if constexpr (FP8_KV) {
            // 512 threads = 256 K uint4s + 256 V uint4s -> 1 coalesced 16B load per thread!
            const bool is_v = (tid >= 256);
            const int lid = tid & 255;
            const int k_slot = lid >> 4;   // 0..15
            const int blk16 = lid & 15;    // 0..15 (16 FP8 elems = 4 float4s)
            if (k_slot < tile_n) {
                const Fp8KvRow528& row = kv_fp8[sIdx[k_slot]];
                const int grp = blk16 >> 3;
                const float sc = __ldg(is_v ? (row.scale_v + grp) : (row.scale_k + grp));
                const uint4 pv = ld_cs_u4(reinterpret_cast<const uint4*>(is_v ? row.v_fp8 : row.k_fp8) + blk16);
                float4 (*dst)[64] = is_v ? sV4 : sK4;
                const int c_base = blk16 << 2;

                const float2 f0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.x & 0xFFFFu)));
                const float2 f1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.x >> 16)));
                const float2 f2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.y & 0xFFFFu)));
                const float2 f3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.y >> 16)));
                const float2 f4 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.z & 0xFFFFu)));
                const float2 f5 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.z >> 16)));
                const float2 f6 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.w & 0xFFFFu)));
                const float2 f7 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(pv.w >> 16)));

                dst[k_slot][swiz(c_base + 0)] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
                dst[k_slot][swiz(c_base + 1)] = make_float4(f2.x * sc, f2.y * sc, f3.x * sc, f3.y * sc);
                dst[k_slot][swiz(c_base + 2)] = make_float4(f4.x * sc, f4.y * sc, f5.x * sc, f5.y * sc);
                dst[k_slot][swiz(c_base + 3)] = make_float4(f6.x * sc, f6.y * sc, f7.x * sc, f7.y * sc);
            }
        } else {
            // BF16 KV: 512 threads = 16 rows * 32 uint4s (8 BF16s/thread for K and V)
            const int k_slot = tid >> 5;
            const int blk8 = tid & 31;
            if (k_slot < tile_n) {
                const int phys = sIdx[k_slot];
                const int c_base = blk8 << 1;
                const uint4 kv = ld_cs_u4(reinterpret_cast<const uint4*>(K_bf16 + static_cast<size_t>(phys) * HEAD_DIM) + blk8);
                const uint4 vv = ld_cs_u4(reinterpret_cast<const uint4*>(V_bf16 + static_cast<size_t>(phys) * HEAD_DIM) + blk8);
                const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                const float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.z));
                const float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.w));
                sK4[k_slot][swiz(c_base + 0)] = make_float4(k0.x, k0.y, k1.x, k1.y);
                sK4[k_slot][swiz(c_base + 1)] = make_float4(k2.x, k2.y, k3.x, k3.y);
                const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                const float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.z));
                const float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.w));
                sV4[k_slot][swiz(c_base + 0)] = make_float4(v0.x, v0.y, v1.x, v1.y);
                sV4[k_slot][swiz(c_base + 1)] = make_float4(v2.x, v2.y, v3.x, v3.y);
            }
        }
        __syncthreads();

        // 2-way interleaved dot-product + warp-reduce + online softmax (0 bank conflicts!)
        int k_slot = 0;
        for (; k_slot + 1 < tile_n; k_slot += 2) {
            const float4 ka0 = sK4[k_slot    ][c0], ka1 = sK4[k_slot    ][c1];
            const float4 kb0 = sK4[k_slot + 1][c0], kb1 = sK4[k_slot + 1][c1];
            float dot_a = fmaf(q0.x, ka0.x, fmaf(q0.y, ka0.y, fmaf(q0.z, ka0.z, q0.w * ka0.w)));
            dot_a       = fmaf(q1.x, ka1.x, fmaf(q1.y, ka1.y, fmaf(q1.z, ka1.z, fmaf(q1.w, ka1.w, dot_a))));
            float dot_b = fmaf(q0.x, kb0.x, fmaf(q0.y, kb0.y, fmaf(q0.z, kb0.z, q0.w * kb0.w)));
            dot_b       = fmaf(q1.x, kb1.x, fmaf(q1.y, kb1.y, fmaf(q1.z, kb1.z, fmaf(q1.w, kb1.w, dot_b))));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot_a += __shfl_xor_sync(0xFFFFFFFFu, dot_a, off);
                dot_b += __shfl_xor_sync(0xFFFFFFFFu, dot_b, off);
            }
            const float m_new = fmaxf(m_max, fmaxf(dot_a, dot_b));
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float pa = expf(dot_a - m_new);
            const float pb = expf(dot_b - m_new);
            l_sum = l_sum * alpha + pa + pb;
            const float4 va0 = sV4[k_slot    ][c0], va1 = sV4[k_slot    ][c1];
            const float4 vb0 = sV4[k_slot + 1][c0], vb1 = sV4[k_slot + 1][c1];
            acc0.x = fmaf(pb, vb0.x, fmaf(pa, va0.x, acc0.x * alpha));
            acc0.y = fmaf(pb, vb0.y, fmaf(pa, va0.y, acc0.y * alpha));
            acc0.z = fmaf(pb, vb0.z, fmaf(pa, va0.z, acc0.z * alpha));
            acc0.w = fmaf(pb, vb0.w, fmaf(pa, va0.w, acc0.w * alpha));
            acc1.x = fmaf(pb, vb1.x, fmaf(pa, va1.x, acc1.x * alpha));
            acc1.y = fmaf(pb, vb1.y, fmaf(pa, va1.y, acc1.y * alpha));
            acc1.z = fmaf(pb, vb1.z, fmaf(pa, va1.z, acc1.z * alpha));
            acc1.w = fmaf(pb, vb1.w, fmaf(pa, va1.w, acc1.w * alpha));
            m_max = m_new;
        }
        if (k_slot < tile_n) {
            const float4 ka0 = sK4[k_slot][c0], ka1 = sK4[k_slot][c1];
            float dot = fmaf(q0.x, ka0.x, fmaf(q0.y, ka0.y, fmaf(q0.z, ka0.z, q0.w * ka0.w)));
            dot       = fmaf(q1.x, ka1.x, fmaf(q1.y, ka1.y, fmaf(q1.z, ka1.z, fmaf(q1.w, ka1.w, dot))));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float p = expf(dot - m_new);
            l_sum = l_sum * alpha + p;
            const float4 va0 = sV4[k_slot][c0], va1 = sV4[k_slot][c1];
            acc0.x = fmaf(p, va0.x, acc0.x * alpha); acc0.y = fmaf(p, va0.y, acc0.y * alpha);
            acc0.z = fmaf(p, va0.z, acc0.z * alpha); acc0.w = fmaf(p, va0.w, acc0.w * alpha);
            acc1.x = fmaf(p, va1.x, acc1.x * alpha); acc1.y = fmaf(p, va1.y, acc1.y * alpha);
            acc1.z = fmaf(p, va1.z, acc1.z * alpha); acc1.w = fmaf(p, va1.w, acc1.w * alpha);
            m_max = m_new;
        }

        const int next_base = base + TILE_K;
        if (next_base < n_keys) {
            if (tid < min(TILE_K, n_keys - next_base)) {
                sIdx[tid] = kv_phys_pos(page_table, idx_row[next_base + tid]);
            }
            __syncthreads();
        }
    }

    // Vectorized 16B O store (8 BF16s = 1 uint4)
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc0.x * inv_l, acc0.y * inv_l);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc0.z * inv_l, acc0.w * inv_l);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc1.x * inv_l, acc1.y * inv_l);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(acc1.z * inv_l, acc1.w * inv_l);
    reinterpret_cast<uint4*>(o_ptr)[lane] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0),
        *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2),
        *reinterpret_cast<const uint32_t*>(&o3));
}

template <bool FP8_KV>
__global__ void dsa_sparse_mqa_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256] (if !FP8_KV)
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int h = threadIdx.x >> 5;

    __shared__ alignas(16) float4 sK4[16][64];
    __shared__ alignas(16) float4 sV4[16][64];
    __shared__ int32_t sIdx[16];

    dsa_sparse_mqa_impl<FP8_KV>(
        Q_in + (static_cast<size_t>(t) * 16 + h) * 256,
        kv_fp8, K_bf16, V_bf16,
        topk_indices + static_cast<size_t>(t) * topk_stride,
        topk_lens[t],
        O_out + (static_cast<size_t>(t) * 16 + h) * 256,
        page_table, sK4, sV4, sIdx);
}

// ============================================================================
// 6. Zero-Recapture CUDA Graph Device-Pointer (`const int* d_pos_start`) Wrappers
//    Allows ONE captured CUDA Graph to execute at ANY kv_pos = 0..max_seq-1!
// ============================================================================
__global__ void dsa_kv_write_fp8_dpos_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    Fp8KvRow528* __restrict__ kv_cache,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const bool is_v = (warp >= 2);
    const int grp = warp & 1;
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(t) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const int phys = kv_phys_pos(page_table, pos_start + t);
    Fp8KvRow528& row = kv_cache[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_dpos_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T || tid >= 256) return;
    const int phys = kv_phys_pos(page_table, pos_start + t);
    K_cache[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(t) * 256 + tid];
    V_cache[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(t) * 256 + tid];
}

__global__ void dsa_indexer_pack_qk_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,
    const __nv_bfloat16* __restrict__ k_idx_in,
    const __nv_bfloat16* __restrict__ w_idx_in,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_tilde_out,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_cache_scale,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr float C_W = 0.04419417382415922f;
    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(t) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const int phys = kv_phys_pos(page_table, pos_start + t);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_cache_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }

    if (lane == 0) {
        if (warp < 4) {
            float w = __bfloat162float(w_idx_in[t * 4 + warp]);
            w_tilde_out[t * 4 + warp] = w * scale * C_W;
        } else {
            k_cache_scale[phys] = scale;
        }
    }
}

// Persistent static-grid (128, T) indexer scorer for CUDA Graphs (Hypersonic V5):
// Instantly exits in 1 cycle when seq_len <= topk (2048); 8-lane coalesced 128B loads + ping-pong L2 reuse!
__global__ void __launch_bounds__(128, 4) dsa_indexer_score_dpos_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_start = *d_pos_start;
    const int pos_t = pos_start + t;
    if (pos_t + 1 <= topk) return;

    dsa_indexer_score_gridstride_impl<false>(
        q_fp8 + static_cast<size_t>(t) * 512,
        w_tilde + t * 4,
        k_cache_fp8, k_cache_scale,
        scores_out + static_cast<size_t>(t) * score_stride,
        pos_start, pos_t, t, 0u, page_table);
}

__global__ void dsa_indexer_select_topk_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<false, 8192>(
        scores + static_cast<size_t>(t) * score_stride, out_row,
        seq_len, topk, pos_start, 0u,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[t] = topk;
}

// ============================================================================
// 7. Continuous-Batched (B = 1..4) Paged FP8/BF16 DSA Kernels (100% CUDA-Graph Safe!)
//    Supports mixed per-slot kv_pos[b], per-slot page_table[slot[b]], and optional
//    per-slot d_valid_lens[b] (for variable-length padded MTP sync inside ONE static graph!).
// ============================================================================
__global__ void dsa_kv_write_fp8_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ K_in,         // [B * T_seq, 256]
    const __nv_bfloat16* __restrict__ V_in,         // [B * T_seq, 256]
    Fp8KvRow528* __restrict__ kv_pool,              // [pool_tokens]
    const int32_t* __restrict__ d_batch_pos,        // [B]
    const int32_t* __restrict__ d_batch_slots,      // [B]
    const int32_t* __restrict__ d_page_tables,      // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool is_v = (warp >= 2);
    const int grp = warp & 1;
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(idx) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    Fp8KvRow528& row = kv_pool[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f));
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ K_in,         // [B * T_seq, 256]
    const __nv_bfloat16* __restrict__ V_in,         // [B * T_seq, 256]
    __nv_bfloat16* __restrict__ K_pool,             // [pool_tokens, 256]
    __nv_bfloat16* __restrict__ V_pool,             // [pool_tokens, 256]
    const int32_t* __restrict__ d_batch_pos,        // [B]
    const int32_t* __restrict__ d_batch_slots,      // [B]
    const int32_t* __restrict__ d_page_tables,      // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= 256) return;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);
    K_pool[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(idx) * 256 + tid];
    V_pool[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(idx) * 256 + tid];
}

__global__ void dsa_indexer_pack_qk_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,
    const __nv_bfloat16* __restrict__ k_idx_in,
    const __nv_bfloat16* __restrict__ w_idx_in,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_tilde_out,
    uint8_t* __restrict__ k_pool_fp8,
    float* __restrict__ k_pool_scale,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_page_tables,
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    constexpr float C_W = 0.04419417382415922f;
    const int idx = blockIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(idx) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(idx) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(idx) * 4 + warp) * 128)
        : (k_pool_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f));
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (warp < 4) w_tilde_out[idx * 4 + warp] = __bfloat162float(w_idx_in[idx * 4 + warp]) * scale * C_W;
        else          k_pool_scale[phys] = scale;
    }
}

__global__ void __launch_bounds__(128, 4) dsa_indexer_score_paged_batch_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_pool_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_page_tables,
    int max_pages_per_seq,
    int score_stride,
    int topk,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.y;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;
    const int pos_start = d_batch_pos[b];
    const int pos_t = pos_start + lt;
    if (pos_t + 1 <= topk) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;

    dsa_indexer_score_gridstride_impl<false>(
        q_fp8 + static_cast<size_t>(idx) * 512,
        w_tilde + idx * 4,
        k_pool_fp8, k_pool_scale,
        scores_out + static_cast<size_t>(idx) * score_stride,
        pos_start, pos_t, lt, 0u, pt);
}

__global__ void dsa_indexer_select_topk_batch_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_batch_pos,
    int score_stride,
    int topk,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) {
        if (tid == 0) topk_len[idx] = 0;
        return;
    }

    const int pos_start = d_batch_pos[b];
    const int seq_len = pos_start + lt + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(idx) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[idx] = seq_len;
        return;
    }

    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<false>(
        scores + static_cast<size_t>(idx) * score_stride, out_row,
        seq_len, topk, pos_start, 0u,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[idx] = topk;
}

template <bool FP8_KV>
__global__ void dsa_sparse_mqa_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [B * T_seq, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens]
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256]
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256]
    const int32_t* __restrict__ topk_indices,  // [B * T_seq, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [B * T_seq]
    const int32_t* __restrict__ d_batch_slots, // [B]
    const int32_t* __restrict__ d_page_tables, // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    __nv_bfloat16* __restrict__ O_out,         // [B * T_seq, 16, 256]
    int topk_stride,
    int T_seq) {

    const int idx = blockIdx.x;
    const int n_keys = topk_lens[idx];
    if (n_keys <= 0) return;

    const int b = idx / T_seq;
    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int h = threadIdx.x >> 5;

    __shared__ alignas(16) float4 sK4[16][64];
    __shared__ alignas(16) float4 sV4[16][64];
    __shared__ int32_t sIdx[16];

    dsa_sparse_mqa_impl<FP8_KV>(
        Q_in + (static_cast<size_t>(idx) * 16 + h) * 256,
        kv_fp8, K_bf16, V_bf16,
        topk_indices + static_cast<size_t>(idx) * topk_stride,
        n_keys,
        O_out + (static_cast<size_t>(idx) * 16 + h) * 256,
        pt, sK4, sV4, sIdx);
}

// Paged Prefill Tensor Core Sparse-MQA (used when page_table is non-identity during multi-slot/prefix prefill!)
template <bool FP8_KV>
__global__ void __launch_bounds__(128) dsa_sparse_mqa_tc16_paged_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens]
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256]
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256]
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    const int32_t* __restrict__ page_table,    // [max_pages]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T) {

    constexpr int HEAD_DIM = 256;
    constexpr int KV_STRIDE = 264;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    const int qtok = blockIdx.x;
    if (qtok >= T) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sQ[16][HEAD_DIM];
    __shared__ alignas(16) __nv_bfloat16 sKV[TILE_K][KV_STRIDE];
    __shared__ alignas(16) float         sS[16][TILE_K];
    __shared__ alignas(16) __nv_bfloat16 sP[16][TILE_K];
    __shared__ float sM[16], sL[16], sAlpha[16];
    __shared__ int32_t sIdx[TILE_K];

    auto pack2 = [](__nv_bfloat16 a, __nv_bfloat16 b) -> uint32_t {
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&a)) |
               (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b)) << 16);
    };
    auto mma = [](float& d0, float& d1, float& d2, float& d3,
                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
        (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
    };

    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_in + static_cast<size_t>(qtok) * 16 * HEAD_DIM);
    for (int i = tid; i < (16 * HEAD_DIM) / 8; i += 128) {
        uint4 qv = ld_nc_u4(q_u4 + i);
        uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w}, ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(&sQ[i >> 5][(i & 31) << 3]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (tid < 16) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int n_keys = topk_lens[qtok];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(qtok) * topk_stride;
    __syncthreads();

    auto load_kv_tile = [&](int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            for (int i = tid; i < TILE_K * (HEAD_DIM / 16); i += 128) {
                int ks = i >> 4, d = (i & 15) << 4;
                if (ks < tile_n) {
                    const Fp8KvRow528& row = kv_fp8[sIdx[ks]];
                    const float sc = load_v ? row.scale_v[d >> 7] : row.scale_k[d >> 7];
                    const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                    const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                    uint32_t out0[4], out1[4];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                        out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                        out1[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out1[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
                    reinterpret_cast<uint4*>(&sKV[ks][d])[0] = make_uint4(out0[0], out0[1], out0[2], out0[3]);
                    reinterpret_cast<uint4*>(&sKV[ks][d])[1] = make_uint4(out1[0], out1[1], out1[2], out1[3]);
                } else {
                    reinterpret_cast<uint4*>(&sKV[ks][d])[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(&sKV[ks][d])[1] = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            const __nv_bfloat16* src_base = load_v ? V_bf16 : K_bf16;
            for (int i = tid; i < TILE_K * (HEAD_DIM / 8); i += 128) {
                int ks = i >> 5, d = (i & 31) << 3;
                uint4 v = (ks < tile_n) ? ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(sIdx[ks]) * HEAD_DIM + d))
                                        : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sKV[ks][d]) = v;
            }
        }
    };

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);
        if (tid < tile_n) sIdx[tid] = kv_phys_pos(page_table, idx_row[base + tid]);
        __syncthreads();

        load_kv_tile(tile_n, false);
        __syncthreads();
        {
            const int n0 = warp_id * 8;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                mma(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            int c0 = n0 + 2 * t;
            sS[g    ][c0    ] = (c0     < tile_n) ? s0 : -INFINITY;
            sS[g    ][c0 + 1] = (c0 + 1 < tile_n) ? s1 : -INFINITY;
            sS[g + 8][c0    ] = (c0     < tile_n) ? s2 : -INFINITY;
            sS[g + 8][c0 + 1] = (c0 + 1 < tile_n) ? s3 : -INFINITY;
        }
        __syncthreads();

        for (int r = warp_id; r < 16; r += 4) {
            float val = (lane < tile_n) ? sS[r][lane] : -INFINITY;
            float rmax = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = sM[r], m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (lane < tile_n) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            sP[r][lane] = __float2bfloat16_rn(p);
            if (lane == 0) { sM[r] = m_new; sL[r] = sL[r] * alpha + psum; sAlpha[r] = alpha; }
        }
        __syncthreads();

        {
            const float a_r0 = sAlpha[g], a_r1 = sAlpha[g + 8];
#pragma unroll
            for (int in = 0; in < 8; ++in) {
                accO[in][0] *= a_r0; accO[in][1] *= a_r0;
                accO[in][2] *= a_r1; accO[in][3] *= a_r1;
            }
        }
        load_kv_tile(tile_n, true);
        __syncthreads();
        {
            const int v_base = warp_id * 64;
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = pack2(sKV[k0 + 2 * t    ][vc], sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = pack2(sKV[k0 + 8 + 2 * t][vc], sKV[k0 + 8 + 2 * t + 1][vc]);
                    mma(accO[in][0], accO[in][1], accO[in][2], accO[in][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (sL[g    ] > 0.0f) ? (1.0f / sL[g    ]) : 0.0f;
    const float inv1 = (sL[g + 8] > 0.0f) ? (1.0f / sL[g + 8]) : 0.0f;
    const int v_base = warp_id * 64;
    __nv_bfloat16* o0 = O_out + (static_cast<size_t>(qtok) * 16 + g    ) * HEAD_DIM;
    __nv_bfloat16* o1 = O_out + (static_cast<size_t>(qtok) * 16 + g + 8) * HEAD_DIM;
#pragma unroll
    for (int in = 0; in < 8; ++in) {
        int c0 = v_base + in * 8 + 2 * t;
        o0[c0    ] = __float2bfloat16_rn(accO[in][0] * inv0);
        o0[c0 + 1] = __float2bfloat16_rn(accO[in][1] * inv0);
        o1[c0    ] = __float2bfloat16_rn(accO[in][2] * inv1);
        o1[c0 + 1] = __float2bfloat16_rn(accO[in][3] * inv1);
    }
}

// ============================================================================
// World-First Speculative Tree Verification for NoPE Sparse-DSA (0.0000 KL!)
//   `packed_anc_masks`: 8 bits per tree node t (t in 0..7); bit j == 1 iff node j
//   is an ancestor of node t (including t itself).
//   For 6-node tree (0->1->2->3, 0->4->5): packed_anc_masks = 0x000031110F070301ULL.
//   Since DSA is NoPE, dsa_sparse_mqa_kernel<FP8_KV> needs ZERO changes!
// ============================================================================
__global__ void __launch_bounds__(128, 4) dsa_indexer_score_tree_dpos_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    uint64_t packed_anc_masks,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_start = *d_pos_start;
    const uint32_t mask_t = static_cast<uint32_t>((packed_anc_masks >> (t * 8)) & 0xFFu);
    if (pos_start + __popc(mask_t) <= topk) return;

    const int pos_t = pos_start + t;
    dsa_indexer_score_gridstride_impl<true>(
        q_fp8 + static_cast<size_t>(t) * 512,
        w_tilde + t * 4,
        k_cache_fp8, k_cache_scale,
        scores_out + static_cast<size_t>(t) * score_stride,
        pos_start, pos_t, t, mask_t, page_table);
}

__global__ void dsa_indexer_select_topk_tree_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    uint64_t packed_anc_masks) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const uint32_t mask_t = static_cast<uint32_t>((packed_anc_masks >> (t * 8)) & 0xFFu);
    const int valid_cnt = pos_start + __popc(mask_t);
    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (valid_cnt <= topk) {
        for (int i = tid; i < pos_start; i += blockDim.x) out_row[i] = i;
        if (tid == 0) {
            int w = pos_start;
            uint32_t m = mask_t;
            while (m != 0u) {
                int bit = __ffs(static_cast<int>(m)) - 1;
                m &= (m - 1u);
                out_row[w++] = pos_start + bit;
            }
            topk_len[t] = valid_cnt;
        }
        return;
    }

    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<true>(
        scores + static_cast<size_t>(t) * score_stride, out_row,
        seq_len, topk, pos_start, mask_t,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[t] = topk;
}

// Post-Verify Alt-Branch KV + Indexer K Compaction (Grid = n_copy, Block = 256)
// Copies n_copy (1 or 2) rows from pos_start + src_off + j -> pos_start + dst_off + j
// (Requires dst_off + n_copy <= src_off so source & destination ranges are disjoint!).
template <bool FP8_KV>
__global__ void dsa_kv_compact_alt_kernel(
    Fp8KvRow528* __restrict__ kv_fp8,
    __nv_bfloat16* __restrict__ k_bf16,
    __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ idx_k_fp8,
    float* __restrict__ idx_k_scale,
    int pos_start,
    int src_off,
    int dst_off,
    int n_copy,
    const int32_t* __restrict__ page_table = nullptr) {

    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= n_copy) return;

    const int phys_src = kv_phys_pos(page_table, pos_start + src_off + j);
    const int phys_dst = kv_phys_pos(page_table, pos_start + dst_off + j);

    if constexpr (FP8_KV) {
        static_assert(sizeof(Fp8KvRow528) == 528, "Fp8KvRow528 must be 528 bytes (132 uint32)");
        if (tid < 132) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&kv_fp8[phys_src]);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(&kv_fp8[phys_dst]);
            d32[tid] = s32[tid];
        }
    } else {
        if (tid < 256) {
            k_bf16[static_cast<size_t>(phys_dst) * 256 + tid] = k_bf16[static_cast<size_t>(phys_src) * 256 + tid];
            v_bf16[static_cast<size_t>(phys_dst) * 256 + tid] = v_bf16[static_cast<size_t>(phys_src) * 256 + tid];
        }
    }
    if (tid < 128) {
        idx_k_fp8[static_cast<size_t>(phys_dst) * 128 + tid] = idx_k_fp8[static_cast<size_t>(phys_src) * 128 + tid];
    }
    if (tid == 0) {
        idx_k_scale[phys_dst] = idx_k_scale[phys_src];
    }
}

// ============================================================================
// V9 Wave A2: Device-Pointer Tree-Mask DSA Overloads (1-Graph CUDA 13 IF/ELSE)
//   Reads `const uint64_t* d_packed_anc_masks` from device memory so ONE
//   captured trunk graph handles BOTH Chain (*d_packed_anc_masks == 0ULL or
//   causal mask) AND arbitrary Tree topologies (T <= 8) with ZERO trunk dup!
// ============================================================================
__device__ __forceinline__ uint32_t dsa_load_tree_mask_t(
    const uint64_t* __restrict__ d_packed_anc_masks, int t) {
    if (d_packed_anc_masks == nullptr) {
        return (1u << (t + 1)) - 1u;
    }
    const uint64_t packed = *d_packed_anc_masks;
    if (packed == 0ULL) {
        return (1u << (t + 1)) - 1u;
    }
    return static_cast<uint32_t>((packed >> (t * 8)) & 0xFFu);
}

__global__ void __launch_bounds__(128, 4) dsa_indexer_score_tree_dpos_devmask_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    const uint64_t* __restrict__ d_packed_anc_masks,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_start = *d_pos_start;
    const uint32_t mask_t = dsa_load_tree_mask_t(d_packed_anc_masks, t);
    if (pos_start + __popc(mask_t) <= topk) return;

    const int pos_t = pos_start + t;
    dsa_indexer_score_gridstride_impl<true>(
        q_fp8 + static_cast<size_t>(t) * 512,
        w_tilde + t * 4,
        k_cache_fp8, k_cache_scale,
        scores_out + static_cast<size_t>(t) * score_stride,
        pos_start, pos_t, t, mask_t, page_table);
}

__global__ void dsa_indexer_select_topk_tree_dpos_devmask_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    const uint64_t* __restrict__ d_packed_anc_masks) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const uint32_t mask_t = dsa_load_tree_mask_t(d_packed_anc_masks, t);
    const int valid_cnt = pos_start + __popc(mask_t);
    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (valid_cnt <= topk) {
        for (int i = tid; i < pos_start; i += blockDim.x) out_row[i] = i;
        if (tid == 0) {
            int w = pos_start;
            uint32_t m = mask_t;
            while (m != 0u) {
                int bit = __ffs(static_cast<int>(m)) - 1;
                m &= (m - 1u);
                out_row[w++] = pos_start + bit;
            }
            topk_len[t] = valid_cnt;
        }
        return;
    }

    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ int warp_cnt[2][8];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t p0_count;
    __shared__ uint32_t cand_cnt;
    __shared__ int remaining;

    dsa_select_topk_impl<true>(
        scores + static_cast<size_t>(t) * score_stride, out_row,
        seq_len, topk, pos_start, mask_t,
        s_keys, hist, warp_sums, warp_cnt, prefix_val, p0_count, cand_cnt, remaining);
    if (tid == 0) topk_len[t] = topk;
}

// Host launcher: Device-pointer tree-mask DSA (Indexer Score + Top-K + optional Sparse-MQA).
// Passing Q_in == nullptr or O_out == nullptr runs only Indexer Score + Top-K (e.g. for Split-K MQA).
template <bool FP8_KV = true>
inline cudaError_t launch_dsa_tree_mqa_devmask(
    const uint8_t*       q_idx_fp8,          // [T, 4, 128] FP8
    const float*         w_tilde,            // [T, 4] FP32
    const uint8_t*       idx_k_cache_fp8,    // [pool_tokens, 128] FP8
    const float*         idx_k_cache_scale,  // [pool_tokens] FP32
    float*               scores_scratch,     // [T, score_stride] FP32
    int32_t*             topk_indices,       // [T, topk]
    int32_t*             topk_lens,          // [T]
    const __nv_bfloat16* Q_in,               // [T, 16, 256] BF16 (nullable to skip MQA stage)
    const Fp8KvRow528*   kv_fp8,             // [pool_tokens] (if FP8_KV)
    const __nv_bfloat16* K_bf16,             // [pool_tokens, 256] (if !FP8_KV)
    const __nv_bfloat16* V_bf16,             // [pool_tokens, 256] (if !FP8_KV)
    __nv_bfloat16*       O_out,              // [T, 16, 256] BF16 (nullable to skip MQA stage)
    const int32_t*       d_pos_start,        // [1] device KV start pos
    const uint64_t*      d_packed_anc_masks, // [1] device 8-bit/node ancestor mask (0ULL => causal chain)
    int                  score_stride,
    int                  topk,
    int                  T,
    const int32_t*       page_table = nullptr,
    cudaStream_t         stream = nullptr) {

    if (T <= 0) return cudaSuccess;
    dsa_indexer_score_tree_dpos_devmask_kernel<<<dim3(128u, static_cast<uint32_t>(T)), 128u, 0, stream>>>(
        q_idx_fp8, w_tilde, idx_k_cache_fp8, idx_k_cache_scale,
        scores_scratch, d_pos_start, score_stride, topk, T, d_packed_anc_masks, page_table);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dsa_indexer_select_topk_tree_dpos_devmask_kernel<<<static_cast<uint32_t>(T), 256u, 0, stream>>>(
        scores_scratch, topk_indices, topk_lens, d_pos_start, score_stride, topk, T, d_packed_anc_masks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (Q_in != nullptr && O_out != nullptr) {
        dsa_sparse_mqa_kernel<FP8_KV><<<static_cast<uint32_t>(T), 512u, 0, stream>>>(
            Q_in, kv_fp8, K_bf16, V_bf16, topk_indices, topk_lens, O_out, topk, T, page_table);
        err = cudaGetLastError();
    }
    return err;
}

inline cudaError_t launch_dsa_tree_mqa_devmask(
    bool                 fp8_kv,
    const uint8_t*       q_idx_fp8,
    const float*         w_tilde,
    const uint8_t*       idx_k_cache_fp8,
    const float*         idx_k_cache_scale,
    float*               scores_scratch,
    int32_t*             topk_indices,
    int32_t*             topk_lens,
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528*   kv_fp8,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    __nv_bfloat16*       O_out,
    const int32_t*       d_pos_start,
    const uint64_t*      d_packed_anc_masks,
    int                  score_stride,
    int                  topk,
    int                  T,
    const int32_t*       page_table = nullptr,
    cudaStream_t         stream = nullptr) {
    if (fp8_kv) {
        return launch_dsa_tree_mqa_devmask<true>(
            q_idx_fp8, w_tilde, idx_k_cache_fp8, idx_k_cache_scale,
            scores_scratch, topk_indices, topk_lens,
            Q_in, kv_fp8, K_bf16, V_bf16, O_out,
            d_pos_start, d_packed_anc_masks, score_stride, topk, T, page_table, stream);
    }
    return launch_dsa_tree_mqa_devmask<false>(
        q_idx_fp8, w_tilde, idx_k_cache_fp8, idx_k_cache_scale,
        scores_scratch, topk_indices, topk_lens,
        Q_in, kv_fp8, K_bf16, V_bf16, O_out,
        d_pos_start, d_packed_anc_masks, score_stride, topk, T, page_table, stream);
}

} // namespace chonk::kernels
