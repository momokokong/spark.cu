#pragma once

// Single-kernel 8-layer Trunk (FP8 KV) + 1-layer MTP (BF16 KV) Sparse-MQA (DSA)
// + 4-head FP8 Lightning Indexer for sm_121a (GB10).
// Exact SPEC.md §4.3 & §5.4 math:
//   - 16 Q heads, 1 KV head, head_dim = 256, NoPE, scale = 1/sqrt(256) = 0.0625f
//   - Trunk KV cache: 528-byte fp8_ds_mla row ([K_fp8(256) | V_fp8(256) | sk0 | sk1 | sv0 | sv1])
//   - MTP KV cache: BF16 ([K(256) | V(256)])
//   - Indexer: 4 heads, dim = 128, topk = 2048, upward power-of-2 FP32 scales, c_w = 1/sqrt(512)

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <cstdio>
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
    const __nv_bfloat16* __restrict__ K_in, // [T, 256] (or qkv_base [T, qkv_stride] when qkv_stride > 0)
    const __nv_bfloat16* __restrict__ V_in, // [T, 256] (unused when qkv_stride > 0)
    Fp8KvRow528* __restrict__ kv_cache,     // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    int qkv_stride = 0) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31

    // Each warp handles 128 elements (4 elements per lane)!
    const bool is_v = (warp >= 2);
    const int grp = warp & 1; // 0: [0..127], 1: [128..255]
    const __nv_bfloat16* src = (qkv_stride > 0)
        ? (K_in + static_cast<size_t>(t) * static_cast<size_t>(qkv_stride) + (is_v ? 4352 : 4096) + grp * 128)
        : ((is_v ? V_in : K_in) + static_cast<size_t>(t) * 256 + grp * 128);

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

inline void launch_dsa_kv_write_fp8_strided(
    const __nv_bfloat16* qkv_base,
    Fp8KvRow528* kv_cache,
    int pos_start,
    int T,
    int qkv_stride = 4608,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    dsa_kv_write_fp8_kernel<<<T, 128, 0, stream>>>(
        qkv_base, nullptr, kv_cache, pos_start, T, page_table, qkv_stride);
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

// Warp-aggregated SMEM histogram helpers (used by prefill fast-select)
__device__ __forceinline__ void dsa_warp_hist_add_sync(uint32_t* hist, uint32_t bin, bool valid, int lane) {
    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
    if (!valid) return;
    const uint32_t peers = __match_any_sync(vmask, bin);
    if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
    }
}

__device__ __forceinline__ void dsa_warp_append_u32_sync(
    uint32_t* dst, uint32_t& cnt, uint32_t cap, uint32_t val, bool valid, int lane) {
    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
    if (!valid) return;
    const int leader = __ffs(static_cast<int>(vmask)) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(&cnt, static_cast<uint32_t>(__popc(vmask)));
    base = __shfl_sync(vmask, base, leader);
    const uint32_t slot = base + static_cast<uint32_t>(__popc(vmask & ((1u << lane) - 1u)));
    if (slot < cap) dst[slot] = val;
}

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

__global__ void __launch_bounds__(256, 2) dsa_indexer_select_topk_kernel(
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

    __shared__ alignas(16) uint32_t s_keys[8192];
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

    __shared__ alignas(16) uint32_t s_keys[4096];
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

// ============================================================================
// 4e. Two-Level Exact Top-K (block-bound shortlist) for long prefill rows.
//
//     The score kernel publishes a per-(row, 4096-key-block) score maximum as a side
//     channel (see dsa_indexer_score_tc_prefill_kernel). This kernel walks the blocks in
//     descending bound order and only re-reads blocks that can still contain a top-k
//     member under the exact tie rule "higher score wins, equal score prefers the smaller
//     index" — the same rule the 3-pass radix selector implements (emit_pass writes keys
//     > thresh first, then keys == thresh, both in ascending index order):
//
//       scan block b  iff  bound[b] > worst_key
//                       || (bound[b] == worst_key && b * 4096 <= worst_idx)
//
//     where (worst_key, worst_idx) is the current k-th best. A block whose bound is
//     strictly below the k-th best cannot contain a top-k member, so it is skipped
//     without touching DRAM. Ties at the bound force a scan (rare, still exact).
//
//     Output layout matches dsa_indexer_select_topk_kernel bit-for-bit:
//     [keys > thresh by ascending index] ++ [keys == thresh by ascending index].
//     The candidate order is maintained as packed (ordered_key, index) u64 pairs sorted
//     "descending key, ascending index on ties".
// ============================================================================
constexpr int kIdxTopkMax = 2048;
constexpr int kIdxSelBlockKeys = 4096;
constexpr int kIdxSelMaxBlocks = 256; // 256 * 4096 = 1M keys
constexpr int kIdxShortlistMinLen = 8192; // shortlist is only worth it above two 4096-blocks

__device__ __forceinline__ uint64_t tp_pack(uint32_t key, uint32_t idx) {
    return (static_cast<uint64_t>(key) << 32) | idx;
}
__device__ __forceinline__ uint32_t tp_key(uint64_t p) { return static_cast<uint32_t>(p >> 32); }
__device__ __forceinline__ uint32_t tp_idx(uint64_t p) { return static_cast<uint32_t>(p); }

// Strict "a sorts before b": higher ordered key first; equal key -> smaller index first.
__device__ __forceinline__ bool tp_before(uint64_t a, uint64_t b) {
    const uint32_t ka = tp_key(a), kb = tp_key(b);
    return (ka != kb) ? (ka > kb) : (tp_idx(a) < tp_idx(b));
}

struct TpDesc {
    __device__ __forceinline__ bool operator()(uint64_t a, uint64_t b) const { return tp_before(a, b); }
};
struct U64Asc {
    __device__ __forceinline__ bool operator()(uint64_t a, uint64_t b) const { return a < b; }
};

// In-place bitonic sort of n (power-of-two) u64 elements; nthreads = blockDim.x.
template <class Cmp>
__device__ __forceinline__ void bitonic_sort_u64(uint64_t* a, int n, Cmp cmp, int tid, int nthreads) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += nthreads) {
                const int l = i ^ j;
                if (l > i) {
                    const bool want_asc = ((i & k) == 0);
                    const uint64_t x = a[i], y = a[l];
                    const bool swap_needed = want_asc ? cmp(y, x) : cmp(x, y);
                    if (swap_needed) { a[i] = y; a[l] = x; }
                }
            }
            __syncthreads();
        }
    }
}

// Fast warp-accelerated in-place ascending bitonic sort of n (power-of-two, 2..2048) u32 elements.
// Uses intra-warp __shfl_xor_sync for all j <= 16 stages (28 __syncthreads__ vs 66 for n=2048)
// and 100% active threads on j >= 32 SMEM stages! Requires blockDim.x == 256.
__device__ __forceinline__ void bitonic_sort_u32_fast(uint32_t* a, int n, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (n <= 1) return;
    if (n < 32) {
        if (warp == 0) {
            uint32_t v = (lane < n) ? a[lane] : 0xFFFFFFFFu;
            for (int k = 2; k <= n; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                    const bool want_asc = ((lane & k) == 0);
                    const bool take_max = ((lane & j) != 0) ^ (!want_asc);
                    v = take_max ? max(v, other) : min(v, other);
                }
            }
            if (lane < n) a[lane] = v;
        }
        __syncthreads();
        return;
    }

    const int n_blks = n >> 5;
    // Stages k = 2, 4, 8, 16, 32: 100% intra-warp in registers (0 __syncthreads__!)
    for (int blk = warp; blk < n_blks; blk += 8) {
        uint32_t v = a[(blk << 5) + lane];
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool want_asc = (k < 32) ? ((lane & k) == 0) : ((blk & 1) == 0);
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                const bool take_max = ((lane & j) != 0) ^ (!want_asc);
                v = take_max ? max(v, other) : min(v, other);
            }
        }
        a[(blk << 5) + lane] = v;
    }
    __syncthreads();

    // Stages k = 64 .. n: SMEM stages for j >= 32, then 100% intra-warp finish for j = 16..1!
    for (int k = 64; k <= n; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int mask_lo = j - 1;
            for (int i = tid; i < (n >> 1); i += 256) {
                const int lo = ((i & ~mask_lo) << 1) | (i & mask_lo);
                const int hi = lo + j;
                const bool want_asc = ((lo & k) == 0);
                const uint32_t x = a[lo], y = a[hi];
                if (want_asc ? (y < x) : (x < y)) {
                    a[lo] = y;
                    a[hi] = x;
                }
            }
            __syncthreads();
        }
        for (int blk = warp; blk < n_blks; blk += 8) {
            uint32_t v = a[(blk << 5) + lane];
            const bool want_asc = (((blk << 5) & k) == 0);
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                const bool take_max = ((lane & j) != 0) ^ (!want_asc);
                v = take_max ? max(v, other) : min(v, other);
            }
            a[(blk << 5) + lane] = v;
        }
        __syncthreads();
    }
}

// Exact top-k of n distinct packed (key<<32 | idx) pairs under (key desc, idx asc).
// Fast 3-pass (11+11+10 bit) radix on 32-bit key using warp-aggregated SMEM histogram +
// parallel warp-scan, optional tie-only 3-pass index radix ONLY when count(key == thresh) > needed,
// and compact 32-bit warp-accelerated bitonic output aliasing hist_and_sel[2048] (8 KiB total!).
// Output layout matches dsa_indexer_select_topk_kernel bit-for-bit:
//   [key > thresh ascending by idx] ++ [key == thresh (smallest needed idx) ascending by idx].
// Returns false without touching out_row if n/topk are out of range or duplicate boundary indices exist.
__device__ __forceinline__ bool select_topk_pairs_desc(
    const uint64_t* __restrict__ a, int n, int32_t* out_row, int topk,
    int tid, int nthreads, uint32_t* hist_and_sel, uint32_t* warp_sums) {

    (void)nthreads;
    constexpr int kSelCap = kIdxTopkMax;
    if (topk <= 0 || topk > kSelCap || n < topk) return false;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_round = (n + 255) & ~255;

    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_chosen_c;
    __shared__ int sh_remaining;
    __shared__ uint32_t sh_cnt;

    auto scan_hist_2048 = [&](int shift) {
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist_and_sel[b_hi - i];

        uint32_t w_incl = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) warp_sums[warp] = w_incl;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = warp_sums[w];
                warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(sh_remaining);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = hist_and_sel[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
            }
            sh_remaining = static_cast<int>(rem_cur);
            sh_prefix |= (static_cast<uint32_t>(chosen) << shift);
            sh_chosen_c = chosen_c;
        }
        __syncthreads();
    };

    // 1. 3-pass (11+11+10 bit) radix select on 32-bit key (descending), with direct atomicAdd
    //    for sparse buckets and unique-key Pass 2 short-circuit!
    if (tid == 0) { sh_prefix = 0u; sh_chosen_c = 0u; sh_remaining = topk; }
    for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n_round; i += 256) {
        const bool ok = (i < n);
        const uint32_t key = ok ? tp_key(a[i]) : 0u;
        dsa_warp_hist_add_sync(hist_and_sel, key >> 21, ok, lane);
    }
    __syncthreads();
    scan_hist_2048(21);

    if (sh_chosen_c == 1u && sh_remaining == 1) {
        const uint32_t pfx = sh_prefix;
        for (int i = tid; i < n; i += 256) {
            const uint32_t key = tp_key(a[i]);
            if ((key & 0xFFE00000u) == pfx) sh_prefix = key;
        }
        __syncthreads();
    } else {
        const uint32_t p0_c = sh_chosen_c;
        for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
        __syncthreads();
        {
            const uint32_t pfx = sh_prefix;
            if (p0_c <= 1024u) {
                for (int i = tid; i < n; i += 256) {
                    const uint32_t key = tp_key(a[i]);
                    if ((key & 0xFFE00000u) == pfx) atomicAdd(&hist_and_sel[(key >> 10) & 0x7FFu], 1u);
                }
            } else {
                for (int i = tid; i < n_round; i += 256) {
                    const bool ok = (i < n);
                    const uint32_t key = ok ? tp_key(a[i]) : 0u;
                    dsa_warp_hist_add_sync(hist_and_sel, (key >> 10) & 0x7FFu, ok && ((key & 0xFFE00000u) == pfx), lane);
                }
            }
        }
        __syncthreads();
        scan_hist_2048(10);

        if (sh_chosen_c == 1u && sh_remaining == 1) {
            const uint32_t pfx = sh_prefix;
            for (int i = tid; i < n; i += 256) {
                const uint32_t key = tp_key(a[i]);
                if ((key & 0xFFFFFC00u) == pfx) sh_prefix = key;
            }
            __syncthreads();
        } else {
            const uint32_t p1_c = sh_chosen_c;
            for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
            __syncthreads();
            {
                const uint32_t pfx = sh_prefix;
                if (p1_c <= 512u) {
                    for (int i = tid; i < n; i += 256) {
                        const uint32_t key = tp_key(a[i]);
                        if ((key & 0xFFFFFC00u) == pfx) atomicAdd(&hist_and_sel[key & 0x3FFu], 1u);
                    }
                } else {
                    for (int i = tid; i < n_round; i += 256) {
                        const bool ok = (i < n);
                        const uint32_t key = ok ? tp_key(a[i]) : 0u;
                        dsa_warp_hist_add_sync(hist_and_sel, key & 0x3FFu, ok && ((key & 0xFFFFFC00u) == pfx), lane);
                    }
                }
            }
            __syncthreads();
            scan_hist_2048(0);
        }
    }

    const uint32_t thresh = sh_prefix;
    const int needed = sh_remaining;
    const uint32_t eq_count = sh_chosen_c;
    if (needed <= 0 || needed > topk) return false;
    const int n_gt = topk - needed;
    const bool has_ties = (eq_count > static_cast<uint32_t>(needed));

    // 2. Tie-only index selection: ONLY when count(key == thresh) > needed!
    //    Finds the `needed`-th smallest idx among key == thresh by descending radix on ~idx.
    uint32_t thresh_idx = 0xFFFFFFFFu;
    if (has_ties) {
        if (tid == 0) { sh_prefix = 0u; sh_chosen_c = 0u; sh_remaining = needed; }
        for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_round; i += 256) {
            const bool ok = (i < n) && (tp_key(a[i]) == thresh);
            const uint32_t inv_idx = ok ? (~tp_idx(a[i])) : 0u;
            dsa_warp_hist_add_sync(hist_and_sel, inv_idx >> 21, ok, lane);
        }
        __syncthreads();
        scan_hist_2048(21);

        for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
        __syncthreads();
        {
            const uint32_t pfx = sh_prefix;
            for (int i = tid; i < n_round; i += 256) {
                const bool ok = (i < n) && (tp_key(a[i]) == thresh);
                const uint32_t inv_idx = ok ? (~tp_idx(a[i])) : 0u;
                dsa_warp_hist_add_sync(hist_and_sel, (inv_idx >> 10) & 0x7FFu, ok && ((inv_idx & 0xFFE00000u) == pfx), lane);
            }
        }
        __syncthreads();
        scan_hist_2048(10);

        for (int i = tid; i < 2048; i += 256) hist_and_sel[i] = 0u;
        __syncthreads();
        {
            const uint32_t pfx = sh_prefix;
            for (int i = tid; i < n_round; i += 256) {
                const bool ok = (i < n) && (tp_key(a[i]) == thresh);
                const uint32_t inv_idx = ok ? (~tp_idx(a[i])) : 0u;
                dsa_warp_hist_add_sync(hist_and_sel, inv_idx & 0x3FFu, ok && ((inv_idx & 0xFFFFFC00u) == pfx), lane);
            }
        }
        __syncthreads();
        scan_hist_2048(0);

        // Distinct-index guard: if multiple duplicates tie at (thresh, thresh_idx), reject cleanly before writing out_row.
        if (sh_chosen_c != static_cast<uint32_t>(sh_remaining)) return false;
        thresh_idx = ~sh_prefix;
    }

    // 3. Compact & emit exact layout: [key > thresh ascending by idx] ++ [key == thresh ascending by idx].
    //    Reuses hist_and_sel[2048] (now free!) as 32-bit index scratch.
    auto next_pow2 = [](int v) -> int {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    };

    if (n_gt > 0) {
        if (tid == 0) sh_cnt = 0u;
        __syncthreads();
        for (int i = tid; i < n_round; i += 256) {
            const bool hit = (i < n) && (tp_key(a[i]) > thresh);
            const uint32_t idx = hit ? tp_idx(a[i]) : 0u;
            dsa_warp_append_u32_sync(hist_and_sel, sh_cnt, static_cast<uint32_t>(n_gt), idx, hit, lane);
        }
        __syncthreads();
        if (n_gt == 1) {
            if (tid == 0) out_row[0] = static_cast<int32_t>(hist_and_sel[0]);
        } else {
            const int n_pow2 = next_pow2(n_gt);
            for (int i = n_gt + tid; i < n_pow2; i += 256) hist_and_sel[i] = 0xFFFFFFFFu;
            __syncthreads();
            bitonic_sort_u32_fast(hist_and_sel, n_pow2, tid);
            for (int i = tid; i < n_gt; i += 256) out_row[i] = static_cast<int32_t>(hist_and_sel[i]);
        }
        __syncthreads();
    }

    // Emit key == thresh (guaranteed needed >= 1)
    if (tid == 0) sh_cnt = 0u;
    __syncthreads();
    for (int i = tid; i < n_round; i += 256) {
        const bool hit = (i < n) && (tp_key(a[i]) == thresh) && (!has_ties || (tp_idx(a[i]) <= thresh_idx));
        const uint32_t idx = hit ? tp_idx(a[i]) : 0u;
        dsa_warp_append_u32_sync(hist_and_sel, sh_cnt, static_cast<uint32_t>(needed), idx, hit, lane);
    }
    __syncthreads();
    if (needed == 1) {
        if (tid == 0) out_row[n_gt] = static_cast<int32_t>(hist_and_sel[0]);
    } else {
        const int n_pow2 = next_pow2(needed);
        for (int i = needed + tid; i < n_pow2; i += 256) hist_and_sel[i] = 0xFFFFFFFFu;
        __syncthreads();
        bitonic_sort_u32_fast(hist_and_sel, n_pow2, tid);
        for (int i = tid; i < needed; i += 256) out_row[n_gt + i] = static_cast<int32_t>(hist_and_sel[i]);
    }
    __syncthreads();
    return true;
}


__global__ void __launch_bounds__(256) dsa_indexer_select_topk_shortlist_kernel(
    const float* __restrict__ scores,     // [T, score_stride]
    const float* __restrict__ block_max,  // [T, bm_stride] per-4096-key score maxima
    int bm_stride,
    int32_t* __restrict__ topk_out,       // [T, topk]
    int32_t* __restrict__ topk_len,       // [T]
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

    constexpr int kMaxTopk = kIdxTopkMax;
    constexpr int kBlockKeys = kIdxSelBlockKeys;
    constexpr int kMaxBlocks = kIdxSelMaxBlocks;

    // Static shared memory: 51,216 bytes (~50 KiB): cand(16 KiB) + blk(32 KiB) + border(2 KiB).
    // CUDA 13 allows static >48 KiB only on architecture-specific 'a' targets
    // (sm_90a/100a/103a/110a/120a/121a); generic sm_75..sm_110 targets fail ptxas.
    __shared__ uint64_t cand[kMaxTopk];
    __shared__ uint64_t blk[kBlockKeys];
    __shared__ uint64_t border[kMaxBlocks];

    const int n_blocks = (seq_len + kBlockKeys - 1) / kBlockKeys;
    // Unreachable in production: cfg_.dsa.topk = 2048 and max_seq_len <= 1M.
    if (topk > kMaxTopk || n_blocks > kMaxBlocks) {
        if (tid == 0) {
            topk_len[t] = 0;
            printf("dsa_indexer_select_topk_shortlist_kernel: row %d unsupported (topk=%d, n_blocks=%d, "
                   "limits 2048 / 256); emitting an empty selection\n",
                   t, topk, n_blocks);
        }
        return;
    }
    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    const float* brow = block_max + static_cast<size_t>(t) * bm_stride;
    const uint64_t pad = tp_pack(0u, 0xffffffffu); // strictly worse than any real pair

    // 1. Block bounds -> walk order (bound desc, block id asc). Inactive slots sort last.
    for (int b = tid; b < kMaxBlocks; b += blockDim.x) {
        border[b] = (b < n_blocks)
            ? tp_pack(float_to_ordered_u32(brow[b]), static_cast<uint32_t>(b))
            : tp_pack(0u, 0x7fffffffu);
    }
    __syncthreads();
    bitonic_sort_u64(border, kMaxBlocks, TpDesc{}, tid, blockDim.x);
    __syncthreads();

    // 2. Walk blocks; scan only those that can still hold a top-k member.
    __shared__ int cand_n;
    if (tid == 0) cand_n = 0;
    __syncthreads();
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int b = static_cast<int>(tp_idx(border[bi]));
        const uint32_t bk = tp_key(border[bi]);
        if (cand_n >= topk) {
            const uint64_t w = cand[topk - 1];
            const bool scan = (bk > tp_key(w)) ||
                              (bk == tp_key(w) && static_cast<uint32_t>(b * kBlockKeys) <= tp_idx(w));
            if (!scan) break;
        }
        const int b0 = b * kBlockKeys;
        const int blk_n = min(kBlockKeys, seq_len - b0);
        for (int j = tid; j < kBlockKeys; j += blockDim.x) {
            blk[j] = (j < blk_n)
                ? tp_pack(float_to_ordered_u32(srow[b0 + j]), static_cast<uint32_t>(b0 + j))
                : pad;
        }
        __syncthreads();
        // Block's own top min(topk, blk_n) land at blk[0..]; the rest can never enter the
        // union's top-k (the block alone already has 2048 elements ahead of them).
        bitonic_sort_u64(blk, kBlockKeys, TpDesc{}, tid, blockDim.x);
        __syncthreads();
        // Merge: replace the block's tail half with the running candidates and re-sort.
        // Union top-k is a subset of (block top-2048) U cand.
        for (int i = tid; i < kMaxTopk; i += blockDim.x) {
            blk[kMaxTopk + i] = (i < cand_n) ? cand[i] : pad;
        }
        __syncthreads();
        bitonic_sort_u64(blk, kBlockKeys, TpDesc{}, tid, blockDim.x);
        __syncthreads();
        {
            const int new_n = min(topk, cand_n + min(topk, blk_n));
            for (int i = tid; i < new_n; i += blockDim.x) cand[i] = blk[i];
            __syncthreads();
            if (tid == 0) cand_n = new_n;
        }
        __syncthreads();
    }

    // 3. Emit in the radix selector's layout: [key > thresh by idx asc] ++ [key == thresh
    //    by idx asc]. Pack (group, idx) and sort ascending; pads sort last.
    {
        const uint32_t thresh = tp_key(cand[topk - 1]);
        for (int i = tid; i < kMaxTopk; i += blockDim.x) {
            if (i < topk) {
                const uint64_t p = cand[i];
                const uint32_t g = (tp_key(p) == thresh) ? 1u : 0u;
                blk[i] = (static_cast<uint64_t>(g) << 32) | tp_idx(p);
            } else {
                blk[i] = (static_cast<uint64_t>(1u) << 32) | 0xffffffffu;
            }
        }
        __syncthreads();
        bitonic_sort_u64(blk, kMaxTopk, U64Asc{}, tid, blockDim.x);
        __syncthreads();
        for (int i = tid; i < topk; i += blockDim.x) out_row[i] = static_cast<int32_t>(tp_idx(blk[i]));
        if (tid == 0) topk_len[t] = topk;
    }
}

// Fill helper for the top-k block-bound side channel: the floor must be a true -FLT_MAX so
// atomic_maxf lifts it to the real block maxima (a higher floor would overestimate negative
// blocks and defeat the shortlist pruning).
__global__ void dsa_fill_float_kernel(float* __restrict__ p, int n, float v) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = v;
}
inline void launch_dsa_fill_float(float* p, int n, float v, cudaStream_t stream = 0) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096;
    dsa_fill_float_kernel<<<blocks, 256, 0, stream>>>(p, n, v);
}

// ============================================================================
// 4f. 8-Warp (256t) float4 2-Pass Histogram Exact Top-2048 Selector (Wave 5B!)
//
//     - 23.6 KiB static SMEM -> GUARANTEED 4 CTAs/SM (1024 threads/SM) on GB10!
//     - Zero sample bitonic sort, zero 41 KiB SMEM occupancy cliff, zero unaggregated
//       atomic bank conflicts on ReLU-zero / tie-heavy rows!
//     - Aligned 128-bit float4 loads (even when score_stride is not a multiple of 4!),
//       with warp-level __match_any_sync + 4-way same-bin coalescing (128x fewer SMEM
//       atomics on 0.0f / tie blocks!).
//     - Pass 1: 11-bit coarse histogram (ord >> 21) -> exact p0_bin, gt0_count, rem1.
//     - Pass 2: collects all (key >> 21) > p0_bin into s_gt_idx[0..2047] AND:
//         * Fast path (p0_count <= 1920, >95% of rows): caches all p0_bin (key, idx)
//           pairs in SMEM and finishes exact 21-bit selection + tie-break in SMEM via
//           512B 128-bin (3x7-bit) single-warp-scanned radix -> STRICTLY 2 DRAM PASSES!
//         * Overflow path (p0_count > 1920): builds 11-bit sub-histogram (bits 20..10)
//           + tracks min/max key inside p0_bin; if min_key == max_key (ReLU-zero or
//           all-equal tie mass), finishes with an early-exit monotonic scan (~2 passes!);
//           otherwise refines in Pass 3 (and Pass 4 only if >1920 keys share 22 bits).
//     - Output layout matches dsa_indexer_select_topk_kernel 100% bit-for-bit:
//       [key > thresh ascending by idx] ++ [key == thresh (smallest needed idx) ascending].
// ============================================================================
__device__ __forceinline__ void dsa_warp_hist_add4_sync(
    uint32_t* hist, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, bool valid, int lane) {
    const bool same4 = valid && (b0 == b1) && (b0 == b2) && (b0 == b3);
    if (__all_sync(0xFFFFFFFFu, same4)) {
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, b0);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
            atomicAdd(&hist[b0], static_cast<uint32_t>(__popc(peers)) << 2);
        }
        return;
    }
    dsa_warp_hist_add_sync(hist, b0, valid, lane);
    dsa_warp_hist_add_sync(hist, b1, valid, lane);
    dsa_warp_hist_add_sync(hist, b2, valid, lane);
    dsa_warp_hist_add_sync(hist, b3, valid, lane);
}

__device__ __forceinline__ void dsa_warp_append_u64_sync(
    uint64_t* dst, uint32_t& cnt, uint32_t cap, uint64_t val, bool valid, int lane) {
    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
    if (!valid) return;
    const int leader = __ffs(static_cast<int>(vmask)) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(&cnt, static_cast<uint32_t>(__popc(vmask)));
    base = __shfl_sync(vmask, base, leader);
    const uint32_t slot = base + static_cast<uint32_t>(__popc(vmask & ((1u << lane) - 1u)));
    if (slot < cap) dst[slot] = val;
}

__global__ void __launch_bounds__(256, 4) dsa_indexer_select_topk_fast_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    const unsigned char* __restrict__ only_rows = nullptr,
    const unsigned int* __restrict__ any_repair = nullptr) {

    if (any_repair != nullptr && *any_repair == 0u) return;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    if (only_rows != nullptr && !only_rows[t]) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (topk <= 0 || topk > kIdxTopkMax) {
        if (tid == 0) topk_len[t] = 0;
        return;
    }
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    // 16-byte alignment split: guarantees aligned float4 loads even when score_stride % 4 != 0!
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int head_n = min(seq_len, static_cast<int>(((16u - (addr & 15u)) & 15u) >> 2));
    const int body_f4 = (seq_len - head_n) >> 2;
    const int body_f4_round = (body_f4 + 255) & ~255;
    const int tail_start = head_n + (body_f4 << 2);
    const float4* srow_f4 = reinterpret_cast<const float4*>(srow + head_n);

    // 23.6 KiB static SMEM -> 4 CTAs/SM on GB10 (1024 threads/SM)!
    //   s_pool[0..2047]    : Pass 1 hist[2048]; Pass 2+ s_gt_idx[2048] (8 KiB)
    //   s_pool[2048..5887] : Pass 2+ uint64_t s_p0[1920] (15 KiB) OR overflow sub_hist[2048] (8 KiB)
    //   s_h128[128]        : 512 B 7-bit radix histogram for in-SMEM s_p0 selection
    constexpr uint32_t kP0Cap = 1920u;
    __shared__ alignas(16) uint32_t s_pool[2048 + kP0Cap * 2];
    __shared__ alignas(16) uint32_t s_h128[128];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t sh_chosen_bin;
    __shared__ uint32_t sh_chosen_cnt;
    __shared__ uint32_t sh_gt_add;
    __shared__ uint32_t sh_cnt0;
    __shared__ uint32_t sh_cnt1;
    __shared__ uint32_t sh_min_k;
    __shared__ uint32_t sh_max_k;
    __shared__ uint32_t sh_pfx;
    __shared__ int sh_rem;

    auto next_pow2 = [](int v) -> int {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    };

    // Parallel 8-warp descending prefix scan of a 2048-bin histogram.
    auto scan_hist_2048_desc = [&](const uint32_t* hist, int rem_in) {
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];

        uint32_t w_incl = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_cnt[0][warp] = w_incl;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_cnt[0][w];
                s_warp_cnt[0][w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_cnt[0][warp] + w_incl;
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(rem_in);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
            }
            sh_chosen_bin = static_cast<uint32_t>(chosen);
            sh_chosen_cnt = chosen_c;
            sh_gt_add = rem_u - rem_cur;
            sh_rem = static_cast<int>(rem_cur);
        }
        __syncthreads();
    };

    // Single-warp (4 bins/lane) descending prefix scan of s_h128[128].
    auto scan_hist_128_desc = [&](int shift) {
        if (tid < 32) {
            const int b_hi = 127 - tid * 4;
            const uint32_t local_sum = s_h128[b_hi] + s_h128[b_hi - 1] + s_h128[b_hi - 2] + s_h128[b_hi - 3];
            uint32_t w_incl = local_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (tid >= off) w_incl += up;
            }
            const uint32_t my_beg = w_incl - local_sum;
            const uint32_t rem_u = static_cast<uint32_t>(sh_rem);
            if (my_beg < rem_u && rem_u <= w_incl) {
                uint32_t rem_cur = rem_u - my_beg;
                int chosen = b_hi;
                uint32_t chosen_c = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = s_h128[b_hi - i];
                    if (rem_cur <= c) {
                        chosen = b_hi - i;
                        chosen_c = c;
                        break;
                    }
                    rem_cur -= c;
                }
                sh_rem = static_cast<int>(rem_cur);
                sh_pfx |= (static_cast<uint32_t>(chosen) << shift);
                sh_chosen_cnt = chosen_c;
            }
        }
        __syncthreads();
    };

    // Sort s_pool[0..n-1] ascending and write to dst[0..n-1].
    auto sort_and_store_u32 = [&](uint32_t* buf, int n, int32_t* dst) {
        if (n <= 0) return;
        if (n == 1) {
            if (tid == 0) dst[0] = static_cast<int32_t>(buf[0]);
            __syncthreads();
            return;
        }
        const int n_pow2 = next_pow2(n);
        for (int i = n + tid; i < n_pow2; i += 256) buf[i] = 0xFFFFFFFFu;
        __syncthreads();
        bitonic_sort_u32_fast(buf, n_pow2, tid);
        for (int i = tid; i < n; i += 256) dst[i] = static_cast<int32_t>(buf[i]);
        __syncthreads();
    };

    // Monotonic early-exit emission of first `needed` indices with key == thresh into out_row[n_gt..].
    auto emit_eq_monotonic = [&](uint32_t thresh, int n_gt, int needed) {
        int emitted = 0;
        for (int s = 0; s < head_n && emitted < needed; ++s) {
            if (float_to_ordered_u32(srow[s]) == thresh) {
                if (tid == 0) out_row[n_gt + emitted] = s;
                ++emitted;
            }
        }
        int buf = 0;
        for (int base = 0; head_n + base < seq_len && emitted < needed; base += 1024) {
            const int s0 = head_n + base + (tid << 2);
            uint32_t m4 = 0u;
            if (s0 + 3 < seq_len) {
                const float4 fv = ld_nc_f4(srow_f4 + ((base >> 2) + tid));
                if (float_to_ordered_u32(fv.x) == thresh) m4 |= 1u;
                if (float_to_ordered_u32(fv.y) == thresh) m4 |= 2u;
                if (float_to_ordered_u32(fv.z) == thresh) m4 |= 4u;
                if (float_to_ordered_u32(fv.w) == thresh) m4 |= 8u;
            } else {
                for (int q = 0; q < 4 && (s0 + q) < seq_len; ++q) {
                    if (float_to_ordered_u32(srow[s0 + q]) == thresh) m4 |= (1u << q);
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
            if (lane == 31) s_warp_cnt[buf][warp] = static_cast<uint32_t>(w_incl);
            __syncthreads();

            int warp_off = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wc = static_cast<int>(s_warp_cnt[buf][w]);
                if (w < warp) warp_off += wc;
                tot += wc;
            }
            if (m4 != 0u) {
                int out_idx = emitted + warp_off + lane_off;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if ((m4 >> q) & 1u) {
                        if (out_idx < needed) out_row[n_gt + out_idx] = s0 + q;
                        ++out_idx;
                    }
                }
            }
            emitted += tot;
            buf ^= 1;
        }
    };

    // Finish selection 100% in SMEM when all pivot-bucket (key, idx) pairs are cached in s_p0[0..n_p-1]
    // and all strictly-greater indices from outer bins are in s_pool[0..cur_gt-1].
    auto finish_p_bucket_in_smem = [&](uint32_t cur_gt, uint32_t n_p, int rem_in) {
        const uint64_t* s_p0 = reinterpret_cast<const uint64_t*>(s_pool + 2048);
        const int n_p_i = static_cast<int>(n_p);
        const int n_p_round = (n_p_i + 255) & ~255;

        if (n_p == 1u) {
            if (tid == 0) {
                sh_pfx = tp_key(s_p0[0]);
                sh_chosen_cnt = 1u;
                sh_rem = 1;
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                sh_pfx = tp_key(s_p0[0]) & 0xFFE00000u;
                sh_chosen_cnt = n_p;
                sh_rem = rem_in;
            }
            __syncthreads();

            constexpr int kShifts[3] = {14, 7, 0};
            constexpr uint32_t kMasks[3] = {0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                if (sh_chosen_cnt == 1u && sh_rem == 1) {
                    const uint32_t pfx = sh_pfx;
                    for (int i = tid; i < n_p_i; i += 256) {
                        const uint32_t key = tp_key(s_p0[i]);
                        if ((key & kMasks[pass]) == pfx) sh_pfx = key;
                    }
                    __syncthreads();
                    break;
                }
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n_p_round; i += 256) {
                    const bool ok = (i < n_p_i) && ((tp_key(s_p0[i]) & kMasks[pass]) == pfx);
                    const uint32_t bin = ok ? ((tp_key(s_p0[i]) >> kShifts[pass]) & 0x7Fu) : 0u;
                    dsa_warp_hist_add_sync(s_h128, bin, ok, lane);
                }
                __syncthreads();
                scan_hist_128_desc(kShifts[pass]);
            }
        }

        const uint32_t thresh = sh_pfx;
        const int needed = sh_rem;
        const uint32_t eq_count = sh_chosen_cnt;
        const int n_gt = topk - needed;
        const bool has_ties = (eq_count > static_cast<uint32_t>(needed));

        // Optional tie-only index selection (descending ~idx -> smallest `needed` indices win).
        uint32_t thresh_idx = 0xFFFFFFFFu;
        if (has_ties) {
            const bool fit21 = (seq_len <= (1 << 21));
            if (tid == 0) {
                sh_pfx = fit21 ? 0xFFE00000u : 0u;
                sh_chosen_cnt = eq_count;
                sh_rem = needed;
            }
            __syncthreads();

            auto idx_radix_pass = [&](int shift, uint32_t pfx_mask, uint32_t bin_mask) {
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n_p_round; i += 256) {
                    const bool is_eq = (i < n_p_i) && (tp_key(s_p0[i]) == thresh);
                    const uint32_t inv_idx = is_eq ? (~tp_idx(s_p0[i])) : 0u;
                    const bool ok = is_eq && ((inv_idx & pfx_mask) == pfx);
                    dsa_warp_hist_add_sync(s_h128, (inv_idx >> shift) & bin_mask, ok, lane);
                }
                __syncthreads();
                scan_hist_128_desc(shift);
            };

            if (!fit21) {
                idx_radix_pass(28, 0u, 0xFu);
                idx_radix_pass(21, 0xF0000000u, 0x7Fu);
            }
            idx_radix_pass(14, 0xFFE00000u, 0x7Fu);
            idx_radix_pass(7,  0xFFFFC000u, 0x7Fu);
            idx_radix_pass(0,  0xFFFFFF80u, 0x7Fu);
            thresh_idx = ~sh_pfx;
        }

        // 1) Append p-bucket keys > thresh onto s_pool[0..cur_gt-1], sort ascending -> out_row[0..n_gt-1].
        if (n_gt > 0) {
            if (static_cast<int>(cur_gt) < n_gt) {
                if (tid == 0) sh_cnt0 = cur_gt;
                __syncthreads();
                for (int i = tid; i < n_p_round; i += 256) {
                    const bool hit = (i < n_p_i) && (tp_key(s_p0[i]) > thresh);
                    const uint32_t idx = hit ? tp_idx(s_p0[i]) : 0u;
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(n_gt), idx, hit, lane);
                }
                __syncthreads();
            }
            sort_and_store_u32(s_pool, n_gt, out_row);
        }

        // 2) s_pool[0..2047] is now free (disjoint from s_p0 at s_pool[2048..]): collect & sort key == thresh!
        if (tid == 0) sh_cnt0 = 0u;
        __syncthreads();
        for (int i = tid; i < n_p_round; i += 256) {
            const bool hit = (i < n_p_i) && (tp_key(s_p0[i]) == thresh) &&
                             (!has_ties || (tp_idx(s_p0[i]) <= thresh_idx));
            const uint32_t idx = hit ? tp_idx(s_p0[i]) : 0u;
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(needed), idx, hit, lane);
        }
        __syncthreads();
        sort_and_store_u32(s_pool, needed, out_row + n_gt);
    };

    // =========================================================================
    // PASS 1: Aligned float4 scan -> 11-bit coarse histogram in s_pool[0..2047]
    //   Wave 7A: Eliminate 4x __match_any_sync overhead on normal distributions!
    //   Track hot +0.0f bin (1024u) in a per-thread register (1 warp-reduce at end),
    //   keep 128x all-equal warp shortcut, and use fast plain SMEM atomicAdd otherwise.
    // =========================================================================
    for (int i = tid; i < 2048; i += 256) s_pool[i] = 0u;
    __syncthreads();

    uint32_t zero_bin_cnt = 0u;
    if (tid < head_n) {
        const uint32_t b = float_to_ordered_u32(srow[tid]) >> 21;
        if (b == 1024u) ++zero_bin_cnt;
        else atomicAdd(&s_pool[b], 1u);
    }
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            b0 = float_to_ordered_u32(fv.x) >> 21;
            b1 = float_to_ordered_u32(fv.y) >> 21;
            b2 = float_to_ordered_u32(fv.z) >> 21;
            b3 = float_to_ordered_u32(fv.w) >> 21;
        }
        const bool same4 = ok && (b0 == b1) && (b0 == b2) && (b0 == b3);
        if (__all_sync(0xFFFFFFFFu, same4)) {
            const uint32_t b_ref = __shfl_sync(0xFFFFFFFFu, b0, 0);
            if (__all_sync(0xFFFFFFFFu, b0 == b_ref)) {
                if (lane == 0) {
                    if (b_ref == 1024u) zero_bin_cnt += 128u;
                    else atomicAdd(&s_pool[b_ref], 128u);
                }
            } else {
                if (b0 == 1024u) zero_bin_cnt += 4u;
                else atomicAdd(&s_pool[b0], 4u);
            }
        } else if (ok) {
            if (b0 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b0], 1u);
            if (b1 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b1], 1u);
            if (b2 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b2], 1u);
            if (b3 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b3], 1u);
        }
    }
    if (tail_start + tid < seq_len) {
        const uint32_t b = float_to_ordered_u32(srow[tail_start + tid]) >> 21;
        if (b == 1024u) ++zero_bin_cnt;
        else atomicAdd(&s_pool[b], 1u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_bin_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_bin_cnt, off);
    }
    if (lane == 0 && zero_bin_cnt != 0u) atomicAdd(&s_pool[1024u], zero_bin_cnt);
    __syncthreads();

    scan_hist_2048_desc(s_pool, topk);
    const uint32_t p0_bin = sh_chosen_bin;
    const uint32_t p0_count = sh_chosen_cnt;
    const uint32_t gt0_count = sh_gt_add;
    const int rem1 = sh_rem;
    const uint32_t p0_pfx = p0_bin << 21;

    // =========================================================================
    // PASS 2A (FAST PATH, >95% of rows): p0_count <= kP0Cap (1920)
    //   1 coalesced float4 scan collects gt0 indices + all p0 (key, idx) pairs
    //   -> finishes 100% in SMEM (STRICTLY 2 DRAM PASSES TOTAL!)
    //   Wave 7A: __any_sync warp-level gating skips 8x ballot/append on ~85%+ of chunks!
    // =========================================================================
    if (p0_count <= kP0Cap) {
        uint64_t* s_p0 = reinterpret_cast<uint64_t*>(s_pool + 2048);
        if (tid == 0) { sh_cnt0 = 0u; sh_cnt1 = 0u; }
        __syncthreads();

        auto proc_scalar_2a = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            const uint32_t b = k >> 21;
            if (b > p0_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < gt0_count) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (b == p0_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                if (sl < kP0Cap) s_p0[sl] = tp_pack(k, static_cast<uint32_t>(s));
            }
        };

        if (tid < head_n) proc_scalar_2a(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool any_gt = false;
            bool any_eq = false;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x);
                ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z);
                ks[3] = float_to_ordered_u32(fv.w);
                const uint32_t b0 = ks[0] >> 21, b1 = ks[1] >> 21, b2 = ks[2] >> 21, b3 = ks[3] >> 21;
                any_gt = (b0 > p0_bin) || (b1 > p0_bin) || (b2 > p0_bin) || (b3 > p0_bin);
                any_eq = (b0 == p0_bin) || (b1 == p0_bin) || (b2 == p0_bin) || (b3 == p0_bin);
            }
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
            if (__any_sync(0xFFFFFFFFu, any_gt)) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, s0 + q, ok && ((ks[q] >> 21) > p0_bin), lane);
                }
            }
            if (__any_sync(0xFFFFFFFFu, any_eq)) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, tp_pack(ks[q], s0 + q), ok && ((ks[q] >> 21) == p0_bin), lane);
                }
            }
        }
        if (tail_start + tid < seq_len) proc_scalar_2a(tail_start + tid);
        __syncthreads();

        finish_p_bucket_in_smem(gt0_count, p0_count, rem1);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // =========================================================================
    // PASS 2B (OVERFLOW PATH): p0_count > kP0Cap (tie-heavy / ReLU-zero / dense bin)
    //   1 coalesced float4 scan collects gt0 indices into s_pool[0..2047], builds
    //   11-bit sub-hist (bits 20..10) in s_pool[2048..4095], and tracks min/max key
    //   in p0_bin. If min_key == max_key (all ties!), finishes via early-exit scan!
    // =========================================================================
    uint32_t* s_sub_hist = s_pool + 2048;
    for (int i = tid; i < 2048; i += 256) s_sub_hist[i] = 0u;
    if (tid == 0) {
        sh_cnt0 = 0u;
        sh_min_k = 0xFFFFFFFFu;
        sh_max_k = 0u;
    }
    __syncthreads();

    uint32_t th_min = 0xFFFFFFFFu;
    uint32_t th_max = 0u;

    auto proc_scalar_2b = [&](int s) {
        const uint32_t k = float_to_ordered_u32(srow[s]);
        const uint32_t b = k >> 21;
        if (b > p0_bin) {
            const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
            if (sl < gt0_count) s_pool[sl] = static_cast<uint32_t>(s);
        } else if (b == p0_bin) {
            th_min = min(th_min, k);
            th_max = max(th_max, k);
            atomicAdd(&s_sub_hist[(k >> 10) & 0x7FFu], 1u);
        }
    };

    if (tid < head_n) proc_scalar_2b(tid);
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        uint32_t sb[4] = {0u, 0u, 0u, 0u};
        bool is_p0[4] = {false, false, false, false};
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            ks[0] = float_to_ordered_u32(fv.x);
            ks[1] = float_to_ordered_u32(fv.y);
            ks[2] = float_to_ordered_u32(fv.z);
            ks[3] = float_to_ordered_u32(fv.w);
        }
        const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t b = ks[q] >> 21;
            const bool is_gt = ok && (b > p0_bin);
            is_p0[q] = ok && (b == p0_bin);
            if (is_p0[q]) {
                th_min = min(th_min, ks[q]);
                th_max = max(th_max, ks[q]);
                sb[q] = (ks[q] >> 10) & 0x7FFu;
            }
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, s0 + q, is_gt, lane);
        }
        // Anti-contention 4-same shortcut (128x fewer atomics on all-0.0f / all-equal warps!).
        const bool all_p0_same = is_p0[0] && is_p0[1] && is_p0[2] && is_p0[3] &&
                                 (sb[0] == sb[1]) && (sb[0] == sb[2]) && (sb[0] == sb[3]);
        if (__all_sync(0xFFFFFFFFu, all_p0_same)) {
            const uint32_t peers = __match_any_sync(0xFFFFFFFFu, sb[0]);
            if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
                atomicAdd(&s_sub_hist[sb[0]], static_cast<uint32_t>(__popc(peers)) << 2);
            }
        } else {
            dsa_warp_hist_add_sync(s_sub_hist, sb[0], is_p0[0], lane);
            dsa_warp_hist_add_sync(s_sub_hist, sb[1], is_p0[1], lane);
            dsa_warp_hist_add_sync(s_sub_hist, sb[2], is_p0[2], lane);
            dsa_warp_hist_add_sync(s_sub_hist, sb[3], is_p0[3], lane);
        }
    }
    if (tail_start + tid < seq_len) proc_scalar_2b(tail_start + tid);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_min = min(th_min, __shfl_xor_sync(0xFFFFFFFFu, th_min, off));
        th_max = max(th_max, __shfl_xor_sync(0xFFFFFFFFu, th_max, off));
    }
    if (lane == 0) {
        if (th_min != 0xFFFFFFFFu) atomicMin(&sh_min_k, th_min);
        if (th_max != 0u)          atomicMax(&sh_max_k, th_max);
    }
    __syncthreads();

    // Fast tie-mass exit: all p0_bin keys are identical (e.g. 0.0f or 1.0f)!
    if (sh_min_k == sh_max_k) {
        const uint32_t thresh = sh_min_k;
        const int n_gt = static_cast<int>(gt0_count);
        sort_and_store_u32(s_pool, n_gt, out_row);
        emit_eq_monotonic(thresh, n_gt, rem1);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // Refine using the 11-bit sub-histogram already computed in Pass 2B!
    scan_hist_2048_desc(s_sub_hist, rem1);
    const uint32_t p1_bin = sh_chosen_bin;
    const uint32_t p1_count = sh_chosen_cnt;
    const uint32_t gt1_total = gt0_count + sh_gt_add;
    const int rem2 = sh_rem;
    const uint32_t p1_pfx = p0_pfx | (p1_bin << 10);

    // =========================================================================
    // PASS 3: Collect (p0_bin, sub > p1_bin) into s_pool[gt0_count..gt1_total-1]
    //   and either cache all p1_pfx (key, idx) pairs into s_p0 (if <= kP0Cap)
    //   or build the final 10-bit histogram in s_sub_hist[0..1023].
    // =========================================================================
    if (p1_count <= kP0Cap) {
        uint64_t* s_p0 = reinterpret_cast<uint64_t*>(s_pool + 2048);
        if (tid == 0) { sh_cnt0 = gt0_count; sh_cnt1 = 0u; }
        __syncthreads();

        auto proc_scalar_3a = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if ((k & 0xFFE00000u) == p0_pfx) {
                const uint32_t sb = (k >> 10) & 0x7FFu;
                if (sb > p1_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                    if (sl < gt1_total) s_pool[sl] = static_cast<uint32_t>(s);
                } else if (sb == p1_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                    if (sl < kP0Cap) s_p0[sl] = tp_pack(k, static_cast<uint32_t>(s));
                }
            }
        };

        if (tid < head_n) proc_scalar_3a(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x);
                ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z);
                ks[3] = float_to_ordered_u32(fv.w);
            }
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool in_p0 = ok && ((ks[q] & 0xFFE00000u) == p0_pfx);
                const uint32_t sb = (ks[q] >> 10) & 0x7FFu;
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, s0 + q, in_p0 && (sb > p1_bin), lane);
                dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, tp_pack(ks[q], s0 + q), in_p0 && (sb == p1_bin), lane);
            }
        }
        if (tail_start + tid < seq_len) proc_scalar_3a(tail_start + tid);
        __syncthreads();

        finish_p_bucket_in_smem(gt1_total, p1_count, rem2);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // Extreme overflow (>1920 elements in the exact same 22-bit bin): final 10-bit histogram!
    for (int i = tid; i < 2048; i += 256) s_sub_hist[i] = 0u;
    if (tid == 0) sh_cnt0 = gt0_count;
    __syncthreads();

    auto proc_scalar_3b = [&](int s) {
        const uint32_t k = float_to_ordered_u32(srow[s]);
        if ((k & 0xFFE00000u) == p0_pfx) {
            const uint32_t sb = (k >> 10) & 0x7FFu;
            if (sb > p1_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < gt1_total) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (sb == p1_bin) {
                atomicAdd(&s_sub_hist[k & 0x3FFu], 1u);
            }
        }
    };

    if (tid < head_n) proc_scalar_3b(tid);
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            ks[0] = float_to_ordered_u32(fv.x);
            ks[1] = float_to_ordered_u32(fv.y);
            ks[2] = float_to_ordered_u32(fv.z);
            ks[3] = float_to_ordered_u32(fv.w);
        }
        const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool in_p0 = ok && ((ks[q] & 0xFFE00000u) == p0_pfx);
            const uint32_t sb = (ks[q] >> 10) & 0x7FFu;
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, s0 + q, in_p0 && (sb > p1_bin), lane);
            dsa_warp_hist_add_sync(s_sub_hist, ks[q] & 0x3FFu, in_p0 && (sb == p1_bin), lane);
        }
    }
    if (tail_start + tid < seq_len) proc_scalar_3b(tail_start + tid);
    __syncthreads();

    scan_hist_2048_desc(s_sub_hist, rem2);
    const uint32_t thresh = p1_pfx | sh_chosen_bin;
    const uint32_t gt2_add = sh_gt_add;
    const int needed = sh_rem;
    const int n_gt = static_cast<int>(gt1_total + gt2_add);

    if (gt2_add > 0u) {
        if (tid == 0) sh_cnt0 = gt1_total;
        __syncthreads();
        if (tid < head_n) {
            const uint32_t k = float_to_ordered_u32(srow[tid]);
            if ((k & 0xFFFFFC00u) == p1_pfx && k > thresh) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < static_cast<uint32_t>(n_gt)) s_pool[sl] = static_cast<uint32_t>(tid);
            }
        }
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x);
                ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z);
                ks[3] = float_to_ordered_u32(fv.w);
            }
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool hit = ok && ((ks[q] & 0xFFFFFC00u) == p1_pfx) && (ks[q] > thresh);
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(n_gt), s0 + q, hit, lane);
            }
        }
        if (tail_start + tid < seq_len) {
            const uint32_t k = float_to_ordered_u32(srow[tail_start + tid]);
            if ((k & 0xFFFFFC00u) == p1_pfx && k > thresh) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < static_cast<uint32_t>(n_gt)) s_pool[sl] = static_cast<uint32_t>(tail_start + tid);
            }
        }
        __syncthreads();
    }

    sort_and_store_u32(s_pool, n_gt, out_row);
    emit_eq_monotonic(thresh, n_gt, needed);
    if (tid == 0) topk_len[t] = topk;
}

// ============================================================================
// 4g. Certified Streaming Top-2048: pilot threshold + compact select.
//
//   Stage A2 (thresh): per query, pick tau = the rank-r largest pilot score with
//   r chosen so the full row is expected to hold ~kSurvivorTarget keys >= tau.
//   force_mode faults the threshold deliberately (1: FLT_MAX -> underflow,
//   2: 0 -> overflow-prone) to exercise the certified repair path.
//
//   Stage C (compact select): if the arena holds every key >= tau (no overflow)
//   and holds >= topk entries, its top-k is the row's exact top-k -- everything
//   missed is below tau <= the stored k-th. Rows failing certification are
//   flagged for the exact repair pass (row recompute + proven row selector).
// ============================================================================
constexpr unsigned int kIdxSurvivorTarget = 4096; // 2x topk; wide band vs cap for pilot noise

// Candidate arena capacity is chosen by the caller's cand_stride. The compact select
// kernel is templated on the shared copy capacity (4096 or 8192 entries); the launcher
// picks the smallest variant that covers cand_stride and certifies against cand_stride.

__global__ void __launch_bounds__(256, 4) dsa_indexer_pilot_thresh_kernel(
    const float* __restrict__ pilot,   // [T, pilot_stride]
    int pilot_stride,
    int S, int sample_step,
    int pos_start, int topk, int cand_stride,
    int force_mode,
    uint32_t* __restrict__ tau_ord) {

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_keys = pos_start + q + 1;

    if (n_keys <= cand_stride) {
        // Whole row fits in the arena: tau = 0 admits every key.
        if (tid == 0) tau_ord[q] = 0u;
        return;
    }
    if (force_mode == 1) { if (tid == 0) tau_ord[q] = 0xFFFFFFFFu; return; }
    if (force_mode == 2) { if (tid == 0) tau_ord[q] = 0u; return; }

    // Valid samples: ordinal m covers key m*step; only keys <= pos_start + q count.
    int s_valid = 0;
    if (sample_step > 0) s_valid = min(S, (pos_start + q) / sample_step + 1);
    int rank_r = (int)(((int64_t)kIdxSurvivorTarget * s_valid) / max(1, n_keys));
    if (rank_r < 1) rank_r = 1;
    if (rank_r > s_valid) rank_r = s_valid;

    // Wave 7A: Load pilot row ONCE into SMEM (<= 16 KiB, 4 CTAs/SM!) + parallel 1-warp 256-bin scan!
    constexpr int kPilotSmemCap = 4096;
    __shared__ alignas(16) uint32_t s_ord[kPilotSmemCap];
    __shared__ alignas(16) uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;

    const bool use_smem = (s_valid <= kPilotSmemCap);
    const float* prow = pilot + static_cast<size_t>(q) * pilot_stride;
    if (use_smem) {
        for (int m = tid; m < s_valid; m += 256) {
            s_ord[m] = float_to_ordered_u32(prow[m]);
        }
    }
    if (tid == 0) { prefix_bits = 0u; remaining_k = (uint32_t)rank_r; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = prefix_bits;
        const uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int m = tid; m < s_valid; m += 256) {
            const uint32_t ord = use_smem ? s_ord[m] : float_to_ordered_u32(prow[m]);
            if ((ord & pfx_mask) == pfx) atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        // Parallel single-warp (8 bins/lane) descending scan of hist[256]
        if (tid < 32) {
            const int b_hi = 255 - tid * 8;
            uint32_t local_sum = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];
            uint32_t w_incl = local_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (tid >= off) w_incl += up;
            }
            const uint32_t my_beg = w_incl - local_sum;
            const uint32_t rem_u = remaining_k;
            if (my_beg < rem_u && rem_u <= w_incl) {
                uint32_t rem_cur = rem_u - my_beg;
                uint32_t chosen = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t c = hist[b_hi - i];
                    if (rem_cur <= c) { chosen = static_cast<uint32_t>(b_hi - i); break; }
                    rem_cur -= c;
                }
                prefix_bits = pfx | (chosen << shift);
                remaining_k = rem_cur;
            }
        }
        __syncthreads();
    }
    if (tid == 0) tau_ord[q] = prefix_bits;
}

// Wave 7A: 4-CTA/SM (23.6 KiB SMEM vs 73.8 KiB = 4x occupancy!) L2-Streaming Compact Top-2048 Selector!
//   - Streams L2-hot cand[t][0..n-1] via aligned uint4 (2 pairs/load), ZERO 64 KiB SMEM copy!
//   - Pass 1: 11-bit coarse histogram with register zero-bin + plain atomicAdd -> p0_bin, gt0_count, rem1.
//   - Pass 2A (>98% of rows, p0_count <= 1920): collects gt0 indices into s_pool[0..2047] + p0 pairs
//     into s_p0[1920], finishes exact 21-bit selection + tie-break + distinct-index guard in SMEM!
//   - Pass 2B (overflow/all-tie fallback): exact 11+10-bit sub-radix + tie-only index radix + distinct-index guard!
//   - 100% bit-exact match to select_topk_pairs_desc and dsa_indexer_select_topk_kernel!
template <int kCandCap>
__global__ void __launch_bounds__(256, 4) dsa_indexer_select_compact_kernel(
    const uint64_t* __restrict__ cand,   // [T, cand_stride]
    const unsigned int* __restrict__ cand_cnt,
    int cand_stride,
    int pos_start, int topk, int T,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    unsigned char* __restrict__ repair,
    unsigned int* __restrict__ any_repair = nullptr) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) {
            repair[t] = 0;
            topk_len[t] = seq_len;
        }
        return;
    }

    const unsigned int n_raw = cand_cnt[t];
    const unsigned int arena_cap = static_cast<unsigned int>(min(kCandCap, cand_stride));
    const bool certified = (topk > 0) && (topk <= kIdxTopkMax) &&
                           (n_raw >= static_cast<unsigned int>(topk)) && (n_raw <= arena_cap);
    if (!certified) {
        if (tid == 0) {
            repair[t] = 1;
            if (any_repair != nullptr) atomicOr(any_repair, 1u);
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(n_raw);
    const uint64_t* src_row = cand + static_cast<size_t>(t) * cand_stride;
    const bool u4_aligned = ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u);
    const int n2 = u4_aligned ? (n >> 1) : 0;
    const int n2_round = (n2 + 255) & ~255;
    const int n_round = (n + 255) & ~255;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);

    // 23.6 KiB static SMEM -> GUARANTEED 4 CTAs/SM (1024 threads/SM) on GB10!
    constexpr uint32_t kP0Cap = 1920u;
    __shared__ alignas(16) uint32_t s_pool[2048 + kP0Cap * 2];
    __shared__ alignas(16) uint32_t s_h128[128];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ uint32_t sh_chosen_bin;
    __shared__ uint32_t sh_chosen_cnt;
    __shared__ uint32_t sh_gt_add;
    __shared__ uint32_t sh_cnt0;
    __shared__ uint32_t sh_cnt1;
    __shared__ uint32_t sh_min_k;
    __shared__ uint32_t sh_max_k;
    __shared__ uint32_t sh_pfx;
    __shared__ int sh_rem;

    auto next_pow2 = [](int v) -> int {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    };

    auto flag_repair = [&]() {
        if (tid == 0) {
            repair[t] = 1;
            if (any_repair != nullptr) atomicOr(any_repair, 1u);
        }
    };

    auto scan_hist_2048_desc = [&](const uint32_t* hist, int rem_in) {
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];
        uint32_t w_incl = local_sum;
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
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(rem_in);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
            }
            sh_chosen_bin = static_cast<uint32_t>(chosen);
            sh_chosen_cnt = chosen_c;
            sh_gt_add = rem_u - rem_cur;
            sh_rem = static_cast<int>(rem_cur);
        }
        __syncthreads();
    };

    auto scan_hist_128_desc = [&](int shift) {
        if (tid < 32) {
            const int b_hi = 127 - tid * 4;
            const uint32_t local_sum = s_h128[b_hi] + s_h128[b_hi - 1] + s_h128[b_hi - 2] + s_h128[b_hi - 3];
            uint32_t w_incl = local_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (tid >= off) w_incl += up;
            }
            const uint32_t my_beg = w_incl - local_sum;
            const uint32_t rem_u = static_cast<uint32_t>(sh_rem);
            if (my_beg < rem_u && rem_u <= w_incl) {
                uint32_t rem_cur = rem_u - my_beg;
                int chosen = b_hi;
                uint32_t chosen_c = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = s_h128[b_hi - i];
                    if (rem_cur <= c) {
                        chosen = b_hi - i;
                        chosen_c = c;
                        break;
                    }
                    rem_cur -= c;
                }
                sh_rem = static_cast<int>(rem_cur);
                sh_pfx |= (static_cast<uint32_t>(chosen) << shift);
                sh_chosen_cnt = chosen_c;
            }
        }
        __syncthreads();
    };

    auto sort_and_store_u32 = [&](uint32_t* buf, int cnt, int32_t* dst) {
        if (cnt <= 0) return;
        if (cnt == 1) {
            if (tid == 0) dst[0] = static_cast<int32_t>(buf[0]);
            __syncthreads();
            return;
        }
        const int n_pow2 = next_pow2(cnt);
        for (int i = cnt + tid; i < n_pow2; i += 256) buf[i] = 0xFFFFFFFFu;
        __syncthreads();
        bitonic_sort_u32_fast(buf, n_pow2, tid);
        for (int i = tid; i < cnt; i += 256) dst[i] = static_cast<int32_t>(buf[i]);
        __syncthreads();
    };

    // Helper: finish selection in SMEM when all pivot-bucket pairs are in s_p0[0..n_p-1]
    // and strictly-greater indices from outer bins are in s_pool[0..cur_gt-1].
    auto finish_p_bucket_in_smem = [&](uint32_t cur_gt, uint32_t n_p, int rem_in) -> bool {
        const uint64_t* s_p0 = reinterpret_cast<const uint64_t*>(s_pool + 2048);
        const int n_p_i = static_cast<int>(n_p);
        const int n_p_round = (n_p_i + 255) & ~255;

        if (n_p == 1u) {
            if (tid == 0) {
                sh_pfx = tp_key(s_p0[0]);
                sh_chosen_cnt = 1u;
                sh_rem = 1;
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                sh_pfx = tp_key(s_p0[0]) & 0xFFE00000u;
                sh_chosen_cnt = n_p;
                sh_rem = rem_in;
            }
            __syncthreads();

            constexpr int kShifts[3] = {14, 7, 0};
            constexpr uint32_t kMasks[3] = {0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                if (sh_chosen_cnt == 1u && sh_rem == 1) {
                    const uint32_t pfx = sh_pfx;
                    for (int i = tid; i < n_p_i; i += 256) {
                        const uint32_t key = tp_key(s_p0[i]);
                        if ((key & kMasks[pass]) == pfx) sh_pfx = key;
                    }
                    __syncthreads();
                    break;
                }
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n_p_i; i += 256) {
                    const uint32_t key = tp_key(s_p0[i]);
                    if ((key & kMasks[pass]) == pfx) atomicAdd(&s_h128[(key >> kShifts[pass]) & 0x7Fu], 1u);
                }
                __syncthreads();
                scan_hist_128_desc(kShifts[pass]);
            }
        }

        const uint32_t thresh = sh_pfx;
        const int needed = sh_rem;
        const uint32_t eq_count = sh_chosen_cnt;
        if (needed <= 0 || needed > topk) return false;
        const int n_gt = topk - needed;
        const bool has_ties = (eq_count > static_cast<uint32_t>(needed));

        uint32_t thresh_idx = 0xFFFFFFFFu;
        if (has_ties) {
            const bool fit21 = (seq_len <= (1 << 21));
            if (tid == 0) {
                sh_pfx = fit21 ? 0xFFE00000u : 0u;
                sh_chosen_cnt = eq_count;
                sh_rem = needed;
            }
            __syncthreads();

            auto idx_radix_pass = [&](int shift, uint32_t pfx_mask, uint32_t bin_mask) {
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n_p_i; i += 256) {
                    if (tp_key(s_p0[i]) == thresh) {
                        const uint32_t inv_idx = ~tp_idx(s_p0[i]);
                        if ((inv_idx & pfx_mask) == pfx) atomicAdd(&s_h128[(inv_idx >> shift) & bin_mask], 1u);
                    }
                }
                __syncthreads();
                scan_hist_128_desc(shift);
            };

            if (!fit21) {
                idx_radix_pass(28, 0u, 0xFu);
                idx_radix_pass(21, 0xF0000000u, 0x7Fu);
            }
            idx_radix_pass(14, 0xFFE00000u, 0x7Fu);
            idx_radix_pass(7,  0xFFFFC000u, 0x7Fu);
            idx_radix_pass(0,  0xFFFFFF80u, 0x7Fu);
            if (sh_chosen_cnt != static_cast<uint32_t>(sh_rem)) return false;
            thresh_idx = ~sh_pfx;
        }

        if (n_gt > 0) {
            if (static_cast<int>(cur_gt) < n_gt) {
                if (tid == 0) sh_cnt0 = cur_gt;
                __syncthreads();
                for (int i = tid; i < n_p_round; i += 256) {
                    const bool hit = (i < n_p_i) && (tp_key(s_p0[i]) > thresh);
                    const uint32_t idx = hit ? tp_idx(s_p0[i]) : 0u;
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(n_gt), idx, hit, lane);
                }
                __syncthreads();
            }
            sort_and_store_u32(s_pool, n_gt, out_row);
        }

        if (tid == 0) sh_cnt0 = 0u;
        __syncthreads();
        for (int i = tid; i < n_p_round; i += 256) {
            const bool hit = (i < n_p_i) && (tp_key(s_p0[i]) == thresh) &&
                             (!has_ties || (tp_idx(s_p0[i]) <= thresh_idx));
            const uint32_t idx = hit ? tp_idx(s_p0[i]) : 0u;
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(needed), idx, hit, lane);
        }
        __syncthreads();
        sort_and_store_u32(s_pool, needed, out_row + n_gt);
        return true;
    };

    // Helper: finish from global cand[] when thresh is already known (overflow/tie paths).
    auto finish_thresh_from_cand = [&](uint32_t thresh, int n_gt, int needed, uint32_t eq_count) -> bool {
        if (needed <= 0 || needed > topk) return false;
        const bool has_ties = (eq_count > static_cast<uint32_t>(needed));
        uint32_t* s_sub = s_pool + 2048;
        uint32_t thresh_idx = 0xFFFFFFFFu;

        if (has_ties) {
            if (tid == 0) { sh_pfx = 0u; sh_chosen_cnt = eq_count; sh_rem = needed; }
            __syncthreads();
            auto run_idx_pass = [&](int shift, uint32_t pfx_mask, uint32_t bin_mask) {
                for (int i = tid; i < 2048; i += 256) s_sub[i] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n; i += 256) {
                    const uint64_t p = src_row[i];
                    if (tp_key(p) == thresh) {
                        const uint32_t inv_idx = ~tp_idx(p);
                        if ((inv_idx & pfx_mask) == pfx) atomicAdd(&s_sub[(inv_idx >> shift) & bin_mask], 1u);
                    }
                }
                __syncthreads();
                scan_hist_2048_desc(s_sub, sh_rem);
                if (tid == 0) sh_pfx |= (sh_chosen_bin << shift);
                __syncthreads();
            };
            run_idx_pass(21, 0u, 0x7FFu);
            run_idx_pass(10, 0xFFE00000u, 0x7FFu);
            run_idx_pass(0,  0xFFFFFC00u, 0x3FFu);
            if (sh_chosen_cnt != static_cast<uint32_t>(sh_rem)) return false;
            thresh_idx = ~sh_pfx;
        }

        // Emit n_gt from s_pool[0..n_gt-1], then reuse s_pool[0..2047] for key == thresh!
        sort_and_store_u32(s_pool, n_gt, out_row);

        if (tid == 0) sh_cnt0 = 0u;
        __syncthreads();
        for (int i = tid; i < n_round; i += 256) {
            uint64_t p = (i < n) ? src_row[i] : 0ull;
            const bool hit = (i < n) && (tp_key(p) == thresh) && (!has_ties || (tp_idx(p) <= thresh_idx));
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(needed), hit ? tp_idx(p) : 0u, hit, lane);
        }
        __syncthreads();
        sort_and_store_u32(s_pool, needed, out_row + n_gt);
        return true;
    };

    // =========================================================================
    // PASS 1: Coalesced uint4 scan over L2-hot cand[t][0..n-1] -> 11-bit hist
    // =========================================================================
    for (int i = tid; i < 2048; i += 256) s_pool[i] = 0u;
    __syncthreads();

    uint32_t zero_bin_cnt = 0u;
    if (u4_aligned) {
        for (int i = tid; i < n2_round; i += 256) {
            const bool ok = (i < n2);
            uint32_t b0 = 0u, b1 = 0u;
            if (ok) {
                const uint4 v = ld_nc_u4(src_u4 + i);
                b0 = v.y >> 21; // pair 0 key = high 32 bits of (v.x, v.y)
                b1 = v.w >> 21; // pair 1 key = high 32 bits of (v.z, v.w)
            }
            const bool same2 = ok && (b0 == b1);
            if (__all_sync(0xFFFFFFFFu, same2)) {
                const uint32_t b_ref = __shfl_sync(0xFFFFFFFFu, b0, 0);
                if (__all_sync(0xFFFFFFFFu, b0 == b_ref)) {
                    if (lane == 0) {
                        if (b_ref == 1024u) zero_bin_cnt += 64u;
                        else atomicAdd(&s_pool[b_ref], 64u);
                    }
                } else {
                    if (b0 == 1024u) zero_bin_cnt += 2u;
                    else atomicAdd(&s_pool[b0], 2u);
                }
            } else if (ok) {
                if (b0 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b0], 1u);
                if (b1 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b1], 1u);
            }
        }
        if ((n & 1) && tid == 0) {
            const uint32_t b = tp_key(src_row[n - 1]) >> 21;
            if (b == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b], 1u);
        }
    } else {
        for (int i = tid; i < n; i += 256) {
            const uint32_t b = tp_key(src_row[i]) >> 21;
            if (b == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b], 1u);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_bin_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_bin_cnt, off);
    }
    if (lane == 0 && zero_bin_cnt != 0u) atomicAdd(&s_pool[1024u], zero_bin_cnt);
    __syncthreads();

    scan_hist_2048_desc(s_pool, topk);
    const uint32_t p0_bin = sh_chosen_bin;
    const uint32_t p0_count = sh_chosen_cnt;
    const uint32_t gt0_count = sh_gt_add;
    const int rem1 = sh_rem;
    const uint32_t p0_pfx = p0_bin << 21;

    // =========================================================================
    // PASS 2A (FAST PATH, >98% of rows): p0_count <= kP0Cap (1920)
    // =========================================================================
    if (p0_count <= kP0Cap) {
        uint64_t* s_p0 = reinterpret_cast<uint64_t*>(s_pool + 2048);
        if (tid == 0) { sh_cnt0 = 0u; sh_cnt1 = 0u; }
        __syncthreads();

        if (u4_aligned) {
            for (int i = tid; i < n2_round; i += 256) {
                const bool ok = (i < n2);
                uint32_t k0 = 0u, idx0 = 0u, k1 = 0u, idx1 = 0u;
                bool any_gt = false, any_eq = false;
                if (ok) {
                    const uint4 v = ld_nc_u4(src_u4 + i);
                    idx0 = v.x; k0 = v.y;
                    idx1 = v.z; k1 = v.w;
                    const uint32_t b0 = k0 >> 21, b1 = k1 >> 21;
                    any_gt = (b0 > p0_bin) || (b1 > p0_bin);
                    any_eq = (b0 == p0_bin) || (b1 == p0_bin);
                }
                if (__any_sync(0xFFFFFFFFu, any_gt)) {
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, idx0, ok && ((k0 >> 21) > p0_bin), lane);
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, idx1, ok && ((k1 >> 21) > p0_bin), lane);
                }
                if (__any_sync(0xFFFFFFFFu, any_eq)) {
                    dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, tp_pack(k0, idx0), ok && ((k0 >> 21) == p0_bin), lane);
                    dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, tp_pack(k1, idx1), ok && ((k1 >> 21) == p0_bin), lane);
                }
            }
            if ((n & 1) && tid == 0) {
                const uint64_t p = src_row[n - 1];
                const uint32_t b = tp_key(p) >> 21;
                if (b > p0_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                    if (sl < gt0_count) s_pool[sl] = tp_idx(p);
                } else if (b == p0_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                    if (sl < kP0Cap) s_p0[sl] = p;
                }
            }
        } else {
            for (int i = tid; i < n_round; i += 256) {
                const bool ok = (i < n);
                const uint64_t p = ok ? src_row[i] : 0ull;
                const uint32_t b = tp_key(p) >> 21;
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, tp_idx(p), ok && (b > p0_bin), lane);
                dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, p, ok && (b == p0_bin), lane);
            }
        }
        __syncthreads();

        if (!finish_p_bucket_in_smem(gt0_count, p0_count, rem1)) {
            flag_repair();
            return;
        }
        if (tid == 0) {
            repair[t] = 0;
            topk_len[t] = topk;
        }
        return;
    }

    // =========================================================================
    // PASS 2B (OVERFLOW PATH): p0_count > kP0Cap (tie-heavy / all-equal rows)
    // =========================================================================
    uint32_t* s_sub_hist = s_pool + 2048;
    for (int i = tid; i < 2048; i += 256) s_sub_hist[i] = 0u;
    if (tid == 0) {
        sh_cnt0 = 0u;
        sh_min_k = 0xFFFFFFFFu;
        sh_max_k = 0u;
    }
    __syncthreads();

    uint32_t th_min = 0xFFFFFFFFu, th_max = 0u;
    for (int i = tid; i < n_round; i += 256) {
        const bool ok = (i < n);
        const uint64_t p = ok ? src_row[i] : 0ull;
        const uint32_t k = tp_key(p);
        const uint32_t b = k >> 21;
        const bool is_gt = ok && (b > p0_bin);
        const bool is_p0 = ok && (b == p0_bin);
        if (is_p0) {
            th_min = min(th_min, k);
            th_max = max(th_max, k);
            atomicAdd(&s_sub_hist[(k >> 10) & 0x7FFu], 1u);
        }
        if (__any_sync(0xFFFFFFFFu, is_gt)) {
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, tp_idx(p), is_gt, lane);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_min = min(th_min, __shfl_xor_sync(0xFFFFFFFFu, th_min, off));
        th_max = max(th_max, __shfl_xor_sync(0xFFFFFFFFu, th_max, off));
    }
    if (lane == 0) {
        if (th_min != 0xFFFFFFFFu) atomicMin(&sh_min_k, th_min);
        if (th_max != 0u)          atomicMax(&sh_max_k, th_max);
    }
    __syncthreads();

    if (sh_min_k == sh_max_k) {
        if (!finish_thresh_from_cand(sh_min_k, static_cast<int>(gt0_count), rem1, p0_count)) {
            flag_repair();
            return;
        }
        if (tid == 0) {
            repair[t] = 0;
            topk_len[t] = topk;
        }
        return;
    }

    scan_hist_2048_desc(s_sub_hist, rem1);
    const uint32_t p1_bin = sh_chosen_bin;
    const uint32_t p1_count = sh_chosen_cnt;
    const uint32_t gt1_total = gt0_count + sh_gt_add;
    const int rem2 = sh_rem;
    const uint32_t p1_pfx = p0_pfx | (p1_bin << 10);

    if (p1_count <= kP0Cap) {
        uint64_t* s_p0 = reinterpret_cast<uint64_t*>(s_pool + 2048);
        if (tid == 0) { sh_cnt0 = gt0_count; sh_cnt1 = 0u; }
        __syncthreads();
        for (int i = tid; i < n_round; i += 256) {
            const bool ok = (i < n);
            const uint64_t p = ok ? src_row[i] : 0ull;
            const uint32_t k = tp_key(p);
            const bool in_p0 = ok && ((k & 0xFFE00000u) == p0_pfx);
            const uint32_t sb = (k >> 10) & 0x7FFu;
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, tp_idx(p), in_p0 && (sb > p1_bin), lane);
            dsa_warp_append_u64_sync(s_p0, sh_cnt1, kP0Cap, p, in_p0 && (sb == p1_bin), lane);
        }
        __syncthreads();
        if (!finish_p_bucket_in_smem(gt1_total, p1_count, rem2)) {
            flag_repair();
            return;
        }
        if (tid == 0) {
            repair[t] = 0;
            topk_len[t] = topk;
        }
        return;
    }

    for (int i = tid; i < 2048; i += 256) s_sub_hist[i] = 0u;
    if (tid == 0) sh_cnt0 = gt0_count;
    __syncthreads();
    for (int i = tid; i < n_round; i += 256) {
        const bool ok = (i < n);
        const uint64_t p = ok ? src_row[i] : 0ull;
        const uint32_t k = tp_key(p);
        const bool in_p0 = ok && ((k & 0xFFE00000u) == p0_pfx);
        const uint32_t sb = (k >> 10) & 0x7FFu;
        if (in_p0 && (sb == p1_bin)) atomicAdd(&s_sub_hist[k & 0x3FFu], 1u);
        if (__any_sync(0xFFFFFFFFu, in_p0 && (sb > p1_bin))) {
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, tp_idx(p), in_p0 && (sb > p1_bin), lane);
        }
    }
    __syncthreads();

    scan_hist_2048_desc(s_sub_hist, rem2);
    const uint32_t thresh = p1_pfx | sh_chosen_bin;
    const uint32_t eq_count = sh_chosen_cnt;
    const uint32_t gt2_add = sh_gt_add;
    const int needed = sh_rem;
    const int n_gt = static_cast<int>(gt1_total + gt2_add);

    if (gt2_add > 0u) {
        if (tid == 0) sh_cnt0 = gt1_total;
        __syncthreads();
        for (int i = tid; i < n_round; i += 256) {
            const bool ok = (i < n);
            const uint64_t p = ok ? src_row[i] : 0ull;
            const uint32_t k = tp_key(p);
            const bool hit = ok && ((k & 0xFFFFFC00u) == p1_pfx) && (k > thresh);
            if (__any_sync(0xFFFFFFFFu, hit)) {
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(n_gt), tp_idx(p), hit, lane);
            }
        }
        __syncthreads();
    }

    if (!finish_thresh_from_cand(thresh, n_gt, needed, eq_count)) {
        flag_repair();
        return;
    }
    if (tid == 0) {
        repair[t] = 0;
        topk_len[t] = topk;
    }
}

inline void launch_dsa_indexer_select_topk(
    const float* scores,
    int32_t* topk_out,
    int32_t* topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    cudaStream_t stream = 0,
    const float* block_max = nullptr,
    int bm_stride = 0) {
    if (T <= 0) return;
    // The block-bound shortlist is exact and covered by tests/test_topk_equiv.cu, but for
    // exact top-k with k=2048 its pruning premise is weak: the k-th best sits at the
    // ~99.3rd percentile, so almost every 4096-key block's maximum exceeds it unless the
    // top-k mass is block-clustered (measured: not the case for this model's indexer).
    // Scanning unprunable blocks costs ~60x the radix path's streaming reads, so the
    // caller opts in by passing the block maxima (the engine does so under
    // SPARK_SHORTLIST=1 on the legacy row path).
    if (block_max != nullptr && bm_stride > 0 && pos_start + T > kIdxShortlistMinLen &&
        topk <= kIdxTopkMax && pos_start + T <= (kIdxSelMaxBlocks * kIdxSelBlockKeys)) {
        dsa_indexer_select_topk_shortlist_kernel<<<T, 256, 0, stream>>>(
            scores, block_max, bm_stride, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else if (pos_start + T <= 4096) {
        dsa_indexer_select_topk_4k_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else if (topk <= kIdxTopkMax) {
        // 4-CTA/SM 8-warp float4 2-pass histogram top-2048 selector (100% bit-exact!).
        dsa_indexer_select_topk_fast_kernel<<<T, 256, 0, stream>>>(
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

    __shared__ alignas(16) uint32_t s_keys[8192];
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

    __shared__ alignas(16) uint32_t s_keys[8192];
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

    __shared__ alignas(16) uint32_t s_keys[8192];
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

    __shared__ alignas(16) uint32_t s_keys[8192];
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
