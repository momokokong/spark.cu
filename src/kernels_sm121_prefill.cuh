#pragma once

// Native GB10 (sm_121a) Blackwell Tensor Core Prefill Weapons (V2 Turbo):
//   1. GPU-Grouped Native W4A4 (`e2m1 x e2m1`, m16n8k64, scale_vec::2X UE8M0) MoE Prefill
//      - 3-stage cp.async (incl. 4B cp.async.ca for UE8M0 scales) + XOR SMEM swizzle!
//      - ZERO unpack/shift, 2x MMA K-throughput, 2x less H_mid DRAM traffic (FP4)!
//      - Zero-SMEM Register-Only Fused clamped_relu2 -> Block-32 MXFP4 + warp-transposed 128b stores!
//   2. GPU-Grouped Native W4A8 (`e4m3 x e2m1`, m16n8k32, UE8M0 block-32) MoE Prefill (Exact Fallback)
//      - Upgraded to 3-stage cp.async + latency-hidden SA/SB register prefetch!
//   3. Native Fused 3-Householder Chunk-WY GDP Prefill (V2):
//      - Fused Conv1d (W=4) + SiLU + L2-norm + g/beta + Blocked-16x16 FP32 WY Inversion + BF16 MMA Prep
//        (eliminates 519 MB/layer = 16.6 GB across 32 layers of Q/K/V_conv DRAM round-trips!)
//      - Persistent 48-CTA Scan with Register-Resident FP32 S + 100% cp.async Overlapped Double-Buffering!
//   4. Native SM121a DSA Prefill Accelerators (V2):
//      - Native FP8 E4M3 `m16n8k32` Tensor Core Lightning Indexer (zero FP8->BF16 unpack, 2x fewer MMAs!)
//      - First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows sharing 1 KV load,
//        reverse CTA scheduling, zero Indexer / zero TopK / zero indirection for rows 0..2047!)
//      - Sparse 16-head-shared BF16 TC MQA for rows 2048..T-1

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_dsa.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// ============================================================================
// 1. SM121a Native Inline PTX Primitives (Verified bit-exact on GB10!)
// ============================================================================
__device__ __forceinline__ uint32_t sm121_unpack_2fp4_to_mxf8f6f4(uint16_t packed2) {
    uint32_t b0 = packed2 & 0xFFu;
    uint32_t b1 = (packed2 >> 8) & 0xFFu;
    uint32_t r0 = (b0 & 0x0Fu) << 2;
    uint32_t r1 = (b0 & 0xF0u) << 6;
    uint32_t r2 = (b1 & 0x0Fu) << 18;
    uint32_t r3 = (b1 & 0xF0u) << 22;
    return r0 | r1 | r2 | r3;
}

__device__ __forceinline__ void sm121_mma_m16n8k32_e4m3_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint8_t sfa, uint8_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    uint32_t sfa_u32 = static_cast<uint32_t>(sfa);
    uint32_t sfb_u32 = static_cast<uint32_t>(sfb);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa_u32), "h"(bidA), "h"(tidA),
          "r"(sfb_u32), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k64_e2m1_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint16_t sfa2, uint16_t sfb2)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    uint32_t sfa_u32 = static_cast<uint32_t>(sfa2);
    uint32_t sfb_u32 = static_cast<uint32_t>(sfb2);
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa_u32), "h"(bidA), "h"(tidA),
          "r"(sfb_u32), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa2; (void)sfb2;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t sm121_pack_bf16_raw(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t lo = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void sm121_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void sm121_cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (src_bytes == 4) *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(gmem_ptr);
    else *reinterpret_cast<uint32_t*>(smem_ptr) = 0u;
#endif
}

__device__ __forceinline__ void sm121_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void sm121_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Branchless positive-only E2M1 quantizer (exact match to f32_to_e2m1_rn for v >= 0!)
__device__ __forceinline__ uint8_t f32_pos_to_e2m1_rn(float a) {
    uint8_t mag = static_cast<uint8_t>(a >= 0.25f)
                + static_cast<uint8_t>(a >= 0.75f)
                + static_cast<uint8_t>(a >= 1.25f)
                + static_cast<uint8_t>(a >= 1.75f)
                + static_cast<uint8_t>(a >= 2.50f)
                + static_cast<uint8_t>(a >= 3.50f)
                + static_cast<uint8_t>(a >= 5.00f);
    return mag;
}

// Streaming evict-first 32-bit global store (prevents 84 MB W1 H_fp4 scratch from evicting L2 weights/Y_f32!)
__device__ __forceinline__ void sm121_st_cs_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

// Vectorized fire-and-forget FP32x2 atomic reduction (sm_90+/sm_121a; requires 8-byte alignment!)
__device__ __forceinline__ void sm121_red_add_f32x2(float* ptr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(ptr,     v0);
    atomicAdd(ptr + 1, v1);
#endif
}

// ============================================================================
// 2a. GPU-Grouped Native SM121a W4A8 (`e4m3 x e2m1`) MoE Prefill Kernel (Upgraded 3-Stage!)
//     - Preserves exact template & parameter signature!
//     - Upgraded to 3-stage cp.async pipeline + latency-hidden SA/SB register prefetch
//       (eliminates synchronous SA/SB DRAM stall before Tensor Core MMAs!)
//     - XOR 16B SMEM swizzle on smem_A reduces bank conflicts with 0 extra SMEM!
// ============================================================================
template <int BM, int BN, int WM, int WN, bool IS_W2>
__global__ void __launch_bounds__(WM * WN * 32) moe_sm121_w4a8_prefill_kernel(
    const uint8_t* const* __restrict__ W_ptrs,   // [512] packed MXFP4 [N, K/2]
    const uint8_t* const* __restrict__ S_ptrs,   // [512] UE8M0 [N, K/32]
    const int32_t* __restrict__ exp_offsets,     // [513]
    const int32_t* __restrict__ token_indices,   // [T * 10]
    const int32_t* __restrict__ out_slot_ids,    // [T * 10]
    const float*   __restrict__ out_weights,     // [T * 10] (used when IS_W2)
    const uint8_t* __restrict__ A_fp8,           // W1: [T, 768]; W2: [T*10, 4096]
    const uint8_t* __restrict__ SA_ue8m0,        // W1: [T, 24];  W2: [T*10, 128]
    void* __restrict__ Y_void,                   // W1: uint8_t* H_fp8 [T*10, 4096]; W2: float* [T, 768]
    uint8_t* __restrict__ SY_ue8m0,              // W1: uint8_t* SH_ue8m0 [T*10, 128]; W2: nullptr
    int N,
    int K) {

    const int exp_id = blockIdx.y; // 0 .. 511
    const int start = exp_offsets[exp_id];
    const int end = exp_offsets[exp_id + 1];
    const int count = end - start;
    if (count <= 0) return;

    constexpr int BK = 64;
    constexpr int STAGES = 3;
    constexpr int THREADS = WM * WN * 32;
    constexpr int W_M_TILES = (BM / WM) / 16;
    constexpr int W_N_TILES = (BN / WN) / 8;
    static_assert(IS_W2 || W_N_TILES == 4, "W1 fused MXFP8 epilogue requires W_N_TILES == 4 (32 elems/warp)");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;

    const int block_n = blockIdx.x * BN;
    const int k_blocks = K >> 5;
    const int num_k_tiles = K / BK;

    const uint8_t* B  = W_ptrs[exp_id];
    const uint8_t* SB = S_ptrs[exp_id];

    __shared__ alignas(128) uint8_t smem_A[STAGES][BM][BK];
    __shared__ alignas(128) uint8_t smem_B[STAGES][BN][BK / 2];
    __shared__ alignas(16)  uint8_t smem_SA[STAGES][BM][2];
    __shared__ alignas(16)  uint8_t smem_SB[STAGES][BN][2];
    __shared__ int32_t s_in_idx[IS_W2 ? 1 : BM];
    __shared__ int32_t s_out_idx[IS_W2 ? BM : 1];
    __shared__ float   s_rw[IS_W2 ? BM : 1];
    (void)out_slot_ids;

    for (int base = 0; base < count; base += BM) {
        const int n_tile = min(BM, count - base);
        for (int r = tid; r < n_tile; r += THREADS) {
            if constexpr (!IS_W2) {
                s_in_idx[r]  = token_indices[start + base + r];
            } else {
                s_out_idx[r] = token_indices[start + base + r];
                s_rw[r]      = out_weights[start + base + r];
            }
        }
        __syncthreads();

        float acc[W_M_TILES][W_N_TILES][4];
#pragma unroll
        for (int im = 0; im < W_M_TILES; ++im)
#pragma unroll
            for (int in = 0; in < W_N_TILES; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        auto issue_ab_async = [&](int stage, int k0) {
            constexpr int A_VEC = (BM * BK) / 16;
#pragma unroll
            for (int idx = tid; idx < A_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (A_fp8 + static_cast<size_t>(row_idx) * K + k0 + c) : A_fp8;
                sm121_cp_async_cg_16(&smem_A[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
            constexpr int B_VEC = (BN * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < B_VEC; idx += THREADS) {
                int r = idx >> 1;
                int c = (idx & 1) << 4;
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (B + static_cast<size_t>(gn) * (K >> 1) + (k0 >> 1) + c) : B;
                sm121_cp_async_cg_16(&smem_B[stage][r][c], gptr, valid ? 16 : 0);
            }
            sm121_cp_async_commit();
        };

        auto load_scales_reg = [&](int k0, uint16_t& sa_out, uint16_t& sb_out) {
            const int kb0 = k0 >> 5;
            sa_out = 0x7F7Fu;
            if (tid < n_tile) {
                int row_idx = IS_W2 ? (start + base + tid) : s_in_idx[tid];
                sa_out = *reinterpret_cast<const uint16_t*>(SA_ue8m0 + static_cast<size_t>(row_idx) * k_blocks + kb0);
            }
            sb_out = 0x7F7Fu;
            if (tid < BN) {
                int gn = block_n + tid;
                if (gn < N) {
                    sb_out = *reinterpret_cast<const uint16_t*>(SB + static_cast<size_t>(gn) * k_blocks + kb0);
                }
            }
        };

        auto store_scales_smem = [&](int stage, uint16_t sa_val, uint16_t sb_val) {
            if (tid < BM) *reinterpret_cast<uint16_t*>(&smem_SA[stage][tid][0]) = sa_val;
            if (tid < BN) *reinterpret_cast<uint16_t*>(&smem_SB[stage][tid][0]) = sb_val;
        };

        // 3-Stage Prologue: prefetch up to 2 tiles before entering main loop
        int prefetch_kt = 0;
        uint16_t sa0 = 0x7F7Fu, sb0 = 0x7F7Fu;
        uint16_t sa1 = 0x7F7Fu, sb1 = 0x7F7Fu;
        if (prefetch_kt < num_k_tiles) {
            issue_ab_async(0, 0);
            load_scales_reg(0, sa0, sb0);
            ++prefetch_kt;
        }
        if (prefetch_kt < num_k_tiles) {
            issue_ab_async(1, BK);
            load_scales_reg(BK, sa1, sb1);
            ++prefetch_kt;
        }
        store_scales_smem(0, sa0, sb0);
        if (prefetch_kt == 2) {
            store_scales_smem(1, sa1, sb1);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int cur = kt % STAGES;
            int nxt_stage = -1;
            uint16_t pref_sa = 0x7F7Fu, pref_sb = 0x7F7Fu;
            if (prefetch_kt < num_k_tiles) {
                nxt_stage = prefetch_kt % STAGES;
                const int nxt_k0 = prefetch_kt * BK;
                issue_ab_async(nxt_stage, nxt_k0);
                // Issue non-blocking scale loads now; store to SMEM AFTER MMAs to hide 100% DRAM latency!
                load_scales_reg(nxt_k0, pref_sa, pref_sb);
                ++prefetch_kt;
            }

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off_a = ks * 32;
                const int k_off_b = ks * 16;

                uint32_t a_reg[W_M_TILES][4];
                uint8_t  sa_reg[W_M_TILES];
#pragma unroll
                for (int im = 0; im < W_M_TILES; ++im) {
                    int rm0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                    int rm1 = rm0 + 8;
                    int sw0 = (rm0 & 3) << 4;
                    int sw1 = (rm1 & 3) << 4;
                    a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_a + 4 * t) ^ sw0]);
                    a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_a + 4 * t) ^ sw1]);
                    a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_a + 16 + 4 * t) ^ sw0]);
                    a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_a + 16 + 4 * t) ^ sw1]);
                    int rm_sf = warp_m * (W_M_TILES * 16) + im * 16 + g + 8 * (lane & 1);
                    sa_reg[im] = smem_SA[cur][rm_sf][ks];
                }
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int rn = warp_n * (W_N_TILES * 8) + in * 8 + g;
                    uint16_t bp0 = *reinterpret_cast<const uint16_t*>(&smem_B[cur][rn][k_off_b + 2 * t]);
                    uint16_t bp1 = *reinterpret_cast<const uint16_t*>(&smem_B[cur][rn][k_off_b + 8 + 2 * t]);
                    uint32_t b0 = sm121_unpack_2fp4_to_mxf8f6f4(bp0);
                    uint32_t b1 = sm121_unpack_2fp4_to_mxf8f6f4(bp1);
                    uint8_t sfb = smem_SB[cur][rn][ks];
#pragma unroll
                    for (int im = 0; im < W_M_TILES; ++im) {
                        sm121_mma_m16n8k32_e4m3_e2m1_ue8m0(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b0, b1,
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            sa_reg[im], sfb);
                    }
                }
            }

            if (nxt_stage >= 0) {
                store_scales_smem(nxt_stage, pref_sa, pref_sb);
            }
            if (kt + 1 < num_k_tiles) {
                if (kt + 2 < num_k_tiles) sm121_cp_async_wait<1>();
                else                      sm121_cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Epilogue
        if constexpr (!IS_W2) {
            uint8_t* Y_fp8 = static_cast<uint8_t*>(Y_void);
            const int n_blocks = N >> 5;
            const int blk_col = (block_n >> 5) + warp_n;
            const int c_warp = block_n + warp_n * 32;

            auto emit_fused_mxfp8_row = [&](int r_local, int half_idx, int im) {
                float vals[4][2];
                float amax = 0.0f;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    float v0 = clamped_relu2(acc[im][in][half_idx * 2 + 0], 16.0f);
                    float v1 = clamped_relu2(acc[im][in][half_idx * 2 + 1], 16.0f);
                    vals[in][0] = v0;
                    vals[in][1] = v1;
                    amax = fmaxf(amax, fmaxf(v0, v1));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                if (r_local < n_tile) {
                    const int out_slot = start + base + r_local;
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    const uint32_t exp  = (bits >> 23) & 0xFFu;
                    const uint32_t mant = bits & 0x7FFFFFu;
                    const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
                    const uint32_t e8m0 = min(exp + round_up, 254u);
                    const float inv_s = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

                    if (t == 0 && blk_col < n_blocks) {
                        SY_ue8m0[static_cast<size_t>(out_slot) * n_blocks + blk_col] = static_cast<uint8_t>(e8m0);
                    }
                    uint8_t* dst_row = Y_fp8 + static_cast<size_t>(out_slot) * N;
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        int c0 = c_warp + in * 8 + 2 * t;
                        if (c0 + 1 < N) {
                            uint16_t packed = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                                make_float2(vals[in][0] * inv_s, vals[in][1] * inv_s), __NV_SATFINITE, __NV_E4M3));
                            *reinterpret_cast<uint16_t*>(dst_row + c0) = packed;
                        }
                    }
                }
            };

#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
                emit_fused_mxfp8_row(r0, 0, im);
                emit_fused_mxfp8_row(r1, 1, im);
            }
        } else {
            float* Y_f = static_cast<float*>(Y_void);
            const bool aligned_v2 = ((N & 1) == 0);
#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int c0 = block_n + warp_n * (W_N_TILES * 8) + in * 8 + 2 * t;
                    if (c0 + 1 < N) {
                        if (r0 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r0]) * N + c0;
                            float rw = s_rw[r0];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][0] * rw, acc[im][in][1] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][0] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][1] * rw);
                            }
                        }
                        if (r1 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r1]) * N + c0;
                            float rw = s_rw[r1];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][2] * rw, acc[im][in][3] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][2] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][3] * rw);
                            }
                        }
                    }
                }
            }
        }
        (void)SY_ue8m0;
        __syncthreads();
    }
}

// ============================================================================
// 2b. GPU-Grouped Native SM121a W4A4 (`e2m1 x e2m1`, m16n8k64, scale_vec::2X) MoE Prefill Turbo!
//     - 2x MMA K-throughput (k=64), ZERO software FP4 unpack/shift, 2x less H_mid DRAM (FP4)!
//     - Adaptive STAGES = (BM >= 128 ? 2 : 3):
//       * W1 <128,128,2,4,false>: 34.5 KiB SMEM -> 2 CTAs/SM on GB10 (2x weight reuse vs BM=64!)
//       * W2 <128, 64,4,2,true>:  26.5 KiB SMEM -> 3 CTAs/SM on GB10!
//     - Contiguous CSR indexing for private H_fp4/SH scratch + evict-first st.global.cs.u32!
//     - Vectorized fire-and-forget red.relaxed.gpu.global.add.v2.f32 for W2 accumulation!
//     - Zero-SMEM Register-Only Fused clamped_relu2 -> Block-32 MXFP4 + warp-transposed 128b stores!
//     - Requires K % 128 == 0 (exact on NemoChonk W1 K=768 and W2 K=4096!)
// ============================================================================
template <int BM, int BN, int WM, int WN, bool IS_W2>
__global__ void __launch_bounds__(WM * WN * 32) moe_sm121_w4a4_prefill_kernel(
    const uint8_t* const* __restrict__ W_ptrs,   // [512] packed MXFP4 [N, K/2]
    const uint8_t* const* __restrict__ S_ptrs,   // [512] UE8M0 [N, K/32]
    const int32_t* __restrict__ exp_offsets,     // [513]
    const int32_t* __restrict__ token_indices,   // [T * 10]
    const int32_t* __restrict__ out_slot_ids,    // [T * 10] (unused: private H_fp4/SH uses contiguous CSR!)
    const float*   __restrict__ out_weights,     // [T * 10] (used when IS_W2)
    const uint8_t* __restrict__ A_fp4,           // W1: [T, 768/2]; W2: [T*10, 4096/2] (CSR order!)
    const uint8_t* __restrict__ SA_ue8m0,        // W1: [T, 24];    W2: [T*10, 128]    (CSR order!)
    void* __restrict__ Y_void,                   // W1: uint8_t* H_fp4 [T*10, 4096/2]; W2: float* [T, 768]
    uint8_t* __restrict__ SY_ue8m0,              // W1: uint8_t* SH_ue8m0 [T*10, 128]; W2: nullptr
    int N,
    int K) {

    const int exp_id = blockIdx.y; // 0 .. 511
    const int start = exp_offsets[exp_id];
    const int end = exp_offsets[exp_id + 1];
    const int count = end - start;
    if (count <= 0) return;

    constexpr int BK = 128; // 2x m16n8k64 = 64 packed bytes = 4 scale blocks/row!
    constexpr int STAGES = (BM >= 128) ? 2 : 3;
    constexpr int THREADS = WM * WN * 32;
    constexpr int W_M_TILES = (BM / WM) / 16;
    constexpr int W_N_TILES = (BN / WN) / 8;
    static_assert(IS_W2 || W_N_TILES == 4, "W1 fused MXFP4 epilogue requires W_N_TILES == 4 (32 elems/warp)");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;

    const int block_n = blockIdx.x * BN;
    const int k_half = K >> 1;
    const int k_blocks = K >> 5;
    const int num_k_tiles = K / BK;

    const uint8_t* B  = W_ptrs[exp_id];
    const uint8_t* SB = S_ptrs[exp_id];

    // W1 <128,128,2,4,false> (STAGES=2): 34.5 KiB <= 48 KiB (2 CTAs/SM!)
    // W2 <128, 64,4,2,true>  (STAGES=2): 26.5 KiB <= 32 KiB (3 CTAs/SM!)
    __shared__ alignas(128) uint8_t smem_A[STAGES][BM][BK / 2];
    __shared__ alignas(128) uint8_t smem_B[STAGES][BN][BK / 2];
    __shared__ alignas(16)  uint8_t smem_SA[STAGES][BM][4];
    __shared__ alignas(16)  uint8_t smem_SB[STAGES][BN][4];
    __shared__ int32_t s_in_idx[IS_W2 ? 1 : BM];
    __shared__ int32_t s_out_idx[IS_W2 ? BM : 1];
    __shared__ float   s_rw[IS_W2 ? BM : 1];
    (void)out_slot_ids;

    for (int base = 0; base < count; base += BM) {
        const int n_tile = min(BM, count - base);
        for (int r = tid; r < n_tile; r += THREADS) {
            if constexpr (!IS_W2) {
                s_in_idx[r]  = token_indices[start + base + r];
            } else {
                s_out_idx[r] = token_indices[start + base + r];
                s_rw[r]      = out_weights[start + base + r];
            }
        }
        __syncthreads();

        float acc[W_M_TILES][W_N_TILES][4];
#pragma unroll
        for (int im = 0; im < W_M_TILES; ++im)
#pragma unroll
            for (int in = 0; in < W_N_TILES; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        auto load_tile_async = [&](int stage, int k0) {
            const int kb0 = k0 >> 5;
            const int k0_half = k0 >> 1;
            constexpr int A_VEC = (BM * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < A_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (A_fp4 + static_cast<size_t>(row_idx) * k_half + k0_half + c) : A_fp4;
                sm121_cp_async_cg_16(&smem_A[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
            constexpr int B_VEC = (BN * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < B_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (B + static_cast<size_t>(gn) * k_half + k0_half + c) : B;
                sm121_cp_async_cg_16(&smem_B[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
#pragma unroll
            for (int r = tid; r < BM; r += THREADS) {
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (SA_ue8m0 + static_cast<size_t>(row_idx) * k_blocks + kb0) : SA_ue8m0;
                sm121_cp_async_ca_4(&smem_SA[stage][r][0], gptr, valid ? 4 : 0);
            }
#pragma unroll
            for (int r = tid; r < BN; r += THREADS) {
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (SB + static_cast<size_t>(gn) * k_blocks + kb0) : SB;
                sm121_cp_async_ca_4(&smem_SB[stage][r][0], gptr, valid ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        auto compute_stage = [&](int cur) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off_bytes = ks * 32; // 64 FP4 elements = 32 bytes

                uint32_t a_reg[W_M_TILES][4];
                uint16_t sa_reg[W_M_TILES];
#pragma unroll
                for (int im = 0; im < W_M_TILES; ++im) {
                    int rm0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                    int rm1 = rm0 + 8;
                    int sw0 = (rm0 & 3) << 4;
                    int sw1 = (rm1 & 3) << 4;
                    a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_bytes + 4 * t) ^ sw0]);
                    a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_bytes + 4 * t) ^ sw1]);
                    a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_bytes + 16 + 4 * t) ^ sw0]);
                    a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_bytes + 16 + 4 * t) ^ sw1]);
                    int rm_sf = warp_m * (W_M_TILES * 16) + im * 16 + g + 8 * (lane & 1);
                    sa_reg[im] = *reinterpret_cast<const uint16_t*>(&smem_SA[cur][rm_sf][ks * 2]);
                }
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int rn = warp_n * (W_N_TILES * 8) + in * 8 + g;
                    int swn = (rn & 3) << 4;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_B[cur][rn][(k_off_bytes + 4 * t) ^ swn]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_B[cur][rn][(k_off_bytes + 16 + 4 * t) ^ swn]);
                    uint16_t sfb = *reinterpret_cast<const uint16_t*>(&smem_SB[cur][rn][ks * 2]);
#pragma unroll
                    for (int im = 0; im < W_M_TILES; ++im) {
                        sm121_mma_m16n8k64_e2m1_e2m1_ue8m0(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b0, b1,
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            sa_reg[im], sfb);
                    }
                }
            }
        };

        if constexpr (STAGES == 2) {
            if (num_k_tiles > 0) {
                load_tile_async(0, 0);
                sm121_cp_async_wait<0>();
                __syncthreads();
            }
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int cur = kt & 1;
                if (kt + 1 < num_k_tiles) {
                    load_tile_async(cur ^ 1, (kt + 1) * BK);
                }
                compute_stage(cur);
                if (kt + 1 < num_k_tiles) {
                    sm121_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else {
            // 3-Stage Full Async Prologue
            int prefetch_kt = 0;
            if (prefetch_kt < num_k_tiles) {
                load_tile_async(0, 0);
                ++prefetch_kt;
            }
            if (prefetch_kt < num_k_tiles) {
                load_tile_async(1, BK);
                ++prefetch_kt;
            }
            if (prefetch_kt == 2) sm121_cp_async_wait<1>();
            else                  sm121_cp_async_wait<0>();
            __syncthreads();

            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int cur = kt % STAGES;
                if (prefetch_kt < num_k_tiles) {
                    load_tile_async(prefetch_kt % STAGES, prefetch_kt * BK);
                    ++prefetch_kt;
                }
                compute_stage(cur);
                if (kt + 1 < num_k_tiles) {
                    if (kt + 2 < num_k_tiles) sm121_cp_async_wait<1>();
                    else                      sm121_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        // Epilogue
        if constexpr (!IS_W2) {
            // ZERO-SMEM Register-Only Fused clamped_relu2 + Block-32 MXFP4 (E2M1 + UE8M0) Epilogue!
            // 4-lane warp-shuffle byte transpose -> 100% coalesced contiguous CSR streaming stores!
            uint8_t* Y_fp4 = static_cast<uint8_t*>(Y_void);
            const int n_blocks = N >> 5;
            const int n_half = N >> 1;
            const int blk_col = (block_n >> 5) + warp_n;
            const int c_warp = block_n + warp_n * 32;
            const int base_lane = lane & ~3;

            auto emit_fused_mxfp4_row = [&](int r_local, int half_idx, int im) {
                float vals[4][2];
                float amax = 0.0f;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    float v0 = clamped_relu2(acc[im][in][half_idx * 2 + 0], 16.0f);
                    float v1 = clamped_relu2(acc[im][in][half_idx * 2 + 1], 16.0f);
                    vals[in][0] = v0;
                    vals[in][1] = v1;
                    amax = fmaxf(amax, fmaxf(v0, v1));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                const uint32_t exp  = (bits >> 23) & 0xFFu;
                const uint32_t mant = bits & 0x7FFFFFu;
                const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
                const uint32_t e8m0 = min(exp + round_up, 254u);
                const float inv_s = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

                uint8_t b[4];
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    uint8_t lo = f32_pos_to_e2m1_rn(vals[in][0] * inv_s);
                    uint8_t hi = f32_pos_to_e2m1_rn(vals[in][1] * inv_s);
                    b[in] = lo | static_cast<uint8_t>(hi << 4);
                }
                // All 32 lanes stay converged for warp-shuffle transpose into coalesced uint32_t words!
                const uint32_t packed4 = static_cast<uint32_t>(b[0])
                                       | (static_cast<uint32_t>(b[1]) << 8)
                                       | (static_cast<uint32_t>(b[2]) << 16)
                                       | (static_cast<uint32_t>(b[3]) << 24);
                const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 0);
                const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 1);
                const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 2);
                const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 3);
                const int sh = t * 8;
                const uint32_t out_u32 = ((p0 >> sh) & 0xFFu)
                                       | (((p1 >> sh) & 0xFFu) << 8)
                                       | (((p2 >> sh) & 0xFFu) << 16)
                                       | (((p3 >> sh) & 0xFFu) << 24);

                if (r_local < n_tile && blk_col < n_blocks) {
                    const int pos = start + base + r_local;
                    if (t == 0) {
                        SY_ue8m0[static_cast<size_t>(pos) * n_blocks + blk_col] = static_cast<uint8_t>(e8m0);
                    }
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(Y_fp4 + static_cast<size_t>(pos) * n_half);
                    sm121_st_cs_u32(&dst_u32[(c_warp >> 3) + t], out_u32);
                }
            };

#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
                emit_fused_mxfp4_row(r0, 0, im);
                emit_fused_mxfp4_row(r1, 1, im);
            }
        } else {
            float* Y_f = static_cast<float*>(Y_void);
            const bool aligned_v2 = ((N & 1) == 0);
#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int c0 = block_n + warp_n * (W_N_TILES * 8) + in * 8 + 2 * t;
                    if (c0 + 1 < N) {
                        if (r0 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r0]) * N + c0;
                            float rw = s_rw[r0];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][0] * rw, acc[im][in][1] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][0] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][1] * rw);
                            }
                        }
                        if (r1 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r1]) * N + c0;
                            float rw = s_rw[r1];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][2] * rw, acc[im][in][3] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][2] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][3] * rw);
                            }
                        }
                    }
                }
            }
        }
        (void)SY_ue8m0;
        __syncthreads();
    }
}

// Runtime-selectable MoE Prefill Dispatcher (W4A4 Turbo OR W4A8 Exact Fallback!)
// Reuses existing d_moe_a_fp8_ / d_moe_h_fp8_ scratch buffers with ZERO extra VRAM!
inline void launch_moe_sm121_prefill(
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_topk_ids, const float* d_topk_w,
    int32_t* d_pf_offsets, int32_t* d_pf_toks, int32_t* d_pf_slots, float* d_pf_weights,
    const __nv_bfloat16* d_lat_in_bf16,
    uint8_t* d_moe_a_buf, uint8_t* d_moe_sa,
    uint8_t* d_moe_h_buf, uint8_t* d_moe_sh,
    float* d_lat_out_f32,
    int T, int num_experts, int top_k, int N_mid, int K_lat,
    bool use_w4a4,
    cudaStream_t stream) {

    const size_t lat_elems = static_cast<size_t>(T) * K_lat;
    cudaMemsetAsync(d_lat_out_f32, 0, lat_elems * sizeof(float), stream);

    const size_t a_blocks = static_cast<size_t>(T) * (K_lat >> 5);
    const bool run_w4a4 = use_w4a4 && ((K_lat & 127) == 0) && ((N_mid & 127) == 0);
    if (run_w4a4) {
        quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((a_blocks + 7) / 8), 256, 0, stream>>>(
            d_lat_in_bf16, d_moe_a_buf, d_moe_sa, T, K_lat);
    } else {
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((a_blocks + 7) / 8), 256, 0, stream>>>(
            d_lat_in_bf16, d_moe_a_buf, d_moe_sa, T, K_lat);
    }
    build_moe_prefill_groups_kernel<<<1, 512, 0, stream>>>(
        d_topk_ids, d_topk_w, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights, T * top_k);

    if (T >= 1024) {
        if (run_w4a4) {
            dim3 g1(N_mid / 128, num_experts);
            dim3 g2((K_lat + 63) / 64, num_experts);
            moe_sm121_w4a4_prefill_kernel<128, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<128, 64, 4, 2, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            dim3 g1(N_mid / 128, num_experts);
            dim3 g2(K_lat / 128, num_experts);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    } else if (T >= 512) {
        dim3 g1(N_mid / 128, num_experts);
        dim3 g2(K_lat / 128, num_experts);
        if (run_w4a4) {
            moe_sm121_w4a4_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    } else {
        dim3 g1(N_mid / 64, num_experts);
        dim3 g2(K_lat / 64, num_experts);
        if (run_w4a4) {
            moe_sm121_w4a4_prefill_kernel<32, 64, 2, 2, false><<<g1, 128, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<32, 64, 2, 2, true><<<g2, 128, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            moe_sm121_w4a8_prefill_kernel<32, 64, 2, 2, false><<<g1, 128, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<32, 64, 2, 2, true><<<g2, 128, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    }
}

// ============================================================================
// 3. Native Fused 3-Householder Chunk-WY GDP Prefill (V2 Turbo!)
//    Exact SPEC.md §5.3:
//      Stage 0+1 Fused: gdp_chunk_wy_prep_fused_kernel (eliminates 519 MB/L Q/K/V_conv DRAM!)
//                       + precomputed expf tables + Blocked 16x16 FP32 WY Inversion (9 barriers vs 94!)
//                       + BF16 Tensor Core K@K^T, Q@K^T, T@K, T@V + vectorized stores!
//      Stage 0b:        gdp_conv1d_update_state_kernel (<0.004 ms tail state commit)
//      Stage 2:         gdp_chunk_scan_out_kernel (Register-Resident FP32 S + 100% cp.async Overlapped!)
//      Stage 3:         gdp_rmsnorm_gated_prefill_kernel (Vectorized BF16x2!)
// ============================================================================
struct GdpChunkWorkspace {
    __nv_bfloat16* Q_conv = nullptr;      // [max_T, 3072] (unused by V2 fused prep; kept for compat!)
    __nv_bfloat16* K_conv = nullptr;      // [max_T, 9216]
    __nv_bfloat16* V_conv = nullptr;      // [max_T, 4608]
    __nv_bfloat16* O_raw  = nullptr;      // [max_T, 1536]
    __nv_bfloat16* W_wy   = nullptr;      // [max_chunks, 24, 48, 128]
    __nv_bfloat16* U_wy   = nullptr;      // [max_chunks, 24, 48, 64]
    __nv_bfloat16* K_end  = nullptr;      // [max_chunks, 24, 48, 128]
    __nv_bfloat16* Q_sc   = nullptr;      // [max_chunks, 24, 16, 128]
    __nv_bfloat16* P_intra = nullptr;     // [max_chunks, 24, 16, 48]
    float*         chunk_decay = nullptr; // [max_chunks, 24]
    int max_T = 0;
};

__device__ __forceinline__ float sm121_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sm121_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Legacy Stage 0a (preserved for exact API compatibility)
__global__ void gdp_conv1d_silu_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128] (read-only!)
    const __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384] (read-only!)
    const __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192] (read-only!)
    __nv_bfloat16* __restrict__ Q_out,              // [T, 3072]
    __nv_bfloat16* __restrict__ K_out,              // [T, 9216]
    __nv_bfloat16* __restrict__ V_out,              // [T, 4608]
    int T) {

    const int ch_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch_global >= 16896) return;
    const int t_start = blockIdx.y * 64;
    if (t_start >= T) return;
    const int t_end = min(T, t_start + 64);

    const __nv_bfloat16* cw_ptr = nullptr;
    const __nv_bfloat16* state_s0 = nullptr;
    const __nv_bfloat16* state_s1 = nullptr;
    const __nv_bfloat16* state_s2 = nullptr;
    __nv_bfloat16* dst_base = nullptr;
    int dst_stride = 0;

    if (ch_global < 3072) {
        int ch = ch_global;
        int h = ch >> 7, d = ch & 127;
        cw_ptr = q_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 128;
        state_s0 = conv_q_state + head_off + 0 * 128 + d;
        state_s1 = conv_q_state + head_off + 1 * 128 + d;
        state_s2 = conv_q_state + head_off + 2 * 128 + d;
        dst_base = Q_out + ch;
        dst_stride = 3072;
    } else if (ch_global < 12288) {
        int ch = ch_global - 3072;
        int h = ch / 384, d = ch % 384;
        cw_ptr = k_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 384;
        state_s0 = conv_k_state + head_off + 0 * 384 + d;
        state_s1 = conv_k_state + head_off + 1 * 384 + d;
        state_s2 = conv_k_state + head_off + 2 * 384 + d;
        dst_base = K_out + ch;
        dst_stride = 9216;
    } else {
        int ch = ch_global - 12288;
        int h = ch / 192, d = ch % 192;
        cw_ptr = v_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 192;
        state_s0 = conv_v_state + head_off + 0 * 192 + d;
        state_s1 = conv_v_state + head_off + 1 * 192 + d;
        state_s2 = conv_v_state + head_off + 2 * 192 + d;
        dst_base = V_out + ch;
        dst_stride = 4608;
    }

    const float w0 = __bfloat162float(cw_ptr[0]);
    const float w1 = __bfloat162float(cw_ptr[1]);
    const float w2 = __bfloat162float(cw_ptr[2]);
    const float w3 = __bfloat162float(cw_ptr[3]);

    __nv_bfloat16 s0, s1, s2;
    if (t_start == 0) {
        s0 = *state_s0; s1 = *state_s1; s2 = *state_s2;
    } else {
        s0 = qkvz[static_cast<size_t>(t_start - 3) * 18432 + ch_global];
        s1 = qkvz[static_cast<size_t>(t_start - 2) * 18432 + ch_global];
        s2 = qkvz[static_cast<size_t>(t_start - 1) * 18432 + ch_global];
    }

    for (int t = t_start; t < t_end; ++t) {
        __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(t) * 18432 + ch_global];
        float u = __bfloat162float(s0) * w0
                + __bfloat162float(s1) * w1
                + __bfloat162float(s2) * w2
                + __bfloat162float(x_cur) * w3;
        s0 = s1; s1 = s2; s2 = x_cur;
        dst_base[static_cast<size_t>(t) * dst_stride] = __float2bfloat16_rn(sm121_silu(u));
    }
}

// Stage 0b: Zero-Race Conv State Tail Commit (Grid = 66, Block = 256, <0.004 ms!)
__global__ void gdp_conv1d_update_state_kernel(
    const __nv_bfloat16* __restrict__ qkvz,   // [T, 18432]
    __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128]
    __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384]
    __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192]
    int T) {

    const int ch_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch_global >= 16896 || T <= 0) return;

    __nv_bfloat16* state_s0 = nullptr;
    __nv_bfloat16* state_s1 = nullptr;
    __nv_bfloat16* state_s2 = nullptr;
    if (ch_global < 3072) {
        int ch = ch_global, h = ch >> 7, d = ch & 127;
        size_t head_off = static_cast<size_t>(h) * 3 * 128;
        state_s0 = conv_q_state + head_off + 0 * 128 + d;
        state_s1 = conv_q_state + head_off + 1 * 128 + d;
        state_s2 = conv_q_state + head_off + 2 * 128 + d;
    } else if (ch_global < 12288) {
        int ch = ch_global - 3072, h = ch / 384, d = ch % 384;
        size_t head_off = static_cast<size_t>(h) * 3 * 384;
        state_s0 = conv_k_state + head_off + 0 * 384 + d;
        state_s1 = conv_k_state + head_off + 1 * 384 + d;
        state_s2 = conv_k_state + head_off + 2 * 384 + d;
    } else {
        int ch = ch_global - 12288, h = ch / 192, d = ch % 192;
        size_t head_off = static_cast<size_t>(h) * 3 * 192;
        state_s0 = conv_v_state + head_off + 0 * 192 + d;
        state_s1 = conv_v_state + head_off + 1 * 192 + d;
        state_s2 = conv_v_state + head_off + 2 * 192 + d;
    }

    if (T >= 3) {
        *state_s0 = qkvz[static_cast<size_t>(T - 3) * 18432 + ch_global];
        *state_s1 = qkvz[static_cast<size_t>(T - 2) * 18432 + ch_global];
        *state_s2 = qkvz[static_cast<size_t>(T - 1) * 18432 + ch_global];
    } else if (T == 2) {
        *state_s0 = *state_s2;
        *state_s1 = qkvz[static_cast<size_t>(0) * 18432 + ch_global];
        *state_s2 = qkvz[static_cast<size_t>(1) * 18432 + ch_global];
    } else {
        *state_s0 = *state_s1;
        *state_s1 = *state_s2;
        *state_s2 = qkvz[static_cast<size_t>(0) * 18432 + ch_global];
    }
}

// Shared device body for Stage 1 Chunk-WY Tensor Core Prep (used by BOTH fused & legacy kernels!)
// Expects sQ_bf16[16][128], sK_bf16[48][136], sV_bf16[48][72] populated with post-SiLU BF16 values
// and sG[16], sBeta[48], sExpG[16], sExpGend[16], sDecayDiff[16][16] populated!
__device__ __forceinline__ void gdp_chunk_wy_prep_tc_core(
    __nv_bfloat16 sQ_bf16[16][128],
    __nv_bfloat16 sK_bf16[48][136],
    __nv_bfloat16 sV_bf16[48][72],
    float         sT[48][49],
    __nv_bfloat16 sT_bf16[48][48],
    const float   sBeta[48],
    const float   sExpG[16],
    const float   sExpGend[16],
    const float   sDecayDiff[16][16],
    GdpChunkWorkspace ws,
    int64_t ch_idx) {

    constexpr int kK = 128, kV = 64, kC = 16, kM = 48;
    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // 1. L2-norm Q (in-place -> sQ_bf16) + FUSED vectorized Q_sc write!
    __nv_bfloat16* out_Qsc = ws.Q_sc + ch_idx * kC * kK;
    for (int r = warp_id; r < kC; r += 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&sQ_bf16[r][lane * 4]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv = rsqrtf(sq + 1e-6f) * q_scale;
        const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
        __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
        __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
        *reinterpret_cast<uint2*>(&sQ_bf16[r][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
        const float eg = sExpG[r];
        __nv_bfloat162 qb0 = __floats2bfloat162_rn(n0 * eg, n1 * eg);
        __nv_bfloat162 qb1 = __floats2bfloat162_rn(n2 * eg, n3 * eg);
        reinterpret_cast<uint2*>(out_Qsc + r * kK)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qb0), *reinterpret_cast<const uint32_t*>(&qb1));
    }

    // 2. L2-norm K (in-place -> sK_bf16) + FUSED vectorized K_end write!
    __nv_bfloat16* out_Kend = ws.K_end + ch_idx * kM * kK;
    for (int p = warp_id; p < kM; p += 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&sK_bf16[p][lane * 4]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv = rsqrtf(sq + 1e-6f);
        const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
        __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
        __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
        *reinterpret_cast<uint2*>(&sK_bf16[p][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
        const float ege = sExpGend[p / 3];
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(n0 * ege, n1 * ege);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(n2 * ege, n3 * ege);
        reinterpret_cast<uint2*>(out_Kend + p * kK)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }
    __syncthreads();

    // 3. Tensor Core K @ K^T -> strictly lower-triangular sT[48][48] (12 tiles = 3 tiles/warp!)
    //    Zero upper triangle tiles cleanly first
    for (int idx = tid; idx < kM * kM; idx += 128) {
        int p = idx / kM, q = idx % kM;
        if (q >= p) sT[p][q] = 0.0f;
    }
#pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        const int idx = ti * 4 + warp_id;
        const int im = (idx < 2) ? 0 : ((idx < 6) ? 1 : 2);
        const int in = (idx < 2) ? idx : ((idx < 6) ? (idx - 2) : (idx - 6));
        const int r0 = im * 16 + g, r1 = r0 + 8;
        const int n0 = in * 8;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < kK; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r0][k0 + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r1][k0 + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r0][k0 + 8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r1][k0 + 8 + 2 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 8 + 2 * t]);
            sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int c0 = n0 + 2 * t, c1 = c0 + 1;
        const int lr0 = r0 / 3, lr1 = r1 / 3;
        const int lc0 = c0 / 3, lc1 = c1 / 3;
        if (c0 < r0) sT[r0][c0] = sBeta[r0] * sDecayDiff[lr0][lc0] * d0;
        if (c1 < r0) sT[r0][c1] = sBeta[r0] * sDecayDiff[lr0][lc1] * d1;
        if (c0 < r1) sT[r1][c0] = sBeta[r1] * sDecayDiff[lr1][lc0] * d2;
        if (c1 < r1) sT[r1][c1] = sBeta[r1] * sDecayDiff[lr1][lc1] * d3;
    }

    // 4. Tensor Core Q @ K^T -> ws.P_intra[16][48] (6 tiles across 4 warps, coalesced bf16x2 stores!)
    __nv_bfloat16* out_P = ws.P_intra + ch_idx * kC * kM;
    for (int in = warp_id; in < 6; in += 4) {
        const int n0 = in * 8;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < kK; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g    ][k0 + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g + 8][k0 + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g    ][k0 + 8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g + 8][k0 + 8 + 2 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 8 + 2 * t]);
            sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int c0 = n0 + 2 * t, c1 = c0 + 1;
        const int r0 = g, r1 = g + 8;
        float v0 = (c0 <= r0 * 3 + 2) ? (sDecayDiff[r0][c0 / 3] * d0) : 0.0f;
        float v1 = (c1 <= r0 * 3 + 2) ? (sDecayDiff[r0][c1 / 3] * d1) : 0.0f;
        float v2 = (c0 <= r1 * 3 + 2) ? (sDecayDiff[r1][c0 / 3] * d2) : 0.0f;
        float v3 = (c1 <= r1 * 3 + 2) ? (sDecayDiff[r1][c1 / 3] * d3) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(out_P + r0 * kM + c0) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(out_P + r1 * kM + c0) = __floats2bfloat162_rn(v2, v3);
    }
    __syncthreads();

    // 5. Blocked 3x(16x16) Exact FP32 Lower-Triangular Inversion: sT = (I + L)^{-1}
    //    (9 __syncthreads() instead of 94, 100% warp-shuffle register inner loop on diagonal blocks!)
    if (warp_id < 3 && lane < 16) {
        const int b0 = warp_id * 16;
        const int q = lane;
        float T_col[16];
        T_col[0] = (q == 0) ? 1.0f : 0.0f;
        for (int p = 1; p < 16; ++p) {
            float l_pr = (q < p) ? sT[b0 + p][b0 + q] : 0.0f;
            float sum = l_pr;
            for (int r = 1; r < p; ++r) {
                float l_p_r = __shfl_sync(0xFFFFu, l_pr, r);
                if (r > q) sum = fmaf(l_p_r, T_col[r], sum);
            }
            T_col[p] = (q < p) ? -sum : ((q == p) ? 1.0f : 0.0f);
        }
#pragma unroll
        for (int p = 0; p < 16; ++p) sT[b0 + p][b0 + q] = T_col[p];
    }
    __syncthreads();

    // M10 = L10 @ T00 -> T10 = -T11 @ M10 (256 elems = 2 elems/thread across all 128 threads!)
    {
        float m10[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float acc = 0.0f;
            for (int r = col; r < 16; ++r) acc = fmaf(sT[16 + row][r], sT[r][col], acc);
            m10[e] = acc;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            sT[16 + (idx >> 4)][idx & 15] = m10[e];
        }
        __syncthreads();
        float t10[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float acc = 0.0f;
            for (int r = 0; r <= row; ++r) acc = fmaf(sT[16 + row][16 + r], sT[16 + r][col], acc);
            t10[e] = -acc;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            sT[16 + (idx >> 4)][idx & 15] = t10[e];
        }
        __syncthreads();
    }

    // M20 = L20 @ T00 + L21 @ T10  AND  M21 = L21 @ T11  (parallel, 512 elems = 4/thread!)
    {
        float m20[2], m21[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float a20 = 0.0f, a21 = 0.0f;
            for (int r = col; r < 16; ++r) {
                a20 = fmaf(sT[32 + row][r],      sT[r][col],      a20);
                a21 = fmaf(sT[32 + row][16 + r], sT[16 + r][16 + col], a21);
            }
            for (int r = 0; r < 16; ++r) {
                a20 = fmaf(sT[32 + row][16 + r], sT[16 + r][col], a20);
            }
            m20[e] = a20;
            m21[e] = a21;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            sT[32 + row][col]      = m20[e];
            sT[32 + row][16 + col] = m21[e];
        }
        __syncthreads();

        float t20[2], t21[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float a20 = 0.0f, a21 = 0.0f;
            for (int r = 0; r <= row; ++r) {
                float tv = sT[32 + row][32 + r];
                a20 = fmaf(tv, sT[32 + r][col],      a20);
                a21 = fmaf(tv, sT[32 + r][16 + col], a21);
            }
            t20[e] = -a20;
            t21[e] = -a21;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            sT[32 + row][col]      = t20[e];
            sT[32 + row][16 + col] = t21[e];
        }
        __syncthreads();
    }

    // 6. Convert sT -> sT_bf16 (lower-triangular), scale sK_bf16 *= beta*exp(G) and sV_bf16 *= beta in-place!
    for (int idx = tid; idx < kM * kM; idx += 128) {
        int p = idx / kM, q = idx % kM;
        sT_bf16[p][q] = (q <= p) ? __float2bfloat16_rn(sT[p][q]) : __float2bfloat16_rn(0.0f);
    }
    for (int idx = tid; idx < (kM * kK) / 2; idx += 128) {
        int p = idx >> 6, d = (idx & 63) << 1;
        const float sc = sBeta[p] * sExpG[p / 3];
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sK_bf16[p][d]));
        *reinterpret_cast<__nv_bfloat162*>(&sK_bf16[p][d]) = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    }
    for (int idx = tid; idx < (kM * kV) / 2; idx += 128) {
        int p = idx >> 5, d = (idx & 31) << 1;
        const float b = sBeta[p];
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sV_bf16[p][d]));
        *reinterpret_cast<__nv_bfloat162*>(&sV_bf16[p][d]) = __floats2bfloat162_rn(f2.x * b, f2.y * b);
    }
    __syncthreads();

    // 7. Tensor Core W_wy = sT_bf16 @ sK_scaled ([48, 48] @ [48, 128]) -> coalesced bf16x2 stores!
    //    Exploits lower-triangular sT_bf16 (k0 <= im*16 -> 33% fewer MMAs!)
    __nv_bfloat16* out_W = ws.W_wy + ch_idx * kM * kK;
    {
        const int d_base = warp_id * 32;
#pragma unroll
        for (int im = 0; im < 3; ++im) {
            const int r0 = im * 16 + g, r1 = r0 + 8;
            float acc[4][4] = {{0}};
            for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sK_bf16[k0 + 2 * t    ][dc], sK_bf16[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sK_bf16[k0 + 8 + 2 * t][dc], sK_bf16[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                }
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                int c0 = d_base + in * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(out_W + r0 * kK + c0) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                *reinterpret_cast<__nv_bfloat162*>(out_W + r1 * kK + c0) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
            }
        }
    }

    // 8. Tensor Core U_wy = sT_bf16 @ sV_scaled ([48, 48] @ [48, 64]) -> coalesced bf16x2 stores!
    __nv_bfloat16* out_U = ws.U_wy + ch_idx * kM * kV;
    {
        const int d_base = warp_id * 16;
#pragma unroll
        for (int im = 0; im < 3; ++im) {
            const int r0 = im * 16 + g, r1 = r0 + 8;
            float acc[2][4] = {{0}};
            for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sV_bf16[k0 + 2 * t    ][dc], sV_bf16[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sV_bf16[k0 + 8 + 2 * t][dc], sV_bf16[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                }
            }
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                int c0 = d_base + in * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(out_U + r0 * kV + c0) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                *reinterpret_cast<__nv_bfloat162*>(out_U + r1 * kV + c0) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
            }
        }
    }
}

// Stage 0+1 FUSED (NEW V2 Turbo!): Conv1d (W=4) + SiLU + L2-norm + g/beta + Blocked-16x16 WY + TC Prep!
//   Eliminates 519 MB/layer (16.6 GB across 32 layers) of Q_conv / K_conv / V_conv DRAM traffic!
//   Grid = (num_chunks, H=24), Block = 128 threads, 38.4 KiB static SMEM -> 2 CTAs/SM on GB10!
__global__ void __launch_bounds__(128) gdp_chunk_wy_prep_fused_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128] (read-only!)
    const __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384] (read-only!)
    const __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192] (read-only!)
    const __nv_bfloat16* __restrict__ ab_in,        // [T, 96]
    const __nv_bfloat16* __restrict__ A_log,        // [24]
    const __nv_bfloat16* __restrict__ dt_bias,      // [24]
    GdpChunkWorkspace ws,
    int T) {

    constexpr int kH = 24, kK = 128, kV = 64, kC = 16, kM = 48;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int t0 = c * kC;
    const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;

    __shared__ alignas(16) __nv_bfloat16 sQ_bf16[kC][kK];
    __shared__ alignas(16) __nv_bfloat16 sK_bf16[kM][kK + 8];
    __shared__ alignas(16) __nv_bfloat16 sV_bf16[kM][kV + 8];
    __shared__ alignas(16) float         sT[kM][kM + 1];
    __shared__ alignas(16) __nv_bfloat16 sT_bf16[kM][kM];
    __shared__ float sG[kC];
    __shared__ float sBeta[kM];
    __shared__ float sExpG[kC];
    __shared__ float sExpGend[kC];
    __shared__ float sDecayDiff[kC][kC];

    // 1. Decay & Beta + precomputed expf tables (16+16+136 expf instead of 16,232!)
    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);

    if (tid < kC) {
        int gt = t0 + tid;
        float g_val = 0.0f;
        if (gt < T) {
            float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
            g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
        }
        sG[tid] = g_val;
    }
    if (tid < kM) {
        int lt = tid / 3;
        int j  = tid % 3;
        int gt = t0 + lt;
        float bv = 0.0f;
        if (gt < T) {
            float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
            bv = 1.0f / (1.0f + expf(-bl));
        }
        sBeta[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kC; ++i) {
            acc += sG[i];
            sG[i] = acc;
        }
        ws.chunk_decay[ch_idx] = expf(acc);
    }
    __syncthreads();

    if (tid < kC) {
        sExpG[tid]    = expf(sG[tid]);
        sExpGend[tid] = expf(sG[kC - 1] - sG[tid]);
    }
    for (int idx = tid; idx < kC * kC; idx += 128) {
        int r = idx >> 4, q = idx & 15;
        sDecayDiff[r][q] = (r >= q) ? expf(sG[r] - sG[q]) : 0.0f;
    }

    // 2. Fused Causal Depthwise Conv1d (W=4) + SiLU directly from qkvz into SMEM!
    //    2a. Q (128 channels = 1 channel/thread, 100% coalesced 256B loads!)
    {
        const int d = tid;
        const int ch_q = h * 128 + d;
        const __nv_bfloat16* cw = q_cw + static_cast<size_t>(ch_q) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + d;
            s0 = conv_q_state[hoff + 0 * 128];
            s1 = conv_q_state[hoff + 1 * 128];
            s2 = conv_q_state[hoff + 2 * 128];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + ch_q];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + ch_q];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + ch_q];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + ch_q];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sQ_bf16[lt][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sQ_bf16[lt][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }

    //    2b. K (384 channels = 3 Householder vectors x 128 dims, 100% coalesced!)
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid;
        const int ch_k = h * 384 + j * 128 + d;
        const int col_qkvz = 3072 + ch_k;
        const __nv_bfloat16* cw = k_cw + static_cast<size_t>(ch_k) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + j * 128 + d;
            s0 = conv_k_state[hoff + 0 * 384];
            s1 = conv_k_state[hoff + 1 * 384];
            s2 = conv_k_state[hoff + 2 * 384];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + col_qkvz];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + col_qkvz];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + col_qkvz];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + col_qkvz];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sK_bf16[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sK_bf16[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }

    //    2c. V (192 channels = 3 x 64 dims -> 2 coalesced passes across 128 threads!)
    for (int cv = tid; cv < 192; cv += 128) {
        const int j = cv >> 6;
        const int d = cv & 63;
        const int ch_v = h * 192 + cv;
        const int col_qkvz = 12288 + ch_v;
        const __nv_bfloat16* cw = v_cw + static_cast<size_t>(ch_v) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            s0 = conv_v_state[hoff + 0 * 192];
            s1 = conv_v_state[hoff + 1 * 192];
            s2 = conv_v_state[hoff + 2 * 192];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + col_qkvz];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + col_qkvz];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + col_qkvz];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + col_qkvz];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sV_bf16[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sV_bf16[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // 3. Run Tensor Core WY Prep Core (L2-norm + K@K^T + Q@K^T + Blocked 16x16 Inv + W_wy + U_wy!)
    gdp_chunk_wy_prep_tc_core(sQ_bf16, sK_bf16, sV_bf16, sT, sT_bf16, sBeta, sExpG, sExpGend, sDecayDiff, ws, ch_idx);
}

// Legacy Stage 1 (EXACT signature preserved, upgraded internally with TC core + Blocked 16x16 Inv!)
__global__ void __launch_bounds__(128) gdp_chunk_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ Q_in,   // [T, 24, 128]
    const __nv_bfloat16* __restrict__ K_in,   // [T, 24, 3, 128]
    const __nv_bfloat16* __restrict__ V_in,   // [T, 24, 3, 64]
    const __nv_bfloat16* __restrict__ ab_in,  // [T, 96] = [a_decay(24) | b_beta(72)]
    const __nv_bfloat16* __restrict__ A_log,  // [24] BF16
    const __nv_bfloat16* __restrict__ dt_bias,// [24] BF16
    GdpChunkWorkspace ws,
    int T) {

    constexpr int kH = 24, kK = 128, kV = 64, kHH = 3, kC = 16, kM = 48;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int t0 = c * kC;
    const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;

    __shared__ alignas(16) __nv_bfloat16 sQ_bf16[kC][kK];
    __shared__ alignas(16) __nv_bfloat16 sK_bf16[kM][kK + 8];
    __shared__ alignas(16) __nv_bfloat16 sV_bf16[kM][kV + 8];
    __shared__ alignas(16) float         sT[kM][kM + 1];
    __shared__ alignas(16) __nv_bfloat16 sT_bf16[kM][kM];
    __shared__ float sG[kC];
    __shared__ float sBeta[kM];
    __shared__ float sExpG[kC];
    __shared__ float sExpGend[kC];
    __shared__ float sDecayDiff[kC][kC];

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);

    if (tid < kC) {
        int gt = t0 + tid;
        float g_val = 0.0f;
        if (gt < T) {
            float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
            g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
        }
        sG[tid] = g_val;
    }
    if (tid < kM) {
        int lt = tid / 3, j = tid % 3;
        int gt = t0 + lt;
        float bv = 0.0f;
        if (gt < T) {
            float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
            bv = 1.0f / (1.0f + expf(-bl));
        }
        sBeta[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kC; ++i) {
            acc += sG[i];
            sG[i] = acc;
        }
        ws.chunk_decay[ch_idx] = expf(acc);
    }
    __syncthreads();

    if (tid < kC) {
        sExpG[tid]    = expf(sG[tid]);
        sExpGend[tid] = expf(sG[kC - 1] - sG[tid]);
    }
    for (int idx = tid; idx < kC * kC; idx += 128) {
        int r = idx >> 4, q = idx & 15;
        sDecayDiff[r][q] = (r >= q) ? expf(sG[r] - sG[q]) : 0.0f;
    }

    // Load Q, K, V via 128-bit uint4 into SMEM
    for (int idx = tid; idx < (kC * kK) / 8; idx += 128) {
        int r = idx >> 4, d = (idx & 15) << 3;
        int gt = t0 + r;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(Q_in + (static_cast<size_t>(gt) * kH + h) * kK + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ_bf16[r][d]) = v;
    }
    for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
        int p = idx >> 4, d = (idx & 15) << 3;
        int lt = p / 3, j = p % 3, gt = t0 + lt;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(K_in + ((static_cast<size_t>(gt) * kH + h) * kHH + j) * kK + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sK_bf16[p][d]) = v;
    }
    for (int idx = tid; idx < (kM * kV) / 8; idx += 128) {
        int p = idx >> 3, d = (idx & 7) << 3;
        int lt = p / 3, j = p % 3, gt = t0 + lt;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(V_in + ((static_cast<size_t>(gt) * kH + h) * kHH + j) * kV + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV_bf16[p][d]) = v;
    }
    __syncthreads();

    gdp_chunk_wy_prep_tc_core(sQ_bf16, sK_bf16, sV_bf16, sT, sT_bf16, sBeta, sExpG, sExpGend, sDecayDiff, ws, ch_idx);
}

// Stage 2: Persistent 48-CTA Resident-State BF16 Tensor Core Scan (V2 Turbo!)
//   - EXACT same signature as V1!
//   - FP32 state S[32][128] kept 100% IN REGISTERS (s_reg[2][4][4] = 32 regs) -> frees 16 KiB SMEM!
//   - Double-buffered sWK[2][48][136] + sU[48][32] inside 45.75 KiB static SMEM (< 48 KiB)!
//   - 100% cp.async overlap: K(c) prefetches during Step 1+2; W/Q/P/U(c+1) prefetch during Step 3!
//   - Coalesced __nv_bfloat162 stores for O_out!
__global__ void __launch_bounds__(128) gdp_chunk_scan_out_kernel(
    const GdpChunkWorkspace ws,
    float*         __restrict__ ssm_state, // [24, 64, 128] FP32 (in/out)
    __nv_bfloat16* __restrict__ O_out,     // [T, 24, 64] BF16
    int T, int num_chunks) {

    constexpr int kH = 24, kK = 128, kV = 64, kC = 16, kM = 48;
    const int vh  = blockIdx.x;
    const int h   = blockIdx.y;
    const int v0  = vh * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int d_base = warp_id * 32;

    // 45.75 KiB static SMEM (< 48 KiB default, 0 dynamic config!)
    __shared__ alignas(16) __nv_bfloat16 sS_bf16[32][kK];       //  8,192 B
    __shared__ alignas(16) __nv_bfloat16 sWK[2][kM][kK + 8];    // 26,112 B (0: W_wy, 1: K_end)
    __shared__ alignas(16) __nv_bfloat16 sDelta[kM][32 + 8];    //  3,840 B (+8 pad = 0 bank conflicts!)
    __shared__ alignas(16) __nv_bfloat16 sU[kM][32];            //  3,072 B (cp.async preloaded U_wy!)
    __shared__ alignas(16) __nv_bfloat16 sQsc[kC][kK];          //  4,096 B
    __shared__ alignas(16) __nv_bfloat16 sP[kC][kM];            //  1,536 B

    // Load FP32 state S[32][128] ONCE directly into registers s_reg[2][4][4] + populate sS_bf16!
    float* state_ptr = ssm_state + (static_cast<size_t>(h) * kV + v0) * kK;
    float s_reg[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = d_base + in * 8 + 2 * t;
            float2 v01 = *reinterpret_cast<const float2*>(state_ptr + r0 * kK + c0);
            float2 v23 = *reinterpret_cast<const float2*>(state_ptr + r1 * kK + c0);
            s_reg[im][in][0] = v01.x;
            s_reg[im][in][1] = v01.y;
            s_reg[im][in][2] = v23.x;
            s_reg[im][in][3] = v23.y;
            *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r0][c0]) = __floats2bfloat162_rn(v01.x, v01.y);
            *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r1][c0]) = __floats2bfloat162_rn(v23.x, v23.y);
        }
    }

    auto issue_chunk_head_async = [&](int chunk_c) {
        const int64_t cidx = static_cast<int64_t>(chunk_c) * kH + h;
        const __nv_bfloat16* W_p = ws.W_wy    + cidx * kM * kK;
        const __nv_bfloat16* U_p = ws.U_wy    + cidx * kM * kV;
        const __nv_bfloat16* Q_p = ws.Q_sc    + cidx * kC * kK;
        const __nv_bfloat16* P_p = ws.P_intra + cidx * kC * kM;

        for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sWK[0][r][d], W_p + idx * 8, 16);
        }
        for (int idx = tid; idx < (kM * 32) / 8; idx += 128) {
            int r = idx >> 2, d = (idx & 3) << 3;
            sm121_cp_async_cg_16(&sU[r][d], U_p + r * kV + v0 + d, 16);
        }
        for (int idx = tid; idx < (kC * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sQsc[r][d], Q_p + idx * 8, 16);
        }
        for (int idx = tid; idx < (kC * kM) / 8; idx += 128) {
            int r = idx / 6, d = (idx % 6) << 3;
            sm121_cp_async_cg_16(&sP[r][d], P_p + idx * 8, 16);
        }
        sm121_cp_async_commit();
    };

    auto issue_chunk_k_async = [&](int chunk_c) {
        const int64_t cidx = static_cast<int64_t>(chunk_c) * kH + h;
        const __nv_bfloat16* K_p = ws.K_end + cidx * kM * kK;
        for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sWK[1][r][d], K_p + idx * 8, 16);
        }
        sm121_cp_async_commit();
    };

    if (num_chunks > 0) {
        issue_chunk_head_async(0);
        sm121_cp_async_wait<0>();
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;
        const float ch_decay = ws.chunk_decay[ch_idx];

        // Prefetch K_end(c) into sWK[1] BEFORE Step 1+2 MMAs -> 100% overlapped!
        issue_chunk_k_async(c);

        // Step 1: Delta[48, 32] = sU - sWK[0](W_wy) @ sS_bf16^T
        {
            const int n_base = warp_id * 8;
            float acc[3][4] = {{0}};
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 8 + 2 * t]);
#pragma unroll
                for (int im = 0; im < 3; ++im) {
                    int r0 = im * 16 + g, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sWK[0][r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sWK[0][r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sWK[0][r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sWK[0][r1][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(acc[im][0], acc[im][1], acc[im][2], acc[im][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                }
            }
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                int r0 = im * 16 + g, r1 = r0 + 8;
                int c0 = n_base + 2 * t;
                float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[r0][c0]));
                float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[r1][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sDelta[r0][c0]) = __floats2bfloat162_rn(u01.x - acc[im][0], u01.y - acc[im][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sDelta[r1][c0]) = __floats2bfloat162_rn(u23.x - acc[im][2], u23.y - acc[im][3]);
            }
        }
        __syncthreads();

        // Step 2: O[16, 32] = sQsc @ sS_bf16^T + sP @ sDelta
        {
            const int n_base = warp_id * 8;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQsc[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQsc[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQsc[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQsc[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g    ][p0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][p0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g    ][p0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][p0 + 8 + 2 * t]);
                uint32_t b0 = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][n_base + g],
                                                  sDelta[p0 + 2 * t + 1][n_base + g]);
                uint32_t b1 = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t    ][n_base + g],
                                                  sDelta[p0 + 8 + 2 * t + 1][n_base + g]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
            int r0 = c * kC + g, r1 = r0 + 8;
            int col = v0 + n_base + 2 * t;
            if (r0 < T) {
                *reinterpret_cast<__nv_bfloat162*>(O_out + (static_cast<size_t>(r0) * kH + h) * kV + col) =
                    __floats2bfloat162_rn(o0, o1);
            }
            if (r1 < T) {
                *reinterpret_cast<__nv_bfloat162*>(O_out + (static_cast<size_t>(r1) * kH + h) * kV + col) =
                    __floats2bfloat162_rn(o2, o3);
            }
        }

        // Wait for K_end(c) in sWK[1] AND sync so sWK[0], sU, sQsc, sP are completely dead!
        sm121_cp_async_wait<0>();
        __syncthreads();

        // Prefetch next chunk W(c+1), U(c+1), Q(c+1), P(c+1) BEFORE Step 3 MMAs -> 100% overlapped!
        if (c + 1 < num_chunks) {
            issue_chunk_head_async(c + 1);
        }

        // Step 3: s_reg = ch_decay * s_reg + sDelta^T @ sWK[1](K_end) -> refresh sS_bf16
        {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    s_reg[im][in][0] *= ch_decay;
                    s_reg[im][in][1] *= ch_decay;
                    s_reg[im][in][2] *= ch_decay;
                    s_reg[im][in][3] *= ch_decay;
                }
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a_reg[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int r0 = im * 16 + g, r1 = r0 + 8;
                    a_reg[im][0] = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][r0], sDelta[p0 + 2 * t + 1    ][r0]);
                    a_reg[im][1] = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][r1], sDelta[p0 + 2 * t + 1    ][r1]);
                    a_reg[im][2] = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t][r0], sDelta[p0 + 8 + 2 * t + 1][r0]);
                    a_reg[im][3] = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t][r1], sDelta[p0 + 8 + 2 * t + 1][r1]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sWK[1][p0 + 2 * t    ][dc], sWK[1][p0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sWK[1][p0 + 8 + 2 * t][dc], sWK[1][p0 + 8 + 2 * t + 1][dc]);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        sm121_mma_m16n8k16_bf16(s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3],
                                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                                b0, b1,
                                                s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3]);
                    }
                }
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int c0 = d_base + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r0][c0]) = __floats2bfloat162_rn(s_reg[im][in][0], s_reg[im][in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r1][c0]) = __floats2bfloat162_rn(s_reg[im][in][2], s_reg[im][in][3]);
                }
            }
        }

        if (c + 1 < num_chunks) {
            sm121_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Write final FP32 state directly from registers back to ssm_state ONCE!
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = d_base + in * 8 + 2 * t;
            *reinterpret_cast<float2*>(state_ptr + r0 * kK + c0) = make_float2(s_reg[im][in][0], s_reg[im][in][1]);
            *reinterpret_cast<float2*>(state_ptr + r1 * kK + c0) = make_float2(s_reg[im][in][2], s_reg[im][in][3]);
        }
    }
}

// Stage 3: Mamba-2 RMSNormGated (Vectorized BF16x2 loads/stores, EXACT signature preserved!)
__global__ void gdp_rmsnorm_gated_prefill_kernel(
    const __nv_bfloat16* __restrict__ O_raw,   // [T, 1536]
    const __nv_bfloat16* __restrict__ qkvz,    // [T, 18432] (z_gate at col offset 16896)
    const __nv_bfloat16* __restrict__ o_norm_w,// [1536]
    __nv_bfloat16* __restrict__ Y_out,         // [T, 1536]
    int T) {

    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); // 0..23
    const int t = blockIdx.y; // 0..T-1
    const int lane = threadIdx.x & 31;
    if (h >= 24 || t >= T) return;

    const int i = lane * 2; // 0, 2, .., 62 -> 128-byte coalesced BF16x2 warp transaction!
    const size_t o_off = static_cast<size_t>(t) * 1536 + h * 64 + i;
    const size_t z_off = static_cast<size_t>(t) * 18432 + 16896 + h * 64 + i;

    const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(O_raw + o_off));
    const float2 z2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkvz + z_off));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o_norm_w + h * 64 + i));

    const float u0 = o2.x * sm121_silu(z2.x);
    const float u1 = o2.y * sm121_silu(z2.y);

    float sq = u0 * u0 + u1 * u1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);

    *reinterpret_cast<__nv_bfloat162*>(Y_out + o_off) =
        __floats2bfloat162_rn(u0 * inv_rms * w2.x, u1 * inv_rms * w2.y);
}

// Single-Kernel Mega-Fused 24-CTA Chunk-WY GDP Prefill (ZERO GdpChunkWorkspace DRAM R/W!)
//   - 1 CTA per head (24 CTAs across 48 GB10 SMs = max 1 CTA/SM -> 82.7 KiB dynamic SMEM, 0 spills!)
//   - Keeps entire FP32 S[64][128] in registers across chunks (8 warps x 32 regs/thread = 8,192 FP32!)
//   - Keeps Conv1d weights + 3-tap sliding state in SMEM across chunks (bit-exact conv state writeback!)
//   - 128-bit uint4 coalesced qkvz loads + Blocked-16x16 bank-conflict-free sT[48][49] WY inversion
//   - Fuses Prep + Scan + Mamba-2 RMSNormGated -> writes Y_out directly (deletes 14.3 GB DRAM traffic!)
struct alignas(16) GdpMegaFusedSmem {
    // Persistent across chunks (26,496 B):
    alignas(16) __nv_bfloat16 sS_bf16[64][128];   // 16,384 B
    alignas(16) __nv_bfloat16 s_conv_w[704][4];   //  5,632 B (Q[0..127], K[128..511], V[512..703])
    alignas(16) __nv_bfloat16 s_conv_st[3][704];  //  4,224 B (3-tap sliding window state)
    alignas(16) float         s_onorm[64];        //    256 B (head o_norm_w)

    // Per-chunk working arrays (58,192 B; unions strictly separated by __syncthreads()):
    alignas(16) __nv_bfloat16 sQsc[16][128];      //  4,096 B
    alignas(16) __nv_bfloat16 sKend[48][136];     // 13,056 B
    alignas(16) __nv_bfloat16 sP[16][48];         //  1,536 B
    alignas(16) float         sG[16];             //     64 B
    alignas(16) float         sBeta[48];          //    192 B
    alignas(16) float         sExpG[16];          //     64 B
    alignas(16) float         sExpGend[16];       //     64 B
    alignas(16) float         sDecayDiff[16][16]; //  1,024 B
    float                     ch_decay;           //      4 B

    union {
        alignas(16) __nv_bfloat16 sT_bf16[48][48];//  4,608 B (Phases F-H)
        alignas(16) __nv_bfloat16 sO[16][64];     //  2,048 B (Phases J-K1)
    } u_to;

    union {
        struct {
            alignas(16) float         sT[48][49]; //  9,408 B (+1 pad -> 0 bank conflicts! Phases C-F)
            alignas(16) __nv_bfloat16 sQ[16][128];//  4,096 B (Phases A-D)
        } prep;                                   // 13,504 B
        alignas(16) __nv_bfloat16 sW[48][136];    // 13,056 B (Phases G-I)
    } u_tq_w;

    union {
        alignas(16) __nv_bfloat16 sK[48][136];    // 13,056 B (Phases A-G)
        alignas(16) __nv_bfloat16 sU[48][72];     //  6,912 B (Phases H-I)
    } u_ku;

    union {
        alignas(16) __nv_bfloat16 sV[48][72];     //  6,912 B (Phases A-H)
        alignas(16) __nv_bfloat16 sDelta[48][72]; //  6,912 B (Phases I-K2)
    } u_vd;
};
static_assert(sizeof(GdpMegaFusedSmem) <= 98304, "GdpMegaFusedSmem must fit inside GB10 100 KiB SMEM");

__global__ void __launch_bounds__(256, 1) gdp_chunk_wy_megafused_24cta_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ ab_in,        // [T, 96]    = [a_decay(24)|b_beta(72)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ A_log,        // [24]
    const __nv_bfloat16* __restrict__ dt_bias,      // [24]
    const __nv_bfloat16* __restrict__ o_norm_w,     // [1536]
    float*         __restrict__ ssm_state,          // [24, 64, 128] FP32 (in/out)
    __nv_bfloat16* __restrict__ conv_q_state,       // [24, 3, 128] (in/out)
    __nv_bfloat16* __restrict__ conv_k_state,       // [24, 3, 384] (in/out)
    __nv_bfloat16* __restrict__ conv_v_state,       // [24, 3, 192] (in/out)
    __nv_bfloat16* __restrict__ Y_out,              // [T, 1536]
    int T) {

    constexpr int kK = 128, kV = 64, kC = 16, kM = 48;
    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    const int h = blockIdx.x; // 0..23
    if (h >= 24 || T <= 0) return;

    extern __shared__ uint8_t smem_raw[];
    GdpMegaFusedSmem& sm = *reinterpret_cast<GdpMegaFusedSmem*>(smem_raw);

    const int tid     = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31
    const int g       = lane >> 2;   // 0..7
    const int t       = lane & 3;    // 0..3
    const int wm      = warp_id >> 2;// 0..1 (V half: 0..31 or 32..63)
    const int wn      = warp_id & 3; // 0..3 (K quarter: 0, 32, 64, 96)
    const int v0_reg  = wm * 32;
    const int d0_reg  = wn * 32;

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b      = __bfloat162float(dt_bias[h]);

    // Prologue: Load o_norm_w, conv weights, initial 3-tap conv state, and FP32 S[64][128] ONCE!
    if (tid < kV) {
        sm.s_onorm[tid] = __bfloat162float(o_norm_w[h * kV + tid]);
    }
    for (int ch = tid; ch < 704; ch += 256) {
        if (ch < 128) {
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(q_cw + static_cast<size_t>(h * 128 + ch) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + ch;
            sm.s_conv_st[0][ch] = conv_q_state[hoff + 0 * 128];
            sm.s_conv_st[1][ch] = conv_q_state[hoff + 1 * 128];
            sm.s_conv_st[2][ch] = conv_q_state[hoff + 2 * 128];
        } else if (ch < 512) {
            const int ck = ch - 128;
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(k_cw + static_cast<size_t>(h * 384 + ck) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + ck;
            sm.s_conv_st[0][ch] = conv_k_state[hoff + 0 * 384];
            sm.s_conv_st[1][ch] = conv_k_state[hoff + 1 * 384];
            sm.s_conv_st[2][ch] = conv_k_state[hoff + 2 * 384];
        } else {
            const int cv = ch - 512;
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(v_cw + static_cast<size_t>(h * 192 + cv) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            sm.s_conv_st[0][ch] = conv_v_state[hoff + 0 * 192];
            sm.s_conv_st[1][ch] = conv_v_state[hoff + 1 * 192];
            sm.s_conv_st[2][ch] = conv_v_state[hoff + 2 * 192];
        }
    }

    float* state_ptr = ssm_state + static_cast<size_t>(h) * kV * kK;
    float s_reg[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = v0_reg + im * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = d0_reg + in * 8 + 2 * t;
            const float2 v01 = *reinterpret_cast<const float2*>(state_ptr + r0 * kK + c0);
            const float2 v23 = *reinterpret_cast<const float2*>(state_ptr + r1 * kK + c0);
            s_reg[im][in][0] = v01.x;
            s_reg[im][in][1] = v01.y;
            s_reg[im][in][2] = v23.x;
            s_reg[im][in][3] = v23.y;
            *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r0][c0]) = __floats2bfloat162_rn(v01.x, v01.y);
            *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r1][c0]) = __floats2bfloat162_rn(v23.x, v23.y);
        }
    }
    __syncthreads();

    const int num_chunks = (T + kC - 1) / kC;
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * kC;

        // Phase A: Load decay/beta + 128-bit coalesced uint4 loads of raw qkvz -> sQ, sK, sV
        if (tid < kC) {
            const int gt = t0 + tid;
            float g_val = 0.0f;
            if (gt < T) {
                const float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
                g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
            }
            sm.sG[tid] = g_val;
        }
        if (tid < kM) {
            const int lt = tid / 3;
            const int j  = tid % 3;
            const int gt = t0 + lt;
            float bv = 0.0f;
            if (gt < T) {
                const float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
                bv = 1.0f / (1.0f + expf(-bl));
            }
            sm.sBeta[tid] = bv;
        }

        // Q raw: 16 x 128 BF16 = 256 uint4 (exact 1 uint4/thread!)
        {
            const int lt = tid >> 4;
            const int d  = (tid & 15) << 3;
            const int gt = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + h * 128 + d))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_tq_w.prep.sQ[lt][d]) = v;
        }
        // K raw: 16 x 384 BF16 = 768 uint4 (3 uint4/thread!)
#pragma unroll
        for (int idx = tid; idx < 768; idx += 256) {
            const int lt  = idx / 48;
            const int rem = idx - lt * 48;
            const int j   = rem >> 4;
            const int d   = (rem & 15) << 3;
            const int gt  = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + 3072 + h * 384 + rem * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_ku.sK[lt * 3 + j][d]) = v;
        }
        // V raw: 16 x 192 BF16 = 384 uint4
        for (int idx = tid; idx < 384; idx += 256) {
            const int lt  = idx / 24;
            const int rem = idx - lt * 24;
            const int j   = rem >> 3;
            const int d   = (rem & 7) << 3;
            const int gt  = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + 12288 + h * 192 + rem * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_vd.sV[lt * 3 + j][d]) = v;
        }
        __syncthreads();

        // Phase B: Prefix sum sG + in-place SMEM Causal Depthwise Conv1d (W=4) + SiLU
        if (tid == 0) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < kC; ++i) {
                acc += sm.sG[i];
                sm.sG[i] = acc;
            }
            sm.ch_decay = expf(acc);
        }
        for (int ch = tid; ch < 704; ch += 256) {
            const float w0 = __bfloat162float(sm.s_conv_w[ch][0]);
            const float w1 = __bfloat162float(sm.s_conv_w[ch][1]);
            const float w2 = __bfloat162float(sm.s_conv_w[ch][2]);
            const float w3 = __bfloat162float(sm.s_conv_w[ch][3]);
            __nv_bfloat16 s0 = sm.s_conv_st[0][ch];
            __nv_bfloat16 s1 = sm.s_conv_st[1][ch];
            __nv_bfloat16 s2 = sm.s_conv_st[2][ch];

            if (ch < 128) {
                const int d = ch;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_tq_w.prep.sQ[lt][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_tq_w.prep.sQ[lt][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_tq_w.prep.sQ[lt][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            } else if (ch < 512) {
                const int ck = ch - 128;
                const int j  = ck >> 7;
                const int d  = ck & 127;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_ku.sK[lt * 3 + j][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_ku.sK[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_ku.sK[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            } else {
                const int cv = ch - 512;
                const int j  = cv >> 6;
                const int d  = cv & 63;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_vd.sV[lt * 3 + j][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_vd.sV[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_vd.sV[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            }
            sm.s_conv_st[0][ch] = s0;
            sm.s_conv_st[1][ch] = s1;
            sm.s_conv_st[2][ch] = s2;
        }
        __syncthreads();

        // Precompute expf decay tables (256 threads = 1 elem/thread for sDecayDiff!)
        if (tid < kC) {
            sm.sExpG[tid]    = expf(sm.sG[tid]);
            sm.sExpGend[tid] = expf(sm.sG[kC - 1] - sm.sG[tid]);
        }
        {
            const int r = tid >> 4, q = tid & 15;
            sm.sDecayDiff[r][q] = (r >= q) ? expf(sm.sG[r] - sm.sG[q]) : 0.0f;
        }
        __syncthreads();

        // Phase C: L2-norm Q -> sQ & sQsc; L2-norm K -> sK & sKend; zero upper-tri of sT
        for (int r = warp_id; r < kC; r += 8) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.u_tq_w.prep.sQ[r][lane * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float inv = rsqrtf(sq + 1e-6f) * q_scale;
            const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
            __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
            __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
            *reinterpret_cast<uint2*>(&sm.u_tq_w.prep.sQ[r][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
            const float eg = sm.sExpG[r];
            __nv_bfloat162 qb0 = __floats2bfloat162_rn(n0 * eg, n1 * eg);
            __nv_bfloat162 qb1 = __floats2bfloat162_rn(n2 * eg, n3 * eg);
            *reinterpret_cast<uint2*>(&sm.sQsc[r][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qb0), *reinterpret_cast<const uint32_t*>(&qb1));
        }
        for (int p = warp_id; p < kM; p += 8) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.u_ku.sK[p][lane * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float inv = rsqrtf(sq + 1e-6f);
            const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
            __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
            __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
            *reinterpret_cast<uint2*>(&sm.u_ku.sK[p][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
            const float ege = sm.sExpGend[p / 3];
            __nv_bfloat162 kb0 = __floats2bfloat162_rn(n0 * ege, n1 * ege);
            __nv_bfloat162 kb1 = __floats2bfloat162_rn(n2 * ege, n3 * ege);
            *reinterpret_cast<uint2*>(&sm.sKend[p][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
        }
        for (int idx = tid; idx < kM * kM; idx += 256) {
            const int p = idx / kM, q = idx % kM;
            if (q >= p) sm.u_tq_w.prep.sT[p][q] = 0.0f;
        }
        __syncthreads();

        // Phase D: Tensor Core K @ K^T -> strictly lower-tri sT (12 tiles) + Q @ K^T -> sP (6 tiles)
        for (int idx = warp_id; idx < 12; idx += 8) {
            const int im = (idx < 2) ? 0 : ((idx < 6) ? 1 : 2);
            const int in = (idx < 2) ? idx : ((idx < 6) ? (idx - 2) : (idx - 6));
            const int r0 = im * 16 + g, r1 = r0 + 8;
            const int n0 = in * 8;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r1][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int c0 = n0 + 2 * t, c1 = c0 + 1;
            const int lr0 = r0 / 3, lr1 = r1 / 3;
            const int lc0 = c0 / 3, lc1 = c1 / 3;
            if (c0 < r0) sm.u_tq_w.prep.sT[r0][c0] = sm.sBeta[r0] * sm.sDecayDiff[lr0][lc0] * d0;
            if (c1 < r0) sm.u_tq_w.prep.sT[r0][c1] = sm.sBeta[r0] * sm.sDecayDiff[lr0][lc1] * d1;
            if (c0 < r1) sm.u_tq_w.prep.sT[r1][c0] = sm.sBeta[r1] * sm.sDecayDiff[lr1][lc0] * d2;
            if (c1 < r1) sm.u_tq_w.prep.sT[r1][c1] = sm.sBeta[r1] * sm.sDecayDiff[lr1][lc1] * d3;
        }
        if (warp_id < 6) {
            const int n0 = warp_id * 8;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int c0 = n0 + 2 * t, c1 = c0 + 1;
            const int r0 = g, r1 = g + 8;
            const float v0 = (c0 <= r0 * 3 + 2) ? (sm.sDecayDiff[r0][c0 / 3] * d0) : 0.0f;
            const float v1 = (c1 <= r0 * 3 + 2) ? (sm.sDecayDiff[r0][c1 / 3] * d1) : 0.0f;
            const float v2 = (c0 <= r1 * 3 + 2) ? (sm.sDecayDiff[r1][c0 / 3] * d2) : 0.0f;
            const float v3 = (c1 <= r1 * 3 + 2) ? (sm.sDecayDiff[r1][c1 / 3] * d3) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(&sm.sP[r0][c0]) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.sP[r1][c0]) = __floats2bfloat162_rn(v2, v3);
        }
        __syncthreads();

        // Phase E: Blocked 3x(16x16) Exact FP32 Lower-Triangular Inversion sT = (I + L)^{-1}
        //          256 threads = exact 1 elem/thread on off-diagonal 16x16 blocks, 0 bank conflicts!
        if (warp_id < 3 && lane < 16) {
            const int b0 = warp_id * 16;
            const int q = lane;
            float T_col[16];
            T_col[0] = (q == 0) ? 1.0f : 0.0f;
            for (int p = 1; p < 16; ++p) {
                const float l_pr = (q < p) ? sm.u_tq_w.prep.sT[b0 + p][b0 + q] : 0.0f;
                float sum = l_pr;
                for (int r = 1; r < p; ++r) {
                    const float l_p_r = __shfl_sync(0xFFFFu, l_pr, r);
                    if (r > q) sum = fmaf(l_p_r, T_col[r], sum);
                }
                T_col[p] = (q < p) ? -sum : ((q == p) ? 1.0f : 0.0f);
            }
#pragma unroll
            for (int p = 0; p < 16; ++p) sm.u_tq_w.prep.sT[b0 + p][b0 + q] = T_col[p];
        }
        __syncthreads();

        {
            const int row = tid >> 4, col = tid & 15;
            float m10 = 0.0f;
            for (int r = col; r < 16; ++r) m10 = fmaf(sm.u_tq_w.prep.sT[16 + row][r], sm.u_tq_w.prep.sT[r][col], m10);
            __syncthreads();
            sm.u_tq_w.prep.sT[16 + row][col] = m10;
            __syncthreads();

            float t10 = 0.0f;
            for (int r = 0; r <= row; ++r) t10 = fmaf(sm.u_tq_w.prep.sT[16 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][col], t10);
            __syncthreads();
            sm.u_tq_w.prep.sT[16 + row][col] = -t10;
            __syncthreads();

            float m20 = 0.0f, m21 = 0.0f;
            for (int r = col; r < 16; ++r) {
                m20 = fmaf(sm.u_tq_w.prep.sT[32 + row][r],      sm.u_tq_w.prep.sT[r][col],           m20);
                m21 = fmaf(sm.u_tq_w.prep.sT[32 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][16 + col], m21);
            }
            for (int r = 0; r < 16; ++r) {
                m20 = fmaf(sm.u_tq_w.prep.sT[32 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][col], m20);
            }
            __syncthreads();
            sm.u_tq_w.prep.sT[32 + row][col]      = m20;
            sm.u_tq_w.prep.sT[32 + row][16 + col] = m21;
            __syncthreads();

            float t20 = 0.0f, t21 = 0.0f;
            for (int r = 0; r <= row; ++r) {
                const float tv = sm.u_tq_w.prep.sT[32 + row][32 + r];
                t20 = fmaf(tv, sm.u_tq_w.prep.sT[32 + r][col],      t20);
                t21 = fmaf(tv, sm.u_tq_w.prep.sT[32 + r][16 + col], t21);
            }
            __syncthreads();
            sm.u_tq_w.prep.sT[32 + row][col]      = -t20;
            sm.u_tq_w.prep.sT[32 + row][16 + col] = -t21;
            __syncthreads();
        }

        // Phase F: Convert sT -> sT_bf16; scale sK *= beta*exp(G) and sV *= beta in-place!
        for (int idx = tid; idx < kM * kM; idx += 256) {
            const int p = idx / kM, q = idx % kM;
            sm.u_to.sT_bf16[p][q] = (q <= p) ? __float2bfloat16_rn(sm.u_tq_w.prep.sT[p][q]) : __float2bfloat16_rn(0.0f);
        }
        for (int idx = tid; idx < (kM * kK) / 2; idx += 256) {
            const int p = idx >> 6, d = (idx & 63) << 1;
            const float sc = sm.sBeta[p] * sm.sExpG[p / 3];
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sK[p][d]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sK[p][d]) = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        }
        for (int idx = tid; idx < (kM * kV) / 2; idx += 256) {
            const int p = idx >> 5, d = (idx & 31) << 1;
            const float b = sm.sBeta[p];
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_vd.sV[p][d]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sV[p][d]) = __floats2bfloat162_rn(f2.x * b, f2.y * b);
        }
        __syncthreads(); // prep.{sT, sQ} are now dead -> u_tq_w.sW is safe to write!

        // Phase G: Tensor Core sW = sT_bf16 @ sK ([48, 48] @ [48, 128]) across 8 warps (16 cols/warp)
        {
            const int d_base = warp_id * 16;
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                float acc[2][4] = {{0}};
                for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        const int dc = d_base + in * 8 + g;
                        uint32_t b0 = sm121_pack_bf16_raw(sm.u_ku.sK[k0 + 2 * t    ][dc], sm.u_ku.sK[k0 + 2 * t + 1    ][dc]);
                        uint32_t b1 = sm121_pack_bf16_raw(sm.u_ku.sK[k0 + 8 + 2 * t][dc], sm.u_ku.sK[k0 + 8 + 2 * t + 1][dc]);
                        sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                                a0, a1, a2, a3, b0, b1,
                                                acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                    }
                }
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int c0 = d_base + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.u_tq_w.sW[r0][c0]) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.u_tq_w.sW[r1][c0]) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
                }
            }
        }
        __syncthreads(); // u_ku.sK is now dead -> u_ku.sU is safe to write!

        // Phase H: Tensor Core sU = sT_bf16 @ sV ([48, 48] @ [48, 64]) across 8 warps (8 cols/warp)
        {
            const int d_base = warp_id * 8;
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                float a0_f = 0.f, a1_f = 0.f, a2_f = 0.f, a3_f = 0.f;
                for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 8 + 2 * t]);
                    const int dc = d_base + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.u_vd.sV[k0 + 2 * t    ][dc], sm.u_vd.sV[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.u_vd.sV[k0 + 8 + 2 * t][dc], sm.u_vd.sV[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(a0_f, a1_f, a2_f, a3_f, a0, a1, a2, a3, b0, b1, a0_f, a1_f, a2_f, a3_f);
                }
                const int c0 = d_base + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sU[r0][c0]) = __floats2bfloat162_rn(a0_f, a1_f);
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sU[r1][c0]) = __floats2bfloat162_rn(a2_f, a3_f);
            }
        }
        __syncthreads(); // u_vd.sV & u_to.sT_bf16 are now dead -> u_vd.sDelta & u_to.sO are safe!

        // Phase I: Scan Step 1: sDelta[48, 64] = sU - sW @ sS_bf16^T across 8 warps (8 cols/warp)
        {
            const int n_base = warp_id * 8;
            float acc[3][4] = {{0}};
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 8 + 2 * t]);
#pragma unroll
                for (int im = 0; im < 3; ++im) {
                    const int r0 = im * 16 + g, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r1][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(acc[im][0], acc[im][1], acc[im][2], acc[im][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                }
            }
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                const int c0 = n_base + 2 * t;
                const float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sU[r0][c0]));
                const float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sU[r1][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sDelta[r0][c0]) = __floats2bfloat162_rn(u01.x - acc[im][0], u01.y - acc[im][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sDelta[r1][c0]) = __floats2bfloat162_rn(u23.x - acc[im][2], u23.y - acc[im][3]);
            }
        }
        __syncthreads();

        // Phase J: Scan Step 2: sO[16, 64] = sQsc @ sS_bf16^T + sP @ sDelta
        {
            const int n_base = warp_id * 8;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sP[g    ][p0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sP[g + 8][p0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sP[g    ][p0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sP[g + 8][p0 + 8 + 2 * t]);
                uint32_t b0 = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][n_base + g],
                                                  sm.u_vd.sDelta[p0 + 2 * t + 1][n_base + g]);
                uint32_t b1 = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t    ][n_base + g],
                                                  sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][n_base + g]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
            const int c0 = n_base + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_to.sO[g    ][c0]) = __floats2bfloat162_rn(o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_to.sO[g + 8][c0]) = __floats2bfloat162_rn(o2, o3);
        }
        __syncthreads();

        // Phase K1: Fused Mamba-2 RMSNormGated (RMSNorm(o * silu(z)) * o_norm_w -> Y_out!)
        //           8 warps -> 2 tokens/warp, exact match to gdp_rmsnorm_gated_prefill_kernel!
        for (int lt = warp_id; lt < kC; lt += 8) {
            const int gt = t0 + lt;
            if (gt < T) {
                const int i = lane * 2;
                const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_to.sO[lt][i]));
                const size_t z_off = static_cast<size_t>(gt) * 18432 + 16896 + h * kV + i;
                const float2 z2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkvz + z_off));
                const float u0 = o2.x * sm121_silu(z2.x);
                const float u1 = o2.y * sm121_silu(z2.y);
                float sq = u0 * u0 + u1 * u1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
                const size_t y_off = static_cast<size_t>(gt) * 1536 + h * kV + i;
                *reinterpret_cast<__nv_bfloat162*>(Y_out + y_off) =
                    __floats2bfloat162_rn(u0 * inv_rms * sm.s_onorm[i], u1 * inv_rms * sm.s_onorm[i + 1]);
            }
        }

        // Phase K2: State Update s_reg = ch_decay * s_reg + sDelta^T @ sKend -> refresh sm.sS_bf16
        {
            const float ch_decay = sm.ch_decay;
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    s_reg[im][in][0] *= ch_decay;
                    s_reg[im][in][1] *= ch_decay;
                    s_reg[im][in][2] *= ch_decay;
                    s_reg[im][in][3] *= ch_decay;
                }
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a_reg[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
                    a_reg[im][0] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][r0], sm.u_vd.sDelta[p0 + 2 * t + 1    ][r0]);
                    a_reg[im][1] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][r1], sm.u_vd.sDelta[p0 + 2 * t + 1    ][r1]);
                    a_reg[im][2] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t][r0], sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][r0]);
                    a_reg[im][3] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t][r1], sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][r1]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int dc = d0_reg + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.sKend[p0 + 2 * t    ][dc], sm.sKend[p0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.sKend[p0 + 8 + 2 * t][dc], sm.sKend[p0 + 8 + 2 * t + 1][dc]);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        sm121_mma_m16n8k16_bf16(s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3],
                                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                                b0, b1,
                                                s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3]);
                    }
                }
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = d0_reg + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r0][c0]) = __floats2bfloat162_rn(s_reg[im][in][0], s_reg[im][in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r1][c0]) = __floats2bfloat162_rn(s_reg[im][in][2], s_reg[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: Write final FP32 ssm_state AND exact final 3-tap conv_q/k/v state ONCE!
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = d0_reg + in * 8 + 2 * t;
            *reinterpret_cast<float2*>(state_ptr + r0 * kK + c0) = make_float2(s_reg[im][in][0], s_reg[im][in][1]);
            *reinterpret_cast<float2*>(state_ptr + r1 * kK + c0) = make_float2(s_reg[im][in][2], s_reg[im][in][3]);
        }
    }
    for (int ch = tid; ch < 704; ch += 256) {
        if (ch < 128) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + ch;
            conv_q_state[hoff + 0 * 128] = sm.s_conv_st[0][ch];
            conv_q_state[hoff + 1 * 128] = sm.s_conv_st[1][ch];
            conv_q_state[hoff + 2 * 128] = sm.s_conv_st[2][ch];
        } else if (ch < 512) {
            const int ck = ch - 128;
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + ck;
            conv_k_state[hoff + 0 * 384] = sm.s_conv_st[0][ch];
            conv_k_state[hoff + 1 * 384] = sm.s_conv_st[1][ch];
            conv_k_state[hoff + 2 * 384] = sm.s_conv_st[2][ch];
        } else {
            const int cv = ch - 512;
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            conv_v_state[hoff + 0 * 192] = sm.s_conv_st[0][ch];
            conv_v_state[hoff + 1 * 192] = sm.s_conv_st[1][ch];
            conv_v_state[hoff + 2 * 192] = sm.s_conv_st[2][ch];
        }
    }
}

// 1-call V2 Fused Chunk-WY GDP Prefill Launcher:
//   - T >= 64: Single-Kernel Mega-Fused 24-CTA (0 workspace DRAM R/W, automatic fallback if dyn SMEM fails!)
//   - T < 64:  Existing 3-stage V2 Fused Prep + 48-CTA Scan + RMSNormGated
inline void launch_gdp_chunk_wy_prefill_v2(
    const __nv_bfloat16* d_qkvz,
    const __nv_bfloat16* d_ab,
    const __nv_bfloat16* q_cw, const __nv_bfloat16* k_cw, const __nv_bfloat16* v_cw,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
    float* ssm_state,
    __nv_bfloat16* conv_q_state, __nv_bfloat16* conv_k_state, __nv_bfloat16* conv_v_state,
    const GdpChunkWorkspace& ws,
    __nv_bfloat16* d_y_out,
    int T,
    cudaStream_t stream) {

    if (T <= 0) return;

    if (T >= 1024) {
        static int megafused_ok = -1;
        constexpr size_t smem_bytes = sizeof(GdpMegaFusedSmem);
        if (megafused_ok < 0) {
            cudaError_t err = cudaFuncSetAttribute(
                gdp_chunk_wy_megafused_24cta_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
            if (err == cudaSuccess) {
                megafused_ok = 1;
            } else {
                cudaGetLastError();
                megafused_ok = 0;
            }
        }
        if (megafused_ok == 1) {
            gdp_chunk_wy_megafused_24cta_kernel<<<24, 256, smem_bytes, stream>>>(
                d_qkvz, d_ab, q_cw, k_cw, v_cw, A_log, dt_bias, o_norm_w,
                ssm_state, conv_q_state, conv_k_state, conv_v_state, d_y_out, T);
            return;
        }
    }

    const int num_chunks = (T + 15) / 16;
    gdp_chunk_wy_prep_fused_kernel<<<dim3(num_chunks, 24), 128, 0, stream>>>(
        d_qkvz, q_cw, k_cw, v_cw, conv_q_state, conv_k_state, conv_v_state,
        d_ab, A_log, dt_bias, ws, T);
    gdp_conv1d_update_state_kernel<<<66, 256, 0, stream>>>(
        d_qkvz, conv_q_state, conv_k_state, conv_v_state, T);
    gdp_chunk_scan_out_kernel<<<dim3(2, 24), 128, 0, stream>>>(
        ws, ssm_state, ws.O_raw, T, num_chunks);
    gdp_rmsnorm_gated_prefill_kernel<<<dim3(3, T), 256, 0, stream>>>(
        ws.O_raw, d_qkvz, o_norm_w, d_y_out, T);
}

// ============================================================================
// 4. Native SM121a DSA Prefill Accelerators (V2 Turbo!)
//    4a. dsa_indexer_score_tc_prefill_kernel:
//        Upgraded to Native FP8 E4M3 `mma.sync.m16n8k32` (ZERO FP8->BF16 unpack,
//        2x less SMEM + padded +16B for 0 bank conflicts, 2x fewer MMAs!)
//    4b. dsa_dense_mqa_tc16_prefill_kernel (NEW!):
//        First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows sharing
//        ONE K/V tile load -> 4x KV reuse, reverse CTA scheduling, ZERO Indexer / TopK / indirection!)
//    4c. dsa_sparse_mqa_tc16_prefill_kernel:
//        16-head-shared BF16 TC MQA for sparse rows 2048..T-1 (exact signature preserved!)
// ============================================================================
__device__ __forceinline__ void atomic_maxf(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr, assumed;
    do {
        assumed = old;
        old = atomicCAS(iaddr, assumed, __float_as_int(fmaxf(__int_as_float(assumed), val)));
    } while (old != assumed);
}

// QTILE = query tokens per CTA (16, 32, 64 or 128). Each CTA stages each 64-key K tile
// once for QTILE queries (halving staging traffic per doubling); the per-warp math is
// identical, so all instantiations are bit-for-bit equal on the same (token, key) scores.
template <int QTILE>
__global__ void __launch_bounds__(QTILE * 8) dsa_indexer_score_tc_prefill_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    float* __restrict__ scores_out,            // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    float* __restrict__ block_max = nullptr,   // [T, bm_stride] per-4096-key maxima (optional)
    int bm_stride = 0) {

    const int s0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T || s0 > pos_start + last_t) return;

    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    // Direct FP8 E4M3 in SMEM with +16B pad -> ZERO bank conflicts, ZERO unpack!
    __shared__ alignas(16) uint8_t sQ[QTILE * 4][144];
    __shared__ alignas(16) uint8_t sK[64][144];
    __shared__ float sW[QTILE][4];
    __shared__ float sKs[64];

    for (int idx = tid; idx < QTILE * 4 * 8; idx += blockDim.x) {
        int r = idx >> 3;
        int c = (idx & 7) << 4;
        int gt = t0 + (r >> 2);
        uint4 qv = (gt < T)
            ? ld_nc_u4(reinterpret_cast<const uint4*>(q_fp8 + (static_cast<size_t>(gt) * 4 + (r & 3)) * 128 + c))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][c]) = qv;
    }

    const int max_s = pos_start + last_t + 1;
    // Paged KV: resolve each logical key position to its physical pool slot before the coalesced load.
    auto phys_of = [&](int gs) -> int {
        return (page_table == nullptr)
            ? gs
            : static_cast<int>((page_table[gs >> 6] << 6) | (gs & 63));
    };
    for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
        int ls = idx >> 3;
        int c  = (idx & 7) << 4;
        int gs = s0 + ls;
        int ps = (gs < max_s) ? phys_of(gs) : 0;
        uint4 kv = (gs < max_s)
            ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(ps) * 128 + c))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sK[ls][c]) = kv;
    }

    // Staging: QTILE*4 weight rows + 64 scale rows; at QTILE=64 that is 320 items over
    // 256 threads (some threads stage two), so the split must be index-driven.
    for (int i = tid; i < QTILE * 4 + 64; i += blockDim.x) {
        if (i < QTILE * 4) {
            int lt = i >> 2, h = i & 3;
            sW[lt][h] = (t0 + lt < T) ? w_tilde[(t0 + lt) * 4 + h] : 0.0f;
        } else {
            int ls = i - QTILE * 4;
            int gs = s0 + ls;
            sKs[ls] = (gs < max_s) ? k_cache_scale[phys_of(gs)] : 0.0f;
        }
    }
    __syncthreads();

    const int q_base = warp_id * 16;
    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const float w0 = sW[lt0][h];
    const float w1 = sW[lt1][h];
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;
    constexpr float kScoreFloor = -3.402823466e+38f; // -FLT_MAX: identity for fmaxf on finite scores
    float bm0 = kScoreFloor, bm1 = kScoreFloor; // per-lane maxima for the block bounds

    for (int n0 = 0; n0 < 64; n0 += 8) {
        if (s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 32) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g    ][k0 + 4 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g + 8][k0 + 4 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g    ][k0 + 16 + 4 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g + 8][k0 + 16 + 4 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 4 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 16 + 4 * t]);
            sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        float v0 = w0 * fmaxf(0.0f, d0);
        float v1 = w0 * fmaxf(0.0f, d1);
        float v2 = w1 * fmaxf(0.0f, d2);
        float v3 = w1 * fmaxf(0.0f, d3);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

        if (h == 0) {
            const int c0 = n0 + 2 * t;
            const int c1 = c0 + 1;
            const int gs0 = s0 + c0;
            const int gs1 = s0 + c1;
            // gs < score_stride matches the scalar kernel's in_stride guard: causal writes are
            // in-bounds today (gs <= cur_end - 1 < score_stride), but never trust that invariant.
            const bool in0 = (gs0 < score_stride);
            const bool in1 = (gs1 < score_stride);
            if (gt0 < T) {
                if (in0 && gs0 <= pos_start + gt0) {
                    const float sv = v0 * sKs[c0];
                    scores_out[static_cast<size_t>(gt0) * score_stride + gs0] = sv;
                    bm0 = fmaxf(bm0, sv);
                }
                if (in1 && gs1 <= pos_start + gt0) {
                    const float sv = v1 * sKs[c1];
                    scores_out[static_cast<size_t>(gt0) * score_stride + gs1] = sv;
                    bm0 = fmaxf(bm0, sv);
                }
            }
            if (gt1 < T) {
                if (in0 && gs0 <= pos_start + gt1) {
                    const float sv = v2 * sKs[c0];
                    scores_out[static_cast<size_t>(gt1) * score_stride + gs0] = sv;
                    bm1 = fmaxf(bm1, sv);
                }
                if (in1 && gs1 <= pos_start + gt1) {
                    const float sv = v3 * sKs[c1];
                    scores_out[static_cast<size_t>(gt1) * score_stride + gs1] = sv;
                    bm1 = fmaxf(bm1, sv);
                }
            }
        }
    }

    // Publish per-(row, 4096-key-block) maxima for the shortlist top-k selector. The bound
    // must never underestimate the block's true maximum; -inf for untouched pairs is fine
    // (their keys are beyond the row's causal extent and never selected).
    if (block_max != nullptr) {
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
        if (h == 0 && t == 0) {
            if (gt0 < T) atomic_maxf(&block_max[static_cast<size_t>(gt0) * bm_stride + (s0 >> 12)], bm0);
            if (gt1 < T) atomic_maxf(&block_max[static_cast<size_t>(gt1) * bm_stride + (s0 >> 12)], bm1);
        }
    }
}

// ============================================================================
// 4a-2. Certified Streaming Top-2048: phase kernels (pilot + compact).
//
//   The score row [T, N] is never written in the common path. Instead:
//     MODE 0 (PILOT):   score S uniformly-sampled keys (~N/160) per query and
//                       record them; a tiny radix pass derives a per-query
//                       threshold tau aiming at ~2x topk survivors.
//     MODE 1 (COMPACT): score every key but append only candidates with
//                       ordered-key >= tau to a bounded per-query arena.
//
//   Certification (in the select step): if the arena held every key >= tau and
//   holds >= topk entries, the exact top-k is a subset of the arena (everything
//   missed is below tau <= the stored k-th). Otherwise the row is recomputed in
//   ROW mode and routed through the proven row-based selector -- exact repair.
//
//   The staging + MMA core is identical to dsa_indexer_score_tc_prefill_kernel
//   (bitwise-tested); only key indexing and the epilogue differ.
// ============================================================================
template <int QTILE, int MODE> // MODE 0 = pilot, 1 = compact/row
__global__ void __launch_bounds__(QTILE * 8) dsa_indexer_score_tc_phase_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table,
    float* __restrict__ pilot_out, int pilot_stride, int sample_step,
    const uint32_t* __restrict__ tau_ord,
    const unsigned char* __restrict__ row_mode,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt,
    float* __restrict__ scores_out, int score_stride) {

    const int s0 = blockIdx.x * 64;   // MODE 0: sample ordinals; MODE 1: key positions
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T) return;
    if (MODE == 0 && s0 >= pilot_stride) return; // sample ordinals beyond S unused
    if (MODE == 1 && s0 > pos_start + last_t) return;
    if (MODE == 1) {
        // Skip key-tiles with no repaired rows when in repair pass (row_mode is
        // also the compact-pass mask; nullptr means "compact all rows").
        if (row_mode != nullptr) {
            bool any = false;
            for (int lt = 0; lt < QTILE && !any; ++lt) {
                const int r = t0 + lt;
                if (r < T && row_mode[r]) any = true;
            }
            if (!any) return;
        }
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) uint8_t sQ[QTILE * 4][144];
    __shared__ alignas(16) uint8_t sK[64][144];
    __shared__ float sW[QTILE][4];
    __shared__ float sKs[64];

    for (int idx = tid; idx < QTILE * 4 * 8; idx += blockDim.x) {
        int r = idx >> 3;
        int c = (idx & 7) << 4;
        int gt = t0 + (r >> 2);
        uint4 qv = (gt < T)
            ? ld_nc_u4(reinterpret_cast<const uint4*>(q_fp8 + (static_cast<size_t>(gt) * 4 + (r & 3)) * 128 + c))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][c]) = qv;
    }

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        return (page_table == nullptr)
            ? gs
            : static_cast<int>((page_table[gs >> 6] << 6) | (gs & 63));
    };
    // Sampled key for column ls of this tile (MODE 0); plain key otherwise.
    auto key_at = [&](int ls) -> int {
        return (MODE == 0) ? ((s0 + ls) * sample_step) : (s0 + ls);
    };
    for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
        int ls = idx >> 3;
        int c  = (idx & 7) << 4;
        int gs = key_at(ls);
        const bool ok = (MODE == 0) ? (gs <= pos_start + last_t) : (gs < max_s);
        int ps = ok ? phys_of(gs) : 0;
        uint4 kv = ok
            ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(ps) * 128 + c))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sK[ls][c]) = kv;
    }
    for (int i = tid; i < QTILE * 4 + 64; i += blockDim.x) {
        if (i < QTILE * 4) {
            int lt = i >> 2, hh = i & 3;
            sW[lt][hh] = (t0 + lt < T) ? w_tilde[(t0 + lt) * 4 + hh] : 0.0f;
        } else {
            int ls = i - QTILE * 4;
            int gs = key_at(ls);
            const bool ok = (MODE == 0) ? (gs <= pos_start + last_t) : (gs < max_s);
            sKs[ls] = ok ? k_cache_scale[phys_of(gs)] : 0.0f;
        }
    }
    __syncthreads();

    const int q_base = warp_id * 16;
    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const float w0 = sW[lt0][h];
    const float w1 = sW[lt1][h];
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;

    for (int n0 = 0; n0 < 64; n0 += 8) {
        if (MODE == 1 && s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 32) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g    ][k0 + 4 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g + 8][k0 + 4 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g    ][k0 + 16 + 4 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[q_base + g + 8][k0 + 16 + 4 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 4 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 16 + 4 * t]);
            sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        float v0 = w0 * fmaxf(0.0f, d0);
        float v1 = w0 * fmaxf(0.0f, d1);
        float v2 = w1 * fmaxf(0.0f, d2);
        float v3 = w1 * fmaxf(0.0f, d3);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

        if (h == 0) {
            const int c0 = n0 + 2 * t;
            const int c1 = c0 + 1;
            const int k0 = key_at(c0);
            const int k1 = key_at(c1);
            if (MODE == 0) {
                // Pilot scores: keep only causally valid samples (the rest = -inf sentinel).
                const bool m0_ok = (s0 + c0) < pilot_stride;
                const bool m1_ok = (s0 + c1) < pilot_stride;
                if (gt0 < T) {
                    if (m0_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c0] =
                        (k0 <= pos_start + gt0) ? v0 * sKs[c0] : -3.402823466e+38f;
                    if (m1_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c1] =
                        (k1 <= pos_start + gt0) ? v1 * sKs[c1] : -3.402823466e+38f;
                }
                if (gt1 < T) {
                    if (m0_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c0] =
                        (k0 <= pos_start + gt1) ? v2 * sKs[c0] : -3.402823466e+38f;
                    if (m1_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c1] =
                        (k1 <= pos_start + gt1) ? v3 * sKs[c1] : -3.402823466e+38f;
                }
            } else {
                auto emit = [&](int ridx, float sv, int kk) {
                    if (ridx >= T) return;
                    if (kk > pos_start + ridx) return;
                    if (row_mode != nullptr) {
                        // Repair mode: materialize only flagged rows for the row-based
                        // selector; unflagged rows in a mixed CTA must not touch the arena.
                        if (row_mode[ridx] && kk < score_stride)
                            scores_out[static_cast<size_t>(ridx) * score_stride + kk] = sv;
                        return;
                    }
                    const uint32_t key = float_to_ordered_u32(sv);
                    if (key < tau_ord[ridx]) return;
                    const unsigned int slot = atomicAdd(&cand_cnt[ridx], 1u);
                    if (slot < static_cast<unsigned int>(cand_stride))
                        cand[static_cast<size_t>(ridx) * cand_stride + slot] = tp_pack(key, static_cast<uint32_t>(kk));
                };
                emit(gt0, v0 * sKs[c0], k0);
                emit(gt0, v1 * sKs[c1], k1);
                emit(gt1, v2 * sKs[c0], k0);
                emit(gt1, v3 * sKs[c1], k1);
            }
        }
    }
}

// ============================================================================
// Certified Streaming Top-2048 pipeline (no score-row materialization):
//   pilot -> tau -> compact scoring -> certified compact select -> exact repair.
//   All stages are GPU-only (no host sync); the repair pass touches only the
//   rows whose certification failed and falls back to the proven row selector.
//   force_mode: 0 = normal, 1 = FLT_MAX tau (underflow), 2 = zero tau (overflow).
// ============================================================================
struct IdxStreamSelBufs {
    float* pilot;          // [rows, pilot_stride]
    int pilot_stride;
    uint32_t* tau_ord;     // [rows]
    unsigned char* repair; // [rows]
    uint64_t* cand;        // [rows, cand_stride]
    int cand_stride;
    unsigned int* cand_cnt;// [rows]
};

inline void launch_indexer_streaming_select(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int score_stride,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    IdxStreamSelBufs b,
    int32_t* topk_out, int32_t* topk_len,
    int force_mode, cudaStream_t stream) {

    const int cur_end = pos_start + T;
    int S = ((cur_end / 160) + 63) & ~63;
    if (S < 256) S = 256;
    if (S > b.pilot_stride) S = b.pilot_stride;
    const int step = (cur_end + S - 1) / S; // >= 1; sample m -> key m*step

    cudaMemsetAsync(b.cand_cnt, 0, (size_t)T * sizeof(unsigned int), stream);
    cudaMemsetAsync(b.repair, 0, (size_t)T, stream);

    dim3 g_samp((S + 63) / 64, (T + 63) / 64);
    dsa_indexer_score_tc_phase_kernel<64, 0><<<g_samp, 512, 0, stream>>>(
        q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
        b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0);

    dsa_indexer_pilot_thresh_kernel<<<T, 256, 0, stream>>>(
        b.pilot, b.pilot_stride, S, step, pos_start, topk, b.cand_stride, force_mode, b.tau_ord);

    dim3 g_keys((cur_end + 63) / 64, (T + 63) / 64);
    dsa_indexer_score_tc_phase_kernel<64, 1><<<g_keys, 512, 0, stream>>>(
        q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
        nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
        scores_out, score_stride);

    // The arena template follows the caller's scratch stride. Both variants hold at most
    // 8192 candidate pairs in shared memory; larger strides are safe because the kernel
    // certifies against min(template_cap, cand_stride) and only copies certified entries.
    if (b.cand_stride <= 4096)
        dsa_indexer_select_compact_kernel<4096><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair);
    else
        dsa_indexer_select_compact_kernel<8192><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair);

    // Exact repair: recompute the flagged rows into the score row, then run the
    // proven single-read row selector on those rows only.
    dsa_indexer_score_tc_phase_kernel<64, 1><<<g_keys, 512, 0, stream>>>(
        q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
        nullptr, 0, 1, b.tau_ord, b.repair, b.cand, b.cand_stride, b.cand_cnt,
        scores_out, score_stride);

    dsa_indexer_select_topk_fast_kernel<<<T, 256, 0, stream>>>(
        scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, b.repair);
}


// 4b. NEW First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows, 512 threads!)
//     - 4x KV bandwidth & FP8-dequant reuse across 4 adjacent query tokens!
//     - Reverse CTA scheduling (longest rows first -> zero load-imbalance tail!)
//     - Zero Indexer, Zero TopK, Zero sIdx indirection!
struct alignas(16) DenseMqaSmemLayout {
    alignas(16) __nv_bfloat16 sQ[64][256];      // 32,768 B
    alignas(16) __nv_bfloat16 sKV[32][264];     // 16,896 B (+8 pad -> 0 bank conflicts!)
    alignas(16) union {
        float         f[32];
        __nv_bfloat16 b[2][32];                 // [0]=P*sv0 (V 0..127), [1]=P*sv1 (V 128..255)
    } sSP[64];                                  //  8,192 B (row-isolated union, 0 extra SMEM!)
    float sSk[32][2];                           //    256 B (hoisted FP8 scale_k[0..1])
    float sSv[32][2];                           //    256 B (hoisted FP8 scale_v[0..1])
    float sM[64];                               //    256 B
    float sL[64];                               //    256 B
    float sAlpha[64];                           //    256 B
};

template <bool FP8_KV>
__global__ void __launch_bounds__(512) dsa_dense_mqa_tc16_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_dense, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [max_seq, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [max_seq, 256] (if !FP8_KV)
    __nv_bfloat16* __restrict__ O_out,         // [T_dense, 16, 256]
    int pos_start,
    int T_dense) {

    constexpr int BQ = 4;
    constexpr int HEAD_DIM = 256;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    // Reverse CTA scheduling so longest causal rows launch first -> zero tail imbalance!
    const int q_block = (gridDim.x - 1) - blockIdx.x;
    const int qtok0 = q_block * BQ;
    if (qtok0 >= T_dense) return;

    extern __shared__ uint8_t smem_raw[];
    DenseMqaSmemLayout& sm = *reinterpret_cast<DenseMqaSmemLayout*>(smem_raw);

    const int tid = threadIdx.x; // 0..511 (16 warps = 4 tokens x 4 V/K slices)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp_id >> 2; // 0..3 (which token in CTA)
    const int wn = warp_id & 3;  // 0..3 (which 8-key or 64-V slice)

    // Vectorized uint4 load Q[qtok0..qtok0+3, 16, 256] * 0.0625f -> sQ[64][256] (4 uint4s/thread!)
    for (int idx = tid; idx < (64 * HEAD_DIM) / 8; idx += 512) {
        int r = idx >> 5;       // 0..63 (local_tok*16 + head)
        int c = (idx & 31) << 3;
        int gt = qtok0 + (r >> 4);
        if (gt < T_dense) {
            const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(
                Q_in + (static_cast<size_t>(gt) * 16 + (r & 15)) * HEAD_DIM + c));
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            *reinterpret_cast<uint4*>(&sm.sQ[r][c]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            *reinterpret_cast<uint4*>(&sm.sQ[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        sm.sM[tid] = -INFINITY;
        sm.sL[tid] = 0.0f;
    }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int last_valid_q = min(T_dense - 1, qtok0 + BQ - 1);
    const int max_key_pos = pos_start + last_valid_q;
    const int my_qtok = qtok0 + wm;
    const int my_q_limit = (my_qtok < T_dense) ? (pos_start + my_qtok) : -1;
    __syncthreads();

    auto load_kv_contig = [&](int k_base, int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            // 512 threads = EXACTLY 1 chunk of 16 FP8 bytes per thread (NO loop, ZERO per-elem scale muls!)
            const int ks = tid >> 4;
            const int d  = (tid & 15) << 4;
            if (ks < tile_n) {
                const Fp8KvRow528& row = kv_fp8[k_base + ks];
                if (!load_v && d == 0) {
                    sm.sSk[ks][0] = row.scale_k[0];
                    sm.sSk[ks][1] = row.scale_k[1];
                    sm.sSv[ks][0] = row.scale_v[0];
                    sm.sSv[ks][1] = row.scale_v[1];
                }
                const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                uint32_t out0[4], out1[4];
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                    float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                    out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                    out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                    float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                    out1[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                    out1[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[0] = make_uint4(out0[0], out0[1], out0[2], out0[3]);
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[1] = make_uint4(out1[0], out1[1], out1[2], out1[3]);
            } else {
                if (!load_v && d == 0) {
                    sm.sSk[ks][0] = 0.0f; sm.sSk[ks][1] = 0.0f;
                    sm.sSv[ks][0] = 0.0f; sm.sSv[ks][1] = 0.0f;
                }
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[1] = make_uint4(0, 0, 0, 0);
            }
        } else {
            const __nv_bfloat16* src_base = load_v ? V_bf16 : K_bf16;
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 8); idx += 512) {
                int ks = idx >> 5;
                int d  = (idx & 31) << 3;
                uint4 v = (ks < tile_n)
                    ? ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(k_base + ks) * HEAD_DIM + d))
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.sKV[ks][d]) = v;
            }
        }
    };

    for (int k_base = 0; k_base <= max_key_pos; k_base += TILE_K) {
        const int tile_n = min(TILE_K, max_key_pos + 1 - k_base);

        // 1. Cooperative contiguous load & dequant K[k_base .. k_base + tile_n - 1]
        load_kv_contig(k_base, tile_n, false);
        __syncthreads();

        // 2. QK^T Tensor Core GEMM (4 tokens x 16 heads x 32 keys across 16 warps; hoisted sk0/sk1!)
        {
            const int q_base = wm * 16;
            const int n0 = wn * 8;
            const int c0 = n0 + 2 * t;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            if constexpr (FP8_KV) {
                float s0_lo = 0.f, s1_lo = 0.f, s2_lo = 0.f, s3_lo = 0.f;
                float s0_hi = 0.f, s1_hi = 0.f, s2_hi = 0.f, s3_hi = 0.f;
#pragma unroll
                for (int k0 = 0; k0 < 128; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_lo, s1_lo, s2_lo, s3_lo, a0, a1, a2, a3, b0, b1, s0_lo, s1_lo, s2_lo, s3_lo);
                }
#pragma unroll
                for (int k0 = 128; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_hi, s1_hi, s2_hi, s3_hi, a0, a1, a2, a3, b0, b1, s0_hi, s1_hi, s2_hi, s3_hi);
                }
                const float sk0_0 = sm.sSk[c0    ][0], sk0_1 = sm.sSk[c0    ][1];
                const float sk1_0 = sm.sSk[c0 + 1][0], sk1_1 = sm.sSk[c0 + 1][1];
                s0 = fmaf(s0_lo, sk0_0, s0_hi * sk0_1);
                s1 = fmaf(s1_lo, sk1_0, s1_hi * sk1_1);
                s2 = fmaf(s2_lo, sk0_0, s2_hi * sk0_1);
                s3 = fmaf(s3_lo, sk1_0, s3_hi * sk1_1);
            } else {
#pragma unroll
                for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
                }
            }
            const bool v0 = (c0     < tile_n) && (k_base + c0     <= my_q_limit);
            const bool v1 = (c0 + 1 < tile_n) && (k_base + c0 + 1 <= my_q_limit);
            sm.sSP[q_base + g    ].f[c0    ] = v0 ? s0 : -INFINITY;
            sm.sSP[q_base + g    ].f[c0 + 1] = v1 ? s1 : -INFINITY;
            sm.sSP[q_base + g + 8].f[c0    ] = v0 ? s2 : -INFINITY;
            sm.sSP[q_base + g + 8].f[c0 + 1] = v1 ? s3 : -INFINITY;
        }
        __syncthreads();

        // 3. Online Softmax across 64 rows (folds sv0/sv1 directly into sSP.b[0/1]!)
        for (int r = warp_id; r < 64; r += 16) {
            float val = (lane < tile_n) ? sm.sSP[r].f[lane] : -INFINITY;
            float rmax = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = sm.sM[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (val > -INFINITY && m_new > -INFINITY) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            __syncwarp();
            if constexpr (FP8_KV) {
                sm.sSP[r].b[0][lane] = __float2bfloat16_rn(p * sm.sSv[lane][0]);
                sm.sSP[r].b[1][lane] = __float2bfloat16_rn(p * sm.sSv[lane][1]);
            } else {
                sm.sSP[r].b[0][lane] = __float2bfloat16_rn(p);
            }
            if (lane == 0) {
                sm.sM[r] = m_new;
                sm.sL[r] = sm.sL[r] * alpha + psum;
                sm.sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        // 4. Rescale running O + Cooperative load V[k_base .. k_base + tile_n - 1]
        {
            const int q_base = wm * 16;
            const float a_r0 = sm.sAlpha[q_base + g];
            const float a_r1 = sm.sAlpha[q_base + g + 8];
#pragma unroll
            for (int in = 0; in < 8; ++in) {
                accO[in][0] *= a_r0; accO[in][1] *= a_r0;
                accO[in][2] *= a_r1; accO[in][3] *= a_r1;
            }
        }
        load_kv_contig(k_base, tile_n, true);
        __syncthreads();

        // 5. PV Tensor Core GEMM: sP[v_grp][wm*16..+15, 32] @ sKV[32, wn*64..+63] -> accO[8][4]
        {
            const int q_base = wm * 16;
            const int v_base = wn * 64;
            const int v_grp  = FP8_KV ? (wn >> 1) : 0;
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g    ].b[v_grp][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g + 8].b[v_grp][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g    ].b[v_grp][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g + 8].b[v_grp][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.sKV[k0 + 2 * t    ][vc], sm.sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.sKV[k0 + 8 + 2 * t][vc], sm.sKV[k0 + 8 + 2 * t + 1][vc]);
                    sm121_mma_m16n8k16_bf16(accO[in][0], accO[in][1], accO[in][2], accO[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            accO[in][0], accO[in][1], accO[in][2], accO[in][3]);
                }
            }
        }
        __syncthreads();
    }

    // Finalize & coalesced BF16x2 write O_out[my_qtok, 16, 256]
    if (my_qtok < T_dense) {
        const int q_base = wm * 16;
        const float inv0 = (sm.sL[q_base + g    ] > 0.0f) ? (1.0f / sm.sL[q_base + g    ]) : 0.0f;
        const float inv1 = (sm.sL[q_base + g + 8] > 0.0f) ? (1.0f / sm.sL[q_base + g + 8]) : 0.0f;
        const int v_base = wn * 64;
        __nv_bfloat16* o0 = O_out + (static_cast<size_t>(my_qtok) * 16 + g    ) * HEAD_DIM;
        __nv_bfloat16* o1 = O_out + (static_cast<size_t>(my_qtok) * 16 + g + 8) * HEAD_DIM;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            int c0 = v_base + in * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(o0 + c0) = __floats2bfloat162_rn(accO[in][0] * inv0, accO[in][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o1 + c0) = __floats2bfloat162_rn(accO[in][2] * inv1, accO[in][3] * inv1);
        }
    }
}

template <bool FP8_KV>
inline void launch_dsa_dense_mqa_tc16_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    __nv_bfloat16* O_out,
    int pos_start,
    int T_dense,
    cudaStream_t stream) {

    if (T_dense <= 0) return;
    static bool attr_set = false;
    constexpr size_t smem_bytes = sizeof(DenseMqaSmemLayout);
    if (!attr_set) {
        cudaFuncSetAttribute(
            dsa_dense_mqa_tc16_prefill_kernel<FP8_KV>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        attr_set = true;
    }
    const int grid = (T_dense + 3) / 4;
    dsa_dense_mqa_tc16_prefill_kernel<FP8_KV><<<grid, 512, smem_bytes, stream>>>(
        Q_in, kv_fp8, K_bf16, V_bf16, O_out, pos_start, T_dense);
}

// 4c. Sparse 16-head-shared BF16 TC MQA for rows 2048..T-1 (EXACT signature preserved!)
template <bool FP8_KV>
__global__ void __launch_bounds__(128) dsa_sparse_mqa_tc16_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [max_seq, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [max_seq, 256] (if !FP8_KV)
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T) {

    constexpr int HEAD_DIM = 256;
    constexpr int KV_STRIDE = 264;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    const int qtok = blockIdx.x;
    if (qtok >= T) return;

    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sQ[16][HEAD_DIM];
    __shared__ alignas(16) __nv_bfloat16 sKV[TILE_K][KV_STRIDE];
    __shared__ alignas(16) float         sS[16][TILE_K];
    __shared__ alignas(16) __nv_bfloat16 sP[2][16][TILE_K]; // [0]=P*sv0 (V 0..127), [1]=P*sv1 (V 128..255)
    __shared__ float sSk[TILE_K][2];                        // hoisted per-block FP8 scale_k[0..1]
    __shared__ float sSv[TILE_K][2];                        // hoisted per-block FP8 scale_v[0..1]
    __shared__ float sM[16];
    __shared__ float sL[16];
    __shared__ float sAlpha[16];
    __shared__ int32_t sIdx[TILE_K];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_in + static_cast<size_t>(qtok) * 16 * HEAD_DIM);
    for (int idx = tid; idx < (16 * HEAD_DIM) / 8; idx += 128) {
        const uint4 qv = ld_nc_u4(q_u4 + idx);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        int r = idx >> 5;
        int c = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(&sQ[r][c]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (tid < 16) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
    }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int n_keys = topk_lens[qtok];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(qtok) * topk_stride;
    __syncthreads();

    auto load_kv_tile = [&](int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            // Hoisted FP8 scales: zero per-element FP32 multiplies! Raw E4M3 -> BF16 is 100% lossless.
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 16); idx += 128) {
                int ks = idx >> 4;
                int d  = (idx & 15) << 4;
                if (ks < tile_n) {
                    const Fp8KvRow528& row = kv_fp8[sIdx[ks]];
                    const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                    const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                    uint32_t out0[4], out1[4];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                        out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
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
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 8); idx += 128) {
                int ks = idx >> 5;
                int d  = (idx & 31) << 3;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (ks < tile_n) {
                    v = ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(sIdx[ks]) * HEAD_DIM + d));
                }
                *reinterpret_cast<uint4*>(&sKV[ks][d]) = v;
            }
        }
    };

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);
        if (tid < tile_n) {
            const int32_t kpos = idx_row[base + tid];
            sIdx[tid] = kpos;
            if constexpr (FP8_KV) {
                const Fp8KvRow528& row = kv_fp8[kpos];
                sSk[tid][0] = row.scale_k[0];
                sSk[tid][1] = row.scale_k[1];
                sSv[tid][0] = row.scale_v[0];
                sSv[tid][1] = row.scale_v[1];
            }
        } else if (tid < TILE_K) {
            if constexpr (FP8_KV) {
                sSk[tid][0] = 0.0f; sSk[tid][1] = 0.0f;
                sSv[tid][0] = 0.0f; sSv[tid][1] = 0.0f;
            }
        }
        __syncthreads();

        load_kv_tile(tile_n, false);
        __syncthreads();

        {
            const int n0 = warp_id * 8;
            const int c0 = n0 + 2 * t;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            if constexpr (FP8_KV) {
                float s0_lo = 0.f, s1_lo = 0.f, s2_lo = 0.f, s3_lo = 0.f;
                float s0_hi = 0.f, s1_hi = 0.f, s2_hi = 0.f, s3_hi = 0.f;
#pragma unroll
                for (int k0 = 0; k0 < 128; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_lo, s1_lo, s2_lo, s3_lo, a0, a1, a2, a3, b0, b1, s0_lo, s1_lo, s2_lo, s3_lo);
                }
#pragma unroll
                for (int k0 = 128; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_hi, s1_hi, s2_hi, s3_hi, a0, a1, a2, a3, b0, b1, s0_hi, s1_hi, s2_hi, s3_hi);
                }
                const float sk0_0 = sSk[c0    ][0], sk0_1 = sSk[c0    ][1];
                const float sk1_0 = sSk[c0 + 1][0], sk1_1 = sSk[c0 + 1][1];
                s0 = fmaf(s0_lo, sk0_0, s0_hi * sk0_1);
                s1 = fmaf(s1_lo, sk1_0, s1_hi * sk1_1);
                s2 = fmaf(s2_lo, sk0_0, s2_hi * sk0_1);
                s3 = fmaf(s3_lo, sk1_0, s3_hi * sk1_1);
            } else {
#pragma unroll
                for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
                }
            }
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
            float m_old = sM[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (lane < tile_n) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if constexpr (FP8_KV) {
                sP[0][r][lane] = __float2bfloat16_rn(p * sSv[lane][0]);
                sP[1][r][lane] = __float2bfloat16_rn(p * sSv[lane][1]);
            } else {
                sP[0][r][lane] = __float2bfloat16_rn(p);
            }
            if (lane == 0) {
                sM[r] = m_new;
                sL[r] = sL[r] * alpha + psum;
                sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        {
            const float a_r0 = sAlpha[g];
            const float a_r1 = sAlpha[g + 8];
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
            const int v_grp  = FP8_KV ? (warp_id >> 1) : 0;
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g + 8][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sKV[k0 + 2 * t    ][vc], sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sKV[k0 + 8 + 2 * t][vc], sKV[k0 + 8 + 2 * t + 1][vc]);
                    sm121_mma_m16n8k16_bf16(accO[in][0], accO[in][1], accO[in][2], accO[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            accO[in][0], accO[in][1], accO[in][2], accO[in][3]);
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
        *reinterpret_cast<__nv_bfloat162*>(o0 + c0) = __floats2bfloat162_rn(accO[in][0] * inv0, accO[in][1] * inv0);
        *reinterpret_cast<__nv_bfloat162*>(o1 + c0) = __floats2bfloat162_rn(accO[in][2] * inv1, accO[in][3] * inv1);
    }
}

// ============================================================================
// 5. Wave 2A High-Efficiency FP8-in-SMEM HMMA.16816 DSA Prefill (G=2, BN=64, 256t!)
//    - 5a: dsa_dense_mqa_fp8_g2_hmma_kernel  (Dense Causal 0..2047, 2 CTAs/SM, ~3x faster!)
//    - 5b: dsa_sparse_mqa_union_g2_hmma_kernel (Exact-Masked G=2 Union-Query Sparse 2048..T-1,
//          Warp-0 streaming 2-way merge of strictly ascending topk_indices -> Shared tiles
//          load K/V ONCE for both q0 & q1 + hardware cvt.rn.f16x2.e4m3x2 + ldmatrix.trans -> ~4-5x faster!)
//    - Zero register spills, 40.5 KiB static SMEM (2 CTAs/SM = 16 warps/SM on GB10!)
// ============================================================================

__device__ __forceinline__ void w2a_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
    r0 = r1 = r2 = r3 = 0u; (void)ptr;
#endif
}

__device__ __forceinline__ void w2a_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
    r0 = r1 = r2 = r3 = 0u; (void)ptr;
#endif
}

__device__ __forceinline__ void w2a_e4m3x4_to_f16x2x2(uint32_t x, uint32_t& h0, uint32_t& h1) {
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x & 0xFFFFu), __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x >> 16), __NV_E4M3);
    h0 = *reinterpret_cast<const uint32_t*>(&r0);
    h1 = *reinterpret_cast<const uint32_t*>(&r1);
}

__device__ __forceinline__ void w2a_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float w2a_fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float w2a_fast_rcp_f32(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

// Helper: load Q[2, 16, 256] BF16 -> K-permuted FP16 * 0.0625f in s_q[2][16][32]
__device__ __forceinline__ void w2a_load_q_g2_f16(
    const __nv_bfloat16* __restrict__ Q_in,
    uint4 (&s_q)[2][16][32],
    uint32_t row0,
    bool has_q1,
    uint32_t tid) {

    constexpr float ATTN_SCALE = 0.0625f;
    const uint32_t qr = tid >> 4;  // 0..15 (Q head)
    const uint32_t ck = tid & 15u; // 0..15 (16-element chunk)
#pragma unroll
    for (uint32_t qi = 0u; qi < 2u; ++qi) {
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 h1 = make_uint4(0u, 0u, 0u, 0u);
        if (qi == 0u || has_q1) {
            const uint4* qp = reinterpret_cast<const uint4*>(
                Q_in + (static_cast<size_t>(row0 + qi) * 16ull + qr) * 256ull);
            const uint4 q0 = ld_nc_u4(qp + (ck << 1) + 0u);
            const uint4 q1 = ld_nc_u4(qp + (ck << 1) + 1u);
            auto b2_to_h2 = [](uint32_t u) -> uint32_t {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
                const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
                return *reinterpret_cast<const uint32_t*>(&h);
            };
            const uint32_t x0 = b2_to_h2(q0.x), x1 = b2_to_h2(q0.y), x2 = b2_to_h2(q0.z), x3 = b2_to_h2(q0.w);
            const uint32_t x4 = b2_to_h2(q1.x), x5 = b2_to_h2(q1.y), x6 = b2_to_h2(q1.z), x7 = b2_to_h2(q1.w);
            // K-permute [0..1, 4..5, 8..9, 12..13] and [2..3, 6..7, 10..11, 14..15] to match E4M3 ldmatrix!
            h0 = make_uint4(x0, x2, x4, x6);
            h1 = make_uint4(x1, x3, x5, x7);
        }
        s_q[qi][qr][((ck << 1) + 0u) ^ (qr & 7u)] = h0;
        s_q[qi][qr][((ck << 1) + 1u) ^ (qr & 7u)] = h1;
    }
}

// Helper: write O[2, 16, 256] BF16 from warp register accumulators o0[4][4], o1[4][4]
__device__ __forceinline__ void w2a_store_o_g2_bf16(
    __nv_bfloat16* __restrict__ O_out,
    uint32_t row0,
    bool has_q1,
    const float (&o0)[4][4],
    const float (&o1)[4][4],
    float l0_lo, float l0_hi,
    float l1_lo, float l1_hi,
    uint32_t warp_id, uint32_t gid, uint32_t tid4) {

    const uint32_t c_base = warp_id * 32u + (tid4 << 2);
    auto store_row_pair = [&](uint32_t q_row, const float (&oa)[4][4], float l_lo, float l_hi) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(q_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(q_row) * 16ull + gid + 8u) * 256ull;
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + c_base +  0u) = __floats2bfloat162_rn(oa[0][0] * inv_lo, oa[1][0] * inv_lo);
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + c_base +  2u) = __floats2bfloat162_rn(oa[0][1] * inv_lo, oa[1][1] * inv_lo);
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + c_base + 16u) = __floats2bfloat162_rn(oa[2][0] * inv_lo, oa[3][0] * inv_lo);
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + c_base + 18u) = __floats2bfloat162_rn(oa[2][1] * inv_lo, oa[3][1] * inv_lo);

        *reinterpret_cast<__nv_bfloat162*>(dst_hi + c_base +  0u) = __floats2bfloat162_rn(oa[0][2] * inv_hi, oa[1][2] * inv_hi);
        *reinterpret_cast<__nv_bfloat162*>(dst_hi + c_base +  2u) = __floats2bfloat162_rn(oa[0][3] * inv_hi, oa[1][3] * inv_hi);
        *reinterpret_cast<__nv_bfloat162*>(dst_hi + c_base + 16u) = __floats2bfloat162_rn(oa[2][2] * inv_hi, oa[3][2] * inv_hi);
        *reinterpret_cast<__nv_bfloat162*>(dst_hi + c_base + 18u) = __floats2bfloat162_rn(oa[2][3] * inv_hi, oa[3][3] * inv_hi);
    };
    store_row_pair(row0, o0, l0_lo, l0_hi);
    if (has_q1) store_row_pair(row0 + 1u, o1, l1_lo, l1_hi);
}

// 5a. Dense Causal FP8-in-SMEM G=2 HMMA.16816 MQA Prefill (2 CTAs/SM, reverse CTA scheduling!)
__global__ void __launch_bounds__(256, 2) dsa_dense_mqa_fp8_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,  // [T_dense, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,  // [max_seq]
    __nv_bfloat16* __restrict__ O_out,       // [T_dense, 16, 256]
    int pos_start,
    int T_dense) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: longest rows first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_dense) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_dense);

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    __shared__ alignas(16) uint4    s_q[2][16][32];   // 16,384 B
    __shared__ alignas(16) uint4    s_kv_fp8[64][16]; // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];      //  4,096 B
    __shared__ alignas(16) float    s_sc[64][2];      //    512 B
    __shared__ alignas(16) float    s_wmax[32][8];    //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];    //  1,024 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, has_q1, tid);
    __syncthreads();

    const uint32_t lim0 = static_cast<uint32_t>(pos_start) + row0 + 1u;
    const uint32_t lim1 = has_q1 ? (static_cast<uint32_t>(pos_start) + row1 + 1u) : lim0;
    const uint32_t r32   = tid >> 3;
    const uint32_t c8    = tid & 7u;
    const uint32_t c16_0 = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
    const uint32_t v_col_ld = (warp_id << 1) + (lane >> 4);
    const uint32_t k0_idx   = warp_id * 8u + (tid4 << 1);
    const uint32_t p_row_ld = lane & 15u;
    const uint32_t v_sc_grp = warp_id >> 2; // 0 for dims 0..127, 1 for dims 128..255
    constexpr float LOG2E   = 1.4426950408889634074f;

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    auto prefetch_kv = [&](uint32_t kbase, bool load_v, uint4& r0a, uint4& r0b, uint4& r1a, uint4& r1b, float2& sc_reg) {
        const uint32_t k0 = kbase + r32;
        const uint32_t k1 = k0 + 32u;
        r0a = r0b = r1a = r1b = make_uint4(0u, 0u, 0u, 0u);
        if (k0 < lim1) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k0].v_fp8 : kv_fp8[k0].k_fp8);
            r0a = ld_nc_u4(src + (c8 << 1) + 0u);
            r0b = ld_nc_u4(src + (c8 << 1) + 1u);
        }
        if (k1 < lim1) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k1].v_fp8 : kv_fp8[k1].k_fp8);
            r1a = ld_nc_u4(src + (c8 << 1) + 0u);
            r1b = ld_nc_u4(src + (c8 << 1) + 1u);
        }
        if (tid < 64u) {
            const uint32_t kt = kbase + tid;
            sc_reg = (kt < lim1)
                ? *reinterpret_cast<const float2*>(load_v ? kv_fp8[kt].scale_v : kv_fp8[kt].scale_k)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 r0a, r0b, r1a, r1b;
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (lim1 > 0u) prefetch_kv(0u, false, r0a, r0b, r1a, r1b, sc_reg);

    for (uint32_t kbase = 0u; kbase < lim1; kbase += 64u) {
        // 1. Store K to SMEM + Barrier
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[tid][0] = sc_reg.x; s_sc[tid][1] = sc_reg.y; }
        __syncthreads();

        // 2. Overlap V prefetch behind Q @ K^T!
        prefetch_kv(kbase, true, r0a, r0b, r1a, r1b, sc_reg);

        // 3. Q @ K^T (2 halves: d=0..127 -> scale_k[0], d=128..255 -> scale_k[1])
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t gp = (half << 1) + sub;
                uint32_t rk0, rk1, rk2, rk3;
                w2a_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                const uint32_t g0 = gp << 1;
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t qc[4] = {
                    ((g0 << 2) + 0u + (lane >> 4)) ^ (q_row_ld & 7u),
                    ((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u),
                    ((g0 << 2) + 4u + (lane >> 4)) ^ (q_row_ld & 7u),
                    ((g0 << 2) + 6u + (lane >> 4)) ^ (q_row_ld & 7u)
                };
                const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    w2a_e4m3x4_to_f16x2x2(rks[q], b0, b1);
                    w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    if (has_q1) {
                        w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][qc[q]]);
                        w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            const float ke = s_sc[k0_idx + 0u][half];
            const float ko = s_sc[k0_idx + 1u][half];
            s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
            s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
            if (has_q1) {
                s1[0] = fmaf(u0, ke, s1[0]); s1[1] = fmaf(u1, ko, s1[1]);
                s1[2] = fmaf(u2, ke, s1[2]); s1[3] = fmaf(u3, ko, s1[3]);
            }
        }

        const bool v0_0 = (kbase + k0_idx + 0u) < lim0;
        const bool v0_1 = (kbase + k0_idx + 1u) < lim0;
        s0[0] = v0_0 ? (s0[0] * LOG2E) : -1e30f; s0[1] = v0_1 ? (s0[1] * LOG2E) : -1e30f;
        s0[2] = v0_0 ? (s0[2] * LOG2E) : -1e30f; s0[3] = v0_1 ? (s0[3] * LOG2E) : -1e30f;
        float rm0_lo = fmaxf(s0[0], s0[1]);
        rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 1));
        rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 2));
        float rm0_hi = fmaxf(s0[2], s0[3]);
        rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 1));
        rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 2));
        if (tid4 == 0u) {
            s_wmax[gid     ][warp_id] = rm0_lo;
            s_wmax[gid + 8u][warp_id] = rm0_hi;
        }

        const bool v1_0 = has_q1 && ((kbase + k0_idx + 0u) < lim1);
        const bool v1_1 = has_q1 && ((kbase + k0_idx + 1u) < lim1);
        if (has_q1) {
            s1[0] = v1_0 ? (s1[0] * LOG2E) : -1e30f; s1[1] = v1_1 ? (s1[1] * LOG2E) : -1e30f;
            s1[2] = v1_0 ? (s1[2] * LOG2E) : -1e30f; s1[3] = v1_1 ? (s1[3] * LOG2E) : -1e30f;
            float rm1_lo = fmaxf(s1[0], s1[1]);
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 1));
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 2));
            float rm1_hi = fmaxf(s1[2], s1[3]);
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 1));
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 2));
            if (tid4 == 0u) {
                s_wmax[16u + gid     ][warp_id] = rm1_lo;
                s_wmax[16u + gid + 8u][warp_id] = rm1_hi;
            }
        }
        __syncthreads();

        // 4. Store V to SMEM + Online Softmax + Rescale O
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[tid][0] = sc_reg.x; s_sc[tid][1] = sc_reg.y; }

        float mn0_lo, mn0_hi, al0_lo, al0_hi;
        bool val0_lo = false, val0_hi = false;
        {
            const float4 a = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 b = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
            const float4 c = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            const float4 d = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            const float p00 = (v0_0 && val0_lo) ? w2a_fast_exp2f(s0[0] - mn0_lo) : 0.0f;
            const float p01 = (v0_1 && val0_lo) ? w2a_fast_exp2f(s0[1] - mn0_lo) : 0.0f;
            const float p02 = (v0_0 && val0_hi) ? w2a_fast_exp2f(s0[2] - mn0_hi) : 0.0f;
            const float p03 = (v0_1 && val0_hi) ? w2a_fast_exp2f(s0[3] - mn0_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { s_wsum[gid][warp_id] = rs_lo; s_wsum[gid + 8u][warp_id] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
            s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }

        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val1_lo = false, val1_hi = false;
        if (has_q1) {
            const float4 a = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][0]);
            const float4 b = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][4]);
            const float4 c = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][0]);
            const float4 d = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            const float p00 = (v1_0 && val1_lo) ? w2a_fast_exp2f(s1[0] - mn1_lo) : 0.0f;
            const float p01 = (v1_1 && val1_lo) ? w2a_fast_exp2f(s1[1] - mn1_lo) : 0.0f;
            const float p02 = (v1_0 && val1_hi) ? w2a_fast_exp2f(s1[2] - mn1_hi) : 0.0f;
            const float p03 = (v1_1 && val1_hi) ? w2a_fast_exp2f(s1[3] - mn1_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { s_wsum[16u + gid][warp_id] = rs_lo; s_wsum[16u + gid + 8u][warp_id] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
            s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }
        __syncthreads();

        // 5. Overlap K_next prefetch behind P @ V!
        if (kbase + 64u < lim1) prefetch_kv(kbase + 64u, false, r0a, r0b, r1a, r1b, sc_reg);

        // 6. Update l/m + P @ V
        {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
            l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m0_lo = mn0_lo; m0_hi = mn0_hi;
        }
        if (has_q1) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][4]);
            l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m1_lo = mn1_lo; m1_hi = mn1_hi;
        }

        const bool any_q0 = (val0_lo || val0_hi);
        const bool any_q1 = has_q1 && (val1_lo || val1_hi);
        if (any_q0 || any_q1) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                const uint32_t kb    = kv_k << 4;
                const uint32_t v_row = kb + (lane & 15u);
                uint32_t vr0, vr1, vr2, vr3;
                w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

                const float vs0 = s_sc[kb + (tid4 << 1) + 0u][v_sc_grp];
                const float vs1 = s_sc[kb + (tid4 << 1) + 1u][v_sc_grp];
                const float vs8 = s_sc[kb + (tid4 << 1) + 8u][v_sc_grp];
                const float vs9 = s_sc[kb + (tid4 << 1) + 9u][v_sc_grp];
                float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
                const float v_out = vmax * (1.0f / 256.0f);
                const __half2 h_v01 = __floats2half2_rn(vs0 * v_inv, vs1 * v_inv);
                const __half2 h_v89 = __floats2half2_rn(vs8 * v_inv, vs9 * v_inv);

                const uint32_t p_col = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);
                uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
                uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
                if (any_q0) {
                    uint32_t hp0, hp1, hp2, hp3;
                    w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[p_row_ld][p_col]);
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    a0_0 = *reinterpret_cast<const uint32_t*>(&ah0); a0_1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    a0_2 = *reinterpret_cast<const uint32_t*>(&ah2); a0_3 = *reinterpret_cast<const uint32_t*>(&ah3);
                }
                if (any_q1) {
                    uint32_t hp0, hp1, hp2, hp3;
                    w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[16u + p_row_ld][p_col]);
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    a1_0 = *reinterpret_cast<const uint32_t*>(&ah0); a1_1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    a1_2 = *reinterpret_cast<const uint32_t*>(&ah2); a1_3 = *reinterpret_cast<const uint32_t*>(&ah3);
                }

                const uint32_t bp[4] = {
                    __byte_perm(vr0, vr1, 0x6420u),
                    __byte_perm(vr0, vr1, 0x7531u),
                    __byte_perm(vr2, vr3, 0x6420u),
                    __byte_perm(vr2, vr3, 0x7531u)
                };
#pragma unroll
                for (int od = 0; od < 4; ++od) {
                    uint32_t b0, b1;
                    w2a_e4m3x4_to_f16x2x2(bp[od], b0, b1);
                    if (any_q0) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0_0, a0_1, a0_2, a0_3, b0, b1);
                        o0[od][0] = fmaf(t0, v_out, o0[od][0]); o0[od][1] = fmaf(t1, v_out, o0[od][1]);
                        o0[od][2] = fmaf(t2, v_out, o0[od][2]); o0[od][3] = fmaf(t3, v_out, o0[od][3]);
                    }
                    if (any_q1) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a1_0, a1_1, a1_2, a1_3, b0, b1);
                        o1[od][0] = fmaf(t0, v_out, o1[od][0]); o1[od][1] = fmaf(t1, v_out, o1[od][1]);
                        o1[od][2] = fmaf(t2, v_out, o1[od][2]); o1[od][3] = fmaf(t3, v_out, o1[od][3]);
                    }
                }
            }
        }
        if (kbase + 64u < lim1) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

// 5b. Exact-Masked G=2 Union-Query Sparse-MQA FP8-in-SMEM HMMA.16816 Prefill (2 CTAs/SM!)
//     - Exploits strictly ascending topk_indices[q0], topk_indices[q1] emitted by DSA Top-K.
//     - Warp-0 streaming 2-way merge classifies keys into Shared (1x KV load for both q0 & q1!)
//       and Paired-Private (32 q0 + 32 q1 packed into BN=64 -> 100% warp utilization!).
__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_union_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (strictly ascending!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr uint32_t MODE_DONE   = 0u;
    constexpr uint32_t MODE_SHARED = 1u;
    constexpr uint32_t MODE_PAIRED = 2u;
    constexpr uint32_t MODE_SOLO0  = 3u;
    constexpr uint32_t MODE_SOLO1  = 4u;

    const uint32_t row0 = blockIdx.x << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    __shared__ alignas(16) uint4    s_q[2][16][32];   // 16,384 B
    __shared__ alignas(16) uint4    s_kv_fp8[64][16]; // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];      //  4,096 B
    __shared__ alignas(16) float    s_sc[64][2];      //    512 B
    __shared__ alignas(16) float    s_wmax[32][8];    //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];    //  1,024 B
    __shared__ int32_t              s_slot[2][64];    //    512 B
    __shared__ int32_t              s_sh[128];        //    512 B
    __shared__ int32_t              s_pr0[128];       //    512 B
    __shared__ int32_t              s_pr1[128];       //    512 B
    __shared__ uint32_t             s_mode[2];        //      8 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, has_q1, tid);

    const uint32_t n0 = static_cast<uint32_t>(topk_lens[row0]);
    const uint32_t n1 = has_q1 ? static_cast<uint32_t>(topk_lens[row1]) : 0u;
    const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
    const int32_t* tk1 = has_q1 ? (topk_indices + static_cast<size_t>(row1) * topk_stride) : nullptr;

    uint32_t p0 = 0u, p1 = 0u;
    uint32_t sh_head = 0u, sh_tail = 0u;
    uint32_t pr0_head = 0u, pr0_tail = 0u;
    uint32_t pr1_head = 0u, pr1_tail = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0) return -1;
        return (page_table == nullptr) ? kp : ((page_table[kp >> 6] << 6) | (kp & 63));
    };

    auto emit_next_tile = [&](uint32_t buf) {
        if (warp_id != 0u) return;
        while ((p0 < n0 || p1 < n1) &&
               (sh_tail - sh_head) < 64u &&
               !((pr0_tail - pr0_head) >= 32u && (pr1_tail - pr1_head) >= 32u) &&
               (pr0_tail - pr0_head) < 64u &&
               (pr1_tail - pr1_head) < 64u) {
            const uint32_t i0 = p0 + lane;
            const uint32_t i1 = p1 + lane;
            const int32_t  a  = (i0 < n0) ? __ldg(&tk0[i0]) : 0x7FFFFFFF;
            const int32_t  b  = (i1 < n1) ? __ldg(&tk1[i1]) : 0x7FFFFFFF;
            const int32_t  al = __shfl_sync(0xFFFFFFFFu, a, 31);
            const int32_t  bl = __shfl_sync(0xFFFFFFFFu, b, 31);
            const int32_t  vc = (al < bl) ? al : bl;
            const bool a_act  = (a < 0x7FFFFFFF) && (a <= vc);
            const bool b_act  = (b < 0x7FFFFFFF) && (b <= vc);

            uint32_t lo = 0u;
#pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo + step;
                const int32_t  bm  = __shfl_sync(0xFFFFFFFFu, b, static_cast<int>(mid));
                if (bm <= a) lo = mid;
            }
            const int32_t b_cand = __shfl_sync(0xFFFFFFFFu, b, static_cast<int>(lo));
            const bool a_in_b = a_act && (b_cand == a);
            const bool a_priv = a_act && !a_in_b;

            uint32_t lo2 = 0u;
#pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo2 + step;
                const int32_t  am  = __shfl_sync(0xFFFFFFFFu, a, static_cast<int>(mid));
                if (am <= b) lo2 = mid;
            }
            const int32_t a_cand = __shfl_sync(0xFFFFFFFFu, a, static_cast<int>(lo2));
            const bool b_priv = b_act && (a_cand != b);

            const uint32_t m_sh  = __ballot_sync(0xFFFFFFFFu, a_in_b);
            const uint32_t m_pr0 = __ballot_sync(0xFFFFFFFFu, a_priv);
            const uint32_t m_pr1 = __ballot_sync(0xFFFFFFFFu, b_priv);
            if (a_in_b) s_sh [(sh_tail  + static_cast<uint32_t>(__popc(m_sh  & lt_mask))) & 127u] = a;
            if (a_priv) s_pr0[(pr0_tail + static_cast<uint32_t>(__popc(m_pr0 & lt_mask))) & 127u] = a;
            if (b_priv) s_pr1[(pr1_tail + static_cast<uint32_t>(__popc(m_pr1 & lt_mask))) & 127u] = b;
            sh_tail  += static_cast<uint32_t>(__popc(m_sh));
            pr0_tail += static_cast<uint32_t>(__popc(m_pr0));
            pr1_tail += static_cast<uint32_t>(__popc(m_pr1));
            p0 += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, a_act)));
            p1 += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, b_act)));
            __syncwarp();
        }

        const uint32_t c_sh  = sh_tail  - sh_head;
        const uint32_t c_pr0 = pr0_tail - pr0_head;
        const uint32_t c_pr1 = pr1_tail - pr1_head;
        const bool     eof   = (p0 >= n0 && p1 >= n1);

        if (c_sh >= 64u || (eof && c_sh > 0u)) {
            const uint32_t k = (c_sh < 64u) ? c_sh : 64u;
            s_slot[buf][lane]       = (lane < k)       ? resolve_phys(s_sh[(sh_head + lane)       & 127u]) : -1;
            s_slot[buf][lane + 32u] = (lane + 32u < k) ? resolve_phys(s_sh[(sh_head + lane + 32u) & 127u]) : -1;
            sh_head += k;
            if (lane == 0u) s_mode[buf] = MODE_SHARED;
        } else if (c_pr0 >= 32u && c_pr1 >= 32u) {
            s_slot[buf][lane]       = resolve_phys(s_pr0[(pr0_head + lane) & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr1[(pr1_head + lane) & 127u]);
            pr0_head += 32u;
            pr1_head += 32u;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else if (c_pr0 >= 64u) {
            s_slot[buf][lane]       = resolve_phys(s_pr0[(pr0_head + lane)       & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr0[(pr0_head + lane + 32u) & 127u]);
            pr0_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO0;
        } else if (c_pr1 >= 64u) {
            s_slot[buf][lane]       = resolve_phys(s_pr1[(pr1_head + lane)       & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr1[(pr1_head + lane + 32u) & 127u]);
            pr1_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO1;
        } else if (c_pr0 > 0u || c_pr1 > 0u) {
            const uint32_t k0 = (c_pr0 < 32u) ? c_pr0 : 32u;
            const uint32_t k1 = (c_pr1 < 32u) ? c_pr1 : 32u;
            s_slot[buf][lane]       = (lane < k0) ? resolve_phys(s_pr0[(pr0_head + lane) & 127u]) : -1;
            s_slot[buf][lane + 32u] = (lane < k1) ? resolve_phys(s_pr1[(pr1_head + lane) & 127u]) : -1;
            pr0_head += k0;
            pr1_head += k1;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else {
            if (lane == 0u) s_mode[buf] = MODE_DONE;
        }
    };

    emit_next_tile(0u);
    __syncthreads();

    const uint32_t r32   = tid >> 3;
    const uint32_t c8    = tid & 7u;
    const uint32_t c16_0 = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
    const uint32_t v_col_ld = (warp_id << 1) + (lane >> 4);
    const uint32_t k0_idx   = warp_id * 8u + (tid4 << 1);
    const uint32_t p_row_ld = lane & 15u;
    const uint32_t v_sc_grp = warp_id >> 2;
    constexpr float LOG2E   = 1.4426950408889634074f;

    auto prefetch_slot_kv = [&](uint32_t buf, bool load_v, uint4& r0a, uint4& r0b, uint4& r1a, uint4& r1b, float2& sc_reg) {
        const int32_t sl0 = s_slot[buf][r32];
        const int32_t sl1 = s_slot[buf][r32 + 32u];
        r0a = r0b = r1a = r1b = make_uint4(0u, 0u, 0u, 0u);
        if (sl0 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            r0a = ld_nc_u4(src + (c8 << 1) + 0u);
            r0b = ld_nc_u4(src + (c8 << 1) + 1u);
        }
        if (sl1 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            r1a = ld_nc_u4(src + (c8 << 1) + 0u);
            r1b = ld_nc_u4(src + (c8 << 1) + 1u);
        }
        if (tid < 64u) {
            const int32_t sl = s_slot[buf][tid];
            sc_reg = (sl >= 0)
                ? *reinterpret_cast<const float2*>(load_v ? kv_fp8[sl].scale_v : kv_fp8[sl].scale_k)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 r0a, r0b, r1a, r1b;
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (s_mode[0] != MODE_DONE) {
        prefetch_slot_kv(0u, false, r0a, r0b, r1a, r1b, sc_reg);
        emit_next_tile(1u);
    }

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    uint32_t sb = 0u;
    while (true) {
        const uint32_t mode = s_mode[sb];
        if (mode == MODE_DONE) break;
        const uint32_t next_sb = sb ^ 1u;

        // 1. Store K_cur to SMEM + Barrier
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[tid][0] = sc_reg.x; s_sc[tid][1] = sc_reg.y; }
        __syncthreads();

        // 2. Prefetch V_cur overlapped with Q @ K^T!
        prefetch_slot_kv(sb, true, r0a, r0b, r1a, r1b, sc_reg);

        // 3. Q @ K^T
        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (mode == MODE_SHARED) {
#pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t gp = (half << 1) + sub;
                    uint32_t rk0, rk1, rk2, rk3;
                    w2a_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                    const uint32_t g0 = gp << 1;
                    const uint32_t qc[4] = {
                        ((g0 << 2) + 0u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 4u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 6u + (lane >> 4)) ^ (q_row_ld & 7u)
                    };
                    const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        w2a_e4m3x4_to_f16x2x2(rks[q], b0, b1);
                        w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][qc[q]]);
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][qc[q]]);
                        w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                    }
                }
                const float ke = s_sc[k0_idx + 0u][half];
                const float ko = s_sc[k0_idx + 1u][half];
                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
                s1[0] = fmaf(u0, ke, s1[0]); s1[1] = fmaf(u1, ko, s1[1]);
                s1[2] = fmaf(u2, ke, s1[2]); s1[3] = fmaf(u3, ko, s1[3]);
            }
            s0[0] = v0 ? (s0[0] * LOG2E) : -1e30f; s0[1] = v1 ? (s0[1] * LOG2E) : -1e30f;
            s0[2] = v0 ? (s0[2] * LOG2E) : -1e30f; s0[3] = v1 ? (s0[3] * LOG2E) : -1e30f;
            s1[0] = v0 ? (s1[0] * LOG2E) : -1e30f; s1[1] = v1 ? (s1[1] * LOG2E) : -1e30f;
            s1[2] = v0 ? (s1[2] * LOG2E) : -1e30f; s1[3] = v1 ? (s1[3] * LOG2E) : -1e30f;
            float rm0_lo = fmaxf(s0[0], s0[1]); rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 1)); rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 2));
            float rm0_hi = fmaxf(s0[2], s0[3]); rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 1)); rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 2));
            float rm1_lo = fmaxf(s1[0], s1[1]); rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 1)); rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 2));
            float rm1_hi = fmaxf(s1[2], s1[3]); rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 1)); rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 2));
            if (tid4 == 0u) {
                s_wmax[gid       ][warp_id] = rm0_lo; s_wmax[gid +  8u ][warp_id] = rm0_hi;
                s_wmax[gid + 16u ][warp_id] = rm1_lo; s_wmax[gid + 24u ][warp_id] = rm1_hi;
            }
        } else {
            const uint32_t my_qi = (mode == MODE_SOLO0) ? 0u : ((mode == MODE_SOLO1) ? 1u : (warp_id >> 2));
#pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t gp = (half << 1) + sub;
                    uint32_t rk0, rk1, rk2, rk3;
                    w2a_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                    const uint32_t g0 = gp << 1;
                    const uint32_t qc[4] = {
                        ((g0 << 2) + 0u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 4u + (lane >> 4)) ^ (q_row_ld & 7u),
                        ((g0 << 2) + 6u + (lane >> 4)) ^ (q_row_ld & 7u)
                    };
                    const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        w2a_e4m3x4_to_f16x2x2(rks[q], b0, b1);
                        w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q[my_qi][q_row_ld][qc[q]]);
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    }
                }
                const float ke = s_sc[k0_idx + 0u][half];
                const float ko = s_sc[k0_idx + 1u][half];
                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
            }
            s0[0] = v0 ? (s0[0] * LOG2E) : -1e30f; s0[1] = v1 ? (s0[1] * LOG2E) : -1e30f;
            s0[2] = v0 ? (s0[2] * LOG2E) : -1e30f; s0[3] = v1 ? (s0[3] * LOG2E) : -1e30f;
            float rm_lo = fmaxf(s0[0], s0[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
            float rm_hi = fmaxf(s0[2], s0[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
            if (tid4 == 0u) {
                const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                s_wmax[(my_qi << 4) + gid     ][wslot] = rm_lo;
                s_wmax[(my_qi << 4) + gid + 8u][wslot] = rm_hi;
            }
        }
        __syncthreads();

        // 4. Store V_cur to SMEM + Softmax + Rescale O + Warp-0 emit_next_tile(sb)
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[tid][0] = sc_reg.x; s_sc[tid][1] = sc_reg.y; }

        const bool do_q0 = (mode != MODE_SOLO1);
        const bool do_q1 = (mode != MODE_SOLO0) && has_q1;
        float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;

        if (do_q0) {
            const float4 wm0 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm0.x, wm0.y), fmaxf(wm0.z, wm0.w));
            float tmax_hi = fmaxf(fmaxf(wh0.x, wh0.y), fmaxf(wh0.z, wh0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm1 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm1.x, wm1.y), fmaxf(wm1.z, wm1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wh1.x, wh1.y), fmaxf(wh1.z, wh1.w)));
            }
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            if (mode != MODE_PAIRED || warp_id < 4u) {
                const float p00 = (v0 && val0_lo) ? w2a_fast_exp2f(s0[0] - mn0_lo) : 0.0f;
                const float p01 = (v1 && val0_lo) ? w2a_fast_exp2f(s0[1] - mn0_lo) : 0.0f;
                const float p02 = (v0 && val0_hi) ? w2a_fast_exp2f(s0[2] - mn0_hi) : 0.0f;
                const float p03 = (v1 && val0_hi) ? w2a_fast_exp2f(s0[3] - mn0_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { s_wsum[gid][warp_id] = rs_lo; s_wsum[gid + 8u][warp_id] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }

        if (do_q1) {
            const float4 wm0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm0.x, wm0.y), fmaxf(wm0.z, wm0.w));
            float tmax_hi = fmaxf(fmaxf(wh0.x, wh0.y), fmaxf(wh0.z, wh0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm1.x, wm1.y), fmaxf(wm1.z, wm1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wh1.x, wh1.y), fmaxf(wh1.z, wh1.w)));
            }
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            if (mode != MODE_PAIRED || warp_id >= 4u) {
                const float* sp = (mode == MODE_SHARED) ? s1 : s0;
                const float p00 = (v0 && val1_lo) ? w2a_fast_exp2f(sp[0] - mn1_lo) : 0.0f;
                const float p01 = (v1 && val1_lo) ? w2a_fast_exp2f(sp[1] - mn1_lo) : 0.0f;
                const float p02 = (v0 && val1_hi) ? w2a_fast_exp2f(sp[2] - mn1_hi) : 0.0f;
                const float p03 = (v1 && val1_hi) ? w2a_fast_exp2f(sp[3] - mn1_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) {
                    const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                    s_wsum[16u + gid     ][wslot] = rs_lo;
                    s_wsum[16u + gid + 8u][wslot] = rs_hi;
                }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }

        emit_next_tile(sb);
        __syncthreads();

        // 5. Overlap K_next prefetch behind P @ V!
        const bool has_next = (s_mode[next_sb] != MODE_DONE);
        if (has_next) prefetch_slot_kv(next_sb, false, r0a, r0b, r1a, r1b, sc_reg);

        // 6. Update l/m + P @ V
        if (do_q0) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l0_lo = l0_lo * al0_lo + ts_lo; m0_lo = mn0_lo;
            l0_hi = l0_hi * al0_hi + ts_hi; m0_hi = mn0_hi;
        }
        if (do_q1) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l1_lo = l1_lo * al1_lo + ts_lo; m1_lo = mn1_lo;
            l1_hi = l1_hi * al1_hi + ts_hi; m1_hi = mn1_hi;
        }

        const bool any_q0 = do_q0 && (val0_lo || val0_hi);
        const bool any_q1 = do_q1 && (val1_lo || val1_hi);
        if (any_q0 || any_q1) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                const bool use_q0 = any_q0 && ((mode == MODE_SHARED) || (mode == MODE_SOLO0) || (mode == MODE_PAIRED && kv_k < 2u));
                const bool use_q1 = any_q1 && ((mode == MODE_SHARED) || (mode == MODE_SOLO1) || (mode == MODE_PAIRED && kv_k >= 2u));
                if (!use_q0 && !use_q1) continue;

                const uint32_t kb    = kv_k << 4;
                const uint32_t v_row = kb + (lane & 15u);
                uint32_t vr0, vr1, vr2, vr3;
                w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

                const float vs0 = s_sc[kb + (tid4 << 1) + 0u][v_sc_grp];
                const float vs1 = s_sc[kb + (tid4 << 1) + 1u][v_sc_grp];
                const float vs8 = s_sc[kb + (tid4 << 1) + 8u][v_sc_grp];
                const float vs9 = s_sc[kb + (tid4 << 1) + 9u][v_sc_grp];
                float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
                const float v_out = vmax * (1.0f / 256.0f);
                const __half2 h_v01 = __floats2half2_rn(vs0 * v_inv, vs1 * v_inv);
                const __half2 h_v89 = __floats2half2_rn(vs8 * v_inv, vs9 * v_inv);

                const uint32_t p_col = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);
                uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
                uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
                if (use_q0) {
                    uint32_t hp0, hp1, hp2, hp3;
                    w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[p_row_ld][p_col]);
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    a0_0 = *reinterpret_cast<const uint32_t*>(&ah0); a0_1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    a0_2 = *reinterpret_cast<const uint32_t*>(&ah2); a0_3 = *reinterpret_cast<const uint32_t*>(&ah3);
                }
                if (use_q1) {
                    uint32_t hp0, hp1, hp2, hp3;
                    w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[16u + p_row_ld][p_col]);
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    a1_0 = *reinterpret_cast<const uint32_t*>(&ah0); a1_1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    a1_2 = *reinterpret_cast<const uint32_t*>(&ah2); a1_3 = *reinterpret_cast<const uint32_t*>(&ah3);
                }

                const uint32_t bp[4] = {
                    __byte_perm(vr0, vr1, 0x6420u),
                    __byte_perm(vr0, vr1, 0x7531u),
                    __byte_perm(vr2, vr3, 0x6420u),
                    __byte_perm(vr2, vr3, 0x7531u)
                };
#pragma unroll
                for (int od = 0; od < 4; ++od) {
                    uint32_t b0, b1;
                    w2a_e4m3x4_to_f16x2x2(bp[od], b0, b1);
                    if (use_q0) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0_0, a0_1, a0_2, a0_3, b0, b1);
                        o0[od][0] = fmaf(t0, v_out, o0[od][0]); o0[od][1] = fmaf(t1, v_out, o0[od][1]);
                        o0[od][2] = fmaf(t2, v_out, o0[od][2]); o0[od][3] = fmaf(t3, v_out, o0[od][3]);
                    }
                    if (use_q1) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a1_0, a1_1, a1_2, a1_3, b0, b1);
                        o1[od][0] = fmaf(t0, v_out, o1[od][0]); o1[od][1] = fmaf(t1, v_out, o1[od][1]);
                        o1[od][2] = fmaf(t2, v_out, o1[od][2]); o1[od][3] = fmaf(t3, v_out, o1[od][3]);
                    }
                }
            }
        }
        sb = next_sb;
        if (has_next) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

inline void launch_dsa_dense_mqa_fp8_g2_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    __nv_bfloat16* O_out,
    int pos_start,
    int T_dense,
    cudaStream_t stream = 0) {
    if (T_dense <= 0) return;
    const int grid = (T_dense + 1) / 2;
    dsa_dense_mqa_fp8_g2_hmma_kernel<<<grid, 256, 0, stream>>>(Q_in, kv_fp8, O_out, pos_start, T_dense);
}

inline void launch_dsa_sparse_mqa_union_g2_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0) {
    if (T_sparse <= 0) return;
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_union_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out, topk_stride, T_sparse, page_table);
}

} // namespace chonk::kernels
