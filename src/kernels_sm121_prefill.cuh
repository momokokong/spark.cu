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
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void sm121_cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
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

// QTILE = query tokens per CTA (16, 32, 64 or 128). Wave 4B: Q and W are hoisted directly
// into 16 thread registers (ZERO sQ/sW SMEM) + 2-stage cp.async double-buffered sK/sKs
// (18.5 KiB total SMEM -> 3 CTAs/SM on GB10, 100% overlapped K loads with FP8 TC MMA!)
// + float2 vectorized scores_out writes; bit-for-bit identical.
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
    int bm_stride = 0,
    int k_tile_group = 1) {

    const int s_group_base = blockIdx.x * (64 * k_tile_group);
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    // 2-stage cp.async double-buffered sK + sKs (18.5 KiB total -> 3 CTAs/SM on GB10!)
    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;

    // Register-resident Q[4x32] + w_tilde: loaded ONCE across all k_tile_group * 8 n0 steps!
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const uint8_t* qp0 = (gt0 < T) ? (q_fp8 + (static_cast<size_t>(gt0) * 4 + h) * 128) : nullptr;
    const uint8_t* qp1 = (gt1 < T) ? (q_fp8 + (static_cast<size_t>(gt1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        q_a0[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 4 * t))      : 0u;
        q_a1[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 4 * t))      : 0u;
        q_a2[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 16 + 4 * t)) : 0u;
        q_a3[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float w0 = (gt0 < T) ? __ldg(w_tilde + gt0 * 4 + h) : 0.0f;
    const float w1 = (gt1 < T) ? __ldg(w_tilde + gt1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    // Paged KV: resolve each logical key position to its physical pool slot before cp.async.
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    auto issue_k_tile = [&](int stage, int s0) {
        for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
            const int ls = idx >> 3;
            const int c  = (idx & 7) << 4;
            const int gs = s0 + ls;
            const int ps = (gs < max_s) ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_cg_16(&sK[stage][ls][c],
                                 k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c,
                                 ok ? 16 : 0);
        }
        if (tid < 64) {
            const int gs = s0 + tid;
            const int ps = (gs < max_s) ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (ok ? ps : 0), ok ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    constexpr float kScoreFloor = -3.402823466e+38f; // -FLT_MAX: identity for fmaxf on finite scores
    float bm0 = kScoreFloor, bm1 = kScoreFloor; // per-lane maxima for the block bounds
    const bool f2_ok = ((reinterpret_cast<uintptr_t>(scores_out) & 7u) == 0u) && ((score_stride & 1) == 0);

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        for (int n0 = 0; n0 < 64; n0 += 8) {
            if (s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 4 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, q_a0[ki], q_a1[ki], q_a2[ki], q_a3[ki], b0, b1, d0, d1, d2, d3);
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
                const bool in0 = (gs0 < score_stride);
                const bool in1 = (gs1 < score_stride);
                const float ks0 = sKs[cur_st][c0];
                const float ks1 = sKs[cur_st][c1];
                if (gt0 < T) {
                    const int lim0 = pos_start + gt0;
                    if (f2_ok && in1 && gs1 <= lim0) {
                        const float sv0 = v0 * ks0;
                        const float sv1 = v1 * ks1;
                        *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt0) * score_stride + gs0]) = make_float2(sv0, sv1);
                        bm0 = fmaxf(bm0, sv0);
                        bm0 = fmaxf(bm0, sv1);
                    } else {
                        if (in0 && gs0 <= lim0) {
                            const float sv = v0 * ks0;
                            scores_out[static_cast<size_t>(gt0) * score_stride + gs0] = sv;
                            bm0 = fmaxf(bm0, sv);
                        }
                        if (in1 && gs1 <= lim0) {
                            const float sv = v1 * ks1;
                            scores_out[static_cast<size_t>(gt0) * score_stride + gs1] = sv;
                            bm0 = fmaxf(bm0, sv);
                        }
                    }
                }
                if (gt1 < T) {
                    const int lim1 = pos_start + gt1;
                    if (f2_ok && in1 && gs1 <= lim1) {
                        const float sv0 = v2 * ks0;
                        const float sv1 = v3 * ks1;
                        *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt1) * score_stride + gs0]) = make_float2(sv0, sv1);
                        bm1 = fmaxf(bm1, sv0);
                        bm1 = fmaxf(bm1, sv1);
                    } else {
                        if (in0 && gs0 <= lim1) {
                            const float sv = v2 * ks0;
                            scores_out[static_cast<size_t>(gt1) * score_stride + gs0] = sv;
                            bm1 = fmaxf(bm1, sv);
                        }
                        if (in1 && gs1 <= lim1) {
                            const float sv = v3 * ks1;
                            scores_out[static_cast<size_t>(gt1) * score_stride + gs1] = sv;
                            bm1 = fmaxf(bm1, sv);
                        }
                    }
                }
            }
        }

        // Flush block_max whenever this is the last active tile in the group or crosses a 4096-key block boundary.
        if (block_max != nullptr) {
            const bool last_tile = (kg + 1 == n_kg);
            const bool crosses_4k = !last_tile && (((s0 + 64) >> 12) != (s0 >> 12));
            if (last_tile || crosses_4k) {
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
                if (h == 0 && t == 0) {
                    if (gt0 < T) atomic_maxf(&block_max[static_cast<size_t>(gt0) * bm_stride + (s0 >> 12)], bm0);
                    if (gt1 < T) atomic_maxf(&block_max[static_cast<size_t>(gt1) * bm_stride + (s0 >> 12)], bm1);
                }
                bm0 = kScoreFloor;
                bm1 = kScoreFloor;
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

// Wave 7A: 2x-Q-per-Warp (QTILE=128, 512t) 2x-n0-Unrolled FP8 TC Indexer Score Kernel!
//   - Each warp holds 2 Q-groups (8 tokens = 32 rows = 2x m16) in 32 registers:
//     * 2x fewer k_cache_fp8 loads per token + Q-in-blockIdx.x grid keeps K-group 100% L2-hot
//       across all Q-CTAs (4x less k_cache_fp8 DRAM traffic at 64K-262K!)
//     * 2x n0-unrolled inner loop issues 4 independent m16n8k32 FP8 MMAs per ki step (reusing
//       sK b0/b1 across 2 Q-groups and hiding 100% of MMA latency!)
//     * tile_all_causal fast path eliminates per-key causal branches on 99.5% of tiles!
//   - 100% bit-for-bit identical scores & block_max to dsa_indexer_score_tc_prefill_kernel<16/32/64>!
template <int QTILE = 128>
__global__ void __launch_bounds__(512, 1) dsa_indexer_score_tc_prefill_q2_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    float* __restrict__ scores_out,            // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    float* __restrict__ block_max = nullptr,
    int bm_stride = 0,
    int k_tile_group = 1) {

    static_assert(QTILE == 128, "dsa_indexer_score_tc_prefill_q2_kernel requires QTILE == 128");
    const int t0 = blockIdx.x * 128; // Q in blockIdx.x -> all Q-CTAs share L2-hot K-group!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 127);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int h    = g & 3;
    const int gtA0 = t0 + warp_id * 8 + (g >> 2);
    const int gtA1 = gtA0 + 2;
    const int gtB0 = gtA0 + 4;
    const int gtB1 = gtA0 + 6;

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + gtA0 * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + gtA1 * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + gtB0 * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + gtB1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls_load = tid >> 3;       // 0..63
    const int c_load  = (tid & 7) << 4; // 0..112
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs = s0 + ls_load;
        const int ps = (gs < max_s) ? phys_of(gs) : -1;
        const bool ok = (ps >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls_load][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c_load,
                             ok ? 16 : 0);
        if (tid < 64) {
            const int gss = s0 + tid;
            const int pss = (gss < max_s) ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    constexpr float kScoreFloor = -3.402823466e+38f;
    float bmA0 = kScoreFloor, bmA1 = kScoreFloor, bmB0 = kScoreFloor, bmB1 = kScoreFloor;
    const bool f2_ok = ((reinterpret_cast<uintptr_t>(scores_out) & 7u) == 0u) && ((score_stride & 1) == 0);
    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);

    auto emit_pair = [&](int gt, float v0, float v1, float ks0, float ks1,
                         int gs0, int gs1, bool tile_all_causal, float& bm) {
        if (gt >= T) return;
        if (tile_all_causal && f2_ok && gs1 < score_stride) {
            const float sv0 = v0 * ks0;
            const float sv1 = v1 * ks1;
            *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt) * score_stride + gs0]) = make_float2(sv0, sv1);
            bm = fmaxf(bm, fmaxf(sv0, sv1));
            return;
        }
        const int lim = pos_start + gt;
        const bool in0 = (gs0 < score_stride);
        const bool in1 = (gs1 < score_stride);
        if (f2_ok && in1 && gs1 <= lim) {
            const float sv0 = v0 * ks0;
            const float sv1 = v1 * ks1;
            *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt) * score_stride + gs0]) = make_float2(sv0, sv1);
            bm = fmaxf(bm, fmaxf(sv0, sv1));
        } else {
            if (in0 && gs0 <= lim) {
                const float sv = v0 * ks0;
                scores_out[static_cast<size_t>(gt) * score_stride + gs0] = sv;
                bm = fmaxf(bm, sv);
            }
            if (in1 && gs1 <= lim) {
                const float sv = v1 * ks1;
                scores_out[static_cast<size_t>(gt) * score_stride + gs1] = sv;
                bm = fmaxf(bm, sv);
            }
        }
    };

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (s0 + 63 <= pos_start + t0);

        for (int n0 = 0; n0 < 64; n0 += 16) {
            if (s0 + n0 > warp_max_pos) break;
            float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
            float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
            float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
            float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
            }

            // Half 0: keys n0..n0+7
            {
                float vA0 = wA0 * fmaxf(0.0f, dA0_0), vA1 = wA0 * fmaxf(0.0f, dA0_1);
                float vA2 = wA1 * fmaxf(0.0f, dA0_2), vA3 = wA1 * fmaxf(0.0f, dA0_3);
                float vB0 = wB0 * fmaxf(0.0f, dB0_0), vB1 = wB0 * fmaxf(0.0f, dB0_1);
                float vB2 = wB1 * fmaxf(0.0f, dB0_2), vB3 = wB1 * fmaxf(0.0f, dB0_3);
                vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
                vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
                vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
                vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
                if (h == 0) {
                    const int c0 = n0 + 2 * t;
                    const float ks0 = sKs[cur_st][c0];
                    const float ks1 = sKs[cur_st][c0 + 1];
                    emit_pair(gtA0, vA0, vA1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA0);
                    emit_pair(gtA1, vA2, vA3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA1);
                    emit_pair(gtB0, vB0, vB1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB0);
                    emit_pair(gtB1, vB2, vB3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB1);
                }
            }
            // Half 1: keys n0+8..n0+15
            {
                float vA0 = wA0 * fmaxf(0.0f, dA1_0), vA1 = wA0 * fmaxf(0.0f, dA1_1);
                float vA2 = wA1 * fmaxf(0.0f, dA1_2), vA3 = wA1 * fmaxf(0.0f, dA1_3);
                float vB0 = wB0 * fmaxf(0.0f, dB1_0), vB1 = wB0 * fmaxf(0.0f, dB1_1);
                float vB2 = wB1 * fmaxf(0.0f, dB1_2), vB3 = wB1 * fmaxf(0.0f, dB1_3);
                vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
                vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
                vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
                vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
                if (h == 0) {
                    const int c0 = n0 + 8 + 2 * t;
                    const float ks0 = sKs[cur_st][c0];
                    const float ks1 = sKs[cur_st][c0 + 1];
                    emit_pair(gtA0, vA0, vA1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA0);
                    emit_pair(gtA1, vA2, vA3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA1);
                    emit_pair(gtB0, vB0, vB1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB0);
                    emit_pair(gtB1, vB2, vB3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB1);
                }
            }
        }

        if (block_max != nullptr) {
            const bool last_tile = (kg + 1 == n_kg);
            const bool crosses_4k = !last_tile && (((s0 + 64) >> 12) != (s0 >> 12));
            if (last_tile || crosses_4k) {
                auto flush_bm = [&](int gt, float& bm) {
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
                    if (h == 0 && t == 0 && gt < T) {
                        atomic_maxf(&block_max[static_cast<size_t>(gt) * bm_stride + (s0 >> 12)], bm);
                    }
                    bm = kScoreFloor;
                };
                flush_bm(gtA0, bmA0);
                flush_bm(gtA1, bmA1);
                flush_bm(gtB0, bmB0);
                flush_bm(gtB1, bmB1);
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

inline void launch_dsa_indexer_score_tc_prefill(
    const uint8_t* q_fp8,
    const float* w_tilde,
    const uint8_t* k_cache_fp8,
    const float* k_cache_scale,
    float* scores_out,
    int pos_start,
    int score_stride,
    int T,
    const int32_t* page_table = nullptr,
    float* block_max = nullptr,
    int bm_stride = 0,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    if (T >= 64) {
        int kTileGrp = 4;
        if (cur_end > 65536 && T >= 128)      kTileGrp = 16;
        else if (cur_end > 9216 && T >= 192)  kTileGrp = 8;
        else if (cur_end > 16384)             kTileGrp = 8;
        // Q in blockIdx.x, K in blockIdx.y -> K-group stays 100% L2-hot across all Q-CTAs!
        dim3 sgrid((T + 127) / 128, (cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_prefill_q2_kernel<128><<<sgrid, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            scores_out, pos_start, score_stride, T,
            page_table, block_max, bm_stride, kTileGrp);
        return;
    }
    int kTileGrp = 4;
    if (cur_end > 16384) kTileGrp = 8;
    dim3 sgrid((cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (T + 63) / 64);
    dsa_indexer_score_tc_prefill_kernel<64><<<sgrid, 512, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        scores_out, pos_start, score_stride, T,
        page_table, block_max, bm_stride, kTileGrp);
}

// ============================================================================
// 4a-2. Certified Streaming Top-2048: phase kernels (pilot + compact).
//
//   The score row [T, N] is never written in the common path. Instead:
//     MODE 0 (PILOT):   score S uniformly-sampled keys (~N/160) per query and
//                       record them; a tiny radix pass derives a per-query
//                       threshold tau aiming at ~2x topk survivors.
//     MODE 1 (COMPACT): score every key but append only candidates with
//                       ordered-key >= tau to a bounded per-query arena,
//                       using 4-lane group-aggregated cand_cnt atomics!
//
//   Certification (in the select step): if the arena held every key >= tau and
//   holds >= topk entries, the exact top-k is a subset of the arena (everything
//   missed is below tau <= the stored k-th). Otherwise the row is recomputed in
//   ROW mode and routed through the proven row-based selector -- exact repair.
//   A 4-byte device `any_repair` flag lets repair launches exit in 1 instruction
//   whenever 0 rows fail certification.
// ============================================================================
struct IdxCandBuf4 {
    uint32_t k0, k1, k2, k3;
    uint32_t cpack; // 4 x 8-bit key offsets relative to tile-group base
    int cnt;

    __device__ __forceinline__ void clear() {
        k0 = k1 = k2 = k3 = 0u;
        cpack = 0u;
        cnt = 0;
    }

    __device__ __forceinline__ void push(uint32_t key, uint32_t off8) {
        if (cnt == 0)      k0 = key;
        else if (cnt == 1) k1 = key;
        else if (cnt == 2) k2 = key;
        else               k3 = key;
        cpack |= ((off8 & 0xFFu) << (cnt << 3));
        ++cnt;
    }
};

__device__ __forceinline__ void idx_cand_buf4_flush(
    IdxCandBuf4& buf,
    int ridx, int T,
    int kbase,
    uint32_t grp_mask, int grp_lane0, int t,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt) {

    const int c0 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 0);
    const int c1 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 1);
    const int c2 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 2);
    const int c3 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 3);
    const int tot = c0 + c1 + c2 + c3;
    if (tot > 0 && ridx < T) {
        const int off = (t == 0) ? 0 : ((t == 1) ? c0 : ((t == 2) ? (c0 + c1) : (c0 + c1 + c2)));
        unsigned int base = 0u;
        if (t == 0) base = atomicAdd(&cand_cnt[ridx], static_cast<unsigned int>(tot));
        base = __shfl_sync(grp_mask, base, grp_lane0);
        uint64_t* dst = cand + static_cast<size_t>(ridx) * cand_stride;
        const unsigned int cap = static_cast<unsigned int>(cand_stride);
        if (buf.cnt > 0) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 0);
            if (sl < cap) dst[sl] = tp_pack(buf.k0, static_cast<uint32_t>(kbase + ((buf.cpack >> 0) & 0xFFu)));
        }
        if (buf.cnt > 1) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 1);
            if (sl < cap) dst[sl] = tp_pack(buf.k1, static_cast<uint32_t>(kbase + ((buf.cpack >> 8) & 0xFFu)));
        }
        if (buf.cnt > 2) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 2);
            if (sl < cap) dst[sl] = tp_pack(buf.k2, static_cast<uint32_t>(kbase + ((buf.cpack >> 16) & 0xFFu)));
        }
        if (buf.cnt > 3) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 3);
            if (sl < cap) dst[sl] = tp_pack(buf.k3, static_cast<uint32_t>(kbase + ((buf.cpack >> 24) & 0xFFu)));
        }
    }
    buf.clear();
}

__global__ void dsa_indexer_stream_zero_kernel(
    unsigned int* __restrict__ cand_cnt,
    unsigned char* __restrict__ repair,
    unsigned int* __restrict__ any_repair,
    int T) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < T; i += stride) {
        cand_cnt[i] = 0u;
        repair[i] = 0u;
    }
    if (tid == 0 && any_repair != nullptr) {
        *any_repair = 0u;
    }
}

// Wave 4B: Register-resident Q/W (ZERO sQ/sW SMEM -> 18.5 KiB total SMEM, 3 CTAs/SM on GB10!)
// + 2-stage cp.async double-buffered sK/sKs + safe 4-tile (256-key) sub-group cpack flushing
// so k_tile_group = 8/16 never overflows 8-bit cpack offsets and keeps 4x-reduced cand_cnt atomics!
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
    float* __restrict__ scores_out, int score_stride,
    int k_tile_group = 1,
    const unsigned int* __restrict__ any_repair = nullptr) {

    if constexpr (MODE == 1) {
        if (row_mode != nullptr && any_repair != nullptr && *any_repair == 0u) return;
    }

    const int s_group_base = blockIdx.x * (64 * k_tile_group); // MODE 0: sample ordinals; MODE 1: key positions
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T) return;
    if (MODE == 0 && s_group_base >= pilot_stride) return;
    if (MODE == 1 && s_group_base > pos_start + last_t) return;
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

    // 2-stage cp.async double-buffered sK + sKs (18.5 KiB total vs 47.4 KiB -> 3 CTAs/SM on GB10!)
    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;
    const uint32_t grp_mask = (g == 0) ? 0x0000000Fu : 0x000F0000u;
    const int grp_lane0 = g << 2;

    // Register-resident Q[4x32] + w_tilde: loaded ONCE across all k_tile_group * 8 n0 steps!
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const uint8_t* qp0 = (gt0 < T) ? (q_fp8 + (static_cast<size_t>(gt0) * 4 + h) * 128) : nullptr;
    const uint8_t* qp1 = (gt1 < T) ? (q_fp8 + (static_cast<size_t>(gt1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        q_a0[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 4 * t))      : 0u;
        q_a1[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 4 * t))      : 0u;
        q_a2[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 16 + 4 * t)) : 0u;
        q_a3[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float w0 = (gt0 < T) ? __ldg(w_tilde + gt0 * 4 + h) : 0.0f;
    const float w1 = (gt1 < T) ? __ldg(w_tilde + gt1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = (MODE == 0)
        ? min(k_tile_group, (pilot_stride - s_group_base + 63) / 64)
        : min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    auto issue_k_tile = [&](int stage, int s0) {
        for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
            const int ls = idx >> 3;
            const int c  = (idx & 7) << 4;
            const int gs = (MODE == 0) ? ((s0 + ls) * sample_step) : (s0 + ls);
            const bool in_b = (MODE == 0) ? (((s0 + ls) < pilot_stride) && (gs < max_s)) : (gs < max_s);
            const int ps = in_b ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_cg_16(&sK[stage][ls][c],
                                 k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c,
                                 ok ? 16 : 0);
        }
        if (tid < 64) {
            const int gs = (MODE == 0) ? ((s0 + tid) * sample_step) : (s0 + tid);
            const bool in_b = (MODE == 0) ? (((s0 + tid) < pilot_stride) && (gs < max_s)) : (gs < max_s);
            const int ps = in_b ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (ok ? ps : 0), ok ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    uint32_t tau0 = 0xFFFFFFFFu, tau1 = 0xFFFFFFFFu;
    IdxCandBuf4 buf0, buf1;
    buf0.clear();
    buf1.clear();
    const bool compact_mode = (MODE == 1) && (row_mode == nullptr);
    if (compact_mode && h == 0) {
        if (gt0 < T) tau0 = tau_ord[gt0];
        if (gt1 < T) tau1 = tau_ord[gt1];
    }

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        auto key_at = [&](int ls) -> int {
            return (MODE == 0) ? ((s0 + ls) * sample_step) : (s0 + ls);
        };

        // 4-tile (256-key) sub-group base keeps 8-bit cpack offsets in [0..255] for ANY k_tile_group!
        const int sub_base = s_group_base + (kg & ~3) * 64;
        const int off_base = (kg & 3) * 64;

        for (int n0 = 0; n0 < 64; n0 += 8) {
            if (MODE == 1 && s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 4 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, q_a0[ki], q_a1[ki], q_a2[ki], q_a3[ki], b0, b1, d0, d1, d2, d3);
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
                const int k0_pos = key_at(c0);
                const int k1_pos = key_at(c1);
                const float ks0 = sKs[cur_st][c0];
                const float ks1 = sKs[cur_st][c1];
                if (MODE == 0) {
                    // Pilot scores: keep only causally valid samples (the rest = -inf sentinel).
                    const bool m0_ok = (s0 + c0) < pilot_stride;
                    const bool m1_ok = (s0 + c1) < pilot_stride;
                    if (gt0 < T) {
                        if (m0_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c0] =
                            (k0_pos <= pos_start + gt0) ? v0 * ks0 : -3.402823466e+38f;
                        if (m1_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c1] =
                            (k1_pos <= pos_start + gt0) ? v1 * ks1 : -3.402823466e+38f;
                    }
                    if (gt1 < T) {
                        if (m0_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c0] =
                            (k0_pos <= pos_start + gt1) ? v2 * ks0 : -3.402823466e+38f;
                        if (m1_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c1] =
                            (k1_pos <= pos_start + gt1) ? v3 * ks1 : -3.402823466e+38f;
                    }
                } else if (row_mode != nullptr) {
                    // Repair mode: materialize only flagged rows for the row-based selector.
                    auto emit_rep = [&](int ridx, float sv, int kk) {
                        if (ridx < T && kk <= pos_start + ridx && row_mode[ridx] && kk < score_stride)
                            scores_out[static_cast<size_t>(ridx) * score_stride + kk] = sv;
                    };
                    emit_rep(gt0, v0 * ks0, k0_pos);
                    emit_rep(gt0, v1 * ks1, k1_pos);
                    emit_rep(gt1, v2 * ks0, k0_pos);
                    emit_rep(gt1, v3 * ks1, k1_pos);
                } else {
                    // Compact mode: buffer survivors in registers and group-aggregate cand_cnt atomics!
                    if (gt0 < T) {
                        if (k0_pos <= pos_start + gt0) {
                            const uint32_t key = float_to_ordered_u32(v0 * ks0);
                            if (key >= tau0) buf0.push(key, static_cast<uint32_t>(off_base + c0));
                        }
                        if (k1_pos <= pos_start + gt0) {
                            const uint32_t key = float_to_ordered_u32(v1 * ks1);
                            if (key >= tau0) buf0.push(key, static_cast<uint32_t>(off_base + c1));
                        }
                    }
                    if (__any_sync(grp_mask, buf0.cnt >= 3)) {
                        idx_cand_buf4_flush(buf0, gt0, T, sub_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                    }
                    if (gt1 < T) {
                        if (k0_pos <= pos_start + gt1) {
                            const uint32_t key = float_to_ordered_u32(v2 * ks0);
                            if (key >= tau1) buf1.push(key, static_cast<uint32_t>(off_base + c0));
                        }
                        if (k1_pos <= pos_start + gt1) {
                            const uint32_t key = float_to_ordered_u32(v3 * ks1);
                            if (key >= tau1) buf1.push(key, static_cast<uint32_t>(off_base + c1));
                        }
                    }
                    if (__any_sync(grp_mask, buf1.cnt >= 3)) {
                        idx_cand_buf4_flush(buf1, gt1, T, sub_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                    }
                }
            }
        }

        if (compact_mode && h == 0 && (((kg & 3) == 3) || (kg + 1 == n_kg))) {
            idx_cand_buf4_flush(buf0, gt0, T, sub_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
            idx_cand_buf4_flush(buf1, gt1, T, sub_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

// ============================================================================
// Certified Streaming Top-2048 pipeline (no score-row materialization):
//   - Fast direct path for cur_end <= 16384 (force_mode == 0 && scores_out != nullptr):
//     256 x 16384 x 4 B = 16 MiB fits inside GB10's 24 MiB L2 cache! Runs 3-CTA/SM
//     2-stage cp.async score kernel + 2-CTA/SM single-read select_topk_fast (2 launches
//     instead of 9, zero pilot/compact/atomic contention, 100% bit-exact!).
//   - Long-row streaming path (cur_end > 16384 or fault-injection force_mode != 0):
//     fused zero -> pilot -> tau -> 3-CTA/SM 2-stage cp.async (kTileGrp=8/16) compact
//     scoring -> certified compact select -> 1-instruction skipped exact repair.
//   force_mode: 0 = normal, 1 = FLT_MAX tau (underflow), 2 = zero tau (overflow).
// ============================================================================
// Wave 7A: Wide 16-bit offset candidate buffer (offsets 0..65535 -> ZERO mid-CTA forced flushes!)
// + 1-instruction sound FP32 pre-filter (ordered_u32_to_float_safe) skipping float_to_ordered_u32
// on ~98.5% of keys at 64K-262K!
__device__ __forceinline__ float idx_ordered_u32_to_float_filter(uint32_t ord) {
    if (ord >= 0xFF800000u) return  3.402823466e+38f;
    if (ord <= 0x007FFFFFu) return -3.402823466e+38f;
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return __uint_as_float(u);
}

struct IdxCandBuf4W {
    uint32_t k0, k1, k2, k3;
    uint32_t off01, off23; // 4 x 16-bit offsets relative to s_group_base (0..65535)
    int cnt;

    __device__ __forceinline__ void clear() {
        k0 = k1 = k2 = k3 = 0u;
        off01 = off23 = 0u;
        cnt = 0;
    }

    __device__ __forceinline__ void push(uint32_t key, uint32_t off16) {
        if (cnt == 0)      { k0 = key; off01  = (off16 & 0xFFFFu); }
        else if (cnt == 1) { k1 = key; off01 |= ((off16 & 0xFFFFu) << 16); }
        else if (cnt == 2) { k2 = key; off23  = (off16 & 0xFFFFu); }
        else               { k3 = key; off23 |= ((off16 & 0xFFFFu) << 16); }
        ++cnt;
    }
};

__device__ __forceinline__ void idx_cand_buf4w_flush(
    IdxCandBuf4W& buf,
    int ridx, int T,
    int kbase,
    uint32_t grp_mask, int grp_lane0, int t,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt) {

    const int c0 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 0);
    const int c1 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 1);
    const int c2 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 2);
    const int c3 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 3);
    const int tot = c0 + c1 + c2 + c3;
    if (tot > 0 && ridx < T) {
        const int off = (t == 0) ? 0 : ((t == 1) ? c0 : ((t == 2) ? (c0 + c1) : (c0 + c1 + c2)));
        unsigned int base = 0u;
        if (t == 0) base = atomicAdd(&cand_cnt[ridx], static_cast<unsigned int>(tot));
        base = __shfl_sync(grp_mask, base, grp_lane0);
        uint64_t* dst = cand + static_cast<size_t>(ridx) * cand_stride;
        const unsigned int cap = static_cast<unsigned int>(cand_stride);
        if (buf.cnt > 0) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 0);
            if (sl < cap) dst[sl] = tp_pack(buf.k0, static_cast<uint32_t>(kbase + (buf.off01 & 0xFFFFu)));
        }
        if (buf.cnt > 1) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 1);
            if (sl < cap) dst[sl] = tp_pack(buf.k1, static_cast<uint32_t>(kbase + (buf.off01 >> 16)));
        }
        if (buf.cnt > 2) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 2);
            if (sl < cap) dst[sl] = tp_pack(buf.k2, static_cast<uint32_t>(kbase + (buf.off23 & 0xFFFFu)));
        }
        if (buf.cnt > 3) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 3);
            if (sl < cap) dst[sl] = tp_pack(buf.k3, static_cast<uint32_t>(kbase + (buf.off23 >> 16)));
        }
    }
    buf.clear();
}

// Wave 7A: 2x-Q-per-Warp (QTILE=128, 512t) Certified Streaming Phase Kernel (PILOT + COMPACT/REPAIR)!
//   - Q in blockIdx.x, K in blockIdx.y -> 4x less k_cache_fp8 DRAM traffic at 64K-262K!
//   - 2x n0-unrolled 4-MMA ILP (2x less sK SMEM traffic, 0 MMA stall)!
//   - 1-instruction FP32 pre-filter + tile_all_causal fast path + 16-bit IdxCandBuf4W (up to 4x fewer atomics)!
//   - 100% bit-for-bit identical scores, survivors, and certification to dsa_indexer_score_tc_phase_kernel<64>!
template <int QTILE, int MODE>
__global__ void __launch_bounds__(512, 1) dsa_indexer_score_tc_phase_q2_kernel(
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
    float* __restrict__ scores_out, int score_stride,
    int k_tile_group = 1,
    const unsigned int* __restrict__ any_repair = nullptr) {

    static_assert(QTILE == 128, "dsa_indexer_score_tc_phase_q2_kernel requires QTILE == 128");
    if constexpr (MODE == 1) {
        if (row_mode != nullptr && any_repair != nullptr && *any_repair == 0u) return;
    }

    const int t0 = blockIdx.x * 128; // Q in blockIdx.x for L2 K-reuse across Q-CTAs!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 127);
    if (t0 >= T) return;
    if (MODE == 0 && s_group_base >= pilot_stride) return;
    if (MODE == 1 && s_group_base > pos_start + last_t) return;
    if constexpr (MODE == 1) {
        if (row_mode != nullptr) {
            bool any = false;
            for (int lt = 0; lt < 128 && !any; ++lt) {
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

    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int h    = g & 3;
    const int gtA0 = t0 + warp_id * 8 + (g >> 2);
    const int gtA1 = gtA0 + 2;
    const int gtB0 = gtA0 + 4;
    const int gtB1 = gtA0 + 6;
    const uint32_t grp_mask = (g == 0) ? 0x0000000Fu : 0x000F0000u;
    const int grp_lane0 = g << 2;

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + gtA0 * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + gtA1 * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + gtB0 * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + gtB1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = (MODE == 0)
        ? min(k_tile_group, (pilot_stride - s_group_base + 63) / 64)
        : min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls_load = tid >> 3;
    const int c_load  = (tid & 7) << 4;
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs = (MODE == 0) ? ((s0 + ls_load) * sample_step) : (s0 + ls_load);
        const bool in_b = (MODE == 0) ? (((s0 + ls_load) < pilot_stride) && (gs < max_s)) : (gs < max_s);
        const int ps = in_b ? phys_of(gs) : -1;
        const bool ok = (ps >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls_load][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c_load,
                             ok ? 16 : 0);
        if (tid < 64) {
            const int gss = (MODE == 0) ? ((s0 + tid) * sample_step) : (s0 + tid);
            const bool in_bs = (MODE == 0) ? (((s0 + tid) < pilot_stride) && (gss < max_s)) : (gss < max_s);
            const int pss = in_bs ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    uint32_t tauA0 = 0xFFFFFFFFu, tauA1 = 0xFFFFFFFFu, tauB0 = 0xFFFFFFFFu, tauB1 = 0xFFFFFFFFu;
    float    tfA0  = 3.402823466e+38f, tfA1 = 3.402823466e+38f, tfB0 = 3.402823466e+38f, tfB1 = 3.402823466e+38f;
    IdxCandBuf4W bufA0, bufA1, bufB0, bufB1;
    bufA0.clear(); bufA1.clear(); bufB0.clear(); bufB1.clear();
    const bool compact_mode = (MODE == 1) && (row_mode == nullptr);
    if (compact_mode && h == 0) {
        if (gtA0 < T) { tauA0 = tau_ord[gtA0]; tfA0 = idx_ordered_u32_to_float_filter(tauA0); }
        if (gtA1 < T) { tauA1 = tau_ord[gtA1]; tfA1 = idx_ordered_u32_to_float_filter(tauA1); }
        if (gtB0 < T) { tauB0 = tau_ord[gtB0]; tfB0 = idx_ordered_u32_to_float_filter(tauB0); }
        if (gtB1 < T) { tauB1 = tau_ord[gtB1]; tfB1 = idx_ordered_u32_to_float_filter(tauB1); }
    }

    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);
    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (MODE == 1) && (s0 + 63 <= pos_start + t0);
        const uint32_t kg_off = static_cast<uint32_t>(kg * 64);

        auto handle_half = [&](int n_base,
                               float dA0, float dA1, float dA2, float dA3,
                               float dB0, float dB1, float dB2, float dB3) {
            float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
            float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
            float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
            float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
            vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
            vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
            vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
            vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
            vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
            vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
            vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
            vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);

            if (h != 0) return;
            const int c0 = n_base + 2 * t;
            const int c1 = c0 + 1;
            const float ks0 = sKs[cur_st][c0];
            const float ks1 = sKs[cur_st][c1];

            if constexpr (MODE == 0) {
                const int k0_pos = (s0 + c0) * sample_step;
                const int k1_pos = (s0 + c1) * sample_step;
                const bool m0_ok = (s0 + c0) < pilot_stride;
                const bool m1_ok = (s0 + c1) < pilot_stride;
                auto emit_pilot = [&](int gt, float vv0, float vv1) {
                    if (gt >= T) return;
                    const int lim = pos_start + gt;
                    if (m0_ok) pilot_out[static_cast<size_t>(gt) * pilot_stride + s0 + c0] =
                        (k0_pos <= lim) ? vv0 * ks0 : -3.402823466e+38f;
                    if (m1_ok) pilot_out[static_cast<size_t>(gt) * pilot_stride + s0 + c1] =
                        (k1_pos <= lim) ? vv1 * ks1 : -3.402823466e+38f;
                };
                emit_pilot(gtA0, vA0, vA1);
                emit_pilot(gtA1, vA2, vA3);
                emit_pilot(gtB0, vB0, vB1);
                emit_pilot(gtB1, vB2, vB3);
            } else if (row_mode != nullptr) {
                const int k0_pos = s0 + c0;
                const int k1_pos = s0 + c1;
                auto emit_rep_pair = [&](int gt, float vv0, float vv1) {
                    if (gt >= T || !row_mode[gt]) return;
                    const int lim = pos_start + gt;
                    if (k0_pos <= lim && k0_pos < score_stride)
                        scores_out[static_cast<size_t>(gt) * score_stride + k0_pos] = vv0 * ks0;
                    if (k1_pos <= lim && k1_pos < score_stride)
                        scores_out[static_cast<size_t>(gt) * score_stride + k1_pos] = vv1 * ks1;
                };
                emit_rep_pair(gtA0, vA0, vA1);
                emit_rep_pair(gtA1, vA2, vA3);
                emit_rep_pair(gtB0, vB0, vB1);
                emit_rep_pair(gtB1, vB2, vB3);
            } else {
                const int k0_pos = s0 + c0;
                const int k1_pos = s0 + c1;
                const uint32_t o0 = kg_off + static_cast<uint32_t>(c0);
                const uint32_t o1 = kg_off + static_cast<uint32_t>(c1);
                auto proc_compact = [&](int gt, float vv0, float vv1, uint32_t tau, float tf, IdxCandBuf4W& buf) {
                    if (gt < T) {
                        if (tile_all_causal) {
                            const float sv0 = vv0 * ks0;
                            if (sv0 >= tf) {
                                const uint32_t key = float_to_ordered_u32(sv0);
                                if (key >= tau) buf.push(key, o0);
                            }
                            const float sv1 = vv1 * ks1;
                            if (sv1 >= tf) {
                                const uint32_t key = float_to_ordered_u32(sv1);
                                if (key >= tau) buf.push(key, o1);
                            }
                        } else {
                            const int lim = pos_start + gt;
                            if (k0_pos <= lim) {
                                const float sv0 = vv0 * ks0;
                                if (sv0 >= tf) {
                                    const uint32_t key = float_to_ordered_u32(sv0);
                                    if (key >= tau) buf.push(key, o0);
                                }
                            }
                            if (k1_pos <= lim) {
                                const float sv1 = vv1 * ks1;
                                if (sv1 >= tf) {
                                    const uint32_t key = float_to_ordered_u32(sv1);
                                    if (key >= tau) buf.push(key, o1);
                                }
                            }
                        }
                    }
                    if (__any_sync(grp_mask, buf.cnt >= 3)) {
                        idx_cand_buf4w_flush(buf, gt, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                    }
                };
                proc_compact(gtA0, vA0, vA1, tauA0, tfA0, bufA0);
                proc_compact(gtA1, vA2, vA3, tauA1, tfA1, bufA1);
                proc_compact(gtB0, vB0, vB1, tauB0, tfB0, bufB0);
                proc_compact(gtB1, vB2, vB3, tauB1, tfB1, bufB1);
            }
        };

        for (int n0 = 0; n0 < 64; n0 += 16) {
            if (MODE == 1 && s0 + n0 > warp_max_pos) break;
            float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
            float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
            float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
            float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
            }
            handle_half(n0,     dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3);
            handle_half(n0 + 8, dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3);
        }

        if (kg + 1 < n_kg) __syncthreads();
    }

    // Single final flush at the end of the entire k_tile_group (no mid-CTA forced 4-tile flushes!).
    if (compact_mode && h == 0) {
        idx_cand_buf4w_flush(bufA0, gtA0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufA1, gtA1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufB0, gtB0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufB1, gtB1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
    }
}

struct IdxStreamSelBufs {
    float* pilot;               // [rows, pilot_stride]
    int pilot_stride;
    uint32_t* tau_ord;          // [rows]
    unsigned char* repair;      // [rows]
    uint64_t* cand;             // [rows, cand_stride]
    int cand_stride;
    unsigned int* cand_cnt;     // [rows]
    unsigned int* any_repair = nullptr; // optional 4-byte GPU flag (reuses tau_ord[0] if nullptr)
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

    if (T <= 0) return;
    const int cur_end = pos_start + T;

    // Fast direct path for cur_end <= 16384 (16 MiB score slab stays L2-resident on GB10;
    // eliminates 7 kernel/memset launches + pilot + atomic cand scatter; 100% bit-exact!).
    if (force_mode == 0 && cur_end <= 16384 && scores_out != nullptr && score_stride >= cur_end) {
        if (cur_end <= topk) {
            launch_dsa_indexer_select_topk(
                scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, stream);
            return;
        }
        launch_dsa_indexer_score_tc_prefill(
            q_fp8, w_tilde, k_cache, k_scale,
            scores_out, pos_start, score_stride, T,
            pt_gpu, nullptr, 0, stream);
        launch_dsa_indexer_select_topk(
            scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, stream);
        return;
    }

    int S = ((cur_end / 160) + 63) & ~63;
    if (S < 256) S = 256;
    if (S > b.pilot_stride) S = b.pilot_stride;
    const int step = (cur_end + S - 1) / S; // >= 1; sample m -> key m*step

    // Single fused 1-CTA zeroing kernel replaces 2-3 separate cudaMemsetAsync calls!
    dsa_indexer_stream_zero_kernel<<<1, 256, 0, stream>>>(b.cand_cnt, b.repair, b.any_repair, T);

    const bool use_q2 = (T >= 64);
    if (use_q2) {
        dim3 g_samp((T + 127) / 128, (S + 63) / 64);
        dsa_indexer_score_tc_phase_q2_kernel<128, 0><<<g_samp, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 1);
    } else {
        dim3 g_samp((S + 63) / 64, (T + 63) / 64);
        dsa_indexer_score_tc_phase_kernel<64, 0><<<g_samp, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 1);
    }

    dsa_indexer_pilot_thresh_kernel<<<T, 256, 0, stream>>>(
        b.pilot, b.pilot_stride, S, step, pos_start, topk, b.cand_stride, force_mode, b.tau_ord);

    int kTileGrp = 4;
    if (use_q2) {
        if (cur_end > 65536 && T >= 128)      kTileGrp = 32;
        else if (cur_end > 16384 && T >= 128) kTileGrp = 16;
        else if (cur_end > 16384)             kTileGrp = 8;
        dim3 g_keys((T + 127) / 128, (cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_phase_q2_kernel<128, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, nullptr);
    } else {
        if (cur_end > 65536)      kTileGrp = 16;
        else if (cur_end > 16384) kTileGrp = 8;
        dim3 g_keys((cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (T + 63) / 64);
        dsa_indexer_score_tc_phase_kernel<64, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, nullptr);
    }

    // 4-byte GPU flag so repair kernels exit in 1 instruction when 0 rows need repair.
    // b.tau_ord is dead after the compact pass above, so tau_ord[0] is safe & stream-isolated if b.any_repair == nullptr.
    unsigned int* any_repair_flag = (b.any_repair != nullptr)
        ? b.any_repair
        : reinterpret_cast<unsigned int*>(b.tau_ord);
    if (b.any_repair == nullptr) {
        cudaMemsetAsync(any_repair_flag, 0, sizeof(unsigned int), stream);
    }

    // 4-CTA/SM L2-streaming compact selector certifies against min(template_cap, cand_stride).
    if (b.cand_stride <= 4096)
        dsa_indexer_select_compact_kernel<4096><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair, any_repair_flag);
    else
        dsa_indexer_select_compact_kernel<8192><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair, any_repair_flag);

    // Exact repair: exits in 1 instruction when *any_repair_flag == 0; otherwise recomputes
    // flagged rows into scores_out and runs the proven single-read row selector on those rows only.
    if (use_q2) {
        dim3 g_keys((T + 127) / 128, (cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_phase_q2_kernel<128, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, b.repair, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, any_repair_flag);
    } else {
        dim3 g_keys((cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (T + 63) / 64);
        dsa_indexer_score_tc_phase_kernel<64, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, b.repair, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, any_repair_flag);
    }

    dsa_indexer_select_topk_fast_kernel<<<T, 256, 0, stream>>>(
        scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, b.repair, any_repair_flag);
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
// 5. Wave 3A / v10.4 Fidelity-Exact FP16 HMMA (`m16n8k16.f32.f16.f16.f32`) DSA Prefill (G=2 & G=4!)
//    - 100% Bit-Exact FP16 HMMA math (identical to v10.3 long_32k = 0.65939 <= 0.6606!):
//      * Q stays lossless FP16 (BF16 * 0.0625f -> FP16 has 10-bit mantissa >= BF16's 7-bit;
//        ZERO E4M3 logit quantization error on RoPE/sink channel outliers!).
//      * K & V unpack via hardware `cvt.rn.f16x2.e4m3x2` (exact superset, 0 rounding error!),
//        reused across 2 queries/warp and 4 queries/CTA in G=4!
//      * P @ V keeps exact FP16 `p_ij * sc_j * (256 / vmax)` (down to 2^-24, ZERO E4M3
//        subnormal underflow or 3-bit mantissa loss on 32K long-context softmax tails!).
//    - Keeps ALL Wave 2C lossless speedups:
//      * L2 pinning: evict_last on kv_fp8 payloads/scales; evict_first on Q_in & topk_indices;
//        streaming st.global.cs on O_out!
//      * Strided Q_in (`q_row_stride = 4096` contiguous or `4608` direct from d_dsa_qkv_!)
//      * Contiguous `s_sc[2][64]` float2 scale loads (zero bank conflicts!).
//      * G=4 Dense (60.5 KiB dynamic SMEM, 4x KV reuse) & G=4 Sparse (71.6 KiB dynamic SMEM,
//        4x KV reuse + Flat 1024-key Batch Compactor, ~100 fewer barriers/CTA!).
//    - 5a:   dsa_dense_mqa_fp8_g2_hmma_kernel (Dense Causal G=2, 256t, 2 CTAs/SM, 38.5 KiB)
//    - 5a-2: dsa_dense_mqa_fp8_g4_qmma_kernel (Dense Causal G=4, 512t, 4x KV reuse, 60.5 KiB)
//    - 5b:   dsa_sparse_mqa_union_g2_hmma_kernel (G=2 Union Sparse, >16384 fallback, 2 CTAs/SM)
//    - 5c:   dsa_sparse_mqa_union_g4_hmma_kernel (G=4 Exact SMEM-Nibble-Bitmask + Flat Batch
//            Compactor + Exact FP16 HMMA Sparse, 512t, N <= 16384, 71.6 KiB)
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

__device__ __forceinline__ uint4 w2a_ld_l2_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 w2a_ld_l2_noalloc_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ float2 w2a_ld_l2_f2(const float2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t u0, u1;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;\n"
        : "=r"(u0), "=r"(u1)
        : "l"(ptr), "l"(pol));
    return make_float2(__uint_as_float(u0), __uint_as_float(u1));
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t w2a_ld_l2_noalloc_s32(const int32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t u;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;\n"
        : "=r"(u)
        : "l"(ptr), "l"(pol));
    return static_cast<int32_t>(u);
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void w2a_st_cs_u32(void* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<uint32_t*>(ptr) = val;
#endif
}

// Helper: load Q[2, 16, 256] BF16 -> exact K-permuted FP16 * 0.0625f in s_q[2][16][32] (16 KiB)
// Keeps L2 evict-first streaming load and strided Q_in (4096 or 4608).
__device__ __forceinline__ void w2a_load_q_g2_f16(
    const __nv_bfloat16* __restrict__ Q_in,
    uint4 (*s_q)[16][32],
    uint32_t row0,
    bool has_q0,
    bool has_q1,
    uint32_t tid256,
    uint64_t l2_ef,
    int q_row_stride = 4096) {

    constexpr float ATTN_SCALE = 0.0625f;
    const uint32_t qr = tid256 >> 4;  // 0..15 (Q head)
    const uint32_t ck = tid256 & 15u; // 0..15 (16-element chunk)
#pragma unroll
    for (uint32_t qi = 0u; qi < 2u; ++qi) {
        const bool active = (qi == 0u) ? has_q0 : has_q1;
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 h1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4* qp = reinterpret_cast<const uint4*>(
                Q_in + static_cast<size_t>(row0 + qi) * static_cast<size_t>(q_row_stride)
                     + static_cast<size_t>(qr) * 256ull);
            const uint4 q0 = w2a_ld_l2_noalloc_u4(qp + (ck << 1) + 0u, l2_ef);
            const uint4 q1 = w2a_ld_l2_noalloc_u4(qp + (ck << 1) + 1u, l2_ef);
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

// Helper: Exact FP16 HMMA.16816 Q @ K^T for 1 or 2 queries (16 heads x 8 keys per warp, returns scores * LOG2E!)
__device__ __forceinline__ void w2a_qk_f16_pair(
    const uint4 (*s_q_a)[32],
    const uint4 (*s_q_b)[32],
    const uint4 (&s_kv_fp8)[64][16],
    const float (&s_sc)[2][64],
    bool do_qa,
    bool do_qb,
    uint32_t w8,
    uint32_t lane,
    uint32_t tid4,
    float (&sa)[4],
    float (&sb)[4]) {

    constexpr float LOG2E   = 1.4426950408889634074f;
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = w8 * 8u + (lane & 7u);
    const uint32_t k0_idx   = w8 * 8u + (tid4 << 1);
    sa[0] = sa[1] = sa[2] = sa[3] = 0.0f;
    sb[0] = sb[1] = sb[2] = sb[3] = 0.0f;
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
                uint32_t b0, b1;
                w2a_e4m3x4_to_f16x2x2(rks[q], b0, b1);
                if (do_qa && do_qb) {
                    uint32_t aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3;
                    w2a_ldmatrix_x4(aa0, aa1, aa2, aa3, &s_q_a[q_row_ld][qc[q]]);
                    w2a_ldmatrix_x4(ab0, ab1, ab2, ab3, &s_q_b[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1);
                    w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, ab0, ab1, ab2, ab3, b0, b1);
                } else if (do_qa) {
                    uint32_t a0, a1, a2, a3;
                    w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q_a[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                } else if (do_qb) {
                    uint32_t a0, a1, a2, a3;
                    w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q_b[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        const float2 ksc = *reinterpret_cast<const float2*>(&s_sc[half][k0_idx]);
        if (do_qa) {
            sa[0] = fmaf(t0, ksc.x, sa[0]); sa[1] = fmaf(t1, ksc.y, sa[1]);
            sa[2] = fmaf(t2, ksc.x, sa[2]); sa[3] = fmaf(t3, ksc.y, sa[3]);
        }
        if (do_qb) {
            sb[0] = fmaf(u0, ksc.x, sb[0]); sb[1] = fmaf(u1, ksc.y, sb[1]);
            sb[2] = fmaf(u2, ksc.x, sb[2]); sb[3] = fmaf(u3, ksc.y, sb[3]);
        }
    }
    if (do_qa) { sa[0] *= LOG2E; sa[1] *= LOG2E; sa[2] *= LOG2E; sa[3] *= LOG2E; }
    if (do_qb) { sb[0] *= LOG2E; sb[1] *= LOG2E; sb[2] *= LOG2E; sb[3] *= LOG2E; }
}

// Helper: Exact FP16 HMMA.16816 P @ V for one K=16 chunk (kb = kv_k * 16, lossless FP16 P*scale & exact E4M3->F16 V!)
__device__ __forceinline__ void w2a_pv_k16_f16_step(
    const uint4 (&s_kv_fp8)[64][16],
    const float (&s_sc)[2][64],
    const uint32_t* s_p_q0,
    const uint32_t* s_p_q1,
    uint32_t kv_k,
    bool use_q0,
    bool use_q1,
    uint32_t w8,
    uint32_t lane,
    uint32_t tid4,
    float (&o0)[4][4],
    float (&o1)[4][4]) {

    const uint32_t kb       = kv_k << 4; // 0, 16, 32, 48
    const uint32_t v_col_ld = (w8 << 1) + (lane >> 4);
    const uint32_t v_row    = kb + (lane & 15u);
    const uint32_t v_sc_grp = w8 >> 2;

    uint32_t vr0, vr1, vr2, vr3;
    w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

    const uint32_t ks0  = kb + (tid4 << 1);
    const float2 sc_01  = *reinterpret_cast<const float2*>(&s_sc[v_sc_grp][ks0 + 0u]);
    const float2 sc_89  = *reinterpret_cast<const float2*>(&s_sc[v_sc_grp][ks0 + 8u]);
    float vmax = fmaxf(fmaxf(fabsf(sc_01.x), fabsf(sc_01.y)), fmaxf(fabsf(sc_89.x), fabsf(sc_89.y)));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
    const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
    const float v_out = vmax * (1.0f / 256.0f);
    const __half2 h_v01 = __floats2half2_rn(sc_01.x * v_inv, sc_01.y * v_inv);
    const __half2 h_v89 = __floats2half2_rn(sc_89.x * v_inv, sc_89.y * v_inv);

    const uint32_t p_row_ld = lane & 15u;
    const uint32_t p_col    = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);

    uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    if (use_q0) {
        uint32_t hp0, hp1, hp2, hp3;
        w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, s_p_q0 + p_row_ld * 32u + p_col);
        const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
        const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
        const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
        const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
        a0_0 = *reinterpret_cast<const uint32_t*>(&ah0); a0_1 = *reinterpret_cast<const uint32_t*>(&ah1);
        a0_2 = *reinterpret_cast<const uint32_t*>(&ah2); a0_3 = *reinterpret_cast<const uint32_t*>(&ah3);
    }
    if (use_q1) {
        uint32_t hp0, hp1, hp2, hp3;
        w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, s_p_q1 + p_row_ld * 32u + p_col);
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

// Helper: write O[2, 16, 256] BF16 with streaming st.global.cs stores (avoids L2 KV eviction!)
__device__ __forceinline__ void w2a_store_o_g2_bf16(
    __nv_bfloat16* __restrict__ O_out,
    uint32_t row0,
    bool has_q0,
    bool has_q1,
    const float (&o0)[4][4],
    const float (&o1)[4][4],
    float l0_lo, float l0_hi,
    float l1_lo, float l1_hi,
    uint32_t warp_id8, uint32_t gid, uint32_t tid4) {

    const uint32_t c_base = warp_id8 * 32u + (tid4 << 2);
    auto store_row_pair = [&](uint32_t q_row, const float (&oa)[4][4], float l_lo, float l_hi) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(q_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(q_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
        st_b2(dst_lo + c_base +  0u, oa[0][0] * inv_lo, oa[1][0] * inv_lo);
        st_b2(dst_lo + c_base +  2u, oa[0][1] * inv_lo, oa[1][1] * inv_lo);
        st_b2(dst_lo + c_base + 16u, oa[2][0] * inv_lo, oa[3][0] * inv_lo);
        st_b2(dst_lo + c_base + 18u, oa[2][1] * inv_lo, oa[3][1] * inv_lo);

        st_b2(dst_hi + c_base +  0u, oa[0][2] * inv_hi, oa[1][2] * inv_hi);
        st_b2(dst_hi + c_base +  2u, oa[0][3] * inv_hi, oa[1][3] * inv_hi);
        st_b2(dst_hi + c_base + 16u, oa[2][2] * inv_hi, oa[3][2] * inv_hi);
        st_b2(dst_hi + c_base + 18u, oa[2][3] * inv_hi, oa[3][3] * inv_hi);
    };
    if (has_q0) store_row_pair(row0, o0, l0_lo, l0_hi);
    if (has_q1) store_row_pair(row0 + 1u, o1, l1_lo, l1_hi);
}

// 5a. Dense Causal FP8-in-SMEM G=2 Exact FP16 HMMA.16816 MQA Prefill (256t, 2 CTAs/SM, 38.5 KiB SMEM!)
__global__ void __launch_bounds__(256, 2) dsa_dense_mqa_fp8_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,  // [T_dense, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,  // [max_seq]
    __nv_bfloat16* __restrict__ O_out,       // [T_dense, 16, 256]
    int pos_start,
    int T_dense,
    int q_row_stride = 4096) {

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

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    __shared__ alignas(16) uint4    s_q[2][16][32];     // 16,384 B (exact FP16!)
    __shared__ alignas(16) uint4    s_kv_fp8[64][16];   // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];        //  4,096 B
    __shared__ alignas(16) float    s_sc[2][64];        //    512 B (contiguous in k!)
    __shared__ alignas(16) float    s_wmax[32][8];      //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];      //  1,024 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, true, has_q1, tid, l2_ef, q_row_stride);
    __syncthreads();

    const uint32_t lim0   = static_cast<uint32_t>(pos_start) + row0 + 1u;
    const uint32_t lim1   = has_q1 ? (static_cast<uint32_t>(pos_start) + row1 + 1u) : lim0;
    const uint32_t r32    = tid >> 3;
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t k0_idx = warp_id * 8u + (tid4 << 1);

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
            r0a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r0b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (k1 < lim1) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k1].v_fp8 : kv_fp8[k1].k_fp8);
            r1a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r1b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const uint32_t kt = kbase + tid;
            sc_reg = (kt < lim1)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[kt].scale_v : kv_fp8[kt].scale_k), l2_el)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 r0a, r0b, r1a, r1b;
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (lim1 > 0u) prefetch_kv(0u, false, r0a, r0b, r1a, r1b, sc_reg);

    for (uint32_t kbase = 0u; kbase < lim1; kbase += 64u) {
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_kv(kbase, true, r0a, r0b, r1a, r1b, sc_reg);

        float s0[4], s1[4];
        w2a_qk_f16_pair(s_q[0], s_q[1], s_kv_fp8, s_sc,
                        true, has_q1, warp_id, lane, tid4, s0, s1);

        const bool v0_0 = (kbase + k0_idx + 0u) < lim0;
        const bool v0_1 = (kbase + k0_idx + 1u) < lim0;
        s0[0] = v0_0 ? s0[0] : -1e30f; s0[1] = v0_1 ? s0[1] : -1e30f;
        s0[2] = v0_0 ? s0[2] : -1e30f; s0[3] = v0_1 ? s0[3] : -1e30f;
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
            s1[0] = v1_0 ? s1[0] : -1e30f; s1[1] = v1_1 ? s1[1] : -1e30f;
            s1[2] = v1_0 ? s1[2] : -1e30f; s1[3] = v1_1 ? s1[3] : -1e30f;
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

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }

        float mn0_lo, mn0_hi, al0_lo, al0_hi;
        bool val0_lo = false, val0_hi = false;
        const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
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
            s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }
        __syncthreads();

        if (kbase + 64u < lim1) prefetch_kv(kbase + 64u, false, r0a, r0b, r1a, r1b, sc_reg);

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
                w2a_pv_k16_f16_step(s_kv_fp8, s_sc, &s_p[0][0], &s_p[16][0],
                                    kv_k, any_q0, any_q1, warp_id, lane, tid4, o0, o1);
            }
        }
        if (kbase + 64u < lim1) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, true, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

// 5a-2. Dense Causal FP8-in-SMEM G=4 Exact FP16 HMMA.16816 MQA Prefill (512t, 4x KV reuse, 60.5 KiB dyn SMEM!)
//       - 4 queries/CTA (16 warps = 2 query-pairs x 8 K/D warps): 2x less KV L2 traffic,
//         2x fewer s_kv_fp8 SMEM writes, 2x fewer prefetch regs (ra/rb), reverse CTA scheduling!
struct alignas(16) G4DenseMqaSmem {
    alignas(16) uint4    s_q[4][16][32];    // 32,768 B (exact FP16!)
    alignas(16) uint4    s_kv_fp8[64][16];  // 16,384 B
    alignas(16) uint32_t s_p[64][32];       //  8,192 B
    alignas(16) float    s_sc[2][64];       //    512 B
    alignas(16) float    s_wmax[64][8];     //  2,048 B
    alignas(16) float    s_wsum[64][8];     //  2,048 B
}; // Total: 61,952 B (~60.5 KiB dynamic SMEM <= 99 KiB on GB10!)

__global__ void __launch_bounds__(512, 1) dsa_dense_mqa_fp8_g4_qmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,  // [T_dense, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,  // [max_seq]
    __nv_bfloat16* __restrict__ O_out,       // [T_dense, 16, 256]
    int pos_start,
    int T_dense,
    int q_row_stride = 4096) {

    const uint32_t q_blk  = (gridDim.x - 1u) - blockIdx.x; // reverse: longest rows first!
    const uint32_t row0   = q_blk << 2;
    if (static_cast<int>(row0) >= T_dense) return;

    extern __shared__ uint8_t smem_raw[];
    G4DenseMqaSmem& sm = *reinterpret_cast<G4DenseMqaSmem*>(smem_raw);

    const uint32_t tid     = threadIdx.x; // 0..511
    const uint32_t warp_id = tid >> 5;    // 0..15
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t q_half  = warp_id >> 3; // 0: {q0,q1}, 1: {q2,q3}
    const uint32_t w8      = warp_id & 7u;
    const uint32_t qa      = q_half << 1;
    const uint32_t qb      = qa + 1u;
    const uint32_t row_a   = row0 + qa;
    const uint32_t row_b   = row0 + qb;
    const bool     has_qa  = (static_cast<int>(row_a) < T_dense);
    const bool     has_qb  = (static_cast<int>(row_b) < T_dense);

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    w2a_load_q_g2_f16(Q_in, sm.s_q + qa, row_a, has_qa, has_qb, tid & 255u, l2_ef, q_row_stride);
    __syncthreads();

    const uint32_t last_row = min(row0 + 3u, static_cast<uint32_t>(T_dense - 1));
    const uint32_t lim_cta  = static_cast<uint32_t>(pos_start) + last_row + 1u;
    const uint32_t lim_a    = has_qa ? (static_cast<uint32_t>(pos_start) + row_a + 1u) : 0u;
    const uint32_t lim_b    = has_qb ? (static_cast<uint32_t>(pos_start) + row_b + 1u) : 0u;
    const uint32_t r64      = tid >> 3; // 0..63
    const uint32_t c8       = tid & 7u;
    const uint32_t c16_0    = (c8 << 1) ^ (r64 & 7u);
    const uint32_t c16_1    = ((c8 << 1) + 1u) ^ (r64 & 7u);
    const uint32_t k0_idx   = w8 * 8u + (tid4 << 1);

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    auto prefetch_kv_g4 = [&](uint32_t kbase, bool load_v, uint4& ra, uint4& rb, float2& sc_reg) {
        const uint32_t k = kbase + r64;
        ra = rb = make_uint4(0u, 0u, 0u, 0u);
        if (k < lim_cta) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k].v_fp8 : kv_fp8[k].k_fp8);
            ra = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            rb = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const uint32_t kt = kbase + tid;
            sc_reg = (kt < lim_cta)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[kt].scale_v : kv_fp8[kt].scale_k), l2_el)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 ra = make_uint4(0u, 0u, 0u, 0u), rb = make_uint4(0u, 0u, 0u, 0u);
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (lim_cta > 0u) prefetch_kv_g4(0u, false, ra, rb, sc_reg);

    for (uint32_t kbase = 0u; kbase < lim_cta; kbase += 64u) {
        sm.s_kv_fp8[r64][c16_0] = ra;
        sm.s_kv_fp8[r64][c16_1] = rb;
        if (tid < 64u) { sm.s_sc[0][tid] = sc_reg.x; sm.s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_kv_g4(kbase, true, ra, rb, sc_reg);

        const bool do_qa = has_qa && (kbase < lim_a);
        const bool do_qb = has_qb && (kbase < lim_b);
        const bool va_0  = do_qa && ((kbase + k0_idx + 0u) < lim_a);
        const bool va_1  = do_qa && ((kbase + k0_idx + 1u) < lim_a);
        const bool vb_0  = do_qb && ((kbase + k0_idx + 0u) < lim_b);
        const bool vb_1  = do_qb && ((kbase + k0_idx + 1u) < lim_b);

        float sa[4], sb_s[4];
        if (do_qa || do_qb) {
            w2a_qk_f16_pair(sm.s_q[qa], sm.s_q[qb], sm.s_kv_fp8, sm.s_sc,
                            do_qa, do_qb, w8, lane, tid4, sa, sb_s);
            if (do_qa) {
                sa[0] = va_0 ? sa[0] : -1e30f; sa[1] = va_1 ? sa[1] : -1e30f;
                sa[2] = va_0 ? sa[2] : -1e30f; sa[3] = va_1 ? sa[3] : -1e30f;
                float rm_lo = fmaxf(sa[0], sa[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                float rm_hi = fmaxf(sa[2], sa[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                if (tid4 == 0u) {
                    sm.s_wmax[(qa << 4) + gid     ][w8] = rm_lo;
                    sm.s_wmax[(qa << 4) + gid + 8u][w8] = rm_hi;
                }
            }
            if (do_qb) {
                sb_s[0] = vb_0 ? sb_s[0] : -1e30f; sb_s[1] = vb_1 ? sb_s[1] : -1e30f;
                sb_s[2] = vb_0 ? sb_s[2] : -1e30f; sb_s[3] = vb_1 ? sb_s[3] : -1e30f;
                float rm_lo = fmaxf(sb_s[0], sb_s[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                float rm_hi = fmaxf(sb_s[2], sb_s[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                if (tid4 == 0u) {
                    sm.s_wmax[(qb << 4) + gid     ][w8] = rm_lo;
                    sm.s_wmax[(qb << 4) + gid + 8u][w8] = rm_hi;
                }
            }
        }
        __syncthreads();

        sm.s_kv_fp8[r64][c16_0] = ra;
        sm.s_kv_fp8[r64][c16_1] = rb;
        if (tid < 64u) { sm.s_sc[0][tid] = sc_reg.x; sm.s_sc[1][tid] = sc_reg.y; }

        float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;
        const uint32_t pc_w = (w8 * 4u + tid4) ^ (gid << 2);

        if (do_qa) {
            const uint32_t r_lo = (qa << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 a = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][4]);
            const float4 c = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][0]);
            const float4 d = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            const float p00 = (va_0 && val0_lo) ? w2a_fast_exp2f(sa[0] - mn0_lo) : 0.0f;
            const float p01 = (va_1 && val0_lo) ? w2a_fast_exp2f(sa[1] - mn0_lo) : 0.0f;
            const float p02 = (va_0 && val0_hi) ? w2a_fast_exp2f(sa[2] - mn0_hi) : 0.0f;
            const float p03 = (va_1 && val0_hi) ? w2a_fast_exp2f(sa[3] - mn0_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { sm.s_wsum[r_lo][w8] = rs_lo; sm.s_wsum[r_hi][w8] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            sm.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            sm.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }
        if (do_qb) {
            const uint32_t r_lo = (qb << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 a = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][4]);
            const float4 c = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][0]);
            const float4 d = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            const float p00 = (vb_0 && val1_lo) ? w2a_fast_exp2f(sb_s[0] - mn1_lo) : 0.0f;
            const float p01 = (vb_1 && val1_lo) ? w2a_fast_exp2f(sb_s[1] - mn1_lo) : 0.0f;
            const float p02 = (vb_0 && val1_hi) ? w2a_fast_exp2f(sb_s[2] - mn1_hi) : 0.0f;
            const float p03 = (vb_1 && val1_hi) ? w2a_fast_exp2f(sb_s[3] - mn1_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { sm.s_wsum[r_lo][w8] = rs_lo; sm.s_wsum[r_hi][w8] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            sm.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            sm.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }
        __syncthreads();

        if (kbase + 64u < lim_cta) prefetch_kv_g4(kbase + 64u, false, ra, rb, sc_reg);

        if (do_qa) {
            const uint32_t r_lo = (qa << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 ws0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][4]);
            l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m0_lo = mn0_lo; m0_hi = mn0_hi;
        }
        if (do_qb) {
            const uint32_t r_lo = (qb << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 ws0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][4]);
            l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m1_lo = mn1_lo; m1_hi = mn1_hi;
        }

        const bool any_qa = do_qa && (val0_lo || val0_hi);
        const bool any_qb = do_qb && (val1_lo || val1_hi);
        if (any_qa || any_qb) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                w2a_pv_k16_f16_step(sm.s_kv_fp8, sm.s_sc, &sm.s_p[qa << 4][0], &sm.s_p[qb << 4][0],
                                    kv_k, any_qa, any_qb, w8, lane, tid4, o0, o1);
            }
        }
        if (kbase + 64u < lim_cta) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row_a, has_qa, has_qb, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, w8, gid, tid4);
}

// 5b. Exact-Masked G=2 Union-Query Sparse-MQA Exact FP16 HMMA.16816 Prefill (2 CTAs/SM!)
//     - Used for kv_len > 16384 or T_sparse < 3 (kv_len <= 16384 dispatches to G=4 below!).
__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_union_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (strictly ascending!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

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

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    __shared__ alignas(16) uint4    s_q[2][16][32];     // 16,384 B (exact FP16!)
    __shared__ alignas(16) uint4    s_kv_fp8[64][16];   // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];        //  4,096 B
    __shared__ alignas(16) float    s_sc[2][64];        //    512 B
    __shared__ alignas(16) float    s_wmax[32][8];      //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];      //  1,024 B
    __shared__ int32_t              s_slot[2][64];      //    512 B
    __shared__ int32_t              s_sh[128];          //    512 B
    __shared__ int32_t              s_pr0[128];         //    512 B
    __shared__ int32_t              s_pr1[128];         //    512 B
    __shared__ uint32_t             s_mode[2];          //      8 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, true, has_q1, tid, l2_ef, q_row_stride);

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
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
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
            const int32_t  a  = (i0 < n0) ? w2a_ld_l2_noalloc_s32(&tk0[i0], l2_ef) : 0x7FFFFFFF;
            const int32_t  b  = (i1 < n1) ? w2a_ld_l2_noalloc_s32(&tk1[i1], l2_ef) : 0x7FFFFFFF;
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

    const uint32_t r32    = tid >> 3;
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t k0_idx = warp_id * 8u + (tid4 << 1);

    auto prefetch_slot_kv = [&](uint32_t buf, bool load_v, uint4& r0a, uint4& r0b, uint4& r1a, uint4& r1b, float2& sc_reg) {
        const int32_t sl0 = s_slot[buf][r32];
        const int32_t sl1 = s_slot[buf][r32 + 32u];
        r0a = r0b = r1a = r1b = make_uint4(0u, 0u, 0u, 0u);
        if (sl0 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            r0a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r0b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (sl1 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            r1a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r1b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const int32_t sl = s_slot[buf][tid];
            sc_reg = (sl >= 0)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[sl].scale_v : kv_fp8[sl].scale_k), l2_el)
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

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_slot_kv(sb, true, r0a, r0b, r1a, r1b, sc_reg);

        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);
        float s0[4], s1[4];

        if (mode == MODE_SHARED) {
            w2a_qk_f16_pair(s_q[0], s_q[1], s_kv_fp8, s_sc,
                            true, true, warp_id, lane, tid4, s0, s1);
            s0[0] = v0 ? s0[0] : -1e30f; s0[1] = v1 ? s0[1] : -1e30f;
            s0[2] = v0 ? s0[2] : -1e30f; s0[3] = v1 ? s0[3] : -1e30f;
            s1[0] = v0 ? s1[0] : -1e30f; s1[1] = v1 ? s1[1] : -1e30f;
            s1[2] = v0 ? s1[2] : -1e30f; s1[3] = v1 ? s1[3] : -1e30f;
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
            w2a_qk_f16_pair(s_q[my_qi], s_q[my_qi], s_kv_fp8, s_sc,
                            true, false, warp_id, lane, tid4, s0, s1);
            s0[0] = v0 ? s0[0] : -1e30f; s0[1] = v1 ? s0[1] : -1e30f;
            s0[2] = v0 ? s0[2] : -1e30f; s0[3] = v1 ? s0[3] : -1e30f;
            float rm_lo = fmaxf(s0[0], s0[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
            float rm_hi = fmaxf(s0[2], s0[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
            if (tid4 == 0u) {
                const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                s_wmax[(my_qi << 4) + gid     ][wslot] = rm_lo;
                s_wmax[(my_qi << 4) + gid + 8u][wslot] = rm_hi;
            }
        }
        __syncthreads();

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }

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

        const bool has_next = (s_mode[next_sb] != MODE_DONE);
        if (has_next) prefetch_slot_kv(next_sb, false, r0a, r0b, r1a, r1b, sc_reg);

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
                w2a_pv_k16_f16_step(s_kv_fp8, s_sc, &s_p[0][0], &s_p[16][0],
                                    kv_k, use_q0, use_q1, warp_id, lane, tid4, o0, o1);
            }
        }
        sb = next_sb;
        if (has_next) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, true, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

// 5c. Universal G=4 Exact FP16 HMMA.16816 Sparse-MQA (512t, ZERO kv_len limit: 2K..1M+!)
//     - Wave 4B: 100% lossless FP16 HMMA (`m16n8k16.f32.f16.f16.f32`) for BOTH Q@K^T and P@V!
//     - Phase 1 (before Q load): Lock-free 16384-slot open-addressed SMEM hash table (<=50%
//       load factor even for 4 completely disjoint 2048-key queries!) overlaid with MQA SMEM,
//       followed by warp-aggregated 16-bucket `q_mask` compaction into persistent
//       `s_union[8192]` (`(key_id << 4) | q_mask_4bit`, supports up to 268M context!).
//       * Zero `kv_len` limit (unlocks 4x KV reuse on ALL 32K/64K/128K/262K/1M & CUDA-graph!).
//       * 16-bucket `q_mask` grouping puts shared keys first (hot L2 sinks) and clusters solo/pair
//         keys so 1-2 query tiles skip 50% of QK^T/Softmax/PV MMAs automatically!
//       * Reverse CTA scheduling launches heaviest union CTAs first -> zero tail stragglers!
//       * 96.125 KiB dynamic SMEM (<= 99 KiB = 101,376 B on GB10, zero register spills!).
struct alignas(16) G4SparseMqaSmem {
    union {
        struct {
            alignas(16) uint4    s_q[4][16][32];      // 32,768 B (exact FP16!)
            alignas(16) uint4    s_kv_fp8[64][16];    // 16,384 B
            alignas(16) uint32_t s_p[64][32];         //  8,192 B
            alignas(16) float    s_sc[2][64];         //    512 B (contiguous in k!)
            alignas(16) float    s_wmax[64][8];       //  2,048 B
            alignas(16) float    s_wsum[64][8];       //  2,048 B
            alignas(16) uint8_t  s_tile_qmask[128];   //    128 B (up to 128 tiles = 8192 keys!)
        } mqa;                                        // 62,080 B
        struct {
            alignas(16) uint32_t s_ht[16384];         // 65,536 B (16K open-addressed HT, <=50% load!)
        } ht;
    } u;                                              // 65,536 B
    alignas(16) uint32_t s_union[8192];               // 32,768 B ((key_id << 4) | q_mask_4bit)
    alignas(16) uint32_t s_hist[16];                  //     64 B
    alignas(16) uint32_t s_off[16];                   //     64 B
}; // Total: 98,432 B (96.125 KiB <= 99 KiB = 101,376 B on GB10!)
static_assert(sizeof(G4SparseMqaSmem) <= 101376, "G4SparseMqaSmem must fit inside GB10 99 KiB dyn SMEM");

__global__ void __launch_bounds__(512, 1) dsa_sparse_mqa_union_g4_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest union CTAs launch first!
    const uint32_t row0  = q_blk << 2;
    if (static_cast<int>(row0) >= T_sparse) return;

    extern __shared__ uint8_t smem_raw[];
    G4SparseMqaSmem& sm = *reinterpret_cast<G4SparseMqaSmem*>(smem_raw);

    const uint32_t tid     = threadIdx.x;       // 0..511
    const uint32_t warp_id = tid >> 5;          // 0..15
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t q_half  = warp_id >> 3;      // 0: {q0,q1}, 1: {q2,q3}
    const uint32_t w8      = warp_id & 7u;      // 0..7
    const uint32_t qa      = q_half << 1;       // 0 or 2
    const uint32_t qb      = qa + 1u;           // 1 or 3
    const uint32_t row_a   = row0 + qa;
    const uint32_t row_b   = row0 + qb;
    const bool     has_qa  = (static_cast<int>(row_a) < T_sparse);
    const bool     has_qb  = (static_cast<int>(row_b) < T_sparse);
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    // =========================================================================
    // Phase 1: Universal Lock-Free SMEM Hash Table -> 16-Bucket q_mask Union
    //          (runs BEFORE loading s_q so u.ht[64 KiB] overlays u.mqa[60.6 KiB]!)
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 4096u; i += 512u) ht_u4[i] = empty4;
        if (tid < 16u) sm.s_hist[tid] = 0u;
    }
    __syncthreads();

    // Insert all <= 4 * 2048 = 8192 keys into 16384-slot HT (load factor <= 50% ALWAYS!)
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        const uint32_t qi  = tid >> 7;  // 0..3 (128 threads per query)
        const uint32_t lid = tid & 127u;
        const uint32_t rq  = row0 + qi;
        if (static_cast<int>(rq) < T_sparse) {
            const int raw_len = topk_lens[rq];
            const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
            const uint32_t len = (raw_len > 0) ? min(static_cast<uint32_t>(raw_len), cap_len) : 0u;
            const int32_t* tk  = topk_indices + static_cast<size_t>(rq) * topk_stride;
            const uint32_t bit = 1u << qi;
            for (uint32_t i = lid; i < len; i += 128u) {
                const int32_t k = w2a_ld_l2_noalloc_s32(&tk[i], l2_ef);
                if (k >= 0 && static_cast<uint32_t>(k) < 0x0FFFFFFFu && (kv_len <= 0 || k < kv_len)) {
                    const uint32_t ku     = static_cast<uint32_t>(k);
                    const uint32_t key_hi = ku << 4;
                    uint32_t slot = ((ku * 2654435761u) >> 18) & 16383u;
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFF0u) == key_hi) {
                            if ((cur & bit) == 0u) atomicOr(&sm.u.ht.s_ht[slot], bit);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFF0u) == key_hi) {
                                if ((prev & bit) == 0u) atomicOr(&sm.u.ht.s_ht[slot], bit);
                                break;
                            }
                        }
                        slot = (slot + 1u) & 16383u;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Pass 1: Warp-aggregated histogram over the 15 non-empty 4-bit q_mask buckets
    for (uint32_t i = tid; i < 16384u; i += 512u) {
        const uint32_t e = sm.u.ht.s_ht[i];
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, e != 0xFFFFFFFFu);
        if (e != 0xFFFFFFFFu) {
            const uint32_t m4     = e & 0xFu;
            const uint32_t peers  = __match_any_sync(active, m4);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
            if (lane == leader) atomicAdd(&sm.s_hist[m4], static_cast<uint32_t>(__popc(peers)));
        }
    }
    __syncthreads();

    // Prefix sum in optimal q_mask order:
    //   - {15} first (4-query shared sinks/local -> max L2 reuse across SMs!)
    //   - {7,11,13,14} (3 queries)
    //   - {3,12,6,9} (2 queries)
    //   - {5,1,4} ({q0,q2} family: boundary tiles still skip BOTH q1 and q3!)
    //   - {10,2,8} ({q1,q3} family: boundary tiles still skip BOTH q0 and q2!)
    if (tid == 0u) {
        constexpr uint8_t kBucketOrder[15] = {
            15u, 7u, 11u, 13u, 14u, 3u, 12u, 6u, 9u, 5u, 1u, 4u, 10u, 2u, 8u
        };
        uint32_t acc = 0u;
#pragma unroll
        for (int bi = 0; bi < 15; ++bi) {
            const uint32_t b = kBucketOrder[bi];
            sm.s_off[b] = acc;
            acc += sm.s_hist[b];
        }
        sm.s_hist[0] = acc; // total n_unique (<= 8192)
    }
    __syncthreads();

    // Pass 2: Warp-aggregated scatter from s_ht -> persistent s_union[0 .. n_unique - 1]
    for (uint32_t i = tid; i < 16384u; i += 512u) {
        const uint32_t e = sm.u.ht.s_ht[i];
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, e != 0xFFFFFFFFu);
        if (e != 0xFFFFFFFFu) {
            const uint32_t m4     = e & 0xFu;
            const uint32_t peers  = __match_any_sync(active, m4);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
            const uint32_t rank   = static_cast<uint32_t>(__popc(peers & lt_mask));
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&sm.s_off[m4], static_cast<uint32_t>(__popc(peers)));
            base = __shfl_sync(peers, base, static_cast<int>(leader));
            sm.s_union[base + rank] = e;
        }
    }
    __syncthreads(); // u.ht is now dead -> u.mqa is 100% free to initialize!

    // =========================================================================
    // Phase 2: Load Q[0..3] (FP16) + Pad Final Partial Tile + Compute Tile QMasks
    // =========================================================================
    const uint32_t n_unique = sm.s_hist[0];
    const uint32_t n_tiles  = (n_unique + 63u) >> 6; // 0..128

    // Pad final partial tile with 0u (m4 == 0 sentinel: valid entries always have m4 in 1..15!)
    {
        const uint32_t padded_cnt = n_tiles << 6;
        for (uint32_t i = n_unique + tid; i < padded_cnt; i += 512u) {
            sm.s_union[i] = 0u;
        }
    }
    // Load Q[0..3] exact FP16 (warps 0..7 -> q0..q1, warps 8..15 -> q2..q3)
    w2a_load_q_g2_f16(
        Q_in, sm.u.mqa.s_q + qa,
        row_a, has_qa, has_qb, tid & 255u, l2_ef, q_row_stride);

    // Compute per-64-key tile active-query bitmask across all 16 warps in parallel
    for (uint32_t tile = warp_id; tile < n_tiles; tile += 16u) {
        const uint32_t tb = tile << 6;
        const uint32_t e0 = (tb + lane       < n_unique) ? sm.s_union[tb + lane      ] : 0u;
        const uint32_t e1 = (tb + lane + 32u < n_unique) ? sm.s_union[tb + lane + 32u] : 0u;
        uint32_t om = (e0 | e1) & 0xFu;
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 1);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 2);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 4);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 8);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 16);
        if (lane == 0u) sm.u.mqa.s_tile_qmask[tile] = static_cast<uint8_t>(om);
    }
    __syncthreads();

    const uint32_t r64    = tid >> 3; // 0..63
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r64 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r64 & 7u);
    const uint32_t k0_idx = w8 * 8u + (tid4 << 1);

    auto prefetch_tile_kv_g4 = [&](uint32_t tile_base, bool load_v, uint4& ra, uint4& rb, float2& sc_reg) {
        const uint32_t entry = sm.s_union[tile_base + r64];
        ra = rb = make_uint4(0u, 0u, 0u, 0u);
        if ((entry & 0xFu) != 0u) {
            const uint32_t kp = entry >> 4;
            int32_t sl = static_cast<int32_t>(kp);
            if (page_table != nullptr) {
                const int32_t pid = page_table[kp >> 6];
                sl = (pid >= 0) ? ((pid << 6) | static_cast<int32_t>(kp & 63u)) : -1;
            }
            if (sl >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl].v_fp8 : kv_fp8[sl].k_fp8);
                ra = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
                rb = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
            }
        }
        if (tid < 64u) {
            const uint32_t es = sm.s_union[tile_base + tid];
            sc_reg = make_float2(0.0f, 0.0f);
            if ((es & 0xFu) != 0u) {
                const uint32_t kps = es >> 4;
                int32_t sls = static_cast<int32_t>(kps);
                if (page_table != nullptr) {
                    const int32_t pid = page_table[kps >> 6];
                    sls = (pid >= 0) ? ((pid << 6) | static_cast<int32_t>(kps & 63u)) : -1;
                }
                if (sls >= 0) {
                    sc_reg = w2a_ld_l2_f2(
                        reinterpret_cast<const float2*>(load_v ? kv_fp8[sls].scale_v : kv_fp8[sls].scale_k), l2_el);
                }
            }
        }
    };

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    // =========================================================================
    // Phase 3: Single Flat 64-Key Tile MQA Loop (0..n_tiles-1, ZERO batch loop!)
    // =========================================================================
    if (n_tiles > 0u) {
        uint4 ra = make_uint4(0u, 0u, 0u, 0u), rb = make_uint4(0u, 0u, 0u, 0u);
        float2 sc_reg = make_float2(0.0f, 0.0f);
        prefetch_tile_kv_g4(0u, false, ra, rb, sc_reg);

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t tile_base = tile << 6;
            const uint32_t qmask     = static_cast<uint32_t>(sm.u.mqa.s_tile_qmask[tile]);

            sm.u.mqa.s_kv_fp8[r64][c16_0] = ra;
            sm.u.mqa.s_kv_fp8[r64][c16_1] = rb;
            if (tid < 64u) { sm.u.mqa.s_sc[0][tid] = sc_reg.x; sm.u.mqa.s_sc[1][tid] = sc_reg.y; }
            __syncthreads();

            prefetch_tile_kv_g4(tile_base, true, ra, rb, sc_reg);

            const bool do_qa = has_qa && (((qmask >> qa) & 1u) != 0u);
            const bool do_qb = has_qb && (((qmask >> qb) & 1u) != 0u);
            const uint32_t m_k0 = sm.s_union[tile_base + k0_idx + 0u] & 0xFu;
            const uint32_t m_k1 = sm.s_union[tile_base + k0_idx + 1u] & 0xFu;
            const bool va_0 = (((m_k0 >> qa) & 1u) != 0u);
            const bool va_1 = (((m_k1 >> qa) & 1u) != 0u);
            const bool vb_0 = (((m_k0 >> qb) & 1u) != 0u);
            const bool vb_1 = (((m_k1 >> qb) & 1u) != 0u);

            float sa[4], sb_s[4];
            if (do_qa || do_qb) {
                w2a_qk_f16_pair(sm.u.mqa.s_q[qa], sm.u.mqa.s_q[qb],
                                sm.u.mqa.s_kv_fp8, sm.u.mqa.s_sc, do_qa, do_qb, w8, lane, tid4, sa, sb_s);
                if (do_qa) {
                    sa[0] = va_0 ? sa[0] : -1e30f; sa[1] = va_1 ? sa[1] : -1e30f;
                    sa[2] = va_0 ? sa[2] : -1e30f; sa[3] = va_1 ? sa[3] : -1e30f;
                    float rm_lo = fmaxf(sa[0], sa[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                    float rm_hi = fmaxf(sa[2], sa[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                    if (tid4 == 0u) {
                        sm.u.mqa.s_wmax[(qa << 4) + gid     ][w8] = rm_lo;
                        sm.u.mqa.s_wmax[(qa << 4) + gid + 8u][w8] = rm_hi;
                    }
                }
                if (do_qb) {
                    sb_s[0] = vb_0 ? sb_s[0] : -1e30f; sb_s[1] = vb_1 ? sb_s[1] : -1e30f;
                    sb_s[2] = vb_0 ? sb_s[2] : -1e30f; sb_s[3] = vb_1 ? sb_s[3] : -1e30f;
                    float rm_lo = fmaxf(sb_s[0], sb_s[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                    float rm_hi = fmaxf(sb_s[2], sb_s[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                    if (tid4 == 0u) {
                        sm.u.mqa.s_wmax[(qb << 4) + gid     ][w8] = rm_lo;
                        sm.u.mqa.s_wmax[(qb << 4) + gid + 8u][w8] = rm_hi;
                    }
                }
            }
            __syncthreads();

            sm.u.mqa.s_kv_fp8[r64][c16_0] = ra;
            sm.u.mqa.s_kv_fp8[r64][c16_1] = rb;
            if (tid < 64u) { sm.u.mqa.s_sc[0][tid] = sc_reg.x; sm.u.mqa.s_sc[1][tid] = sc_reg.y; }

            float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
            float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
            bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;
            const uint32_t pc_w = (w8 * 4u + tid4) ^ (gid << 2);

            if (do_qa) {
                const uint32_t r_lo = (qa << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 a = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][0]);
                const float4 b = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][4]);
                const float4 c = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][0]);
                const float4 d = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][4]);
                const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
                const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
                mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
                mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
                al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
                al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
                const float p00 = (va_0 && val0_lo) ? w2a_fast_exp2f(sa[0] - mn0_lo) : 0.0f;
                const float p01 = (va_1 && val0_lo) ? w2a_fast_exp2f(sa[1] - mn0_lo) : 0.0f;
                const float p02 = (va_0 && val0_hi) ? w2a_fast_exp2f(sa[2] - mn0_hi) : 0.0f;
                const float p03 = (va_1 && val0_hi) ? w2a_fast_exp2f(sa[3] - mn0_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { sm.u.mqa.s_wsum[r_lo][w8] = rs_lo; sm.u.mqa.s_wsum[r_hi][w8] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                sm.u.mqa.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                sm.u.mqa.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
                for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
            }

            if (do_qb) {
                const uint32_t r_lo = (qb << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 a = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][0]);
                const float4 b = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][4]);
                const float4 c = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][0]);
                const float4 d = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][4]);
                const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
                const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
                mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
                mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
                al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
                al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
                const float p00 = (vb_0 && val1_lo) ? w2a_fast_exp2f(sb_s[0] - mn1_lo) : 0.0f;
                const float p01 = (vb_1 && val1_lo) ? w2a_fast_exp2f(sb_s[1] - mn1_lo) : 0.0f;
                const float p02 = (vb_0 && val1_hi) ? w2a_fast_exp2f(sb_s[2] - mn1_hi) : 0.0f;
                const float p03 = (vb_1 && val1_hi) ? w2a_fast_exp2f(sb_s[3] - mn1_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { sm.u.mqa.s_wsum[r_lo][w8] = rs_lo; sm.u.mqa.s_wsum[r_hi][w8] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                sm.u.mqa.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                sm.u.mqa.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
                for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
            }
            __syncthreads();

            const bool has_next = (tile + 1u < n_tiles);
            if (has_next) prefetch_tile_kv_g4((tile + 1u) << 6, false, ra, rb, sc_reg);

            if (do_qa) {
                const uint32_t r_lo = (qa << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 ws0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][0]);
                const float4 ws1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][4]);
                const float4 wh0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][0]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][4]);
                l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
                l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
                m0_lo = mn0_lo; m0_hi = mn0_hi;
            }
            if (do_qb) {
                const uint32_t r_lo = (qb << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 ws0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][0]);
                const float4 ws1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][4]);
                const float4 wh0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][0]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][4]);
                l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
                l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
                m1_lo = mn1_lo; m1_hi = mn1_hi;
            }

            const bool any_qa = do_qa && (val0_lo || val0_hi);
            const bool any_qb = do_qb && (val1_lo || val1_hi);
            if (any_qa || any_qb) {
#pragma unroll 1
                for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                    w2a_pv_k16_f16_step(sm.u.mqa.s_kv_fp8, sm.u.mqa.s_sc, &sm.u.mqa.s_p[qa << 4][0], &sm.u.mqa.s_p[qb << 4][0],
                                        kv_k, any_qa, any_qb, w8, lane, tid4, o0, o1);
                }
            }
            if (has_next) __syncthreads();
        }
    }

    w2a_store_o_g2_bf16(O_out, row_a, has_qa, has_qb, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, w8, gid, tid4);
}

inline void launch_dsa_dense_mqa_fp8_g2_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    __nv_bfloat16* O_out,
    int pos_start,
    int T_dense,
    cudaStream_t stream = 0,
    int q_row_stride = 4096) {
    if (T_dense <= 0) return;
    if (T_dense >= 192) {
        static int g4_dense_smem_ok = -1;
        constexpr size_t smem_bytes = sizeof(G4DenseMqaSmem);
        if (g4_dense_smem_ok < 0) {
            cudaError_t err = cudaFuncSetAttribute(
                dsa_dense_mqa_fp8_g4_qmma_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
            if (err == cudaSuccess) {
                g4_dense_smem_ok = 1;
            } else {
                cudaGetLastError();
                g4_dense_smem_ok = 0;
            }
        }
        if (g4_dense_smem_ok == 1) {
            const int grid = (T_dense + 3) / 4;
            dsa_dense_mqa_fp8_g4_qmma_kernel<<<grid, 512, smem_bytes, stream>>>(
                Q_in, kv_fp8, O_out, pos_start, T_dense, q_row_stride);
            return;
        }
    }
    const int grid = (T_dense + 1) / 2;
    dsa_dense_mqa_fp8_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, O_out, pos_start, T_dense, q_row_stride);
}

// ============================================================================
// 5d. Wave 7A: Split-Q FlashAttention-2 Exact FP16 HMMA.16816 Sparse-MQA (G=2, 128t, 2 CTAs/SM!)
//     Root-cause fixes vs G=4 Split-K (22.27 ms/layer at T=16K):
//       1. ZERO s_q SMEM / ZERO Q ldmatrix in loop: Q[16,128] lives 100% in 32 registers/thread
//          (eliminates 295 KB/tile of redundant 8-warp s_q SMEM reads!).
//       2. ZERO s_p / s_wmax / s_wsum SMEM & ZERO CTA softmax barriers: 2 warps per query
//          (warp_d=0: dims 0..127 + scale[0], warp_d=1: dims 128..255 + scale[1]) exchange partial
//          scores via 0-bank-conflict SOA s_s + ONE 2-warp named barrier (bar.sync 1/2, 64), then
//          run 100% in-register softmax (with exact O-rescale skip when tmax <= m) and fused FP32
//          P*scale_v*v_inv -> FP16 directly in HMMA.16816 A-registers!
//       3. ZERO wasted HMMA / ZERO solo warp idle: Phase 3A runs SHARED keys (100% of warps active!)
//          with 2-stage cp.async BK=32; Phase 3B runs q0 and q1 SOLO keys 100% IN PARALLEL on
//          disjoint 2-stage cp.async BK=16 SMEM slices with ZERO CTA __syncthreads()!
//       4. 40.5 KiB static SMEM -> GUARANTEED 2 CTAs/SM on GB10 (2x inter-CTA latency hiding!)
//          + zero-contention sequential q0/q1 6144-slot dedup with pre-resolved page_table!
//       5. 100% lossless FP16 HMMA math (identical precision to v10.4, ZERO NLL degradation!)
//          and ZERO cp.async.*.L2::cache_hint (100% CUDA 13.0 sm_121a ptxas-safe!).
// ============================================================================
__device__ __forceinline__ uint2 w7a_ld_l2_noalloc_u2(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void w7a_bar_sync_pair(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (q == 0u) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 64;\n" ::: "memory");
    }
#else
    (void)q;
    __syncthreads();
#endif
}

struct alignas(16) SplitQG2SparseMqaSmem {
    union {
        struct {
            alignas(16) uint4 s_kv_fp8[2][32][16];  // 16,384 B (2-stage cp.async: shared 2x32 OR solo 2x(2x16)!)
            alignas(16) float s_sc[2][2][32];       //    512 B (2 stages x 2 D-halves x 32 keys)
            alignas(16) float s_s[2][2][16][32];    //  8,192 B (0-bank-conflict SOA [q][warp_d][nt*4+j][lane])
        } mqa;                                      // 25,088 B
        struct {
            alignas(16) uint32_t s_ht[6144];        // 24,576 B (<=66.7% load even for 4096 disjoint keys!)
        } ht;
    } u;                                            // 25,088 B
    // Persistent key storage:
    //   [0 .. n_shared-1]            : shared keys (both q0 & q1)
    //   [2048 - n_solo0 .. 2047]     : q0 solo keys (grows down from 2047; n_shared+n_solo0 <= 2048!)
    //   [2048 .. 2048 + n_solo1 - 1] : q1 solo keys (n_solo1 <= 2048!)
    alignas(16) uint32_t s_keys[4096];              // 16,384 B (pre-resolved physical KV pool slots!)
    alignas(16) uint32_t s_cnt[4];                  //     16 B ([0]=n_shared, [1]=n_solo0, [2]=n_solo1)
}; // Total: 41,488 B (40.52 KiB <= 48 KiB static SMEM -> GUARANTEED 2 CTAs/SM on GB10!)
static_assert(sizeof(SplitQG2SparseMqaSmem) <= 49152, "SplitQG2SparseMqaSmem must fit in 48 KiB static SMEM for 2 CTAs/SM");

template <int N_NT>
__device__ __forceinline__ void w7a_splitq_qk_softmax(
    SplitQG2SparseMqaSmem& sm,
    const uint32_t (&Q_reg)[8][4],
    float (&O_reg)[16][4],
    float& m_lo, float& m_hi,
    float& l_lo, float& l_hi,
    uint32_t q, uint32_t warp_d, uint32_t lane, uint32_t tid4,
    uint32_t k_stage, uint32_t row_off, uint32_t valid_n,
    float (&p)[4][4]) {

    constexpr float LOG2E = 1.4426950408889634074f;
    // 1. QK^T (128 dims owned by warp_d, Q 100% in registers!)
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        const uint32_t k_row_ld = row_off + static_cast<uint32_t>(nt << 3) + (lane & 7u);
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t gp = (warp_d << 1) + sub;
            uint32_t rk0, rk1, rk2, rk3;
            w2a_ldmatrix_x4(rk0, rk1, rk2, rk3,
                            &sm.u.mqa.s_kv_fp8[k_stage][k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
            const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
            for (uint32_t iq = 0u; iq < 4u; ++iq) {
                uint32_t b0, b1;
                w2a_e4m3x4_to_f16x2x2(rks[iq], b0, b1);
                const uint32_t ck = (sub << 2) + iq;
                w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3,
                                         Q_reg[ck][0], Q_reg[ck][1], Q_reg[ck][2], Q_reg[ck][3],
                                         b0, b1);
            }
        }
        const float2 ksc = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[k_stage][warp_d][row_off + (nt << 3) + (tid4 << 1)]);
        const float sx = ksc.x * LOG2E;
        const float sy = ksc.y * LOG2E;
        p[nt][0] = t0 * sx; p[nt][1] = t1 * sy;
        p[nt][2] = t2 * sx; p[nt][3] = t3 * sy;
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 0][lane] = p[nt][0];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 1][lane] = p[nt][1];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 2][lane] = p[nt][2];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 3][lane] = p[nt][3];
    }

    // 2. Exchange S_lo + S_hi across ONLY the 2 warps of query q (zero CTA sync!)
    w7a_bar_sync_pair(q);

    float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        p[nt][0] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 0][lane];
        p[nt][1] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 1][lane];
        p[nt][2] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 2][lane];
        p[nt][3] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 3][lane];
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        if (!v0) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
        if (!v1) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
        tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
        tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
    }
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

    // 3. 100% In-Register Online Softmax (exact O-rescale skip when tmax <= m!)
    const bool val_lo = (tmax_lo > -1e29f);
    const bool val_hi = (tmax_hi > -1e29f);
    if (val_lo && tmax_lo > m_lo) {
        if (l_lo > 0.0f) {
            const float al = w2a_fast_exp2f(m_lo - tmax_lo);
            l_lo *= al;
#pragma unroll
            for (int od = 0; od < 16; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
        }
        m_lo = tmax_lo;
    }
    if (val_hi && tmax_hi > m_hi) {
        if (l_hi > 0.0f) {
            const float al = w2a_fast_exp2f(m_hi - tmax_hi);
            l_hi *= al;
#pragma unroll
            for (int od = 0; od < 16; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
        }
        m_hi = tmax_hi;
    }

    float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
        p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
        p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
        p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
        rs_lo += p[nt][0] + p[nt][1];
        rs_hi += p[nt][2] + p[nt][3];
    }
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
    l_lo += rs_lo;
    l_hi += rs_hi;
}

template <int N_K16>
__device__ __forceinline__ void w7a_splitq_pv(
    const SplitQG2SparseMqaSmem& sm,
    float (&O_reg)[16][4],
    uint32_t warp_d, uint32_t lane, uint32_t tid4,
    uint32_t v_stage, uint32_t row_off,
    const float (&p)[4][4]) {

#pragma unroll
    for (int k16 = 0; k16 < N_K16; ++k16) {
        const uint32_t kb  = row_off + static_cast<uint32_t>(k16 << 4);
        const int      nt0 = k16 << 1;
        const int      nt1 = nt0 + 1;
        const uint32_t ks0 = kb + (tid4 << 1);
        const float2 sc_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][warp_d][ks0 + 0u]);
        const float2 sc_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][warp_d][ks0 + 8u]);
        float vmax = fmaxf(fmaxf(fabsf(sc_01.x), fabsf(sc_01.y)), fmaxf(fabsf(sc_89.x), fabsf(sc_89.y)));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
        const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
        const float v_out = vmax * (1.0f / 256.0f);
        const float sv0 = sc_01.x * v_inv, sv1 = sc_01.y * v_inv;
        const float sv8 = sc_89.x * v_inv, sv9 = sc_89.y * v_inv;
        const __half2 ah0 = __floats2half2_rn(p[nt0][0] * sv0, p[nt0][1] * sv1);
        const __half2 ah1 = __floats2half2_rn(p[nt0][2] * sv0, p[nt0][3] * sv1);
        const __half2 ah2 = __floats2half2_rn(p[nt1][0] * sv8, p[nt1][1] * sv9);
        const __half2 ah3 = __floats2half2_rn(p[nt1][2] * sv8, p[nt1][3] * sv9);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

#pragma unroll
        for (uint32_t dc = 0u; dc < 4u; ++dc) {
            const uint32_t v_col_ld = (warp_d << 3) + (dc << 1) + (lane >> 4);
            const uint32_t v_row    = kb + (lane & 15u);
            uint32_t vr0, vr1, vr2, vr3;
            w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3,
                                  &sm.u.mqa.s_kv_fp8[v_stage][v_row][v_col_ld ^ (v_row & 7u)]);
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
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                const int oi = static_cast<int>(dc << 2) + od;
                O_reg[oi][0] = fmaf(t0, v_out, O_reg[oi][0]);
                O_reg[oi][1] = fmaf(t1, v_out, O_reg[oi][1]);
                O_reg[oi][2] = fmaf(t2, v_out, O_reg[oi][2]);
                O_reg[oi][3] = fmaf(t3, v_out, O_reg[oi][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) dsa_sparse_mqa_splitq_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    __shared__ SplitQG2SparseMqaSmem sm;

    const uint32_t tid     = threadIdx.x;       // 0..127
    const uint32_t warp_id = tid >> 5;          // 0..3
    const uint32_t q       = warp_id >> 1;      // 0 or 1 (query index in CTA)
    const uint32_t warp_d  = warp_id & 1u;      // 0: dims 0..127, 1: dims 128..255
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (q == 0u) ? true : has_q1;
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 1: Zero-Contention 6144-Slot SMEM Dedup + Pre-Resolved page_table
    //   q0 inserts first -> __syncthreads() -> q1 inserts -> compact into s_keys[4096].
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 1536u; i += 128u) ht_u4[i] = empty4;
        if (tid < 4u) sm.s_cnt[tid] = 0u;
    }
    __syncthreads();

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        // 1a. Insert q0 keys (zero cross-query atomic contention!)
        const int raw0 = topk_lens[row0];
        const uint32_t len0 = (raw0 > 0) ? min(static_cast<uint32_t>(raw0), cap_len) : 0u;
        const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
        for (uint32_t i = tid; i < len0; i += 128u) {
            const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk0[i], l2_ef));
            if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                const uint32_t slu = static_cast<uint32_t>(sl);
                const uint32_t key_hi = slu << 2;
                uint32_t slot = __umulhi(slu * 2654435761u, 6144u);
                while (true) {
                    const uint32_t cur = ht_vol[slot];
                    if ((cur & 0xFFFFFFFCu) == key_hi) break;
                    if (cur == 0xFFFFFFFFu) {
                        const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 1u);
                        if (prev == 0xFFFFFFFFu || (prev & 0xFFFFFFFCu) == key_hi) break;
                    }
                    if (++slot == 6144u) slot = 0u;
                }
            }
        }
        __syncthreads();

        // 1b. Insert/mark q1 keys
        if (has_q1) {
            const int raw1 = topk_lens[row1];
            const uint32_t len1 = (raw1 > 0) ? min(static_cast<uint32_t>(raw1), cap_len) : 0u;
            const int32_t* tk1 = topk_indices + static_cast<size_t>(row1) * topk_stride;
            for (uint32_t i = tid; i < len1; i += 128u) {
                const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk1[i], l2_ef));
                if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                    const uint32_t slu = static_cast<uint32_t>(sl);
                    const uint32_t key_hi = slu << 2;
                    uint32_t slot = __umulhi(slu * 2654435761u, 6144u);
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFFCu) == key_hi) {
                            if ((cur & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 2u);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFFCu) == key_hi) {
                                if ((prev & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                                break;
                            }
                        }
                        if (++slot == 6144u) slot = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // 1c. Compact s_ht[0..6143] into s_keys[4096] (shared up from 0, solo0 down from 2047, solo1 up from 2048)
        for (uint32_t i = tid; i < 6144u; i += 128u) {
            const uint32_t e   = sm.u.ht.s_ht[i];
            const uint32_t tag = (e != 0xFFFFFFFFu) ? (e & 3u) : 0u;
            const uint32_t sl  = e >> 2;

            const uint32_t m_sh = __ballot_sync(0xFFFFFFFFu, tag == 3u);
            if (m_sh) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_sh)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[0], static_cast<uint32_t>(__popc(m_sh)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 3u) sm.s_keys[base + static_cast<uint32_t>(__popc(m_sh & lt_mask))] = sl;
            }
            const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, tag == 1u);
            if (m_s0) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s0)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[1], static_cast<uint32_t>(__popc(m_s0)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 1u) sm.s_keys[2047u - (base + static_cast<uint32_t>(__popc(m_s0 & lt_mask)))] = sl;
            }
            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, tag == 2u);
            if (m_s1) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s1)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[2], static_cast<uint32_t>(__popc(m_s1)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 2u) sm.s_keys[2048u + base + static_cast<uint32_t>(__popc(m_s1 & lt_mask))] = sl;
            }
        }
    }
    __syncthreads(); // u.ht is dead -> u.mqa is 100% free!

    const uint32_t n_shared = sm.s_cnt[0];
    const uint32_t n_solo0  = sm.s_cnt[1];
    const uint32_t n_solo1  = sm.s_cnt[2];

    // =========================================================================
    // Phase 2: Load Q[16, 128] DIRECTLY INTO 32 REGISTERS (ZERO s_q SMEM!)
    //   Exact K-permuted FP16 * 0.0625f matching w2a_e4m3x4_to_f16x2x2 + HMMA.16816!
    // =========================================================================
    uint32_t Q_reg[8][4];
    {
        constexpr float ATTN_SCALE = 0.0625f;
        auto b2_to_h2_scaled = [](uint32_t u) -> uint32_t {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
        if (has_my) {
            const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
            const __nv_bfloat16* q_h_lo = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 7) + (tid4 << 2);
            const __nv_bfloat16* q_h_hi = q_h_lo + 8ull * 256ull;
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                const uint2 u_lo = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo + (ck << 4)), l2_ef);
                const uint2 u_hi = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi + (ck << 4)), l2_ef);
                Q_reg[ck][0] = b2_to_h2_scaled(u_lo.x);
                Q_reg[ck][1] = b2_to_h2_scaled(u_hi.x);
                Q_reg[ck][2] = b2_to_h2_scaled(u_lo.y);
                Q_reg[ck][3] = b2_to_h2_scaled(u_hi.y);
            }
        } else {
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                Q_reg[ck][0] = Q_reg[ck][1] = Q_reg[ck][2] = Q_reg[ck][3] = 0u;
            }
        }
    }

    float O_reg[16][4];
#pragma unroll
    for (int od = 0; od < 16; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 3A: SHARED Keys (BK = 32, 2-Stage cp.async, 100% Warp Utilization!)
    // =========================================================================
    const uint32_t n_sh_tiles = (n_shared + 31u) >> 5;
    if (n_sh_tiles > 0u) {
        const uint32_t r16   = tid >> 3; // 0..15
        const uint32_t c8    = tid & 7u; // 0..7
        const uint32_t c16_0 = (c8 << 1) ^ (r16 & 7u);
        const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r16 & 7u);

        auto issue_shared_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r16 < n_shared);
            const uint32_t sl0 = ok0 ? sm.s_keys[tile_base + r16] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_0], src0 + (c8 << 1) + 0u, ok0 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_1], src0 + (c8 << 1) + 1u, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r16 + 16u < n_shared);
            const uint32_t sl1 = ok1 ? sm.s_keys[tile_base + r16 + 16u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_0], src1 + (c8 << 1) + 0u, ok1 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_1], src1 + (c8 << 1) + 1u, ok1 ? 16 : 0);

            if (tid < 64u) {
                const uint32_t d_half = tid >> 5;
                const uint32_t ks = tid & 31u;
                const bool oks = (tile_base + ks < n_shared);
                const uint32_t sls = oks ? sm.s_keys[tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[d_half] : &kv_fp8[sls].scale_k[d_half];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][d_half][ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_shared_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_sh_tiles; ++tile) {
            const uint32_t tile_base = tile << 5;
            const uint32_t valid_n   = min(32u, n_shared - tile_base);
            issue_shared_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            __syncthreads();

            float p[4][4];
            w7a_splitq_qk_softmax<4>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                     q, warp_d, lane, tid4, 0u, 0u, valid_n, p);

            sm121_cp_async_wait<0>();
            __syncthreads();
            const bool has_next = (tile + 1u < n_sh_tiles);
            if (has_next) issue_shared_kv(0u, (tile + 1u) << 5, false);

            w7a_splitq_pv<2>(sm, O_reg, warp_d, lane, tid4, 1u, 0u, p);
            if (has_next) __syncthreads();
        }
        __syncthreads(); // Ensure all 4 warps done with shared s_kv_fp8 before independent solo phase!
    }

    // =========================================================================
    // Phase 3B: INDEPENDENT PARALLEL SOLO Keys (BK = 16, 2-Stage cp.async, ZERO CTA Sync!)
    //   q0 (warps 0-1) owns s_kv_fp8[0..1][0..15]  + bar.sync 1, 64
    //   q1 (warps 2-3) owns s_kv_fp8[0..1][16..31] + bar.sync 2, 64
    // =========================================================================
    const uint32_t my_n_solo   = (q == 0u) ? n_solo0 : (has_q1 ? n_solo1 : 0u);
    const uint32_t my_solo_off = (q == 0u) ? (2048u - n_solo0) : 2048u;
    const uint32_t n_so_tiles  = (my_n_solo + 15u) >> 4;
    if (has_my && n_so_tiles > 0u) {
        const uint32_t tid64   = tid & 63u; // 0..63 within this query pair
        const uint32_t r8      = tid64 >> 3; // 0..7
        const uint32_t c8      = tid64 & 7u; // 0..7
        const uint32_t row_off = q << 4;     // 0 for q0, 16 for q1
        const uint32_t c16_0   = (c8 << 1) ^ (r8 & 7u);
        const uint32_t c16_1   = ((c8 << 1) + 1u) ^ (r8 & 7u);

        auto issue_solo_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r8 < my_n_solo);
            const uint32_t sl0 = ok0 ? sm.s_keys[my_solo_off + tile_base + r8] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_0], src0 + (c8 << 1) + 0u, ok0 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_1], src0 + (c8 << 1) + 1u, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r8 + 8u < my_n_solo);
            const uint32_t sl1 = ok1 ? sm.s_keys[my_solo_off + tile_base + r8 + 8u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_0], src1 + (c8 << 1) + 0u, ok1 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_1], src1 + (c8 << 1) + 1u, ok1 ? 16 : 0);

            if (tid64 < 32u) {
                const uint32_t d_half = tid64 >> 4;
                const uint32_t ks = tid64 & 15u;
                const bool oks = (tile_base + ks < my_n_solo);
                const uint32_t sls = oks ? sm.s_keys[my_solo_off + tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[d_half] : &kv_fp8[sls].scale_k[d_half];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][d_half][row_off + ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_solo_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_so_tiles; ++tile) {
            const uint32_t tile_base = tile << 4;
            const uint32_t valid_n   = min(16u, my_n_solo - tile_base);
            issue_solo_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            w7a_bar_sync_pair(q);

            float p[4][4];
            w7a_splitq_qk_softmax<2>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                     q, warp_d, lane, tid4, 0u, row_off, valid_n, p);

            sm121_cp_async_wait<0>();
            w7a_bar_sync_pair(q);
            const bool has_next = (tile + 1u < n_so_tiles);
            if (has_next) issue_solo_kv(0u, (tile + 1u) << 4, false);

            w7a_splitq_pv<1>(sm, O_reg, warp_d, lane, tid4, 1u, row_off, p);
            if (has_next) w7a_bar_sync_pair(q);
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 with streaming st.global.cs!
    // =========================================================================
    if (has_my) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
#pragma unroll
        for (uint32_t dc = 0u; dc < 4u; ++dc) {
            const uint32_t c_base = ((warp_d << 2) + dc) * 32u + (tid4 << 2);
            const int oi = static_cast<int>(dc << 2);
            st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
            st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
            st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
            st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

            st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
            st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
            st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
            st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
        }
    }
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
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    if (topk_stride <= 2048) {
        const int grid = (T_sparse + 1) / 2;
        dsa_sparse_mqa_splitq_g2_hmma_kernel<<<grid, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, O_out,
            topk_stride, T_sparse, kv_len, page_table, q_row_stride);
        return;
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_union_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out, topk_stride, T_sparse, page_table, q_row_stride);
}

} // namespace chonk::kernels
