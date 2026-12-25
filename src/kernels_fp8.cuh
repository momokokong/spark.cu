#pragma once

// High-bandwidth Blackwell sm_121a (GB10) FP8 (E4M3 + UE8M0 block-32) & BF16 kernels:
//   - Weight-stationary M=1..4 FP8 E4M3 + UE8M0 GEMV (0 SMEM -> 0 bank conflicts -> >220 GB/s on M=1 AND M=4!)
//   - Weight-stationary M=1..4 BF16 GEMV (with BF16 or FP32 output for GDP, router, exact LM head)
//   - Load-time BF16 + F32 qscale_weight -> MXFP8 (F8_E4M3 + UE8M0) converter (SPEC.md §4.1 exact)
//   - Load-time online BF16 -> MXFP8 block-32 quantizer (for Speed Mode --quant-gdp fp8 / --quant-lm-head fp8)
//   - Optional cublasLt prefill GEMM bridge (guarded by CHONK_USE_CUBLASLT)

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#ifdef CHONK_USE_CUBLASLT
#include <cublasLt.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace chonk::kernels {

// L2 Evict-First + L1::no_allocate + L2::256B streaming weight load helpers.
// Prefer hoisted `mxfp4_l2_evict_policy()` + `ld_fp8_evict_l2_256b_u4(ptr, pol)` in K-loops!
static __device__ __forceinline__ uint4 ld_fp8_evict_l2_256b_u4(const uint4* ptr, uint64_t pol) {
    return ld_mxfp4_evict_l2_256b_u4(ptr, pol);
}

static __device__ __forceinline__ uint4 ld_fp8_cs_l2_256b_u4(const uint4* ptr) {
    return ld_mxfp4_cs_l2_256b_u4(ptr);
}

inline int fp8_tc_min_m() {
    static int v = []() {
        const char* e = std::getenv("SPARK_FP8_TC_MIN_M");
        if (!e) return 6;
        int x = std::atoi(e);
        return (x >= 2 && x <= 17) ? x : 6;
    }();
    return v;
}

__device__ __forceinline__ float2 unpack_fp8x2(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
}

__device__ __forceinline__ uint32_t unpack_fp8x2_h2_u32(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h2_raw);
}

// ============================================================================
// 1. Zero-SMEM Weight-Stationary FP8 (E4M3 + UE8M0 block-32) GEMV (M = 1..4)
//    - __launch_bounds__(128, 4) prevents register spills on M=4!
//    - No outer-loop unroll on M>1 keeps live registers < 48/thread -> 0 spills, >215 GB/s!
// ============================================================================
template <int M, int THREADS_PER_BLOCK, typename OutT = float, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_f32_kernel(
    const uint8_t* __restrict__ W, // [N, K] F8_E4M3
    const uint8_t* __restrict__ S, // [N, K/32] UE8M0
    const float* __restrict__ X,   // [M, K] FP32
    OutT* __restrict__ Y,          // [M, N] FP32 or __nv_bfloat16
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_quad = K >> 2;
    const int k_blocks = K >> 5; // K / 32

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(X);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk, l2_pol);
        const uint4 hi = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk + 1, l2_pol);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float blk_dot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

        const float4* x4_blk = x4 + blk * 8;
        // Avoid hoisting all 32 float4 loads into 128 registers when M > 1!
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            const uint32_t word = words[w];
            const float2 w_lo = unpack_fp8x2(static_cast<uint16_t>(word & 0xFFFFu));
            const float2 w_hi = unpack_fp8x2(static_cast<uint16_t>(word >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = ld_nc_f4(x4_blk + m * k_quad + w);
                blk_dot[m] = fmaf(w_lo.x, xv.x, blk_dot[m]);
                blk_dot[m] = fmaf(w_lo.y, xv.y, blk_dot[m]);
                blk_dot[m] = fmaf(w_hi.x, xv.z, blk_dot[m]);
                blk_dot[m] = fmaf(w_hi.y, xv.w, blk_dot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(blk_dot[m], scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// 1b. Ultra-Fast Half2 (__hfma2) Weight-Stationary FP8 GEMV (M = 1..4)
//     - Keeps HW cvt.rn.f16x2.e4m3x2 directly in __half2 (ZERO __half22float2 inside loop!)
//     - 2x FMA throughput (__hfma2), 0.5x registers, 0.5x L1 traffic (X as __half / BF16->half2)!
//     - Converts 32-elem block dot to FP32 ONCE per block and multiplies by UE8M0 scale.
//     - Optional SAFE_X_PRESCALE (1/64) prevents FP16 overflow even after clamped_relu2 (max 256).
// ============================================================================
__device__ __forceinline__ __half2 unpack_fp8x2_h2(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&h2_raw);
}

template <int M, int THREADS_PER_BLOCK, typename OutT = float, bool APPLY_CLAMPED_RELU2 = false, bool SAFE_X_PRESCALE = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_h2_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __half* __restrict__ X,         // [M, K] FP16
    OutT* __restrict__ Y,                 // [M, N] FP32 or BF16
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3; // K / 8 (each uint4 = 8 half = 4 half2)
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    const __half2 h_prescale = __float2half2_rn(0.015625f); // 1/64
    constexpr float post_unscale = SAFE_X_PRESCALE ? 64.0f : 1.0f;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk, l2_pol);
        const uint4 hi = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk + 1, l2_pol);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * post_unscale;

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        __half2 bdot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const __half2 w0 = unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
            const __half2 w1 = unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
            const __half2 w2 = unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
            const __half2 w3 = unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_blk + m * k_oct + g);
                __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                if constexpr (SAFE_X_PRESCALE) {
                    x0 = __hmul2(x0, h_prescale);
                    x1 = __hmul2(x1, h_prescale);
                    x2 = __hmul2(x2, h_prescale);
                    x3 = __hmul2(x3, h_prescale);
                }
                bdot[m] = __hfma2(w0, x0, bdot[m]);
                bdot[m] = __hfma2(w1, x1, bdot[m]);
                bdot[m] = __hfma2(w2, x2, bdot[m]);
                bdot[m] = __hfma2(w3, x3, bdot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            float2 d2 = __half22float2(bdot[m]);
            acc[m] = fmaf(d2.x + d2.y, scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// Convert BF16 activation [M, K] -> FP16 pre-scaled by 1/64 (exact power-of-2 shift!)
// Guarantees zero FP16 overflow even for post-clamped_relu2 (max 256 -> 4.0, dot32 <= 57,344 < 65,504)
// with ZERO extra inner-loop instructions inside gemv_fp8_ue8m0_ws_h2_prescaled_kernel!
__global__ void bf16_to_half_div64_kernel(
    const __nv_bfloat16* __restrict__ in,
    __half* __restrict__ out,
    size_t numel) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = __float2half_rn(__bfloat162float(in[i]) * 0.015625f);
    }
}

// Vectorized 8-element (128-bit) BF16 -> FP16 (1/64 prescaled) converter (~1.2 us for M=16, K=3072)
__global__ void bf16_to_half_div64_vec8_kernel(
    const __nv_bfloat16* __restrict__ in,
    __half* __restrict__ out,
    size_t num_u4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_u4) return;
    constexpr float X_SCALE = 0.015625f;
    const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(in) + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
    reinterpret_cast<uint4*>(out)[i] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_h2_prescaled_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __half* __restrict__ X_div64,   // [M, K] FP16 (pre-scaled by 1/64)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_div64);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    const uint4* w_rows[ROW_TILE];
    const uint8_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(W + static_cast<size_t>(rc) * K);
        s_rows[r] = S + static_cast<size_t>(rc) * k_blocks;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 lo[ROW_TILE], hi[ROW_TILE];
        float scale[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            lo[r] = ld_fp8_evict_l2_256b_u4(w_rows[r] + 2 * blk, l2_pol);
            hi[r] = ld_fp8_evict_l2_256b_u4(w_rows[r] + 2 * blk + 1, l2_pol);
            scale[r] = ue8m0_to_f32(__ldg(s_rows[r] + blk)) * 64.0f; // Undo 1/64 pre-scale!
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + m * k_oct + g);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const uint32_t wa = (g == 0) ? lo[r].x : (g == 1) ? lo[r].z : (g == 2) ? hi[r].x : hi[r].z;
                const uint32_t wb = (g == 0) ? lo[r].y : (g == 1) ? lo[r].w : (g == 2) ? hi[r].y : hi[r].w;
                const __half2 w0 = unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
                const __half2 w1 = unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
                const __half2 w2 = unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
                const __half2 w3 = unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                    bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                    bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                    bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, scale[r], acc[r][m]);
            }
        }
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset, GROUP_SIZE);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = acc[r][m];
                if constexpr (APPLY_CLAMPED_RELU2) {
                    v = clamped_relu2(v, 16.0f);
                }
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Zero-Spill M=6..16 Weight-Stationary MXFP8 FP16 Tensor Core GEMM (Hypersonic V6):
//   - Parameterized NUM_WARPS in {1, 2, 4, 8} (BN = 8, 16, 32, 64) -> 100% SM saturation down to N=256!
//   - 2-stage weight & scale prefetch via ld.global.L1::no_allocate.L2::64B.v4.u32 (no 4x L2::256B over-fetch!)
//   - Widened 4-block K-step (kb_base += 4) halves __syncthreads() (48 -> 24 on K=3072, matching INT4 TC!)
//   - M_LE_8 specialization cuts sX SMEM in half (4.25 KiB vs 8.5 KiB) & skips a1/a3 LDS + d2/d3 epilogue!
//   - Pre-converted __half X_div64 fast path eliminates 144x-288x redundant per-CTA BF16->FP16 conversions!
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false,
          bool M_LE_8 = false, typename XT = __nv_bfloat16>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_fp8_ue8m0_tc_kernel(
    const uint8_t* __restrict__ W,  // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,  // [N, K/32] UE8M0
    const XT* __restrict__ X,       // [M, K] pre-converted 1/64 FP16 (or BF16 fallback)
    OutT* __restrict__ Y,           // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row (4 K-blocks!)
    constexpr float X_SCALE = 0.015625f;     // 1/64 exact power-of-2 prescale (0 FP16 overflow!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5; // K / 32
    const int k_u4 = K >> 4;     // K / 16 (1 uint4 = 16 FP8 weights)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(rn_clamped) * K);
    const uint8_t* s_row = S + static_cast<size_t>(rn_clamped) * k_blocks;

    // Padded stride 136 halfs (272 B = 68 banks = 4 mod 32) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb_base) {
        const int col_base = kb_base * 32;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 4;         // 0..SMEM_ROWS-1
            const int c = (i & 15) << 3;  // 0, 8, ..., 120 (128 halfs = 4 K-blocks!)
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < M && (col_base + c) < K) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + col_base + c));
                if constexpr (std::is_same_v<XT, __half>) {
                    out = xv;
                } else {
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
                    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
                    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
                    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
                    out = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                     *reinterpret_cast<const uint32_t*>(&h1),
                                     *reinterpret_cast<const uint32_t*>(&h2),
                                     *reinterpret_cast<const uint32_t*>(&h3));
                }
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    auto fp16_mma = [](float& d0, float& d1, float& d2, float& d3,
                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
        (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
    };

    const uint64_t l2_pol = mxfp4_l2_evict_policy();
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    load_x_tile(0, 0);
    // Stage-0 weight & scale prefetch (4 scales across t=0..3, first 2 blocks via hoisted L2::evict_first + L2::256B!)
    uint4 w0_cur = (t < k_u4) ? ld_fp8_evict_l2_256b_u4(w_row + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_cur = (t < k_blocks) ? static_cast<uint32_t>(__ldg(s_row + t)) : 0u;
    sync_cta();

    auto run_pair = [&](const uint4& w_pair, int cur, int pair_idx, int kb_base) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int s_sub = pair_idx * 2 + sub;
            const int kb = kb_base + s_sub;
            if (kb >= k_blocks) break;
            const int src_lo = (g << 2) | (sub * 2 + 0);
            const int src_hi = (g << 2) | (sub * 2 + 1);
            const int col_off = s_sub * 32;

            const uint32_t lx = __shfl_sync(0xFFFFFFFFu, w_pair.x, src_lo);
            const uint32_t ly = __shfl_sync(0xFFFFFFFFu, w_pair.y, src_lo);
            const uint32_t lz = __shfl_sync(0xFFFFFFFFu, w_pair.z, src_lo);
            const uint32_t lw = __shfl_sync(0xFFFFFFFFu, w_pair.w, src_lo);
            const uint32_t pw0 = (t < 2) ? lx : ly;
            const uint32_t pw1 = (t < 2) ? lz : lw;
            const uint16_t p0 = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
            const uint16_t p1 = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

            const uint32_t hx = __shfl_sync(0xFFFFFFFFu, w_pair.x, src_hi);
            const uint32_t hy = __shfl_sync(0xFFFFFFFFu, w_pair.y, src_hi);
            const uint32_t hz = __shfl_sync(0xFFFFFFFFu, w_pair.z, src_hi);
            const uint32_t hw = __shfl_sync(0xFFFFFFFFu, w_pair.w, src_hi);
            const uint32_t pw2 = (t < 2) ? hx : hy;
            const uint32_t pw3 = (t < 2) ? hz : hw;
            const uint16_t p2 = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
            const uint16_t p3 = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

            float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 8 + 2 * t]);
                }
                fp16_mma(t0, t1, t2, t3, a0, a1, a2, a3, unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 16 + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 24 + 2 * t]);
                }
                fp16_mma(t0, t1, t2, t3, a0, a1, a2, a3, unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
            }

            // Apply per-32 UE8M0 scale ONCE per 32 elements (column 2*t and 2*t+1)!
            const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t) << 2) | s_sub);
            const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t + 1) << 2) | s_sub);
            const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
            const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
            d0 = fmaf(t0, sc_c0, d0);
            d1 = fmaf(t1, sc_c1, d1);
            if constexpr (!M_LE_8) {
                d2 = fmaf(t2, sc_c0, d2);
                d3 = fmaf(t3, sc_c1, d3);
            }
        }
    };

    for (int kb_base = 0; kb_base < k_blocks; kb_base += 4) {
        const int cur = (kb_base >> 2) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb_base + 4 < k_blocks);

        // Prefetch second weight pair (blocks kb_base+2..kb_base+3) overlapping with pair 0 MMAs!
        const int w1_idx = kb_base * 2 + 4 + t;
        const uint4 w1_cur = (w1_idx < k_u4) ? ld_fp8_evict_l2_256b_u4(w_row + w1_idx, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

        run_pair(w0_cur, cur, 0, kb_base);

        // Issue next 4-block X tile + next pair-0 weight & scale prefetch overlapping with pair 1 MMAs!
        uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_nxt = 0u;
        if (has_next) {
            load_x_tile(nxt, kb_base + 4);
            const int w0_idx_nxt = (kb_base + 4) * 2 + t;
            if (w0_idx_nxt < k_u4) w0_nxt = ld_fp8_evict_l2_256b_u4(w_row + w0_idx_nxt, l2_pol);
            const int s_idx_nxt = kb_base + 4 + t;
            if (s_idx_nxt < k_blocks) s_nxt = static_cast<uint32_t>(__ldg(s_row + s_idx_nxt));
        }

        if (kb_base + 2 < k_blocks) {
            run_pair(w1_cur, cur, 1, kb_base);
        }

        w0_cur = w0_nxt;
        s_cur = s_nxt;
        if (has_next) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(r) * N + c] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(r) * N + c] = v;
            }
        }
    };
    store_val(g, c0, d0);
    store_val(g, c1, d1);
    if constexpr (!M_LE_8) {
        store_val(g + 8, c0, d2);
        store_val(g + 8, c1, d3);
    }
}

template <int NUM_WARPS, bool M_LE_8, typename OutT, typename XT>
inline void launch_gemm_m16_fp8_one(
    const uint8_t* W, const uint8_t* S, const XT* X, OutT* Y,
    int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int BN = NUM_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (apply_act)
        gemm_m16_fp8_ue8m0_tc_kernel<NUM_WARPS, OutT, true, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W, S, X, Y, M, N, K);
    else
        gemm_m16_fp8_ue8m0_tc_kernel<NUM_WARPS, OutT, false, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W, S, X, Y, M, N, K);
}

// ============================================================================
// Wave 5B Zero-Spill SINGLE-READ M=17..32 High-BW MXFP8 K-Parallel HMMA.16816!
//   - Eliminates `off += 16` double weight read at C32 (reads 1.15 GB FP8 ONCE!)
//   - W-in-A, X-in-B with K_CTA=256 (ONLY 12 syncs for K=3072!), 4x4 XOR weight repack,
//     and hardware `ldmatrix.m8n8.x4` (reuses unpacked FP8 weights across ALL 32 tokens!).
//   - N_WARPS=2, K_WARPS=4 -> 128 CTAs on N=4096, 16 KiB single-buffered s_x -> 2 CTAs/SM
//     (16 warps/SM, 0 register spills -> 220-250+ GB/s, saving >8 ms/step at C32!).
// ============================================================================
template <int N_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false, typename XT = __half>
__global__ void __launch_bounds__(N_WARPS * 4 * 32, (N_WARPS == 1 ? 3 : 2)) gemm_m32_fp8_ue8m0_tc_kernel(
    const uint8_t* __restrict__ W,  // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,  // [N, K/32] UE8M0
    const XT* __restrict__ X,       // [M, K] pre-converted 1/64 FP16 (or BF16 fallback), M <= 32
    OutT* __restrict__ Y,           // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr uint32_t K_WARPS     = 4u;
    constexpr uint32_t TOTAL_WARPS = static_cast<uint32_t>(N_WARPS) * K_WARPS;
    constexpr uint32_t THREADS     = TOTAL_WARPS * 32u;
    constexpr uint32_t OUT_TILE    = static_cast<uint32_t>(N_WARPS) * 16u;
    constexpr uint32_t K_CTA       = 256u;
    constexpr uint32_t TOTAL_XU4   = 32u * 32u; // 32 tokens x 32 uint4s (= 256 halfs)
    constexpr float    X_SCALE     = 0.015625f;

    const uint32_t bm0  = blockIdx.x * OUT_TILE;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t nw   = wid >> 2; // 0..N_WARPS-1
    const uint32_t kw   = wid & 3u; // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    // 16 KiB s_x[32][32] union 18 KiB s_red[4][32][36] -> fits 2 CTAs/SM in 48 KiB static SMEM!
    __shared__ union {
        alignas(16) uint4 s_x[32][32];
        alignas(16) float s_red[4][32][OUT_TILE + 4u];
    } sm;

    auto swiz_x256 = [](uint32_t row, uint32_t c32) -> uint32_t {
        return c32 ^ (row & 7u);
    };

    auto load_x_k256 = [&](uint32_t k_base) {
#pragma unroll
        for (uint32_t idx = tid; idx < TOTAL_XU4; idx += THREADS) {
            const uint32_t c32 = idx & 31u;
            const uint32_t tok = idx >> 5;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (tok < static_cast<uint32_t>(M) && (k_base + (c32 << 3)) < static_cast<uint32_t>(K)) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(tok) * K + k_base + (c32 << 3)));
                if constexpr (std::is_same_v<XT, __half>) {
                    out = xv;
                } else {
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
                    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
                    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
                    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
                    out = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                     *reinterpret_cast<const uint32_t*>(&h1),
                                     *reinterpret_cast<const uint32_t*>(&h2),
                                     *reinterpret_cast<const uint32_t*>(&h3));
                }
            }
            sm.s_x[tok][swiz_x256(tok, c32)] = out;
        }
    };

    auto repack_fp8_u4 = [&](const uint4& w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p0) : "r"(w.x), "r"(w.z));
        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(p1) : "r"(w.x), "r"(w.z));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p2) : "r"(w.y), "r"(w.w));
        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(p3) : "r"(w.y), "r"(w.w));
        {
            const uint32_t s1a = (t & 1u) ? p0 : p1;
            const uint32_t s1b = (t & 1u) ? p2 : p3;
            const uint32_t g1a = __shfl_xor_sync(0xFFFFFFFFu, s1a, 1);
            const uint32_t g1b = __shfl_xor_sync(0xFFFFFFFFu, s1b, 1);
            if (t & 1u) { p0 = g1a; p2 = g1b; } else { p1 = g1a; p3 = g1b; }
        }
        {
            const uint32_t s2a = (t & 2u) ? p0 : p2;
            const uint32_t s2b = (t & 2u) ? p1 : p3;
            const uint32_t g2a = __shfl_xor_sync(0xFFFFFFFFu, s2a, 2);
            const uint32_t g2b = __shfl_xor_sync(0xFFFFFFFFu, s2b, 2);
            if (t & 2u) { p0 = g2a; p1 = g2b; } else { p2 = g2a; p3 = g2b; }
        }
    };

    auto ldm_x4 = [](uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
        (void)ptr; r0 = r1 = r2 = r3 = 0u;
#endif
    };

    float d0[4], d1[4], d2[4], d3[4];
#pragma unroll
    for (int in = 0; in < 4; ++in) { d0[in] = 0.f; d1[in] = 0.f; d2[in] = 0.f; d3[in] = 0.f; }

    const uint32_t k_blocks = static_cast<uint32_t>(K) >> 5;
    const uint32_t n_k      = (static_cast<uint32_t>(K) + K_CTA - 1u) / K_CTA;
    const uint32_t gr0      = bm0 + nw * 16u + g;
    const uint32_t gr1      = gr0 + 8u;
    const bool     valid0   = (gr0 < static_cast<uint32_t>(N));
    const bool     valid1   = (gr1 < static_cast<uint32_t>(N));

    const uint8_t* w0_base  = valid0 ? (W + static_cast<size_t>(gr0) * K + kw * 64u + t * 16u) : W;
    const uint8_t* w1_base  = valid1 ? (W + static_cast<size_t>(gr1) * K + kw * 64u + t * 16u) : W;
    const uint16_t* s0_base = reinterpret_cast<const uint16_t*>(
        valid0 ? (S + static_cast<size_t>(gr0) * k_blocks + kw * 2u) : S);
    const uint16_t* s1_base = reinterpret_cast<const uint16_t*>(
        valid1 ? (S + static_cast<size_t>(gr1) * k_blocks + kw * 2u) : S);

    // Stage-0 weight & scale prefetch overlapping with X load (L2::256B sequential prefetch along K!)
    uint4    w0_cur = make_uint4(0u, 0u, 0u, 0u), w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_cur = 0u, s1_cur = 0u;
    if (n_k > 0u && (kw * 64u) < static_cast<uint32_t>(K)) {
        if (valid0) { w0_cur = ld_mxfp4_evict_l2_256b_u4(reinterpret_cast<const uint4*>(w0_base), l2_pol); s0_cur = __ldg(s0_base); }
        if (valid1) { w1_cur = ld_mxfp4_evict_l2_256b_u4(reinterpret_cast<const uint4*>(w1_base), l2_pol); s1_cur = __ldg(s1_base); }
    }

    const uint32_t ldm_tok0     = (lane & 7u) + ((lane >> 4) * 8u); // rows 0..15
    const uint32_t ldm_tok1     = ldm_tok0 + 16u;                   // rows 16..31
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;
    const uint32_t ks_base      = kw * 4u;

    auto run_block32 = [&](uint32_t b_idx,
                           uint32_t p0_lo, uint32_t p0_hi,
                           uint32_t p1_lo, uint32_t p1_hi,
                           float sc0, float sc1) {
        const uint32_t a0_lo = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo & 0xFFFFu));
        const uint32_t a2_lo = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo >> 16));
        const uint32_t a1_lo = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo & 0xFFFFu));
        const uint32_t a3_lo = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo >> 16));

        const uint32_t a0_hi = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi & 0xFFFFu));
        const uint32_t a2_hi = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi >> 16));
        const uint32_t a1_hi = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi & 0xFFFFu));
        const uint32_t a3_hi = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi >> 16));

        const uint32_t c32_lo = (ks_base + b_idx * 2u) * 2u + ldm_c32_half;
        const uint32_t c32_hi = (ks_base + b_idx * 2u + 1u) * 2u + ldm_c32_half;

        // Tokens 0..15 (in = 0, 1)
        {
            float t0a = 0.f, t1a = 0.f, t2a = 0.f, t3a = 0.f;
            float t0b = 0.f, t1b = 0.f, t2b = 0.f, t3b = 0.f;
            uint32_t b0, b1, b2, b3;
            ldm_x4(b0, b1, b2, b3, &sm.s_x[ldm_tok0][swiz_x256(ldm_tok0, c32_lo)]);
            mxfp4_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0_lo, a1_lo, a2_lo, a3_lo, b0, b1);
            mxfp4_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0_lo, a1_lo, a2_lo, a3_lo, b2, b3);
            ldm_x4(b0, b1, b2, b3, &sm.s_x[ldm_tok0][swiz_x256(ldm_tok0, c32_hi)]);
            mxfp4_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0_hi, a1_hi, a2_hi, a3_hi, b0, b1);
            mxfp4_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0_hi, a1_hi, a2_hi, a3_hi, b2, b3);
            d0[0] = fmaf(t0a, sc0, d0[0]); d1[0] = fmaf(t1a, sc0, d1[0]);
            d2[0] = fmaf(t2a, sc1, d2[0]); d3[0] = fmaf(t3a, sc1, d3[0]);
            d0[1] = fmaf(t0b, sc0, d0[1]); d1[1] = fmaf(t1b, sc0, d1[1]);
            d2[1] = fmaf(t2b, sc1, d2[1]); d3[1] = fmaf(t3b, sc1, d3[1]);
        }
        // Tokens 16..31 (in = 2, 3) — REUSES unpacked FP8 weights a0..a3 + sc0/sc1!
        {
            float t0a = 0.f, t1a = 0.f, t2a = 0.f, t3a = 0.f;
            float t0b = 0.f, t1b = 0.f, t2b = 0.f, t3b = 0.f;
            uint32_t b0, b1, b2, b3;
            ldm_x4(b0, b1, b2, b3, &sm.s_x[ldm_tok1][swiz_x256(ldm_tok1, c32_lo)]);
            mxfp4_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0_lo, a1_lo, a2_lo, a3_lo, b0, b1);
            mxfp4_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0_lo, a1_lo, a2_lo, a3_lo, b2, b3);
            ldm_x4(b0, b1, b2, b3, &sm.s_x[ldm_tok1][swiz_x256(ldm_tok1, c32_hi)]);
            mxfp4_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0_hi, a1_hi, a2_hi, a3_hi, b0, b1);
            mxfp4_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0_hi, a1_hi, a2_hi, a3_hi, b2, b3);
            d0[2] = fmaf(t0a, sc0, d0[2]); d1[2] = fmaf(t1a, sc0, d1[2]);
            d2[2] = fmaf(t2a, sc1, d2[2]); d3[2] = fmaf(t3a, sc1, d3[2]);
            d0[3] = fmaf(t0b, sc0, d0[3]); d1[3] = fmaf(t1b, sc0, d1[3]);
            d2[3] = fmaf(t2b, sc1, d2[3]); d3[3] = fmaf(t3b, sc1, d3[3]);
        }
    };

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        load_x_k256(ki * K_CTA);
        __syncthreads();

        const bool k_valid = (ki * K_CTA + kw * 64u) < static_cast<uint32_t>(K);
        uint32_t p0[4], p1[4];
        repack_fp8_u4(w0_cur, p0[0], p0[1], p0[2], p0[3]);
        repack_fp8_u4(w1_cur, p1[0], p1[1], p1[2], p1[3]);
        const uint16_t s0_tile = s0_cur;
        const uint16_t s1_tile = s1_cur;

        // 2-stage weight & scale prefetch BEFORE 16 MMAs!
        if (ki + 1u < n_k) {
            const uint32_t next_k = (ki + 1u) * K_CTA;
            if ((next_k + kw * 64u) < static_cast<uint32_t>(K)) {
                if (valid0) {
                    w0_cur = ld_mxfp4_evict_l2_256b_u4(reinterpret_cast<const uint4*>(w0_base + next_k), l2_pol);
                    s0_cur = __ldg(s0_base + (ki + 1u) * 4u);
                }
                if (valid1) {
                    w1_cur = ld_mxfp4_evict_l2_256b_u4(reinterpret_cast<const uint4*>(w1_base + next_k), l2_pol);
                    s1_cur = __ldg(s1_base + (ki + 1u) * 4u);
                }
            } else {
                w0_cur = make_uint4(0u, 0u, 0u, 0u);
                w1_cur = make_uint4(0u, 0u, 0u, 0u);
                s0_cur = 0u; s1_cur = 0u;
            }
        }

        if (k_valid) {
            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(s0_tile & 0xFFu)) * 64.0f;
            const float sc1_a = ue8m0_to_f32(static_cast<uint8_t>(s1_tile & 0xFFu)) * 64.0f;
            run_block32(0u, p0[0], p0[1], p1[0], p1[1], sc0_a, sc1_a);

            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(s0_tile >> 8)) * 64.0f;
            const float sc1_b = ue8m0_to_f32(static_cast<uint8_t>(s1_tile >> 8)) * 64.0f;
            run_block32(1u, p0[2], p0[3], p1[2], p1[3], sc0_b, sc1_b);
        }

        if (ki + 1u < n_k) __syncthreads();
    }

    __syncthreads();

    const uint32_t r0 = nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < 4u; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        sm.s_red[kw][ta][r0] = d0[in];
        sm.s_red[kw][tb][r0] = d1[in];
        sm.s_red[kw][ta][r1] = d2[in];
        sm.s_red[kw][tb][r1] = d3[in];
    }
    __syncthreads();

    constexpr uint32_t TOTAL_OUT = 32u * OUT_TILE;
    for (uint32_t idx = tid; idx < TOTAL_OUT; idx += THREADS) {
        const uint32_t tok = idx / OUT_TILE;
        const uint32_t rn  = idx % OUT_TILE;
        const uint32_t gn  = bm0 + rn;
        if (tok < static_cast<uint32_t>(M) && gn < static_cast<uint32_t>(N)) {
            float v = (sm.s_red[0][tok][rn] + sm.s_red[1][tok][rn]) +
                      (sm.s_red[2][tok][rn] + sm.s_red[3][tok][rn]);
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(tok) * N + gn] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(tok) * N + gn] = v;
            }
        }
    }
}

template <int N_WARPS, typename OutT, typename XT>
inline void launch_gemm_m32_fp8_one(
    const uint8_t* W, const uint8_t* S, const XT* X, OutT* Y,
    int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int OUT_TILE = N_WARPS * 16;
    const int grid = (N + OUT_TILE - 1) / OUT_TILE;
    if (apply_act)
        gemm_m32_fp8_ue8m0_tc_kernel<N_WARPS, OutT, true, XT><<<grid, N_WARPS * 4 * 32, 0, stream>>>(W, S, X, Y, M, N, K);
    else
        gemm_m32_fp8_ue8m0_tc_kernel<N_WARPS, OutT, false, XT><<<grid, N_WARPS * 4 * 32, 0, stream>>>(W, S, X, Y, M, N, K);
}

// Direct single-read M=17..32 MXFP8 Tensor Core GEMM launcher (also handles M=1..32 cleanly!)
template <typename OutT = __nv_bfloat16>
inline void launch_gemm_m32_fp8_h2(
    const uint8_t* W, const uint8_t* S, const __nv_bfloat16* X_bf16, __half* d_x_h_scratch,
    OutT* Y, int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {
    auto dispatch_tc32 = [&](const auto* x_ptr) {
        using XT = std::remove_cv_t<std::remove_pointer_t<decltype(x_ptr)>>;
        if (N <= 768) launch_gemm_m32_fp8_one<1, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
        else          launch_gemm_m32_fp8_one<2, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
    };
    const size_t x_elems = static_cast<size_t>(M) * K;
    if (d_x_h_scratch != nullptr && (x_elems & 7) == 0) {
        const size_t num_u4 = x_elems >> 3;
        bf16_to_half_div64_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, d_x_h_scratch, num_u4);
        dispatch_tc32(static_cast<const __half*>(d_x_h_scratch));
    } else {
        dispatch_tc32(X_bf16);
    }
}

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_fp8_h2(
    const uint8_t* W, const uint8_t* S, const __nv_bfloat16* X_bf16, __half* d_x_h_scratch,
    OutT* Y, int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {

    const size_t x_elems = static_cast<size_t>(M) * K;

    // Zero-spill M=tc_min_m..32 FP16 Tensor Core GEMM fast path down to N >= 256!
    // Wave 5B: Single-read M=17..32 eliminates 2x DRAM re-read at C32 (-4.8 ms/step)!
    if (M >= fp8_tc_min_m() && M <= 32 && N >= 256 && (K & 31) == 0) {
        if (M > 16) {
            launch_gemm_m32_fp8_h2<OutT>(W, S, X_bf16, d_x_h_scratch, Y, M, N, K, apply_act, stream);
            return;
        }
        auto dispatch_tc = [&](const auto* x_ptr) {
            using XT = std::remove_cv_t<std::remove_pointer_t<decltype(x_ptr)>>;
            if (M <= 8) {
                if      (N <= 512)  launch_gemm_m16_fp8_one<1, true,  OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 1536) launch_gemm_m16_fp8_one<2, true,  OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608) launch_gemm_m16_fp8_one<4, true,  OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else                launch_gemm_m16_fp8_one<8, true,  OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
            } else {
                if      (N <= 512)  launch_gemm_m16_fp8_one<1, false, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 1536) launch_gemm_m16_fp8_one<2, false, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608) launch_gemm_m16_fp8_one<4, false, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
                else                launch_gemm_m16_fp8_one<8, false, OutT, XT>(W, S, x_ptr, Y, M, N, K, apply_act, stream);
            }
        };
        if (d_x_h_scratch != nullptr) {
            const size_t num_u4 = x_elems >> 3;
            bf16_to_half_div64_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, d_x_h_scratch, num_u4);
            dispatch_tc(static_cast<const __half*>(d_x_h_scratch));
        } else {
            dispatch_tc(X_bf16);
        }
        return;
    }

    // For M > 32 with N >= 256, tile in 32-row TC chunks instead of 5-row GEMV!
    if (M > 32 && N >= 256 && (K & 31) == 0) {
        for (int off = 0; off < M; off += 32) {
            const int chunk = (M - off < 32) ? (M - off) : 32;
            launch_gemv_fp8_h2<OutT>(
                W, S, X_bf16 + static_cast<size_t>(off) * K, d_x_h_scratch,
                Y + static_cast<size_t>(off) * N, chunk, N, K, apply_act, stream);
        }
        return;
    }

    if ((x_elems & 7) == 0) {
        const size_t num_u4 = x_elems >> 3;
        bf16_to_half_div64_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, d_x_h_scratch, num_u4);
    } else {
        bf16_to_half_div64_kernel<<<static_cast<int>((x_elems + 255) / 256), 256, 0, stream>>>(X_bf16, d_x_h_scratch, x_elems);
    }

    constexpr int THREADS = 128;
    const int k_blocks = K >> 5;
    // Use GROUP_SIZE=8 on K=768 (k_blocks=24 = 3*8 -> 0 idle lanes on all 28 MoE up_proj layers!)
    // Use ROW_TILE=2 when N >= 512 (2x DRAM MLP + 2x fewer L1 X loads on Latent Down/Up & DSA!)
    const bool use_g8  = (k_blocks < 32 && (k_blocks & 7) == 0);
    const bool use_rt2 = (N >= 512);
    int grid32_1 = (N + (THREADS / 32) - 1) / (THREADS / 32);
    int grid32_2 = (N + (THREADS / 32) * 2 - 1) / ((THREADS / 32) * 2);
    int grid8_1  = (N + (THREADS / 8) - 1) / (THREADS / 8);
    int grid8_2  = (N + (THREADS / 8) * 2 - 1) / ((THREADS / 8) * 2);

    auto run_tile = [&](auto m_tag, const __half* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g8) {
            if (use_rt2) {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 2, THREADS, OutT, true><<<grid8_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 2, THREADS, OutT, false><<<grid8_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            } else {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 1, THREADS, OutT, true><<<grid8_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 1, THREADS, OutT, false><<<grid8_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            }
        } else {
            if (use_rt2) {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 2, THREADS, OutT, true><<<grid32_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 2, THREADS, OutT, false><<<grid32_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            } else {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 1, THREADS, OutT, true><<<grid32_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 1, THREADS, OutT, false><<<grid32_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            }
        }
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

// BF16-input variant (direct zero-copy inference path from RMSNorm / activation outputs!)
template <int M, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_bf16_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __nv_bfloat16* __restrict__ X,  // [M, K] BF16
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk, l2_pol);
        const uint4 hi = ld_fp8_evict_l2_256b_u4(w_row + 2 * blk + 1, l2_pol);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float blk_dot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            // 8 weights (2 uint32 words) <-> 1 uint4 of BF16 (8 bf16)
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const float2 w0 = unpack_fp8x2(static_cast<uint16_t>(wa & 0xFFFFu));
            const float2 w1 = unpack_fp8x2(static_cast<uint16_t>(wa >> 16));
            const float2 w2 = unpack_fp8x2(static_cast<uint16_t>(wb & 0xFFFFu));
            const float2 w3 = unpack_fp8x2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_blk + m * k_oct + g);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                blk_dot[m] = fmaf(w0.x, x0.x, blk_dot[m]);
                blk_dot[m] = fmaf(w0.y, x0.y, blk_dot[m]);
                blk_dot[m] = fmaf(w1.x, x1.x, blk_dot[m]);
                blk_dot[m] = fmaf(w1.y, x1.y, blk_dot[m]);
                blk_dot[m] = fmaf(w2.x, x2.x, blk_dot[m]);
                blk_dot[m] = fmaf(w2.y, x2.y, blk_dot[m]);
                blk_dot[m] = fmaf(w3.x, x3.x, blk_dot[m]);
                blk_dot[m] = fmaf(w3.y, x3.y, blk_dot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(blk_dot[m], scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// 2. Zero-SMEM Weight-Stationary BF16 GEMV (M = 1..4)
//    Used for exact BF16 GDP projections, latent projections, router (OutT=float),
//    and exact BF16 LM Head (OutT=float, per SPEC.md §5.7).
// ============================================================================
template <int M, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16>
__global__ void gemv_bf16_ws_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16 (K multiple of 8)
    const __nv_bfloat16* __restrict__ X, // [M, K] BF16
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3; // K / 8 (each uint4 = 8 bf16 = 16 B)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < k_oct; idx += 32) {
        const uint4 wv = ld_fp8_evict_l2_256b_u4(w_row + idx, l2_pol);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = ld_nc_u4(x8 + m * k_oct + idx);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            acc[m] = fmaf(w0.x, x0.x, acc[m]);
            acc[m] = fmaf(w0.y, x0.y, acc[m]);
            acc[m] = fmaf(w1.x, x1.x, acc[m]);
            acc[m] = fmaf(w1.y, x1.y, acc[m]);
            acc[m] = fmaf(w2.x, x2.x, acc[m]);
            acc[m] = fmaf(w2.y, x2.y, acc[m]);
            acc[m] = fmaf(w3.x, x3.x, acc[m]);
            acc[m] = fmaf(w3.y, x3.y, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(acc[m]);
            } else {
                Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

// ============================================================================
// 3. Load-Time BF16 + F32 qscale_weight -> MXFP8 (F8_E4M3 + UE8M0) Converter
//    Exact SPEC.md §4.1 formula matching vLLM model.py:133-181!
//    1 warp (32 threads) converts 1 block of 32 weights per iteration.
// ============================================================================
__global__ void quantize_bf16_with_qscale_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const float* __restrict__ qscale_f32,     // [N, K/32] power-of-2 FP32
    uint8_t* __restrict__ W_fp8,              // [N, K] F8_E4M3
    uint8_t* __restrict__ S_ue8m0,            // [N, K/32] U8
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const float scale = qscale_f32[warp_global];
    const uint32_t bits = __float_as_uint(scale);
    const uint8_t e8m0 = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    if (lane == 0) {
        S_ue8m0[warp_global] = e8m0;
    }

    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const size_t elem_idx = warp_global * 32 + static_cast<size_t>(lane);
    float val = __bfloat162float(W_bf16[elem_idx]) * inv_scale;
    val = fminf(fmaxf(val, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(val);
    W_fp8[elem_idx] = q.__x;
}

// ============================================================================
// 4. Load-Time Online BF16 -> MXFP8 (F8_E4M3 + UE8M0 block-32) Quantizer
//    Exact SPEC.md §4.1 upward power-of-2 UE8M0 formula (wide_residual.py:88-96).
//    Used for Speed Mode (--quant-gdp fp8, --quant-lm-head fp8) and dynamic acts.
// ============================================================================
__global__ void quantize_bf16_online_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [N, K]
    uint8_t* __restrict__ X_fp8,              // [N, K] F8_E4M3
    uint8_t* __restrict__ S_ue8m0,            // [N, K/32] U8
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const size_t elem_idx = warp_global * 32 + static_cast<size_t>(lane);
    const float v = __bfloat162float(X_bf16[elem_idx]);
    float amax = fabsf(v);

    // Warp-wide max across all 32 elements of the block
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    const uint32_t e8m0 = min(exp + round_up, 254u);

    if (lane == 0) {
        S_ue8m0[warp_global] = static_cast<uint8_t>(e8m0);
    }

    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    float qv = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(qv);
    X_fp8[elem_idx] = q.__x;
}

// ============================================================================
// Host Launch Helpers (Handles M=1..4 decode/verify & arbitrary prefill M)
// ============================================================================
template <typename OutT = __nv_bfloat16>
inline void launch_gemv_fp8_bf16(
    const uint8_t* W, const uint8_t* S, const __nv_bfloat16* X, OutT* Y,
    int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {

    constexpr int THREADS = 128; // 4 warps/CTA
    int grid = (N + (THREADS / 32) - 1) / (THREADS / 32);

    auto run_tile = [&](auto m_tag, const __nv_bfloat16* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (apply_act)
            gemv_fp8_ue8m0_ws_bf16_kernel<MT, THREADS, OutT, true><<<grid, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
        else
            gemv_fp8_ue8m0_ws_bf16_kernel<MT, THREADS, OutT, false><<<grid, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

// Zero-Spill M=6..16 Weight-Stationary BF16 Tensor Core GEMM (Hypersonic V6):
//   - Coalesced 64B ld.global.L1::no_allocate.L2::64B.v4.u32 weight bursts + 4-shuffle 4x4 XOR transpose!
//   - 2-stage weight prefetch (w_cur/w_nxt) hides LPDDR5X latency without 4x L2::256B over-fetch!
//   - M_LE_8 specialization halves SMEM & skips a1/a3 LDS + g+8 stores!
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool M_LE_8 = false>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [M, K] (M <= 16)
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S = SMEM_ROWS * 4; // 32 bf16 = 4 uint4s per row

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5;
    const uint4* w_u4_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(rn_clamped) * K);

    // Padded stride 40 halfs (80 B = 20 banks) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __nv_bfloat16 sX[2][SMEM_ROWS][40];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb) {
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 2;
            const int c = (i & 3) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < M) {
                v = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + kb * 32 + c));
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = v;
        }
    };

    auto bf16_mma = [](float& d0, float& d1, float& d2, float& d3,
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

    const uint64_t l2_pol = mxfp4_l2_evict_policy();
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    load_x_tile(0, 0);
    // Stage-0 coalesced streaming weight burst: lanes t=0..3 load 4 contiguous uint4s = 32 BF16 weights!
    uint4 w_cur = (k_blocks > 0) ? ld_fp8_evict_l2_256b_u4(w_u4_row + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
    sync_cta();

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + 1 < k_blocks);
        if (has_next) load_x_tile(nxt, kb + 1);

        // 2-stage weight prefetch: issue next streaming burst BEFORE 4x4 transpose & MMA!
        uint4 w_nxt = has_next ? ld_fp8_evict_l2_256b_u4(w_u4_row + (kb + 1) * 4 + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

        // 4-shuffle in-register 4x4 transpose across lanes t=0..3:
        // lane t ends with r0=wb[t], r1=wb[4+t], r2=wb[8+t], r3=wb[12+t]
        uint32_t r0 = w_cur.x, r1 = w_cur.y, r2 = w_cur.z, r3 = w_cur.w;
        {
            const uint32_t s1a = (t & 1) ? r0 : r1;
            const uint32_t s1b = (t & 1) ? r2 : r3;
            const uint32_t g1a = __shfl_xor_sync(0xFFFFFFFFu, s1a, 1);
            const uint32_t g1b = __shfl_xor_sync(0xFFFFFFFFu, s1b, 1);
            if (t & 1) { r0 = g1a; r2 = g1b; } else { r1 = g1a; r3 = g1b; }
        }
        {
            const uint32_t s2a = (t & 2) ? r0 : r2;
            const uint32_t s2b = (t & 2) ? r1 : r3;
            const uint32_t g2a = __shfl_xor_sync(0xFFFFFFFFu, s2a, 2);
            const uint32_t g2b = __shfl_xor_sync(0xFFFFFFFFu, s2b, 2);
            if (t & 2) { r0 = g2a; r1 = g2b; } else { r2 = g2a; r3 = g2b; }
        }

        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][8 + 2 * t]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][2 * t]);
                a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][8 + 2 * t]);
            }
            bf16_mma(d0, d1, d2, d3, a0, a1, a2, a3, r0, r1);
        }
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][16 + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][24 + 2 * t]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][16 + 2 * t]);
                a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][24 + 2 * t]);
            }
            bf16_mma(d0, d1, d2, d3, a0, a1, a2, a3, r2, r3);
        }
        w_cur = w_nxt;
        if (has_next) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) Y[static_cast<size_t>(r) * N + c] = __float2bfloat16_rn(v);
            else Y[static_cast<size_t>(r) * N + c] = v;
        }
    };
    store_val(g, c0, d0);
    store_val(g, c1, d1);
    if constexpr (!M_LE_8) {
        store_val(g + 8, c0, d2);
        store_val(g + 8, c1, d3);
    }
}

// High-occupancy tiny-N BF16 GEMM (N <= 32, e.g., idx_weights_proj N=4 -> N*M=64 CTAs at M=16!):
//   - Grid = dim3(N, M), Block = 128 threads (4 warps cooperate across K -> 0 atomics, exact FP32!)
//   - W <= 192 KB stays 100% L2-resident across all M CTAs!
template <int THREADS_PER_BLOCK = 128, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_bf16_small_nm_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16 (K multiple of 8)
    const __nv_bfloat16* __restrict__ X, // [M, K] BF16
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int NUM_WARPS = THREADS_PER_BLOCK / 32;
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_oct = K >> 3;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);

    float acc = 0.0f;
    for (int idx = tid; idx < k_oct; idx += THREADS_PER_BLOCK) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const uint4 xv = ld_nc_u4(x_row + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc);
        acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc);
        acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc);
        acc = fmaf(w3.y, x3.y, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }

    __shared__ float s_red[NUM_WARPS];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) tot += s_red[w];
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(tot);
        } else {
            Y[static_cast<size_t>(m) * N + row] = tot;
        }
    }
}

// High-occupancy small-N weight-stationary BF16 GEMM for N in (32..256], M in 6..16:
//   - Solves CTA starvation on w_decay_beta (N=96 -> 96 CTAs), router/idx_wk (N=128 -> 128 CTAs)!
//   - Reads W[row, :] ONCE across all M tokens with 2-stage ld_cs_u4 prefetch + 4-warp K-split!
template <bool M_LE_8, int THREADS_PER_BLOCK = 128, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_bf16_small_n_m16_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16 (K multiple of 8)
    const __nv_bfloat16* __restrict__ X, // [M, K] BF16 (M <= 16)
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int NUM_WARPS = THREADS_PER_BLOCK / 32;
    constexpr int MAX_M = M_LE_8 ? 8 : 16;

    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_oct = K >> 3;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    uint4 w_cur = (tid < k_oct) ? ld_fp8_evict_l2_256b_u4(w_row + tid, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < k_oct; idx += THREADS_PER_BLOCK) {
        const int idx_nxt = idx + THREADS_PER_BLOCK;
        const uint4 w_nxt = (idx_nxt < k_oct) ? ld_fp8_evict_l2_256b_u4(w_row + idx_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.w));

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = ld_nc_u4(x8 + static_cast<size_t>(m) * k_oct + idx);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x1.x, acc[m]);
                acc[m] = fmaf(w1.y, x1.y, acc[m]);
                acc[m] = fmaf(w2.x, x2.x, acc[m]);
                acc[m] = fmaf(w2.y, x2.y, acc[m]);
                acc[m] = fmaf(w3.x, x3.x, acc[m]);
                acc[m] = fmaf(w3.y, x3.y, acc[m]);
            }
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        }
    }

    __shared__ float s_red[NUM_WARPS][MAX_M];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) s_red[warp][m] = acc[m];
    }
    __syncthreads();

    if (tid < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) tot += s_red[w][tid];
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            Y[static_cast<size_t>(tid) * N + row] = __float2bfloat16_rn(tot);
        } else {
            Y[static_cast<size_t>(tid) * N + row] = tot;
        }
    }
}

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_bf16(
    const __nv_bfloat16* W, const __nv_bfloat16* X, OutT* Y,
    int M, int N, int K, cudaStream_t stream = 0) {

    // Tiny N <= 32 (e.g. DSA idx_weights_proj N=4): launch N*M CTAs with 4 warps/CTA so SMs stay saturated!
    if (N <= 32 && (K & 7) == 0) {
        gemv_bf16_small_nm_kernel<128, OutT><<<dim3(N, M), 128, 0, stream>>>(W, X, Y, M, N, K);
        return;
    }

    // M=6..16 fast paths:
    //   - N <= 256 (w_decay_beta N=96, router/idx_wk N=128): 1 CTA/row (96-256 CTAs -> full 48-SM saturation!)
    //   - N > 256: Zero-spill Tensor Core GEMM with M_LE_8 + coalesced ld_cs_u4 + 2-stage weight prefetch!
    if (M >= 6 && M <= 16 && (K & 31) == 0) {
        if (N <= 256) {
            if (M <= 8) gemv_bf16_small_n_m16_kernel<true,  128, OutT><<<N, 128, 0, stream>>>(W, X, Y, M, N, K);
            else        gemv_bf16_small_n_m16_kernel<false, 128, OutT><<<N, 128, 0, stream>>>(W, X, Y, M, N, K);
        } else if (M <= 8) {
            if      (N <= 512)  gemm_m16_bf16_tc_kernel<1, OutT, true><<<(N + 7) / 8, 32, 0, stream>>>(W, X, Y, M, N, K);
            else if (N <= 1536) gemm_m16_bf16_tc_kernel<2, OutT, true><<<(N + 15) / 16, 64, 0, stream>>>(W, X, Y, M, N, K);
            else if (N <= 4608) gemm_m16_bf16_tc_kernel<4, OutT, true><<<(N + 31) / 32, 128, 0, stream>>>(W, X, Y, M, N, K);
            else                gemm_m16_bf16_tc_kernel<8, OutT, true><<<(N + 63) / 64, 256, 0, stream>>>(W, X, Y, M, N, K);
        } else {
            if      (N <= 512)  gemm_m16_bf16_tc_kernel<1, OutT, false><<<(N + 7) / 8, 32, 0, stream>>>(W, X, Y, M, N, K);
            else if (N <= 1536) gemm_m16_bf16_tc_kernel<2, OutT, false><<<(N + 15) / 16, 64, 0, stream>>>(W, X, Y, M, N, K);
            else if (N <= 4608) gemm_m16_bf16_tc_kernel<4, OutT, false><<<(N + 31) / 32, 128, 0, stream>>>(W, X, Y, M, N, K);
            else                gemm_m16_bf16_tc_kernel<8, OutT, false><<<(N + 63) / 64, 256, 0, stream>>>(W, X, Y, M, N, K);
        }
        return;
    }

    // For small N <= 256 (32x GDP w_decay_beta N=96, 8x DSA idx_wk N=128), launch 1 warp/CTA so all 48 SMs stay busy!
    const bool small_n = (N <= 256);
    constexpr int THREADS = 128;
    int grid128 = (N + (THREADS / 32) - 1) / (THREADS / 32);

    auto run_tile = [&](auto m_tag, const __nv_bfloat16* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (small_n) {
            gemv_bf16_ws_kernel<MT, 32, OutT><<<N, 32, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        } else {
            gemv_bf16_ws_kernel<MT, THREADS, OutT><<<grid128, THREADS, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        }
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

#ifdef CHONK_USE_CUBLASLT
// Prefill BF16 GEMM via cublasLt Tensor Cores (Y[M, N] = X[M, K] @ W[N, K]^T)
inline cublasStatus_t cublaslt_gemm_bf16(
    cublasLtHandle_t handle,
    const __nv_bfloat16* X, // [M, K] row-major
    const __nv_bfloat16* W, // [N, K] row-major
    __nv_bfloat16* Y,       // [M, N] row-major
    int M, int N, int K,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream = 0) {

    // Row-major C[M,N] = A[M,K] @ B[N,K]^T  <=>  Col-major C^T[N,M] = B^T[K,N]^T @ A^T[K,M]
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, c_desc;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &workspace_bytes, sizeof(workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(handle, op_desc, &alpha, W, a_desc, X, b_desc,
                                       &beta, Y, c_desc, Y, c_desc,
                                       returned > 0 ? &heur.algo : nullptr,
                                       workspace, workspace_bytes, stream);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return st;
}
#endif

// ============================================================================
// 6. High-BW Vectorized 128-bit MXFP8 (F8_E4M3 + UE8M0 block-32) -> BF16 Dequantizer
//    4 threads per 32-weight block -> 1 thread reads 8 FP8 (uint2) -> 1 coalesced uint4 BF16 store!
// ============================================================================
__global__ void dequant_fp8_ue8m0_to_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,   // [N, K] F8_E4M3
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ W_bf16,  // [N, K] BF16
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 2; // 4 threads per 32-element block
    const int lane4 = static_cast<int>(tid_global & 3);
    if (blk >= total_blocks) return;

    const float scale = ue8m0_to_f32(__ldg(S_ue8m0 + blk));
    const uint2 packed8 = __ldg(reinterpret_cast<const uint2*>(W_fp8 + blk * 32) + lane4);
    const float2 v0 = unpack_fp8x2(static_cast<uint16_t>(packed8.x & 0xFFFFu));
    const float2 v1 = unpack_fp8x2(static_cast<uint16_t>(packed8.x >> 16));
    const float2 v2 = unpack_fp8x2(static_cast<uint16_t>(packed8.y & 0xFFFFu));
    const float2 v3 = unpack_fp8x2(static_cast<uint16_t>(packed8.y >> 16));

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x * scale, v0.y * scale);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v1.x * scale, v1.y * scale);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v2.x * scale, v2.y * scale);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v3.x * scale, v3.y * scale);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out.z = *reinterpret_cast<const uint32_t*>(&b2);
    out.w = *reinterpret_cast<const uint32_t*>(&b3);
    reinterpret_cast<uint4*>(W_bf16)[blk * 4 + lane4] = out;
}

} // namespace chonk::kernels
