#pragma once

// Blackwell sm_121a / sm_120a (GB10) Native NVFP4 (W4A4) `cublasLtMatmul` Prefill Engine
//   - CUDA 13.0 native `CUDA_R_4F_E2M1` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`
//   - Two-level dynamic scaling:
//       * Block-16 unsigned E4M3 (`__nv_fp8_e4m3`) scales in cuBLASLt `128 x 4` swizzled tiles
//       * Global FP32 per-tensor scale (`S_T = amax / (6 * 448)`) -> full E4M3 dynamic range,
//         zero clipping on outlier activations, zero host sync (`CUBLASLT_POINTER_MODE_DEVICE`)
//   - Zero-allocation cached `CublasLtNvfp4Context` (descriptors + heuristics + 32 MiB workspace)
//   - Supports BOTH:
//       1. Pre-packed `Nvfp4PackedWeight` (0.5625 B/param, ZERO weight unpack overhead in prefill!)
//       2. Direct on-the-fly Weight -> NVFP4 scratch pack kernels (ZERO intermediate BF16!):
//            * BF16       -> NVFP4 (128-bit coalesced loads, 64-bit coalesced E2M1 stores)
//            * MXFP8      -> NVFP4 (fast UE8M0 scan, direct 16-elem E2M1 + swizzled UE4M3)
//            * INT4-g32   -> NVFP4 (fast SM_g32 scan, direct 16-elem E2M1 + swizzled UE4M3)
//            * W3-g32     -> NVFP4 (fast embedded SM scan, direct 16-elem E2M1 + swizzled UE4M3)
//            * MXFP4      -> NVFP4 (BIT-EXACT power-of-2 S_W = e_max/256 + verbatim E2M1 copy!)
//            * Q3_NL-g64  -> NVFP4 (rotated Bent-WHT-64 domain, zero inverse WHT on weights!)
//            * Q2_NL-g64  -> NVFP4 (rotated Bent-WHT-64 domain, zero inverse WHT on weights!)
//   - 100% asynchronous, stream-isolated (dual-stream GDP overlap & CUDA-Graph safe)
//
// Link flag required: -lcublasLt

#include "kernels_mxfp4.cuh"
#include "kernels_mxfp4_w25.cuh"
#include "kernels_fp8.cuh"
#include "kernels_int4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <unordered_map>

namespace chonk {

// ============================================================================
// 1. NVFP4 Geometry, Swizzle Layout & Pre-Packed Weight Descriptor
//    cuBLASLt `VEC16_UE4M3` packs 128 rows x 4 K-blocks (64 K elements) into
//    each contiguous 512-byte tile:
//      tile_idx = (row / 128) * (pad4(K / 16) / 4) + (k_blk / 4)
//      offset   = tile_idx * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (k_blk % 4)
// ============================================================================
static constexpr int    kNvfp4MaxN             = 18432;
static constexpr int    kNvfp4MaxK             = 12288;
static constexpr int    kNvfp4DefaultMaxW_N    = 18432;
static constexpr int    kNvfp4DefaultMaxW_K    = 3072;
static constexpr int    kNvfp4DefaultMaxX_M    = 8192;
static constexpr int    kNvfp4DefaultMaxX_K    = 12288;
static constexpr size_t kNvfp4DefaultWorkspace = 32ULL * 1024ULL * 1024ULL;
static constexpr float  kNvfp4E2M1Max          = 6.0f;
static constexpr float  kNvfp4E4M3Max          = 448.0f;
static constexpr float  kNvfp4GlobalDiv        = kNvfp4E2M1Max * kNvfp4E4M3Max; // 2688.0f

__host__ __device__ __forceinline__ constexpr size_t nvfp4_pad128(int rows) {
    return (static_cast<size_t>(rows) + 127ULL) & ~127ULL;
}

__host__ __device__ __forceinline__ constexpr size_t nvfp4_pad4(int x) {
    return (static_cast<size_t>(x) + 3ULL) & ~3ULL;
}

__host__ __device__ __forceinline__ constexpr size_t nvfp4_align256(size_t bytes) {
    return (bytes + 255ULL) & ~255ULL;
}

__host__ __device__ __forceinline__ constexpr size_t nvfp4_data_bytes(int rows, int K) {
    return nvfp4_pad128(rows) * (static_cast<size_t>(K) >> 1);
}

__host__ __device__ __forceinline__ constexpr size_t nvfp4_scale_bytes(int rows, int K) {
    return nvfp4_pad128(rows) * nvfp4_pad4(K >> 4);
}

__host__ __device__ __forceinline__ constexpr size_t nvfp4_packed_alloc_bytes(int rows, int K) {
    return nvfp4_align256(nvfp4_data_bytes(rows, K)) +
           nvfp4_align256(nvfp4_scale_bytes(rows, K)) +
           256ULL; // trailing 256B aligned slot for device FP32 global_scale
}

__host__ __device__ __forceinline__ size_t nvfp4_scale_offset(
    int row, int k_blk, int k_blocks_padded) {
    const size_t k_tiles  = static_cast<size_t>(k_blocks_padded) >> 2;
    const size_t tile_idx = (static_cast<size_t>(row) >> 7) * k_tiles +
                            (static_cast<size_t>(k_blk) >> 2);
    const size_t r_mod32  = static_cast<size_t>(row & 31);
    const size_t r_div32  = static_cast<size_t>((row & 127) >> 5);
    const size_t k_mod4   = static_cast<size_t>(k_blk & 3);
    return (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2) + k_mod4;
}

// Pre-packed NVFP4 weight handle for zero-overhead dense prefill.
// When allocated via `nvfp4_alloc_packed_weight`, all three sub-regions live in
// one contiguous 256-byte-aligned GPU allocation rooted at `w_e2m1`.
#ifndef CHONK_NVFP4_PACKED_WEIGHT_DEFINED
#define CHONK_NVFP4_PACKED_WEIGHT_DEFINED
struct Nvfp4PackedWeight {
    uint8_t* w_e2m1         = nullptr; // [pad128(N), K/2] packed E2M1 nibbles
    uint8_t* s_ue4m3        = nullptr; // [pad128(N), pad4(K/16)] 128x4 swizzled UE4M3 scales
    float*   d_global_scale = nullptr; // [1] device FP32 global tensor scale S_W
    int      N              = 0;
    int      K              = 0;
    bool     is_rotated     = false;   // true when packed in Bent-WHT-64 rotated domain (Q3_NL/Q2_NL)
};
#endif

inline bool nvfp4_alloc_packed_weight(int N, int K, Nvfp4PackedWeight& out) {
    if (N <= 0 || K <= 0 || (K & 15) != 0) return false;
    const size_t data_off  = 0ULL;
    const size_t scale_off = nvfp4_align256(nvfp4_data_bytes(N, K));
    const size_t gsc_off   = scale_off + nvfp4_align256(nvfp4_scale_bytes(N, K));
    const size_t total     = gsc_off + 256ULL;

    uint8_t* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) return false;

    out.w_e2m1         = base + data_off;
    out.s_ue4m3        = base + scale_off;
    out.d_global_scale = reinterpret_cast<float*>(base + gsc_off);
    out.N              = N;
    out.K              = K;
    out.is_rotated     = false;
    return true;
}

inline void nvfp4_free_packed_weight(Nvfp4PackedWeight& w) {
    if (w.w_e2m1) {
        cudaFree(w.w_e2m1);
    }
    w = Nvfp4PackedWeight{};
}

// ============================================================================
// 2. Hardware Blackwell E2M1x2 & Block-16 NVFP4 Pack Device Primitives
// ============================================================================
__device__ __forceinline__ uint8_t nvfp4_pack_f32x2(float a, float b) {
    return __nv_fp4x2_e2m1(make_float2(a, b)).__x;
}

__device__ __forceinline__ uint32_t nvfp4_pack_f32x8_u32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    const uint32_t b0 = static_cast<uint32_t>(nvfp4_pack_f32x2(v0, v1));
    const uint32_t b1 = static_cast<uint32_t>(nvfp4_pack_f32x2(v2, v3));
    const uint32_t b2 = static_cast<uint32_t>(nvfp4_pack_f32x2(v4, v5));
    const uint32_t b3 = static_cast<uint32_t>(nvfp4_pack_f32x2(v6, v7));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Packs 16 FP32 values into one 8-byte E2M1 block + 1 swizzled UE4M3 scale byte.
//   global_scale = amax / 2688.0f
//   scale_mult   = 448.0f / amax       (maps peak -> [0, 448] UE4M3)
//   enc_scale    = 2688.0f / amax      (= 1.0f / global_scale)
// Reconstruction: global_scale * float(scale_e4m3) * e2m1(v * inv) ~= v
__device__ __forceinline__ void nvfp4_pack_f32x16_block(
    const float (&v)[16],
    float scale_mult,
    float enc_scale,
    int row,
    int k_blk,
    int k_blocks_padded,
    size_t data_blk_idx,
    uint8_t* __restrict__ out_e2m1,
    __nv_fp8_e4m3* __restrict__ out_scales) {

    float peak = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        peak = fmaxf(peak, fabsf(v[j]));
    }

    const float raw_scale =
        (peak > 0.0f && scale_mult > 0.0f) ? fminf(peak * scale_mult, kNvfp4E4M3Max) : 0.0f;
    const __nv_fp8_e4m3 scale_e4m3(raw_scale);
    out_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = scale_e4m3;

    const float inv = (scale_e4m3.__x != 0u)
                          ? (enc_scale / static_cast<float>(scale_e4m3))
                          : 0.0f;
    uint2 packed;
    packed.x = nvfp4_pack_f32x8_u32(
        v[0]  * inv, v[1]  * inv, v[2]  * inv, v[3]  * inv,
        v[4]  * inv, v[5]  * inv, v[6]  * inv, v[7]  * inv);
    packed.y = nvfp4_pack_f32x8_u32(
        v[8]  * inv, v[9]  * inv, v[10] * inv, v[11] * inv,
        v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    reinterpret_cast<uint2*>(out_e2m1)[data_blk_idx] = packed;
}

// ============================================================================
// 3. Fast Vectorized Amax Reductions + Scale Multiplier (Zero Host Sync)
// ============================================================================
__global__ void __launch_bounds__(256) nvfp4_bf16_amax_reduce_kernel(
    const __nv_bfloat16* __restrict__ X,
    size_t numel,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t n_vec8     = numel >> 3;
    const uint4* X_u4       = reinterpret_cast<const uint4*>(X);
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t i = tid_global; i < n_vec8; i += stride) {
        const uint4 v = chonk::kernels::ld_nc_u4(X_u4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const size_t tail_base = n_vec8 << 3;
    for (size_t i = tail_base + tid_global; i < numel; i += stride) {
        amax = fmaxf(amax, fabsf(__bfloat162float(X[i])));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_wht64_bf16_amax_kernel(
    const __nv_bfloat16* __restrict__ X,
    size_t total_groups,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const size_t warp_stride = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (size_t g = warp_global; g < total_groups; g += warp_stride) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
            X + g * 64 + static_cast<size_t>(lane) * 2);
        float2 f2 = __bfloat1622float2(b2);
        chonk::kernels::wht64_bent_fwd_warp(f2.x, f2.y, lane);
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_ue8m0_max_reduce_kernel(
    const uint8_t* __restrict__ S_ue8m0,
    size_t total_blocks,
    uint32_t* __restrict__ d_max_e8m0_u32) {

    const size_t n_vec16    = total_blocks >> 4;
    const uint4* S_u4       = reinterpret_cast<const uint4*>(S_ue8m0);
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint32_t mx = 0u;
    auto max_bytes_u32 = [](uint32_t w) -> uint32_t {
        uint32_t b0 = w & 0xFFu;
        uint32_t b1 = (w >> 8) & 0xFFu;
        uint32_t b2 = (w >> 16) & 0xFFu;
        uint32_t b3 = (w >> 24) & 0xFFu;
        uint32_t m01 = b0 > b1 ? b0 : b1;
        uint32_t m23 = b2 > b3 ? b2 : b3;
        return m01 > m23 ? m01 : m23;
    };

    for (size_t i = tid_global; i < n_vec16; i += stride) {
        const uint4 v = chonk::kernels::ld_nc_u4(S_u4 + i);
        uint32_t m0 = max_bytes_u32(v.x);
        uint32_t m1 = max_bytes_u32(v.y);
        uint32_t m2 = max_bytes_u32(v.z);
        uint32_t m3 = max_bytes_u32(v.w);
        uint32_t m01 = m0 > m1 ? m0 : m1;
        uint32_t m23 = m2 > m3 ? m2 : m3;
        uint32_t m   = m01 > m23 ? m01 : m23;
        if (m > mx) mx = m;
    }
    const size_t tail_base = n_vec16 << 4;
    for (size_t i = tail_base + tid_global; i < total_blocks; i += stride) {
        uint32_t v = static_cast<uint32_t>(S_ue8m0[i]);
        if (v > mx) mx = v;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (other > mx) mx = other;
    }
    __shared__ uint32_t s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();

    if (warp == 0) {
        uint32_t val = (lane < 8) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0 && val > 0u) {
            atomicMax(d_max_e8m0_u32, val);
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_int4_g32_amax_kernel(
    const __half2* __restrict__ SM_g32,
    size_t total_blocks,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t blk = tid_global; blk < total_blocks; blk += stride) {
        const float2 sm = __half22float2(__ldg(SM_g32 + blk));
        const float lo  = fabsf(sm.y);
        const float hi  = fabsf(fmaf(15.0f, sm.x, sm.y));
        amax = fmaxf(amax, fmaxf(lo, hi));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_w3_g32_amax_kernel(
    const uint4* __restrict__ W_w3,
    size_t total_blocks,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t blk = tid_global; blk < total_blocks; blk += stride) {
        const uint32_t sm_raw = __ldg(&W_w3[blk].w);
        const float2 sm       = __half22float2(*reinterpret_cast<const __half2*>(&sm_raw));
        const float lo        = fabsf(sm.y);
        const float hi        = fabsf(fmaf(7.0f, sm.x, sm.y));
        amax = fmaxf(amax, fmaxf(lo, hi));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_qnl_g64_amax_kernel(
    const __half* __restrict__ S_h,
    size_t total_groups,
    float max_centroid,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;

    float max_s = 0.0f;
    for (size_t g = tid_global; g < total_groups; g += stride) {
        max_s = fmaxf(max_s, fabsf(__half2float(__ldg(S_h + g))));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_s = fmaxf(max_s, __shfl_xor_sync(0xFFFFFFFFu, max_s, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = max_s;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        val *= max_centroid;
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void nvfp4_mul_scales_kernel(
    const float* __restrict__ d_scale_w,
    const float* __restrict__ d_scale_x,
    float* __restrict__ d_alpha_out) {
    *d_alpha_out = (*d_scale_w) * (*d_scale_x);
}

// ============================================================================
// 4. Core BF16 -> NVFP4 Packing Kernels (Standard & Bent-WHT-64 Rotated)
//    Packs row-major [rows, K] BF16 ->
//      * [pad128(rows), K/2]         packed E2M1 nibbles (64-bit coalesced uint2 stores)
//      * [pad128(rows), pad4(K/16)]  swizzled 128x4 UE4M3 block scales (padding zeroed!)
//      * [1]                         FP32 global tensor scale S = amax / 2688.0f
// ============================================================================
__global__ void __launch_bounds__(256) pack_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale,
    int rows,
    int K,
    int rows_pad = -1) {

    const float amax         = __uint_as_float(*d_amax_u32);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int eff_pad         = (rows_pad >= rows) ? rows_pad : rows;
    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(eff_pad));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= rows || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        if (row < eff_pad && k_blk < k_blocks) {
            const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                    static_cast<size_t>(k_blk);
            reinterpret_cast<uint2*>(dst_e2m1)[data_blk] = make_uint2(0u, 0u);
        }
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_bf16);
    const uint4 w0 = chonk::kernels::ld_nc_u4(src_u4 + data_blk * 2 + 0);
    const uint4 w1 = chonk::kernels::ld_nc_u4(src_u4 + data_blk * 2 + 1);

    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));

    float v[16] = {
        a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y,
        b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y
    };
    nvfp4_pack_f32x16_block(
        v, scale_mult, enc_scale, row, k_blk, k_blocks_padded, data_blk, dst_e2m1, dst_scales);
}

inline void launch_pack_bf16_to_nvfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_e2m1,
    __nv_fp8_e4m3* dst_scales,
    uint32_t* d_amax_u32,
    float* d_global_scale,
    int rows,
    int K,
    cudaStream_t stream,
    int rows_pad = -1) {

    const int eff_pad = (rows_pad >= rows) ? rows_pad : rows;
    // Scan ONLY valid rows [0..rows) so padded tail rows never pollute dynamic amax!
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(K);
    cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);

    const size_t n_vec8 = (numel + 7ULL) >> 3;
    const int grid_amax = static_cast<int>(
        ((n_vec8 + 255ULL) / 256ULL) < 192ULL ? ((n_vec8 + 255ULL) / 256ULL) : 192ULL);
    nvfp4_bf16_amax_reduce_kernel<<<grid_amax > 0 ? grid_amax : 1, 256, 0, stream>>>(
        src_bf16, numel, d_amax_u32);

    const size_t total_blks = nvfp4_pad128(eff_pad) * nvfp4_pad4(K >> 4);
    const int grid_pack     = static_cast<int>((total_blks + 255ULL) / 256ULL);
    pack_bf16_to_nvfp4_kernel<<<grid_pack > 0 ? grid_pack : 1, 256, 0, stream>>>(
        src_bf16, dst_e2m1, dst_scales, d_amax_u32, d_global_scale, rows, K, eff_pad);
}

// Single-pass Fused `clamped_relu2(x, clamp_scale)` -> NVFP4 pack kernel (ZERO amax pass, ZERO BF16 writeback!)
// Because clamped_relu2(x, S) = ReLU(S * tanh(x / S))^2 is strictly bounded in [0, S^2] (e.g. [0, 256.0f] for S=16.0f),
// we use exact analytical constant global scale S_X = (S^2) / 2688.0f -> 1 pass, 0 clipping, 0 intermediate DRAM traffic!
__global__ void __launch_bounds__(256) clamped_relu2_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    float* __restrict__ d_global_scale,
    int rows,
    int K,
    float clamp_scale,
    int rows_pad = -1) {

    const float amax         = clamp_scale * clamp_scale; // clamped_relu2(x, clamp_scale) in [0, clamp_scale^2]
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int eff_pad         = (rows_pad >= rows) ? rows_pad : rows;
    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(eff_pad));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= rows || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        if (row < eff_pad && k_blk < k_blocks) {
            const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                    static_cast<size_t>(k_blk);
            reinterpret_cast<uint2*>(dst_e2m1)[data_blk] = make_uint2(0u, 0u);
        }
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_bf16);
    const uint4 w0 = chonk::kernels::ld_nc_u4(src_u4 + data_blk * 2 + 0);
    const uint4 w1 = chonk::kernels::ld_nc_u4(src_u4 + data_blk * 2 + 1);

    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));

    float v[16] = {
        chonk::kernels::clamped_relu2(a0.x, clamp_scale),
        chonk::kernels::clamped_relu2(a0.y, clamp_scale),
        chonk::kernels::clamped_relu2(a1.x, clamp_scale),
        chonk::kernels::clamped_relu2(a1.y, clamp_scale),
        chonk::kernels::clamped_relu2(a2.x, clamp_scale),
        chonk::kernels::clamped_relu2(a2.y, clamp_scale),
        chonk::kernels::clamped_relu2(a3.x, clamp_scale),
        chonk::kernels::clamped_relu2(a3.y, clamp_scale),
        chonk::kernels::clamped_relu2(b0.x, clamp_scale),
        chonk::kernels::clamped_relu2(b0.y, clamp_scale),
        chonk::kernels::clamped_relu2(b1.x, clamp_scale),
        chonk::kernels::clamped_relu2(b1.y, clamp_scale),
        chonk::kernels::clamped_relu2(b2.x, clamp_scale),
        chonk::kernels::clamped_relu2(b2.y, clamp_scale),
        chonk::kernels::clamped_relu2(b3.x, clamp_scale),
        chonk::kernels::clamped_relu2(b3.y, clamp_scale)
    };
    nvfp4_pack_f32x16_block(
        v, scale_mult, enc_scale, row, k_blk, k_blocks_padded, data_blk, dst_e2m1, dst_scales);
}

// ============================================================================
// 4b. V9 Single-Pass Fused `WHT16 -> NVFP4` & `ClampedReLU2 + WHT16 -> NVFP4`
//     Eliminates BOTH `d_x_wht_bf16_` intermediate DRAM round-trip AND the
//     amax reduction pass (2.74x-3.06x faster than prep_wht16 + amax + pack!).
//     - Orthonormal 16-point WHT (H_16 / 4) computed purely in registers (0 SMEM, 0 spills)
//     - Directly writes 64-bit coalesced E2M1 + 128x4 swizzled UE4M3 scales
//     - Supports unaligned `rows_valid <= rows_pad` with zero-padded tail rows in 1 pass
// ============================================================================
__device__ __forceinline__ void nvfp4_wht16_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

__device__ __forceinline__ float nvfp4_wht16_block_amax_unscaled(uint4 w0, uint4 w1) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));
    float v[16] = {
        a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y,
        b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y
    };
    nvfp4_wht16_bfly(v[0],  v[1]);  nvfp4_wht16_bfly(v[2],  v[3]);
    nvfp4_wht16_bfly(v[4],  v[5]);  nvfp4_wht16_bfly(v[6],  v[7]);
    nvfp4_wht16_bfly(v[8],  v[9]);  nvfp4_wht16_bfly(v[10], v[11]);
    nvfp4_wht16_bfly(v[12], v[13]); nvfp4_wht16_bfly(v[14], v[15]);
    nvfp4_wht16_bfly(v[0],  v[2]);  nvfp4_wht16_bfly(v[1],  v[3]);
    nvfp4_wht16_bfly(v[4],  v[6]);  nvfp4_wht16_bfly(v[5],  v[7]);
    nvfp4_wht16_bfly(v[8],  v[10]); nvfp4_wht16_bfly(v[9],  v[11]);
    nvfp4_wht16_bfly(v[12], v[14]); nvfp4_wht16_bfly(v[13], v[15]);
    nvfp4_wht16_bfly(v[0],  v[4]);  nvfp4_wht16_bfly(v[1],  v[5]);
    nvfp4_wht16_bfly(v[2],  v[6]);  nvfp4_wht16_bfly(v[3],  v[7]);
    nvfp4_wht16_bfly(v[8],  v[12]); nvfp4_wht16_bfly(v[9],  v[13]);
    nvfp4_wht16_bfly(v[10], v[14]); nvfp4_wht16_bfly(v[11], v[15]);
    nvfp4_wht16_bfly(v[0],  v[8]);  nvfp4_wht16_bfly(v[1],  v[9]);
    nvfp4_wht16_bfly(v[2],  v[10]); nvfp4_wht16_bfly(v[3],  v[11]);
    nvfp4_wht16_bfly(v[4],  v[12]); nvfp4_wht16_bfly(v[5],  v[13]);
    nvfp4_wht16_bfly(v[6],  v[14]); nvfp4_wht16_bfly(v[7],  v[15]);
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
    return m;
}

__global__ void __launch_bounds__(256, 6) nvfp4_wht16_bf16_amax_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int rows_valid,
    int K,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t k_blocks   = static_cast<size_t>(K >> 4);
    const size_t total_blks = static_cast<size_t>(rows_valid) * k_blocks;
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride     = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_u4     = reinterpret_cast<const uint4*>(src_bf16);
    // Keep <= 26 MiB inputs warm in L2 for the immediately following fused_wht16_to_nvfp4_kernel,
    // while using L2::256B sequential prefetch + L1::no_allocate (evict-first for > 26 MiB inputs)!
    const bool keep_in_l2   = (total_blks * 32ULL) <= (26ULL * 1024ULL * 1024ULL);
    const uint64_t l2_pol   = keep_in_l2
                                  ? chonk::kernels::mxfp4_l2_persist_policy()
                                  : chonk::kernels::mxfp4_l2_evict_policy();

    float amax = 0.0f;
    size_t blk = tid_global;
    const size_t stride2 = stride << 1;
    // 2x unrolled double-fetch hides LPDDR5X latency at 100% SM121a occupancy (6 CTAs/SM)!
    for (; blk + stride < total_blks; blk += stride2) {
        const uint4 w0 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + blk * 2 + 0, l2_pol);
        const uint4 w1 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + blk * 2 + 1, l2_pol);
        const uint4 w2 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + (blk + stride) * 2 + 0, l2_pol);
        const uint4 w3 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + (blk + stride) * 2 + 1, l2_pol);
        amax = fmaxf(amax, nvfp4_wht16_block_amax_unscaled(w0, w1));
        amax = fmaxf(amax, nvfp4_wht16_block_amax_unscaled(w2, w3));
    }
    if (blk < total_blks) {
        const uint4 w0 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + blk * 2 + 0, l2_pol);
        const uint4 w1 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + blk * 2 + 1, l2_pol);
        amax = fmaxf(amax, nvfp4_wht16_block_amax_unscaled(w0, w1));
    }
    amax *= 0.25f;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

template <bool APPLY_CLAMPED_RELU2>
__global__ void __launch_bounds__(256, 4) fused_wht16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    float* __restrict__ d_global_scale,
    int rows_valid,
    int rows_pad,
    int K,
    float clamp_scale,
    float fixed_amax,
    const uint32_t* __restrict__ d_amax_u32 = nullptr,
    float amax_mult = 1.0f) {

    const float amax = APPLY_CLAMPED_RELU2
                           ? (4.0f * clamp_scale * clamp_scale)
                           : ((d_amax_u32 != nullptr) ? (__uint_as_float(*d_amax_u32) * amax_mult) : fixed_amax);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_alloc      = static_cast<int>(nvfp4_pad128(rows_pad));
    const size_t total_blks   = static_cast<size_t>(rows_alloc) * static_cast<size_t>(k_blocks_padded);

    // total_blks is ALWAYS a multiple of 512 (rows_alloc % 128 == 0, k_blocks_padded % 4 == 0),
    // so this exit is 100% warp-uniform and every 4 consecutive lanes share the same row!
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    int row, k_blk;
    if (total_blks <= 0x7FFFFFFFULL) {
        const uint32_t blk32 = static_cast<uint32_t>(blk);
        const uint32_t kp32  = static_cast<uint32_t>(k_blocks_padded);
        row   = static_cast<int>(blk32 / kp32);
        k_blk = static_cast<int>(blk32 - static_cast<uint32_t>(row) * kp32);
    } else {
        row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
        k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));
    }

    uint8_t scale_byte = 0u;
    if (row < rows_valid && k_blk < k_blocks) {
        const size_t data_blk  = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                 static_cast<size_t>(k_blk);
        const uint4* src_u4    = reinterpret_cast<const uint4*>(src_bf16);
        // src_bf16 is dead after packing: L1::no_allocate + L2::evict_first + L2::256B prefetch
        // keeps hot dst_e2m1 + dst_scales (7-14 MiB) resident in L2 for the following cublasLtMatmul!
        const uint64_t ev_pol  = chonk::kernels::mxfp4_l2_evict_policy();
        const uint4 w0 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + data_blk * 2 + 0, ev_pol);
        const uint4 w1 = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(src_u4 + data_blk * 2 + 1, ev_pol);

        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));

        float v[16];
        if constexpr (APPLY_CLAMPED_RELU2) {
            v[0]  = chonk::kernels::clamped_relu2(a0.x, clamp_scale);
            v[1]  = chonk::kernels::clamped_relu2(a0.y, clamp_scale);
            v[2]  = chonk::kernels::clamped_relu2(a1.x, clamp_scale);
            v[3]  = chonk::kernels::clamped_relu2(a1.y, clamp_scale);
            v[4]  = chonk::kernels::clamped_relu2(a2.x, clamp_scale);
            v[5]  = chonk::kernels::clamped_relu2(a2.y, clamp_scale);
            v[6]  = chonk::kernels::clamped_relu2(a3.x, clamp_scale);
            v[7]  = chonk::kernels::clamped_relu2(a3.y, clamp_scale);
            v[8]  = chonk::kernels::clamped_relu2(b0.x, clamp_scale);
            v[9]  = chonk::kernels::clamped_relu2(b0.y, clamp_scale);
            v[10] = chonk::kernels::clamped_relu2(b1.x, clamp_scale);
            v[11] = chonk::kernels::clamped_relu2(b1.y, clamp_scale);
            v[12] = chonk::kernels::clamped_relu2(b2.x, clamp_scale);
            v[13] = chonk::kernels::clamped_relu2(b2.y, clamp_scale);
            v[14] = chonk::kernels::clamped_relu2(b3.x, clamp_scale);
            v[15] = chonk::kernels::clamped_relu2(b3.y, clamp_scale);
        } else {
            v[0]  = a0.x; v[1]  = a0.y; v[2]  = a1.x; v[3]  = a1.y;
            v[4]  = a2.x; v[5]  = a2.y; v[6]  = a3.x; v[7]  = a3.y;
            v[8]  = b0.x; v[9]  = b0.y; v[10] = b1.x; v[11] = b1.y;
            v[12] = b2.x; v[13] = b2.y; v[14] = b3.x; v[15] = b3.y;
        }

        // Orthonormal 16-point WHT (H_16 / 4): 4 butterfly stages purely in registers
        nvfp4_wht16_bfly(v[0],  v[1]);  nvfp4_wht16_bfly(v[2],  v[3]);
        nvfp4_wht16_bfly(v[4],  v[5]);  nvfp4_wht16_bfly(v[6],  v[7]);
        nvfp4_wht16_bfly(v[8],  v[9]);  nvfp4_wht16_bfly(v[10], v[11]);
        nvfp4_wht16_bfly(v[12], v[13]); nvfp4_wht16_bfly(v[14], v[15]);

        nvfp4_wht16_bfly(v[0],  v[2]);  nvfp4_wht16_bfly(v[1],  v[3]);
        nvfp4_wht16_bfly(v[4],  v[6]);  nvfp4_wht16_bfly(v[5],  v[7]);
        nvfp4_wht16_bfly(v[8],  v[10]); nvfp4_wht16_bfly(v[9],  v[11]);
        nvfp4_wht16_bfly(v[12], v[14]); nvfp4_wht16_bfly(v[13], v[15]);

        nvfp4_wht16_bfly(v[0],  v[4]);  nvfp4_wht16_bfly(v[1],  v[5]);
        nvfp4_wht16_bfly(v[2],  v[6]);  nvfp4_wht16_bfly(v[3],  v[7]);
        nvfp4_wht16_bfly(v[8],  v[12]); nvfp4_wht16_bfly(v[9],  v[13]);
        nvfp4_wht16_bfly(v[10], v[14]); nvfp4_wht16_bfly(v[11], v[15]);

        nvfp4_wht16_bfly(v[0],  v[8]);  nvfp4_wht16_bfly(v[1],  v[9]);
        nvfp4_wht16_bfly(v[2],  v[10]); nvfp4_wht16_bfly(v[3],  v[11]);
        nvfp4_wht16_bfly(v[4],  v[12]); nvfp4_wht16_bfly(v[5],  v[13]);
        nvfp4_wht16_bfly(v[6],  v[14]); nvfp4_wht16_bfly(v[7],  v[15]);

        float peak = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] *= 0.25f;
            peak = fmaxf(peak, fabsf(v[i]));
        }

        const float raw_scale =
            (peak > 0.0f && scale_mult > 0.0f) ? fminf(peak * scale_mult, kNvfp4E4M3Max) : 0.0f;
        const __nv_fp8_e4m3 scale_e4m3(raw_scale);
        scale_byte = scale_e4m3.__x;

        const float inv = (scale_e4m3.__x != 0u)
                              ? (enc_scale / static_cast<float>(scale_e4m3))
                              : 0.0f;
        uint2 packed;
        packed.x = nvfp4_pack_f32x8_u32(
            v[0]  * inv, v[1]  * inv, v[2]  * inv, v[3]  * inv,
            v[4]  * inv, v[5]  * inv, v[6]  * inv, v[7]  * inv);
        packed.y = nvfp4_pack_f32x8_u32(
            v[8]  * inv, v[9]  * inv, v[10] * inv, v[11] * inv,
            v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
        reinterpret_cast<uint2*>(dst_e2m1)[data_blk] = packed;
    } else if (row < rows_pad && k_blk < k_blocks) {
        const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                static_cast<size_t>(k_blk);
        reinterpret_cast<uint2*>(dst_e2m1)[data_blk] = make_uint2(0u, 0u);
    }

    // Coalesce 4 consecutive UE4M3 scale bytes (same row, k_mod4 = 0..3 -> 4-byte aligned in 128x4 tile)
    // into a single 32-bit store -> 4x fewer scale store instructions & LSU transactions (100% bit-exact!)
    const uint32_t s0   = static_cast<uint32_t>(scale_byte);
    const uint32_t s1   = __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s01  = s0 | (s1 << 8);
    const uint32_t s23  = __shfl_xor_sync(0xFFFFFFFFu, s01, 2);
    if ((threadIdx.x & 3) == 0) {
        const size_t off = nvfp4_scale_offset(row, k_blk, k_blocks_padded);
        *reinterpret_cast<uint32_t*>(dst_scales + off) = s01 | (s23 << 16);
    }
}

inline void launch_fused_wht16_to_nvfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_e2m1,
    __nv_fp8_e4m3* dst_scales,
    float* d_global_scale,
    int rows,
    int K,
    cudaStream_t stream,
    float fixed_amax = 256.0f,
    int rows_pad = -1,
    uint32_t* d_amax_u32 = nullptr,
    const uint32_t* d_external_bf16_amax_u32 = nullptr,
    float external_amax_mult = 4.0f) {

    const int eff_pad = (rows_pad >= rows) ? rows_pad : rows;
    const uint32_t* amax_src = nullptr;
    float amax_mult = 1.0f;
    if (d_external_bf16_amax_u32 != nullptr) {
        // Exact orthonormal WHT16 (H_16 / 4) upper bound: ||WHT16(x)||_inf <= 4 * ||x||_inf.
        // Skips cudaMemsetAsync(d_amax_x_) and nvfp4_wht16_bf16_amax_kernel completely!
        amax_src  = d_external_bf16_amax_u32;
        amax_mult = external_amax_mult;
    } else if (d_amax_u32 != nullptr) {
        cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);
        const size_t valid_blks = static_cast<size_t>(rows) * static_cast<size_t>(K >> 4);
        const size_t ctas_amax = (valid_blks + 511ULL) / 512ULL;
        const int grid_amax = static_cast<int>(ctas_amax < 576ULL ? ctas_amax : 576ULL);
        nvfp4_wht16_bf16_amax_kernel<<<grid_amax > 0 ? grid_amax : 1, 256, 0, stream>>>(
            src_bf16, rows, K, d_amax_u32);
        amax_src  = d_amax_u32;
        amax_mult = 1.0f;
    }
    const size_t total_blks = nvfp4_pad128(eff_pad) * nvfp4_pad4(K >> 4);
    const int grid_pack     = static_cast<int>((total_blks + 255ULL) / 256ULL);
    fused_wht16_to_nvfp4_kernel<false><<<grid_pack > 0 ? grid_pack : 1, 256, 0, stream>>>(
        src_bf16, dst_e2m1, dst_scales, d_global_scale, rows, eff_pad, K, 0.0f, fixed_amax, amax_src, amax_mult);
}

inline void launch_fused_clamped_relu2_wht16_to_nvfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_e2m1,
    __nv_fp8_e4m3* dst_scales,
    float* d_global_scale,
    int rows,
    int K,
    float clamp_scale,
    cudaStream_t stream,
    int rows_pad = -1) {

    const int eff_pad = (rows_pad >= rows) ? rows_pad : rows;
    const size_t total_blks = nvfp4_pad128(eff_pad) * nvfp4_pad4(K >> 4);
    const int grid_pack     = static_cast<int>((total_blks + 255ULL) / 256ULL);
    fused_wht16_to_nvfp4_kernel<true><<<grid_pack > 0 ? grid_pack : 1, 256, 0, stream>>>(
        src_bf16, dst_e2m1, dst_scales, d_global_scale, rows, eff_pad, K, clamp_scale, 0.0f);
}

// Bent-WHT-64 Rotated BF16 -> NVFP4 (for rotated-domain Q3_NL-g64 / Q2_NL-g64 weights!)
// 1 warp (32 lanes) = 1 64-element WHT group = 4 consecutive 16-element NVFP4 blocks
// (8 lanes per NVFP4 block -> 3 XOR shuffles for block peak, 32-byte coalesced E2M1 store).
__global__ void __launch_bounds__(256) pack_wht64_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale,
    int rows,
    int K,
    int rows_pad = -1) {

    const float amax         = __uint_as_float(*d_amax_u32);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int eff_pad      = (rows_pad >= rows) ? rows_pad : rows;
    const int k_groups64   = K >> 6;
    const int k_blocks     = K >> 4; // already multiple of 4 since K % 64 == 0
    const int rows_padded  = static_cast<int>(nvfp4_pad128(eff_pad));
    const size_t tot_grps  = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_groups64);

    const size_t warp_idx  = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane         = threadIdx.x & 31;
    if (warp_idx >= tot_grps) return;

    const int row      = static_cast<int>(warp_idx / static_cast<size_t>(k_groups64));
    const int kg       = static_cast<int>(warp_idx - static_cast<size_t>(row) * static_cast<size_t>(k_groups64));
    const int sub      = lane >> 3; // 0..3 -> NVFP4 block within 64-elem group
    const int sub_lane = lane & 7;  // 0..7 -> pair within 16-elem block
    const int k_blk    = kg * 4 + sub;

    if (row >= rows) {
        if (sub_lane == 0) {
            dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks)] = __nv_fp8_e4m3(0.0f);
        }
        if (row < eff_pad) {
            dst_e2m1[warp_idx * 32 + static_cast<size_t>(lane)] = 0u;
        }
        return;
    }

    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
        src_bf16 + warp_idx * 64 + static_cast<size_t>(lane) * 2);
    float2 f2 = __bfloat1622float2(b2);
    chonk::kernels::wht64_bent_fwd_warp(f2.x, f2.y, lane);

    // 8-lane sub-warp peak reduction
    float peak = fmaxf(fabsf(f2.x), fabsf(f2.y));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));

    const float raw_scale =
        (peak > 0.0f && scale_mult > 0.0f) ? fminf(peak * scale_mult, kNvfp4E4M3Max) : 0.0f;
    const __nv_fp8_e4m3 scale_e4m3(raw_scale);
    if (sub_lane == 0) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks)] = scale_e4m3;
    }

    const float inv = (scale_e4m3.__x != 0u)
                          ? (enc_scale / static_cast<float>(scale_e4m3))
                          : 0.0f;
    dst_e2m1[warp_idx * 32 + static_cast<size_t>(lane)] =
        nvfp4_pack_f32x2(f2.x * inv, f2.y * inv);
}

inline void launch_pack_wht64_bf16_to_nvfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_e2m1,
    __nv_fp8_e4m3* dst_scales,
    uint32_t* d_amax_u32,
    float* d_global_scale,
    int rows,
    int K,
    cudaStream_t stream,
    int rows_pad = -1) {

    const int eff_pad = (rows_pad >= rows) ? rows_pad : rows;
    const size_t total_groups = (static_cast<size_t>(rows) * static_cast<size_t>(K)) >> 6;
    cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);

    const size_t ctas_amax = (total_groups + 7ULL) >> 3;
    const int grid_amax    = static_cast<int>(ctas_amax < 192ULL ? ctas_amax : 192ULL);
    nvfp4_wht64_bf16_amax_kernel<<<grid_amax > 0 ? grid_amax : 1, 256, 0, stream>>>(
        src_bf16, total_groups, d_amax_u32);

    const size_t total_groups_padded = nvfp4_pad128(eff_pad) * static_cast<size_t>(K >> 6);
    const int grid_pack              = static_cast<int>((total_groups_padded + 7ULL) >> 3);
    pack_wht64_bf16_to_nvfp4_kernel<<<grid_pack > 0 ? grid_pack : 1, 256, 0, stream>>>(
        src_bf16, dst_e2m1, dst_scales, d_amax_u32, d_global_scale, rows, K, eff_pad);
}

// ============================================================================
// 5. Direct On-The-Fly Weight -> NVFP4 Dequant-and-Pack Kernels
//    Zero intermediate BF16 buffers! Every kernel writes 64-bit coalesced E2M1
//    + 128x4 swizzled UE4M3 scales + zero-padded tail rows [N, pad128(N)).
// ============================================================================

// --- 5a. MXFP8 (F8_E4M3 + UE8M0 block-32) -> NVFP4 ---
// Each 32-weight MXFP8 block maps to 2 consecutive 16-element NVFP4 blocks.
// Global scale S_W = e_max / 6.0f guarantees (e / e_max) * peak_fp8 <= 448.0f!
__global__ void __launch_bounds__(256) dequant_mxfp8_to_nvfp4_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_max_e8m0_u32,
    float* __restrict__ d_global_scale,
    int N,
    int K) {

    const uint32_t max_e8m0 = min(*d_max_e8m0_u32, 254u);
    const float e_max       = (max_e8m0 == 0u) ? 0.0f
                                               : chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>(max_e8m0));
    const float global_scale = (e_max > 0.0f) ? (e_max * (1.0f / kNvfp4E2M1Max)) : 1.0f;
    const float inv_e_max    = (e_max > 0.0f) ? (1.0f / e_max) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(N));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= N || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const size_t blk32 = data_blk >> 1;
    const float e_rel  = chonk::kernels::ue8m0_to_f32(__ldg(S_ue8m0 + blk32)) * inv_e_max;

    const uint4 src = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(W_fp8) + data_blk);
    const float2 f0 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.x & 0xFFFFu));
    const float2 f1 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.x >> 16));
    const float2 f2 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.y & 0xFFFFu));
    const float2 f3 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.y >> 16));
    const float2 f4 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.z & 0xFFFFu));
    const float2 f5 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.z >> 16));
    const float2 f6 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.w & 0xFFFFu));
    const float2 f7 = chonk::kernels::unpack_fp8x2(static_cast<uint16_t>(src.w >> 16));

    // Values in normalized unit domain: w_j = v_j / e_blk -> true v_j = (e_rel * e_max) * w_j
    // With S_W = e_max / 6.0f:
    //   raw_scale = e_rel * peak_w  in [0, 448.0f]
    //   inv_w     = (6.0f * e_rel) / float(scale_e4m3)
    float w[16] = {
        f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
        f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y
    };
    nvfp4_pack_f32x16_block(
        w, e_rel, kNvfp4E2M1Max * e_rel, row, k_blk, k_blocks_padded, data_blk, dst_e2m1, dst_scales);
}

// --- 5b. INT4-g32 (LOP3 packed + __half2 SM) -> NVFP4 ---
__global__ void __launch_bounds__(256) dequant_int4_g32_to_nvfp4_kernel(
    const uint8_t* __restrict__ W_int4,
    const __half2* __restrict__ SM_g32,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale,
    int N,
    int K) {

    const float amax         = __uint_as_float(*d_amax_u32);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(N));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= N || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const size_t blk32 = data_blk >> 1;
    const float2 sm    = __half22float2(__ldg(SM_g32 + blk32));
    const float sc     = sm.x;
    const float mn     = sm.y;
    const uint2 words  = __ldg(reinterpret_cast<const uint2*>(W_int4) + data_blk);

    auto dq = [sc, mn](uint32_t q) -> float {
        return fmaf(static_cast<float>(q), sc, mn);
    };

    float v[16];
    v[0]  = dq((words.x >>  0) & 0xFu);
    v[1]  = dq((words.x >> 16) & 0xFu);
    v[2]  = dq((words.x >>  4) & 0xFu);
    v[3]  = dq((words.x >> 20) & 0xFu);
    v[4]  = dq((words.x >>  8) & 0xFu);
    v[5]  = dq((words.x >> 24) & 0xFu);
    v[6]  = dq((words.x >> 12) & 0xFu);
    v[7]  = dq((words.x >> 28) & 0xFu);
    v[8]  = dq((words.y >>  0) & 0xFu);
    v[9]  = dq((words.y >> 16) & 0xFu);
    v[10] = dq((words.y >>  4) & 0xFu);
    v[11] = dq((words.y >> 20) & 0xFu);
    v[12] = dq((words.y >>  8) & 0xFu);
    v[13] = dq((words.y >> 24) & 0xFu);
    v[14] = dq((words.y >> 12) & 0xFu);
    v[15] = dq((words.y >> 28) & 0xFu);

    nvfp4_pack_f32x16_block(
        v, scale_mult, enc_scale, row, k_blk, k_blocks_padded, data_blk, dst_e2m1, dst_scales);
}

// --- 5c. W3-g32 (16B uint4 packed + embedded __half2 SM) -> NVFP4 ---
__global__ void __launch_bounds__(256) dequant_w3_g32_to_nvfp4_kernel(
    const uint4* __restrict__ W_w3,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale,
    int N,
    int K) {

    const float amax         = __uint_as_float(*d_amax_u32);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(N));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= N || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const size_t blk32 = data_blk >> 1;
    const int lane2    = static_cast<int>(data_blk & 1ULL);

    const uint4 wp  = chonk::kernels::ld_nc_u4(W_w3 + blk32);
    const float2 sm = __half22float2(*reinterpret_cast<const __half2*>(&wp.w));
    const float sc  = sm.x;
    const float mn  = sm.y;

    auto dq = [sc, mn](uint32_t q) -> float {
        return fmaf(static_cast<float>(q), sc, mn);
    };

    float v[16];
    if (lane2 == 0) {
        v[0]  = dq((wp.x >>  0) & 7u);
        v[1]  = dq((wp.x >> 16) & 7u);
        v[2]  = dq((wp.x >>  3) & 7u);
        v[3]  = dq((wp.x >> 19) & 7u);
        v[4]  = dq((wp.x >>  6) & 7u);
        v[5]  = dq((wp.x >> 22) & 7u);
        v[6]  = dq((wp.x >>  9) & 7u);
        v[7]  = dq((wp.x >> 25) & 7u);
        v[8]  = dq((wp.x >> 12) & 7u);
        v[9]  = dq((wp.x >> 28) & 7u);
        v[10] = dq((wp.y >>  0) & 7u);
        v[11] = dq((wp.y >> 16) & 7u);
        v[12] = dq((wp.y >>  3) & 7u);
        v[13] = dq((wp.y >> 19) & 7u);
        v[14] = dq((wp.y >>  6) & 7u);
        v[15] = dq((wp.y >> 22) & 7u);
    } else {
        v[0]  = dq((wp.y >>  9) & 7u);
        v[1]  = dq((wp.y >> 25) & 7u);
        v[2]  = dq((wp.y >> 12) & 7u);
        v[3]  = dq((wp.y >> 28) & 7u);
        v[4]  = dq((wp.z >>  0) & 7u);
        v[5]  = dq((wp.z >> 16) & 7u);
        v[6]  = dq((wp.z >>  3) & 7u);
        v[7]  = dq((wp.z >> 19) & 7u);
        v[8]  = dq((wp.z >>  6) & 7u);
        v[9]  = dq((wp.z >> 22) & 7u);
        v[10] = dq((wp.z >>  9) & 7u);
        v[11] = dq((wp.z >> 25) & 7u);
        v[12] = dq((wp.z >> 12) & 7u);
        v[13] = dq((wp.z >> 28) & 7u);
        const uint32_t q30 = ((wp.x >> 15) & 1u) | (((wp.y >> 15) & 1u) << 1) | (((wp.z >> 15) & 1u) << 2);
        const uint32_t q31 = ((wp.x >> 31) & 1u) | (((wp.y >> 31) & 1u) << 1) | (((wp.z >> 31) & 1u) << 2);
        v[14] = dq(q30);
        v[15] = dq(q31);
    }

    nvfp4_pack_f32x16_block(
        v, scale_mult, enc_scale, row, k_blk, k_blocks_padded, data_blk, dst_e2m1, dst_scales);
}

// --- 5d. MXFP4 (E2M1 + UE8M0 block-32) -> NVFP4 (ZERO Requantization Error!) ---
// Since W_mxfp4 nibbles are ALREADY native E2M1 in identical nibble order:
//   Set global scale S_W = e_max / 256.0f (exact power of 2!).
//   Then s_b = 256.0f * (e_blk / e_max) is a BIT-EXACT power of 2 in UE4M3 across
//   17 powers of 2 ([2^8 .. 2^-9]) and E2M1 nibbles are copied verbatim via uint2!
__global__ void __launch_bounds__(256) dequant_mxfp4_to_nvfp4_kernel(
    const uint8_t* __restrict__ W_mxfp4,
    const uint8_t* __restrict__ S_ue8m0,
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_max_e8m0_u32,
    float* __restrict__ d_global_scale,
    int N,
    int K) {

    const uint32_t max_e8m0 = min(*d_max_e8m0_u32, 254u);
    const float e_max       = (max_e8m0 == 0u) ? 0.0f
                                               : chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>(max_e8m0));
    const float global_scale = (e_max > 0.0f) ? (e_max * (1.0f / 256.0f)) : 1.0f;
    const float scale_mult   = (e_max > 0.0f) ? (256.0f / e_max) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    const int rows_padded     = static_cast<int>(nvfp4_pad128(N));
    const size_t total_blks   = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks_padded);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));

    if (row >= N || k_blk >= k_blocks) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk);
    const size_t blk32 = data_blk >> 1;
    const float e_blk  = chonk::kernels::ue8m0_to_f32(__ldg(S_ue8m0 + blk32));
    const float s_raw  = (e_blk > 0.0f && scale_mult > 0.0f) ? fminf(e_blk * scale_mult, 256.0f) : 0.0f;

    dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks_padded)] = __nv_fp8_e4m3(s_raw);
    reinterpret_cast<uint2*>(dst_e2m1)[data_blk] =
        __ldg(reinterpret_cast<const uint2*>(W_mxfp4) + data_blk);
}

// --- 5e. Bent-WHT-64 Q3_NL-g64 & Q2_NL-g64 -> Rotated-Domain NVFP4 ---
// Each 64-weight group = 4 threads = 4 consecutive 16-element NVFP4 blocks!
// Exact orthogonality of Bent-WHT-64 guarantees X_rot_nvfp4 @ W_rot_nvfp4^T == X @ W^T.
template <bool IS_Q3>
__global__ void __launch_bounds__(256) dequant_qnl_g64_rot_to_nvfp4_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // [N, K/8] (unused when !IS_Q3)
    const __half*  __restrict__ S_h,   // [N, K/64]
    uint8_t* __restrict__ dst_e2m1,
    __nv_fp8_e4m3* __restrict__ dst_scales,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale,
    int N,
    int K) {

    const float amax         = __uint_as_float(*d_amax_u32);
    const float global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4GlobalDiv)) : 1.0f;
    const float scale_mult   = (amax > 0.0f) ? (kNvfp4E4M3Max / amax) : 0.0f;
    const float enc_scale    = (amax > 0.0f) ? (kNvfp4GlobalDiv / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_global_scale != nullptr) {
        *d_global_scale = global_scale;
    }

    const int k_blocks      = K >> 4; // multiple of 4 since K % 64 == 0
    const int rows_padded   = static_cast<int>(nvfp4_pad128(N));
    const size_t total_blks = static_cast<size_t>(rows_padded) * static_cast<size_t>(k_blocks);

    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const int row   = static_cast<int>(blk / static_cast<size_t>(k_blocks));
    const int k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks));

    if (row >= N) {
        dst_scales[nvfp4_scale_offset(row, k_blk, k_blocks)] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const size_t g = blk >> 2;
    const int w    = static_cast<int>(blk & 3ULL); // 0..3 -> 16-elem slice inside 64-elem group

    const float s_grp      = __half2float(__ldg(S_h + g));
    const uint32_t mw_full = __ldg(reinterpret_cast<const uint32_t*>(W_mag) + g * 4 + w);
    uint32_t sw_raw        = 0u;
    if constexpr (IS_Q3) {
        sw_raw = __ldg(reinterpret_cast<const uint32_t*>(W_sgn) + g * 2 + (w >> 1));
    }

    __half2 p[8];
    if constexpr (IS_Q3) {
        const uint32_t sw_lo = sw_raw << ((w & 1) ? 4 : 12);
        const uint32_t sw_hi = sw_raw << ((w & 1) ? 0 : 8);
        const uint32_t mw0   = mw_full;
        const uint32_t mw1   = mw_full >> 16;
        p[0] = chonk::kernels::unpack_q3nl_pair_h2(mw0,      sw_lo << 3);
        p[1] = chonk::kernels::unpack_q3nl_pair_h2(mw0 >> 2, sw_lo << 2);
        p[2] = chonk::kernels::unpack_q3nl_pair_h2(mw0 >> 4, sw_lo << 1);
        p[3] = chonk::kernels::unpack_q3nl_pair_h2(mw0 >> 6, sw_lo     );
        p[4] = chonk::kernels::unpack_q3nl_pair_h2(mw1,      sw_hi << 3);
        p[5] = chonk::kernels::unpack_q3nl_pair_h2(mw1 >> 2, sw_hi << 2);
        p[6] = chonk::kernels::unpack_q3nl_pair_h2(mw1 >> 4, sw_hi << 1);
        p[7] = chonk::kernels::unpack_q3nl_pair_h2(mw1 >> 6, sw_hi     );
    } else {
        (void)W_sgn;
        (void)sw_raw;
        const uint32_t mw0 = mw_full;
        const uint32_t mw1 = mw_full >> 16;
        p[0] = chonk::kernels::unpack_q2nl_pair_h2(mw0     );
        p[1] = chonk::kernels::unpack_q2nl_pair_h2(mw0 >> 2);
        p[2] = chonk::kernels::unpack_q2nl_pair_h2(mw0 >> 4);
        p[3] = chonk::kernels::unpack_q2nl_pair_h2(mw0 >> 6);
        p[4] = chonk::kernels::unpack_q2nl_pair_h2(mw1     );
        p[5] = chonk::kernels::unpack_q2nl_pair_h2(mw1 >> 2);
        p[6] = chonk::kernels::unpack_q2nl_pair_h2(mw1 >> 4);
        p[7] = chonk::kernels::unpack_q2nl_pair_h2(mw1 >> 6);
    }

    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __half22float2(p[i]);
        v[i * 2 + 0] = f.x * s_grp;
        v[i * 2 + 1] = f.y * s_grp;
    }

    nvfp4_pack_f32x16_block(
        v, scale_mult, enc_scale, row, k_blk, k_blocks, blk, dst_e2m1, dst_scales);
}

// ============================================================================
// 6. Self-Contained `CublasLtNvfp4Context` (Zero Per-Call Allocation!)
//    Computes row-major Y_bf16[M, N] = X_bf16[M, K] @ W[N, K]^T via Blackwell
//    native NVFP4 W4A4 Tensor Cores:
//      `cublasLtMatmul` (CUDA_R_4F_E2M1 x CUDA_R_4F_E2M1 -> CUDA_R_16BF,
//                        CUBLAS_COMPUTE_32F, VEC16_UE4M3 block scales,
//                        CUBLASLT_POINTER_MODE_DEVICE alpha = S_W * S_X, beta = 0)
// ============================================================================
class CublasLtNvfp4Context {
public:
    CublasLtNvfp4Context() = default;
    ~CublasLtNvfp4Context() { destroy(); }

    CublasLtNvfp4Context(const CublasLtNvfp4Context&) = delete;
    CublasLtNvfp4Context& operator=(const CublasLtNvfp4Context&) = delete;

    bool init(int max_w_rows = kNvfp4DefaultMaxW_N,
              int max_w_k    = kNvfp4DefaultMaxW_K,
              int max_x_rows = kNvfp4DefaultMaxX_M,
              int max_x_k    = kNvfp4DefaultMaxX_K,
              size_t workspace_bytes = kNvfp4DefaultWorkspace) {
        if (initialized_) return true;
        if (cublasLtCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
            handle_ = nullptr;
            return false;
        }
        workspace_bytes_ = workspace_bytes;
        if (cudaMalloc(&d_workspace_, workspace_bytes_) != cudaSuccess) {
            destroy();
            return false;
        }
        // Single 128-byte aligned control slab:
        //   [0]:  float    d_alpha_    (= (*d_scale_w) * (*d_scale_x))
        //   [16]: float    d_beta_     (constant 0.0f, zero-initialized once)
        //   [32]: float    d_scale_w_  (global FP32 scale for internal W scratch)
        //   [48]: float    d_scale_x_  (global FP32 scale for internal X scratch)
        //   [64]: uint32_t d_amax_w_   (amax/max_e8m0 reduction slot for W)
        //   [80]: uint32_t d_amax_x_   (amax reduction slot for X)
        if (cudaMalloc(&d_ctrl_slab_, 128) != cudaSuccess) {
            destroy();
            return false;
        }
        if (cudaMemset(d_ctrl_slab_, 0, 128) != cudaSuccess) {
            destroy();
            return false;
        }
        d_alpha_   = reinterpret_cast<float*>(d_ctrl_slab_ + 0);
        d_beta_    = reinterpret_cast<float*>(d_ctrl_slab_ + 16);
        d_scale_w_ = reinterpret_cast<float*>(d_ctrl_slab_ + 32);
        d_scale_x_ = reinterpret_cast<float*>(d_ctrl_slab_ + 48);
        d_amax_w_  = reinterpret_cast<uint32_t*>(d_ctrl_slab_ + 64);
        d_amax_x_  = reinterpret_cast<uint32_t*>(d_ctrl_slab_ + 80);

        if (max_w_rows > 0 && max_w_k > 0 && !ensure_w_cap(max_w_rows, max_w_k)) {
            destroy();
            return false;
        }
        if (max_x_rows > 0 && max_x_k > 0 && !ensure_x_cap(max_x_rows, max_x_k)) {
            destroy();
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (cudaEventCreate(&autotune_ev_[i]) != cudaSuccess) {
                autotune_ev_[i] = nullptr;
            }
        }
        clocks_warmed_ = false;
        initialized_ = true;
        return true;
    }

    void destroy() {
        for (int i = 0; i < 4; ++i) {
            if (autotune_ev_[i]) {
                cudaEventDestroy(autotune_ev_[i]);
                autotune_ev_[i] = nullptr;
            }
        }
        clocks_warmed_ = false;
        for (auto& kv : plan_cache_) {
            CachedPlan& p = kv.second;
            if (p.a_desc)  cublasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc)  cublasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc)  cublasLtMatrixLayoutDestroy(p.c_desc);
            if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        }
        plan_cache_.clear();
        algo_cache_.clear();
        if (d_w_e2m1_)    { cudaFree(d_w_e2m1_);    d_w_e2m1_ = nullptr; }
        if (d_w_scales_)  { cudaFree(d_w_scales_);  d_w_scales_ = nullptr; }
        if (d_x_e2m1_)    { cudaFree(d_x_e2m1_);    d_x_e2m1_ = nullptr; }
        if (d_x_scales_)  { cudaFree(d_x_scales_);  d_x_scales_ = nullptr; }
        if (d_ctrl_slab_) { cudaFree(d_ctrl_slab_); d_ctrl_slab_ = nullptr; }
        if (d_workspace_) { cudaFree(d_workspace_); d_workspace_ = nullptr; }
        if (handle_)      { cublasLtDestroy(handle_); handle_ = nullptr; }
        d_alpha_ = nullptr; d_beta_ = nullptr;
        d_scale_w_ = nullptr; d_scale_x_ = nullptr;
        d_amax_w_ = nullptr; d_amax_x_ = nullptr;
        w_data_cap_ = 0; w_scale_cap_ = 0;
        x_data_cap_ = 0; x_scale_cap_ = 0;
        workspace_bytes_ = 0;
        initialized_ = false;
    }

    bool is_initialized() const { return initialized_; }

    // Blackwell SM121a/SM120a NVFP4 TN Tensor Core alignment & scratch bounds guard
    bool can_run(int M, int N, int K) const {
        return initialized_ &&
               M >= 32 && N >= 16 && K >= 64 &&
               N <= kNvfp4MaxN && K <= kNvfp4MaxK &&
               ((M & 15) == 0) && ((N & 15) == 0) && ((K & 63) == 0);
    }

    bool ensure_w_cap(int N, int K) {
        const size_t need_data  = nvfp4_data_bytes(N, K);
        const size_t need_scale = nvfp4_scale_bytes(N, K);
        if (need_data > w_data_cap_) {
            if (d_w_e2m1_) { cudaFree(d_w_e2m1_); d_w_e2m1_ = nullptr; w_data_cap_ = 0; }
            if (cudaMalloc(&d_w_e2m1_, need_data) != cudaSuccess) return false;
            w_data_cap_ = need_data;
        }
        if (need_scale > w_scale_cap_) {
            if (d_w_scales_) { cudaFree(d_w_scales_); d_w_scales_ = nullptr; w_scale_cap_ = 0; }
            if (cudaMalloc(&d_w_scales_, need_scale) != cudaSuccess) return false;
            w_scale_cap_ = need_scale;
            for (auto& kv : plan_cache_) kv.second.bound_scale_a = nullptr;
        }
        return true;
    }

    bool ensure_x_cap(int M, int K) {
        const size_t need_data  = nvfp4_data_bytes(M, K);
        const size_t need_scale = nvfp4_scale_bytes(M, K);
        if (need_data > x_data_cap_) {
            if (d_x_e2m1_) { cudaFree(d_x_e2m1_); d_x_e2m1_ = nullptr; x_data_cap_ = 0; }
            if (cudaMalloc(&d_x_e2m1_, need_data) != cudaSuccess) return false;
            x_data_cap_ = need_data;
        }
        if (need_scale > x_scale_cap_) {
            if (d_x_scales_) { cudaFree(d_x_scales_); d_x_scales_ = nullptr; x_scale_cap_ = 0; }
            if (cudaMalloc(&d_x_scales_, need_scale) != cudaSuccess) return false;
            x_scale_cap_ = need_scale;
            for (auto& kv : plan_cache_) kv.second.bound_scale_b = nullptr;
        }
        return true;
    }

    // Accessors for direct testing / activation reuse across sibling projections
    uint8_t*       d_w_e2m1()   const { return d_w_e2m1_; }
    __nv_fp8_e4m3* d_w_scales() const { return d_w_scales_; }
    float*         d_scale_w()  const { return d_scale_w_; }
    uint8_t*       d_x_e2m1()   const { return d_x_e2m1_; }
    __nv_fp8_e4m3* d_x_scales() const { return d_x_scales_; }
    float*         d_scale_x()  const { return d_scale_x_; }

    // ------------------------------------------------------------------------
    // Activation Packing (X_bf16 [M, K] -> internal NVFP4 scratch)
    //   Optional M_pad >= M pads tail rows [M..M_pad) with zeros while computing
    //   exact amax over ONLY valid rows [0..M) so non-multiple-of-16 prompts
    //   (e.g. 15,461 / 13,413) stay 100% on native NVFP4 Tensor Cores!
    // ------------------------------------------------------------------------
    void pack_x_bf16(const __nv_bfloat16* X_bf16, int M, int K, cudaStream_t stream, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        ensure_x_cap(eff_pad, K);
        launch_pack_bf16_to_nvfp4(
            X_bf16, d_x_e2m1_, d_x_scales_, d_amax_x_, d_scale_x_, M, K, stream, eff_pad);
    }

    void pack_x_wht64_bf16(const __nv_bfloat16* X_bf16, int M, int K, cudaStream_t stream, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        ensure_x_cap(eff_pad, K);
        launch_pack_wht64_bf16_to_nvfp4(
            X_bf16, d_x_e2m1_, d_x_scales_, d_amax_x_, d_scale_x_, M, K, stream, eff_pad);
    }

    // V9 Fused WHT16 -> NVFP4 with exact dynamic post-WHT16 amax (preserves full E4M3 dynamic range, +4% LCB!)
    // Optional `d_external_bf16_amax_u32` (pre-WHT16 BF16 absmax as uint32) bypasses the amax pass completely
    // using the exact orthonormal WHT16 bound `4.0f * ||x||_inf`.
    void pack_x_wht16_fused(
        const __nv_bfloat16* X_bf16, int M_valid, int M_pad, int K, cudaStream_t stream,
        float fixed_amax = 256.0f,
        const uint32_t* d_external_bf16_amax_u32 = nullptr,
        float external_amax_mult = 4.0f) {
        const int eff_pad = (M_pad >= M_valid) ? M_pad : M_valid;
        ensure_x_cap(eff_pad, K);
        launch_fused_wht16_to_nvfp4(
            X_bf16, d_x_e2m1_, d_x_scales_, d_scale_x_, M_valid, K, stream,
            fixed_amax, eff_pad, d_amax_x_, d_external_bf16_amax_u32, external_amax_mult);
    }

    void pack_x_wht16_fused_bf16(
        const __nv_bfloat16* X_bf16, int M_valid, int M_pad, int K, cudaStream_t stream,
        float fixed_amax = 256.0f,
        const uint32_t* d_external_bf16_amax_u32 = nullptr,
        float external_amax_mult = 4.0f) {
        pack_x_wht16_fused(X_bf16, M_valid, M_pad, K, stream, fixed_amax, d_external_bf16_amax_u32, external_amax_mult);
    }

    // V9 Single-Pass Fused ClampedReLU2 + WHT16 -> NVFP4 (analytical 4*S^2 bound, zero amax pass!)
    void pack_x_clamped_relu2_wht16_fused(
        const __nv_bfloat16* raw_mid_bf16, int M_valid, int M_pad, int K,
        float clamp_scale, cudaStream_t stream) {
        const int eff_pad = (M_pad >= M_valid) ? M_pad : M_valid;
        ensure_x_cap(eff_pad, K);
        launch_fused_clamped_relu2_wht16_to_nvfp4(
            raw_mid_bf16, d_x_e2m1_, d_x_scales_, d_scale_x_, M_valid, K, clamp_scale, stream, eff_pad);
    }

    void set_autotune_enabled(bool enabled) { autotune_enabled_ = enabled; }
    bool autotune_enabled() const { return autotune_enabled_; }

    // Pre-tune the 6 canonical M=4096 trunk prefill shapes ONCE at startup with settled GPU clocks
    // and median-of-3 selection -> eliminates BOTH the +276 ms Run-1 cold autotune spike AND
    // boot-to-boot (+93 ms) algorithm variance on 32x GDP / 28x Shared / 4x Dense!
    // Pass `y_scratch` (e.g. d_gdp_qkvz_, >= 4096*18432 BF16) for zero extra allocation, or nullptr.
    void prewarm_common_shapes(
        cudaStream_t stream,
        __nv_bfloat16* y_scratch = nullptr,
        size_t y_scratch_elems = 0) {
        if (!initialized_ || !autotune_enabled_) return;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess ||
            cap_st != cudaStreamCaptureStatusNone) {
            return;
        }
        static constexpr struct { int M, N, K, ldc; } kShapes[] = {
            {4096,  9216,  3072, 18432}, // 32x GDP wqkv_gate (2-split)
            {4096,  3072,  6144,  3072}, // 24x GDP wo (WHT16_NVFP4)
            {4096,  4096,  3072,  4096}, // 28x Shared w1
            {4096,  3072,  4096,  3072}, // 28x Shared w2
            {4096, 12288,  3072, 12288}, // 4x Dense w1
            {4096,  3072, 12288,  3072}, // 4x Dense w2
        };
        if (!ensure_w_cap(18432, 3072) || !ensure_w_cap(3072, 12288) || !ensure_x_cap(4096, 12288)) {
            return;
        }
        const size_t need_y = 4096ULL * 18432ULL;
        __nv_bfloat16* d_y_tmp = nullptr;
        __nv_bfloat16* y_ptr = y_scratch;
        if (!y_ptr || y_scratch_elems < need_y) {
            if (cudaMalloc(&d_y_tmp, need_y * sizeof(__nv_bfloat16)) != cudaSuccess) {
                return;
            }
            y_ptr = d_y_tmp;
        }
        // Populate non-zero finite E2M1 (0x22 = +1.0), UE4M3 (0x38 = +1.0) & d_alpha_ = 1.0f
        // so epilogue writes realistic finite BF16 values during boost-clock autotuning!
        static constexpr float kAlphaOne = 1.0f;
        cudaMemcpyAsync(d_alpha_, &kAlphaOne, sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(d_w_e2m1_,   0x22, w_data_cap_,  stream);
        cudaMemsetAsync(d_w_scales_, 0x38, w_scale_cap_, stream);
        cudaMemsetAsync(d_x_e2m1_,   0x22, nvfp4_data_bytes(4096, 12288),  stream);
        cudaMemsetAsync(d_x_scales_, 0x38, nvfp4_scale_bytes(4096, 12288), stream);
        for (const auto& s : kShapes) {
            (void)get_or_create_plan(
                s.M, s.N, s.K, s.ldc,
                d_w_scales_, d_x_scales_,
                d_w_e2m1_, d_x_e2m1_, y_ptr, stream);
        }
        if (d_y_tmp) {
            cudaStreamSynchronize(stream);
            cudaFree(d_y_tmp);
        }
    }

    // ------------------------------------------------------------------------
    // Pre-Pack Weight APIs -> `Nvfp4PackedWeight` (Zero Prefill Weight Overhead!)
    // If `out` pointers are null, automatically allocates a single 256B-aligned slab
    // (free later via `nvfp4_free_packed_weight(out)`).
    // ------------------------------------------------------------------------
    void pack_weight_bf16(
        const __nv_bfloat16* W_bf16, int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = false;
        launch_pack_bf16_to_nvfp4(
            W_bf16, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), d_amax_w_, out.d_global_scale, N, K, stream);
    }

    void pack_weight_mxfp8(
        const uint8_t* W_fp8, const uint8_t* S_ue8m0,
        int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = false;
        launch_dequant_mxfp8_to_nvfp4(
            W_fp8, S_ue8m0, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    void pack_weight_int4_g32(
        const uint8_t* W_int4, const __half2* SM_g32,
        int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = false;
        launch_dequant_int4_g32_to_nvfp4(
            W_int4, SM_g32, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    void pack_weight_w3_g32(
        const uint4* W_w3, int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = false;
        launch_dequant_w3_g32_to_nvfp4(
            W_w3, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    void pack_weight_mxfp4(
        const uint8_t* W_mxfp4, const uint8_t* S_ue8m0,
        int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = false;
        launch_dequant_mxfp4_to_nvfp4(
            W_mxfp4, S_ue8m0, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    void pack_weight_q3nl_g64(
        const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
        int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = true;
        launch_dequant_qnl_g64_to_nvfp4<true>(
            W_mag, W_sgn, S_q3, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    void pack_weight_q2nl_g64(
        const uint8_t* W_q2, const __half* S_q2,
        int N, int K, Nvfp4PackedWeight& out, cudaStream_t stream) {
        if (!ensure_packed_out(N, K, out)) return;
        out.is_rotated = true;
        launch_dequant_qnl_g64_to_nvfp4<false>(
            W_q2, nullptr, S_q2, out.w_e2m1, reinterpret_cast<__nv_fp8_e4m3*>(out.s_ue4m3), out.d_global_scale, N, K, stream);
    }

    // ------------------------------------------------------------------------
    // On-The-Fly Weight Unpack into Internal Reusable NVFP4 Scratch
    // ------------------------------------------------------------------------
    void unpack_w_bf16(const __nv_bfloat16* W_bf16, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_pack_bf16_to_nvfp4(
            W_bf16, d_w_e2m1_, d_w_scales_, d_amax_w_, d_scale_w_, N, K, stream);
    }

    void unpack_w_mxfp8(
        const uint8_t* W_fp8, const uint8_t* S_ue8m0, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_mxfp8_to_nvfp4(
            W_fp8, S_ue8m0, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    void unpack_w_int4_g32(
        const uint8_t* W_int4, const __half2* SM_g32, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_int4_g32_to_nvfp4(
            W_int4, SM_g32, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    void unpack_w_w3_g32(const uint4* W_w3, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_w3_g32_to_nvfp4(W_w3, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    void unpack_w_mxfp4(
        const uint8_t* W_mxfp4, const uint8_t* S_ue8m0, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_mxfp4_to_nvfp4(
            W_mxfp4, S_ue8m0, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    void unpack_w_q3nl_g64(
        const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
        int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_qnl_g64_to_nvfp4<true>(
            W_mag, W_sgn, S_q3, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    void unpack_w_q2nl_g64(
        const uint8_t* W_q2, const __half* S_q2, int N, int K, cudaStream_t stream) {
        ensure_w_cap(N, K);
        launch_dequant_qnl_g64_to_nvfp4<false>(
            W_q2, nullptr, S_q2, d_w_e2m1_, d_w_scales_, d_scale_w_, N, K, stream);
    }

    // ------------------------------------------------------------------------
    // Core Native NVFP4 `cublasLtMatmul` Execution (Zero Per-Call Allocation!)
    //   Row-major Y_bf16[M, N] = X_nvfp4[M, K] @ W_nvfp4[N, K]^T
    //   Device-mode alpha = (*d_scale_w) * (*d_scale_x), beta = 0.0f
    //   V9: Autotunes heurs[0..min(7, ret-1)] on first encounter (outside graph capture)
    //       AND automatically splits N=18432, K=3072 into 2x9216 (M<=4096) or 3x6144 (M>4096)
    //       to eliminate the T=7680/8192 84 TF/s cublasLt heuristic cliff (~300 TF/s)!
    // ------------------------------------------------------------------------
    cublasStatus_t matmul_nvfp4_to_bf16(
        const uint8_t* W_e2m1, const __nv_fp8_e4m3* W_scales, const float* d_scale_w,
        const uint8_t* X_e2m1, const __nv_fp8_e4m3* X_scales, const float* d_scale_x,
        __nv_bfloat16* Y_bf16,
        int M, int N, int K,
        cudaStream_t stream) {

        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!W_e2m1 || !W_scales || !d_scale_w || !X_e2m1 || !X_scales || !d_scale_x || !Y_bf16) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }

        // Compute combined device-side alpha = S_W * S_X asynchronously on stream once
        nvfp4_mul_scales_kernel<<<1, 1, 0, stream>>>(d_scale_w, d_scale_x, d_alpha_);

        // V9 N-split fast path for GDP QKVZ [N=18432, K=3072]:
        //   M <= 4096 -> 2 x 9216 (~303.5 TF/s)
        //   M >  4096 -> 3 x 6144 (~298.9 TF/s)
        // Both 9216 (72*128) and 6144 (48*128) are exact multiples of 128, so both
        // W_e2m1 and 128x4 swizzled W_scales slice cleanly with zero repack!
        if (N == 18432 && K == 3072) {
            const int num_splits = (M <= 4096) ? 2 : 3;
            const int N_sub      = N / num_splits;
            const size_t w_stride_bytes = static_cast<size_t>(N_sub) * (static_cast<size_t>(K) >> 1);
            const size_t s_stride_bytes = static_cast<size_t>(N_sub) * nvfp4_pad4(K >> 4);
            for (int s = 0; s < num_splits; ++s) {
                cublasStatus_t st = run_single_matmul_strided(
                    W_e2m1 + static_cast<size_t>(s) * w_stride_bytes,
                    W_scales + static_cast<size_t>(s) * s_stride_bytes,
                    X_e2m1, X_scales,
                    Y_bf16 + static_cast<size_t>(s) * N_sub,
                    M, N_sub, K, N, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }

        return run_single_matmul_strided(
            W_e2m1, W_scales, X_e2m1, X_scales, Y_bf16, M, N, K, N, stream);
    }

    // V9 Single-Pass Fused WHT16-NVFP4 GEMM (ZERO intermediate d_x_wht_bf16_, optional external-amax bypass!)
    cublasStatus_t gemm_nvfp4_wht16_fused_to_bf16(
        const Nvfp4PackedWeight& W,
        const __nv_bfloat16* X_bf16,
        __nv_bfloat16* Y_bf16,
        int M_valid,
        int M_pad,
        cudaStream_t stream,
        bool reuse_x = false,
        float fixed_amax = 256.0f,
        const uint32_t* d_external_bf16_amax_u32 = nullptr,
        float external_amax_mult = 4.0f) {
        const int eff_pad = (M_pad >= M_valid) ? M_pad : M_valid;
        if (!can_run(eff_pad, W.N, W.K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) {
            pack_x_wht16_fused(
                X_bf16, M_valid, eff_pad, W.K, stream, fixed_amax, d_external_bf16_amax_u32, external_amax_mult);
        }
        return matmul_nvfp4_to_bf16(
            W.w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(W.s_ue4m3), W.d_global_scale,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, eff_pad, W.N, W.K, stream);
    }

    // V9 Single-Pass Fused ClampedReLU2 + WHT16 -> NVFP4 GEMM for Shared Expert / Dense W2!
    cublasStatus_t gemm_nvfp4_clamped_relu2_wht16_fused_to_bf16(
        const Nvfp4PackedWeight& W,
        const __nv_bfloat16* raw_mid_bf16,
        __nv_bfloat16* Y_bf16,
        int M_valid,
        int M_pad,
        float clamp_scale,
        cudaStream_t stream) {
        const int eff_pad = (M_pad >= M_valid) ? M_pad : M_valid;
        if (!can_run(eff_pad, W.N, W.K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        pack_x_clamped_relu2_wht16_fused(raw_mid_bf16, M_valid, eff_pad, W.K, clamp_scale, stream);
        return matmul_nvfp4_to_bf16(
            W.w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(W.s_ue4m3), W.d_global_scale,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, eff_pad, W.N, W.K, stream);
    }

    cublasStatus_t matmul_internal_to_bf16(
        __nv_bfloat16* Y_bf16, int M, int N, int K, cudaStream_t stream) {
        return matmul_nvfp4_to_bf16(
            d_w_e2m1_, d_w_scales_, d_scale_w_,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, M, N, K, stream);
    }

    // ------------------------------------------------------------------------
    // End-to-End 1-Call Prefill GEMM Helpers
    //   Pass `reuse_x = true` on sibling projections sharing the same normalized X!
    //   Optional `M_pad >= M` enables zero-padded non-multiple-of-16 prompts!
    // ------------------------------------------------------------------------
    cublasStatus_t gemm_nvfp4_to_bf16(
        const Nvfp4PackedWeight& W,
        const __nv_bfloat16* X_bf16,
        __nv_bfloat16* Y_bf16,
        int M,
        cudaStream_t stream,
        bool reuse_x = false,
        int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, W.N, W.K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, W.K, stream, eff_pad);
        return matmul_nvfp4_to_bf16(
            W.w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(W.s_ue4m3), W.d_global_scale,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, eff_pad, W.N, W.K, stream);
    }

    // Fused single-pass `clamped_relu2 -> NVFP4 pack -> cublasLtMatmul` for Dense/Shared W2!
    // Eliminates BOTH `clamped_relu2_bf16_kernel` AND `nvfp4_bf16_amax_reduce_kernel`!
    cublasStatus_t gemm_nvfp4_after_clamped_relu2_to_bf16(
        const Nvfp4PackedWeight& W_packed,
        const __nv_bfloat16* raw_mid_bf16,
        __nv_bfloat16* Y_bf16,
        int M,
        float clamp_scale,
        cudaStream_t stream,
        int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, W_packed.N, W_packed.K) || W_packed.is_rotated) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!ensure_x_cap(eff_pad, W_packed.K)) return CUBLAS_STATUS_ALLOC_FAILED;
        const size_t total_blks = nvfp4_pad128(eff_pad) * nvfp4_pad4(W_packed.K >> 4);
        const int grid_pack     = static_cast<int>((total_blks + 255ULL) / 256ULL);
        clamped_relu2_bf16_to_nvfp4_kernel<<<grid_pack > 0 ? grid_pack : 1, 256, 0, stream>>>(
            raw_mid_bf16, d_x_e2m1_, d_x_scales_, d_scale_x_, M, W_packed.K, clamp_scale, eff_pad);
        return matmul_nvfp4_to_bf16(
            W_packed.w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(W_packed.s_ue4m3), W_packed.d_global_scale,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, eff_pad, W_packed.N, W_packed.K, stream);
    }

    // Pre-packed rotated-domain NVFP4 weight (from `pack_weight_q3nl_g64` / `pack_weight_q2nl_g64`)
    cublasStatus_t gemm_nvfp4_wht64_to_bf16(
        const Nvfp4PackedWeight& W_rot,
        const __nv_bfloat16* X_bf16,
        __nv_bfloat16* Y_bf16,
        int M,
        cudaStream_t stream,
        bool reuse_x = false,
        int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, W_rot.N, W_rot.K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_wht64_bf16(X_bf16, M, W_rot.K, stream, eff_pad);
        return matmul_nvfp4_to_bf16(
            W_rot.w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(W_rot.s_ue4m3), W_rot.d_global_scale,
            d_x_e2m1_, d_x_scales_, d_scale_x_,
            Y_bf16, eff_pad, W_rot.N, W_rot.K, stream);
    }

    cublasStatus_t gemm_mxfp8_to_bf16(
        const uint8_t* W_fp8, const uint8_t* S_ue8m0,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_mxfp8(W_fp8, S_ue8m0, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    cublasStatus_t gemm_int4_g32_to_bf16(
        const uint8_t* W_int4, const __half2* SM_g32,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_int4_g32(W_int4, SM_g32, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    cublasStatus_t gemm_w3_g32_to_bf16(
        const uint4* W_w3,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_w3_g32(W_w3, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    cublasStatus_t gemm_mxfp4_to_bf16(
        const uint8_t* W_mxfp4, const uint8_t* S_ue8m0,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_mxfp4(W_mxfp4, S_ue8m0, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    cublasStatus_t gemm_bf16_to_bf16(
        const __nv_bfloat16* W_bf16,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_bf16(W_bf16, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    // Rotated-domain NVFP4 prefill GEMMs for Bent-WHT-64 Q3_NL-g64 & Q2_NL-g64 weights.
    // NOTE: reuse_x=true assumes internal X scratch already holds WHT-64 rotated X.
    cublasStatus_t gemm_q3nl_g64_to_bf16(
        const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_wht64_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_q3nl_g64(W_mag, W_sgn, S_q3, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

    cublasStatus_t gemm_q2nl_g64_to_bf16(
        const uint8_t* W_q2, const __half* S_q2,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false, int M_pad = -1) {
        const int eff_pad = (M_pad >= M) ? M_pad : M;
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) pack_x_wht64_bf16(X_bf16, M, K, stream, eff_pad);
        unpack_w_q2nl_g64(W_q2, S_q2, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, eff_pad, N, K, stream);
    }

private:
    static int m_bucket(int M) {
        if (M <= 64)   return 64;
        if (M <= 128)  return 128;
        if (M <= 256)  return 256;
        if (M <= 512)  return 512;
        if (M <= 1024) return 1024;
        if (M <= 2048) return 2048;
        if (M <= 4096) return 4096;
        if (M <= 8192) return 8192;
        return ((M + 4095) / 4096) * 4096;
    }

    struct ShapeKey {
        int M, N, K, ldc;
        bool operator==(const ShapeKey& o) const {
            return M == o.M && N == o.N && K == o.K && ldc == o.ldc;
        }
    };
    struct ShapeKeyHash {
        size_t operator()(const ShapeKey& k) const {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.M)) * 1000003ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.N)) * 1000033ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.K)) * 1000037ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.ldc)) * 1000039ULL);
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct CachedBucketAlgo {
        cublasLtMatmulAlgo_t algo{};
        size_t               workspace_size = 0;
        bool                 valid          = false;
    };
    struct CachedPlan {
        cublasLtMatmulDesc_t   op_desc           = nullptr;
        cublasLtMatrixLayout_t a_desc            = nullptr;
        cublasLtMatrixLayout_t b_desc            = nullptr;
        cublasLtMatrixLayout_t c_desc            = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        const void*            bound_scale_a     = nullptr;
        const void*            bound_scale_b     = nullptr;
        bool                   valid             = false;
        bool                   tuned             = false;
        bool                   from_bucket_cache = false;
    };

    bool ensure_packed_out(int N, int K, Nvfp4PackedWeight& out) const {
        if (!initialized_) return false;
        if (out.w_e2m1 == nullptr || out.s_ue4m3 == nullptr || out.d_global_scale == nullptr) {
            return nvfp4_alloc_packed_weight(N, K, out);
        }
        out.N = N;
        out.K = K;
        return true;
    }

    void launch_dequant_mxfp8_to_nvfp4(
        const uint8_t* W_fp8, const uint8_t* S_ue8m0,
        uint8_t* dst_e2m1, __nv_fp8_e4m3* dst_scales, float* d_global_scale,
        int N, int K, cudaStream_t stream) {
        const size_t total_blocks32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 5;
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const size_t n_vec16 = (total_blocks32 + 15ULL) >> 4;
        const int g_red = static_cast<int>(
            ((n_vec16 + 255ULL) / 256ULL) < 192ULL ? ((n_vec16 + 255ULL) / 256ULL) : 192ULL);
        nvfp4_ue8m0_max_reduce_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(
            S_ue8m0, total_blocks32, d_amax_w_);
        const size_t total_blks = nvfp4_pad128(N) * nvfp4_pad4(K >> 4);
        const int g_pack        = static_cast<int>((total_blks + 255ULL) / 256ULL);
        dequant_mxfp8_to_nvfp4_kernel<<<g_pack > 0 ? g_pack : 1, 256, 0, stream>>>(
            W_fp8, S_ue8m0, dst_e2m1, dst_scales, d_amax_w_, d_global_scale, N, K);
    }

    void launch_dequant_int4_g32_to_nvfp4(
        const uint8_t* W_int4, const __half2* SM_g32,
        uint8_t* dst_e2m1, __nv_fp8_e4m3* dst_scales, float* d_global_scale,
        int N, int K, cudaStream_t stream) {
        const size_t total_blocks32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 5;
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>(
            ((total_blocks32 + 255ULL) / 256ULL) < 192ULL
                ? ((total_blocks32 + 255ULL) / 256ULL) : 192ULL);
        nvfp4_int4_g32_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(
            SM_g32, total_blocks32, d_amax_w_);
        const size_t total_blks = nvfp4_pad128(N) * nvfp4_pad4(K >> 4);
        const int g_pack        = static_cast<int>((total_blks + 255ULL) / 256ULL);
        dequant_int4_g32_to_nvfp4_kernel<<<g_pack > 0 ? g_pack : 1, 256, 0, stream>>>(
            W_int4, SM_g32, dst_e2m1, dst_scales, d_amax_w_, d_global_scale, N, K);
    }

    void launch_dequant_w3_g32_to_nvfp4(
        const uint4* W_w3,
        uint8_t* dst_e2m1, __nv_fp8_e4m3* dst_scales, float* d_global_scale,
        int N, int K, cudaStream_t stream) {
        const size_t total_blocks32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 5;
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>(
            ((total_blocks32 + 255ULL) / 256ULL) < 192ULL
                ? ((total_blocks32 + 255ULL) / 256ULL) : 192ULL);
        nvfp4_w3_g32_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(
            W_w3, total_blocks32, d_amax_w_);
        const size_t total_blks = nvfp4_pad128(N) * nvfp4_pad4(K >> 4);
        const int g_pack        = static_cast<int>((total_blks + 255ULL) / 256ULL);
        dequant_w3_g32_to_nvfp4_kernel<<<g_pack > 0 ? g_pack : 1, 256, 0, stream>>>(
            W_w3, dst_e2m1, dst_scales, d_amax_w_, d_global_scale, N, K);
    }

    void launch_dequant_mxfp4_to_nvfp4(
        const uint8_t* W_mxfp4, const uint8_t* S_ue8m0,
        uint8_t* dst_e2m1, __nv_fp8_e4m3* dst_scales, float* d_global_scale,
        int N, int K, cudaStream_t stream) {
        const size_t total_blocks32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 5;
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const size_t n_vec16 = (total_blocks32 + 15ULL) >> 4;
        const int g_red = static_cast<int>(
            ((n_vec16 + 255ULL) / 256ULL) < 192ULL ? ((n_vec16 + 255ULL) / 256ULL) : 192ULL);
        nvfp4_ue8m0_max_reduce_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(
            S_ue8m0, total_blocks32, d_amax_w_);
        const size_t total_blks = nvfp4_pad128(N) * nvfp4_pad4(K >> 4);
        const int g_pack        = static_cast<int>((total_blks + 255ULL) / 256ULL);
        dequant_mxfp4_to_nvfp4_kernel<<<g_pack > 0 ? g_pack : 1, 256, 0, stream>>>(
            W_mxfp4, S_ue8m0, dst_e2m1, dst_scales, d_amax_w_, d_global_scale, N, K);
    }

    template <bool IS_Q3>
    void launch_dequant_qnl_g64_to_nvfp4(
        const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q,
        uint8_t* dst_e2m1, __nv_fp8_e4m3* dst_scales, float* d_global_scale,
        int N, int K, cudaStream_t stream) {
        const size_t total_groups = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 6;
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>(
            ((total_groups + 255ULL) / 256ULL) < 192ULL
                ? ((total_groups + 255ULL) / 256ULL) : 192ULL);
        const float max_centroid = IS_Q3 ? 2.154f : 1.512f;
        nvfp4_qnl_g64_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(
            S_q, total_groups, max_centroid, d_amax_w_);
        const size_t total_blks = nvfp4_pad128(N) * static_cast<size_t>(K >> 4);
        const int g_pack        = static_cast<int>((total_blks + 255ULL) / 256ULL);
        dequant_qnl_g64_rot_to_nvfp4_kernel<IS_Q3><<<g_pack > 0 ? g_pack : 1, 256, 0, stream>>>(
            W_mag, W_sgn, S_q, dst_e2m1, dst_scales, d_amax_w_, d_global_scale, N, K);
    }

    cublasStatus_t run_single_matmul_strided(
        const uint8_t* W_e2m1, const __nv_fp8_e4m3* W_scales,
        const uint8_t* X_e2m1, const __nv_fp8_e4m3* X_scales,
        __nv_bfloat16* Y_bf16,
        int M, int N, int K, int ldc,
        cudaStream_t stream) {

        const void* sa = static_cast<const void*>(W_scales);
        const void* sb = static_cast<const void*>(X_scales);
        CachedPlan* plan = get_or_create_plan(
            M, N, K, ldc, sa, sb, W_e2m1, X_e2m1, Y_bf16, stream);
        if (!plan || !plan->valid) return CUBLAS_STATUS_NOT_SUPPORTED;

        if (plan->bound_scale_a != sa) {
            cublasStatus_t st = cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            plan->bound_scale_a = sa;
        }
        if (plan->bound_scale_b != sb) {
            cublasStatus_t st = cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            plan->bound_scale_b = sb;
        }

        cublasStatus_t st = cublasLtMatmul(
            handle_, plan->op_desc,
            d_alpha_,
            W_e2m1, plan->a_desc,
            X_e2m1, plan->b_desc,
            d_beta_,
            Y_bf16, plan->c_desc,
            Y_bf16, plan->c_desc,
            &plan->algo,
            d_workspace_, workspace_bytes_,
            stream);

        // Clean fallback if a bucket-cached algo ever fails at runtime on an exact M:
        if (st != CUBLAS_STATUS_SUCCESS && plan->from_bucket_cache) {
            plan->from_bucket_cache = false;
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &workspace_bytes_, sizeof(workspace_bytes_));
                cublasLtMatmulHeuristicResult_t heurs[16]{};
                int returned = 0;
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                    handle_, plan->op_desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
                    pref, 16, heurs, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                            heurs[i].workspaceSize <= workspace_bytes_) {
                            plan->algo = heurs[i].algo;
                            st = cublasLtMatmul(
                                handle_, plan->op_desc,
                                d_alpha_,
                                W_e2m1, plan->a_desc,
                                X_e2m1, plan->b_desc,
                                d_beta_,
                                Y_bf16, plan->c_desc,
                                Y_bf16, plan->c_desc,
                                &plan->algo,
                                d_workspace_, workspace_bytes_,
                                stream);
                            if (st == CUBLAS_STATUS_SUCCESS) break;
                        }
                    }
                }
            }
        }
        return st;
    }

    bool try_adopt_bucket_algo(CachedPlan& plan, const ShapeKey& bkey) {
        auto bit = algo_cache_.find(bkey);
        if (bit == algo_cache_.end() || !bit->second.valid) return false;
        cublasLtMatmulHeuristicResult_t chk{};
        cublasStatus_t cs = cublasLtMatmulAlgoCheck(
            handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            &bit->second.algo, &chk);
        if (cs == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= workspace_bytes_) {
            plan.algo              = bit->second.algo;
            plan.valid             = true;
            plan.tuned             = true;
            plan.from_bucket_cache = true;
            return true;
        }
        return false;
    }

    CachedPlan* get_or_create_plan(
        int M, int N, int K, int ldc,
        const void* init_sa, const void* init_sb,
        const uint8_t* W_e2m1, const uint8_t* X_e2m1, __nv_bfloat16* Y_bf16,
        cudaStream_t stream) {

        const ShapeKey key{M, N, K, ldc};
        const ShapeKey bkey{m_bucket(M), N, K, ldc};
        auto it = plan_cache_.find(key);
        if (it != plan_cache_.end()) {
            // If cached inside graph capture earlier (untuned), reuse bucket algo or autotune once!
            if (it->second.valid && !it->second.tuned && autotune_enabled_) {
                if (!try_adopt_bucket_algo(it->second, bkey)) {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        autotune_plan(it->second, init_sa, init_sb, W_e2m1, X_e2m1, Y_bf16, stream);
                        if (it->second.valid && it->second.tuned) {
                            algo_cache_.emplace(bkey, CachedBucketAlgo{it->second.algo, workspace_bytes_, true});
                        }
                    }
                }
            }
            return &it->second;
        }

        CachedPlan plan{};
        // Row-major Y[M, N] (stride ldc) = X[M, K] @ W[N, K]^T
        // <=> Col-major D[N, M] (ld = ldc) = op(A)[N, K] @ op(B)[K, M]
        //     with A = W[K, N] (OP_T), B = X[K, M] (OP_N), C/D = Y[N, M]
        cublasStatus_t st = cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }

        const cublasOperation_t trans_a          = CUBLAS_OP_T;
        const cublasOperation_t trans_b          = CUBLAS_OP_N;
        const cublasLtPointerMode_t ptr_mode     = CUBLASLT_POINTER_MODE_DEVICE;
        const cublasLtMatmulMatrixScale_t smode  = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* sa                           = init_sa;
        const void* sb                           = init_sb;

        auto set_attr = [&](cublasLtMatmulDescAttributes_t attr, const void* val, size_t sz) {
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.op_desc, attr, val, sz);
            }
        };
        set_attr(CUBLASLT_MATMUL_DESC_TRANSA,          &trans_a,  sizeof(trans_a));
        set_attr(CUBLASLT_MATMUL_DESC_TRANSB,          &trans_b,  sizeof(trans_b));
        set_attr(CUBLASLT_MATMUL_DESC_POINTER_MODE,    &ptr_mode, sizeof(ptr_mode));
        set_attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,    &smode,    sizeof(smode));
        set_attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,    &smode,    sizeof(smode));
        set_attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa,       sizeof(sa));
        set_attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb,       sizeof(sb));
        plan.bound_scale_a = sa;
        plan.bound_scale_b = sb;

        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_4F_E2M1, K, N, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_4F_E2M1, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF,    N, M, ldc);

        // V10.4 M-Bucket Algo Reuse: if a nearby M in the same M-bucket was already tuned,
        // verify with cublasLtMatmulAlgoCheck and adopt with ZERO autotune GEMMs / ZERO sync!
        if (st == CUBLAS_STATUS_SUCCESS && !try_adopt_bucket_algo(plan, bkey)) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &workspace_bytes_, sizeof(workspace_bytes_));

                cublasLtMatmulHeuristicResult_t heurs[16]{};
                int returned = 0;
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                    handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                    pref, 16, heurs, &returned);
                cublasLtMatmulPreferenceDestroy(pref);

                if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
                            plan.algo  = heurs[i].algo;
                            plan.valid = true;
                            break;
                        }
                    }
                    // Autotune across heurs[0..min(15, returned-1)] outside CUDA graph capture!
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (plan.valid && autotune_enabled_ && returned > 1 &&
                        W_e2m1 != nullptr && X_e2m1 != nullptr && Y_bf16 != nullptr &&
                        cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        select_fastest_heuristic(
                            plan, heurs, returned, W_e2m1, X_e2m1, Y_bf16, stream);
                    } else if (plan.valid && (!autotune_enabled_ || returned <= 1)) {
                        plan.tuned = true;
                    }
                    if (plan.valid && plan.tuned) {
                        algo_cache_.emplace(bkey, CachedBucketAlgo{plan.algo, workspace_bytes_, true});
                    }
                }
            }
        }

        auto res = plan_cache_.emplace(key, plan);
        return &res.first->second;
    }

    void autotune_plan(
        CachedPlan& plan,
        const void* sa, const void* sb,
        const uint8_t* W_e2m1, const uint8_t* X_e2m1, __nv_bfloat16* Y_bf16,
        cudaStream_t stream) {
        if (!plan.valid || !W_e2m1 || !X_e2m1 || !Y_bf16) return;
        if (plan.bound_scale_a != sa) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            plan.bound_scale_a = sa;
        }
        if (plan.bound_scale_b != sb) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            plan.bound_scale_b = sb;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes_, sizeof(workspace_bytes_));
        cublasLtMatmulHeuristicResult_t heurs[16]{};
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, 16, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 1) {
            select_fastest_heuristic(plan, heurs, returned, W_e2m1, X_e2m1, Y_bf16, stream);
        } else {
            plan.tuned = true;
        }
    }

    // Ramp GB10 out of P8 (208 MHz idle clock right after model load) to full settled boost clock
    // (~2171+ MHz) BEFORE timing ANY heuristic candidate so heurs[0] is never penalized mid-ramp!
    void warm_gpu_clocks_to_boost(
        CachedPlan& plan,
        const cublasLtMatmulAlgo_t& algo,
        const uint8_t* W_e2m1, const uint8_t* X_e2m1, __nv_bfloat16* Y_bf16,
        cudaEvent_t* ev,
        cudaStream_t stream) {
        // 16 back-to-back launches (~15-30 ms continuous GPU load) drive P-state straight to boost
        for (int w = 0; w < 16; ++w) {
            if (cublasLtMatmul(
                    handle_, plan.op_desc, d_alpha_,
                    W_e2m1, plan.a_desc, X_e2m1, plan.b_desc, d_beta_,
                    Y_bf16, plan.c_desc, Y_bf16, plan.c_desc,
                    &algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                break;
            }
        }
        // Verify GPU clock curve is flat (consecutive 4-iter bursts within 2%, max 8 rounds)
        auto measure_burst4 = [&]() -> float {
            cudaEventRecord(ev[0], stream);
            for (int r = 0; r < 4; ++r) {
                if (cublasLtMatmul(
                        handle_, plan.op_desc, d_alpha_,
                        W_e2m1, plan.a_desc, X_e2m1, plan.b_desc, d_beta_,
                        Y_bf16, plan.c_desc, Y_bf16, plan.c_desc,
                        &algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                    return -1.0f;
                }
            }
            cudaEventRecord(ev[1], stream);
            if (cudaEventSynchronize(ev[1]) != cudaSuccess) return -1.0f;
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[0], ev[1]);
            return ms;
        };
        float prev_ms = measure_burst4();
        for (int round = 0; round < 8 && prev_ms > 0.0f; ++round) {
            float curr_ms = measure_burst4();
            if (curr_ms <= 0.0f) break;
            if (fabsf(curr_ms - prev_ms) <= 0.02f * curr_ms) break;
            prev_ms = curr_ms;
        }
        clocks_warmed_ = true;
    }

    void select_fastest_heuristic(
        CachedPlan& plan,
        const cublasLtMatmulHeuristicResult_t* heurs,
        int returned,
        const uint8_t* W_e2m1, const uint8_t* X_e2m1, __nv_bfloat16* Y_bf16,
        cudaStream_t stream) {

        cudaEvent_t local_ev[4] = {nullptr, nullptr, nullptr, nullptr};
        cudaEvent_t* ev = autotune_ev_;
        bool use_local = (autotune_ev_[0] == nullptr || autotune_ev_[1] == nullptr ||
                          autotune_ev_[2] == nullptr || autotune_ev_[3] == nullptr);
        if (use_local) {
            for (int e = 0; e < 4; ++e) {
                if (cudaEventCreate(&local_ev[e]) != cudaSuccess) {
                    for (int j = 0; j < e; ++j) cudaEventDestroy(local_ev[j]);
                    plan.tuned = true;
                    return;
                }
            }
            ev = local_ev;
        }

        const int limit = (returned < 16) ? returned : 16;

        // Full boost-clock burn-in + convergence gate on first autotune call!
        if (!clocks_warmed_) {
            for (int i = 0; i < limit; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                    heurs[i].workspaceSize <= workspace_bytes_) {
                    warm_gpu_clocks_to_boost(plan, heurs[i].algo, W_e2m1, X_e2m1, Y_bf16, ev, stream);
                    break;
                }
            }
        }

        float best_ms = 1e30f;
        int best_idx = -1;
        for (int i = 0; i < limit; ++i) {
            if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
            if (heurs[i].workspaceSize > workspace_bytes_) continue;

            // 2 untimed warmups (cubin load / boost keep-alive / L2 settle) + 3 individually timed launches -> median-of-3!
            // Safe because beta == 0.0f (pure overwrite of Y_bf16), only 1 host sync per candidate!
            cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
            for (int w = 0; w < 2; ++w) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, d_alpha_,
                    W_e2m1, plan.a_desc, X_e2m1, plan.b_desc, d_beta_,
                    Y_bf16, plan.c_desc, Y_bf16, plan.c_desc,
                    &heurs[i].algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) break;
            }
            if (st != CUBLAS_STATUS_SUCCESS) continue;

            cudaEventRecord(ev[0], stream);
            for (int r = 0; r < 3; ++r) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, d_alpha_,
                    W_e2m1, plan.a_desc, X_e2m1, plan.b_desc, d_beta_,
                    Y_bf16, plan.c_desc, Y_bf16, plan.c_desc,
                    &heurs[i].algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) break;
                cudaEventRecord(ev[r + 1], stream);
            }
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaEventSynchronize(ev[3]) != cudaSuccess) continue;

            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
            cudaEventElapsedTime(&t0, ev[0], ev[1]);
            cudaEventElapsedTime(&t1, ev[1], ev[2]);
            cudaEventElapsedTime(&t2, ev[2], ev[3]);
            const float med_ms = (t0 <= t1)
                ? ((t1 <= t2) ? t1 : ((t0 <= t2) ? t2 : t0))
                : ((t0 <= t2) ? t0 : ((t1 <= t2) ? t2 : t1));

            // 0.5% noise margin tie-breaker: deterministically keeps lower heuristic index on ties!
            if (med_ms > 0.0f && (best_idx < 0 || med_ms < best_ms * 0.995f)) {
                best_ms = med_ms;
                best_idx = i;
            }
        }
        if (use_local) {
            for (int e = 0; e < 4; ++e) cudaEventDestroy(local_ev[e]);
        }

        if (best_idx >= 0) {
            plan.algo = heurs[best_idx].algo;
        }
        plan.tuned = true;
    }

    cublasLtHandle_t handle_          = nullptr;
    void*            d_workspace_     = nullptr;
    size_t           workspace_bytes_ = 0;
    uint8_t*         d_ctrl_slab_     = nullptr;
    float*           d_alpha_         = nullptr;
    float*           d_beta_          = nullptr;
    float*           d_scale_w_       = nullptr;
    float*           d_scale_x_       = nullptr;
    uint32_t*        d_amax_w_        = nullptr;
    uint32_t*        d_amax_x_        = nullptr;
    uint8_t*         d_w_e2m1_        = nullptr;
    __nv_fp8_e4m3*   d_w_scales_      = nullptr;
    size_t           w_data_cap_      = 0;
    size_t           w_scale_cap_     = 0;
    uint8_t*         d_x_e2m1_        = nullptr;
    __nv_fp8_e4m3*   d_x_scales_      = nullptr;
    size_t           x_data_cap_      = 0;
    size_t           x_scale_cap_     = 0;
    cudaEvent_t      autotune_ev_[4]  = {nullptr, nullptr, nullptr, nullptr};
    bool             clocks_warmed_   = false;
    bool             initialized_     = false;
    bool             autotune_enabled_= true;
    std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash> plan_cache_;
    std::unordered_map<ShapeKey, CachedBucketAlgo, ShapeKeyHash> algo_cache_;
};

} // namespace chonk
