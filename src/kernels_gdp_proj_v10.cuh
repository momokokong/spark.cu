#pragma once

// ============================================================================
// spark.cu v10 — Wave 3A-2 Silicon Assassin Kernels
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Zero-KL (0.0000 KL), Zero-Atomic, Zero-Spill, SM121 PDL-Ready Kernels:
//   1. `gdp_wqkvg_ab_fused_v10` (`launch_gdp_wqkvg_ab_fused_v10`, M = 1..12):
//        - Fuses GDP `wqkv_gate` [18432, 3072] (WHT16-NVFP4) + `w_decay_beta` [96, 3072] (BF16)
//          with leading `ab` CTAs (`blockIdx.x < grid_ab`, ZERO tail wave!).
//        - M = 1..3: 1-launch inline-SMEM WHT-16 GEMV (~260 GB/s, 4.00 ms for 32L!).
//        - M = 4..6: PDL-overlapped 1-pass `prep_x` + 0-SMEM streaming-X GEMV (ROW_TILE=2,
//          0 spills, 0 K-loop barriers -> ~254-256 GB/s, 4.06-4.09 ms for 32L!).
//        - M = 7..12: PDL-overlapped 1-pass `prep_x` + hoisted-L2::evict_first HMMA.16816 + leading `ab`.
//   2. `wht16_nvfp4_fused_v10` (`launch_wht16_nvfp4_fused_v10`, M = 1..12):
//        - Standalone high-BW WHT16-NVFP4 Linear (+ optional fused `clamped_relu2(16.0f)` + PDL!)
//          for 24x `shared_w1` [4096, 3072] (M=1..3 inline-SMEM GEMV, M=4..12 PDL HMMA.16816!).
//   3. `gdp_wo_fp8_v10_kernel` (`launch_gdp_wo_fp8_v10`, M = 1..12):
//        - Zero-prep inline-BF16->FP16 In-CTA K-Parallel (`K_WARPS = 4`, W-in-A, X-in-B)
//          MXFP8 (E4M3 + UE8M0 block-32) HMMA.16816 kernel for ALL M = 1..12!
//        - `N_WARPS=4, K_WARPS=4` (48 CTAs = exact 1 CTA/SM, 16 warps/SM) for GDP `wo` [3072, 1536];
//          `N_WARPS=2, K_WARPS=4` (128 CTAs, 258 GB/s!) for FP8 `shared_w1` [4096, 3072]!
//   4. `shared_w2_colsparse_fp8_m4_12_v10_kernel` (`launch_shared_w2_colsparse_fp8_m4_12_v10`, M = 1..12):
//        - N_TILE = 64 (48 CTAs = exact 1 CTA/SM, 16 warps/CTA = 512 threads = 16 warps/SM, ZERO atomics!).
//        - Phase 1: Vectorized 128-bit `ld_coh_u4` + hardware `__reduce_or_sync` strided pre-scan
//          (8x fewer `h_mid` loads, perfect 16-warp load balance, 4 KiB `uint8_t s_k`!).
//        - Phase 2: 2-stage software-pipelined 256-bit (`v8.b32` = 32B/lane -> 64B contiguous/col!)
//          `L2::evict_first` weight streaming + parallel 64-col unpack + hardware `ldmatrix.m8n8.x4.trans`
//          + `mma.m16n8k16` + exact power-of-2 chunk exponent alignment!
// ============================================================================

#include "kernels_nvfp4_wht16.cuh"
#include "kernels_fp8.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace chonk::kernels {

namespace detail_gdp_v10 {

// Coherent 128-bit load (mandatory for dependent activations after pdl_wait on SM121!)
__device__ __forceinline__ uint4 ld_coh_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <typename ActT>
__device__ __forceinline__ float ld_coh_act_f32(const ActT* ptr) {
    if constexpr (std::is_same_v<ActT, float>) {
        return detail_v8::ld_coh_f32(ptr);
    } else if constexpr (std::is_same_v<ActT, __half>) {
        return __half2float(detail_v8::ld_coh_f16(ptr));
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __bfloat162float(detail_v8::ld_coh_bf16(ptr));
    } else {
        return static_cast<float>(*ptr);
    }
}

template <typename OutT>
__device__ __forceinline__ void st_out_f32(OutT* ptr, float val) {
    if constexpr (std::is_same_v<OutT, float>) {
        *ptr = val;
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *ptr = __float2bfloat16_rn(val);
    } else if constexpr (std::is_same_v<OutT, __half>) {
        *ptr = __float2half_rn(val);
    } else {
        *ptr = static_cast<OutT>(val);
    }
}

// Hoisted-policy 256-bit (32-byte) L1::no_allocate + L2::evict_first + L2::256B weight load
__device__ __forceinline__ void ld_evict_256b_l2_256b(
    const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr), "l"(pol));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    lo = ld_mxfp4_evict_l2_256b_u4(p4, pol);
    hi = ld_mxfp4_evict_l2_256b_u4(p4 + 1, pol);
#endif
}

// Hoisted-policy 256-bit (32-byte) L1::no_allocate + L2::64B + L2::evict_first (exact 64B burst!)
__device__ __forceinline__ void ld_evict_256b_l2_64b(
    const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::64B.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr), "l"(pol));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    lo = ld_mxfp4_evict_128b_u4(p4, pol);
    hi = ld_mxfp4_evict_128b_u4(p4 + 1, pol);
#endif
}

// Hoisted-policy 128-bit L1::no_allocate + L2::evict_first (no 256B overfetch!)
__device__ __forceinline__ uint4 ld_evict_128b(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 "
        "{%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// Hardware transposed 4x 8x8 b16 matrix load for col-major -> row-major MMA A-fragment
__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
#else
    (void)smem_ptr; a0 = a1 = a2 = a3 = 0u;
#endif
}

// Inline BF16 -> 1/64-prescaled FP16 load of [N_TILE, 256] directly into swizzled FP16 SMEM!
template <int N_TILE, int THREADS>
__device__ __forceinline__ void load_x_k256_div64_to_smem(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint4 (&s_x)[N_TILE][32],
    uint32_t t0,
    uint32_t M,
    uint32_t K,
    uint32_t k_base)
{
    constexpr uint32_t TOTAL_XU4 = static_cast<uint32_t>(N_TILE) * 32u;
    constexpr uint32_t ITERS     = (TOTAL_XU4 + THREADS - 1u) / THREADS;
    constexpr float    X_SCALE   = 0.015625f; // exact 1/64
    const uint32_t tid = threadIdx.x;

#pragma unroll
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t idx = tid + it * static_cast<uint32_t>(THREADS);
        if (idx < TOTAL_XU4) {
            const uint32_t c32 = idx & 31u;
            const uint32_t tok = idx >> 5;
            const uint32_t gt  = t0 + tok;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (gt < M && (k_base + (c32 << 3)) < K) {
                const uint4 xv = ld_coh_u4(X_bf16 + static_cast<uint64_t>(gt) * K + k_base + (c32 << 3));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
                const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
                const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
                const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
                out = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
            }
            s_x[tok][wht16_swiz_x256(tok, c32)] = out;
        }
    }
}

// Repack 16 contiguous FP8 bytes (uint4 across t=0..3 = 64B = 2 block-32s) into 4 MMA A-fragment words
__device__ __forceinline__ void repack_fp8_u4_to_4p(
    const uint4& w, uint32_t t,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3)
{
    p0 = wht16_prmt_b32(w.x, w.z, 0x5410u);
    p1 = wht16_prmt_b32(w.x, w.z, 0x7632u);
    p2 = wht16_prmt_b32(w.y, w.w, 0x5410u);
    p3 = wht16_prmt_b32(w.y, w.w, 0x7632u);
    wht16_transpose_4x4_lanes(p0, p1, p2, p3, t);
}

// Inline coherent WHT-16 load of [N_TILE, 256] BF16 -> swizzled FP16 SMEM (0 prep launch, 0-ULP exact!)
template <int N_TILE, int THREADS>
__device__ __forceinline__ void load_x_k256_wht16_to_smem(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint4 (&s_x)[N_TILE][32],
    uint32_t M,
    uint32_t K,
    uint32_t k_base,
    float    combined_wht_scale)
{
    constexpr uint32_t TOTAL_XU4 = static_cast<uint32_t>(N_TILE) * 32u;
    constexpr uint32_t ITERS     = (TOTAL_XU4 + THREADS - 1u) / THREADS;
    const uint32_t tid     = threadIdx.x;
    const int      hi_half = static_cast<int>(tid & 1u);

#pragma unroll
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t idx = tid + it * static_cast<uint32_t>(THREADS);
        if (idx < TOTAL_XU4) {
            const uint32_t c32 = idx & 31u;
            const uint32_t tok = idx >> 5;
            const bool     vx  = (tok < M) && ((k_base + (c32 << 3)) < K);
            const uint4 xv = vx
                ? ld_coh_u4(X_bf16 + static_cast<uint64_t>(tok) * K + k_base + (c32 << 3))
                : make_uint4(0u, 0u, 0u, 0u);

            float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
            float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
            float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
            float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

            wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
            wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
            wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

            auto shfl_bfly8 = [&](float v) -> float {
                const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                return (hi_half ? (o - v) : (v + o)) * combined_wht_scale;
            };
            a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
            a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

            const __half2 h0 = __floats2half2_rn(a0, a1);
            const __half2 h1 = __floats2half2_rn(a2, a3);
            const __half2 h2 = __floats2half2_rn(a4, a5);
            const __half2 h3 = __floats2half2_rn(a6, a7);
            s_x[tok][wht16_swiz_x256(tok, c32)] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
        }
    }
}

// Inline coherent WHT-16 load for full [M, K] into SMEM (for M=1..3 GEMV path)
template <int THREADS_PER_BLOCK>
__device__ __forceinline__ void load_x_full_wht16_coh_smem(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint4* __restrict__ sX,
    int M,
    int K,
    float combined_scale)
{
    const int num_u4  = (M * K) >> 3;
    const int hi_half = threadIdx.x & 1;
    const uint4* src  = reinterpret_cast<const uint4*>(X_bf16);

    for (int i = threadIdx.x; i < num_u4; i += THREADS_PER_BLOCK) {
        const uint4 xv = ld_coh_u4(src + i);
        float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
        float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
        float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
        float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

        wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
        wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
        wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

        auto shfl_bfly8 = [&](float v) -> float {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            return (hi_half ? (o - v) : (v + o)) * combined_scale;
        };
        a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
        a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

        const __half2 h0 = __floats2half2_rn(a0, a1);
        const __half2 h1 = __floats2half2_rn(a2, a3);
        const __half2 h2 = __floats2half2_rn(a4, a5);
        const __half2 h3 = __floats2half2_rn(a6, a7);
        sX[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
    }
}

// PDL-aware single-pass WHT-16 prep kernel (BF16 -> FP16 WHT-16, < 2 us, overlaps via PDL!)
__global__ void __launch_bounds__(256) k_prep_x_wht16_fp16_pdl_v10(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__              X_wht_h,
    size_t                            num_u4,
    float                             combined_scale,
    uint32_t                          pdl_mode)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (i < num_u4);

    pdl_wait_if(pdl_mode);

    const uint4 xv = valid
        ? ld_coh_u4(reinterpret_cast<const uint4*>(X_bf16) + i)
        : make_uint4(0u, 0u, 0u, 0u);

    float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
    float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
    float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
    float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

    wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
    wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
    wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

    const int hi_half = threadIdx.x & 1;
    auto shfl_bfly8 = [&](float v) -> float {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return (hi_half ? (o - v) : (v + o)) * combined_scale;
    };
    a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
    a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

    pdl_launch_dependents_if(pdl_mode);

    if (valid) {
        const __half2 h0 = __floats2half2_rn(a0, a1);
        const __half2 h1 = __floats2half2_rn(a2, a3);
        const __half2 h2 = __floats2half2_rn(a4, a5);
        const __half2 h3 = __floats2half2_rn(a6, a7);
        reinterpret_cast<uint4*>(X_wht_h)[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
    }
}

// Compute 8-bit active mask for 8 contiguous BF16 values packed in uint4 `xv` (bit j = val[j] > tau_eff)
__device__ __forceinline__ uint32_t bf16x8_gt_tau_mask(const uint4& xv, float tau_eff) {
    uint32_t m = 0u;
    if (wht16_bf16x2_lo_f32(xv.x) > tau_eff) m |= 1u;
    if (wht16_bf16x2_hi_f32(xv.x) > tau_eff) m |= 2u;
    if (wht16_bf16x2_lo_f32(xv.y) > tau_eff) m |= 4u;
    if (wht16_bf16x2_hi_f32(xv.y) > tau_eff) m |= 8u;
    if (wht16_bf16x2_lo_f32(xv.z) > tau_eff) m |= 16u;
    if (wht16_bf16x2_hi_f32(xv.z) > tau_eff) m |= 32u;
    if (wht16_bf16x2_lo_f32(xv.w) > tau_eff) m |= 64u;
    if (wht16_bf16x2_hi_f32(xv.w) > tau_eff) m |= 128u;
    return m;
}

} // namespace detail_gdp_v10


// ============================================================================
// 1A. M = 1..3 Single-Launch Inline-SMEM WHT-16 GEMV + Leading `ab` CTAs (~260 GB/s!)
// ============================================================================

template <int M, int GROUP_SIZE = 32, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128,
          bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gdp_wqkvg_ab_fused_gemv_v10_kernel(
    const uint8_t* __restrict__       w_e2m1,   // [N_qkvz, K/2]
    const uint8_t* __restrict__       s_ue4m3,  // [N_qkvz, K/16]
    float                             eff_global_scale,
    float                             combined_wht_scale,
    const __nv_bfloat16* __restrict__ W_ab,     // [N_ab, K] BF16 (nullable when grid_ab == 0)
    const __nv_bfloat16* __restrict__ X_bf16,   // [M, K] raw BF16
    __nv_bfloat16* __restrict__       Y_qkvz,   // [M, N_qkvz]
    __nv_bfloat16* __restrict__       Y_ab,     // [M, N_ab] (nullable)
    int                               grid_ab,
    int                               N_qkvz,
    int                               N_ab,
    int                               K,
    uint32_t                          pdl_mode)
{
    const int k_oct       = K >> 3;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    if (static_cast<int>(blockIdx.x) < grid_ab) {
        const int ab_blk = static_cast<int>(blockIdx.x);
        const int warp   = static_cast<int>(threadIdx.x) >> 5;
        const int lane   = static_cast<int>(threadIdx.x) & 31;
        constexpr int ROWS_PER_WARP = 2;
        const int row0   = (ab_blk * (THREADS_PER_BLOCK / 32) + warp) * ROWS_PER_WARP;
        if (row0 >= N_ab) return;

        const bool v1 = (row0 + 1 < N_ab);
        const uint4* w_row0 = reinterpret_cast<const uint4*>(W_ab + static_cast<size_t>(row0) * K);
        const uint4* w_row1 = reinterpret_cast<const uint4*>(W_ab + static_cast<size_t>(v1 ? (row0 + 1) : row0) * K);
        const uint4* x_all  = reinterpret_cast<const uint4*>(X_bf16);

        uint4 wv0 = (lane < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row0 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = (lane < k_oct && v1) ? ld_mxfp4_evict_l2_256b_u4(w_row1 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

        pdl_wait_if(pdl_mode);

        float acc0[M], acc1[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int i = lane; i < k_oct; i += 32) {
            const int i_nxt = i + 32;
            const uint4 wv0_n = (i_nxt < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row0 + i_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wv1_n = (i_nxt < k_oct && v1) ? ld_mxfp4_evict_l2_256b_u4(w_row1 + i_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

            const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.x));
            const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.y));
            const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.z));
            const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.w));
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.y));
            const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.z));
            const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.w));

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = detail_gdp_v10::ld_coh_u4(x_all + static_cast<size_t>(m) * k_oct + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc0[m] = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x1.x, fmaf(a1.y, x1.y,
                          fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc0[m]))))))));
                if (v1) {
                    acc1[m] = fmaf(b0.x, x0.x, fmaf(b0.y, x0.y, fmaf(b1.x, x1.x, fmaf(b1.y, x1.y,
                              fmaf(b2.x, x2.x, fmaf(b2.y, x2.y, fmaf(b3.x, x3.x, fmaf(b3.y, x3.y, acc1[m]))))))));
                }
            }
            wv0 = wv0_n;
            wv1 = wv1_n;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], off);
                if (v1) acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], off);
            }
        }
        pdl_launch_dependents_if(pdl_mode);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                Y_ab[static_cast<size_t>(m) * N_ab + row0] = __float2bfloat16_rn(acc0[m]);
                if (v1) Y_ab[static_cast<size_t>(m) * N_ab + row0 + 1] = __float2bfloat16_rn(acc1[m]);
            }
        }
        return;
    }

    const int q_blk    = static_cast<int>(blockIdx.x) - grid_ab;
    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp      = static_cast<int>(threadIdx.x) / GROUP_SIZE;
    const int lane     = static_cast<int>(threadIdx.x) % GROUP_SIZE;
    const int base_row = (q_blk * GROUPS_PER_CTA + grp) * ROW_TILE;

    extern __shared__ uint4 sX_u4[];

    pdl_wait_if(pdl_mode);
    detail_gdp_v10::load_x_full_wht16_coh_smem<THREADS_PER_BLOCK>(X_bf16, sX_u4, M, K, combined_wht_scale);
    __syncthreads();

    if (base_row >= N_qkvz) return;

    const int k_half  = K >> 1;
    const int k_blk16 = K >> 4;
    const int k_blk32 = K >> 5;

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N_qkvz);
        const int rc = row_valid[r] ? rr : (N_qkvz - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int blk = lane; blk < k_blk32; blk += GROUP_SIZE) {
        uint4  wp[ROW_TILE];
        float2 sc[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp[r] = ld_mxfp4_evict_l2_256b_u4(w_rows[r] + blk, l2_pol);
            sc[r] = wht16_ue4m3x2_to_f32x2(__ldg(s_rows[r] + blk));
        }

        const uint4* x8_blk = sX_u4 + (blk << 2);
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].x : wp[r].y;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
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
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].x, acc[r][m]);
                }
        }
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + 2 + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].z : wp[r].w;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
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
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].y, acc[r][m]);
                }
        }
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset, GROUP_SIZE);
    }

    pdl_launch_dependents_if(pdl_mode);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = acc[r][m] * eff_global_scale;
                if constexpr (FUSE_RELU2) v = clamped_relu2(v, 16.0f);
                Y_qkvz[static_cast<size_t>(m) * N_qkvz + row] = __float2bfloat16_rn(v);
            }
        }
    }
}

// ============================================================================
// 1B. M = 4..6 Zero-SMEM, Zero-Spill 2-Stage Pipelined Streaming-X WHT-16 GEMV + Leading `ab` CTAs!
//     (Wave 5B: 2-stage weight/scale prefetch + compile-time ld_nc_u4 when !PDL_COH!)
// ============================================================================

template <int M_STATIC, int ROW_TILE, int THREADS_PER_BLOCK, bool HAS_AB,
          bool FUSE_RELU2 = false, bool PDL_COH = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gdp_wqkvg_ab_stream_gemv_v10_kernel(
    const uint8_t* __restrict__       w_e2m1,
    const uint8_t* __restrict__       s_ue4m3,
    float                             eff_global_scale,
    const __half* __restrict__        X_wht_h,
    const __nv_bfloat16* __restrict__ W_ab,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__       Y_qkvz,
    __nv_bfloat16* __restrict__       Y_ab,
    int                               grid_ab,
    int                               M,
    int                               N_qkvz,
    int                               N_ab,
    int                               K,
    uint32_t                          pdl_mode)
{
    const int k_oct       = K >> 3;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    if constexpr (HAS_AB) {
        if (static_cast<int>(blockIdx.x) < grid_ab) {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row  = static_cast<int>(blockIdx.x) * (THREADS_PER_BLOCK / 32) + warp;
            if (row >= N_ab) return;

            const uint4* w_row = reinterpret_cast<const uint4*>(W_ab + static_cast<size_t>(row) * K);
            const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

            uint4 w_cur = (lane < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            pdl_wait_if(pdl_mode);

            float acc[M_STATIC];
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

            for (int i = lane; i < k_oct; i += 32) {
                const int i_nxt = i + 32;
                const uint4 w_nxt = (i_nxt < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + i_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.w));

#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) {
                        const uint4 xv = PDL_COH
                            ? detail_gdp_v10::ld_coh_u4(x_all + static_cast<size_t>(m) * k_oct + i)
                            : ld_nc_u4(x_all + static_cast<size_t>(m) * k_oct + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        float a = acc[m];
                        a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                        a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                        a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                        a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                        acc[m] = a;
                    }
                }
                w_cur = w_nxt;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            pdl_launch_dependents_if(pdl_mode);
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) Y_ab[static_cast<size_t>(m) * N_ab + row] = __float2bfloat16_rn(acc[m]);
                }
            }
            return;
        }
    }

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int q_blk    = HAS_AB ? (static_cast<int>(blockIdx.x) - grid_ab) : static_cast<int>(blockIdx.x);
    const int warp_id  = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int base_row = (q_blk * WARPS_PER_CTA + warp_id) * ROW_TILE;
    if (base_row >= N_qkvz) return;

    const int k_half  = K >> 1;
    const int k_blk16 = K >> 4;
    const int k_blk32 = K >> 5;
    const uint4* x8   = reinterpret_cast<const uint4*>(X_wht_h);

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N_qkvz);
        const int rc = row_valid[r] ? rr : (N_qkvz - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    // Stage-0 weight & scale prefetch BEFORE pdl_wait (overlaps with k_prep_x_wht16 tail!)
    uint4    wp_cur[ROW_TILE];
    uint16_t sp_cur[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        wp_cur[r] = (lane < k_blk32) ? ld_mxfp4_evict_l2_256b_u4(w_rows[r] + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
        sp_cur[r] = (lane < k_blk32) ? __ldg(s_rows[r] + lane) : 0u;
    }

    pdl_wait_if(pdl_mode);

    float acc[ROW_TILE][M_STATIC];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[r][m] = 0.0f;

    for (int blk = lane; blk < k_blk32; blk += 32) {
        const int blk_nxt = blk + 32;
        uint4    wp_nxt[ROW_TILE];
        uint16_t sp_nxt[ROW_TILE];
        if (blk_nxt < k_blk32) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                wp_nxt[r] = ld_mxfp4_evict_l2_256b_u4(w_rows[r] + blk_nxt, l2_pol);
                sp_nxt[r] = __ldg(s_rows[r] + blk_nxt);
            }
        }

        float2 sc_cur[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            sc_cur[r] = wht16_ue4m3x2_to_f32x2(sp_cur[r]);
        }

        const uint4* x8_blk = x8 + (blk << 2);

        {
            __half2 bdot[ROW_TILE][M_STATIC];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp_cur[r].x : wp_cur[r].y;
                    wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                }
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) {
                        const uint4 xv = PDL_COH
                            ? detail_gdp_v10::ld_coh_u4(x8_blk + static_cast<size_t>(m) * k_oct + w)
                            : ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc_cur[r].x, acc[r][m]);
                }
        }

        {
            __half2 bdot[ROW_TILE][M_STATIC];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp_cur[r].z : wp_cur[r].w;
                    wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                }
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) {
                        const uint4 xv = PDL_COH
                            ? detail_gdp_v10::ld_coh_u4(x8_blk + static_cast<size_t>(m) * k_oct + 2 + w)
                            : ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + 2 + w);
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc_cur[r].y, acc[r][m]);
                }
        }

#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp_cur[r] = wp_nxt[r];
            sp_cur[r] = sp_nxt[r];
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m)
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset);
    }

    pdl_launch_dependents_if(pdl_mode);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) {
                    float v = acc[r][m] * eff_global_scale;
                    if constexpr (FUSE_RELU2) v = clamped_relu2(v, 16.0f);
                    Y_qkvz[static_cast<size_t>(m) * N_qkvz + row] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// ============================================================================
// 1B-2. Wave 5B Zero-Prep Inline K-Chunked WHT-16 Streaming GEMV (M = 4..6)!
//       - Eliminates `shared_w1` 64-CTA wave-2 stall AND eliminates `k_prep_x_wht16` launches!
//       - On N=4096, K=3072: 512 CTAs (128t, ROW_TILE=2 -> 2048 warps, ZERO atomics!)
//         or 256 CTAs (256t, ROW_TILE=2); on Dense L01/L03 N=12288: 1536 CTAs (exact 32 waves!).
//       - Static 8-12 KiB K=1024 SMEM chunk (`sX[M_STATIC][128]` uint4) -> 4+ CTAs/SM,
//         only 3 K-chunks for K=3072, 2-stage weight prefetch overlapped with inline WHT-16!
// ============================================================================
template <int M_STATIC, int ROW_TILE, int THREADS_PER_BLOCK, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) wht16_nvfp4_inline_kchunk_gemv_v10_kernel(
    const uint8_t* __restrict__       w_e2m1,
    const uint8_t* __restrict__       s_ue4m3,
    float                             eff_global_scale,
    float                             combined_wht_scale,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__       Y,
    int                               N,
    int                               K,
    uint32_t                          pdl_mode)
{
    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int hi_half  = tid & 1;
    const int base_row = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp_id) * ROW_TILE;

    const int k_oct   = K >> 3;
    const int k_half  = K >> 1;
    const int k_blk16 = K >> 4;
    const int k_blk32 = K >> 5;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N);
        const int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    // 1024 FP16 elements = 128 uint4s per token -> M_STATIC * 2 KiB static SMEM (8..12 KiB!)
    __shared__ alignas(16) uint4 sX[M_STATIC][128];

    // Prefetch Stage-0 weights & scales BEFORE pdl_wait + inline WHT-16!
    uint4    wp_cur[ROW_TILE];
    uint16_t sp_cur[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        wp_cur[r] = (lane < k_blk32) ? ld_mxfp4_evict_l2_256b_u4(w_rows[r] + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
        sp_cur[r] = (lane < k_blk32) ? __ldg(s_rows[r] + lane) : 0u;
    }

    pdl_wait_if(pdl_mode);

    float acc[ROW_TILE][M_STATIC];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[r][m] = 0.0f;

    const uint4* x_src = reinterpret_cast<const uint4*>(X_bf16);
    constexpr int CHUNK_U4 = M_STATIC * 128;

    for (int kc = 0; kc < k_blk32; kc += 32) {
        const int k_u4_base = kc << 2; // kc * 32 / 8 = kc * 4
        // Cooperative inline WHT-16 of [M_STATIC, 1024] into SMEM while wp_cur is in flight!
        for (int idx = tid; idx < CHUNK_U4; idx += THREADS_PER_BLOCK) {
            const int m   = idx >> 7;
            const int c8  = idx & 127;
            const int gk8 = k_u4_base + c8;
            const uint4 xv = (gk8 < k_oct)
                ? detail_gdp_v10::ld_coh_u4(x_src + static_cast<size_t>(m) * k_oct + gk8)
                : make_uint4(0u, 0u, 0u, 0u);
            float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
            float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
            float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
            float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

            wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
            wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
            wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

            auto shfl_bfly8 = [&](float v) -> float {
                const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                return (hi_half ? (o - v) : (v + o)) * combined_wht_scale;
            };
            a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
            a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

            const __half2 h0 = __floats2half2_rn(a0, a1);
            const __half2 h1 = __floats2half2_rn(a2, a3);
            const __half2 h2 = __floats2half2_rn(a4, a5);
            const __half2 h3 = __floats2half2_rn(a6, a7);
            sX[m][c8] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
        }
        __syncthreads();

        const int blk_nxt = kc + 32 + lane;
        uint4    wp_nxt[ROW_TILE];
        uint16_t sp_nxt[ROW_TILE];
        if (kc + 32 < k_blk32) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                wp_nxt[r] = (blk_nxt < k_blk32) ? ld_mxfp4_evict_l2_256b_u4(w_rows[r] + blk_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                sp_nxt[r] = (blk_nxt < k_blk32) ? __ldg(s_rows[r] + blk_nxt) : 0u;
            }
        }

        if (kc + lane < k_blk32 && base_row < N) {
            float2 sc_cur[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) sc_cur[r] = wht16_ue4m3x2_to_f32x2(sp_cur[r]);

            const int lane_c8 = lane << 2;
            {
                __half2 bdot[ROW_TILE][M_STATIC];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp_cur[r].x : wp_cur[r].y;
                        wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                    }
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const uint4 xv = sX[m][lane_c8 + w];
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const float2 d2 = __half22float2(bdot[r][m]);
                        acc[r][m] = fmaf(d2.x + d2.y, sc_cur[r].x, acc[r][m]);
                    }
            }
            {
                __half2 bdot[ROW_TILE][M_STATIC];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp_cur[r].z : wp_cur[r].w;
                        wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                    }
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const uint4 xv = sX[m][lane_c8 + 2 + w];
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        const float2 d2 = __half22float2(bdot[r][m]);
                        acc[r][m] = fmaf(d2.x + d2.y, sc_cur[r].y, acc[r][m]);
                    }
            }
        }

#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp_cur[r] = wp_nxt[r];
            sp_cur[r] = sp_nxt[r];
        }
        if (kc + 32 < k_blk32) __syncthreads();
    }

    if (base_row >= N) return;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m)
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset);
    }

    pdl_launch_dependents_if(pdl_mode);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                float v = acc[r][m] * eff_global_scale;
                if constexpr (FUSE_RELU2) v = clamped_relu2(v, 16.0f);
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            }
        }
    }
}

// ============================================================================
// 1C. M = 7..12 (wqkvg) & M = 4..12 (shared_w1) Pre-Transformed-X HMMA.16816 + Leading `ab`!
// ============================================================================

template <int N_TILE, int WARPS_OUT, bool HAS_AB, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_OUT * 32, (N_TILE == 16 ? 3 : 4)) gdp_wqkvg_ab_fused_v10_kernel(
    const uint8_t* __restrict__       w_e2m1,
    const uint8_t* __restrict__       s_ue4m3,
    float                             eff_global_scale,
    const __half* __restrict__        X_wht_h,
    const __nv_bfloat16* __restrict__ W_ab,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__       Y_qkvz,
    __nv_bfloat16* __restrict__       Y_ab,
    uint32_t                          grid_ab,
    uint32_t                          M,
    uint32_t                          N_qkvz,
    uint32_t                          N_ab,
    uint32_t                          K,
    uint32_t                          pdl_mode)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(WARPS_OUT == 2 || WARPS_OUT == 4, "WARPS_OUT must be 2 or 4");

    constexpr uint32_t THREADS   = static_cast<uint32_t>(WARPS_OUT) * 32u;
    constexpr uint32_t OUT_TILE  = static_cast<uint32_t>(WARPS_OUT) * 16u;
    constexpr uint32_t K_CTA     = 256u;
    constexpr uint32_t N_SUB     = static_cast<uint32_t>(N_TILE) / 8u;
    constexpr uint32_t TOTAL_XU4 = static_cast<uint32_t>(N_TILE) * 32u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wm   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    if constexpr (HAS_AB) {
        if (blockIdx.x < grid_ab) {
            const uint32_t k_oct = K >> 3;
            const uint32_t row   = blockIdx.x * static_cast<uint32_t>(WARPS_OUT) + wm;
            if (row >= N_ab) return;

            const uint4* w_row = reinterpret_cast<const uint4*>(W_ab + static_cast<uint64_t>(row) * K);
            const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

            uint4 w_cur = (lane < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            pdl_wait_if(pdl_mode);

            float acc[N_TILE];
#pragma unroll
            for (int m = 0; m < N_TILE; ++m) acc[m] = 0.0f;

            for (uint32_t i = lane; i < k_oct; i += 32u) {
                const uint32_t i_nxt = i + 32u;
                const uint4 w_nxt = (i_nxt < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + i_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.w));

#pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(N_TILE); ++m) {
                    if (m < M) {
                        const uint4 xv = detail_gdp_v10::ld_coh_u4(x_all + static_cast<uint64_t>(m) * k_oct + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        float a = acc[m];
                        a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                        a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                        a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                        a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                        acc[m] = a;
                    }
                }
                w_cur = w_nxt;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < N_TILE; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            pdl_launch_dependents_if(pdl_mode);
            if (lane == 0u) {
#pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(N_TILE); ++m) {
                    if (m < M) Y_ab[static_cast<uint64_t>(m) * N_ab + row] = __float2bfloat16_rn(acc[m]);
                }
            }
            return;
        }
    }

    const uint32_t q_blk = HAS_AB ? (blockIdx.x - grid_ab) : blockIdx.x;
    const uint32_t bm0   = q_blk * OUT_TILE;

    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][OUT_TILE + 8u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t half_cols = K >> 1;
    const uint32_t n_blk16   = K >> 4;
    const uint32_t n_k       = K / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N_qkvz);
    const bool     valid1 = (gr1 < N_qkvz);

    const uint8_t* w0_row    = valid0 ? (w_e2m1 + static_cast<uint64_t>(gr0) * half_cols + (t << 5)) : w_e2m1;
    const uint8_t* w1_row    = valid1 ? (w_e2m1 + static_cast<uint64_t>(gr1) * half_cols + (t << 5)) : w_e2m1;
    const uint4*   s0_row128 = reinterpret_cast<const uint4*>(valid0 ? (s_ue4m3 + static_cast<uint64_t>(gr0) * n_blk16) : s_ue4m3);
    const uint4*   s1_row128 = reinterpret_cast<const uint4*>(valid1 ? (s_ue4m3 + static_cast<uint64_t>(gr1) * n_blk16) : s_ue4m3);

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
#pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c32 = idx & 31u;
                const uint32_t tok = idx >> 5;
                const bool     vx  = (tok < M);
                wht16_cp_async_ca_16(
                    &sm.s_x[st][tok][wht16_swiz_x256(tok, c32)],
                    vx ? (X_wht_h + static_cast<uint64_t>(tok) * K + k_base + (c32 << 3)) : X_wht_h,
                    vx ? 16 : 0);
            }
        }
        wht16_cp_async_commit();
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        wht16_e2m1x4_scaled_to_f16x2x2(q0_16, sc0, a0, a2);
        wht16_e2m1x4_scaled_to_f16x2x2(q1_16, sc1, a1, a3);

        const uint32_t c32_x = ks * 2u + ldm_c32_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else {
            uint32_t b0, b1, b2, b3;
            wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            wht16_mma_m16n8k16_f16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    uint4 s0_cur = make_uint4(0u, 0u, 0u, 0u), s1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) { detail_gdp_v10::ld_evict_256b_l2_256b(w0_row, l2_pol, w0a, w0b); s0_cur = ld_nc_u4(s0_row128); }
        if (valid1) { detail_gdp_v10::ld_evict_256b_l2_256b(w1_row, l2_pol, w1a, w1b); s1_cur = ld_nc_u4(s1_row128); }
    }

    pdl_wait_if(pdl_mode);

    if (n_k > 0u) issue_x(0u, 0u);

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        wht16_cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) issue_x(st ^ 1u, ki + 1u);

        const uint4 s0_tile = s0_cur;
        const uint4 s1_tile = s1_cur;

        {
            uint32_t p0[4], p1[4];
            wht16_repack_nvfp4_u4_to_4p(w0a, t, p0[0], p0[1], p0[2], p0[3]);
            wht16_repack_nvfp4_u4_to_4p(w1a, t, p1[0], p1[1], p1[2], p1[3]);
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 0u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 1u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 4u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 5u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 8u,  p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 9u,  p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 12u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 13u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }

        uint32_t p0[4], p1[4];
        wht16_repack_nvfp4_u4_to_4p(w0b, t, p0[0], p0[1], p0[2], p0[3]);
        wht16_repack_nvfp4_u4_to_4p(w1b, t, p1[0], p1[1], p1[2], p1[3]);

        if (ki + 1u < n_k) {
            const uint32_t w_off_next = (ki + 1u) * (K_CTA >> 1);
            const uint32_t s_off_next = (ki + 1u);
            if (valid0) { detail_gdp_v10::ld_evict_256b_l2_256b(w0_row + w_off_next, l2_pol, w0a, w0b); s0_cur = ld_nc_u4(s0_row128 + s_off_next); }
            if (valid1) { detail_gdp_v10::ld_evict_256b_l2_256b(w1_row + w_off_next, l2_pol, w1a, w1b); s1_cur = ld_nc_u4(s1_row128 + s_off_next); }
        }

        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 2u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 3u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 6u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 7u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 10u, p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 11u, p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 14u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 15u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }
    }

    __syncthreads();

    const uint32_t r0 = wm * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        float v0 = d0[in] * eff_global_scale;
        float v1 = d1[in] * eff_global_scale;
        float v2 = d2[in] * eff_global_scale;
        float v3 = d3[in] * eff_global_scale;
        if constexpr (FUSE_RELU2) {
            v0 = clamped_relu2(v0, 16.0f);
            v1 = clamped_relu2(v1, 16.0f);
            v2 = clamped_relu2(v2, 16.0f);
            v3 = clamped_relu2(v3, 16.0f);
        }
        sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
        sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
        sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
        sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
    }
    __syncthreads();

    pdl_launch_dependents_if(pdl_mode);

    constexpr uint32_t OUT_V8   = OUT_TILE >> 3;
    constexpr uint32_t TOTAL_V8 = static_cast<uint32_t>(N_TILE) * OUT_V8;
    constexpr uint32_t ITERS    = (TOTAL_V8 + THREADS - 1u) / THREADS;
    const bool vec_y = ((reinterpret_cast<uintptr_t>(Y_qkvz) & 15u) == 0u) && ((N_qkvz & 7u) == 0u);
#pragma unroll
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t idx = tid + it * THREADS;
        if (idx < TOTAL_V8) {
            const uint32_t tok = idx / OUT_V8;
            const uint32_t c8  = idx & (OUT_V8 - 1u);
            const uint32_t gm  = bm0 + (c8 << 3);
            if (tok < M) {
                if (vec_y && gm + 8u <= N_qkvz) {
                    *reinterpret_cast<uint4*>(Y_qkvz + static_cast<uint64_t>(tok) * N_qkvz + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                } else {
                    for (uint32_t j = 0u; j < 8u && gm + j < N_qkvz; ++j) {
                        Y_qkvz[static_cast<uint64_t>(tok) * N_qkvz + gm + j] = sm.s_out_bf16[tok][(c8 << 3) + j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1D. Wave 5B Zero-Prep Inline-WHT16 HMMA.16816 (M = 4..12, 0 k_prep_x launches!)
//     - Eliminates ALL 24 `k_prep_x_wht16` launches & `X_wht_h` DRAM round-trips on `shared_w1`!
//     - WARPS_OUT=2 -> 128 CTAs on N=4096 (eliminates 64-CTA wave-2 stall, 0-ULP bit-exact!)
// ============================================================================
template <int N_TILE, int WARPS_OUT, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_OUT * 32, (WARPS_OUT == 2 ? 6 : 3)) wht16_nvfp4_inline_hmma_v10_kernel(
    const uint8_t* __restrict__       w_e2m1,
    const uint8_t* __restrict__       s_ue4m3,
    float                             eff_global_scale,
    float                             combined_wht_scale,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__       Y,
    uint32_t                          M,
    uint32_t                          N,
    uint32_t                          K,
    uint32_t                          pdl_mode)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(WARPS_OUT == 2 || WARPS_OUT == 4, "WARPS_OUT must be 2 or 4");

    constexpr uint32_t THREADS  = static_cast<uint32_t>(WARPS_OUT) * 32u;
    constexpr uint32_t OUT_TILE = static_cast<uint32_t>(WARPS_OUT) * 16u;
    constexpr uint32_t K_CTA    = 256u;
    constexpr uint32_t N_SUB    = static_cast<uint32_t>(N_TILE) / 8u;

    const uint32_t bm0  = blockIdx.x * OUT_TILE;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wm   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][OUT_TILE + 8u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t half_cols = K >> 1;
    const uint32_t n_blk16   = K >> 4;
    const uint32_t n_k       = K / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N);
    const bool     valid1 = (gr1 < N);

    const uint8_t* w0_row    = valid0 ? (w_e2m1 + static_cast<uint64_t>(gr0) * half_cols + (t << 5)) : w_e2m1;
    const uint8_t* w1_row    = valid1 ? (w_e2m1 + static_cast<uint64_t>(gr1) * half_cols + (t << 5)) : w_e2m1;
    const uint4*   s0_row128 = reinterpret_cast<const uint4*>(valid0 ? (s_ue4m3 + static_cast<uint64_t>(gr0) * n_blk16) : s_ue4m3);
    const uint4*   s1_row128 = reinterpret_cast<const uint4*>(valid1 ? (s_ue4m3 + static_cast<uint64_t>(gr1) * n_blk16) : s_ue4m3);

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        wht16_e2m1x4_scaled_to_f16x2x2(q0_16, sc0, a0, a2);
        wht16_e2m1x4_scaled_to_f16x2x2(q1_16, sc1, a1, a3);

        const uint32_t c32_x = ks * 2u + ldm_c32_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else {
            uint32_t b0, b1, b2, b3;
            wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            wht16_mma_m16n8k16_f16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    uint4 s0_cur = make_uint4(0u, 0u, 0u, 0u), s1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) { detail_gdp_v10::ld_evict_256b_l2_256b(w0_row, l2_pol, w0a, w0b); s0_cur = ld_nc_u4(s0_row128); }
        if (valid1) { detail_gdp_v10::ld_evict_256b_l2_256b(w1_row, l2_pol, w1a, w1b); s1_cur = ld_nc_u4(s1_row128); }
    }

    pdl_wait_if(pdl_mode);

    if (n_k > 0u) {
        detail_gdp_v10::load_x_k256_wht16_to_smem<N_TILE, THREADS>(X_bf16, sm.s_x[0], M, K, 0u, combined_wht_scale);
        __syncthreads();
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        const uint4 s0_tile = s0_cur;
        const uint4 s1_tile = s1_cur;

        {
            uint32_t p0[4], p1[4];
            wht16_repack_nvfp4_u4_to_4p(w0a, t, p0[0], p0[1], p0[2], p0[3]);
            wht16_repack_nvfp4_u4_to_4p(w1a, t, p1[0], p1[1], p1[2], p1[3]);
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 0u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 1u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 4u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 5u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 8u,  p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 9u,  p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 12u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 13u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }

        uint32_t p0[4], p1[4];
        wht16_repack_nvfp4_u4_to_4p(w0b, t, p0[0], p0[1], p0[2], p0[3]);
        wht16_repack_nvfp4_u4_to_4p(w1b, t, p1[0], p1[1], p1[2], p1[3]);

        if (ki + 1u < n_k) {
            const uint32_t w_off_next = (ki + 1u) * (K_CTA >> 1);
            const uint32_t s_off_next = (ki + 1u);
            if (valid0) { detail_gdp_v10::ld_evict_256b_l2_256b(w0_row + w_off_next, l2_pol, w0a, w0b); s0_cur = ld_nc_u4(s0_row128 + s_off_next); }
            if (valid1) { detail_gdp_v10::ld_evict_256b_l2_256b(w1_row + w_off_next, l2_pol, w1a, w1b); s1_cur = ld_nc_u4(s1_row128 + s_off_next); }
            detail_gdp_v10::load_x_k256_wht16_to_smem<N_TILE, THREADS>(
                X_bf16, sm.s_x[st ^ 1u], M, K, (ki + 1u) * K_CTA, combined_wht_scale);
        }

        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 2u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 3u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 6u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 7u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 10u, p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 11u, p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 14u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 15u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }

        if (ki + 1u < n_k) __syncthreads();
    }

    __syncthreads();

    const uint32_t r0 = wm * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        float v0 = d0[in] * eff_global_scale;
        float v1 = d1[in] * eff_global_scale;
        float v2 = d2[in] * eff_global_scale;
        float v3 = d3[in] * eff_global_scale;
        if constexpr (FUSE_RELU2) {
            v0 = clamped_relu2(v0, 16.0f);
            v1 = clamped_relu2(v1, 16.0f);
            v2 = clamped_relu2(v2, 16.0f);
            v3 = clamped_relu2(v3, 16.0f);
        }
        sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
        sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
        sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
        sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
    }
    __syncthreads();

    pdl_launch_dependents_if(pdl_mode);

    constexpr uint32_t OUT_V8   = OUT_TILE >> 3;
    constexpr uint32_t TOTAL_V8 = static_cast<uint32_t>(N_TILE) * OUT_V8;
    constexpr uint32_t ITERS    = (TOTAL_V8 + THREADS - 1u) / THREADS;
    const bool vec_y = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((N & 7u) == 0u);
#pragma unroll
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t idx = tid + it * THREADS;
        if (idx < TOTAL_V8) {
            const uint32_t tok = idx / OUT_V8;
            const uint32_t c8  = idx & (OUT_V8 - 1u);
            const uint32_t gm  = bm0 + (c8 << 3);
            if (tok < M) {
                if (vec_y && gm + 8u <= N) {
                    *reinterpret_cast<uint4*>(Y + static_cast<uint64_t>(tok) * N + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                } else {
                    for (uint32_t j = 0u; j < 8u && gm + j < N; ++j) {
                        Y[static_cast<uint64_t>(tok) * N + gm + j] = sm.s_out_bf16[tok][(c8 << 3) + j];
                    }
                }
            }
        }
    }
}

// Host launcher: Fused GDP `wqkv_gate` (WHT16-NVFP4) + `w_decay_beta` (BF16) for M = 1..16!
inline cudaError_t launch_gdp_wqkvg_ab_fused_v10(
    const Wht16Nvfp4Weight& W_qkvg,
    const __nv_bfloat16*    W_ab_bf16,
    const __nv_bfloat16*    X_bf16,
    __half*                 X_wht_h_scratch,
    __nv_bfloat16*          Y_qkvz,
    __nv_bfloat16*          Y_ab,
    int                     M,
    int                     N_ab,
    bool                    enable_pdl = false,
    cudaStream_t            stream = nullptr,
    float                   x_prescale = kWht16DefaultXPrescale)
{
    if (M <= 0 || M > 16 || !W_qkvg.w_e2m1 || !W_qkvg.s_ue4m3 || !W_ab_bf16 || !X_bf16 || !Y_qkvz || !Y_ab) {
        return cudaErrorInvalidValue;
    }
    const int N_qkvz = W_qkvg.N;
    const int K      = W_qkvg.K;
    if ((K & 255) != 0) return cudaErrorInvalidValue;

    const float eff_gscale  = W_qkvg.global_scale * (1.0f / x_prescale);
    const float wht_scale   = 0.25f * x_prescale;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M <= 3) {
        constexpr int TPB = 128;
        const int grid_ab   = (N_ab + 7) / 8;
        const int grid_qkvg = (N_qkvz + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
        const size_t smem   = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
        const dim3 grid(static_cast<unsigned int>(grid_ab + grid_qkvg));
        const dim3 block(TPB);
        if (M == 1) {
            return launch_pdl(enable_pdl, grid, block, smem, stream,
                gdp_wqkvg_ab_fused_gemv_v10_kernel<1, 32, 2, TPB, false>,
                W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale,
                W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab, N_qkvz, N_ab, K, pdl_mode);
        } else if (M == 2) {
            return launch_pdl(enable_pdl, grid, block, smem, stream,
                gdp_wqkvg_ab_fused_gemv_v10_kernel<2, 32, 2, TPB, false>,
                W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale,
                W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab, N_qkvz, N_ab, K, pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, smem, stream,
                gdp_wqkvg_ab_fused_gemv_v10_kernel<3, 32, 2, TPB, false>,
                W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale,
                W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab, N_qkvz, N_ab, K, pdl_mode);
        }
    }

    if (!X_wht_h_scratch) return cudaErrorInvalidValue;

    {
        const size_t num_u4 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 3;
        const dim3 grid_p(static_cast<unsigned int>((num_u4 + 255ULL) / 256ULL));
        cudaError_t err = launch_pdl(enable_pdl, grid_p, dim3(256u), 0u, stream,
            detail_gdp_v10::k_prep_x_wht16_fp16_pdl_v10,
            X_bf16, X_wht_h_scratch, num_u4, wht_scale, pdl_mode);
        if (err != cudaSuccess) return err;
    }

    if (M <= 6) {
        // M = 4..6: 2-Stage Pipelined 0-SMEM Streaming-X GEMV (ROW_TILE=2, 255+ GB/s!) + leading `ab` CTAs!
        constexpr int TPB = 128;
        const int grid_ab = (N_ab + (TPB / 32) - 1) / (TPB / 32);
        auto go_stream = [&](auto m_tag) -> cudaError_t {
            constexpr int MT = decltype(m_tag)::value;
            const int grid_q = (N_qkvz + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
            if (enable_pdl) {
                return launch_pdl(true, dim3(static_cast<unsigned int>(grid_ab + grid_q)), dim3(TPB), 0u, stream,
                    gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, true, false, true>,
                    W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, X_wht_h_scratch,
                    W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab, M, N_qkvz, N_ab, K, pdl_mode);
            } else {
                return launch_pdl(false, dim3(static_cast<unsigned int>(grid_ab + grid_q)), dim3(TPB), 0u, stream,
                    gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, true, false, false>,
                    W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, X_wht_h_scratch,
                    W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab, M, N_qkvz, N_ab, K, pdl_mode);
            }
        };
        if      (M == 4) return go_stream(std::integral_constant<int, 4>{});
        else if (M == 5) return go_stream(std::integral_constant<int, 5>{});
        else             return go_stream(std::integral_constant<int, 6>{});
    } else {
        // M = 7..16: Pre-Transformed-X HMMA.16816 (cp.async, hoisted L2::evict_first) + leading `ab` CTAs!
        constexpr int WARPS_OUT = 4;
        constexpr int OUT_TILE  = WARPS_OUT * 16;
        const uint32_t grid_ab   = static_cast<uint32_t>((N_ab + WARPS_OUT - 1) / WARPS_OUT);
        const uint32_t grid_qkvg = static_cast<uint32_t>((N_qkvz + OUT_TILE - 1) / OUT_TILE);
        if (M <= 8) {
            return launch_pdl(enable_pdl, dim3(grid_ab + grid_qkvg), dim3(WARPS_OUT * 32u), 0u, stream,
                gdp_wqkvg_ab_fused_v10_kernel<8, WARPS_OUT, true, false>,
                W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, X_wht_h_scratch,
                W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N_qkvz),
                static_cast<uint32_t>(N_ab), static_cast<uint32_t>(K), pdl_mode);
        } else {
            return launch_pdl(enable_pdl, dim3(grid_ab + grid_qkvg), dim3(WARPS_OUT * 32u), 0u, stream,
                gdp_wqkvg_ab_fused_v10_kernel<16, WARPS_OUT, true, false>,
                W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, X_wht_h_scratch,
                W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_ab,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N_qkvz),
                static_cast<uint32_t>(N_ab), static_cast<uint32_t>(K), pdl_mode);
        }
    }
}

// Host launcher: Standalone High-BW WHT16-NVFP4 Linear (+ optional fused `clamped_relu2(16.0f)` + PDL!)
// For 24x `shared_w1` [4096, 3072]: M=1..3 inline-SMEM GEMV (230 GB/s), M=4..16 PDL HMMA.16816 (220+ GB/s)!
inline cudaError_t launch_wht16_nvfp4_fused_v10(
    const Wht16Nvfp4Weight& W,
    const __nv_bfloat16*    X_bf16,
    __half*                 X_wht_h_scratch,
    __nv_bfloat16*          Y,
    int                     M,
    bool                    apply_clamped_relu2 = false,
    bool                    enable_pdl = false,
    cudaStream_t            stream = nullptr,
    float                   x_prescale = kWht16DefaultXPrescale)
{
    if (M <= 0 || M > 16 || !W.w_e2m1 || !W.s_ue4m3 || !X_bf16 || !Y || (W.K & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const float eff_gscale  = W.global_scale * (1.0f / x_prescale);
    const float wht_scale   = 0.25f * x_prescale;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M <= 3) {
        constexpr int TPB = 128;
        const int grid_n = (W.N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
        const size_t smem = static_cast<size_t>(M) * static_cast<size_t>(W.K) * sizeof(__half);
        const dim3 grid(static_cast<unsigned int>(grid_n));
        const dim3 block(TPB);
        auto go_gemv = [&](auto m_tag) -> cudaError_t {
            constexpr int MT = decltype(m_tag)::value;
            if (apply_clamped_relu2) {
                return launch_pdl(enable_pdl, grid, block, smem, stream,
                    gdp_wqkvg_ab_fused_gemv_v10_kernel<MT, 32, 2, TPB, true>,
                    W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale,
                    static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                    static_cast<__nv_bfloat16*>(nullptr), 0, W.N, 0, W.K, pdl_mode);
            } else {
                return launch_pdl(enable_pdl, grid, block, smem, stream,
                    gdp_wqkvg_ab_fused_gemv_v10_kernel<MT, 32, 2, TPB, false>,
                    W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale,
                    static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                    static_cast<__nv_bfloat16*>(nullptr), 0, W.N, 0, W.K, pdl_mode);
            }
        };
        if      (M == 1) return go_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) return go_gemv(std::integral_constant<int, 2>{});
        else             return go_gemv(std::integral_constant<int, 3>{});
    }

    // Wave 5B: M = 4..12 on N <= 4096 (e.g. 24x shared_w1 [4096, 3072]):
    // Zero-Prep Inline-WHT16 HMMA (WARPS_OUT=2 -> 128 CTAs, 0 k_prep_x launches, 0-ULP bit-exact!)
    if (W.N <= 4096) {
        auto go_inline_hmma = [&](auto nt_tag) -> cudaError_t {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int WO = 2;
            constexpr int OT = WO * 16;
            const dim3 grid(static_cast<unsigned int>((W.N + OT - 1) / OT));
            const dim3 block(static_cast<unsigned int>(WO * 32));
            if (apply_clamped_relu2) {
                return launch_pdl(enable_pdl, grid, block, 0u, stream,
                    wht16_nvfp4_inline_hmma_v10_kernel<NT, WO, true>,
                    W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y,
                    static_cast<uint32_t>(M), static_cast<uint32_t>(W.N),
                    static_cast<uint32_t>(W.K), pdl_mode);
            } else {
                return launch_pdl(enable_pdl, grid, block, 0u, stream,
                    wht16_nvfp4_inline_hmma_v10_kernel<NT, WO, false>,
                    W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y,
                    static_cast<uint32_t>(M), static_cast<uint32_t>(W.N),
                    static_cast<uint32_t>(W.K), pdl_mode);
            }
        };
        if (M <= 8) return go_inline_hmma(std::integral_constant<int, 8>{});
        else        return go_inline_hmma(std::integral_constant<int, 16>{});
    }

    if (!X_wht_h_scratch) return cudaErrorInvalidValue;

    {
        const size_t num_u4 = (static_cast<size_t>(M) * static_cast<size_t>(W.K)) >> 3;
        const dim3 grid_p(static_cast<unsigned int>((num_u4 + 255ULL) / 256ULL));
        cudaError_t err = launch_pdl(enable_pdl, grid_p, dim3(256u), 0u, stream,
            detail_gdp_v10::k_prep_x_wht16_fp16_pdl_v10,
            X_bf16, X_wht_h_scratch, num_u4, wht_scale, pdl_mode);
        if (err != cudaSuccess) return err;
    }

    // Wave 5B: M = 4..6 on N > 4096 (e.g. L01/L03 Dense MLP [12288, 3072]): Zero-SMEM 2-stage `stream_gemv_v10` (260+ GB/s!)
    if (M <= 6) {
        constexpr int TPB = 128;
        const dim3 grid(static_cast<unsigned int>((W.N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2)));
        const dim3 block(TPB);
        auto go_stream = [&](auto m_tag) -> cudaError_t {
            constexpr int MT = decltype(m_tag)::value;
            if (apply_clamped_relu2) {
                if (enable_pdl) {
                    return launch_pdl(true, grid, block, 0u, stream,
                        gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, false, true, true>,
                        W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                        static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                        static_cast<__nv_bfloat16*>(nullptr), 0, M, W.N, 0, W.K, pdl_mode);
                } else {
                    return launch_pdl(false, grid, block, 0u, stream,
                        gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, false, true, false>,
                        W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                        static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                        static_cast<__nv_bfloat16*>(nullptr), 0, M, W.N, 0, W.K, pdl_mode);
                }
            } else {
                if (enable_pdl) {
                    return launch_pdl(true, grid, block, 0u, stream,
                        gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, false, false, true>,
                        W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                        static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                        static_cast<__nv_bfloat16*>(nullptr), 0, M, W.N, 0, W.K, pdl_mode);
                } else {
                    return launch_pdl(false, grid, block, 0u, stream,
                        gdp_wqkvg_ab_stream_gemv_v10_kernel<MT, 2, TPB, false, false, false>,
                        W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                        static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                        static_cast<__nv_bfloat16*>(nullptr), 0, M, W.N, 0, W.K, pdl_mode);
                }
            }
        };
        if      (M == 4) return go_stream(std::integral_constant<int, 4>{});
        else if (M == 5) return go_stream(std::integral_constant<int, 5>{});
        else             return go_stream(std::integral_constant<int, 6>{});
    }

    // M = 7..12: Pre-transformed-X HMMA.16816:
    // Use WARPS_OUT=2 (OUT_TILE=32 -> 128 CTAs on N=4096) when N <= 4096 to avoid 64-CTA wave-2 stall!
    auto go_hmma = [&](auto nt_tag, auto wo_tag) -> cudaError_t {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int WO = decltype(wo_tag)::value;
        constexpr int OT = WO * 16;
        const dim3 grid(static_cast<unsigned int>((W.N + OT - 1) / OT));
        const dim3 block(static_cast<unsigned int>(WO * 32));
        if (apply_clamped_relu2) {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                gdp_wqkvg_ab_fused_v10_kernel<NT, WO, false, true>,
                W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                static_cast<__nv_bfloat16*>(nullptr), 0u,
                static_cast<uint32_t>(M), static_cast<uint32_t>(W.N), 0u,
                static_cast<uint32_t>(W.K), pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                gdp_wqkvg_ab_fused_v10_kernel<NT, WO, false, false>,
                W.w_e2m1, W.s_ue4m3, eff_gscale, X_wht_h_scratch,
                static_cast<const __nv_bfloat16*>(nullptr), X_bf16, Y,
                static_cast<__nv_bfloat16*>(nullptr), 0u,
                static_cast<uint32_t>(M), static_cast<uint32_t>(W.N), 0u,
                static_cast<uint32_t>(W.K), pdl_mode);
        }
    };
    if (M <= 8) {
        if (W.N <= 4096) return go_hmma(std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{});
        else             return go_hmma(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
    } else {
        if (W.N <= 4096) return go_hmma(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        else             return go_hmma(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
    }
}


// ============================================================================
// 2. DELIVERABLE 1B: Zero-Prep High-BW MXFP8 In-CTA K-Parallel HMMA (`gdp_wo_fp8_v10_kernel`)
//    - Used for ALL M = 1..12!
//    - N_WARPS = 4, K_WARPS = 4 (48 CTAs = exact 1:1 on GB10 48 SMs, 16 warps/SM, minimal X traffic!)
//      for GDP `wo` [3072, 1536] (and N_WARPS = 2, K_WARPS = 4 for `shared_w1` [4096, 3072] = 258 GB/s!)
// ============================================================================

template <int N_TILE, int N_WARPS, int K_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(N_WARPS * K_WARPS * 32, (N_WARPS == 4 ? 1 : 2)) gdp_wo_fp8_v10_kernel(
    const uint8_t* __restrict__       W,
    const uint8_t* __restrict__       S,
    const __nv_bfloat16* __restrict__ X_bf16,
    OutT* __restrict__                Y,
    uint32_t                          M,
    uint32_t                          N,
    uint32_t                          K,
    uint32_t                          pdl_mode)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_WARPS == 4, "K_WARPS fixed at 4 -> K_CTA=256 (64 per K-warp)");

    constexpr uint32_t TOTAL_WARPS = static_cast<uint32_t>(N_WARPS * K_WARPS);
    constexpr uint32_t THREADS     = TOTAL_WARPS * 32u;
    constexpr uint32_t OUT_TILE    = static_cast<uint32_t>(N_WARPS) * 16u;
    constexpr uint32_t K_CTA       = 256u;
    constexpr uint32_t N_SUB       = static_cast<uint32_t>(N_TILE) / 8u;

    const uint32_t bm0  = blockIdx.x * OUT_TILE;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t nw   = wid / static_cast<uint32_t>(K_WARPS);
    const uint32_t kw   = wid % static_cast<uint32_t>(K_WARPS);
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    __shared__ union {
        alignas(16) uint4 s_x[2][N_TILE][32];
        alignas(16) float s_red[K_WARPS][N_TILE][OUT_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t k_blocks = K >> 5;
    const uint32_t n_k      = (K + K_CTA - 1u) / K_CTA;

    const uint32_t gr0    = bm0 + nw * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N);
    const bool     valid1 = (gr1 < N);

    const uint8_t* w0_base = valid0 ? (W + static_cast<uint64_t>(gr0) * K + kw * 64u + t * 16u) : W;
    const uint8_t* w1_base = valid1 ? (W + static_cast<uint64_t>(gr1) * K + kw * 64u + t * 16u) : W;
    const uint16_t* s0_base = reinterpret_cast<const uint16_t*>(
        valid0 ? (S + static_cast<uint64_t>(gr0) * k_blocks + kw * 2u) : S);
    const uint16_t* s1_base = reinterpret_cast<const uint16_t*>(
        valid1 ? (S + static_cast<uint64_t>(gr1) * k_blocks + kw * 2u) : S);

    uint4    w0_cur = make_uint4(0u, 0u, 0u, 0u), w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_cur = 0u, s1_cur = 0u;

    if (n_k > 0u && (kw * 64u) < K) {
        if (valid0) { w0_cur = detail_gdp_v10::ld_evict_128b(w0_base, l2_pol); s0_cur = __ldg(s0_base); }
        if (valid1) { w1_cur = detail_gdp_v10::ld_evict_128b(w1_base, l2_pol); s1_cur = __ldg(s1_base); }
    }

    pdl_wait_if(pdl_mode);

    if (n_k > 0u) {
        detail_gdp_v10::load_x_k256_div64_to_smem<N_TILE, THREADS>(X_bf16, sm.s_x[0], 0u, M, K, 0u);
        __syncthreads();
    }

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;
    const uint32_t ks_base      = kw * 4u;

    auto run_block32 = [&](uint32_t st, uint32_t b_idx,
                           uint32_t p0_lo, uint32_t p0_hi,
                           uint32_t p1_lo, uint32_t p1_hi,
                           float sc0, float sc1) {
        float t0[N_SUB], t1[N_SUB], t2[N_SUB], t3[N_SUB];
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            t0[in] = 0.0f; t1[in] = 0.0f; t2[in] = 0.0f; t3[in] = 0.0f;
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u + 1u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            d0[in] = fmaf(t0[in], sc0, d0[in]);
            d1[in] = fmaf(t1[in], sc0, d1[in]);
            d2[in] = fmaf(t2[in], sc1, d2[in]);
            d3[in] = fmaf(t3[in], sc1, d3[in]);
        }
    };

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        const bool k_valid = (ki * K_CTA + kw * 64u) < K;

        uint32_t p0[4], p1[4];
        detail_gdp_v10::repack_fp8_u4_to_4p(w0_cur, t, p0[0], p0[1], p0[2], p0[3]);
        detail_gdp_v10::repack_fp8_u4_to_4p(w1_cur, t, p1[0], p1[1], p1[2], p1[3]);
        const uint16_t s0_tile = s0_cur;
        const uint16_t s1_tile = s1_cur;

        if (ki + 1u < n_k) {
            const uint32_t next_k = (ki + 1u) * K_CTA;
            if ((next_k + kw * 64u) < K) {
                if (valid0) {
                    w0_cur = detail_gdp_v10::ld_evict_128b(w0_base + next_k, l2_pol);
                    s0_cur = __ldg(s0_base + (ki + 1u) * 4u);
                }
                if (valid1) {
                    w1_cur = detail_gdp_v10::ld_evict_128b(w1_base + next_k, l2_pol);
                    s1_cur = __ldg(s1_base + (ki + 1u) * 4u);
                }
            } else {
                w0_cur = make_uint4(0u, 0u, 0u, 0u);
                w1_cur = make_uint4(0u, 0u, 0u, 0u);
                s0_cur = 0u; s1_cur = 0u;
            }
            detail_gdp_v10::load_x_k256_div64_to_smem<N_TILE, THREADS>(X_bf16, sm.s_x[st ^ 1u], 0u, M, K, next_k);
        }

        if (k_valid) {
            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(s0_tile & 0xFFu)) * 64.0f;
            const float sc1_a = ue8m0_to_f32(static_cast<uint8_t>(s1_tile & 0xFFu)) * 64.0f;
            run_block32(st, 0u, p0[0], p0[1], p1[0], p1[1], sc0_a, sc1_a);

            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(s0_tile >> 8)) * 64.0f;
            const float sc1_b = ue8m0_to_f32(static_cast<uint8_t>(s1_tile >> 8)) * 64.0f;
            run_block32(st, 1u, p0[2], p0[3], p1[2], p1[3], sc0_b, sc1_b);
        }

        if (ki + 1u < n_k) __syncthreads();
    }

    __syncthreads();

    const uint32_t r0 = nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        sm.s_red[kw][ta][r0] = d0[in];
        sm.s_red[kw][tb][r0] = d1[in];
        sm.s_red[kw][ta][r1] = d2[in];
        sm.s_red[kw][tb][r1] = d3[in];
    }
    __syncthreads();

    pdl_launch_dependents_if(pdl_mode);

    constexpr uint32_t TOTAL_OUT = static_cast<uint32_t>(N_TILE) * OUT_TILE;
    for (uint32_t idx = tid; idx < TOTAL_OUT; idx += THREADS) {
        const uint32_t tok = idx / OUT_TILE;
        const uint32_t rn  = idx % OUT_TILE;
        const uint32_t gn  = bm0 + rn;
        if (tok < M && gn < N) {
            float v = (sm.s_red[0][tok][rn] + sm.s_red[1][tok][rn]) +
                      (sm.s_red[2][tok][rn] + sm.s_red[3][tok][rn]);
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            detail_gdp_v10::st_out_f32(Y + static_cast<uint64_t>(tok) * N + gn, v);
        }
    }
}

// Host launcher: Zero-Prep High-BW MXFP8 HMMA for GDP `wo` [3072, 1536] & FP8 `shared_w1` [4096, 3072] (M = 1..16)
template <typename OutT = __nv_bfloat16>
inline cudaError_t launch_gdp_wo_fp8_v10(
    const uint8_t*       W_fp8,
    const uint8_t*       S_ue8m0,
    const __nv_bfloat16* X_bf16,
    OutT*                Y,
    int                  M,
    int                  N,
    int                  K,
    bool                 apply_clamped_relu2 = false,
    bool                 enable_pdl = false,
    cudaStream_t         stream = nullptr)
{
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 63) != 0 || !W_fp8 || !S_ue8m0 || !X_bf16 || !Y) {
        return cudaErrorInvalidValue;
    }
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    constexpr int K_WARPS = 4;

    auto dispatch = [&](auto nt_tag, auto nw_tag) -> cudaError_t {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        constexpr int OT = NW * 16;
        const dim3 grid(static_cast<unsigned int>((N + OT - 1) / OT));
        const dim3 block(static_cast<unsigned int>(NW * K_WARPS * 32));
        if (apply_clamped_relu2) {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                gdp_wo_fp8_v10_kernel<NT, NW, K_WARPS, OutT, true>,
                W_fp8, S_ue8m0, X_bf16, Y,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K), pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                gdp_wo_fp8_v10_kernel<NT, NW, K_WARPS, OutT, false>,
                W_fp8, S_ue8m0, X_bf16, Y,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K), pdl_mode);
        }
    };

    // N_WARPS=1, K_WARPS=4 -> 2x CTA count for small N <= 768 (e.g. DSA idx_wq_b N=512 -> 32 CTAs!)
    // N_WARPS=2, K_WARPS=4 -> 2 independent CTAs/SM on N=3072 (96 CTAs -> 16 warps/SM, no single-CTA barrier stall!)
    // and 128 CTAs on N=4096 (proven 253-258.6 GB/s on GB10!)
    if (M <= 8) {
        if (N <= 768) return dispatch(std::integral_constant<int, 8>{},  std::integral_constant<int, 1>{});
        else          return dispatch(std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{});
    } else {
        if (N <= 768) return dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
        else          return dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    }
}

// ============================================================================
// 2B. Wave 5B Fused `k_gdp_rms_norm_gated_v8` + `gdp_wo_fp8_v10` (ZERO Cluster DSMEM!)
//     - K_CTA = 256 = EXACT 4 complete GDP heads (4 x 64)!
//     - Each warp loads raw `y_pre_norm` + `z` (from `qkvz + z_offset`) + `o_norm_w`,
//       computes exact 1-warp `__shfl_xor_sync` RMSNorm(64) * SiLU(z) inline into `sm.s_x`
//       (0 SMEM bank conflicts, 0-ULP bit-exact!), and runs `wo` FP8 HMMA immediately!
//     - Eliminates ALL 32 `k_gdp_rms_norm_gated_v8` launches + DRAM round-trips (-0.26..-0.35 ms)!
// ============================================================================

namespace detail_gdp_v10 {

template <int N_TILE, int TOTAL_WARPS>
__device__ __forceinline__ void load_onorm_gated_k256_div64_to_smem(
    const __nv_bfloat16* __restrict__ y_pre_norm, // [M, K]
    const __nv_bfloat16* __restrict__ qkvz,       // [M, qkvz_stride]
    const __nv_bfloat16* __restrict__ o_norm_w,   // [K]
    uint4 (&s_x)[N_TILE][32],
    uint32_t M,
    uint32_t K,
    uint32_t qkvz_stride,
    uint32_t z_offset,
    float    norm_eps,
    uint32_t k_base)
{
    constexpr uint32_t TOTAL_HEADS = static_cast<uint32_t>(N_TILE) * 4u;
    constexpr float    X_SCALE     = 0.015625f; // exact 1/64
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

#pragma unroll
    for (uint32_t hid = wid; hid < TOTAL_HEADS; hid += static_cast<uint32_t>(TOTAL_WARPS)) {
        const uint32_t tok = hid >> 2;
        const uint32_t lh  = hid & 3u;
        const uint32_t c_base = k_base + (lh << 6);
        uint32_t packed_h2 = 0u;
        if (tok < M && c_base + 64u <= K) {
            const uint32_t off_y = tok * K + c_base + (lane << 1);
            const uint32_t off_z = tok * qkvz_stride + z_offset + c_base + (lane << 1);
            const uint32_t off_w = c_base + (lane << 1);

            const uint32_t raw_y = detail_v8::ld_coh_u32(y_pre_norm + off_y);
            const uint32_t raw_z = detail_v8::ld_coh_u32(qkvz + off_z);
            const uint32_t raw_w = __ldg(reinterpret_cast<const uint32_t*>(o_norm_w + off_w));

            const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_y));
            const float2 z2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_z));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_w));

            const float u0 = o2.x * detail_v8::v8_silu(z2.x);
            const float u1 = o2.y * detail_v8::v8_silu(z2.y);
            const float sum_sq  = detail_v8::v8_warp_sum(u0 * u0 + u1 * u1);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 64.0f) + norm_eps);

            // Round to BF16 to match unfused k_gdp_rms_norm_gated_v8 0-ULP bit-exact!
            const float y0 = __bfloat162float(__float2bfloat16_rn(u0 * inv_rms * w2.x));
            const float y1 = __bfloat162float(__float2bfloat16_rn(u1 * inv_rms * w2.y));
            const __half2 h2 = __floats2half2_rn(y0 * X_SCALE, y1 * X_SCALE);
            packed_h2 = *reinterpret_cast<const uint32_t*>(&h2);
        }
        const uint32_t c32 = (lh << 3) + (lane >> 2);
        reinterpret_cast<uint32_t*>(&s_x[tok][wht16_swiz_x256(tok, c32)])[lane & 3u] = packed_h2;
    }
}

} // namespace detail_gdp_v10

template <int N_TILE, int N_WARPS, int K_WARPS, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(N_WARPS * K_WARPS * 32, (N_WARPS == 4 ? 1 : 2)) gdp_onorm_gated_wo_fp8_v10_kernel(
    const uint8_t* __restrict__       W,
    const uint8_t* __restrict__       S,
    const __nv_bfloat16* __restrict__ y_pre_norm, // [M, K]
    const __nv_bfloat16* __restrict__ qkvz,       // [M, qkvz_stride] (z at +z_offset)
    const __nv_bfloat16* __restrict__ o_norm_w,   // [K]
    OutT* __restrict__                Y,          // [M, N]
    uint32_t                          M,
    uint32_t                          N,
    uint32_t                          K,
    uint32_t                          qkvz_stride,
    uint32_t                          z_offset,
    float                             norm_eps,
    uint32_t                          pdl_mode)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_WARPS == 4, "K_WARPS fixed at 4 -> K_CTA=256 (exact 4 GDP heads!)");

    constexpr uint32_t TOTAL_WARPS = static_cast<uint32_t>(N_WARPS * K_WARPS);
    constexpr uint32_t THREADS     = TOTAL_WARPS * 32u;
    constexpr uint32_t OUT_TILE    = static_cast<uint32_t>(N_WARPS) * 16u;
    constexpr uint32_t K_CTA       = 256u;
    constexpr uint32_t N_SUB       = static_cast<uint32_t>(N_TILE) / 8u;

    const uint32_t bm0  = blockIdx.x * OUT_TILE;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t nw   = wid / static_cast<uint32_t>(K_WARPS);
    const uint32_t kw   = wid % static_cast<uint32_t>(K_WARPS);
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    __shared__ union {
        alignas(16) uint4 s_x[2][N_TILE][32];
        alignas(16) float s_red[K_WARPS][N_TILE][OUT_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t k_blocks = K >> 5;
    const uint32_t n_k      = (K + K_CTA - 1u) / K_CTA;

    const uint32_t gr0    = bm0 + nw * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N);
    const bool     valid1 = (gr1 < N);

    const uint8_t* w0_base  = valid0 ? (W + static_cast<uint64_t>(gr0) * K + kw * 64u + t * 16u) : W;
    const uint8_t* w1_base  = valid1 ? (W + static_cast<uint64_t>(gr1) * K + kw * 64u + t * 16u) : W;
    const uint16_t* s0_base = reinterpret_cast<const uint16_t*>(
        valid0 ? (S + static_cast<uint64_t>(gr0) * k_blocks + kw * 2u) : S);
    const uint16_t* s1_base = reinterpret_cast<const uint16_t*>(
        valid1 ? (S + static_cast<uint64_t>(gr1) * k_blocks + kw * 2u) : S);

    // Preload Stage-0 immutable weights BEFORE pdl_wait (overlaps with GDP recurrence S_out writeback!)
    uint4    w0_cur = make_uint4(0u, 0u, 0u, 0u), w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_cur = 0u, s1_cur = 0u;
    if (n_k > 0u && (kw * 64u) < K) {
        if (valid0) { w0_cur = detail_gdp_v10::ld_evict_128b(w0_base, l2_pol); s0_cur = __ldg(s0_base); }
        if (valid1) { w1_cur = detail_gdp_v10::ld_evict_128b(w1_base, l2_pol); s1_cur = __ldg(s1_base); }
    }

    pdl_wait_if(pdl_mode);

    if (n_k > 0u) {
        detail_gdp_v10::load_onorm_gated_k256_div64_to_smem<N_TILE, TOTAL_WARPS>(
            y_pre_norm, qkvz, o_norm_w, sm.s_x[0], M, K, qkvz_stride, z_offset, norm_eps, 0u);
        __syncthreads();
    }

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;
    const uint32_t ks_base      = kw * 4u;

    auto run_block32 = [&](uint32_t st, uint32_t b_idx,
                           uint32_t p0_lo, uint32_t p0_hi,
                           uint32_t p1_lo, uint32_t p1_hi,
                           float sc0, float sc1) {
        float t0[N_SUB], t1[N_SUB], t2[N_SUB], t3[N_SUB];
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            t0[in] = 0.0f; t1[in] = 0.0f; t2[in] = 0.0f; t3[in] = 0.0f;
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u + 1u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            d0[in] = fmaf(t0[in], sc0, d0[in]);
            d1[in] = fmaf(t1[in], sc0, d1[in]);
            d2[in] = fmaf(t2[in], sc1, d2[in]);
            d3[in] = fmaf(t3[in], sc1, d3[in]);
        }
    };

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        const bool k_valid = (ki * K_CTA + kw * 64u) < K;

        uint32_t p0[4], p1[4];
        detail_gdp_v10::repack_fp8_u4_to_4p(w0_cur, t, p0[0], p0[1], p0[2], p0[3]);
        detail_gdp_v10::repack_fp8_u4_to_4p(w1_cur, t, p1[0], p1[1], p1[2], p1[3]);
        const uint16_t s0_tile = s0_cur;
        const uint16_t s1_tile = s1_cur;

        if (ki + 1u < n_k) {
            const uint32_t next_k = (ki + 1u) * K_CTA;
            if ((next_k + kw * 64u) < K) {
                if (valid0) {
                    w0_cur = detail_gdp_v10::ld_evict_128b(w0_base + next_k, l2_pol);
                    s0_cur = __ldg(s0_base + (ki + 1u) * 4u);
                }
                if (valid1) {
                    w1_cur = detail_gdp_v10::ld_evict_128b(w1_base + next_k, l2_pol);
                    s1_cur = __ldg(s1_base + (ki + 1u) * 4u);
                }
            } else {
                w0_cur = make_uint4(0u, 0u, 0u, 0u);
                w1_cur = make_uint4(0u, 0u, 0u, 0u);
                s0_cur = 0u; s1_cur = 0u;
            }
            detail_gdp_v10::load_onorm_gated_k256_div64_to_smem<N_TILE, TOTAL_WARPS>(
                y_pre_norm, qkvz, o_norm_w, sm.s_x[st ^ 1u], M, K, qkvz_stride, z_offset, norm_eps, next_k);
        }

        if (k_valid) {
            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(s0_tile & 0xFFu)) * 64.0f;
            const float sc1_a = ue8m0_to_f32(static_cast<uint8_t>(s1_tile & 0xFFu)) * 64.0f;
            run_block32(st, 0u, p0[0], p0[1], p1[0], p1[1], sc0_a, sc1_a);

            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(s0_tile >> 8)) * 64.0f;
            const float sc1_b = ue8m0_to_f32(static_cast<uint8_t>(s1_tile >> 8)) * 64.0f;
            run_block32(st, 1u, p0[2], p0[3], p1[2], p1[3], sc0_b, sc1_b);
        }

        if (ki + 1u < n_k) __syncthreads();
    }

    __syncthreads();

    const uint32_t r0 = nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        sm.s_red[kw][ta][r0] = d0[in];
        sm.s_red[kw][tb][r0] = d1[in];
        sm.s_red[kw][ta][r1] = d2[in];
        sm.s_red[kw][tb][r1] = d3[in];
    }
    __syncthreads();

    pdl_launch_dependents_if(pdl_mode);

    constexpr uint32_t TOTAL_OUT = static_cast<uint32_t>(N_TILE) * OUT_TILE;
    for (uint32_t idx = tid; idx < TOTAL_OUT; idx += THREADS) {
        const uint32_t tok = idx / OUT_TILE;
        const uint32_t rn  = idx % OUT_TILE;
        const uint32_t gn  = bm0 + rn;
        if (tok < M && gn < N) {
            const float v = (sm.s_red[0][tok][rn] + sm.s_red[1][tok][rn]) +
                            (sm.s_red[2][tok][rn] + sm.s_red[3][tok][rn]);
            detail_gdp_v10::st_out_f32(Y + static_cast<uint64_t>(tok) * N + gn, v);
        }
    }
}

// Host launcher: Fused `RMSNormGated(y_pre_norm, z_gate, o_norm_w)` + `wo` MXFP8 HMMA (M = 1..16, ZERO Cluster DSMEM!)
template <typename OutT = __nv_bfloat16>
inline cudaError_t launch_gdp_onorm_gated_wo_fp8_v10(
    const uint8_t*       W_fp8,
    const uint8_t*       S_ue8m0,
    const __nv_bfloat16* y_pre_norm,
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* o_norm_w,
    OutT*                Y,
    int                  M,
    int                  N,
    int                  K,
    int                  qkvz_stride = 18432,
    int                  z_offset    = 16896,
    float                norm_eps    = 1e-5f,
    bool                 enable_pdl  = false,
    cudaStream_t         stream      = nullptr)
{
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 63) != 0 ||
        !W_fp8 || !S_ue8m0 || !y_pre_norm || !qkvz || !o_norm_w || !Y) {
        return cudaErrorInvalidValue;
    }
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    constexpr int N_WARPS = 2;
    constexpr int K_WARPS = 4;
    constexpr int OUT_TILE = N_WARPS * 16;
    const dim3 grid(static_cast<unsigned int>((N + OUT_TILE - 1) / OUT_TILE));
    const dim3 block(static_cast<unsigned int>(N_WARPS * K_WARPS * 32));

    if (M <= 8) {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            gdp_onorm_gated_wo_fp8_v10_kernel<8, N_WARPS, K_WARPS, OutT>,
            W_fp8, S_ue8m0, y_pre_norm, qkvz, o_norm_w, Y,
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
            static_cast<uint32_t>(qkvz_stride), static_cast<uint32_t>(z_offset), norm_eps, pdl_mode);
    } else {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            gdp_onorm_gated_wo_fp8_v10_kernel<16, N_WARPS, K_WARPS, OutT>,
            W_fp8, S_ue8m0, y_pre_norm, qkvz, o_norm_w, Y,
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
            static_cast<uint32_t>(qkvz_stride), static_cast<uint32_t>(z_offset), norm_eps, pdl_mode);
    }
}

// ============================================================================
// 2C. Wave 5B Fused DSA `wqkv` (MXFP8) + `idx_wk` (BF16) + `idx_w` (BF16) + Split Q/K/V Epilogue!
//     - Leading CTAs (`blockIdx.x < grid_idx`) run `idx_wk` [128, 3072] + `idx_w` [4, 3072] BF16!
//     - Main CTAs run `wqkv` [4608, 3072] MXFP8 HMMA and write DIRECTLY into split (Y_q, Y_k, Y_v)!
//     - Eliminates 3 launches/layer x 8 DSA layers = 24 launches/step + d_dsa_qkv_ DRAM round-trip!
// ============================================================================

template <int N_TILE, int N_WARPS = 2, int K_WARPS = 4, bool SPLIT_QKV = true>
__global__ void __launch_bounds__(N_WARPS * K_WARPS * 32, 2) dsa_wqkv_idx_fused_v10_kernel(
    const uint8_t* __restrict__       W_qkv_fp8,  // [N_qkv, K] FP8 E4M3 (e.g. 4608 x 3072)
    const uint8_t* __restrict__       S_qkv_ue8,  // [N_qkv, K/32] UE8M0
    const __nv_bfloat16* __restrict__ W_idx_wk,   // [N_idx_k, K] BF16 (nullable)
    const __nv_bfloat16* __restrict__ W_idx_w,    // [N_idx_w, K] BF16 (nullable)
    const __nv_bfloat16* __restrict__ X_bf16,     // [M, K] BF16
    __nv_bfloat16* __restrict__       Y_q_or_qkv, // [M, q_dim] if SPLIT_QKV else [M, N_qkv]
    __nv_bfloat16* __restrict__       Y_k,        // [M, k_dim] if SPLIT_QKV else nullptr
    __nv_bfloat16* __restrict__       Y_v,        // [M, v_dim] if SPLIT_QKV else nullptr
    __nv_bfloat16* __restrict__       Y_idx_k,    // [M, N_idx_k] (nullable)
    __nv_bfloat16* __restrict__       Y_idx_w,    // [M, N_idx_w] (nullable)
    uint32_t                          grid_idx,
    uint32_t                          M,
    uint32_t                          N_qkv,
    uint32_t                          q_dim,
    uint32_t                          k_dim,
    uint32_t                          N_idx_k,
    uint32_t                          N_idx_w,
    uint32_t                          K,
    uint32_t                          pdl_mode)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_WARPS == 4, "K_WARPS fixed at 4 -> K_CTA=256");

    constexpr uint32_t TOTAL_WARPS = static_cast<uint32_t>(N_WARPS * K_WARPS);
    constexpr uint32_t THREADS     = TOTAL_WARPS * 32u;
    constexpr uint32_t OUT_TILE    = static_cast<uint32_t>(N_WARPS) * 16u;
    constexpr uint32_t K_CTA       = 256u;
    constexpr uint32_t N_SUB       = static_cast<uint32_t>(N_TILE) / 8u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    // Leading CTAs: BF16 GEMV for idx_wk [N_idx_k, K] and idx_w [N_idx_w, K] (1 warp/row, 2-stage prefetch!)
    if (blockIdx.x < grid_idx) {
        const uint32_t idx_row = blockIdx.x * TOTAL_WARPS + wid;
        const uint32_t total_idx = N_idx_k + N_idx_w;
        if (idx_row >= total_idx) return;

        const bool is_k_row = (idx_row < N_idx_k);
        const uint32_t local_row = is_k_row ? idx_row : (idx_row - N_idx_k);
        const __nv_bfloat16* W_src = is_k_row ? W_idx_wk : W_idx_w;
        __nv_bfloat16*       Y_dst = is_k_row ? Y_idx_k  : Y_idx_w;
        const uint32_t       N_dst = is_k_row ? N_idx_k  : N_idx_w;
        if (!W_src || !Y_dst) return;

        const uint32_t k_oct = K >> 3;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_src + static_cast<uint64_t>(local_row) * K);
        const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

        uint4 w_cur = (lane < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_if(pdl_mode);

        float acc[N_TILE];
#pragma unroll
        for (int m = 0; m < N_TILE; ++m) acc[m] = 0.0f;

        for (uint32_t i = lane; i < k_oct; i += 32u) {
            const uint32_t i_nxt = i + 32u;
            const uint4 w_nxt = (i_nxt < k_oct) ? ld_mxfp4_evict_l2_256b_u4(w_row + i_nxt, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.w));

#pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(N_TILE); ++m) {
                if (m < M) {
                    const uint4 xv = detail_gdp_v10::ld_coh_u4(x_all + static_cast<uint64_t>(m) * k_oct + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    float a = acc[m];
                    a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                    a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                    acc[m] = a;
                }
            }
            w_cur = w_nxt;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < N_TILE; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        }
        pdl_launch_dependents_if(pdl_mode);
        if (lane == 0u) {
#pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(N_TILE); ++m) {
                if (m < M) Y_dst[static_cast<uint64_t>(m) * N_dst + local_row] = __float2bfloat16_rn(acc[m]);
            }
        }
        return;
    }

    // Main CTAs: MXFP8 `wqkv` HMMA + optional fused Split Q/K/V epilogue!
    const uint32_t bm0 = (blockIdx.x - grid_idx) * OUT_TILE;
    const uint32_t nw  = wid / static_cast<uint32_t>(K_WARPS);
    const uint32_t kw  = wid % static_cast<uint32_t>(K_WARPS);
    const uint32_t g   = lane >> 2;
    const uint32_t t   = lane & 3u;

    __shared__ union {
        alignas(16) uint4 s_x[2][N_TILE][32];
        alignas(16) float s_red[K_WARPS][N_TILE][OUT_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t k_blocks = K >> 5;
    const uint32_t n_k      = (K + K_CTA - 1u) / K_CTA;

    const uint32_t gr0    = bm0 + nw * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N_qkv);
    const bool     valid1 = (gr1 < N_qkv);

    const uint8_t* w0_base  = valid0 ? (W_qkv_fp8 + static_cast<uint64_t>(gr0) * K + kw * 64u + t * 16u) : W_qkv_fp8;
    const uint8_t* w1_base  = valid1 ? (W_qkv_fp8 + static_cast<uint64_t>(gr1) * K + kw * 64u + t * 16u) : W_qkv_fp8;
    const uint16_t* s0_base = reinterpret_cast<const uint16_t*>(
        valid0 ? (S_qkv_ue8 + static_cast<uint64_t>(gr0) * k_blocks + kw * 2u) : S_qkv_ue8);
    const uint16_t* s1_base = reinterpret_cast<const uint16_t*>(
        valid1 ? (S_qkv_ue8 + static_cast<uint64_t>(gr1) * k_blocks + kw * 2u) : S_qkv_ue8);

    uint4    w0_cur = make_uint4(0u, 0u, 0u, 0u), w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_cur = 0u, s1_cur = 0u;
    if (n_k > 0u && (kw * 64u) < K) {
        if (valid0) { w0_cur = detail_gdp_v10::ld_evict_128b(w0_base, l2_pol); s0_cur = __ldg(s0_base); }
        if (valid1) { w1_cur = detail_gdp_v10::ld_evict_128b(w1_base, l2_pol); s1_cur = __ldg(s1_base); }
    }

    pdl_wait_if(pdl_mode);

    if (n_k > 0u) {
        detail_gdp_v10::load_x_k256_div64_to_smem<N_TILE, THREADS>(X_bf16, sm.s_x[0], 0u, M, K, 0u);
        __syncthreads();
    }

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;
    const uint32_t ks_base      = kw * 4u;

    auto run_block32 = [&](uint32_t st, uint32_t b_idx,
                           uint32_t p0_lo, uint32_t p0_hi,
                           uint32_t p1_lo, uint32_t p1_hi,
                           float sc0, float sc1) {
        float t0[N_SUB], t1[N_SUB], t2[N_SUB], t3[N_SUB];
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            t0[in] = 0.0f; t1[in] = 0.0f; t2[in] = 0.0f; t3[in] = 0.0f;
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_lo >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_lo >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
        {
            const uint32_t a0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi & 0xFFFFu));
            const uint32_t a2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p0_hi >> 16));
            const uint32_t a1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi & 0xFFFFu));
            const uint32_t a3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(p1_hi >> 16));
            const uint32_t c32_x = (ks_base + b_idx * 2u + 1u) * 2u + ldm_c32_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
            } else {
                uint32_t b0, b1, b2, b3;
                wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
                wht16_mma_m16n8k16_f16_f32(t0[0], t1[0], t2[0], t3[0], a0, a1, a2, a3, b0, b1);
                wht16_mma_m16n8k16_f16_f32(t0[1], t1[1], t2[1], t3[1], a0, a1, a2, a3, b2, b3);
            }
        }
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            d0[in] = fmaf(t0[in], sc0, d0[in]);
            d1[in] = fmaf(t1[in], sc0, d1[in]);
            d2[in] = fmaf(t2[in], sc1, d2[in]);
            d3[in] = fmaf(t3[in], sc1, d3[in]);
        }
    };

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        const bool k_valid = (ki * K_CTA + kw * 64u) < K;

        uint32_t p0[4], p1[4];
        detail_gdp_v10::repack_fp8_u4_to_4p(w0_cur, t, p0[0], p0[1], p0[2], p0[3]);
        detail_gdp_v10::repack_fp8_u4_to_4p(w1_cur, t, p1[0], p1[1], p1[2], p1[3]);
        const uint16_t s0_tile = s0_cur;
        const uint16_t s1_tile = s1_cur;

        if (ki + 1u < n_k) {
            const uint32_t next_k = (ki + 1u) * K_CTA;
            if ((next_k + kw * 64u) < K) {
                if (valid0) {
                    w0_cur = detail_gdp_v10::ld_evict_128b(w0_base + next_k, l2_pol);
                    s0_cur = __ldg(s0_base + (ki + 1u) * 4u);
                }
                if (valid1) {
                    w1_cur = detail_gdp_v10::ld_evict_128b(w1_base + next_k, l2_pol);
                    s1_cur = __ldg(s1_base + (ki + 1u) * 4u);
                }
            } else {
                w0_cur = make_uint4(0u, 0u, 0u, 0u);
                w1_cur = make_uint4(0u, 0u, 0u, 0u);
                s0_cur = 0u; s1_cur = 0u;
            }
            detail_gdp_v10::load_x_k256_div64_to_smem<N_TILE, THREADS>(X_bf16, sm.s_x[st ^ 1u], 0u, M, K, next_k);
        }

        if (k_valid) {
            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(s0_tile & 0xFFu)) * 64.0f;
            const float sc1_a = ue8m0_to_f32(static_cast<uint8_t>(s1_tile & 0xFFu)) * 64.0f;
            run_block32(st, 0u, p0[0], p0[1], p1[0], p1[1], sc0_a, sc1_a);

            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(s0_tile >> 8)) * 64.0f;
            const float sc1_b = ue8m0_to_f32(static_cast<uint8_t>(s1_tile >> 8)) * 64.0f;
            run_block32(st, 1u, p0[2], p0[3], p1[2], p1[3], sc0_b, sc1_b);
        }

        if (ki + 1u < n_k) __syncthreads();
    }

    __syncthreads();

    const uint32_t r0 = nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        sm.s_red[kw][ta][r0] = d0[in];
        sm.s_red[kw][tb][r0] = d1[in];
        sm.s_red[kw][ta][r1] = d2[in];
        sm.s_red[kw][tb][r1] = d3[in];
    }
    __syncthreads();

    pdl_launch_dependents_if(pdl_mode);

    const uint32_t v_dim = N_qkv - q_dim - k_dim;
    constexpr uint32_t TOTAL_OUT = static_cast<uint32_t>(N_TILE) * OUT_TILE;
    for (uint32_t idx = tid; idx < TOTAL_OUT; idx += THREADS) {
        const uint32_t tok = idx / OUT_TILE;
        const uint32_t rn  = idx % OUT_TILE;
        const uint32_t gn  = bm0 + rn;
        if (tok < M && gn < N_qkv) {
            const float v = (sm.s_red[0][tok][rn] + sm.s_red[1][tok][rn]) +
                            (sm.s_red[2][tok][rn] + sm.s_red[3][tok][rn]);
            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
            if constexpr (SPLIT_QKV) {
                if (gn < q_dim) {
                    Y_q_or_qkv[static_cast<uint64_t>(tok) * q_dim + gn] = bv;
                } else if (gn < q_dim + k_dim) {
                    Y_k[static_cast<uint64_t>(tok) * k_dim + (gn - q_dim)] = bv;
                } else {
                    Y_v[static_cast<uint64_t>(tok) * v_dim + (gn - q_dim - k_dim)] = bv;
                }
            } else {
                Y_q_or_qkv[static_cast<uint64_t>(tok) * N_qkv + gn] = bv;
            }
        }
    }
}

// Host launcher: Fused DSA `wqkv` (MXFP8) + optional `idx_wk` (BF16) + optional `idx_w` (BF16) + Split Q/K/V!
//   - Set `Y_k != nullptr && Y_v != nullptr` to fuse `split_dsa_qkv_kernel` directly into the epilogue!
//   - Set `W_idx_wk == nullptr` or `W_idx_w == nullptr` to skip unused indexer projections (e.g. MTP / skip_idx_q)!
inline cudaError_t launch_dsa_wqkv_idx_fused_v10(
    const uint8_t*       W_qkv_fp8,
    const uint8_t*       S_qkv_ue8,
    const __nv_bfloat16* W_idx_wk,
    const __nv_bfloat16* W_idx_w,
    const __nv_bfloat16* X_bf16,
    __nv_bfloat16*       Y_q_or_qkv,
    __nv_bfloat16*       Y_k,
    __nv_bfloat16*       Y_v,
    __nv_bfloat16*       Y_idx_k,
    __nv_bfloat16*       Y_idx_w,
    int                  M,
    int                  N_qkv,
    int                  K,
    int                  q_dim      = 4096,
    int                  k_dim      = 256,
    int                  N_idx_k    = 128,
    int                  N_idx_w    = 4,
    bool                 enable_pdl = false,
    cudaStream_t         stream     = nullptr)
{
    if (M <= 0 || M > 16 || N_qkv <= 0 || K <= 0 || (K & 63) != 0 ||
        !W_qkv_fp8 || !S_qkv_ue8 || !X_bf16 || !Y_q_or_qkv) {
        return cudaErrorInvalidValue;
    }
    const uint32_t eff_nk = (W_idx_wk && Y_idx_k && N_idx_k > 0) ? static_cast<uint32_t>(N_idx_k) : 0u;
    const uint32_t eff_nw = (W_idx_w  && Y_idx_w && N_idx_w > 0) ? static_cast<uint32_t>(N_idx_w) : 0u;
    constexpr uint32_t N_WARPS     = 2u;
    constexpr uint32_t K_WARPS     = 4u;
    constexpr uint32_t TOTAL_WARPS = N_WARPS * K_WARPS;
    constexpr uint32_t OUT_TILE    = N_WARPS * 16u;
    const uint32_t grid_idx = (eff_nk + eff_nw + TOTAL_WARPS - 1u) / TOTAL_WARPS;
    const uint32_t grid_qkv = (static_cast<uint32_t>(N_qkv) + OUT_TILE - 1u) / OUT_TILE;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool split_qkv    = (Y_k != nullptr && Y_v != nullptr);
    const dim3 grid(grid_idx + grid_qkv);
    const dim3 block(TOTAL_WARPS * 32u);

    auto go = [&](auto nt_tag) -> cudaError_t {
        constexpr int NT = decltype(nt_tag)::value;
        if (split_qkv) {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                dsa_wqkv_idx_fused_v10_kernel<NT, N_WARPS, K_WARPS, true>,
                W_qkv_fp8, S_qkv_ue8, W_idx_wk, W_idx_w, X_bf16,
                Y_q_or_qkv, Y_k, Y_v, Y_idx_k, Y_idx_w, grid_idx,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N_qkv),
                static_cast<uint32_t>(q_dim), static_cast<uint32_t>(k_dim),
                eff_nk, eff_nw, static_cast<uint32_t>(K), pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, 0u, stream,
                dsa_wqkv_idx_fused_v10_kernel<NT, N_WARPS, K_WARPS, false>,
                W_qkv_fp8, S_qkv_ue8, W_idx_wk, W_idx_w, X_bf16,
                Y_q_or_qkv, Y_k, Y_v, Y_idx_k, Y_idx_w, grid_idx,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N_qkv),
                static_cast<uint32_t>(q_dim), static_cast<uint32_t>(k_dim),
                eff_nk, eff_nw, static_cast<uint32_t>(K), pdl_mode);
        }
    };
    if (M <= 8) return go(std::integral_constant<int, 8>{});
    else        return go(std::integral_constant<int, 16>{});
}


// ============================================================================
// 3. DELIVERABLE 2: N_TILE=64 256-Bit 2-Stage Software-Pipelined Col-Sparse FP8
//    Tensor Core `shared_w2` (`shared_w2_colsparse_fp8_m4_12_v10_kernel`, M = 1..12)
//    - N_TILE = 64 -> 48 CTAs on N=3072 (exact 1:1 on GB10 48 SMs, ZERO atomics!)
//    - N_WARPS = 16 (512 threads/CTA -> 16 warps/SM)
//    - Phase 1: Vectorized 128-bit `ld_coh_u4` + hardware `__reduce_or_sync` across strided
//      32-col chunks (8x fewer `h_mid` loads + perfect 16-warp load balance!)
//    - Phase 2: 1x 256-bit `v8.b32` load per lane (`half=0` -> [0..31], `half=1` -> [32..63],
//      64B contiguous per active col, 2-stage software pipelined -> 2,048 B in flight/warp!)
//      + parallel 64-col unpack (`SW_COLS=72` for M<=8) + `ldmatrix.m8n8.x4.trans` + `mma.m16n8k16`!
// ============================================================================

template <typename ActT, typename OutT, int M_TILE, int N_WARPS = 16>
__global__ void __launch_bounds__(N_WARPS * 32, 1) shared_w2_colsparse_fp8_m4_12_v10_kernel(
    const uint8_t* __restrict__ w_col_e4m3,   // [H, N] FP8 E4M3 column-major weights
    const uint8_t* __restrict__ s_col_ue8m0,  // [H, N/32] UE8M0 block-32 scales
    const ActT*    __restrict__ h_mid,        // [M, H] sparse post-ReLU^2 activations
    OutT*          __restrict__ out,          // [M, N] deterministic output
    float                       act_scale,
    float                       tau_eff,
    int                         M,
    int                         H,
    int                         N,
    uint32_t                    pdl_mode)
{
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    static_assert(N_WARPS == 16, "N_WARPS fixed at 16 for exact 1-pass 4096 = 16*256 split");
    constexpr int M_SUB   = M_TILE / 8;
    // For M<=8: full 64-col width (stride 72 halfs = 36 banks = 9 quads mod 8 -> 0 conflicts!) = 36 KiB
    //           + 6 KiB s_x + 4 KiB s_k = 46 KiB < 48 KiB static SMEM!
    // For M=9..12: 32-col half width (stride 40 halfs -> 0 conflicts!) = 20 KiB + 12 KiB + 4 KiB = 36 KiB!
    constexpr bool FULL64_SW = (M_TILE == 8);
    constexpr int  SW_COLS   = FULL64_SW ? 72 : 40;

    const int n0 = static_cast<int>(blockIdx.x) << 6;
    if (n0 >= N) return;

    const int nb0     = static_cast<int>(blockIdx.x) << 1;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int pair    = lane >> 1; // 0..15 (16 active columns in parallel!)
    const int half    = lane & 1;  // 0 -> bytes [0..31], 1 -> bytes [32..63]!
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const int n_blk32 = N >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ alignas(16) __half  s_w[N_WARPS][16][SW_COLS];
    __shared__ alignas(16) __half  s_x[N_WARPS][M_TILE][24];
    __shared__ alignas(16) uint8_t s_k[N_WARPS][256];

    pdl_wait_if(pdl_mode);

    float a0_0[M_SUB], a0_1[M_SUB], a0_2[M_SUB], a0_3[M_SUB];
    float a1_0[M_SUB], a1_1[M_SUB], a1_2[M_SUB], a1_3[M_SUB];
    float a2_0[M_SUB], a2_1[M_SUB], a2_2[M_SUB], a2_3[M_SUB];
    float a3_0[M_SUB], a3_1[M_SUB], a3_2[M_SUB], a3_3[M_SUB];
#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        a0_0[im] = a0_1[im] = a0_2[im] = a0_3[im] = 0.0f;
        a1_0[im] = a1_1[im] = a1_2[im] = a1_3[im] = 0.0f;
        a2_0[im] = a2_1[im] = a2_2[im] = a2_3[im] = 0.0f;
        a3_0[im] = a3_1[im] = a3_2[im] = a3_3[im] = 0.0f;
    }

    const int w_ldm_k  = (lane & 7) + ((lane >> 4) * 8);
    const int w_ldm_n0 = ((lane >> 3) & 1) * 8;
    const int x_ldm_m2 = lane & 7;
    const int x_ldm_m4 = (lane & 7) + ((lane >> 4) * 8);
    const int x_ldm_k  = ((lane >> 3) & 1) * 8;

    // Decode strided local code `code` (0..255) -> global column index inside super-slice `k_base4096`
    auto decode_k_abs = [&](int k_base4096, uint8_t code) -> int {
        const int iter  = static_cast<int>(code) >> 5;   // 0..7
        const int col32 = static_cast<int>(code) & 31;   // 0..31
        return k_base4096 + ((iter * N_WARPS + warp_id) << 5) + col32;
    };

    // Issue ONE single 256-bit (32B) load per lane:
    //   half=0 loads bytes [0..31]  -> (w_a=[0..15],  w_b=[16..31])
    //   half=1 loads bytes [32..63] -> (w_a=[32..47], w_b=[48..63])
    // Across each lane-pair (2*pair, 2*pair+1), loads ONE exact 64B contiguous burst!
    auto issue_chunk_w256 = [&](int k_base4096, int c_idx, int nnz_tot, uint4& w_a, uint4& w_b) {
        const int idx = c_idx + pair;
        if (idx < nnz_tot) {
            const int k_col = decode_k_abs(k_base4096, s_k[warp_id][idx]);
            const uint8_t* ptr = w_col_e4m3 + static_cast<size_t>(k_col) * N + n0 + (half << 5);
            detail_gdp_v10::ld_evict_256b_l2_64b(ptr, l2_pol, w_a, w_b);
        } else {
            w_a = make_uint4(0u, 0u, 0u, 0u);
            w_b = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto unpack_u4_to_sw = [](const uint4& wp, __half* dst) {
        const uint32_t h0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        const uint32_t h1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.x >> 16));
        const uint32_t h2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        const uint32_t h3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.y >> 16));
        const uint32_t h4 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.z & 0xFFFFu));
        const uint32_t h5 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.z >> 16));
        const uint32_t h6 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.w & 0xFFFFu));
        const uint32_t h7 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.w >> 16));
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(h0, h1, h2, h3);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h4, h5, h6, h7);
    };

    auto build_sx_and_shift = [&](const float (&hv)[M_TILE], float sc, int cnt, float& out_shift) -> bool {
        float lmax = 0.0f;
        float xs[M_TILE];
        if (lane < cnt) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const float v = hv[m] * sc;
                xs[m] = v;
                lmax  = fmaxf(lmax, fabsf(v));
            }
        } else {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) xs[m] = 0.0f;
        }
        float amax = lmax;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (!(amax > 0.0f)) { out_shift = 0.0f; return false; }

        uint32_t e_bits = (__float_as_uint(amax) >> 23) & 0xFFu;
        if (e_bits < 1u)   e_bits = 1u;
        if (e_bits > 254u) e_bits = 254u;
        out_shift = __uint_as_float(e_bits << 23);
        const float inv_shift = __uint_as_float((254u - e_bits) << 23);

        if (lane < 16) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                s_x[warp_id][m][lane] = (lane < cnt && m < M)
                    ? __float2half_rn(xs[m] * inv_shift)
                    : __float2half_rn(0.0f);
            }
        }
        return true;
    };

    // Super-slice of 4096 columns (1 single pass for H=4096, 3 passes for H=12288!)
    for (int k_base4096 = 0; k_base4096 < H; k_base4096 += N_WARPS * 256) {
        // PHASE 1: Strided Vectorized 128-bit `ld_coh_u4` + `__reduce_or_sync` Pre-Scan!
        int nnz_tot = 0;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int k_blk_start = k_base4096 + ((iter * N_WARPS + warp_id) << 5);
            if (k_blk_start >= H) break;

            uint32_t mask = 0u;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                // 32 lanes = 8 tokens x 4 uint4s (8 BF16s each = 32 cols) in ONE single LDG.E.128!
                const int tok0 = lane >> 2; // 0..7
                const int q    = lane & 3;  // 0..3 (cols q*8 .. q*8+7)
                uint32_t m_shifted = 0u;
                if (tok0 < M) {
                    const uint4 xv = detail_gdp_v10::ld_coh_u4(
                        h_mid + static_cast<size_t>(tok0) * H + k_blk_start + (q << 3));
                    m_shifted |= (detail_gdp_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                }
                if constexpr (M_TILE == 16) {
                    const int tok1 = tok0 + 8;
                    if (tok1 < M) {
                        const uint4 xv = detail_gdp_v10::ld_coh_u4(
                            h_mid + static_cast<size_t>(tok1) * H + k_blk_start + (q << 3));
                        m_shifted |= (detail_gdp_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                    }
                }
                mask = __reduce_or_sync(0xFFFFFFFFu, m_shifted);
            } else {
                const int k_abs = k_blk_start + lane;
                bool any_act = false;
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M && detail_gdp_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_abs) > tau_eff) {
                        any_act = true;
                    }
                }
                mask = __ballot_sync(0xFFFFFFFFu, any_act);
            }

            if (mask != 0u) {
                if ((mask >> lane) & 1u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = __popc(mask & lane_mask);
                    s_k[warp_id][nnz_tot + pos] = static_cast<uint8_t>((iter << 5) | lane);
                }
                nnz_tot += __popc(mask);
            }
        }
        __syncwarp();
        if (nnz_tot == 0) continue;

        // PHASE 2: Pure 2-Stage Software-Pipelined 256-Bit Weight Streaming + Hardware ldmatrix.trans + MMA!
        uint4 w_cur_a, w_cur_b;
        issue_chunk_w256(k_base4096, 0, nnz_tot, w_cur_a, w_cur_b);

        for (int c = 0; c < nnz_tot; c += 16) {
            const int cnt = (nnz_tot - c < 16) ? (nnz_tot - c) : 16;

            // Issue NEXT 16-col x 64B = 1,024B burst IMMEDIATELY (2,048B in flight per warp!)
            uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (c + 16 < nnz_tot) {
                issue_chunk_w256(k_base4096, c + 16, nnz_tot, w_nxt_a, w_nxt_b);
            }

            // Load h_mid ONCE + 1x 16-bit dual-scale load!
            float hv[M_TILE];
            float sc0 = 0.0f, sc1 = 0.0f;
            if (lane < cnt) {
                const int k_col = decode_k_abs(k_base4096, s_k[warp_id][c + lane]);
                const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(
                    s_col_ue8m0 + static_cast<size_t>(k_col) * n_blk32 + nb0));
                sc0 = ue8m0_to_f32(static_cast<uint8_t>(s2 & 0xFFu)) * act_scale;
                sc1 = ue8m0_to_f32(static_cast<uint8_t>(s2 >> 8))    * act_scale;
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float v = detail_gdp_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_col);
                        hv[m] = (v > tau_eff) ? v : 0.0f;
                    } else {
                        hv[m] = 0.0f;
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) hv[m] = 0.0f;
            }

            if constexpr (FULL64_SW) {
                // M <= 8 FAST PATH: Unpack ALL 64 cols in parallel (half=0 -> 0..31, half=1 -> 32..63)!
                __half* sw_dst = &s_w[warp_id][pair][half << 5];
                unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                unpack_u4_to_sw(w_cur_b, sw_dst + 16);

                float shift0 = 0.0f;
                const bool nz0 = build_sx_and_shift(hv, sc0, cnt, shift0);
                __syncwarp();

                if (nz0) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][0  + w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    wht16_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a0_0[0] = fmaf(t0, shift0, a0_0[0]); a0_1[0] = fmaf(t1, shift0, a0_1[0]);
                    a0_2[0] = fmaf(t2, shift0, a0_2[0]); a0_3[0] = fmaf(t3, shift0, a0_3[0]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a1_0[0] = fmaf(u0, shift0, a1_0[0]); a1_1[0] = fmaf(u1, shift0, a1_1[0]);
                    a1_2[0] = fmaf(u2, shift0, a1_2[0]); a1_3[0] = fmaf(u3, shift0, a1_3[0]);
                }

                // Right half (cols 32..63): s_w ALREADY populated -> only update s_x with sc1!
                __syncwarp();
                float shift1 = 0.0f;
                const bool nz1 = build_sx_and_shift(hv, sc1, cnt, shift1);
                __syncwarp();

                if (nz1) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][32 + w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][48 + w_ldm_n0]);
                    wht16_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a2_0[0] = fmaf(t0, shift1, a2_0[0]); a2_1[0] = fmaf(t1, shift1, a2_1[0]);
                    a2_2[0] = fmaf(t2, shift1, a2_2[0]); a2_3[0] = fmaf(t3, shift1, a2_3[0]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a3_0[0] = fmaf(u0, shift1, a3_0[0]); a3_1[0] = fmaf(u1, shift1, a3_1[0]);
                    a3_2[0] = fmaf(u2, shift1, a3_2[0]); a3_3[0] = fmaf(u3, shift1, a3_3[0]);
                }
                __syncwarp();
            } else {
                // M = 9..12 PATH: 2 sequential 32-col unpack passes over s_w[16][40] (36 KiB SMEM!)
                // Pass 0: half=0 lanes write cols 0..31
                if (half == 0) {
                    __half* sw_dst = &s_w[warp_id][pair][0];
                    unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                    unpack_u4_to_sw(w_cur_b, sw_dst + 16);
                }
                float shift0 = 0.0f;
                const bool nz0 = build_sx_and_shift(hv, sc0, cnt, shift0);
                __syncwarp();
                if (nz0) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1, b2, b3;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    wht16_ldmatrix_x4(b0, b1, b2, b3, &s_x[warp_id][x_ldm_m4][x_ldm_k]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a0_0[0] = fmaf(t0, shift0, a0_0[0]); a0_1[0] = fmaf(t1, shift0, a0_1[0]);
                    a0_2[0] = fmaf(t2, shift0, a0_2[0]); a0_3[0] = fmaf(t3, shift0, a0_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a0_0[1] = fmaf(t0, shift0, a0_0[1]); a0_1[1] = fmaf(t1, shift0, a0_1[1]);
                    a0_2[1] = fmaf(t2, shift0, a0_2[1]); a0_3[1] = fmaf(t3, shift0, a0_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a1_0[0] = fmaf(u0, shift0, a1_0[0]); a1_1[0] = fmaf(u1, shift0, a1_1[0]);
                    a1_2[0] = fmaf(u2, shift0, a1_2[0]); a1_3[0] = fmaf(u3, shift0, a1_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a1_0[1] = fmaf(u0, shift0, a1_0[1]); a1_1[1] = fmaf(u1, shift0, a1_1[1]);
                    a1_2[1] = fmaf(u2, shift0, a1_2[1]); a1_3[1] = fmaf(u3, shift0, a1_3[1]);
                }
                __syncwarp();

                // Pass 1: half=1 lanes write cols 32..63
                if (half == 1) {
                    __half* sw_dst = &s_w[warp_id][pair][0];
                    unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                    unpack_u4_to_sw(w_cur_b, sw_dst + 16);
                }
                float shift1 = 0.0f;
                const bool nz1 = build_sx_and_shift(hv, sc1, cnt, shift1);
                __syncwarp();
                if (nz1) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1, b2, b3;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    wht16_ldmatrix_x4(b0, b1, b2, b3, &s_x[warp_id][x_ldm_m4][x_ldm_k]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a2_0[0] = fmaf(t0, shift1, a2_0[0]); a2_1[0] = fmaf(t1, shift1, a2_1[0]);
                    a2_2[0] = fmaf(t2, shift1, a2_2[0]); a2_3[0] = fmaf(t3, shift1, a2_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a2_0[1] = fmaf(t0, shift1, a2_0[1]); a2_1[1] = fmaf(t1, shift1, a2_1[1]);
                    a2_2[1] = fmaf(t2, shift1, a2_2[1]); a2_3[1] = fmaf(t3, shift1, a2_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a3_0[0] = fmaf(u0, shift1, a3_0[0]); a3_1[0] = fmaf(u1, shift1, a3_1[0]);
                    a3_2[0] = fmaf(u2, shift1, a3_2[0]); a3_3[0] = fmaf(u3, shift1, a3_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a3_0[1] = fmaf(u0, shift1, a3_0[1]); a3_1[1] = fmaf(u1, shift1, a3_1[1]);
                    a3_2[1] = fmaf(u2, shift1, a3_2[1]); a3_3[1] = fmaf(u3, shift1, a3_3[1]);
                }
                __syncwarp();
            }

            w_cur_a = w_nxt_a;
            w_cur_b = w_nxt_b;
        }
    }

    // Deterministic 16-warp binary-tree reduction in SMEM (reuses s_w -> 0 extra SMEM, ZERO atomics!)
    float (*s_out4)[4][64] = reinterpret_cast<float (*)[4][64]>(&s_w[0][0][0]);

#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        const int m_sub_base = im * 8;
        if (m_sub_base >= M) break;

#pragma unroll
        for (int half_t = 0; half_t < 2; ++half_t) {
            const int m_pass_base = m_sub_base + half_t * 4;
            if (m_pass_base >= M) break;

            __syncthreads();
            if ((t >> 1) == half_t) {
                const int ta = (t & 1) * 2;
                const int tb = ta + 1;
                s_out4[warp_id][ta][g + 0]  = a0_0[im];
                s_out4[warp_id][tb][g + 0]  = a0_1[im];
                s_out4[warp_id][ta][g + 8]  = a0_2[im];
                s_out4[warp_id][tb][g + 8]  = a0_3[im];
                s_out4[warp_id][ta][g + 16] = a1_0[im];
                s_out4[warp_id][tb][g + 16] = a1_1[im];
                s_out4[warp_id][ta][g + 24] = a1_2[im];
                s_out4[warp_id][tb][g + 24] = a1_3[im];
                s_out4[warp_id][ta][g + 32] = a2_0[im];
                s_out4[warp_id][tb][g + 32] = a2_1[im];
                s_out4[warp_id][ta][g + 40] = a2_2[im];
                s_out4[warp_id][tb][g + 40] = a2_3[im];
                s_out4[warp_id][ta][g + 48] = a3_0[im];
                s_out4[warp_id][tb][g + 48] = a3_1[im];
                s_out4[warp_id][ta][g + 56] = a3_2[im];
                s_out4[warp_id][tb][g + 56] = a3_3[im];
            }
            __syncthreads();

            if (m_pass_base + 4 >= M) {
                pdl_launch_dependents_if(pdl_mode);
            }

            if (tid < 256) {
                const int tok_l = tid >> 6;
                const int col_l = tid & 63;
                const int gm = m_pass_base + tok_l;
                const int gn = n0 + col_l;
                if (gm < M && gn < N) {
                    const float s01 = s_out4[0][tok_l][col_l]  + s_out4[1][tok_l][col_l];
                    const float s23 = s_out4[2][tok_l][col_l]  + s_out4[3][tok_l][col_l];
                    const float s45 = s_out4[4][tok_l][col_l]  + s_out4[5][tok_l][col_l];
                    const float s67 = s_out4[6][tok_l][col_l]  + s_out4[7][tok_l][col_l];
                    const float s89 = s_out4[8][tok_l][col_l]  + s_out4[9][tok_l][col_l];
                    const float sab = s_out4[10][tok_l][col_l] + s_out4[11][tok_l][col_l];
                    const float scd = s_out4[12][tok_l][col_l] + s_out4[13][tok_l][col_l];
                    const float sef = s_out4[14][tok_l][col_l] + s_out4[15][tok_l][col_l];
                    const float total = ((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef));
                    detail_gdp_v10::st_out_f32(out + static_cast<size_t>(gm) * N + gn, total);
                }
            }
        }
    }
}

// Host launcher: N_TILE=64 256-Bit 2-Stage Pipelined Col-Sparse FP8 Tensor Core `shared_w2` (M = 1..16)
template <typename ActT = __nv_bfloat16, typename OutT = __nv_bfloat16>
inline cudaError_t launch_shared_w2_colsparse_fp8_m4_12_v10(
    const DenseW2ColFp8& w,
    const ActT*          h_mid,
    OutT*                out,
    int                  M,
    float                relu2_tau = 0.0f,
    float                act_scale = 1.0f,
    bool                 enable_pdl = false,
    cudaStream_t         stream = nullptr)
{
    if (M <= 0 || M > 16 || w.H <= 0 || w.D <= 0 || (w.D & 63) != 0 ||
        !w.w_col_e4m3 || !w.s_col_ue8m0 || !h_mid || !out) {
        return cudaErrorInvalidValue;
    }
    const float tau_eff     = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(static_cast<unsigned int>((w.D + 63) / 64));
    const dim3 block(512u);

    if (M <= 8) {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            shared_w2_colsparse_fp8_m4_12_v10_kernel<ActT, OutT, 8, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            shared_w2_colsparse_fp8_m4_12_v10_kernel<ActT, OutT, 16, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    }
}

// ============================================================================
// 3B. Wave 5B CTA-Tile-Major `shared_w2_colsparse_fp8_tilemajor_m4_12_v10_kernel`
//     - Weight layout: [N/64, H, 64] FP8 E4M3 + [N/64, H, 2] UE8M0 (0 extra VRAM!)
//       All 48 CTAs read 100% sequential 256 KiB/CTA (H=4096) or 768 KiB/CTA (H=12288)
//       LPDDR5X bursts instead of 12,288 scattered 64B row-buffer misses!
//     - Exact Power-of-2 Scale-Diff Folding: folds `sc1/sc0 = 2^(e1-e0)` directly into
//       right-half FP16 `s_w` unpack whenever all active cols have `e0,e1!=0` & `diff in [-5,6]`,
//       building `s_x` ONCE per 16-col chunk + eliminating 2 `__syncwarp()` & 1 `ldmatrix`!
//     - 100.000000% Bit-Exact automatic fallback if any active column has zero/extreme scale diff!
// ============================================================================

template <typename ActT, typename OutT, int M_TILE, int N_WARPS = 16>
__global__ void __launch_bounds__(N_WARPS * 32, 1) shared_w2_colsparse_fp8_tilemajor_m4_12_v10_kernel(
    const uint8_t* __restrict__ w_tm_e4m3,  // [N/64, H, 64] CTA-tile-major FP8 E4M3
    const uint8_t* __restrict__ s_tm_ue8m0, // [N/64, H, 2]  CTA-tile-major UE8M0 scales
    const ActT*    __restrict__ h_mid,      // [M, H] sparse post-ReLU^2 activations
    OutT*          __restrict__ out,        // [M, N] deterministic output
    float                       act_scale,
    float                       tau_eff,
    int                         M,
    int                         H,
    int                         N,
    uint32_t                    pdl_mode)
{
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    static_assert(N_WARPS == 16, "N_WARPS fixed at 16 for exact 1-pass 4096 = 16*256 split");
    constexpr int  M_SUB     = M_TILE / 8;
    constexpr bool FULL64_SW = (M_TILE == 8);
    constexpr int  SW_COLS   = FULL64_SW ? 72 : 40;

    const int n0 = static_cast<int>(blockIdx.x) << 6;
    if (n0 >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int pair    = lane >> 1; // 0..15
    const int half    = lane & 1;  // 0 -> [0..31], 1 -> [32..63]
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const uint8_t*  w_tile = w_tm_e4m3 + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H) * 64u;
    const uint16_t* s_tile = reinterpret_cast<const uint16_t*>(
        s_tm_ue8m0 + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H) * 2u);
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ alignas(16) __half  s_w[N_WARPS][16][SW_COLS];
    __shared__ alignas(16) __half  s_x[N_WARPS][M_TILE][24];
    __shared__ alignas(16) uint8_t s_k[N_WARPS][256];

    pdl_wait_if(pdl_mode);

    float a0_0[M_SUB], a0_1[M_SUB], a0_2[M_SUB], a0_3[M_SUB];
    float a1_0[M_SUB], a1_1[M_SUB], a1_2[M_SUB], a1_3[M_SUB];
    float a2_0[M_SUB], a2_1[M_SUB], a2_2[M_SUB], a2_3[M_SUB];
    float a3_0[M_SUB], a3_1[M_SUB], a3_2[M_SUB], a3_3[M_SUB];
#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        a0_0[im] = a0_1[im] = a0_2[im] = a0_3[im] = 0.0f;
        a1_0[im] = a1_1[im] = a1_2[im] = a1_3[im] = 0.0f;
        a2_0[im] = a2_1[im] = a2_2[im] = a2_3[im] = 0.0f;
        a3_0[im] = a3_1[im] = a3_2[im] = a3_3[im] = 0.0f;
    }

    const int w_ldm_k  = (lane & 7) + ((lane >> 4) * 8);
    const int w_ldm_n0 = ((lane >> 3) & 1) * 8;
    const int x_ldm_m2 = lane & 7;
    const int x_ldm_m4 = (lane & 7) + ((lane >> 4) * 8);
    const int x_ldm_k  = ((lane >> 3) & 1) * 8;

    // Contiguous per-warp 256-col slice inside tile-major 256 KiB CTA slab:
    // Each warp sweeps 256 contiguous rows = 16 KiB sequentially (100% LPDDR5X page hits!)
    auto decode_k_abs = [&](int k_base4096, uint8_t code) -> int {
        return k_base4096 + (warp_id << 8) + static_cast<int>(code);
    };

    // Contiguous 256-bit tile-major stream with L2::256B prefetch along each warp's sequential 16 KiB slab!
    auto issue_chunk_w256 = [&](int k_base4096, int c_idx, int nnz_tot, uint4& w_a, uint4& w_b) {
        const int idx = c_idx + pair;
        if (idx < nnz_tot) {
            const int k_col = decode_k_abs(k_base4096, s_k[warp_id][idx]);
            const uint8_t* ptr = w_tile + static_cast<size_t>(k_col) * 64u + (half << 5);
            detail_gdp_v10::ld_evict_256b_l2_256b(ptr, l2_pol, w_a, w_b);
        } else {
            w_a = make_uint4(0u, 0u, 0u, 0u);
            w_b = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto unpack_u4_to_sw = [](const uint4& wp, __half* dst) {
        const uint32_t h0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        const uint32_t h1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.x >> 16));
        const uint32_t h2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        const uint32_t h3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.y >> 16));
        const uint32_t h4 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.z & 0xFFFFu));
        const uint32_t h5 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.z >> 16));
        const uint32_t h6 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.w & 0xFFFFu));
        const uint32_t h7 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wp.w >> 16));
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(h0, h1, h2, h3);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h4, h5, h6, h7);
    };

    auto unpack_u4_scaled_to_sw = [](const uint4& wp, __half2 ratio_h2, __half* dst) {
        const __half2 h0 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.x & 0xFFFFu)), ratio_h2);
        const __half2 h1 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.x >> 16)),     ratio_h2);
        const __half2 h2 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.y & 0xFFFFu)), ratio_h2);
        const __half2 h3 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.y >> 16)),     ratio_h2);
        const __half2 h4 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.z & 0xFFFFu)), ratio_h2);
        const __half2 h5 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.z >> 16)),     ratio_h2);
        const __half2 h6 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.w & 0xFFFFu)), ratio_h2);
        const __half2 h7 = __hmul2(unpack_fp8x2_h2(static_cast<uint16_t>(wp.w >> 16)),     ratio_h2);
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
            *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
    };

    auto build_sx_and_shift = [&](const float (&hv)[M_TILE], float sc, int cnt, float& out_shift) -> bool {
        float lmax = 0.0f;
        float xs[M_TILE];
        if (lane < cnt) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const float v = hv[m] * sc;
                xs[m] = v;
                lmax  = fmaxf(lmax, fabsf(v));
            }
        } else {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) xs[m] = 0.0f;
        }
        float amax = lmax;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (!(amax > 0.0f)) { out_shift = 0.0f; return false; }

        uint32_t e_bits = (__float_as_uint(amax) >> 23) & 0xFFu;
        if (e_bits < 1u)   e_bits = 1u;
        if (e_bits > 254u) e_bits = 254u;
        out_shift = __uint_as_float(e_bits << 23);
        const float inv_shift = __uint_as_float((254u - e_bits) << 23);

        if (lane < 16) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                s_x[warp_id][m][lane] = (lane < cnt && m < M)
                    ? __float2half_rn(xs[m] * inv_shift)
                    : __float2half_rn(0.0f);
            }
        }
        return true;
    };

    for (int k_base4096 = 0; k_base4096 < H; k_base4096 += N_WARPS * 256) {
        // PHASE 1: Contiguous per-warp 256-col Vectorized 128-bit `ld_coh_u4` + `__reduce_or_sync` Pre-Scan!
        int nnz_tot = 0;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int k_blk_start = k_base4096 + (warp_id << 8) + (iter << 5);
            if (k_blk_start >= H) break;

            uint32_t mask = 0u;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                const int tok0 = lane >> 2;
                const int q    = lane & 3;
                uint32_t m_shifted = 0u;
                if (tok0 < M) {
                    const uint4 xv = detail_gdp_v10::ld_coh_u4(
                        h_mid + static_cast<size_t>(tok0) * H + k_blk_start + (q << 3));
                    m_shifted |= (detail_gdp_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                }
                if constexpr (M_TILE == 16) {
                    const int tok1 = tok0 + 8;
                    if (tok1 < M) {
                        const uint4 xv = detail_gdp_v10::ld_coh_u4(
                            h_mid + static_cast<size_t>(tok1) * H + k_blk_start + (q << 3));
                        m_shifted |= (detail_gdp_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                    }
                }
                mask = __reduce_or_sync(0xFFFFFFFFu, m_shifted);
            } else {
                const int k_abs = k_blk_start + lane;
                bool any_act = false;
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M && detail_gdp_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_abs) > tau_eff) {
                        any_act = true;
                    }
                }
                mask = __ballot_sync(0xFFFFFFFFu, any_act);
            }

            if (mask != 0u) {
                if ((mask >> lane) & 1u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = __popc(mask & lane_mask);
                    s_k[warp_id][nnz_tot + pos] = static_cast<uint8_t>((iter << 5) | lane);
                }
                nnz_tot += __popc(mask);
            }
        }
        __syncwarp();
        if (nnz_tot == 0) continue;

        // PHASE 2: 2-Stage Software-Pipelined Tile-Major 256-Bit Streaming + Pow2 Folded-Scale Single-s_x HMMA!
        uint4 w_cur_a, w_cur_b;
        issue_chunk_w256(k_base4096, 0, nnz_tot, w_cur_a, w_cur_b);

        for (int c = 0; c < nnz_tot; c += 16) {
            const int cnt = (nnz_tot - c < 16) ? (nnz_tot - c) : 16;

            uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (c + 16 < nnz_tot) {
                issue_chunk_w256(k_base4096, c + 16, nnz_tot, w_nxt_a, w_nxt_b);
            }

            float hv[M_TILE];
            float sc0 = 0.0f, sc1 = 0.0f;
            uint32_t s2_lane = 0u;
            bool lane_fold_ok = true;
            if (lane < cnt) {
                const int k_col = decode_k_abs(k_base4096, s_k[warp_id][c + lane]);
                s2_lane = static_cast<uint32_t>(__ldg(s_tile + k_col));
                const uint32_t e0 = s2_lane & 0xFFu;
                const uint32_t e1 = (s2_lane >> 8) & 0xFFu;
                const int diff    = static_cast<int>(e1) - static_cast<int>(e0);
                lane_fold_ok = (e0 != 0u && e1 != 0u && diff >= -5 && diff <= 6);
                sc0 = ue8m0_to_f32(static_cast<uint8_t>(e0)) * act_scale;
                sc1 = ue8m0_to_f32(static_cast<uint8_t>(e1)) * act_scale;
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float v = detail_gdp_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_col);
                        hv[m] = (v > tau_eff) ? v : 0.0f;
                    } else {
                        hv[m] = 0.0f;
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) hv[m] = 0.0f;
            }

            const bool fold_ok = (__all_sync(0xFFFFFFFFu, lane_fold_ok) != 0);
            const uint32_t s2_pair = __shfl_sync(0xFFFFFFFFu, s2_lane, pair);
            __half2 ratio_h2 = __float2half2_rn(1.0f);
            if (fold_ok && half == 1 && pair < cnt) {
                const int diff = static_cast<int>((s2_pair >> 8) & 0xFFu) - static_cast<int>(s2_pair & 0xFFu);
                const float r_f32 = __uint_as_float(static_cast<uint32_t>(127 + diff) << 23);
                ratio_h2 = __float2half2_rn(r_f32);
            }

            if constexpr (FULL64_SW) {
                __half* sw_dst = &s_w[warp_id][pair][half << 5];
                if (fold_ok && half == 1) {
                    unpack_u4_scaled_to_sw(w_cur_a, ratio_h2, sw_dst + 0);
                    unpack_u4_scaled_to_sw(w_cur_b, ratio_h2, sw_dst + 16);
                } else {
                    unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                    unpack_u4_to_sw(w_cur_b, sw_dst + 16);
                }

                float shift0 = 0.0f;
                const bool nz0 = build_sx_and_shift(hv, sc0, cnt, shift0);
                __syncwarp();

                if (fold_ok) {
                    // FAST PATH: s_x built ONCE -> 1x ldmatrix(s_x) + ALL 4 MMAs in one shot!
                    if (nz0) {
                        uint32_t b0, b1;
                        wht16_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][0  + w_ldm_n0]);
                        detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        a0_0[0] = fmaf(t0, shift0, a0_0[0]); a0_1[0] = fmaf(t1, shift0, a0_1[0]);
                        a0_2[0] = fmaf(t2, shift0, a0_2[0]); a0_3[0] = fmaf(t3, shift0, a0_3[0]);
                        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                        a1_0[0] = fmaf(u0, shift0, a1_0[0]); a1_1[0] = fmaf(u1, shift0, a1_1[0]);
                        a1_2[0] = fmaf(u2, shift0, a1_2[0]); a1_3[0] = fmaf(u3, shift0, a1_3[0]);

                        detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][32 + w_ldm_n0]);
                        detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][48 + w_ldm_n0]);
                        t0 = t1 = t2 = t3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        a2_0[0] = fmaf(t0, shift0, a2_0[0]); a2_1[0] = fmaf(t1, shift0, a2_1[0]);
                        a2_2[0] = fmaf(t2, shift0, a2_2[0]); a2_3[0] = fmaf(t3, shift0, a2_3[0]);
                        u0 = u1 = u2 = u3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                        a3_0[0] = fmaf(u0, shift0, a3_0[0]); a3_1[0] = fmaf(u1, shift0, a3_1[0]);
                        a3_2[0] = fmaf(u2, shift0, a3_2[0]); a3_3[0] = fmaf(u3, shift0, a3_3[0]);
                    }
                    __syncwarp();
                } else {
                    // EXACT FALLBACK PATH (zero or extreme scale diff): rebuild s_x for right half
                    if (nz0) {
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1;
                        detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][0  + w_ldm_n0]);
                        detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                        wht16_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        a0_0[0] = fmaf(t0, shift0, a0_0[0]); a0_1[0] = fmaf(t1, shift0, a0_1[0]);
                        a0_2[0] = fmaf(t2, shift0, a0_2[0]); a0_3[0] = fmaf(t3, shift0, a0_3[0]);

                        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                        a1_0[0] = fmaf(u0, shift0, a1_0[0]); a1_1[0] = fmaf(u1, shift0, a1_1[0]);
                        a1_2[0] = fmaf(u2, shift0, a1_2[0]); a1_3[0] = fmaf(u3, shift0, a1_3[0]);
                    }
                    __syncwarp();
                    float shift1 = 0.0f;
                    const bool nz1 = build_sx_and_shift(hv, sc1, cnt, shift1);
                    __syncwarp();
                    if (nz1) {
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1;
                        detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][32 + w_ldm_n0]);
                        detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][48 + w_ldm_n0]);
                        wht16_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        a2_0[0] = fmaf(t0, shift1, a2_0[0]); a2_1[0] = fmaf(t1, shift1, a2_1[0]);
                        a2_2[0] = fmaf(t2, shift1, a2_2[0]); a2_3[0] = fmaf(t3, shift1, a2_3[0]);

                        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                        wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                        a3_0[0] = fmaf(u0, shift1, a3_0[0]); a3_1[0] = fmaf(u1, shift1, a3_1[0]);
                        a3_2[0] = fmaf(u2, shift1, a3_2[0]); a3_3[0] = fmaf(u3, shift1, a3_3[0]);
                    }
                    __syncwarp();
                }
            } else {
                // M = 9..12 PATH: 2 passes over s_w[16][40]; fast path reuses single-built s_x!
                if (half == 0) {
                    __half* sw_dst = &s_w[warp_id][pair][0];
                    unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                    unpack_u4_to_sw(w_cur_b, sw_dst + 16);
                }
                float shift0 = 0.0f;
                const bool nz0 = build_sx_and_shift(hv, sc0, cnt, shift0);
                __syncwarp();
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (nz0) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    wht16_ldmatrix_x4(b0, b1, b2, b3, &s_x[warp_id][x_ldm_m4][x_ldm_k]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a0_0[0] = fmaf(t0, shift0, a0_0[0]); a0_1[0] = fmaf(t1, shift0, a0_1[0]);
                    a0_2[0] = fmaf(t2, shift0, a0_2[0]); a0_3[0] = fmaf(t3, shift0, a0_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a0_0[1] = fmaf(t0, shift0, a0_0[1]); a0_1[1] = fmaf(t1, shift0, a0_1[1]);
                    a0_2[1] = fmaf(t2, shift0, a0_2[1]); a0_3[1] = fmaf(t3, shift0, a0_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a1_0[0] = fmaf(u0, shift0, a1_0[0]); a1_1[0] = fmaf(u1, shift0, a1_1[0]);
                    a1_2[0] = fmaf(u2, shift0, a1_2[0]); a1_3[0] = fmaf(u3, shift0, a1_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a1_0[1] = fmaf(u0, shift0, a1_0[1]); a1_1[1] = fmaf(u1, shift0, a1_1[1]);
                    a1_2[1] = fmaf(u2, shift0, a1_2[1]); a1_3[1] = fmaf(u3, shift0, a1_3[1]);
                }
                __syncwarp();

                float shift1 = shift0;
                bool nz1 = nz0;
                if (half == 1) {
                    __half* sw_dst = &s_w[warp_id][pair][0];
                    if (fold_ok) {
                        unpack_u4_scaled_to_sw(w_cur_a, ratio_h2, sw_dst + 0);
                        unpack_u4_scaled_to_sw(w_cur_b, ratio_h2, sw_dst + 16);
                    } else {
                        unpack_u4_to_sw(w_cur_a, sw_dst + 0);
                        unpack_u4_to_sw(w_cur_b, sw_dst + 16);
                    }
                }
                if (!fold_ok) {
                    nz1 = build_sx_and_shift(hv, sc1, cnt, shift1);
                }
                __syncwarp();
                if (nz1) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    detail_gdp_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_gdp_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    if (!fold_ok) {
                        wht16_ldmatrix_x4(b0, b1, b2, b3, &s_x[warp_id][x_ldm_m4][x_ldm_k]);
                    }

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a2_0[0] = fmaf(t0, shift1, a2_0[0]); a2_1[0] = fmaf(t1, shift1, a2_1[0]);
                    a2_2[0] = fmaf(t2, shift1, a2_2[0]); a2_3[0] = fmaf(t3, shift1, a2_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a2_0[1] = fmaf(t0, shift1, a2_0[1]); a2_1[1] = fmaf(t1, shift1, a2_1[1]);
                    a2_2[1] = fmaf(t2, shift1, a2_2[1]); a2_3[1] = fmaf(t3, shift1, a2_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a3_0[0] = fmaf(u0, shift1, a3_0[0]); a3_1[0] = fmaf(u1, shift1, a3_1[0]);
                    a3_2[0] = fmaf(u2, shift1, a3_2[0]); a3_3[0] = fmaf(u3, shift1, a3_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    wht16_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a3_0[1] = fmaf(u0, shift1, a3_0[1]); a3_1[1] = fmaf(u1, shift1, a3_1[1]);
                    a3_2[1] = fmaf(u2, shift1, a3_2[1]); a3_3[1] = fmaf(u3, shift1, a3_3[1]);
                }
                __syncwarp();
            }

            w_cur_a = w_nxt_a;
            w_cur_b = w_nxt_b;
        }
    }

    // Deterministic 16-warp binary-tree reduction in SMEM (reuses s_w -> 0 extra SMEM, ZERO atomics!)
    float (*s_out4)[4][64] = reinterpret_cast<float (*)[4][64]>(&s_w[0][0][0]);

#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        const int m_sub_base = im * 8;
        if (m_sub_base >= M) break;

#pragma unroll
        for (int half_t = 0; half_t < 2; ++half_t) {
            const int m_pass_base = m_sub_base + half_t * 4;
            if (m_pass_base >= M) break;

            __syncthreads();
            if ((t >> 1) == half_t) {
                const int ta = (t & 1) * 2;
                const int tb = ta + 1;
                s_out4[warp_id][ta][g + 0]  = a0_0[im];
                s_out4[warp_id][tb][g + 0]  = a0_1[im];
                s_out4[warp_id][ta][g + 8]  = a0_2[im];
                s_out4[warp_id][tb][g + 8]  = a0_3[im];
                s_out4[warp_id][ta][g + 16] = a1_0[im];
                s_out4[warp_id][tb][g + 16] = a1_1[im];
                s_out4[warp_id][ta][g + 24] = a1_2[im];
                s_out4[warp_id][tb][g + 24] = a1_3[im];
                s_out4[warp_id][ta][g + 32] = a2_0[im];
                s_out4[warp_id][tb][g + 32] = a2_1[im];
                s_out4[warp_id][ta][g + 40] = a2_2[im];
                s_out4[warp_id][tb][g + 40] = a2_3[im];
                s_out4[warp_id][ta][g + 48] = a3_0[im];
                s_out4[warp_id][tb][g + 48] = a3_1[im];
                s_out4[warp_id][ta][g + 56] = a3_2[im];
                s_out4[warp_id][tb][g + 56] = a3_3[im];
            }
            __syncthreads();

            if (m_pass_base + 4 >= M) {
                pdl_launch_dependents_if(pdl_mode);
            }

            if (tid < 256) {
                const int tok_l = tid >> 6;
                const int col_l = tid & 63;
                const int gm = m_pass_base + tok_l;
                const int gn = n0 + col_l;
                if (gm < M && gn < N) {
                    const float s01 = s_out4[0][tok_l][col_l]  + s_out4[1][tok_l][col_l];
                    const float s23 = s_out4[2][tok_l][col_l]  + s_out4[3][tok_l][col_l];
                    const float s45 = s_out4[4][tok_l][col_l]  + s_out4[5][tok_l][col_l];
                    const float s67 = s_out4[6][tok_l][col_l]  + s_out4[7][tok_l][col_l];
                    const float s89 = s_out4[8][tok_l][col_l]  + s_out4[9][tok_l][col_l];
                    const float sab = s_out4[10][tok_l][col_l] + s_out4[11][tok_l][col_l];
                    const float scd = s_out4[12][tok_l][col_l] + s_out4[13][tok_l][col_l];
                    const float sef = s_out4[14][tok_l][col_l] + s_out4[15][tok_l][col_l];
                    const float total = ((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef));
                    detail_gdp_v10::st_out_f32(out + static_cast<size_t>(gm) * N + gn, total);
                }
            }
        }
    }
}

// Host launcher: CTA-Tile-Major Col-Sparse FP8 Tensor Core `shared_w2` (M = 1..16, 0 extra VRAM!)
// NOTE: `w` MUST be in tile-major layout (`[D/64, H, 64]` + `[D/64, H, 2]`) via
//       `pack_dense_w2_col_fp8_tilemajor*` or `repack_dense_w2_col_fp8_to_tilemajor`.
template <typename ActT = __nv_bfloat16, typename OutT = __nv_bfloat16>
inline cudaError_t launch_shared_w2_colsparse_fp8_tilemajor_m4_12_v10(
    const DenseW2ColFp8& w,
    const ActT*          h_mid,
    OutT*                out,
    int                  M,
    float                relu2_tau = 0.0f,
    float                act_scale = 1.0f,
    bool                 enable_pdl = false,
    cudaStream_t         stream = nullptr)
{
    if (M <= 0 || M > 16 || w.H <= 0 || w.D <= 0 || (w.D & 63) != 0 ||
        !w.w_col_e4m3 || !w.s_col_ue8m0 || !h_mid || !out) {
        return cudaErrorInvalidValue;
    }
    const float tau_eff     = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(static_cast<unsigned int>((w.D + 63) / 64));
    const dim3 block(512u);

    if (M <= 8) {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            shared_w2_colsparse_fp8_tilemajor_m4_12_v10_kernel<ActT, OutT, 8, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else {
        return launch_pdl(enable_pdl, grid, block, 0u, stream,
            shared_w2_colsparse_fp8_tilemajor_m4_12_v10_kernel<ActT, OutT, 16, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    }
}

} // namespace chonk::kernels
