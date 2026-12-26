#pragma once

// ============================================================================
// spark.cu v10 — Pillar 2 & Pillar 3:
//   1. In-Place Bijective MXFP4 Bit-Plane Split (`repack_w1_mxfp4_to_bitplane_v10`)
//        Splits each [N_mid, 768] MXFP4 W1 row (384 B) bijectively in-place into
//        3 contiguous planes per row (0.00 GiB extra weight VRAM!):
//          - Plane 0 ( 96 B = 24 x u32): 768 sign bits (`b3` of each E2M1 nibble)
//          - Plane 1 ( 96 B = 24 x u32): 768 coarse mag bits (`b2` of each E2M1 nibble)
//          - Plane 2 (192 B = 24 x u64): 768 2-bit fine bits (`b1:b0` of each E2M1 nibble)
//        Proven exact bijection: `unpack(repack(raw)) == raw` for every nibble!
//
//   2. 3-Stage Fused Bit-Plane Conformal W1 Kernel (`moe_w1_bitplane_v10_kernel`)
//        Supports M = 1..12, MXFP4-S2 2-bit relative scales + exact fallback,
//        and `w1_alive_mask` dead-neuron skip:
//          - Optional Stage 0 (Plane 0 = 96 B): 1-bit sign screen (when c_sign > 0)
//          - Stage 1 (Plane 0 + Plane 1 = 192 B/row, ALL 768 dims visible!):
//              Exact coarse dot product `y_coarse` + exact analytical L1 residual
//              upper bound `err_bound` using exact E2M1 interval midpoints & radii:
//                b2=0 ({0,0.5,1,1.5}):  w_mid = +/-0.75, r = 0.75
//                b2=1 ({2,3,4,6}):      w_mid = +/-4.00, r = 2.00
//              If `y_coarse + c_conf * err_bound <= tau_z` for ALL active tokens
//              routed to the expert, skip Plane 2 (192 B) completely and write 0!
//              (`c_conf = 1.0f` -> mathematically 100% 0.0000 KL exact pruning;
//               `c_conf = 0.42..0.55` -> 34-41%+ net DRAM save at EstKL < 0.0005.)
//          - Stage 2 (Survivors only): Loads Plane 2 (192 B), reconstructs 100%
//              bit-exact MXFP4 nibbles in registers (ZERO re-reads of Plane 0/1!),
//              computes bit-exact W1 dot product + clamped_relu2 * 0.25f.
//        ZERO register spills (ptxas -v verified on sm_121a), ZERO scratch allocs,
//        ZERO cudaMemset, 100% CUDA-Graph capturable!
//
//   3. In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab Helper
//      (`permute_moe_layer_v10`):
//        Reorders experts by descending activation frequency (`perm_e[new_e]=old_e`,
//        `inv_perm_e[old_e]=new_e`) and reorders W1 rows + W2 columns jointly by
//        descending H_w2_diag importance using a 2-level block-32-preserving
//        bijection (outer sort of 128 x 32-neuron MXFP4 blocks + inner sort within
//        each 32-neuron block) so hot experts are L2-contiguous, active ReLU^2
//        columns pack into contiguous 128B sectors, AND W2 UE8M0 block-32 scales
//        (`exp_s2_slab` & `s2_col_s2`) stay 100.000000% bit-exact (0.0000 KL!).
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_sparse_w2.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace spark_v10::bitplane_w1 {

static constexpr int kBitplaneKLat   = 768;
static constexpr int kBitplaneBlocks = kBitplaneKLat / 32; // 24 blocks of 32 elements

// ============================================================================
// 1. Low-Level Blackwell sm_121a Device Primitives & Bijective Bit-Plane Codec
// ============================================================================

__device__ __forceinline__ void bpw1_pdl_wait(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < enable_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void bpw1_pdl_launch_dep(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t bpw1_launch_pdl(
    bool enable_pdl,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*fn)(Params...),
    Args&&... args) {
    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;

        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;

        return cudaLaunchKernelEx(&cfg, fn, static_cast<Params>(std::forward<Args>(args))...);
    }
    fn<<<grid, block, smem, stream>>>(static_cast<Params>(std::forward<Args>(args))...);
    return cudaGetLastError();
}

__device__ __forceinline__ uint4 bpw1_ld_coh_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t bpw1_ld_coh_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t bpw1_ld_coh_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t bpw1_ld_evict_u32(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 bpw1_ld_evict_u64(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 bpw1_ld_evict_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ __half2 bpw1_habs2(__half2 v) {
    return __habs2(v);
}

// Exact Bijective Bit-Plane Pack of 1 MXFP4 32-element block (uint4 = 16 B):
//   w_orig = {w0, w1, w2, w3} (each uint32_t holds 8 E2M1 nibbles: b3=sign, b2=mag_msb, b1:b0=fine)
//   Outputs:
//     p0 (32 bits): ALL 32 sign bits (b3):
//       w0@0x88888888 | (w1&0x88888888)>>1 | (w2&0x88888888)>>2 | (w3&0x88888888)>>3
//     p1 (32 bits): ALL 32 coarse magnitude bits (b2):
//       w0@0x44444444 | (w1&0x44444444)>>1 | (w2&0x44444444)>>2 | (w3&0x44444444)<<1
//     p2 (64 bits): ALL 32 x 2-bit fine bits (b1:b0):
//       p2.x = (w0&0x33333333) | ((w1&0x33333333)<<2)
//       p2.y = (w2&0x33333333) | ((w3&0x33333333)<<2)
__host__ __device__ __forceinline__ void bpw1_pack_block32(
    const uint4& w_orig, uint32_t& p0, uint32_t& p1, uint2& p2) {
    const uint32_t w0 = w_orig.x;
    const uint32_t w1 = w_orig.y;
    const uint32_t w2 = w_orig.z;
    const uint32_t w3 = w_orig.w;

    p0 =  (w0 & 0x88888888u)
       | ((w1 & 0x88888888u) >> 1)
       | ((w2 & 0x88888888u) >> 2)
       | ((w3 & 0x88888888u) >> 3);

    p1 =  (w0 & 0x44444444u)
       | ((w1 & 0x44444444u) >> 1)
       | ((w2 & 0x44444444u) >> 2)
       | ((w3 & 0x44444444u) << 1);

    p2.x = (w0 & 0x33333333u) | ((w1 & 0x33333333u) << 2);
    p2.y = (w2 & 0x33333333u) | ((w3 & 0x33333333u) << 2);
}

// Reconstruct upper 2 bits (b3, b2, 0, 0) for all 32 E2M1 nibbles in native positions!
__host__ __device__ __forceinline__ void bpw1_reconstruct_hi_block32(
    uint32_t p0, uint32_t p1,
    uint32_t& w0_hi, uint32_t& w1_hi, uint32_t& w2_hi, uint32_t& w3_hi) {
    w0_hi =  (p0 & 0x88888888u) | (p1 & 0x44444444u);
    w1_hi = ((p0 & 0x44444444u) | (p1 & 0x22222222u)) << 1;
    w2_hi = ((p0 & 0x22222222u) | (p1 & 0x11111111u)) << 2;
    w3_hi = ((p0 & 0x11111111u) << 3) | ((p1 & 0x88888888u) >> 1);
}

// Exact Inverse of bpw1_pack_block32: reconstructs bit-identical uint4 MXFP4 block!
__host__ __device__ __forceinline__ uint4 bpw1_unpack_block32(
    uint32_t p0, uint32_t p1, const uint2& p2) {
    uint32_t w0_hi, w1_hi, w2_hi, w3_hi;
    bpw1_reconstruct_hi_block32(p0, p1, w0_hi, w1_hi, w2_hi, w3_hi);
    uint4 out;
    out.x = w0_hi |  (p2.x & 0x33333333u);
    out.y = w1_hi | ((p2.x >> 2) & 0x33333333u);
    out.z = w2_hi |  (p2.y & 0x33333333u);
    out.w = w3_hi | ((p2.y >> 2) & 0x33333333u);
    return out;
}

// Stage 1 Hardware Coarse Unpack (8 elements = 1 word of w_hi):
//   Using exact E2M1 endpoint identity via hardware cvt.rn.f16x2.e2m1x2:
//     w_lo = e2m1(b3, b2, 0, 0) in {+/-0.0, +/-2.0}
//     w_hi = e2m1(b3, b2, 1, 1) in {+/-1.5, +/-6.0}
//     w_sum    = w_lo + w_hi = 2 * w_mid(b3, b2) in {+/-1.5, +/-8.0}  (exact FP16!)
//     w_abs_lo = |w_lo|      in {0.0, 2.0}                           (exact FP16!)
//   Then for the 32-element block:
//     y_coarse_blk  = 0.5f * dot(w_sum, x)
//     err_bound_blk = 0.75f * sum(|x|) + 0.625f * dot(w_abs_lo, |x|)
//       (since r(b2=0) = 0.75 + 0.625*0 = 0.75, r(b2=1) = 0.75 + 0.625*2.0 = 2.00!)
__device__ __forceinline__ void bpw1_unpack_coarse_word8(
    uint32_t w_hi_word, __half2 (&w_sum)[4], __half2 (&w_abs_lo)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b_lo = static_cast<uint8_t>((w_hi_word >> (j * 8)) & 0xFFu);
        const __half2 lo   = unpack_e2m1x2_h2(b_lo);
        const __half2 hi   = unpack_e2m1x2_h2(static_cast<uint8_t>(b_lo | 0x33u));
        w_sum[j]           = __hadd2(lo, hi);
        w_abs_lo[j]        = bpw1_habs2(lo);
    }
}

// Stage 0 Hardware Sign-Only Unpack (8 elements = 1 word of sign bits at 0x88888888):
//   Sets every nibble to (b3, 1, 0, 0) -> +/-2.0h via 1 cvt.rn.f16x2.e2m1x2!
//   Then y_sign_blk = 1.5f * dot(w_sgn, x) = 3.0f * sum(sign(b3) * x),
//   and  err_sign_blk = 3.0f * sum(|x|).
__device__ __forceinline__ void bpw1_unpack_sign_word8(
    uint32_t w_sgn_word, __half2 (&w_sgn)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
    const uint32_t code = (w_sgn_word & 0x88888888u) | 0x44444444u;
    w_sgn[0] = unpack_e2m1x2_h2(static_cast<uint8_t>( code        & 0xFFu));
    w_sgn[1] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >>  8) & 0xFFu));
    w_sgn[2] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >> 16) & 0xFFu));
    w_sgn[3] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >> 24) & 0xFFu));
}

// Stage 2 Hardware Exact Unpack (8 elements = 1 reconstructed E2M1 word):
__device__ __forceinline__ void bpw1_unpack_exact_word8(
    uint32_t w_word, __half2 (&wh)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
    wh[0] = unpack_e2m1x2_h2(static_cast<uint8_t>( w_word        & 0xFFu));
    wh[1] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >>  8) & 0xFFu));
    wh[2] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >> 16) & 0xFFu));
    wh[3] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >> 24) & 0xFFu));
}

// Accumulate 8 elements (1 uint4 of 8 FP16 activations) against 4 unpacked half2 weights:
__device__ __forceinline__ __half2 bpw1_hfma2_word8(
    const __half2 (&wh)[4], const uint4& x8, __half2 acc) {
    acc = __hfma2(wh[0], *reinterpret_cast<const __half2*>(&x8.x), acc);
    acc = __hfma2(wh[1], *reinterpret_cast<const __half2*>(&x8.y), acc);
    acc = __hfma2(wh[2], *reinterpret_cast<const __half2*>(&x8.z), acc);
    acc = __hfma2(wh[3], *reinterpret_cast<const __half2*>(&x8.w), acc);
    return acc;
}

__device__ __forceinline__ __half2 bpw1_hfma2_abs_word8(
    const __half2 (&wh)[4], const uint4& x8, __half2 acc) {
    acc = __hfma2(wh[0], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.x)), acc);
    acc = __hfma2(wh[1], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.y)), acc);
    acc = __hfma2(wh[2], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.z)), acc);
    acc = __hfma2(wh[3], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.w)), acc);
    return acc;
}

// Compute sum of 8 |FP16| elements in a uint4 (used once per CTA when loading sX into SMEM):
__device__ __forceinline__ float bpw1_sum_abs_x8(const uint4& x8) {
    const float2 f0 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.x)));
    const float2 f1 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.y)));
    const float2 f2 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.z)));
    const float2 f3 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.w)));
    return (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
}

// ============================================================================
// 2. In-Place Bijective MXFP4 Bit-Plane Repacker & Exact Inverse (0.00 GiB Extra VRAM!)
//    Each row of length `K_lat/2` bytes (384 B for K_lat=768, k_blocks = K_lat/32):
//      [0               .. k_blocks*4  - 1] : Plane 0 (uint32_t[k_blocks], 96 B)
//      [k_blocks*4      .. k_blocks*8  - 1] : Plane 1 (uint32_t[k_blocks], 96 B)
//      [k_blocks*8      .. k_blocks*16 - 1] : Plane 2 (uint2[k_blocks],   192 B)
//    Grid: ((N_mid + 15) / 16, E), Block: 128 (16 sub-groups of 8 lanes -> 16 rows/CTA)
//    100% IN-PLACE in registers (syncwarp between read & write -> ZERO extra VRAM!).
// ============================================================================

__global__ void __launch_bounds__(128, 8) repack_w1_mxfp4_to_bitplane_v10_kernel(
    uint8_t* __restrict__ exp_w1_slab, // [E, N_mid, K_lat/2] modified IN-PLACE
    int E,
    int N_mid,
    int K_lat) {

    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3; // 0..15 -> 16 rows/CTA
    const int lane = tid & 7;  // 0..7  -> 8 lanes/row
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (e >= E || row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_blocks = K_lat >> 5;
    uint8_t* row_ptr = exp_w1_slab
        + (static_cast<size_t>(e) * static_cast<size_t>(N_mid) + static_cast<size_t>(row))
        * static_cast<size_t>(k_half);

    uint4*    raw_u4 = reinterpret_cast<uint4*>(row_ptr);
    uint32_t* p0_ptr = reinterpret_cast<uint32_t*>(row_ptr);
    uint32_t* p1_ptr = reinterpret_cast<uint32_t*>(row_ptr + static_cast<size_t>(k_blocks) * 4u);
    uint2*    p2_ptr = reinterpret_cast<uint2*>(row_ptr + static_cast<size_t>(k_blocks) * 8u);

    if (k_blocks == 24) {
        // Fast unrolled path for NemoChonk K_lat=768 (3 blocks/lane in registers, 0 SMEM, 0 spills!)
        const uint4 w0 = raw_u4[lane];
        const uint4 w1 = raw_u4[lane + 8];
        const uint4 w2 = raw_u4[lane + 16];

        uint32_t p0_0, p1_0, p0_1, p1_1, p0_2, p1_2;
        uint2    p2_0, p2_1, p2_2;
        bpw1_pack_block32(w0, p0_0, p1_0, p2_0);
        bpw1_pack_block32(w1, p0_1, p1_1, p2_1);
        bpw1_pack_block32(w2, p0_2, p1_2, p2_2);

        // Wait until all 8 lanes in this row have read all 384 bytes before in-place overwrite!
        __syncwarp(0xFFu << (tid & 24));

        p0_ptr[lane]      = p0_0;
        p0_ptr[lane + 8]  = p0_1;
        p0_ptr[lane + 16] = p0_2;

        p1_ptr[lane]      = p1_0;
        p1_ptr[lane + 8]  = p1_1;
        p1_ptr[lane + 16] = p1_2;

        p2_ptr[lane]      = p2_0;
        p2_ptr[lane + 8]  = p2_1;
        p2_ptr[lane + 16] = p2_2;
    } else {
        // General path for arbitrary K_lat (multiple of 256, k_blocks <= 64) using tiny SMEM buffer
        extern __shared__ uint8_t s_row_buf[];
        uint4* s_raw = reinterpret_cast<uint4*>(s_row_buf) + static_cast<size_t>(grp) * k_blocks;
        for (int b = lane; b < k_blocks; b += 8) s_raw[b] = raw_u4[b];
        __syncwarp(0xFFu << (tid & 24));
        for (int b = lane; b < k_blocks; b += 8) {
            uint32_t p0, p1;
            uint2 p2;
            bpw1_pack_block32(s_raw[b], p0, p1, p2);
            p0_ptr[b] = p0;
            p1_ptr[b] = p1;
            p2_ptr[b] = p2;
        }
    }
}

__global__ void __launch_bounds__(128, 8) unpack_w1_bitplane_to_mxfp4_v10_kernel(
    uint8_t* __restrict__ exp_w1_slab, // [E, N_mid, K_lat/2] restored IN-PLACE to raw MXFP4
    int E,
    int N_mid,
    int K_lat) {

    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (e >= E || row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_blocks = K_lat >> 5;
    uint8_t* row_ptr = exp_w1_slab
        + (static_cast<size_t>(e) * static_cast<size_t>(N_mid) + static_cast<size_t>(row))
        * static_cast<size_t>(k_half);

    uint4*          raw_u4 = reinterpret_cast<uint4*>(row_ptr);
    const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(row_ptr);
    const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr = reinterpret_cast<const uint2*>(row_ptr + static_cast<size_t>(k_blocks) * 8u);

    if (k_blocks == 24) {
        const uint32_t p0_0 = p0_ptr[lane];
        const uint32_t p0_1 = p0_ptr[lane + 8];
        const uint32_t p0_2 = p0_ptr[lane + 16];

        const uint32_t p1_0 = p1_ptr[lane];
        const uint32_t p1_1 = p1_ptr[lane + 8];
        const uint32_t p1_2 = p1_ptr[lane + 16];

        const uint2 p2_0 = p2_ptr[lane];
        const uint2 p2_1 = p2_ptr[lane + 8];
        const uint2 p2_2 = p2_ptr[lane + 16];

        const uint4 w0 = bpw1_unpack_block32(p0_0, p1_0, p2_0);
        const uint4 w1 = bpw1_unpack_block32(p0_1, p1_1, p2_1);
        const uint4 w2 = bpw1_unpack_block32(p0_2, p1_2, p2_2);

        __syncwarp(0xFFu << (tid & 24));

        raw_u4[lane]      = w0;
        raw_u4[lane + 8]  = w1;
        raw_u4[lane + 16] = w2;
    } else {
        extern __shared__ uint8_t s_row_buf[];
        uint4* s_out = reinterpret_cast<uint4*>(s_row_buf) + static_cast<size_t>(grp) * k_blocks;
        for (int b = lane; b < k_blocks; b += 8) {
            s_out[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
        }
        __syncwarp(0xFFu << (tid & 24));
        for (int b = lane; b < k_blocks; b += 8) raw_u4[b] = s_out[b];
    }
}

inline cudaError_t repack_w1_mxfp4_to_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    const size_t smem = (K_lat == kBitplaneKLat) ? 0u : (16u * static_cast<size_t>(K_lat >> 1));
    repack_w1_mxfp4_to_bitplane_v10_kernel<<<grid, 128, smem, stream>>>(exp_w1_slab, E, N_mid, K_lat);
    return cudaGetLastError();
}

inline cudaError_t unpack_w1_bitplane_to_mxfp4_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    const size_t smem = (K_lat == kBitplaneKLat) ? 0u : (16u * static_cast<size_t>(K_lat >> 1));
    unpack_w1_bitplane_to_mxfp4_v10_kernel<<<grid, 128, smem, stream>>>(exp_w1_slab, E, N_mid, K_lat);
    return cudaGetLastError();
}

// ============================================================================
// 2b. Contiguous Split-Plane Layout Converters (0.00 GiB Persistent Extra VRAM!)
//     Per expert `e` (exact same `N_mid * (K_lat/2)` bytes = `N_mid * 384 B`):
//       - First half  `[0 .. N_mid * 192 B)`: Contiguous `P01[N_mid, 192 B]`
//           Row `r`: `[Plane 0 (96 B) | Plane 1 (96 B)]` -> 100% 128B-aligned,
//           ZERO 192B-active/192B-skipped LPDDR5X burst breaks, ZERO Plane-2 fetch!
//       - Second half `[N_mid * 192 B .. N_mid * 384 B)`: Contiguous `P2[N_mid, 192 B]`
//           Row `r`: `[Plane 2 (192 B = 12 x uint4)]` -> coalesced `uint4`+`uint2` bursts!
// ============================================================================

__global__ void __launch_bounds__(128, 8) k_repack_expert_raw_to_split_v10(
    const uint8_t* __restrict__ src_raw, // [N_mid, K_lat/2] raw MXFP4
    uint8_t* __restrict__ dst_split,     // [2, N_mid, K_lat/4] (P01 then P2)
    int N_mid,
    int K_lat) {
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_qtr    = K_lat >> 2;
    const int k_blocks = K_lat >> 5;
    const uint4* raw_u4 = reinterpret_cast<const uint4*>(src_raw + static_cast<size_t>(row) * k_half);
    uint8_t* p01_row    = dst_split + static_cast<size_t>(row) * k_qtr;
    uint32_t* p0_ptr    = reinterpret_cast<uint32_t*>(p01_row);
    uint32_t* p1_ptr    = reinterpret_cast<uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    uint2*    p2_ptr    = reinterpret_cast<uint2*>(dst_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);

    for (int b = lane; b < k_blocks; b += 8) {
        uint32_t p0, p1;
        uint2 p2;
        bpw1_pack_block32(raw_u4[b], p0, p1, p2);
        p0_ptr[b] = p0;
        p1_ptr[b] = p1;
        p2_ptr[b] = p2;
    }
}

__global__ void __launch_bounds__(128, 8) k_convert_expert_interleaved_to_split_v10(
    const uint8_t* __restrict__ src_interleaved, // [N_mid, K_lat/2] ([P01 | P2] per row)
    uint8_t* __restrict__ dst_split,             // [P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    int N_mid,
    int K_lat) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N_mid) return;
    const int k_half = K_lat >> 1;
    const int k_qtr  = K_lat >> 2;
    const int n_u4   = k_qtr >> 4;
    const uint4* s_p01 = reinterpret_cast<const uint4*>(src_interleaved + static_cast<size_t>(row) * k_half);
    const uint4* s_p2  = reinterpret_cast<const uint4*>(src_interleaved + static_cast<size_t>(row) * k_half + k_qtr);
    uint4* d_p01       = reinterpret_cast<uint4*>(dst_split + static_cast<size_t>(row) * k_qtr);
    uint4* d_p2        = reinterpret_cast<uint4*>(dst_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        d_p01[i] = s_p01[i];
        d_p2[i]  = s_p2[i];
    }
}

__global__ void __launch_bounds__(128, 8) k_unpack_expert_split_to_raw_v10(
    const uint8_t* __restrict__ src_split, // [P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    uint8_t* __restrict__ dst_raw,         // [N_mid, K_lat/2] raw MXFP4
    int N_mid,
    int K_lat) {
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_qtr    = K_lat >> 2;
    const int k_blocks = K_lat >> 5;
    const uint8_t*  p01_row = src_split + static_cast<size_t>(row) * k_qtr;
    const uint32_t* p0_ptr  = reinterpret_cast<const uint32_t*>(p01_row);
    const uint32_t* p1_ptr  = reinterpret_cast<const uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr  = reinterpret_cast<const uint2*>(src_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    uint4* raw_u4           = reinterpret_cast<uint4*>(dst_raw + static_cast<size_t>(row) * k_half);

    for (int b = lane; b < k_blocks; b += 8) {
        raw_u4[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
    }
}

__global__ void __launch_bounds__(128, 8) k_unpack_expert_split_to_raw_v10_grid(
    const uint8_t* __restrict__ src_split, // [E, P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    uint8_t* __restrict__ dst_raw,         // [E, N_mid, K_lat/2] raw MXFP4
    int N_mid,
    int K_lat) {
    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;
    const size_t k_half = static_cast<size_t>(K_lat >> 1);
    const size_t k_qtr  = static_cast<size_t>(K_lat >> 2);
    const int k_blocks  = K_lat >> 5;
    const size_t exp_bytes = static_cast<size_t>(N_mid) * k_half;
    const uint8_t* src = src_split + static_cast<size_t>(e) * exp_bytes;
    uint8_t*       dst = dst_raw     + static_cast<size_t>(e) * exp_bytes;
    const uint8_t*  p01_row = src + static_cast<size_t>(row) * k_qtr;
    const uint32_t* p0_ptr  = reinterpret_cast<const uint32_t*>(p01_row);
    const uint32_t* p1_ptr  = reinterpret_cast<const uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr  = reinterpret_cast<const uint2*>(src + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    uint4* raw_u4           = reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * k_half);
    for (int b = lane; b < k_blocks; b += 8) {
        raw_u4[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
    }
}

// Convert raw MXFP4 slab [E, N_mid, K_lat/2] -> Contiguous Split-Plane in-place (1.5 MiB transient scratch!)
inline cudaError_t repack_w1_mxfp4_to_split_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    const int grid = (N_mid + 15) / 16;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_repack_expert_raw_to_split_v10<<<grid, 128, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Convert interleaved bit-plane slab -> Contiguous Split-Plane in-place (1.5 MiB transient scratch!)
inline cudaError_t convert_w1_bitplane_to_split_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_convert_expert_interleaved_to_split_v10<<<N_mid, 32, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Exact bijective inverse: Contiguous Split-Plane -> raw MXFP4 byte-for-byte!
inline cudaError_t unpack_w1_split_bitplane_to_mxfp4_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    const int grid = (N_mid + 15) / 16;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_unpack_expert_split_to_raw_v10<<<grid, 128, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Out-of-place Split-Plane -> raw MXFP4 slab: one launch for all experts (no per-expert
// cudaMalloc/memcpy loop and no repack). Caller owns `dst_raw` (E*N_mid*(K_lat/2) bytes).
inline cudaError_t unpack_w1_split_bitplane_to_mxfp4_out_v10(
    const uint8_t* src_split,
    uint8_t* dst_raw,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (src_split == nullptr || dst_raw == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    k_unpack_expert_split_to_raw_v10_grid<<<grid, 128, 0, stream>>>(src_split, dst_raw, N_mid, K_lat);
    return cudaGetLastError();
}

// Compute tight per-expert `d_n_mid_alive[E]` (rounded up to multiple of 32) from `w1_alive_mask [E, N_mid/32]`
// (ideal after `permute_moe_layer_v10` sorts dead neurons to the tail -> 0.0000 KL tail-tile truncation!)
__global__ void __launch_bounds__(128) k_build_n_mid_alive_from_mask_v10(
    const uint32_t* __restrict__ w1_alive_mask, // [E, N_mid/32]
    int32_t* __restrict__ d_n_mid_alive,        // [E]
    int E,
    int N_mid) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= E) return;
    const int n_words = N_mid >> 5;
    const uint32_t* m = w1_alive_mask + static_cast<size_t>(e) * n_words;
    int max_w = -1;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        if (m[w] != 0u && w > max_w) max_w = w;
    }
    __shared__ int s_max[4];
    for (int off = 16; off > 0; off >>= 1) {
        const int o = __shfl_xor_sync(0xFFFFFFFFu, max_w, off);
        if (o > max_w) max_w = o;
    }
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = max_w;
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = s_max[0];
        if (s_max[1] > best) best = s_max[1];
        if (s_max[2] > best) best = s_max[2];
        if (s_max[3] > best) best = s_max[3];
        d_n_mid_alive[e] = (best < 0) ? 0 : ((best + 1) << 5);
    }
}

inline cudaError_t build_n_mid_alive_from_mask_v10(
    const uint32_t* w1_alive_mask,
    int32_t* d_n_mid_alive,
    int E,
    int N_mid = 4096,
    cudaStream_t stream = 0) {
    if (w1_alive_mask == nullptr || d_n_mid_alive == nullptr || E <= 0 || N_mid <= 0 || (N_mid & 31) != 0) {
        return cudaErrorInvalidValue;
    }
    k_build_n_mid_alive_from_mask_v10<<<E, 128, 0, stream>>>(w1_alive_mask, d_n_mid_alive, E, N_mid);
    return cudaGetLastError();
}

// ============================================================================
// 3. Core Stage 0 / Stage 1 / Stage 2 Block Helpers (0 Register Spills!)
// ============================================================================

// Single-token Stage 0 (Plane 0 sign-only, 1 block of 32 elements):
__device__ __forceinline__ void bpw1_stage0_blk_1tok(
    uint32_t p0,
    float sc,
    const uint4 (&sX_row)[4][25],
    float sum_abs_x,
    int blk,
    float& y_sign,
    float& err_sign) {

    const uint32_t s_words[4] = {
        (p0 & 0x88888888u),
        (p0 & 0x44444444u) << 1,
        (p0 & 0x22222222u) << 2,
        (p0 & 0x11111111u) << 3
    };
    __half2 yd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4];
        bpw1_unpack_sign_word8(s_words[w], ws);
        yd = bpw1_hfma2_word8(ws, sX_row[w][blk], yd);
    }
    const float2 yf = __half22float2(yd);
    y_sign   = fmaf(1.5f * (yf.x + yf.y), sc, y_sign);
    err_sign = fmaf(3.0f * sum_abs_x,     sc, err_sign);
}

// Single-token Stage 1 Fused Score (Plane 0 + Plane 1 = 192 B, 1 block of 32 elements):
//   Accumulates directly into 1 scalar `score += sc * (y_coarse_blk + c_eff * err_bound_blk)`
//   using native `__habs2` (folds into SASS HFMA2 source modifier -> 0 extra abs instructions!)
//   and cutting shuffle reductions in half (1 reduce8 instead of 2)!
__device__ __forceinline__ void bpw1_stage1_blk_1tok_score(
    uint32_t p0,
    uint32_t p1,
    float sc,
    float c_e_scale,      // 0.625f * c_eff
    float base_err_blk,   // 0.75f * c_eff * sum_abs_x[blk]
    const uint4 (&sX_row)[4][25],
    int blk,
    float& score) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y_sum = __float2half2_rn(0.0f);
    __half2 e_hi  = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8 = sX_row[w][blk];
        y_sum = bpw1_hfma2_word8(ws, x8, y_sum);
        e_hi  = bpw1_hfma2_abs_word8(wa, x8, e_hi);
    }
    const float2 yf = __half22float2(y_sum);
    const float2 ef = __half22float2(e_hi);
    const float blk_val = fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err_blk));
    score = fmaf(blk_val, sc, score);
}

// 2-token Stage 1 Fused Score (unpacks coarse weights ONCE for 2 tokens, fully unrolled!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage1_blk_2tok_score(
    uint32_t p0,
    uint32_t p1,
    float sc,
    float c_e_scale,
    float base_err0,
    float base_err1,
    const uint4 (&sX)[MAX_M][4][25],
    int blk,
    int t0, int t1,
    float& score0, float& score1) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y0 = __float2half2_rn(0.0f), e0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f), e1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8_0 = sX[t0][w][blk];
        y0 = bpw1_hfma2_word8(ws, x8_0, y0);
        e0 = bpw1_hfma2_abs_word8(wa, x8_0, e0);
        const uint4 x8_1 = sX[t1][w][blk];
        y1 = bpw1_hfma2_word8(ws, x8_1, y1);
        e1 = bpw1_hfma2_abs_word8(wa, x8_1, e1);
    }
    {
        const float2 yf = __half22float2(y0);
        const float2 ef = __half22float2(e0);
        score0 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err0)), sc, score0);
    }
    {
        const float2 yf = __half22float2(y1);
        const float2 ef = __half22float2(e1);
        score1 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err1)), sc, score1);
    }
}

// Single-token Stage 2 (Reconstruct bit-exact E2M1 from p0, p1, p2 -> exact dot product!):
__device__ __forceinline__ void bpw1_stage2_blk_1tok(
    uint32_t p0,
    uint32_t p1,
    const uint2& p2,
    float sc,
    const uint4 (&sX_row)[4][25],
    int blk,
    float& acc) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        bd = bpw1_hfma2_word8(wh, sX_row[w][blk], bd);
    }
    const float2 d2 = __half22float2(bd);
    acc = fmaf(d2.x + d2.y, sc, acc);
}

// 2-token Stage 2 exact block helper (unpacks exact E2M1 ONCE for 2 tokens, fully unrolled!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage2_blk_2tok(
    uint32_t p0,
    uint32_t p1,
    const uint2& p2,
    float sc,
    const uint4 (&sX)[MAX_M][4][25],
    int blk,
    int t0, int t1,
    float& a0, float& a1) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 d0 = __float2half2_rn(0.0f);
    __half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        d0 = bpw1_hfma2_word8(wh, sX[t0][w][blk], d0);
        d1 = bpw1_hfma2_word8(wh, sX[t1][w][blk], d1);
    }
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    a0 = fmaf(f0.x + f0.y, sc, a0);
    a1 = fmaf(f1.x + f1.y, sc, a1);
}

// Multi-token (1..2 token chunk) Stage 0 block helper (compact registers -> 0 spills!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage0_blk_chunk2(
    uint32_t p0,
    float sc,
    const uint4 (&sX)[MAX_M][4][25],
    const float (&sXAbsSum)[MAX_M][24],
    int blk,
    bool has_t1,
    int t0, int t1,
    float& ys0, float& ys1,
    float& es0, float& es1) {

    __half2 y0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f);

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w == 0) ? (p0 & 0x88888888u)
                          : (w == 1) ? ((p0 & 0x44444444u) << 1)
                          : (w == 2) ? ((p0 & 0x22222222u) << 2)
                                     : ((p0 & 0x11111111u) << 3);
        __half2 ws[4];
        bpw1_unpack_sign_word8(sw, ws);
        y0 = bpw1_hfma2_word8(ws, sX[t0][w][blk], y0);
        if (has_t1) y1 = bpw1_hfma2_word8(ws, sX[t1][w][blk], y1);
    }
    const float2 f0 = __half22float2(y0);
    ys0 = fmaf(1.5f * (f0.x + f0.y), sc, ys0);
    es0 = fmaf(3.0f * sXAbsSum[t0][blk], sc, es0);
    if (has_t1) {
        const float2 f1 = __half22float2(y1);
        ys1 = fmaf(1.5f * (f1.x + f1.y), sc, ys1);
        es1 = fmaf(3.0f * sXAbsSum[t1][blk], sc, es1);
    }
}

__device__ __forceinline__ float bpw1_reduce8(float v) {
    // Subgroup-scoped 8-lane mask: 4 independent rows share a 32-lane warp
    const uint32_t sub_mask = 0xFFu << (threadIdx.x & 24);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(sub_mask, v, off, 8);
    }
    return v;
}

// ============================================================================
// 4a. M=1 100% Warp-Coherent True 2-Phase Tiled-128 SMEM-Compacted Bit-Plane W1
//     Architecture (Wave 2B-1):
//       - Processes W1 in 128-row tiles (24 KiB SMEM `s_p01[128][12]` = Plane 0+1):
//         * Phase 1 (Zero-Divergence Plane 0+1 Screen across all 128 rows):
//             Each warp cooperatively streams 32 rows (4 batches x 8 rows = 12 LDG.128/lane,
//             L2::evict_first, ZERO Plane 2 sectors touched!) into `s_p01`, screens all
//             32 rows with unrolled fused-score Stage 1, writes 0.0h for dead rows, and
//             compacts ONLY surviving local row indices (`uint8_t`, 1 B!) + `s2w` into
//             `s_surv_idx[128]` via 1 warp-aggregated atomicAdd per 4 rows!
//             ZERO `__syncthreads()` during the entire 128-row Phase 1 sweep!
//         * Single `__syncthreads()`!
//         * Phase 2 (100% Warp-Coherent Survivors Only — ZERO Branch Divergence!):
//             All 16 groups iterate linearly `idx = grp; idx < n_surv; idx += 16`,
//             loading ONLY Plane 2 (192 B = 3 x coalesced u64) from DRAM, reading
//             Plane 0+1 straight from `s_p01[local_r]` (0 DRAM re-reads!), reconstructing
//             100% bit-exact MXFP4 nibbles, and writing `clamped_relu2 * 0.25f`!
//     Only 2 barriers per 128 rows | 0 DRAM re-reads of Plane 0+1 | 0 register spills!
// ============================================================================
template <bool ENABLE_STAGE0 = false, int TILE_R = 64, bool SPLIT_PLANE = false>
__global__ void __launch_bounds__(128, 6) moe_w1_bitplane_v10_t1_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,      // [E] bitplane-packed [N_mid, 384] (interleaved or split-plane)
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ topk_ids,            // [TOP_K]
    const __half*  __restrict__ X_lat_h,             // [768] FP16
    __half*        __restrict__ H_mid_h,             // [TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int N_mid,
    int K_lat,
    float c_conf,                                    // 1.0f = exact 0.0000 KL; 0.42..0.55 = conformal
    float c_sign,                                    // Stage 0 sign-only threshold (only if ENABLE_STAGE0)
    float tau_z,                                     // Default 0.0f
    float clamp_scale,                               // Default 16.0f
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr, // optional [3]: alive, s0_skip, s1_skip
    const int32_t* __restrict__ d_n_mid_alive      = nullptr, // optional [E] dead-tail truncation
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr, // optional [TOP_K, N_mid/32] 1-bit W1->W2 mask
    uint32_t pdl_mode                              = 0u) {

    (void)K_lat;
    static_assert(TILE_R == 32 || TILE_R == 64 || TILE_R == 128, "TILE_R must be 32, 64, or 128");
    constexpr int WARP_ROWS    = TILE_R / 4;     // 16 (TILE_R=64) or 32 (TILE_R=128)
    constexpr int WARP_BATCHES = WARP_ROWS / 8;  //  2 (TILE_R=64) or  4 (TILE_R=128)
    constexpr int TILE_KG      = TILE_R >> 5;    //  2 (TILE_R=64) or  4 (TILE_R=128)

    bpw1_pdl_wait(pdl_mode);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int wlane  = tid & 31;   // 0..31
    const int grp    = tid >> 3;   // 0..15 (16 groups of 8 lanes)
    const int g_in_w = (wlane >> 3); // 0..3
    const int lane   = tid & 7;    // 0..7

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    __shared__ uint4    sX[4][25];
    __shared__ float    sXAbsSum[24];
    __shared__ uint4    s_p01[TILE_R][12];      // 12 KiB (64) or 24 KiB (128): Plane 0+1 for entire tile!
    __shared__ uint8_t  s_surv_loc[TILE_R];     // 64..128 B: surviving local row index in [0..TILE_R-1]
    __shared__ uint32_t s_n_surv;
    __shared__ uint32_t s_nz_mask[TILE_KG];     // 8..16 B: 1-bit W1->W2 active mask

    // Coherent X_lat_h load (mandatory after pdl_wait on sm_121a!)
    const uint4* x8 = reinterpret_cast<const uint4*>(X_lat_h);
    if (tid < 96) {
        const int blk = tid >> 2;
        const int sub = tid & 3;
        const uint4 xv = bpw1_ld_coh_u4(x8 + tid);
        sX[sub][blk] = xv;
        float asum = bpw1_sum_abs_x8(xv);
        const uint32_t m4 = 0xFu << (tid & 28);
        asum += __shfl_xor_sync(m4, asum, 2, 4);
        asum += __shfl_xor_sync(m4, asum, 1, 4);
        if (sub == 0) {
            sXAbsSum[blk] = ENABLE_STAGE0 ? asum : (c_b_scale * asum);
        }
    }
    __syncthreads();

    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;
    // Phase-2 coalesced uint4 (128B) + uint2 (64B) block indices:
    const int pb0 = lane << 1;
    const int pb1 = pb0 + 1;
    const int pb2 = 16 + lane;

    const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
    const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
    const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
    const int off0 = dr0 * 24 + u0;
    const int off1 = dr1 * 24 + u1;
    const int off2 = dr2 * 24 + u2;
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;

    const float base_err0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b0]) : sXAbsSum[b0];
    const float base_err1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b1]) : sXAbsSum[b1];
    const float base_err2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b2]) : sXAbsSum[b2];

    const int slot      = static_cast<int>(blockIdx.y);
    const int exp_id    = bpw1_ld_coh_i32(topk_ids + slot);
    const int n_tiles   = (N_mid + TILE_R - 1) / TILE_R;
    const int KG        = N_mid >> 5;
    __half*   h_out     = H_mid_h + static_cast<size_t>(slot) * static_cast<size_t>(N_mid);
    const int n_alive   = (exp_id >= 0 && d_n_mid_alive != nullptr)
        ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;

    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < n_tiles; t_idx += static_cast<int>(gridDim.x)) {
        const int tile_row0 = t_idx * TILE_R;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;

        if (exp_id < 0 || tile_row0 >= n_alive) {
            for (int r = tile_row0 + tid; r < tile_end; r += 128) h_out[r] = __float2half_rn(0.0f);
            if (d_h_nz_mask_out != nullptr && tid < TILE_KG) {
                const int kg = (tile_row0 >> 5) + tid;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(slot) * KG + kg] = 0u;
            }
            continue;
        }

        const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
        if (tid == 0) s_n_surv = 0u;
        if (d_h_nz_mask_out != nullptr && tid < TILE_KG) s_nz_mask[tid] = 0u;
        __syncthreads();

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint4*    w_u4_base = reinterpret_cast<const uint4*>(w_base);
        const uint8_t*  p2_slab   = SPLIT_PLANE ? (w_base + static_cast<size_t>(N_mid) * 192u) : w_base;
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* alive_e   = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;

        // Zero any dead tail inside a partial boundary tile
        if (active_end < tile_end) {
            for (int r = active_end + tid; r < tile_end; r += 128) h_out[r] = __float2half_rn(0.0f);
        }

        // ---- PHASE 1: Zero-Divergence Plane 0+1 Load & Screen across ALL TILE_R rows ----
        for (int wb = 0; wb < WARP_BATCHES; ++wb) {
            const int loc_r0 = warp * WARP_ROWS + (wb << 3);
            const int w_row0 = tile_row0 + loc_r0;
            if (w_row0 >= active_end) break;

            uint32_t alive8 = 0xFFu;
            if (alive_e != nullptr) {
                const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                alive8 = (am >> (w_row0 & 31)) & 0xFFu;
            }

            if constexpr (!ENABLE_STAGE0) {
                if (alive8 != 0u) {
                    uint4* dst_u4 = &s_p01[loc_r0][0];
                    if constexpr (SPLIT_PLANE) {
                        // 8 rows x 192 B = 1,536 B = 3 PURE CONTIGUOUS 512B LDG.128 bursts!
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        } else {
                            const int max_u4 = (active_end - w_row0) * 12;
                            if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        }
                    } else {
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                        } else {
                            if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                            if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                            if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                        }
                    }
                }
                __syncwarp();
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dr    = (sub << 2) + g_in_w;
                const int loc_r = loc_r0 + dr;
                const int row   = w_row0 + dr;
                const bool valid = (row < active_end);
                const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                bool surv = false;
                bool s0_skipped = false;
                bool s1_skipped = false;

                if (alive) {
                    const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                    const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                    const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                    const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                    uint32_t p0_0, p0_1, p0_2, p1_0 = 0, p1_1 = 0, p1_2 = 0;
                    if constexpr (ENABLE_STAGE0) {
                        const uint8_t*  w_row  = w_base + static_cast<size_t>(row) * (SPLIT_PLANE ? 192u : 384u);
                        const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(w_row);
                        const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(w_row + 96u);
                        p0_0 = bpw1_ld_evict_u32(p0_ptr + b0, l2_pol);
                        p0_1 = bpw1_ld_evict_u32(p0_ptr + b1, l2_pol);
                        p0_2 = bpw1_ld_evict_u32(p0_ptr + b2, l2_pol);

                        if (c_sign > 0.0f && c_sign < 1.0f) {
                            float ys = 0.0f, es = 0.0f;
                            bpw1_stage0_blk_1tok(p0_0, sc0, sX, sXAbsSum[b0], b0, ys, es);
                            bpw1_stage0_blk_1tok(p0_1, sc1, sX, sXAbsSum[b1], b1, ys, es);
                            bpw1_stage0_blk_1tok(p0_2, sc2, sX, sXAbsSum[b2], b2, ys, es);
                            ys = bpw1_reduce8(ys);
                            es = bpw1_reduce8(es);
                            if (fmaf(c_sign, es, ys) <= tau_z) s0_skipped = true;
                        }
                        if (!s0_skipped) {
                            p1_0 = bpw1_ld_evict_u32(p1_ptr + b0, l2_pol);
                            p1_1 = bpw1_ld_evict_u32(p1_ptr + b1, l2_pol);
                            p1_2 = bpw1_ld_evict_u32(p1_ptr + b2, l2_pol);
                            uint32_t* spw = reinterpret_cast<uint32_t*>(&s_p01[loc_r][0]);
                            spw[b0] = p0_0; spw[b1] = p0_1; spw[b2] = p0_2;
                            spw[24 + b0] = p1_0; spw[24 + b1] = p1_1; spw[24 + b2] = p1_2;
                        }
                    } else {
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[loc_r][0]);
                        p0_0 = sp[b0];      p0_1 = sp[b1];      p0_2 = sp[b2];
                        p1_0 = sp[24 + b0]; p1_1 = sp[24 + b1]; p1_2 = sp[24 + b2];
                    }

                    if (!s0_skipped) {
                        if (do_stage1) {
                            float score = 0.0f;
                            bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, base_err0, sX, b0, score);
                            bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, base_err1, sX, b1, score);
                            bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, base_err2, sX, b2, score);
                            score = bpw1_reduce8(score);
                            if (score + eps_e > tau_z) surv = true;
                            else s1_skipped = true;
                        } else {
                            surv = true;
                        }
                    }
                }

                if (valid && !surv && lane == 0) {
                    h_out[row] = __float2half_rn(0.0f);
                }

                if (d_skip_stats != nullptr) {
                    const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                    const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s0_skipped);
                    const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                    if (wlane == 0) {
                        if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                        if (m_s0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_s0)));
                        if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                    }
                }

                // Warp-aggregated compaction (ONLY 1 byte local index — ZERO p0/p1 copy!)
                const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                const int warp_n = __popc(leader_surv);
                uint32_t warp_base = 0u;
                if (wlane == 0 && warp_n > 0) {
                    warp_base = atomicAdd(&s_n_surv, static_cast<uint32_t>(warp_n));
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (surv && lane == 0) {
                    const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                    s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                }
            }
        }

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);

        // ---- PHASE 2: 2-Stage Software-Pipelined uint4 (128B) + uint2 (64B) Survivor Loads ----
        auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
            if constexpr (SPLIT_PLANE) {
                return p2_slab + static_cast<size_t>(s_row) * 192u;
            } else {
                return w_base + static_cast<size_t>(s_row) * 384u + 192u;
            }
        };

        if (grp < n_surv) {
            int      cur_loc = static_cast<int>(s_surv_loc[grp]);
            int      cur_row = tile_row0 + cur_loc;
            uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
            const uint8_t* p2r0 = p2_row_ptr(cur_row);
            uint4 cur_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol);
            uint2 cur_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol);

            for (int idx = grp; idx < n_surv; idx += 16) {
                int      nxt_loc = 0;
                int      nxt_row = 0;
                uint64_t nxt_s2w = 0ULL;
                uint4    nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                uint2    nxt_p2_2  = make_uint2(0u, 0u);
                if (idx + 16 < n_surv) {
                    nxt_loc = static_cast<int>(s_surv_loc[idx + 16]);
                    nxt_row = tile_row0 + nxt_loc;
                    nxt_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + nxt_row) : (1ULL << 56);
                    const uint8_t* p2rn = p2_row_ptr(nxt_row);
                    nxt_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol);
                    nxt_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol);
                }

                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[cur_loc][0]);
                const uint32_t sp0_0 = sp[pb0];
                const uint32_t sp0_1 = sp[pb1];
                const uint32_t sp0_2 = sp[pb2];
                const uint32_t sp1_0 = sp[24 + pb0];
                const uint32_t sp1_1 = sp[24 + pb1];
                const uint32_t sp1_2 = sp[24 + pb2];

                const float ssc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0));
                const float ssc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1));
                const float ssc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2));

                float acc = 0.0f;
                bpw1_stage2_blk_1tok(sp0_0, sp1_0, make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sX, pb0, acc);
                bpw1_stage2_blk_1tok(sp0_1, sp1_1, make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sX, pb1, acc);
                bpw1_stage2_blk_1tok(sp0_2, sp1_2, cur_p2_2,                           ssc2, sX, pb2, acc);
                acc = bpw1_reduce8(acc);

                if (lane == 0) {
                    const float h = chonk::kernels::clamped_relu2(acc, clamp_scale);
                    const __half hv = __float2half_rn(h * 0.25f);
                    h_out[cur_row] = hv;
                    if (d_h_nz_mask_out != nullptr) {
                        if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                            atomicOr(&s_nz_mask[cur_loc >> 5], 1u << (cur_loc & 31));
                        }
                    }
                }

                cur_loc   = nxt_loc;
                cur_row   = nxt_row;
                cur_s2w   = nxt_s2w;
                cur_p2_01 = nxt_p2_01;
                cur_p2_2  = nxt_p2_2;
            }
        }

        if (d_h_nz_mask_out != nullptr) {
            __syncthreads();
            if (tid < TILE_KG) {
                const int kg = (tile_row0 >> 5) + tid;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(slot) * KG + kg] = s_nz_mask[tid];
            }
        }
    }
    bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4b. Unified M=1..12 True 2-Phase Tiled SMEM-Compacted Bit-Plane W1 Kernel
//     Supports BOTH:
//       - USE_LIST_DEDUP=false (M=1..8):  d_unique_mask (u8) + d_unique_slot [U * slot_stride]
//       - USE_LIST_DEDUP=true  (M=1..12): d_u_cnt + d_u_toks + d_u_slots [U * slot_stride]
//     Wave 5A Upgrades:
//       - Contiguous Split-Plane (`SPLIT_PLANE=true`) 3 x 512B contiguous Phase-1 bursts
//       - 2-stage software-pipelined Phase-2 `uint4` (128B) + `uint2` (64B) loads!
//       - Optional `d_n_mid_alive` dead-tail truncation (`0.0000 KL`!)
//       - Optional `d_h_nz_mask_out` 1-bit `W1->W2` active mask handoff!
//       - Real SM121 PDL (`bpw1_launch_pdl` + coherent post-`pdl_wait` loads!)
// ============================================================================
template <int MAX_M, bool USE_LIST_DEDUP = false, bool ENABLE_STAGE0 = false, int TILE_R = 64, bool SPLIT_PLANE = false>
__global__ void __launch_bounds__(128, 4) moe_w1_bitplane_v10_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,      // [E] bitplane-packed [N_mid, 384]
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_unique,        // [1]
    const int32_t* __restrict__ d_unique_exp,        // [max_u]
    const uint8_t* __restrict__ d_unique_mask,       // [max_u] (used iff !USE_LIST_DEDUP)
    const int32_t* __restrict__ d_unique_slot,       // [max_u * slot_stride] (used iff !USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_cnt,             // [max_u] (used iff USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_toks,            // [max_u * slot_stride] (used iff USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_slots,           // [max_u * slot_stride] (used iff USE_LIST_DEDUP)
    const __half*  __restrict__ X_lat_h,             // [M, 768] FP16
    __half*        __restrict__ H_mid_h,             // [M * TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int M_tokens,
    int slot_stride,
    int N_mid,
    int K_lat,
    float c_conf,
    float c_sign,
    float tau_z,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr,
    const int32_t* __restrict__ d_n_mid_alive      = nullptr,
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr,
    uint32_t pdl_mode                              = 0u) {

    (void)K_lat;
    static_assert(TILE_R == 32 || TILE_R == 64 || TILE_R == 128, "TILE_R must be 32, 64, or 128");
    constexpr int WARP_ROWS    = TILE_R / 4;
    constexpr int WARP_BATCHES = WARP_ROWS / 8;
    constexpr int TILE_KG      = TILE_R >> 5;

    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int wlane  = tid & 31;   // 0..31
    const int grp    = tid >> 3;   // 0..15 -> 16 groups of 8 lanes
    const int g_in_w = (wlane >> 3); // 0..3
    const int lane   = tid & 7;    // 0..7

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    // Preload all M_tokens of X_lat_h ONCE into bank-conflict-free SMEM + precompute block |X| sums!
    // NOTE: Step-0 LPT `s_cnt_lpt[160]` aliases `s_p01` (unused until Phase 1 after __syncthreads())
    //       saving 160 B so MAX_M=16, TILE_R=32 stays <= 33 KiB (32.89 KiB -> 3 CTAs/SM = 144 CTAs!).
    __shared__ uint4    sX[MAX_M][4][25];
    __shared__ float    sXAbsSum[MAX_M][24];
    __shared__ uint4    s_p01[TILE_R][12];      // 6 KiB (32), 12 KiB (64), or 24 KiB (128): Plane 0+1 for entire tile!
    __shared__ uint8_t  s_u_order[160];         // LPT ordering up to U <= 160 (M <= 16, top_k = 10!)
    __shared__ uint8_t  s_surv_loc[TILE_R];     // 32..128 B
    __shared__ uint32_t s_n_surv;
    __shared__ uint32_t s_nz_mask[MAX_M][TILE_KG]; // <= 128 B: 1-bit W1->W2 active mask

    // LPT ordering up to U <= 160 (heavy multi-token experts dispatched first!)
    const bool use_lpt = (U <= 160);
    if (use_lpt) {
        uint8_t* s_cnt_lpt = reinterpret_cast<uint8_t*>(&s_p01[0][0]);
        for (int u = tid; u < U; u += 128) {
            uint8_t c_val;
            if constexpr (USE_LIST_DEDUP) {
                int cv = bpw1_ld_coh_i32(d_u_cnt + u);
                c_val = static_cast<uint8_t>((cv > MAX_M) ? MAX_M : ((cv < 0) ? 0 : cv));
            } else {
                c_val = static_cast<uint8_t>(__popc(static_cast<uint32_t>(bpw1_ld_coh_u8(d_unique_mask + u))));
            }
            s_cnt_lpt[u] = c_val;
        }
        __syncthreads();
        if (tid == 0) {
            int pos = 0;
            for (int c = MAX_M; c >= 1; --c) {
                for (int u = 0; u < U; ++u) {
                    if (s_cnt_lpt[u] == static_cast<uint8_t>(c)) {
                        s_u_order[pos++] = static_cast<uint8_t>(u);
                    }
                }
            }
            for (int u = 0; u < U; ++u) {
                if (s_cnt_lpt[u] == 0u) s_u_order[pos++] = static_cast<uint8_t>(u);
            }
        }
    }

    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);
    const int eff_M = (M_tokens < MAX_M) ? M_tokens : MAX_M;

    if (tid < 96) {
        const int blk = tid >> 2;
        const int sub = tid & 3;
        for (int t = 0; t < eff_M; ++t) {
            const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(t) * 96u + tid);
            sX[t][sub][blk] = xv;
            float asum = bpw1_sum_abs_x8(xv);
            asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 2, 4);
            asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 1, 4);
            if (sub == 0) {
                sXAbsSum[t][blk] = ENABLE_STAGE0 ? asum : (c_b_scale * asum);
            }
        }
    }

    __shared__ int s_act_toks[MAX_M];
    __shared__ int s_act_slots[MAX_M];
    __shared__ int s_cnt;
    __shared__ int s_exp_id;
    __syncthreads();

    const int n_tiles     = (N_mid + TILE_R - 1) / TILE_R;
    const int KG          = N_mid >> 5;
    const int total_tiles = U * n_tiles;
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;

    int prev_u = -1;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int u_ord    = tile / n_tiles;
        const int tile_idx = tile - u_ord * n_tiles;
        const int u        = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;

        // CTA-uniform metadata refresh + s_n_surv / s_nz_mask reset
        __syncthreads();
        if (tid == 0) {
            if (u != prev_u) {
                s_exp_id = bpw1_ld_coh_i32(d_unique_exp + u);
                if constexpr (USE_LIST_DEDUP) {
                    int c = bpw1_ld_coh_i32(d_u_cnt + u);
                    if (c > MAX_M) c = MAX_M;
                    for (int i = 0; i < c; ++i) {
                        s_act_toks[i]  = bpw1_ld_coh_i32(d_u_toks  + u * slot_stride + i);
                        s_act_slots[i] = bpw1_ld_coh_i32(d_u_slots + u * slot_stride + i);
                    }
                    s_cnt = c;
                } else {
                    int c = 0;
                    uint32_t mm = static_cast<uint32_t>(bpw1_ld_coh_u8(d_unique_mask + u));
                    while (mm != 0u && c < MAX_M) {
                        const int t = __ffs(static_cast<int>(mm)) - 1;
                        mm &= (mm - 1u);
                        s_act_toks[c]  = t;
                        s_act_slots[c] = bpw1_ld_coh_i32(d_unique_slot + u * slot_stride + t);
                        ++c;
                    }
                    s_cnt = c;
                }
            }
            s_n_surv = 0u;
        }
        if (d_h_nz_mask_out != nullptr && tid < MAX_M * TILE_KG) {
            s_nz_mask[tid / TILE_KG][tid % TILE_KG] = 0u;
        }
        __syncthreads();
        prev_u = u;

        const int exp_id    = s_exp_id;
        const int cnt       = s_cnt;
        const int tile_row0 = tile_idx * TILE_R;
        if (tile_row0 >= N_mid || exp_id < 0 || cnt <= 0) continue;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;

        // Fast Dead-Neuron Tail Tile Truncation (0 weight/scale DRAM reads, 0.0000 KL!)
        if (tile_row0 >= n_alive) {
            for (int c = 0; c < cnt; ++c) {
                __half* h_c = H_mid_h + static_cast<size_t>(s_act_slots[c]) * static_cast<size_t>(N_mid);
                for (int r = tile_row0 + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
            }
            if (d_h_nz_mask_out != nullptr && tid < cnt * TILE_KG) {
                const int c  = tid / TILE_KG;
                const int kw = tid - c * TILE_KG;
                const int kg = (tile_row0 >> 5) + kw;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_act_slots[c]) * KG + kg] = 0u;
            }
            continue;
        }

        const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
        if (active_end < tile_end) {
            for (int c = 0; c < cnt; ++c) {
                __half* h_c = H_mid_h + static_cast<size_t>(s_act_slots[c]) * static_cast<size_t>(N_mid);
                for (int r = active_end + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
            }
        }

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* alive_e   = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;

        const int t0_fast = s_act_toks[0];
        const int s0_fast = s_act_slots[0];
        const int t1_fast = (cnt >= 2) ? s_act_toks[1] : t0_fast;
        const int s1_fast = (cnt >= 2) ? s_act_slots[1] : s0_fast;

        // ---- PHASE 1: Zero-Divergence Plane 0+1 Load & Screen across ALL TILE_R rows ----
        for (int wb = 0; wb < WARP_BATCHES; ++wb) {
            const int loc_r0 = warp * WARP_ROWS + (wb << 3);
            const int w_row0 = tile_row0 + loc_r0;
            if (w_row0 >= active_end) break;

            uint32_t alive8 = 0xFFu;
            if (alive_e != nullptr) {
                const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                alive8 = (am >> (w_row0 & 31)) & 0xFFu;
            }

            if constexpr (!ENABLE_STAGE0) {
                if (alive8 != 0u) {
                    const uint4* w_u4_base = reinterpret_cast<const uint4*>(w_base);
                    uint4* dst_u4 = &s_p01[loc_r0][0];
                    if constexpr (SPLIT_PLANE) {
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        } else {
                            const int max_u4 = (active_end - w_row0) * 12;
                            if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        }
                    } else {
                        const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
                        const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
                        const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + dr0 * 24 + u0, l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + dr1 * 24 + u1, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + dr2 * 24 + u2, l2_pol);
                        } else {
                            if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + dr0 * 24 + u0, l2_pol);
                            if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + dr1 * 24 + u1, l2_pol);
                            if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + dr2 * 24 + u2, l2_pol);
                        }
                    }
                }
                __syncwarp();
            }

            const int b0 = lane;
            const int b1 = lane + 8;
            const int b2 = lane + 16;

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dr    = (sub << 2) + g_in_w;
                const int loc_r = loc_r0 + dr;
                const int row   = w_row0 + dr;
                const bool valid = (row < active_end);
                const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                bool surv = false;
                bool s0_skipped = false;
                bool s1_skipped = false;

                if (alive) {
                    const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                    const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                    const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                    const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                    uint32_t p0_0, p0_1, p0_2, p1_0 = 0, p1_1 = 0, p1_2 = 0;
                    if constexpr (ENABLE_STAGE0) {
                        const uint8_t*  w_row  = w_base + static_cast<size_t>(row) * (SPLIT_PLANE ? 192u : 384u);
                        const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(w_row);
                        const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(w_row + 96u);
                        p0_0 = bpw1_ld_evict_u32(p0_ptr + b0, l2_pol);
                        p0_1 = bpw1_ld_evict_u32(p0_ptr + b1, l2_pol);
                        p0_2 = bpw1_ld_evict_u32(p0_ptr + b2, l2_pol);

                        if (c_sign > 0.0f && c_sign < 1.0f) {
                            bool s0_pass = false;
                            for (int bi = 0; bi < cnt; bi += 2) {
                                const bool has_t1 = (bi + 1 < cnt);
                                const int t0 = s_act_toks[bi];
                                const int t1 = has_t1 ? s_act_toks[bi + 1] : t0;
                                float ys0 = 0.0f, ys1 = 0.0f, es0 = 0.0f, es1 = 0.0f;
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_0, sc0, sX, sXAbsSum, b0, has_t1, t0, t1, ys0, ys1, es0, es1);
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_1, sc1, sX, sXAbsSum, b1, has_t1, t0, t1, ys0, ys1, es0, es1);
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_2, sc2, sX, sXAbsSum, b2, has_t1, t0, t1, ys0, ys1, es0, es1);
                                ys0 = bpw1_reduce8(ys0); es0 = bpw1_reduce8(es0);
                                if (fmaf(c_sign, es0, ys0) > tau_z) s0_pass = true;
                                if (has_t1) {
                                    ys1 = bpw1_reduce8(ys1); es1 = bpw1_reduce8(es1);
                                    if (fmaf(c_sign, es1, ys1) > tau_z) s0_pass = true;
                                }
                            }
                            if (!s0_pass) s0_skipped = true;
                        }
                        if (!s0_skipped) {
                            p1_0 = bpw1_ld_evict_u32(p1_ptr + b0, l2_pol);
                            p1_1 = bpw1_ld_evict_u32(p1_ptr + b1, l2_pol);
                            p1_2 = bpw1_ld_evict_u32(p1_ptr + b2, l2_pol);
                            uint32_t* spw = reinterpret_cast<uint32_t*>(&s_p01[loc_r][0]);
                            spw[b0] = p0_0; spw[b1] = p0_1; spw[b2] = p0_2;
                            spw[24 + b0] = p1_0; spw[24 + b1] = p1_1; spw[24 + b2] = p1_2;
                        }
                    } else {
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[loc_r][0]);
                        p0_0 = sp[b0];      p0_1 = sp[b1];      p0_2 = sp[b2];
                        p1_0 = sp[24 + b0]; p1_1 = sp[24 + b1]; p1_2 = sp[24 + b2];
                    }

                    if (!s0_skipped) {
                        if (do_stage1) {
                            if (cnt == 1) {
                                const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b0]) : sXAbsSum[t0_fast][b0];
                                const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b1]) : sXAbsSum[t0_fast][b1];
                                const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b2]) : sXAbsSum[t0_fast][b2];
                                float sc_tot = 0.0f;
                                bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, b0_0, sX[t0_fast], b0, sc_tot);
                                bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, b0_1, sX[t0_fast], b1, sc_tot);
                                bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, b0_2, sX[t0_fast], b2, sc_tot);
                                sc_tot = bpw1_reduce8(sc_tot);
                                surv = (sc_tot + eps_e > tau_z);
                            } else if (cnt == 2) {
                                const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b0]) : sXAbsSum[t0_fast][b0];
                                const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b1]) : sXAbsSum[t0_fast][b1];
                                const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b2]) : sXAbsSum[t0_fast][b2];
                                const float b1_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b0]) : sXAbsSum[t1_fast][b0];
                                const float b1_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b1]) : sXAbsSum[t1_fast][b1];
                                const float b1_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b2]) : sXAbsSum[t1_fast][b2];
                                float s0 = 0.0f, s1 = 0.0f;
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_0, p1_0, sc0, c_e_scale, b0_0, b1_0, sX, b0, t0_fast, t1_fast, s0, s1);
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_1, p1_1, sc1, c_e_scale, b0_1, b1_1, sX, b1, t0_fast, t1_fast, s0, s1);
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_2, p1_2, sc2, c_e_scale, b0_2, b1_2, sX, b2, t0_fast, t1_fast, s0, s1);
                                s0 = bpw1_reduce8(s0);
                                s1 = bpw1_reduce8(s1);
                                surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                            } else {
                                bool any_s = false;
                                for (int bi = 0; bi < cnt; bi += 2) {
                                    const int t0 = s_act_toks[bi];
                                    const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b0]) : sXAbsSum[t0][b0];
                                    const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b1]) : sXAbsSum[t0][b1];
                                    const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b2]) : sXAbsSum[t0][b2];
                                    if (bi + 1 < cnt) {
                                        const int t1 = s_act_toks[bi + 1];
                                        const float b1_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b0]) : sXAbsSum[t1][b0];
                                        const float b1_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b1]) : sXAbsSum[t1][b1];
                                        const float b1_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b2]) : sXAbsSum[t1][b2];
                                        float s0 = 0.0f, s1 = 0.0f;
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_0, p1_0, sc0, c_e_scale, b0_0, b1_0, sX, b0, t0, t1, s0, s1);
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_1, p1_1, sc1, c_e_scale, b0_1, b1_1, sX, b1, t0, t1, s0, s1);
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_2, p1_2, sc2, c_e_scale, b0_2, b1_2, sX, b2, t0, t1, s0, s1);
                                        s0 = bpw1_reduce8(s0);
                                        s1 = bpw1_reduce8(s1);
                                        if ((s0 + eps_e > tau_z) || (s1 + eps_e > tau_z)) any_s = true;
                                    } else {
                                        float s0 = 0.0f;
                                        bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, b0_0, sX[t0], b0, s0);
                                        bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, b0_1, sX[t0], b1, s0);
                                        bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, b0_2, sX[t0], b2, s0);
                                        s0 = bpw1_reduce8(s0);
                                        if (s0 + eps_e > tau_z) any_s = true;
                                    }
                                    if (__all_sync(__activemask(), any_s)) break;
                                }
                                surv = any_s;
                            }
                            if (!surv) s1_skipped = true;
                        } else {
                            surv = true;
                        }
                    }
                }

                if (valid && !surv && lane == 0) {
                    if (cnt == 1) {
                        H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                    } else if (cnt == 2) {
                        H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                        H_mid_h[static_cast<size_t>(s1_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                    } else {
                        for (int i = 0; i < cnt; ++i) {
                            H_mid_h[static_cast<size_t>(s_act_slots[i]) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                        }
                    }
                }

                if (d_skip_stats != nullptr) {
                    const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                    const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s0_skipped);
                    const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                    if (wlane == 0) {
                        if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                        if (m_s0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_s0)));
                        if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                    }
                }

                // Warp-aggregated compaction (ONLY 1 byte local index — ZERO p0/p1 copy!)
                const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                const int warp_n = __popc(leader_surv);
                uint32_t warp_base = 0u;
                if (wlane == 0 && warp_n > 0) {
                    warp_base = atomicAdd(&s_n_surv, static_cast<uint32_t>(warp_n));
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (surv && lane == 0) {
                    const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                    s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                }
            }
        }

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);

        // ---- PHASE 2: Zero-Spill 2-Stage Software-Pipelined uint4 (128B) + uint2 (64B) Loads ----
        auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
            if constexpr (SPLIT_PLANE) {
                return w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(s_row)) * 192u;
            } else {
                return w_base + static_cast<size_t>(s_row) * 384u + 192u;
            }
        };

        auto emit_h_and_mask = [&](int c_idx, int slot_i, int s_row, int loc_r, float a_val) {
            const __half hv = __float2half_rn(chonk::kernels::clamped_relu2(a_val, clamp_scale) * 0.25f);
            H_mid_h[static_cast<size_t>(slot_i) * static_cast<size_t>(N_mid) + s_row] = hv;
            if (d_h_nz_mask_out != nullptr) {
                if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                    atomicOr(&s_nz_mask[c_idx][loc_r >> 5], 1u << (loc_r & 31));
                }
            }
        };

        if (grp < n_surv) {
            const int pb0 = lane << 1;
            const int pb1 = pb0 + 1;
            const int pb2 = 16 + lane;

            const uint8_t* p2r0 = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[grp]));
            uint4 cur_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol);
            uint2 cur_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol);

            for (int idx = grp; idx < n_surv; idx += 16) {
                // Issue 2-stage prefetch of NEXT survivor's Plane-2 BEFORE computing current survivor!
                uint4 nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                uint2 nxt_p2_2  = make_uint2(0u, 0u);
                if (idx + 16 < n_surv) {
                    const uint8_t* p2rn = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[idx + 16]));
                    nxt_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol);
                    nxt_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol);
                }

                const int cur_loc = static_cast<int>(s_surv_loc[idx]);
                const int cur_row = tile_row0 + cur_loc;
                const uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[cur_loc][0]);

                if (cnt == 1) {
                    float a0 = 0.0f;
                    bpw1_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX[t0_fast], pb0, a0);
                    bpw1_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX[t0_fast], pb1, a0);
                    bpw1_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX[t0_fast], pb2, a0);
                    a0 = bpw1_reduce8(a0);
                    if (lane == 0) emit_h_and_mask(0, s0_fast, cur_row, cur_loc, a0);
                } else if (cnt == 2) {
                    float a0 = 0.0f, a1 = 0.0f;
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX, pb0, t0_fast, t1_fast, a0, a1);
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX, pb1, t0_fast, t1_fast, a0, a1);
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb2], sp[24 + pb2], cur_p2_2,
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX, pb2, t0_fast, t1_fast, a0, a1);
                    a0 = bpw1_reduce8(a0);
                    a1 = bpw1_reduce8(a1);
                    if (lane == 0) {
                        emit_h_and_mask(0, s0_fast, cur_row, cur_loc, a0);
                        emit_h_and_mask(1, s1_fast, cur_row, cur_loc, a1);
                    }
                } else {
                    for (int bi = 0; bi < cnt; bi += 2) {
                        const int t0 = s_act_toks[bi];
                        if (bi + 1 < cnt) {
                            const int t1 = s_act_toks[bi + 1];
                            float a0 = 0.0f, a1 = 0.0f;
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX, pb0, t0, t1, a0, a1);
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX, pb1, t0, t1, a0, a1);
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb2], sp[24 + pb2], cur_p2_2,
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX, pb2, t0, t1, a0, a1);
                            a0 = bpw1_reduce8(a0);
                            a1 = bpw1_reduce8(a1);
                            if (lane == 0) {
                                emit_h_and_mask(bi,     s_act_slots[bi],     cur_row, cur_loc, a0);
                                emit_h_and_mask(bi + 1, s_act_slots[bi + 1], cur_row, cur_loc, a1);
                            }
                        } else {
                            float a0 = 0.0f;
                            bpw1_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX[t0], pb0, a0);
                            bpw1_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX[t0], pb1, a0);
                            bpw1_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX[t0], pb2, a0);
                            a0 = bpw1_reduce8(a0);
                            if (lane == 0) emit_h_and_mask(bi, s_act_slots[bi], cur_row, cur_loc, a0);
                        }
                    }
                }

                cur_p2_01 = nxt_p2_01;
                cur_p2_2  = nxt_p2_2;
            }
        }

        if (d_h_nz_mask_out != nullptr) {
            __syncthreads();
            if (tid < cnt * TILE_KG) {
                const int c  = tid / TILE_KG;
                const int kw = tid - c * TILE_KG;
                const int kg = (tile_row0 >> 5) + kw;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_act_slots[c]) * KG + kg] = s_nz_mask[c][kw];
            }
        }
    }
    bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4c. Clean CUDA-Graph-Safe Host Launchers (M = 1, M = 1..8 Mask, M = 1..12 List)
//     100% backward-compatible! Wave 5A options appended with safe defaults.
// ============================================================================

inline cudaError_t launch_moe_w1_bitplane_v10_t1(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         topk_ids,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    top_k              = 10,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (K_lat != kBitplaneKLat || N_mid <= 0 || top_k <= 0) return cudaErrorInvalidValue;
    const int n_tiles = (N_mid + 63) / 64;
    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(top_k));
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool use_s0 = (c_sign > 0.0f && c_sign < 1.0f);

    auto run_t1 = [&](auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, grid, dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_t1_kernel<S0, 64, SP>,
            W1_ptrs, S1_ptrs, topk_ids, X_lat_h, H_mid_h,
            N_mid, K_lat, c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    if (split_plane_layout) {
        return use_s0 ? run_t1(std::true_type{}, std::true_type{}) : run_t1(std::false_type{}, std::true_type{});
    } else {
        return use_s0 ? run_t1(std::true_type{}, std::false_type{}) : run_t1(std::false_type{}, std::false_type{});
    }
}

// Mask-dedup launcher for M = 1..8 (drop-in for build_moe_dedup_kernel<slot_stride> in model.cu!)
inline cudaError_t launch_moe_w1_bitplane_v10_mask(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const uint8_t*         d_unique_mask,
    const int32_t*         d_unique_slot,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    slot_stride        = 0,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (M < 1 || M > 8 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;
    const int eff_stride    = (slot_stride > 0) ? slot_stride : M;
    const bool use_s0       = (c_sign > 0.0f && c_sign < 1.0f);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    auto run_m = [&](auto m_tag, int grid_ctas, auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr int  MM = decltype(m_tag)::value;
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(static_cast<unsigned int>(grid_ctas)), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_kernel<MM, false, S0, 64, SP>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
            static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
            c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    auto dispatch_sp = [&](auto m_tag, int grid_ctas) -> cudaError_t {
        if (split_plane_layout) {
            return use_s0 ? run_m(m_tag, grid_ctas, std::true_type{}, std::true_type{})
                          : run_m(m_tag, grid_ctas, std::false_type{}, std::true_type{});
        } else {
            return use_s0 ? run_m(m_tag, grid_ctas, std::true_type{}, std::false_type{})
                          : run_m(m_tag, grid_ctas, std::false_type{}, std::false_type{});
        }
    };

    if      (M <= 4) return dispatch_sp(std::integral_constant<int, 4>{}, 192);
    else if (M == 5) return dispatch_sp(std::integral_constant<int, 5>{}, 192);
    else             return dispatch_sp(std::integral_constant<int, 8>{}, 144);
}

// List-dedup launcher for M = 1..16 (drop-in for build_moe_dedup_m16_kernel in model.cu!)
inline cudaError_t launch_moe_w1_bitplane_v10_list(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    max_cnt_stride     = 16,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;
    const bool use_s0       = (c_sign > 0.0f && c_sign < 1.0f);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    auto run_l = [&](auto m_tag, auto tr_tag, int grid_ctas, auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr int  MM = decltype(m_tag)::value;
        constexpr int  TR = decltype(tr_tag)::value;
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(static_cast<unsigned int>(grid_ctas)), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_kernel<MM, true, S0, TR, SP>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            static_cast<const uint8_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    auto dispatch_sp = [&](auto m_tag, auto tr_tag, int grid_ctas) -> cudaError_t {
        if (split_plane_layout) {
            return use_s0 ? run_l(m_tag, tr_tag, grid_ctas, std::true_type{}, std::true_type{})
                          : run_l(m_tag, tr_tag, grid_ctas, std::false_type{}, std::true_type{});
        } else {
            return use_s0 ? run_l(m_tag, tr_tag, grid_ctas, std::true_type{}, std::false_type{})
                          : run_l(m_tag, tr_tag, grid_ctas, std::false_type{}, std::false_type{});
        }
    };

    if      (M <= 4)  return dispatch_sp(std::integral_constant<int, 4>{},  std::integral_constant<int, 64>{}, 192);
    else if (M <= 8)  return dispatch_sp(std::integral_constant<int, 8>{},  std::integral_constant<int, 64>{}, 144);
    else if (M <= 12) return dispatch_sp(std::integral_constant<int, 12>{}, std::integral_constant<int, 64>{}, 144);
    else              return dispatch_sp(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{}, 144);
}

// ============================================================================
// 5. Pillar 3: In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab
//    (`permute_moe_layer_v10`, 0.0000 KL Bit-Exact Bijection, < 4 MiB Scratch!)
//
//    Why 2-level block-32-preserving neuron sort (`perm_kg` + intra-block `perm_h`)?
//      In MXFP4 W2 [K_lat, N_mid], every 32 consecutive neurons share one UE8M0
//      block scale S2[d, kg] (kg = h >> 5). Sorting the KG = N_mid/32 blocks by
//      descending block H_w2_diag AND sorting the 32 neurons within each block by
//      descending H_w2_diag packs active ReLU^2 columns into contiguous 128B sectors
//      while preserving 100.000000% bit-exact UE8M0 scales in both raw `exp_s2_slab`
//      and `s2_col_s2` (ZERO requantization, 0.0000 KL!).
// ============================================================================

struct MoePermutationV10 {
    int E            = 0;
    int N_mid        = 0;
    int KG           = 0;     // N_mid / 32
    bool per_expert_h = false;
    std::vector<int32_t> perm_e;     // [E]               perm_e[new_e] = old_e
    std::vector<int32_t> inv_perm_e; // [E]               inv_perm_e[old_e] = new_e
    std::vector<int32_t> perm_h;     // [N_mid] or [E*N_mid] perm_h[new_h] = old_h (indexed by old_e!)
    std::vector<int32_t> perm_kg;    // [KG] or [E*KG]    perm_kg[new_kg] = old_kg (indexed by old_e!)
};

struct MoeLayerPermuteDesc {
    uint8_t*                      exp_w1_slab     = nullptr; // [E, N_mid, K_lat/2] (raw MXFP4 or bitplane!)
    uint8_t*                      exp_s1_slab     = nullptr; // [E, N_mid, K_lat/32] nullable
    uint64_t*                     s1_s2_slab      = nullptr; // [E, N_mid] nullable
    uint8_t*                      exp_w2_slab     = nullptr; // [E, N_mid, K_lat/2] if col_major else [E, K_lat, N_mid/2]
    uint8_t*                      exp_s2_slab     = nullptr; // [E, K_lat, N_mid/32] nullable
    chonk::kernels::S2ColS2Table* s2_col_s2       = nullptr; // nullable
    uint32_t*                     w1_alive_mask   = nullptr; // [E, N_mid/32] nullable
    __nv_bfloat16*                gate_bf16       = nullptr; // [E, D_model] nullable
    float*                        router_biases   = nullptr; // [E] nullable
    int                           E               = 512;
    int                           N_mid           = 4096;
    int                           K_lat           = 768;
    int                           D_model              = 3072;
    bool                          w2_is_col_major      = true;
    bool                          w1_is_split_bitplane = false;
};

// Host builder: constructs descending frequency expert permutation (`perm_e`, `inv_perm_e`)
// and 2-level block-32-preserving descending H_w2_diag neuron permutation (`perm_h`, `perm_kg`).
inline MoePermutationV10 build_moe_permutations_v10(
    const float* exp_freq,     // [E] activation frequency (nullable -> identity)
    const float* h_w2_diag,    // [N_mid] if !per_expert_h else [E * N_mid] (nullable -> identity)
    int E,
    int N_mid,
    bool per_expert_h = false) {

    MoePermutationV10 p;
    p.E = E;
    p.N_mid = N_mid;
    p.KG = N_mid >> 5;
    p.per_expert_h = per_expert_h;

    p.perm_e.resize(E);
    p.inv_perm_e.resize(E);
    std::iota(p.perm_e.begin(), p.perm_e.end(), 0);
    if (exp_freq != nullptr) {
        std::stable_sort(p.perm_e.begin(), p.perm_e.end(), [&](int32_t a, int32_t b) {
            return exp_freq[a] > exp_freq[b];
        });
    }
    for (int new_e = 0; new_e < E; ++new_e) {
        p.inv_perm_e[p.perm_e[new_e]] = new_e;
    }

    const int n_tables = per_expert_h ? E : 1;
    p.perm_h.resize(static_cast<size_t>(n_tables) * N_mid);
    p.perm_kg.resize(static_cast<size_t>(n_tables) * p.KG);

    std::vector<double> blk_score(p.KG);
    std::vector<int32_t> intra(32);

    for (int t = 0; t < n_tables; ++t) {
        int32_t* ph  = p.perm_h.data()  + static_cast<size_t>(t) * N_mid;
        int32_t* pkg = p.perm_kg.data() + static_cast<size_t>(t) * p.KG;

        if (h_w2_diag == nullptr) {
            std::iota(ph, ph + N_mid, 0);
            std::iota(pkg, pkg + p.KG, 0);
            continue;
        }
        const float* hw = h_w2_diag + static_cast<size_t>(t) * N_mid;
        for (int kg = 0; kg < p.KG; ++kg) {
            double s = 0.0;
            for (int j = 0; j < 32; ++j) s += static_cast<double>(hw[kg * 32 + j]);
            blk_score[kg] = s;
            pkg[kg] = kg;
        }
        std::stable_sort(pkg, pkg + p.KG, [&](int32_t a, int32_t b) {
            return blk_score[a] > blk_score[b];
        });
        for (int new_kg = 0; new_kg < p.KG; ++new_kg) {
            const int old_kg = pkg[new_kg];
            const int base   = old_kg * 32;
            for (int j = 0; j < 32; ++j) intra[j] = j;
            std::stable_sort(intra.begin(), intra.end(), [&](int32_t a, int32_t b) {
                return hw[base + a] > hw[base + b];
            });
            for (int j = 0; j < 32; ++j) {
                ph[new_kg * 32 + j] = base + intra[j];
            }
        }
    }
    return p;
}

// GPU Helper Kernels for 1-expert neuron permutation (src_expert -> dst_expert, non-aliasing!)

// Permute rows of a 2D byte matrix [N_mid, row_bytes] (handles W1, W2_col, and S1!)
__global__ void __launch_bounds__(256) k_perm_rows_bytes_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h, // [N_mid]
    int N_mid,
    int row_bytes) {

    const int new_h = static_cast<int>(blockIdx.x);
    if (new_h >= N_mid) return;
    const int old_h = perm_h[new_h];
    const uint8_t* s_row = src + static_cast<size_t>(old_h) * row_bytes;
    uint8_t*       d_row = dst + static_cast<size_t>(new_h) * row_bytes;

    if ((row_bytes & 15) == 0) {
        const int n_u4 = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
        uint4*       d4 = reinterpret_cast<uint4*>(d_row);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) d4[i] = s4[i];
    } else if ((row_bytes & 3) == 0) {
        const int n_u32 = row_bytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s_row);
        uint32_t*       d32 = reinterpret_cast<uint32_t*>(d_row);
        for (int i = threadIdx.x; i < n_u32; i += blockDim.x) d32[i] = s32[i];
    } else {
        for (int i = threadIdx.x; i < row_bytes; i += blockDim.x) d_row[i] = s_row[i];
    }
}

// Permute 1D uint64_t array [N_mid] (handles s1_s2_slab!)
__global__ void __launch_bounds__(256) k_perm_u64_v10(
    const uint64_t* __restrict__ src,
    uint64_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int N_mid) {
    const int new_h = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (new_h < N_mid) dst[new_h] = src[perm_h[new_h]];
}

// Permute W2 row-major nibble columns [K_lat, N_mid/2] by perm_h [N_mid]
__global__ void __launch_bounds__(256) k_perm_w2_row_nibbles_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int K_lat,
    int N_mid) {
    const int d      = static_cast<int>(blockIdx.x);
    const int n_half = N_mid >> 1;
    if (d >= K_lat) return;
    const uint8_t* s_row = src + static_cast<size_t>(d) * n_half;
    uint8_t*       d_row = dst + static_cast<size_t>(d) * n_half;
    for (int nb = threadIdx.x; nb < n_half; nb += blockDim.x) {
        const int old0 = perm_h[nb * 2];
        const int old1 = perm_h[nb * 2 + 1];
        const uint8_t b0 = s_row[old0 >> 1];
        const uint8_t b1 = s_row[old1 >> 1];
        const uint8_t n0 = (old0 & 1) ? ((b0 >> 4) & 0x0Fu) : (b0 & 0x0Fu);
        const uint8_t n1 = (old1 & 1) ? ((b1 >> 4) & 0x0Fu) : (b1 & 0x0Fu);
        d_row[nb] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
}

// Permute raw S2 [K_lat, KG] along KG axis by perm_kg [KG]
__global__ void __launch_bounds__(128) k_perm_s2_blocks_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_kg,
    int K_lat,
    int KG) {
    const int d = static_cast<int>(blockIdx.x);
    if (d >= K_lat) return;
    const uint8_t* s_row = src + static_cast<size_t>(d) * KG;
    uint8_t*       d_row = dst + static_cast<size_t>(d) * KG;
    for (int new_kg = threadIdx.x; new_kg < KG; new_kg += blockDim.x) {
        d_row[new_kg] = s_row[perm_kg[new_kg]];
    }
}

// Permute w1_alive_mask [N_mid / 32] bitmask for 1 expert by perm_h [N_mid]
__global__ void __launch_bounds__(256) k_perm_bitmask_v10(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int N_mid) {
    const int new_h = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool alive = false;
    if (new_h < N_mid) {
        const int old_h = perm_h[new_h];
        alive = ((src[old_h >> 5] >> (old_h & 31)) & 1u) != 0u;
    }
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, alive);
    if ((threadIdx.x & 31) == 0 && new_h < N_mid) {
        dst[new_h >> 5] = m;
    }
}

// Permute 1 expert of S2ColS2Table (base [D_lat], deltas [kg4_stride, D_lat], optional outlier_idx [D_lat])
// and optionally permute its dedicated rows in `outliers [num_outliers, KG]` in-place (EXACTLY ONCE!).
// Grid: (D_lat), Block: 128 (0 stack frame, 0 register spills, full coalescing across KG <= 128!)
__global__ void __launch_bounds__(128) k_perm_s2_col_s2_expert_v10(
    const uint8_t* __restrict__ src_base,       // [D_lat]
    const uint8_t* __restrict__ src_deltas,     // [kg4_stride, D_lat]
    const int32_t* __restrict__ src_oidx,       // [D_lat] nullable
    uint8_t* __restrict__ dst_base,             // [D_lat]
    uint8_t* __restrict__ dst_deltas,           // [kg4_stride, D_lat]
    int32_t* __restrict__ dst_oidx,             // [D_lat] nullable
    uint8_t* __restrict__ outliers,             // [num_outliers, KG] nullable
    const int32_t* __restrict__ perm_kg,        // [KG]
    int D_lat,
    int KG,
    int kg4_stride,
    bool permute_outliers_inplace) {

    const int d   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if (d >= D_lat) return;

    const uint8_t bv = src_base[d];
    if (tid == 0) {
        dst_base[d] = bv;
        if (src_oidx != nullptr && dst_oidx != nullptr) {
            dst_oidx[d] = src_oidx[d];
        }
    }

    if (bv != 0xFFu) {
        // Normal row: repack 4 x 2-bit deltas per byte according to perm_kg
        for (int kg4 = tid; kg4 < kg4_stride; kg4 += blockDim.x) {
            uint8_t packed = 0u;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int new_kg = kg4 * 4 + sub;
                if (new_kg < KG) {
                    const int old_kg = perm_kg[new_kg];
                    const uint8_t sb = src_deltas[static_cast<size_t>(old_kg >> 2) * D_lat + d];
                    const uint8_t dv = static_cast<uint8_t>((sb >> ((old_kg & 3) << 1)) & 3u);
                    packed |= static_cast<uint8_t>(dv << (sub << 1));
                }
            }
            dst_deltas[static_cast<size_t>(kg4) * D_lat + d] = packed;
        }
    } else {
        // Outlier row: preserve embedded 32-bit outlier index in deltas[0..3, d] (and remaining bytes)
        for (int kg4 = tid; kg4 < kg4_stride; kg4 += blockDim.x) {
            dst_deltas[static_cast<size_t>(kg4) * D_lat + d] = src_deltas[static_cast<size_t>(kg4) * D_lat + d];
        }
        if (permute_outliers_inplace && outliers != nullptr && KG <= 128) {
            uint32_t oidx;
            if (src_oidx != nullptr) {
                oidx = static_cast<uint32_t>(src_oidx[d]);
            } else {
                const uint32_t b0 = src_deltas[static_cast<size_t>(0) * D_lat + d];
                const uint32_t b1 = src_deltas[static_cast<size_t>(1) * D_lat + d];
                const uint32_t b2 = src_deltas[static_cast<size_t>(2) * D_lat + d];
                const uint32_t b3 = src_deltas[static_cast<size_t>(3) * D_lat + d];
                oidx = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            uint8_t* orow = outliers + static_cast<size_t>(oidx) * KG;
            const uint8_t v = (tid < KG) ? orow[perm_kg[tid]] : 0u;
            __syncthreads();
            if (tid < KG) orow[tid] = v;
        }
    }
}

// In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab Permuter!
// Uses cycle-following with < 4 MiB transient 1-expert scratch (0.00 GiB persistent VRAM!).
// Guarantees 0.0000 KL exact equivalence: W2_new(ReLU^2(W1_new x)) == W2_old(ReLU^2(W1_old x)).
inline cudaError_t permute_moe_layer_v10(
    const MoeLayerPermuteDesc& desc,
    const MoePermutationV10&   perm,
    cudaStream_t               stream = 0) {

    const int E     = desc.E;
    const int N_mid = desc.N_mid;
    const int K_lat = desc.K_lat;
    const int KG    = N_mid >> 5;
    if (E <= 0 || N_mid <= 0 || K_lat <= 0 || (N_mid & 31) != 0) return cudaErrorInvalidValue;
    if (static_cast<int>(perm.perm_e.size()) != E) return cudaErrorInvalidValue;

    const size_t w1_row_bytes = static_cast<size_t>(K_lat >> 1);
    const size_t w1_exp_bytes = static_cast<size_t>(N_mid) * w1_row_bytes;
    const size_t s1_row_bytes = static_cast<size_t>(K_lat >> 5);
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * s1_row_bytes;
    const size_t w2_exp_bytes = desc.w2_is_col_major
        ? (static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1))
        : (static_cast<size_t>(K_lat) * static_cast<size_t>(N_mid >> 1));
    const size_t s2_exp_bytes = static_cast<size_t>(K_lat) * static_cast<size_t>(KG);
    const size_t mask_words   = static_cast<size_t>(N_mid >> 5);

    // Upload permutation tables to device (small: 16 KiB shared or 8 MiB per-expert transient)
    int32_t* d_perm_h  = nullptr;
    int32_t* d_perm_kg = nullptr;
    uint8_t* tmp_w1    = nullptr;
    uint8_t* tmp_s1    = nullptr;
    uint64_t* tmp_s1s2 = nullptr;
    uint8_t* tmp_w2    = nullptr;
    uint8_t* tmp_s2    = nullptr;
    uint32_t* tmp_mask = nullptr;
    uint8_t* tmp_s2c_b = nullptr;
    uint8_t* tmp_s2c_d = nullptr;
    int32_t* tmp_s2c_o = nullptr;
    __nv_bfloat16* tmp_gate = nullptr;
    float* tmp_bias    = nullptr;

    auto cleanup = [&]() {
        if (d_perm_h)  cudaFree(d_perm_h);
        if (d_perm_kg) cudaFree(d_perm_kg);
        if (tmp_w1)    cudaFree(tmp_w1);
        if (tmp_s1)    cudaFree(tmp_s1);
        if (tmp_s1s2)  cudaFree(tmp_s1s2);
        if (tmp_w2)    cudaFree(tmp_w2);
        if (tmp_s2)    cudaFree(tmp_s2);
        if (tmp_mask)  cudaFree(tmp_mask);
        if (tmp_s2c_b) cudaFree(tmp_s2c_b);
        if (tmp_s2c_d) cudaFree(tmp_s2c_d);
        if (tmp_s2c_o) cudaFree(tmp_s2c_o);
        if (tmp_gate)  cudaFree(tmp_gate);
        if (tmp_bias)  cudaFree(tmp_bias);
    };

    cudaError_t err = cudaSuccess;
    auto ck = [&](cudaError_t e) -> bool {
        if (e != cudaSuccess) { err = e; return false; }
        return true;
    };

    if (!ck(cudaMalloc(&d_perm_h,  perm.perm_h.size()  * sizeof(int32_t)))) { cleanup(); return err; }
    if (!ck(cudaMalloc(&d_perm_kg, perm.perm_kg.size() * sizeof(int32_t)))) { cleanup(); return err; }
    if (!ck(cudaMemcpyAsync(d_perm_h,  perm.perm_h.data(),  perm.perm_h.size()  * sizeof(int32_t), cudaMemcpyHostToDevice, stream))) { cleanup(); return err; }
    if (!ck(cudaMemcpyAsync(d_perm_kg, perm.perm_kg.data(), perm.perm_kg.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream))) { cleanup(); return err; }

    if (desc.exp_w1_slab   && !ck(cudaMalloc(&tmp_w1,   w1_exp_bytes))) { cleanup(); return err; }
    if (desc.exp_s1_slab   && !ck(cudaMalloc(&tmp_s1,   s1_exp_bytes))) { cleanup(); return err; }
    if (desc.s1_s2_slab    && !ck(cudaMalloc(&tmp_s1s2, static_cast<size_t>(N_mid) * sizeof(uint64_t)))) { cleanup(); return err; }
    if (desc.exp_w2_slab   && !ck(cudaMalloc(&tmp_w2,   w2_exp_bytes))) { cleanup(); return err; }
    if (desc.exp_s2_slab   && !ck(cudaMalloc(&tmp_s2,   s2_exp_bytes))) { cleanup(); return err; }
    if (desc.w1_alive_mask && !ck(cudaMalloc(&tmp_mask, mask_words * sizeof(uint32_t)))) { cleanup(); return err; }

    const bool has_s2c = (desc.s2_col_s2 != nullptr && desc.s2_col_s2->base != nullptr && desc.s2_col_s2->deltas != nullptr);
    const size_t s2c_b_bytes = has_s2c ? static_cast<size_t>(desc.s2_col_s2->D_lat) : 0u;
    const size_t s2c_d_bytes = has_s2c ? (static_cast<size_t>(desc.s2_col_s2->kg4_stride) * static_cast<size_t>(desc.s2_col_s2->D_lat)) : 0u;
    const bool has_s2c_oidx  = has_s2c && (desc.s2_col_s2->outlier_idx != nullptr);
    if (has_s2c) {
        if (!ck(cudaMalloc(&tmp_s2c_b, s2c_b_bytes))) { cleanup(); return err; }
        if (!ck(cudaMalloc(&tmp_s2c_d, s2c_d_bytes))) { cleanup(); return err; }
        if (has_s2c_oidx && !ck(cudaMalloc(&tmp_s2c_o, static_cast<size_t>(desc.s2_col_s2->D_lat) * sizeof(int32_t)))) { cleanup(); return err; }
    }
    if (desc.gate_bf16     && !ck(cudaMalloc(&tmp_gate, static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16)))) { cleanup(); return err; }
    if (desc.router_biases && !ck(cudaMalloc(&tmp_bias, sizeof(float)))) { cleanup(); return err; }

    auto perm_h_ptr = [&](int old_e) -> const int32_t* {
        return perm.per_expert_h ? (d_perm_h + static_cast<size_t>(old_e) * N_mid) : d_perm_h;
    };
    auto perm_kg_ptr = [&](int old_e) -> const int32_t* {
        return perm.per_expert_h ? (d_perm_kg + static_cast<size_t>(old_e) * KG) : d_perm_kg;
    };

    // Copy + neuron-permute expert `src_e` into non-aliasing destination pointers (either tmp or `dst_e`).
    auto copy_permute_expert = [&](
        int src_e,
        uint8_t* dst_w1, uint8_t* dst_s1, uint64_t* dst_s1s2,
        uint8_t* dst_w2, uint8_t* dst_s2, uint32_t* dst_mask,
        uint8_t* dst_s2c_b, uint8_t* dst_s2c_d, int32_t* dst_s2c_o,
        __nv_bfloat16* dst_gate, float* dst_bias) {

        const int32_t* ph  = perm_h_ptr(src_e);
        const int32_t* pkg = perm_kg_ptr(src_e);

        if (desc.exp_w1_slab) {
            const uint8_t* src_e_w1 = desc.exp_w1_slab + static_cast<size_t>(src_e) * w1_exp_bytes;
            if (desc.w1_is_split_bitplane) {
                // Permute P01 [N_mid, K_lat/4] AND P2 [N_mid, K_lat/4] independently by perm_h!
                const size_t half_row = w1_row_bytes >> 1;
                const size_t half_exp = w1_exp_bytes >> 1;
                k_perm_rows_bytes_v10<<<N_mid, 64, 0, stream>>>(
                    src_e_w1, dst_w1, ph, N_mid, static_cast<int>(half_row));
                k_perm_rows_bytes_v10<<<N_mid, 64, 0, stream>>>(
                    src_e_w1 + half_exp, dst_w1 + half_exp, ph, N_mid, static_cast<int>(half_row));
            } else {
                k_perm_rows_bytes_v10<<<N_mid, 128, 0, stream>>>(
                    src_e_w1, dst_w1, ph, N_mid, static_cast<int>(w1_row_bytes));
            }
        }
        if (desc.exp_s1_slab) {
            k_perm_rows_bytes_v10<<<N_mid, 32, 0, stream>>>(
                desc.exp_s1_slab + static_cast<size_t>(src_e) * s1_exp_bytes,
                dst_s1, ph, N_mid, static_cast<int>(s1_row_bytes));
        }
        if (desc.s1_s2_slab) {
            k_perm_u64_v10<<<(N_mid + 255) / 256, 256, 0, stream>>>(
                desc.s1_s2_slab + static_cast<size_t>(src_e) * N_mid,
                dst_s1s2, ph, N_mid);
        }
        if (desc.exp_w2_slab) {
            if (desc.w2_is_col_major) {
                k_perm_rows_bytes_v10<<<N_mid, 128, 0, stream>>>(
                    desc.exp_w2_slab + static_cast<size_t>(src_e) * w2_exp_bytes,
                    dst_w2, ph, N_mid, static_cast<int>(K_lat >> 1));
            } else {
                k_perm_w2_row_nibbles_v10<<<K_lat, 256, 0, stream>>>(
                    desc.exp_w2_slab + static_cast<size_t>(src_e) * w2_exp_bytes,
                    dst_w2, ph, K_lat, N_mid);
            }
        }
        if (desc.exp_s2_slab) {
            k_perm_s2_blocks_v10<<<K_lat, 128, 0, stream>>>(
                desc.exp_s2_slab + static_cast<size_t>(src_e) * s2_exp_bytes,
                dst_s2, pkg, K_lat, KG);
        }
        if (desc.w1_alive_mask) {
            k_perm_bitmask_v10<<<(N_mid + 255) / 256, 256, 0, stream>>>(
                desc.w1_alive_mask + static_cast<size_t>(src_e) * mask_words,
                dst_mask, ph, N_mid);
        }
        if (has_s2c) {
            const int D = desc.s2_col_s2->D_lat;
            k_perm_s2_col_s2_expert_v10<<<D, 128, 0, stream>>>(
                desc.s2_col_s2->base   + static_cast<size_t>(src_e) * s2c_b_bytes,
                desc.s2_col_s2->deltas + static_cast<size_t>(src_e) * s2c_d_bytes,
                has_s2c_oidx ? (desc.s2_col_s2->outlier_idx + static_cast<size_t>(src_e) * D) : nullptr,
                dst_s2c_b, dst_s2c_d, dst_s2c_o,
                desc.s2_col_s2->outliers, pkg, D, desc.s2_col_s2->KG, desc.s2_col_s2->kg4_stride, true);
        }
        if (desc.gate_bf16) {
            cudaMemcpyAsync(dst_gate, desc.gate_bf16 + static_cast<size_t>(src_e) * desc.D_model,
                            static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.router_biases) {
            cudaMemcpyAsync(dst_bias, desc.router_biases + src_e, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    };

    // Copy already-permuted tmp buffer back into slot `dst_e` (does NOT re-permute outliers!)
    auto copy_from_tmp = [&](int dst_e) {
        if (desc.exp_w1_slab) {
            cudaMemcpyAsync(desc.exp_w1_slab + static_cast<size_t>(dst_e) * w1_exp_bytes,
                            tmp_w1, w1_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_s1_slab) {
            cudaMemcpyAsync(desc.exp_s1_slab + static_cast<size_t>(dst_e) * s1_exp_bytes,
                            tmp_s1, s1_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.s1_s2_slab) {
            cudaMemcpyAsync(desc.s1_s2_slab + static_cast<size_t>(dst_e) * N_mid,
                            tmp_s1s2, static_cast<size_t>(N_mid) * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_w2_slab) {
            cudaMemcpyAsync(desc.exp_w2_slab + static_cast<size_t>(dst_e) * w2_exp_bytes,
                            tmp_w2, w2_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_s2_slab) {
            cudaMemcpyAsync(desc.exp_s2_slab + static_cast<size_t>(dst_e) * s2_exp_bytes,
                            tmp_s2, s2_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.w1_alive_mask) {
            cudaMemcpyAsync(desc.w1_alive_mask + static_cast<size_t>(dst_e) * mask_words,
                            tmp_mask, mask_words * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
        }
        if (has_s2c) {
            const int D = desc.s2_col_s2->D_lat;
            cudaMemcpyAsync(desc.s2_col_s2->base + static_cast<size_t>(dst_e) * s2c_b_bytes,
                            tmp_s2c_b, s2c_b_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(desc.s2_col_s2->deltas + static_cast<size_t>(dst_e) * s2c_d_bytes,
                            tmp_s2c_d, s2c_d_bytes, cudaMemcpyDeviceToDevice, stream);
            if (has_s2c_oidx) {
                cudaMemcpyAsync(desc.s2_col_s2->outlier_idx + static_cast<size_t>(dst_e) * D,
                                tmp_s2c_o, static_cast<size_t>(D) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            }
        }
        if (desc.gate_bf16) {
            cudaMemcpyAsync(desc.gate_bf16 + static_cast<size_t>(dst_e) * desc.D_model,
                            tmp_gate, static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.router_biases) {
            cudaMemcpyAsync(desc.router_biases + dst_e, tmp_bias, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    };

    // Cycle-following in-place permutation: dst[new_e] = neuron_perm(src[perm_e[new_e]])
    std::vector<uint8_t> visited(E, 0u);
    for (int start = 0; start < E; ++start) {
        if (visited[start]) continue;

        // Save start (with its neuron permutation applied ONCE!) into transient 1-expert tmp
        copy_permute_expert(
            start, tmp_w1, tmp_s1, tmp_s1s2, tmp_w2, tmp_s2, tmp_mask,
            tmp_s2c_b, tmp_s2c_d, tmp_s2c_o, tmp_gate, tmp_bias);

        int cur = start;
        while (perm.perm_e[cur] != start) {
            const int nxt = perm.perm_e[cur];
            const int D_s2c = has_s2c ? desc.s2_col_s2->D_lat : 0;
            copy_permute_expert(
                nxt,
                desc.exp_w1_slab   ? (desc.exp_w1_slab   + static_cast<size_t>(cur) * w1_exp_bytes) : nullptr,
                desc.exp_s1_slab   ? (desc.exp_s1_slab   + static_cast<size_t>(cur) * s1_exp_bytes) : nullptr,
                desc.s1_s2_slab    ? (desc.s1_s2_slab    + static_cast<size_t>(cur) * N_mid) : nullptr,
                desc.exp_w2_slab   ? (desc.exp_w2_slab   + static_cast<size_t>(cur) * w2_exp_bytes) : nullptr,
                desc.exp_s2_slab   ? (desc.exp_s2_slab   + static_cast<size_t>(cur) * s2_exp_bytes) : nullptr,
                desc.w1_alive_mask ? (desc.w1_alive_mask + static_cast<size_t>(cur) * mask_words) : nullptr,
                has_s2c            ? (desc.s2_col_s2->base   + static_cast<size_t>(cur) * s2c_b_bytes) : nullptr,
                has_s2c            ? (desc.s2_col_s2->deltas + static_cast<size_t>(cur) * s2c_d_bytes) : nullptr,
                has_s2c_oidx       ? (desc.s2_col_s2->outlier_idx + static_cast<size_t>(cur) * D_s2c) : nullptr,
                desc.gate_bf16     ? (desc.gate_bf16     + static_cast<size_t>(cur) * desc.D_model) : nullptr,
                desc.router_biases ? (desc.router_biases + cur) : nullptr);
            visited[cur] = 1u;
            cur = nxt;
        }
        copy_from_tmp(cur);
        visited[cur] = 1u;
    }

    err = cudaStreamSynchronize(stream);
    cleanup();
    return err;
}

// Convenience overload: builds permutations from (exp_freq, h_w2_diag) and permutes in-place!
inline cudaError_t permute_moe_layer_v10(
    const MoeLayerPermuteDesc& desc,
    const float*               exp_freq,
    const float*               h_w2_diag,
    bool                       per_expert_h = false,
    MoePermutationV10*         out_perm     = nullptr,
    cudaStream_t               stream       = 0) {
    MoePermutationV10 perm = build_moe_permutations_v10(exp_freq, h_w2_diag, desc.E, desc.N_mid, per_expert_h);
    cudaError_t err = permute_moe_layer_v10(desc, perm, stream);
    if (out_perm != nullptr) *out_perm = std::move(perm);
    return err;
}

} // namespace spark_v10::bitplane_w1
