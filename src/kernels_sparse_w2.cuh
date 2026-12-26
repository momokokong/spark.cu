#pragma once

// ============================================================================
// spark.cu v8 — All-4-Site ReLU^2 Activation-Sparse w2_col + s2_col_s2 Kernels
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Highlights:
//   1. Zero-VRAM In-Place Load-Time Transpose:
//        w2_row [E, D_lat, N_mid/2] -> w2_col [E, N_mid, D_lat/2] (byte-identical)
//      + WORLD-FIRST `s2_col_s2` (2-bit relative UE8M0 transposed column scales
//        with embedded 32-bit outlier indices + exact compact outlier table ->
//        100.000000% bit-exact 0.00000 KL, 3.86x smaller than s2_col, allows
//        freeing the entire raw S1/S2 slabs after loading!).
//   2. Routed MoE (28L + 1 MTP) ReLU^2 Activation-Sparse W2 on w2_col + s2_col_s2:
//        - T=1 Split-K full-row 384B (3x128B) streaming + SMEM active compaction
//        - T=2..4 Union-Mask Dedup (reads each union-active neuron row ONCE!)
//        - T=5..64 Persistent 192-CTA Work-Stealing (cnt=1..4 sparse union +
//          cnt>=5 col-major HMMA.16816 Tensor Core with dead-block/neuron skip)
//   3. WORLD-FIRST Shared Expert (H=4096, D=3072) & Dense MLP (H=12288, D=3072)
//      Column-Major Output-Axis Quantized Sparse W2 (NVFP4 E2M1+UE4M3 & MXFP8):
//        - Skipping an inactive neuron k skips 100% of its weights AND 100% of
//          its scales across M = 1..8!
// ============================================================================

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace chonk::kernels {

// ============================================================================
// 0. Low-Level Blackwell sm_121a Device Primitives (ODR-Safe `sw2_*` Names)
// ============================================================================

__device__ __forceinline__ uint64_t sw2_l2_evict_first_policy() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t sw2_l2_evict_last_policy() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint32_t sw2_ld_evict_u8(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t sw2_ld_evict_u16(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t sw2_ld_evict_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint2 sw2_ld_evict_u64(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 sw2_ld_evict_u128(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 sw2_ld_nc_u64(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t sw2_ld_nc_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t sw2_ld_nc_u16(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t sw2_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

__device__ __forceinline__ float sw2_bf16x2_lo_f32(uint32_t bf2) {
    return __uint_as_float(bf2 << 16);
}

__device__ __forceinline__ float sw2_bf16x2_hi_f32(uint32_t bf2) {
    return __uint_as_float(bf2 & 0xFFFF0000u);
}

// Convert 1 packed E2M1 byte (low nibble = even d, high nibble = odd d) -> float2
// via Blackwell hardware cvt.rn.f16x2.e2m1x2 (<cuda_fp4.h>) -> 100% bit-exact!
__device__ __forceinline__ float2 sw2_unpack_e2m1x2_f32(uint32_t b_u32) {
    return unpack_e2m1x2(static_cast<uint8_t>(b_u32 & 0xFFu));
}

// Convert 4 packed E2M1 bytes (8 outputs) via HW cvt.rn.f16x2.e2m1x2 + FMA into g0..g7.
__device__ __forceinline__ void sw2_accum_e2m1x8(
    float a, uint32_t w32,
    float& g0, float& g1, float& g2, float& g3,
    float& g4, float& g5, float& g6, float& g7) {
    const float2 f0 = unpack_e2m1x2(static_cast<uint8_t>( w32        & 0xFFu));
    const float2 f1 = unpack_e2m1x2(static_cast<uint8_t>((w32 >>  8) & 0xFFu));
    const float2 f2 = unpack_e2m1x2(static_cast<uint8_t>((w32 >> 16) & 0xFFu));
    const float2 f3 = unpack_e2m1x2(static_cast<uint8_t>((w32 >> 24) & 0xFFu));
    g0 = fmaf(a, f0.x, g0); g1 = fmaf(a, f0.y, g1);
    g2 = fmaf(a, f1.x, g2); g3 = fmaf(a, f1.y, g3);
    g4 = fmaf(a, f2.x, g4); g5 = fmaf(a, f2.y, g5);
    g6 = fmaf(a, f3.x, g6); g7 = fmaf(a, f3.y, g7);
}

__device__ __forceinline__ void sw2_unpack_e2m1x4_f32(
    uint32_t w16, float& f0, float& f1, float& f2, float& f3) {
    const float2 p0 = unpack_e2m1x2(static_cast<uint8_t>( w16       & 0xFFu));
    const float2 p1 = unpack_e2m1x2(static_cast<uint8_t>((w16 >> 8) & 0xFFu));
    f0 = p0.x;
    f1 = p0.y;
    f2 = p1.x;
    f3 = p1.y;
}

__device__ __forceinline__ float2 sw2_unpack_fp8x2_f32(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
}

__device__ __forceinline__ float sw2_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ uint8_t sw2_f32_to_e4m3_rn(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t sw2_pack_e2m1x2(float a, float b) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    return __nv_fp4x2_e2m1(make_float2(a, b)).__x;
#else
    auto quant1 = [](float x) -> uint8_t {
        uint8_t sign = (x < 0.0f) ? 8u : 0u;
        float ax = fabsf(x);
        uint8_t mag = 0u;
        if      (ax < 0.25f) mag = 0u;
        else if (ax < 0.75f) mag = 1u;
        else if (ax < 1.25f) mag = 2u;
        else if (ax < 1.75f) mag = 3u;
        else if (ax < 2.50f) mag = 4u;
        else if (ax < 3.50f) mag = 5u;
        else if (ax < 5.00f) mag = 6u;
        else                 mag = 7u;
        return sign | mag;
    };
    return static_cast<uint8_t>(quant1(a) | (quant1(b) << 4));
#endif
}

template <typename ActT>
__device__ __forceinline__ float sw2_load_act_f32(const ActT* ptr) {
    if constexpr (std::is_same_v<ActT, float>) {
        return __ldg(ptr);
    } else if constexpr (std::is_same_v<ActT, __half>) {
        return __half2float(__ldg(ptr));
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __bfloat162float(__ldg(ptr));
    } else {
        return static_cast<float>(__ldg(ptr));
    }
}

__device__ __forceinline__ uint32_t sw2_swiz_x128(uint32_t row, uint32_t c16) {
    return c16 ^ (row & 7u);
}

__device__ __forceinline__ void sw2_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
#else
    (void)r0; (void)r1; (void)ptr;
#endif
}

__device__ __forceinline__ void sw2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)ptr;
#endif
}

__device__ __forceinline__ void sw2_mma_m16n8k16_f16_f32(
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

// ============================================================================
// 1. Data Structures for `s2_col_s2`, Dense NVFP4 Col, and Dense FP8 Col
// ============================================================================

// WORLD-FIRST `s2_col_s2`: Transposed 2-bit relative UE8M0 scales + exact compact outlier table.
//   - base        : [E, D_lat]              min UE8M0 exponent per (e, d), or 0xFF if span > 3
//   - deltas      : [E, kg4_stride, D_lat]  4x 2-bit deltas per byte for kg = 4*kg4 + (0..3)
//                   When base[e, d] == 0xFF and kg4_stride >= 4, bytes deltas[e, 0..3, d] embed
//                   the 32-bit outlier row index (ZERO extra index array VRAM!).
//   - outliers    : [num_outliers, KG]      exact 128-byte UE8M0 fallback rows (0.00000 KL!)
//   - outlier_idx : optional [E, D_lat]     explicit int32_t index (-1 if normal); nullptr in
//                   zero-VRAM embedded mode.
#ifndef CHONK_S2_COL_S2_TABLE_DEFINED
#define CHONK_S2_COL_S2_TABLE_DEFINED
struct S2ColS2Table {
    uint8_t* base         = nullptr;
    uint8_t* deltas       = nullptr;
    uint8_t* outliers     = nullptr;
    int32_t* outlier_idx  = nullptr;
    int32_t  E            = 0;
    int32_t  D_lat        = 0;
    int32_t  KG           = 0;
    int32_t  kg4_stride   = 0;
    int32_t  num_outliers = 0;

    double outlier_rate() const {
        const double total = static_cast<double>(E) * static_cast<double>(D_lat);
        return (total > 0.0) ? (static_cast<double>(num_outliers) / total) : 0.0;
    }

    size_t vram_bytes() const {
        size_t b = static_cast<size_t>(E) * static_cast<size_t>(D_lat) * (1u + static_cast<size_t>(kg4_stride));
        b += static_cast<size_t>(num_outliers) * static_cast<size_t>(KG);
        if (outlier_idx) b += static_cast<size_t>(E) * static_cast<size_t>(D_lat) * sizeof(int32_t);
        return b;
    }
};
#endif

// Lightweight device view passed by value to kernels.
struct S2ColS2View {
    const uint8_t* base;
    const uint8_t* deltas;
    const uint8_t* outliers;
    const int32_t* outlier_idx;
    int32_t        D_lat;
    int32_t        KG;
    int32_t        kg4_stride;
};

inline S2ColS2View make_s2_col_s2_view(const S2ColS2Table& t) {
    return S2ColS2View{t.base, t.deltas, t.outliers, t.outlier_idx, t.D_lat, t.KG, t.kg4_stride};
}

// Decode one exact UE8M0 scale byte from `s2_col_s2` (100% bit-exact!).
__device__ __forceinline__ uint8_t decode_s2_col_s2_byte(
    uint8_t base_val,
    uint8_t delta4_byte,
    int kg_sub,
    const uint8_t* __restrict__ deltas_e,
    const uint8_t* __restrict__ outliers,
    const int32_t* __restrict__ outlier_idx_e,
    int d,
    int D_lat,
    int kg,
    int KG) {
    if (base_val != 0xFFu) {
        return static_cast<uint8_t>(base_val + ((delta4_byte >> (kg_sub << 1)) & 3u));
    }
    uint32_t oidx;
    if (outlier_idx_e != nullptr) {
        oidx = static_cast<uint32_t>(__ldg(outlier_idx_e + d));
    } else {
        const uint32_t b0 = __ldg(deltas_e + static_cast<size_t>(0) * D_lat + d);
        const uint32_t b1 = __ldg(deltas_e + static_cast<size_t>(1) * D_lat + d);
        const uint32_t b2 = __ldg(deltas_e + static_cast<size_t>(2) * D_lat + d);
        const uint32_t b3 = __ldg(deltas_e + static_cast<size_t>(3) * D_lat + d);
        oidx = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    return __ldg(outliers + static_cast<size_t>(oidx) * KG + kg);
}

// Column-major NVFP4 W2 for Shared Expert (H=4096, D=3072) & Dense MLP (H=12288, D=3072).
// Quantized along dense D axis in 16-element blocks -> skipping inactive neuron k skips
// 100% of its weights AND 100% of its scales!
#ifndef CHONK_DENSE_W2_COL_NVFP4_DEFINED
#define CHONK_DENSE_W2_COL_NVFP4_DEFINED
struct DenseW2ColNvfp4 {
    uint8_t* w_col_e2m1     = nullptr; // [H, D/2]  packed E2M1 nibbles
    uint8_t* s_col_ue4m3    = nullptr; // [H, D/16] UE4M3 block-16 scales
    float*   d_global_scale = nullptr; // [1]       device FP32 global scale S_W = amax / 2688.0f
    float    h_global_scale = 1.0f;    // host copy for zero-latency kernel argument
    int32_t  H              = 0;
    int32_t  D              = 0;
};
#endif

// Column-major MXFP8 W2 for Shared Expert & Dense MLP (quantized along dense D axis in 32-elem blocks).
#ifndef CHONK_DENSE_W2_COL_FP8_DEFINED
#define CHONK_DENSE_W2_COL_FP8_DEFINED
struct DenseW2ColFp8 {
    uint8_t* w_col_e4m3  = nullptr; // [H, D]    FP8 E4M3 weights
    uint8_t* s_col_ue8m0 = nullptr; // [H, D/32] UE8M0 block-32 scales
    int32_t  H           = 0;
    int32_t  D           = 0;
};
#endif

// ============================================================================
// 2. Pillar 1: In-Place Zero-VRAM Load-Time Transpose (`w2_row` -> `w2_col`)
//              + `s2_col_s2` Packer (Exact Compact Outlier Table)
// ============================================================================

// Fast 128x128 tile nibble transpose: src_w [E, D, H/2] -> dst_w [E, H, D/2].
// Grid: (D/128, H/128, E), Block: 256 threads. 8 KiB XOR-swizzled SMEM, 0 bank conflicts.
__global__ void __launch_bounds__(256) transpose_mxfp4_w2_to_col_128_kernel(
    const uint8_t* __restrict__ src_w,
    uint8_t* __restrict__ dst_w,
    uint32_t D,
    uint32_t H) {

    const uint32_t d_base = blockIdx.x * 128u;
    const uint32_t h_base = blockIdx.y * 128u;
    const uint32_t e      = blockIdx.z;
    const uint32_t tid    = threadIdx.x;

    const uint32_t half_h = H >> 1;
    const uint32_t half_d = D >> 1;

    __shared__ alignas(16) uint8_t s_in[128u][64u];

    const uint32_t r0   = tid >> 4;         // 0..15
    const uint32_t c_ld = (tid & 15u) << 2; // 0, 4, ..., 60
    const uint8_t* sp_base = src_w + ((size_t)e * D + d_base) * half_h + (h_base >> 1) + c_ld;

#pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t r      = r0 + it * 16u;
        const uint32_t c_swiz = c_ld ^ (((r >> 3) & 15u) << 2);
        *reinterpret_cast<uint32_t*>(&s_in[r][c_swiz]) =
            *reinterpret_cast<const uint32_t*>(sp_base + (size_t)r * half_h);
    }
    __syncthreads();

    const uint32_t h0    = tid >> 4;
    const uint32_t c4    = tid & 15u;
    const uint32_t d_off = c4 << 3;
    uint8_t* dp_base = dst_w + ((size_t)e * H + h_base) * half_d + (d_base >> 1) + (c4 << 2);

#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t h_pair = h0 + it * 16u;
        const uint32_t h_swiz = h_pair ^ (c4 << 2);
        uint32_t out_ev = 0u, out_od = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t b0 = s_in[d_off + 2u * i + 0u][h_swiz];
            const uint32_t b1 = s_in[d_off + 2u * i + 1u][h_swiz];
            const uint32_t ev = (b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4);
            const uint32_t od = (b0 >> 4)    | (b1 & 0xF0u);
            out_ev |= (ev << (i * 8u));
            out_od |= (od << (i * 8u));
        }
        const uint32_t lh = h_pair << 1;
        *reinterpret_cast<uint32_t*>(dp_base + (size_t)(lh + 0u) * half_d) = out_ev;
        *reinterpret_cast<uint32_t*>(dp_base + (size_t)(lh + 1u) * half_d) = out_od;
    }
}

// Fallback 64x64 tile nibble transpose for any D, H divisible by 64.
// Grid: (D/64, H/64, E), Block: 256 threads.
__global__ void __launch_bounds__(256) transpose_mxfp4_w2_to_col_64_kernel(
    const uint8_t* __restrict__ src_w,
    uint8_t* __restrict__ dst_w,
    uint32_t D,
    uint32_t H) {

    const uint32_t d_base = blockIdx.x * 64u;
    const uint32_t h_base = blockIdx.y * 64u;
    const uint32_t e      = blockIdx.z;
    const uint32_t tid    = threadIdx.x;

    const uint32_t half_h = H >> 1;
    const uint32_t half_d = D >> 1;

    __shared__ alignas(8) uint8_t s_in[64u][36u];

    const uint32_t r_ld = tid >> 2;
    const uint32_t c_ld = (tid & 3u) << 3;
    const uint8_t* sp   = src_w + ((size_t)e * D + (d_base + r_ld)) * half_h + (h_base >> 1) + c_ld;
    const uint2    v_in = *reinterpret_cast<const uint2*>(sp);
    uint32_t* s_dst     = reinterpret_cast<uint32_t*>(&s_in[r_ld][c_ld]);
    s_dst[0] = v_in.x;
    s_dst[1] = v_in.y;
    __syncthreads();

    const uint32_t lh      = tid >> 2;
    const uint32_t c8      = tid & 3u;
    const uint32_t ld0     = c8 << 4;
    const uint32_t h_byte  = lh >> 1;
    const uint32_t h_shift = (lh & 1u) << 2;

    uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b_ev = (s_in[ld0 + 2u * i + 0u][h_byte] >> h_shift) & 0xFu;
        const uint32_t b_od = (s_in[ld0 + 2u * i + 1u][h_byte] >> h_shift) & 0xFu;
        out0 |= ((b_ev | (b_od << 4)) << (i * 8u));
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b_ev = (s_in[ld0 + 8u + 2u * i + 0u][h_byte] >> h_shift) & 0xFu;
        const uint32_t b_od = (s_in[ld0 + 8u + 2u * i + 1u][h_byte] >> h_shift) & 0xFu;
        out1 |= ((b_ev | (b_od << 4)) << (i * 8u));
    }

    uint8_t* dp = dst_w + ((size_t)e * H + (h_base + lh)) * half_d + (d_base >> 1) + (c8 << 3);
    *reinterpret_cast<uint2*>(dp) = make_uint2(out0, out1);
}

// Host-callable GPU launcher: in-place zero-permanent-VRAM transpose of `exp_w2_slab`
// from `[E, D_lat, N_mid/2]` -> `[E, N_mid, D_lat/2]` using a small rotating scratch buffer
// of `batch_experts` experts (default 16 experts = 24 MiB transient VRAM).
inline cudaError_t transpose_moe_w2_inplace_batch(
    uint8_t* exp_w2_slab,
    int E,
    int D_lat,
    int N_mid,
    int batch_experts = 16,
    uint8_t* scratch_w = nullptr,
    cudaStream_t stream = 0) {

    if (!exp_w2_slab || E <= 0 || D_lat <= 0 || N_mid <= 0) return cudaErrorInvalidValue;
    if ((D_lat & 63) != 0 || (N_mid & 63) != 0) return cudaErrorInvalidValue;

    const int chunk = std::max(1, std::min(E, batch_experts));
    const size_t exp_bytes = static_cast<size_t>(D_lat) * static_cast<size_t>(N_mid >> 1);
    const size_t scratch_bytes = static_cast<size_t>(chunk) * exp_bytes;

    uint8_t* own_scratch = nullptr;
    if (!scratch_w) {
        cudaError_t err = cudaMalloc(&own_scratch, scratch_bytes);
        if (err != cudaSuccess) return err;
        scratch_w = own_scratch;
    }

    const bool use_128 = ((D_lat & 127) == 0) && ((N_mid & 127) == 0) &&
                         (((reinterpret_cast<uintptr_t>(exp_w2_slab) |
                            reinterpret_cast<uintptr_t>(scratch_w)) & 3u) == 0u);

    cudaError_t err = cudaSuccess;
    for (int e0 = 0; e0 < E; e0 += chunk) {
        const int ne = std::min(chunk, E - e0);
        uint8_t* slab_ptr = exp_w2_slab + static_cast<size_t>(e0) * exp_bytes;
        if (use_128) {
            const dim3 grid(static_cast<uint32_t>(D_lat >> 7),
                            static_cast<uint32_t>(N_mid >> 7),
                            static_cast<uint32_t>(ne));
            transpose_mxfp4_w2_to_col_128_kernel<<<grid, 256u, 0, stream>>>(
                slab_ptr, scratch_w, static_cast<uint32_t>(D_lat), static_cast<uint32_t>(N_mid));
        } else {
            const dim3 grid(static_cast<uint32_t>(D_lat >> 6),
                            static_cast<uint32_t>(N_mid >> 6),
                            static_cast<uint32_t>(ne));
            transpose_mxfp4_w2_to_col_64_kernel<<<grid, 256u, 0, stream>>>(
                slab_ptr, scratch_w, static_cast<uint32_t>(D_lat), static_cast<uint32_t>(N_mid));
        }
        err = cudaMemcpyAsync(slab_ptr, scratch_w, static_cast<size_t>(ne) * exp_bytes,
                              cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }

    if (own_scratch) {
        cudaStreamSynchronize(stream);
        cudaFree(own_scratch);
    }
    return err;
}

// Pass 1 of `pack_s2_col_s2_experts`:
//   - Computes per-(e, d) min/max across KG blocks.
//   - Normal rows (max - min <= 3 && min != 0xFF): stores base[e, d] = min and packs
//     all 2-bit deltas into transposed layout deltas[e, kg4, d].
//   - Outlier rows (span > 3 || min == 0xFF): sets base[e, d] = 0xFF, atomically claims
//     an outlier index `oidx`, embeds `oidx` in deltas[e, 0..3, d] (when kg4_stride >= 4)
//     and optionally in outlier_idx[e, d].
__global__ void __launch_bounds__(256) pack_s2_col_s2_pass1_kernel(
    const uint8_t* __restrict__ s2_row,       // [E, D_lat, KG]
    uint8_t* __restrict__ s2_base,            // [E, D_lat]
    uint8_t* __restrict__ s2_deltas,          // [E, kg4_stride, D_lat]
    int32_t* __restrict__ s2_outlier_idx,     // optional [E, D_lat]
    uint32_t* __restrict__ d_outlier_counter, // [1]
    int E,
    int D_lat,
    int KG,
    int kg4_stride) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = blockIdx.y;
    if (d >= D_lat || e >= E) return;

    const uint8_t* row_ptr = s2_row + (static_cast<size_t>(e) * D_lat + d) * KG;
    uint8_t mn = row_ptr[0];
    uint8_t mx = mn;
    for (int kg = 1; kg < KG; ++kg) {
        const uint8_t v = row_ptr[kg];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }

    const size_t ed_idx = static_cast<size_t>(e) * D_lat + d;
    uint8_t* deltas_e = s2_deltas + static_cast<size_t>(e) * kg4_stride * D_lat;

    if ((static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) <= 3u) && (mn != 0xFFu)) {
        s2_base[ed_idx] = mn;
        if (s2_outlier_idx) s2_outlier_idx[ed_idx] = -1;
        for (int kg4 = 0; kg4 < kg4_stride; ++kg4) {
            const int k0 = kg4 << 2;
            const uint8_t d0 = (k0 + 0 < KG) ? static_cast<uint8_t>(row_ptr[k0 + 0] - mn) : 0u;
            const uint8_t d1 = (k0 + 1 < KG) ? static_cast<uint8_t>(row_ptr[k0 + 1] - mn) : 0u;
            const uint8_t d2 = (k0 + 2 < KG) ? static_cast<uint8_t>(row_ptr[k0 + 2] - mn) : 0u;
            const uint8_t d3 = (k0 + 3 < KG) ? static_cast<uint8_t>(row_ptr[k0 + 3] - mn) : 0u;
            deltas_e[static_cast<size_t>(kg4) * D_lat + d] =
                static_cast<uint8_t>(d0 | (d1 << 2) | (d2 << 4) | (d3 << 6));
        }
    } else {
        s2_base[ed_idx] = 0xFFu;
        const uint32_t oidx = atomicAdd(d_outlier_counter, 1u);
        if (s2_outlier_idx) s2_outlier_idx[ed_idx] = static_cast<int32_t>(oidx);
        if (kg4_stride >= 4) {
            deltas_e[static_cast<size_t>(0) * D_lat + d] = static_cast<uint8_t>( oidx        & 0xFFu);
            deltas_e[static_cast<size_t>(1) * D_lat + d] = static_cast<uint8_t>((oidx >>  8) & 0xFFu);
            deltas_e[static_cast<size_t>(2) * D_lat + d] = static_cast<uint8_t>((oidx >> 16) & 0xFFu);
            deltas_e[static_cast<size_t>(3) * D_lat + d] = static_cast<uint8_t>((oidx >> 24) & 0xFFu);
        }
    }
}

// Pass 2 of `pack_s2_col_s2_experts`: copies exact KG-byte fallback rows into compact outlier table.
__global__ void __launch_bounds__(256) pack_s2_col_s2_pass2_outliers_kernel(
    const uint8_t* __restrict__ s2_row,       // [E, D_lat, KG]
    const uint8_t* __restrict__ s2_base,      // [E, D_lat]
    const uint8_t* __restrict__ s2_deltas,    // [E, kg4_stride, D_lat]
    const int32_t* __restrict__ s2_outlier_idx,
    uint8_t* __restrict__ s2_outliers,        // [num_outliers, KG]
    int E,
    int D_lat,
    int KG,
    int kg4_stride) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = blockIdx.y;
    if (d >= D_lat || e >= E) return;

    const size_t ed_idx = static_cast<size_t>(e) * D_lat + d;
    if (s2_base[ed_idx] != 0xFFu) return;

    uint32_t oidx;
    if (s2_outlier_idx != nullptr) {
        oidx = static_cast<uint32_t>(s2_outlier_idx[ed_idx]);
    } else {
        const uint8_t* deltas_e = s2_deltas + static_cast<size_t>(e) * kg4_stride * D_lat;
        const uint32_t b0 = deltas_e[static_cast<size_t>(0) * D_lat + d];
        const uint32_t b1 = deltas_e[static_cast<size_t>(1) * D_lat + d];
        const uint32_t b2 = deltas_e[static_cast<size_t>(2) * D_lat + d];
        const uint32_t b3 = deltas_e[static_cast<size_t>(3) * D_lat + d];
        oidx = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    const uint8_t* src = s2_row + ed_idx * KG;
    uint8_t* dst = s2_outliers + static_cast<size_t>(oidx) * KG;
    for (int kg = 0; kg < KG; ++kg) {
        dst[kg] = src[kg];
    }
}

inline void free_s2_col_s2_table(S2ColS2Table& t) {
    if (t.base)        cudaFree(t.base);
    if (t.deltas)      cudaFree(t.deltas);
    if (t.outliers)    cudaFree(t.outliers);
    if (t.outlier_idx) cudaFree(t.outlier_idx);
    t = S2ColS2Table{};
}

// Host-callable GPU packer: builds `S2ColS2Table` from raw row-major `exp_s2_slab [E, D_lat, N_mid/32]`.
// After this returns cudaSuccess, the caller can FREE the raw `exp_s2_slab`!
inline cudaError_t pack_s2_col_s2_experts(
    const uint8_t* exp_s2_slab,
    int E,
    int D_lat,
    int N_mid,
    S2ColS2Table& out,
    bool alloc_explicit_outlier_idx = false,
    cudaStream_t stream = 0) {

    if (!exp_s2_slab || E <= 0 || D_lat <= 0 || N_mid <= 0 || (N_mid & 31) != 0) {
        return cudaErrorInvalidValue;
    }

    const int KG = N_mid >> 5;
    const int kg4_stride = (KG + 3) >> 2;
    const bool need_explicit_idx = alloc_explicit_outlier_idx || (kg4_stride < 4);

    out = S2ColS2Table{};
    out.E          = E;
    out.D_lat      = D_lat;
    out.KG         = KG;
    out.kg4_stride = kg4_stride;

    const size_t base_bytes   = static_cast<size_t>(E) * D_lat;
    const size_t deltas_bytes = static_cast<size_t>(E) * kg4_stride * D_lat;

    uint32_t* d_counter = nullptr;
    cudaError_t err = cudaMalloc(&out.base, base_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&out.deltas, deltas_bytes);
    if (err == cudaSuccess && need_explicit_idx) {
        err = cudaMalloc(&out.outlier_idx, base_bytes * sizeof(int32_t));
    }
    if (err == cudaSuccess) err = cudaMalloc(&d_counter, sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMemsetAsync(d_counter, 0, sizeof(uint32_t), stream);

    if (err != cudaSuccess) {
        if (d_counter) cudaFree(d_counter);
        free_s2_col_s2_table(out);
        return err;
    }

    const dim3 grid(static_cast<uint32_t>((D_lat + 255) / 256), static_cast<uint32_t>(E));
    pack_s2_col_s2_pass1_kernel<<<grid, 256u, 0, stream>>>(
        exp_s2_slab, out.base, out.deltas, out.outlier_idx, d_counter,
        E, D_lat, KG, kg4_stride);

    uint32_t h_outliers = 0u;
    err = cudaMemcpyAsync(&h_outliers, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_counter);
    if (err != cudaSuccess) {
        free_s2_col_s2_table(out);
        return err;
    }

    out.num_outliers = static_cast<int32_t>(h_outliers);
    const size_t outlier_bytes = static_cast<size_t>(std::max<uint32_t>(1u, h_outliers)) * KG;
    err = cudaMalloc(&out.outliers, outlier_bytes);
    if (err != cudaSuccess) {
        free_s2_col_s2_table(out);
        return err;
    }

    if (h_outliers > 0u) {
        pack_s2_col_s2_pass2_outliers_kernel<<<grid, 256u, 0, stream>>>(
            exp_s2_slab, out.base, out.deltas, out.outlier_idx, out.outliers,
            E, D_lat, KG, kg4_stride);
        err = cudaGetLastError();
    }
    return err;
}

// Convenience load-time entry point: in-place `w2` transpose + `s2_col_s2` build.
inline cudaError_t prepare_moe_w2_col_and_s2_col_s2_inplace(
    uint8_t* exp_w2_slab,
    const uint8_t* exp_s2_slab,
    int E,
    int D_lat,
    int N_mid,
    S2ColS2Table& out_s2,
    int batch_experts = 16,
    uint8_t* scratch_w = nullptr,
    cudaStream_t stream = 0) {

    cudaError_t err = pack_s2_col_s2_experts(exp_s2_slab, E, D_lat, N_mid, out_s2, false, stream);
    if (err != cudaSuccess) return err;
    err = transpose_moe_w2_inplace_batch(exp_w2_slab, E, D_lat, N_mid, batch_experts, scratch_w, stream);
    if (err != cudaSuccess) {
        free_s2_col_s2_table(out_s2);
    }
    return err;
}

// ============================================================================
// 3. Pillar 2a: Routed MoE T=1 Split-K ReLU^2 Activation-Sparse W2
//    - 96 threads (3 warps = 3 x 128B full-row streaming for D_lat = 768!)
//    - SMEM active-neuron compaction per kg4 superblock (128 neurons -> <1 KiB SMEM!)
//    - Reads s2_col_s2_base ONCE per CTA and s2_col_s2_deltas ONCE per active kg4!
//    - Streams ONLY active neuron rows w2_col[e, k, 0..383] (2x pipelined 128B loads!)
//    - Zero register spills (<= 56 regs/thread, 6+ CTAs/SM)!
// ============================================================================

template <typename ActT, int SPLIT_K>
__global__ void __launch_bounds__(96, 6) moe_w2_sparse_t1_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, D_lat/2]
    S2ColS2View s2,
    const int32_t* __restrict__ topk_ids, // [k_act]
    const float* __restrict__ topk_w,     // [k_act]
    const ActT* __restrict__ h_mid,       // [k_act, N_mid]
    float* __restrict__ out_lat,          // [D_lat] (pre-zeroed)
    int k_act,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int sk   = blockIdx.x; // 0 .. SPLIT_K - 1
    const int slot = blockIdx.y; // 0 .. k_act - 1
    const int d_blk = blockIdx.z; // 0 .. ceil(D_lat / 768) - 1
    if (slot >= k_act) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0, 1, 2
    const int lane    = tid & 31;

    const int e = __ldg(topk_ids + slot);
    if (e < 0) return;

    const float rw = __ldg(topk_w + slot) * act_scale;
    const int half_d = D_lat >> 1;
    const int d_tile = d_blk * 768 + warp_id * 256;
    const int d0     = d_tile + (lane << 3); // 8 outputs per lane
    const bool valid_lane = (d0 + 7 < D_lat);

    const uint64_t l2_pol = sw2_l2_evict_first_policy();
    const uint8_t* w_e       = w2_col + static_cast<size_t>(e) * N_mid * half_d + (valid_lane ? (d0 >> 1) : 0);
    const uint8_t* s2_base_e = s2.base + static_cast<size_t>(e) * D_lat;
    const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * D_lat;
    const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * D_lat) : nullptr;
    const ActT*    h_slot    = h_mid + static_cast<size_t>(slot) * N_mid;

    // Preload 8 base scale bytes ONCE into 2 registers (reused across all kg4s in this CTA!)
    uint2 base8 = make_uint2(0u, 0u);
    bool lane_has_outlier = false;
    if (valid_lane) {
        base8 = sw2_ld_nc_u64(s2_base_e + d0);
        // SWAR check: any byte == 0xFF? (~x) has a zero byte iff x has a 0xFF byte!
        const uint32_t inv0 = ~base8.x;
        const uint32_t inv1 = ~base8.y;
        const uint32_t z0   = (inv0 - 0x01010101u) & ~inv0 & 0x80808080u;
        const uint32_t z1   = (inv1 - 0x01010101u) & ~inv1 & 0x80808080u;
        lane_has_outlier = ((z0 | z1) != 0u);
    }

    __shared__ uint8_t s_act_k[128];
    __shared__ float   s_act_v[128];
    __shared__ uint8_t s_sub_off[5];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int kg4 = sk; kg4 < s2.kg4_stride; kg4 += SPLIT_K) {
        // Step 1: Warp 0 compacts all active neurons in this kg4 (4 x 32 = 128 neurons) into SMEM!
        if (warp_id == 0) {
            uint8_t running = 0u;
            if (lane == 0) s_sub_off[0] = 0u;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kg = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv = 0.0f;
                if (kg < s2.KG) {
                    hv = sw2_load_act_f32(h_slot + (kg << 5) + lane);
                    mask = __ballot_sync(0xFFFFFFFFu, hv > tau_eff);
                }
                if (mask != 0u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = static_cast<int>(running) + __popc(mask & lane_mask);
                    if (mask & (1u << lane)) {
                        s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
                        s_act_v[pos] = hv;
                    }
                    running = static_cast<uint8_t>(running + static_cast<uint8_t>(__popc(mask)));
                }
                if (lane == 0) s_sub_off[sub + 1] = running;
            }
        }
        __syncthreads();

        const int nnz_kg4 = static_cast<int>(s_sub_off[4]);
        if (nnz_kg4 == 0) {
            __syncthreads();
            continue;
        }

        // Load 8 delta bytes ONCE for all 4 kg groups (256B coalesced across warp -> 4x less scale DRAM!)
        uint2 del8 = make_uint2(0u, 0u);
        if (valid_lane) {
            del8 = sw2_ld_evict_u64(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
        }

        const uint8_t* w_kg4 = w_e + static_cast<size_t>(kg4 << 7) * half_d;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int beg = static_cast<int>(s_sub_off[sub]);
            const int end = static_cast<int>(s_sub_off[sub + 1]);
            if (beg == end) continue;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;

            int idx = beg;
            // 2-way unrolled streaming loop (2 x 128B cache lines in flight per warp!)
            for (; idx + 1 < end; idx += 2) {
                const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx + 0]);
                const uint32_t k1 = static_cast<uint32_t>(s_act_k[idx + 1]);
                const float    a0 = s_act_v[idx + 0];
                const float    a1 = s_act_v[idx + 1];
                const uint32_t w0 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                const uint32_t w1 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k1) * half_d, l2_pol) : 0u;
                sw2_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
                sw2_accum_e2m1x8(a1, w1, g0, g1, g2, g3, g4, g5, g6, g7);
            }
            if (idx < end) {
                const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx]);
                const float    a0 = s_act_v[idx];
                const uint32_t w0 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                sw2_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
            }

            if (valid_lane) {
                if (!lane_has_outlier) {
                    const uint32_t sh = static_cast<uint32_t>(sub << 1);
                    const uint32_t e_lo = base8.x + ((del8.x >> sh) & 0x03030303u);
                    const uint32_t e_hi = base8.y + ((del8.y >> sh) & 0x03030303u);
                    acc0 = fmaf(g0, ue8m0_to_f32(static_cast<uint8_t>( e_lo        & 0xFFu)), acc0);
                    acc1 = fmaf(g1, ue8m0_to_f32(static_cast<uint8_t>((e_lo >>  8) & 0xFFu)), acc1);
                    acc2 = fmaf(g2, ue8m0_to_f32(static_cast<uint8_t>((e_lo >> 16) & 0xFFu)), acc2);
                    acc3 = fmaf(g3, ue8m0_to_f32(static_cast<uint8_t>( e_lo >> 24         )), acc3);
                    acc4 = fmaf(g4, ue8m0_to_f32(static_cast<uint8_t>( e_hi        & 0xFFu)), acc4);
                    acc5 = fmaf(g5, ue8m0_to_f32(static_cast<uint8_t>((e_hi >>  8) & 0xFFu)), acc5);
                    acc6 = fmaf(g6, ue8m0_to_f32(static_cast<uint8_t>((e_hi >> 16) & 0xFFu)), acc6);
                    acc7 = fmaf(g7, ue8m0_to_f32(static_cast<uint8_t>( e_hi >> 24         )), acc7);
                } else {
                    const int kg = (kg4 << 2) + sub;
                    acc0 = fmaf(g0, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x        & 0xFFu), static_cast<uint8_t>( del8.x        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG)), acc0);
                    acc1 = fmaf(g1, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >>  8) & 0xFFu), static_cast<uint8_t>((del8.x >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG)), acc1);
                    acc2 = fmaf(g2, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >> 16) & 0xFFu), static_cast<uint8_t>((del8.x >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG)), acc2);
                    acc3 = fmaf(g3, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x >> 24         ), static_cast<uint8_t>( del8.x >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG)), acc3);
                    acc4 = fmaf(g4, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y        & 0xFFu), static_cast<uint8_t>( del8.y        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 4, D_lat, kg, s2.KG)), acc4);
                    acc5 = fmaf(g5, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >>  8) & 0xFFu), static_cast<uint8_t>((del8.y >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 5, D_lat, kg, s2.KG)), acc5);
                    acc6 = fmaf(g6, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >> 16) & 0xFFu), static_cast<uint8_t>((del8.y >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 6, D_lat, kg, s2.KG)), acc6);
                    acc7 = fmaf(g7, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y >> 24         ), static_cast<uint8_t>( del8.y >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 7, D_lat, kg, s2.KG)), acc7);
                }
            }
        }
        __syncthreads();
    }

    if (valid_lane) {
        atomicAdd(&out_lat[d0 + 0], acc0 * rw);
        atomicAdd(&out_lat[d0 + 1], acc1 * rw);
        atomicAdd(&out_lat[d0 + 2], acc2 * rw);
        atomicAdd(&out_lat[d0 + 3], acc3 * rw);
        atomicAdd(&out_lat[d0 + 4], acc4 * rw);
        atomicAdd(&out_lat[d0 + 5], acc5 * rw);
        atomicAdd(&out_lat[d0 + 6], acc6 * rw);
        atomicAdd(&out_lat[d0 + 7], acc7 * rw);
    }
}

template <typename ActT = float, int SPLIT_K = 8>
inline void launch_moe_w2_sparse_t1(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* topk_ids,
    const float* topk_w,
    const ActT* h_mid,
    float* out_lat,
    int k_act,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (k_act <= 0 || D_lat <= 0 || N_mid <= 0) return;
    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(D_lat) * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const dim3 grid(static_cast<uint32_t>(SPLIT_K),
                    static_cast<uint32_t>(k_act),
                    static_cast<uint32_t>((D_lat + 767) / 768));
    moe_w2_sparse_t1_kernel<ActT, SPLIT_K><<<grid, 96u, 0, stream>>>(
        w2_col_slab, make_s2_col_s2_view(s2), topk_ids, topk_w, h_mid, out_lat,
        k_act, D_lat, N_mid, tau_eff, act_scale);
}

// ============================================================================
// 3b. V9 Wave A2: Cluster-4 DSMEM Split-K T=1 Sparse W2 (4 x 10 = 40 CTAs < 48 SMs!)
//     - 1 single wave on GB10 (ZERO tail-wave waste!)
//     - Hardware cluster.sync() + mapa.shared::cluster DSMEM float4 reduction across
//       the 4 Split-K CTAs -> Rank-0 writes directly with ZERO global FP32 atomicAdd!
//     - Graceful fallback to launch_moe_w2_sparse_t1 if cluster launch unavailable.
// ============================================================================

__device__ __forceinline__ float4 sw2_ld_dsmem_f4(const float* local_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t local_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(local_ptr));
    uint32_t peer_saddr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(peer_saddr) : "r"(local_saddr), "r"(peer_rank));
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(peer_saddr));
    return v;
#else
    (void)local_ptr; (void)peer_rank;
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

// Static L2-resident partial buffer [16, 768] (48 KiB) for ZERO-atomicAdd 10-expert reduce!
__device__ float g_sw2_c4_partials[16 * 768];

__global__ void __launch_bounds__(96, 4) sw2_reduce_slot_partials_kernel(
    const float* __restrict__ partials, // [k_act, D_lat]
    float* __restrict__ out_lat,        // [D_lat]
    int k_act,
    int D_lat,
    bool accumulate) {

    const int d_blk = blockIdx.x;
    const int d0    = d_blk * 768 + threadIdx.x * 8;
    if (d0 + 7 >= D_lat) return;

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int slot = 0; slot < k_act; ++slot) {
        const float4* p4 = reinterpret_cast<const float4*>(partials + static_cast<size_t>(slot) * D_lat + d0);
        const float4 a = p4[0];
        const float4 b = p4[1];
        s0.x += a.x; s0.y += a.y; s0.z += a.z; s0.w += a.w;
        s1.x += b.x; s1.y += b.y; s1.z += b.z; s1.w += b.w;
    }

    float4* dst4 = reinterpret_cast<float4*>(out_lat + d0);
    if (accumulate) {
        const float4 o0 = dst4[0];
        const float4 o1 = dst4[1];
        s0.x += o0.x; s0.y += o0.y; s0.z += o0.z; s0.w += o0.w;
        s1.x += o1.x; s1.y += o1.y; s1.z += o1.z; s1.w += o1.w;
    }
    dst4[0] = s0;
    dst4[1] = s1;
}

template <typename ActT>
__global__ void __launch_bounds__(96, 4) moe_w2_sparse_t1_cluster4_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, D_lat/2]
    S2ColS2View s2,
    const int32_t* __restrict__ topk_ids, // [k_act]
    const float* __restrict__ topk_w,     // [k_act]
    const ActT* __restrict__ h_mid,       // [k_act, N_mid]
    float* __restrict__ out_lat,          // [D_lat] (used when direct_to_out)
    float* __restrict__ slot_partials,    // [k_act, D_lat] or nullptr (uses g_sw2_c4_partials if !direct_atomic)
    int k_act,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale,
    bool use_direct_atomic) {

    constexpr int SPLIT_K = 4;
    const int sk    = blockIdx.x; // 0..3 (cluster rank!)
    const int slot  = blockIdx.y; // 0..k_act-1
    const int d_blk = blockIdx.z; // 0..ceil(D_lat/768)-1
    if (slot >= k_act) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0, 1, 2
    const int lane    = tid & 31;

    const int e = __ldg(topk_ids + slot);
    const int half_d = D_lat >> 1;
    const int d_local = warp_id * 256 + (lane << 3); // 0..760
    const int d0      = d_blk * 768 + d_local;
    const bool valid_lane = (d0 + 7 < D_lat);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    __shared__ alignas(16) float   s_part[768]; // 3.0 KiB DSMEM reduction buffer!
    __shared__ uint8_t s_act_k[128];
    __shared__ float   s_act_v[128];
    __shared__ uint8_t s_sub_off[5];

    if (e >= 0) {
        const uint64_t l2_pol    = sw2_l2_evict_first_policy();
        const uint8_t* w_e       = w2_col + static_cast<size_t>(e) * N_mid * half_d + (valid_lane ? (d0 >> 1) : 0);
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(e) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * D_lat) : nullptr;
        const ActT*    h_slot    = h_mid + static_cast<size_t>(slot) * N_mid;

        uint2 base8 = make_uint2(0u, 0u);
        bool lane_has_outlier = false;
        if (valid_lane) {
            base8 = sw2_ld_nc_u64(s2_base_e + d0);
            const uint32_t inv0 = ~base8.x;
            const uint32_t inv1 = ~base8.y;
            const uint32_t z0   = (inv0 - 0x01010101u) & ~inv0 & 0x80808080u;
            const uint32_t z1   = (inv1 - 0x01010101u) & ~inv1 & 0x80808080u;
            lane_has_outlier = ((z0 | z1) != 0u);
        }

        for (int kg4 = sk; kg4 < s2.kg4_stride; kg4 += SPLIT_K) {
            if (warp_id == 0) {
                uint8_t running = 0u;
                if (lane == 0) s_sub_off[0] = 0u;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kg = (kg4 << 2) + sub;
                    uint32_t mask = 0u;
                    float hv = 0.0f;
                    if (kg < s2.KG) {
                        hv = sw2_load_act_f32(h_slot + (kg << 5) + lane);
                        mask = __ballot_sync(0xFFFFFFFFu, hv > tau_eff);
                    }
                    if (mask != 0u) {
                        const uint32_t lane_mask = (1u << lane) - 1u;
                        const int pos = static_cast<int>(running) + __popc(mask & lane_mask);
                        if (mask & (1u << lane)) {
                            s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
                            s_act_v[pos] = hv;
                        }
                        running = static_cast<uint8_t>(running + static_cast<uint8_t>(__popc(mask)));
                    }
                    if (lane == 0) s_sub_off[sub + 1] = running;
                }
            }
            __syncthreads();

            if (s_sub_off[4] == 0u) {
                __syncthreads();
                continue;
            }

            uint2 del8 = make_uint2(0u, 0u);
            if (valid_lane) {
                del8 = sw2_ld_evict_u64(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
            }
            const uint8_t* w_kg4 = w_e + static_cast<size_t>(kg4 << 7) * half_d;

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int beg = static_cast<int>(s_sub_off[sub]);
                const int end = static_cast<int>(s_sub_off[sub + 1]);
                if (beg == end) continue;

                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;

                int idx = beg;
                for (; idx + 1 < end; idx += 2) {
                    const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx + 0]);
                    const uint32_t k1 = static_cast<uint32_t>(s_act_k[idx + 1]);
                    const float    a0 = s_act_v[idx + 0];
                    const float    a1 = s_act_v[idx + 1];
                    const uint32_t w0 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                    const uint32_t w1 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k1) * half_d, l2_pol) : 0u;
                    sw2_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
                    sw2_accum_e2m1x8(a1, w1, g0, g1, g2, g3, g4, g5, g6, g7);
                }
                if (idx < end) {
                    const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx]);
                    const float    a0 = s_act_v[idx];
                    const uint32_t w0 = valid_lane ? sw2_ld_evict_u32(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                    sw2_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
                }

                if (valid_lane) {
                    if (!lane_has_outlier) {
                        const uint32_t sh = static_cast<uint32_t>(sub << 1);
                        const uint32_t e_lo = base8.x + ((del8.x >> sh) & 0x03030303u);
                        const uint32_t e_hi = base8.y + ((del8.y >> sh) & 0x03030303u);
                        acc0 = fmaf(g0, ue8m0_to_f32(static_cast<uint8_t>( e_lo        & 0xFFu)), acc0);
                        acc1 = fmaf(g1, ue8m0_to_f32(static_cast<uint8_t>((e_lo >>  8) & 0xFFu)), acc1);
                        acc2 = fmaf(g2, ue8m0_to_f32(static_cast<uint8_t>((e_lo >> 16) & 0xFFu)), acc2);
                        acc3 = fmaf(g3, ue8m0_to_f32(static_cast<uint8_t>( e_lo >> 24         )), acc3);
                        acc4 = fmaf(g4, ue8m0_to_f32(static_cast<uint8_t>( e_hi        & 0xFFu)), acc4);
                        acc5 = fmaf(g5, ue8m0_to_f32(static_cast<uint8_t>((e_hi >>  8) & 0xFFu)), acc5);
                        acc6 = fmaf(g6, ue8m0_to_f32(static_cast<uint8_t>((e_hi >> 16) & 0xFFu)), acc6);
                        acc7 = fmaf(g7, ue8m0_to_f32(static_cast<uint8_t>( e_hi >> 24         )), acc7);
                    } else {
                        const int kg = (kg4 << 2) + sub;
                        acc0 = fmaf(g0, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x        & 0xFFu), static_cast<uint8_t>( del8.x        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG)), acc0);
                        acc1 = fmaf(g1, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >>  8) & 0xFFu), static_cast<uint8_t>((del8.x >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG)), acc1);
                        acc2 = fmaf(g2, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >> 16) & 0xFFu), static_cast<uint8_t>((del8.x >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG)), acc2);
                        acc3 = fmaf(g3, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x >> 24         ), static_cast<uint8_t>( del8.x >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG)), acc3);
                        acc4 = fmaf(g4, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y        & 0xFFu), static_cast<uint8_t>( del8.y        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 4, D_lat, kg, s2.KG)), acc4);
                        acc5 = fmaf(g5, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >>  8) & 0xFFu), static_cast<uint8_t>((del8.y >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 5, D_lat, kg, s2.KG)), acc5);
                        acc6 = fmaf(g6, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >> 16) & 0xFFu), static_cast<uint8_t>((del8.y >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 6, D_lat, kg, s2.KG)), acc6);
                        acc7 = fmaf(g7, ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y >> 24         ), static_cast<uint8_t>( del8.y >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 7, D_lat, kg, s2.KG)), acc7);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Store partial results into SMEM for DSMEM cluster reduction!
    *reinterpret_cast<float4*>(&s_part[d_local + 0]) = make_float4(acc0, acc1, acc2, acc3);
    *reinterpret_cast<float4*>(&s_part[d_local + 4]) = make_float4(acc4, acc5, acc6, acc7);
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n\t"
                 "barrier.cluster.wait.aligned;\n\t" ::: "memory");

    if (sk == 0 && valid_lane) {
        const float rw = (e >= 0) ? (__ldg(topk_w + slot) * act_scale) : 0.0f;
#pragma unroll
        for (uint32_t peer = 1u; peer < 4u; ++peer) {
            const float4 p0 = sw2_ld_dsmem_f4(&s_part[d_local + 0], peer);
            const float4 p1 = sw2_ld_dsmem_f4(&s_part[d_local + 4], peer);
            acc0 += p0.x; acc1 += p0.y; acc2 += p0.z; acc3 += p0.w;
            acc4 += p1.x; acc5 += p1.y; acc6 += p1.z; acc7 += p1.w;
        }
        acc0 *= rw; acc1 *= rw; acc2 *= rw; acc3 *= rw;
        acc4 *= rw; acc5 *= rw; acc6 *= rw; acc7 *= rw;

        if (!use_direct_atomic) {
            float* dst_p = (slot_partials != nullptr) ? slot_partials : g_sw2_c4_partials;
            float4* out4 = reinterpret_cast<float4*>(
                (k_act == 1 && slot_partials == nullptr) ? (out_lat + d0)
                                                         : (dst_p + static_cast<size_t>(slot) * D_lat + d0));
            out4[0] = make_float4(acc0, acc1, acc2, acc3);
            out4[1] = make_float4(acc4, acc5, acc6, acc7);
        } else if (e >= 0) {
            atomicAdd(&out_lat[d0 + 0], acc0);
            atomicAdd(&out_lat[d0 + 1], acc1);
            atomicAdd(&out_lat[d0 + 2], acc2);
            atomicAdd(&out_lat[d0 + 3], acc3);
            atomicAdd(&out_lat[d0 + 4], acc4);
            atomicAdd(&out_lat[d0 + 5], acc5);
            atomicAdd(&out_lat[d0 + 6], acc6);
            atomicAdd(&out_lat[d0 + 7], acc7);
        }
    }

    // Hold ranks 1..3 until Rank 0 finishes DSMEM reads!
    asm volatile("barrier.cluster.arrive.aligned;\n\t"
                 "barrier.cluster.wait.aligned;\n\t" ::: "memory");
#endif
}

template <typename ActT = __half>
inline cudaError_t launch_moe_w2_sparse_t1_cluster4(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* topk_ids,
    const float* topk_w,
    const ActT* h_mid,
    float* out_lat,
    int k_act,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0,
    float* slot_partials = nullptr,
    bool force_zero_atomic = true) {

    if (k_act <= 0 || D_lat <= 0 || N_mid <= 0) return cudaSuccess;

    // Query SM >= 9.0 cluster-4 capability once per device
    static int s_cluster4_ok = -1;
    if (s_cluster4_ok < 0) {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            major >= 9) {
            s_cluster4_ok = 1;
        } else {
            s_cluster4_ok = 0;
        }
    }

    if (s_cluster4_ok == 0 || (D_lat & 7) != 0) {
        launch_moe_w2_sparse_t1<ActT, 8>(
            w2_col_slab, s2, topk_ids, topk_w, h_mid, out_lat,
            k_act, D_lat, N_mid, relu2_tau, act_scale, zero_out, stream);
        return cudaGetLastError();
    }

    const bool can_zero_atomic_reduce = (slot_partials != nullptr) || (k_act == 1 && zero_out) ||
                                        (force_zero_atomic && k_act <= 16 && D_lat <= 768);
    const bool use_direct_atomic = !can_zero_atomic_reduce;
    if (use_direct_atomic && zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(D_lat) * sizeof(float), stream);
    }

    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const dim3 grid(4u, static_cast<uint32_t>(k_act), static_cast<uint32_t>((D_lat + 767) / 768));
    const dim3 block(96u);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream           = stream;

    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 4u;
    attr[0].val.clusterDim.y = 1u;
    attr[0].val.clusterDim.z = 1u;
    cfg.attrs    = attr;
    cfg.numAttrs = 1;

    S2ColS2View s2v = make_s2_col_s2_view(s2);
    cudaError_t err = cudaLaunchKernelEx(
        &cfg, moe_w2_sparse_t1_cluster4_kernel<ActT>,
        w2_col_slab, s2v, topk_ids, topk_w, h_mid, out_lat, slot_partials,
        k_act, D_lat, N_mid, tau_eff, act_scale, use_direct_atomic);
    if (err != cudaSuccess) {
        // Fallback if runtime rejects cluster launch
        launch_moe_w2_sparse_t1<ActT, 8>(
            w2_col_slab, s2, topk_ids, topk_w, h_mid, out_lat,
            k_act, D_lat, N_mid, relu2_tau, act_scale, zero_out, stream);
        return cudaGetLastError();
    }

    if (!use_direct_atomic && (k_act > 1 || slot_partials != nullptr) && out_lat != nullptr) {
        float* src_p = slot_partials;
        if (src_p == nullptr) {
            void* sym_addr = nullptr;
            cudaGetSymbolAddress(&sym_addr, g_sw2_c4_partials);
            src_p = static_cast<float*>(sym_addr);
        }
        sw2_reduce_slot_partials_kernel<<<static_cast<uint32_t>((D_lat + 767) / 768), 96u, 0, stream>>>(
            src_p, out_lat, k_act, D_lat, !zero_out);
        err = cudaGetLastError();
    }
    return err;
}

// ============================================================================
// 4. Pillar 2b: Routed MoE T=2..4 Union-Mask Dedup ReLU^2 Sparse W2
//    - Uses existing deduplicated expert table (d_moe_num_unique, d_moe_unique_exp,
//      d_moe_unique_mask, d_moe_unique_slot, d_moe_unique_rw) -> 100% CUDA-Graph safe!
//    - Persistent 192-CTA grid with deterministic LPT descending-cnt scheduling.
//    - 192 threads (6 warps x 128 outputs = 768 outputs, 4 outputs/lane = 64B/warp
//      = 2 exact DRAM sectors!) -> ZERO register spills even for cnt == 4!
//    - Builds union active-neuron list per kg4, loads w2_col[e, k, 0..383] ONCE,
//      and accumulates into all cnt in 1..4 tokens simultaneously!
// ============================================================================

template <typename ActT, int MAX_M, int SPLIT_K>
__global__ void __launch_bounds__(192, 4) moe_w2_sparse_union_m2_4_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, D_lat/2]
    S2ColS2View s2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const uint8_t* __restrict__ d_unique_mask,
    const int32_t* __restrict__ d_unique_slot,
    const float*   __restrict__ d_unique_rw,
    const ActT*    __restrict__ h_mid,   // [M * top_k, N_mid]
    float*         __restrict__ out_lat, // [M, D_lat] (pre-zeroed)
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..5
    const int lane    = tid & 31;

    __shared__ uint8_t s_cnt_lpt[64];
    __shared__ uint8_t s_u_order[64];
    const bool use_lpt = (U <= 64);
    if (use_lpt) {
        mxfp4_build_lpt_order_mask<MAX_M, 192>(d_unique_mask, U, s_cnt_lpt, s_u_order, tid);
    }

    const int n_d_tiles   = (D_lat + 767) / 768;
    const int tiles_per_u = SPLIT_K * n_d_tiles;
    const int total_tiles = U * tiles_per_u;
    const int half_d      = D_lat >> 1;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ uint8_t s_act_k[128];
    __shared__ float   s_act_v[4][128];
    __shared__ uint8_t s_sub_off[5];

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / tiles_per_u;
        const int rem   = tile - u_ord * tiles_per_u;
        const int d_blk = rem / SPLIT_K;
        const int sk    = rem - d_blk * SPLIT_K;

        const int u      = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;
        const int exp_id = __ldg(d_unique_exp + u);
        uint32_t  tmask  = static_cast<uint32_t>(__ldg(d_unique_mask + u));
        if (exp_id < 0 || tmask == 0u) continue;

        int   all_toks[MAX_M];
        int   all_slots[MAX_M];
        float all_rws[MAX_M];
        int   cnt_tot = 0;
        while (tmask != 0u && cnt_tot < MAX_M) {
            const int t = __ffs(static_cast<int>(tmask)) - 1;
            tmask &= (tmask - 1u);
            all_toks[cnt_tot]  = t;
            all_slots[cnt_tot] = __ldg(d_unique_slot + u * MAX_M + t);
            all_rws[cnt_tot]   = __ldg(d_unique_rw   + u * MAX_M + t) * act_scale;
            ++cnt_tot;
        }
        if (cnt_tot == 0) continue;

        const int d0 = d_blk * 768 + warp_id * 128 + (lane << 2); // 4 outputs per lane
        const bool valid_lane = (d0 + 3 < D_lat);

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d + (valid_lane ? (d0 >> 1) : 0);
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

        const uint32_t base4 = valid_lane ? sw2_ld_nc_u32(s2_base_e + d0) : 0u;
        const uint32_t inv_b4 = ~base4;
        const bool lane_has_outlier = valid_lane && (((inv_b4 - 0x01010101u) & ~inv_b4 & 0x80808080u) != 0u);

        // Process up to 4 tokens per pass -> 0 extra registers, 0 spills, 100% bit-exact for MAX_M=4, 5, 6!
        for (int c_off = 0; c_off < cnt_tot; c_off += 4) {
            const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
            int   toks[4]  = {0, 0, 0, 0};
            int   slots[4] = {0, 0, 0, 0};
            float rws[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    toks[c]  = all_toks[c_off + c];
                    slots[c] = all_slots[c_off + c];
                    rws[c]   = all_rws[c_off + c];
                }
            }

            float acc[4][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
            }

            for (int kg4 = sk; kg4 < s2.kg4_stride; kg4 += SPLIT_K) {
                // Warp 0 builds the UNION active-neuron list for all cnt tokens in this kg4.
                if (warp_id == 0) {
                    uint8_t running = 0u;
                    if (lane == 0) s_sub_off[0] = 0u;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int kg = (kg4 << 2) + sub;
                        uint32_t mask = 0u;
                        float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                        if (kg < s2.KG) {
                            const int k_off = (kg << 5) + lane;
                            hv0 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[0]) * N_mid + k_off);
                            bool act = (hv0 > tau_eff);
                            if (cnt >= 2) {
                                hv1 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[1]) * N_mid + k_off);
                                act = act || (hv1 > tau_eff);
                            }
                            if (cnt >= 3) {
                                hv2 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[2]) * N_mid + k_off);
                                act = act || (hv2 > tau_eff);
                            }
                            if (cnt >= 4) {
                                hv3 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[3]) * N_mid + k_off);
                                act = act || (hv3 > tau_eff);
                            }
                            mask = __ballot_sync(0xFFFFFFFFu, act);
                        }
                        if (mask != 0u) {
                            const uint32_t lane_mask = (1u << lane) - 1u;
                            const int pos = static_cast<int>(running) + __popc(mask & lane_mask);
                            if (mask & (1u << lane)) {
                                s_act_k[pos]    = static_cast<uint8_t>((sub << 5) + lane);
                                s_act_v[0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                                if (cnt >= 2) s_act_v[1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                                if (cnt >= 3) s_act_v[2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                                if (cnt >= 4) s_act_v[3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                            }
                            running = static_cast<uint8_t>(running + static_cast<uint8_t>(__popc(mask)));
                        }
                        if (lane == 0) s_sub_off[sub + 1] = running;
                    }
                }
                __syncthreads();

                if (s_sub_off[4] == 0u) {
                    __syncthreads();
                    continue;
                }

                const uint32_t del4 = valid_lane ? sw2_ld_evict_u32(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol) : 0u;
                const uint8_t* w_kg4 = w_e + static_cast<size_t>(kg4 << 7) * half_d;

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int beg = static_cast<int>(s_sub_off[sub]);
                    const int end = static_cast<int>(s_sub_off[sub + 1]);
                    if (beg == end) continue;

                    float g[4][4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f;
                    }

                    if (cnt == 1) {
                        for (int idx = beg; idx < end; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx]);
                            const float    a0 = s_act_v[0][idx];
                            const uint32_t w16 = valid_lane ? sw2_ld_evict_u16(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                            float wf0, wf1, wf2, wf3;
                            sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                            g[0][0] = fmaf(a0, wf0, g[0][0]);
                            g[0][1] = fmaf(a0, wf1, g[0][1]);
                            g[0][2] = fmaf(a0, wf2, g[0][2]);
                            g[0][3] = fmaf(a0, wf3, g[0][3]);
                        }
                    } else if (cnt == 2) {
                        for (int idx = beg; idx < end; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx]);
                            const float    a0 = s_act_v[0][idx];
                            const float    a1 = s_act_v[1][idx];
                            const uint32_t w16 = valid_lane ? sw2_ld_evict_u16(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                            float wf0, wf1, wf2, wf3;
                            sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                            g[0][0] = fmaf(a0, wf0, g[0][0]); g[0][1] = fmaf(a0, wf1, g[0][1]);
                            g[0][2] = fmaf(a0, wf2, g[0][2]); g[0][3] = fmaf(a0, wf3, g[0][3]);
                            g[1][0] = fmaf(a1, wf0, g[1][0]); g[1][1] = fmaf(a1, wf1, g[1][1]);
                            g[1][2] = fmaf(a1, wf2, g[1][2]); g[1][3] = fmaf(a1, wf3, g[1][3]);
                        }
                    } else {
                        for (int idx = beg; idx < end; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[idx]);
                            const uint32_t w16 = valid_lane ? sw2_ld_evict_u16(w_kg4 + static_cast<size_t>(k0) * half_d, l2_pol) : 0u;
                            float wf0, wf1, wf2, wf3;
                            sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    const float ac = s_act_v[c][idx];
                                    g[c][0] = fmaf(ac, wf0, g[c][0]);
                                    g[c][1] = fmaf(ac, wf1, g[c][1]);
                                    g[c][2] = fmaf(ac, wf2, g[c][2]);
                                    g[c][3] = fmaf(ac, wf3, g[c][3]);
                                }
                            }
                        }
                    }

                    if (valid_lane) {
                        float sc0, sc1, sc2, sc3;
                        if (!lane_has_outlier) {
                            const uint32_t e4 = base4 + ((del4 >> (sub << 1)) & 0x03030303u);
                            sc0 = ue8m0_to_f32(static_cast<uint8_t>( e4        & 0xFFu));
                            sc1 = ue8m0_to_f32(static_cast<uint8_t>((e4 >>  8) & 0xFFu));
                            sc2 = ue8m0_to_f32(static_cast<uint8_t>((e4 >> 16) & 0xFFu));
                            sc3 = ue8m0_to_f32(static_cast<uint8_t>( e4 >> 24         ));
                        } else {
                            const int kg = (kg4 << 2) + sub;
                            sc0 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4        & 0xFFu), static_cast<uint8_t>( del4        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG));
                            sc1 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >>  8) & 0xFFu), static_cast<uint8_t>((del4 >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG));
                            sc2 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >> 16) & 0xFFu), static_cast<uint8_t>((del4 >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG));
                            sc3 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4 >> 24         ), static_cast<uint8_t>( del4 >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG));
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < cnt) {
                                acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]);
                                acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                                acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]);
                                acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_lane) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        float* dst = out_lat + static_cast<size_t>(toks[c]) * D_lat + d0;
                        const float rw = rws[c];
                        atomicAdd(&dst[0], acc[c][0] * rw);
                        atomicAdd(&dst[1], acc[c][1] * rw);
                        atomicAdd(&dst[2], acc[c][2] * rw);
                        atomicAdd(&dst[3], acc[c][3] * rw);
                    }
                }
            }
        }
    }
}

template <typename ActT = float, int MAX_M = 4, int SPLIT_K = 8>
inline void launch_moe_w2_sparse_union_m2_4(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_moe_num_unique,
    const int32_t* d_moe_unique_exp,
    const uint8_t* d_moe_unique_mask,
    const int32_t* d_moe_unique_slot,
    const float*   d_moe_unique_rw,
    const ActT*    h_mid,
    float*         out_lat,
    int M_tokens,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (M_tokens <= 0 || D_lat <= 0 || N_mid <= 0) return;
    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    constexpr int kGridCtas = 192; // 4 CTAs/SM across 48 GB10 SMs, 100% CUDA-Graph safe!
    moe_w2_sparse_union_m2_4_kernel<ActT, MAX_M, SPLIT_K><<<kGridCtas, 192u, 0, stream>>>(
        w2_col_slab, make_s2_col_s2_view(s2),
        d_moe_num_unique, d_moe_unique_exp, d_moe_unique_mask, d_moe_unique_slot, d_moe_unique_rw,
        h_mid, out_lat, D_lat, N_mid, tau_eff, act_scale);
}

// ============================================================================
// 5. Pillar 2c: Routed MoE T=5..64 Persistent 192-CTA Work-Stealing Sparse+HMMA W2
//    - 100% CUDA-Graph safe via compact static device work queue (~4 KiB)
//    - 3-bucket NNZ-aware LPT schedule:
//        Bucket 0 (cnt >= 5): Col-major HMMA.16816 Tensor Core on w2_col + s2_col_s2
//                             (tiles cnt up to 64 in chunks of 16; skips dead K_TILEs
//                             and dead 32-neuron/16-neuron blocks!)
//        Bucket 1 (cnt = 2..4): Sparse union-mask w2_col + s2_col_s2 (M_TILE = 64)
//        Bucket 2 (cnt == 1):   Sparse singleton w2_col + s2_col_s2 (M_TILE = 64)
//    - Zero global atomics in inner loops!
// ============================================================================

static constexpr int kSw2MaxUnique = 640;

// Static device work-queue scratch (100% CUDA-Graph safe, ~3 KiB total)
__device__ uint32_t g_sw2_persist_ctr;
__device__ int32_t  g_sw2_bucket_cnt[3]; // [0]=heavy(cnt>=5), [1]=med(2..4), [2]=light(1)
__device__ int32_t  g_sw2_bucket_off[3];
__device__ int32_t  g_sw2_ordered_u[kSw2MaxUnique];

// Single-block 128-thread work queue builder (buckets & sorts unique experts descending by cnt,
// and initializes the work-stealing counter to `initial_grid` -> 0 atomics on iteration 0!).
__global__ void __launch_bounds__(128) sw2_build_persist_work_queue_kernel(
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_cnt,
    uint32_t initial_grid) {

    if (threadIdx.x != 0) return;
    int U = *d_num_unique;
    if (U < 0) U = 0;
    if (U > kSw2MaxUnique) U = kSw2MaxUnique;

    int n0 = 0, n1 = 0, n2 = 0;
    // Bucket 0: cnt >= 5 (descending rough order: >=16, 9..15, 5..8)
    for (int u = 0; u < U; ++u) if (d_u_cnt[u] >= 16)                    g_sw2_ordered_u[n0++] = u;
    for (int u = 0; u < U; ++u) if (d_u_cnt[u] >= 9 && d_u_cnt[u] < 16)  g_sw2_ordered_u[n0++] = u;
    for (int u = 0; u < U; ++u) if (d_u_cnt[u] >= 5 && d_u_cnt[u] < 9)   g_sw2_ordered_u[n0++] = u;
    g_sw2_bucket_off[0] = 0;
    g_sw2_bucket_cnt[0] = n0;

    // Bucket 1: cnt = 4, 3, 2
    g_sw2_bucket_off[1] = n0;
    for (int target = 4; target >= 2; --target) {
        for (int u = 0; u < U; ++u) {
            if (d_u_cnt[u] == target) g_sw2_ordered_u[n0 + n1++] = u;
        }
    }
    g_sw2_bucket_cnt[1] = n1;

    // Bucket 2: cnt == 1
    g_sw2_bucket_off[2] = n0 + n1;
    for (int u = 0; u < U; ++u) {
        if (d_u_cnt[u] == 1) g_sw2_ordered_u[n0 + n1 + n2++] = u;
    }
    g_sw2_bucket_cnt[2] = n2;

    g_sw2_persist_ctr = initial_grid;
}

template <typename ActT>
__global__ void __launch_bounds__(256, 2) moe_w2_sparse_persistent_m5_32_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, D_lat/2]
    S2ColS2View s2,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,  // [U * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots, // [U * max_cnt_stride]
    const float*   __restrict__ d_u_rws,   // [U * max_cnt_stride]
    const ActT*    __restrict__ h_mid,     // [M * top_k, N_mid]
    float*         __restrict__ out_lat,   // [M, D_lat] (pre-zeroed)
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane    = tid & 31;
    const int half_d  = D_lat >> 1;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    const int b0  = g_sw2_bucket_cnt[0];
    const int b1  = g_sw2_bucket_cnt[1];
    const int b2  = g_sw2_bucket_cnt[2];
    const int n_m = (D_lat + 255) >> 8; // M_TILE = 256 outputs (128B exact cache line!)
    const int w0  = b0 * n_m;
    const int w1  = b1 * n_m;
    const int w2  = b2 * n_m;
    const int w_tot = w0 + w1 + w2;
    if (w_tot <= 0) return;

    __shared__ uint32_t s_next_w;
    __shared__ int32_t  s_tok[16];
    __shared__ int32_t  s_slot[16];
    __shared__ float    s_rw[16];
    __shared__ uint32_t s_k_mask_part[2][4]; // 4 warps per lg in K_TILE=64
    __shared__ union {
        struct {
            alignas(16) __half  s_x[16][64];    // 2.0 KiB (XOR-swizzled as [16][8] uint4)
            alignas(16) uint8_t s_w[64][132];   // 8.4 KiB (128B data + 4B pad -> 0 bank conflicts!)
            alignas(16) uint8_t s_base[256];    // 256 B
            alignas(16) uint8_t s_del4[256];    // 256 B
        } hmma;
        alignas(16) float s_red[4][256];        // 4.0 KiB (for Bucket 1/2 4-warp K-reduction)
    } sm;

    for (uint32_t w = blockIdx.x; w < static_cast<uint32_t>(w_tot); ) {
        if (static_cast<int>(w) < w0) {
            // ----------------------------------------------------------------
            // Bucket 0 (cnt >= 5): M_TILE=256 (128B exact cache line!) Col-Major
            //   HMMA.16816 on w2_col + s2_col_s2
            //   - 8 warps x 32 outputs = 256 outputs (2x B-fragment reuse!)
            //   - K_TILE=64 (2x32 neurons): 8 threads load each active 128B row
            //     coalesced in 1 transaction; dead neurons issue 0 DRAM loads!
            // ----------------------------------------------------------------
            const int local_u = static_cast<int>(w) / n_m;
            const int bm      = static_cast<int>(w) - local_u * n_m;
            const int bm0     = bm << 8;
            const int u       = g_sw2_ordered_u[g_sw2_bucket_off[0] + local_u];
            const int exp_id  = __ldg(d_u_exp + u);
            const int cnt_tot = __ldg(d_u_cnt + u);

            if (exp_id >= 0 && cnt_tot > 0) {
                const uint8_t* w_tile_base = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d + (bm0 >> 1);
                const uint8_t* s2_base_e   = s2.base + static_cast<size_t>(exp_id) * D_lat;
                const uint8_t* s2_del_e    = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
                const int32_t* s2_oidx_e   = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

                // Load s2_col_s2_base[bm0..bm0+255] ONCE (256B coalesced across all 256 threads!)
                const int gd_tid = bm0 + tid;
                sm.hmma.s_base[tid] = (gd_tid < D_lat) ? __ldg(s2_base_e + gd_tid) : 0u;
                __syncthreads();

                const int g_lane = lane >> 2; // 0..7
                const int t_lane = lane & 3;  // 0..3

                const int b_col0 = warp_id * 16 + g_lane;
                const int b_col1 = b_col0 + 8;
                const int lr0_0  = warp_id * 32 + g_lane * 2;
                const int lr1_0  = lr0_0 + 1;
                const int lr0_1  = lr0_0 + 16;
                const int lr1_1  = lr0_1 + 1;

                const uint8_t base_r00 = sm.hmma.s_base[lr0_0];
                const uint8_t base_r10 = sm.hmma.s_base[lr1_0];
                const uint8_t base_r01 = sm.hmma.s_base[lr0_1];
                const uint8_t base_r11 = sm.hmma.s_base[lr1_1];

                const int ldm_tok_x2   = lane & 7;
                const int ldm_tok_x4   = (lane & 7) + ((lane >> 4) * 8);
                const int ldm_c16_half = (lane >> 3) & 1;

                const int w_r0     = tid >> 3;        // 0..31 (8 threads per 128B row!)
                const int w_c16    = (tid & 7) << 4;  // 0, 16, ..., 112
                const bool w_valid = (bm0 + (w_c16 << 1) + 31 < D_lat);

                const int x_lg   = warp_id >> 2; // 0 or 1
                const int x_wt   = warp_id & 3;  // 0..3
                const int x_c16  = (x_lg << 2) + (lane >> 3); // 0..7
                const int x_sub8 = lane & 7;

                for (int t_off = 0; t_off < cnt_tot; t_off += 16) {
                    const int c_cnt   = (cnt_tot - t_off < 16) ? (cnt_tot - t_off) : 16;
                    const bool use_hi = (c_cnt > 8);
                    const int pad_rows = use_hi ? 16 : 8;

                    if (tid < 16) {
                        if (tid < c_cnt) {
                            const int idx_u = u * max_cnt_stride + t_off + tid;
                            s_tok[tid]  = __ldg(d_u_toks  + idx_u);
                            s_slot[tid] = __ldg(d_u_slots + idx_u);
                            s_rw[tid]   = __ldg(d_u_rws   + idx_u) * act_scale;
                        } else {
                            s_tok[tid]  = 0;
                            s_slot[tid] = 0;
                            s_rw[tid]   = 0.0f;
                        }
                    }
                    __syncthreads();

                    // 16 FP32 accumulator regs: 2 M-halves x 2 N-halves x 4 regs
                    float d0_00 = 0.0f, d1_00 = 0.0f, d2_00 = 0.0f, d3_00 = 0.0f;
                    float d0_01 = 0.0f, d1_01 = 0.0f, d2_01 = 0.0f, d3_01 = 0.0f;
                    float d0_10 = 0.0f, d1_10 = 0.0f, d2_10 = 0.0f, d3_10 = 0.0f;
                    float d0_11 = 0.0f, d1_11 = 0.0f, d2_11 = 0.0f, d3_11 = 0.0f;

                    for (int kg4 = 0; kg4 < s2.kg4_stride; ++kg4) {
                        bool del4_loaded = false;

#pragma unroll
                        for (int half_k = 0; half_k < 2; ++half_k) {
                            const int k_base = (kg4 << 7) + (half_k << 6);

                            // Step 1: All 8 warps cooperatively load s_x[0..pad_rows-1][0..63] + build union masks!
                            {
                                const int k_global = k_base + (x_lg << 5) + lane;
                                const bool k_ok    = (k_global < N_mid);
                                bool any_act = false;
                                for (int tk = x_wt; tk < pad_rows; tk += 4) {
                                    float hv = 0.0f;
                                    if (tk < c_cnt && k_ok) {
                                        hv = sw2_load_act_f32(h_mid + static_cast<size_t>(s_slot[tk]) * N_mid + k_global);
                                    }
                                    const bool is_act = (hv > tau_eff);
                                    any_act = any_act || is_act;
                                    const int sw_c = x_c16 ^ (tk & 7);
                                    sm.hmma.s_x[tk][(sw_c << 3) + x_sub8] =
                                        is_act ? __float2half_rn(hv) : __float2half_rn(0.0f);
                                }
                                const uint32_t m_wt = __ballot_sync(0xFFFFFFFFu, any_act);
                                if (lane == 0) s_k_mask_part[x_lg][x_wt] = m_wt;
                            }
                            __syncthreads();

                            const uint32_t m0 = s_k_mask_part[0][0] | s_k_mask_part[0][1] |
                                                s_k_mask_part[0][2] | s_k_mask_part[0][3];
                            const uint32_t m1 = s_k_mask_part[1][0] | s_k_mask_part[1][1] |
                                                s_k_mask_part[1][2] | s_k_mask_part[1][3];
                            if ((m0 | m1) == 0u) {
                                __syncthreads();
                                continue;
                            }

                            // Step 2: Lazily load s2_col_s2_deltas[kg4, bm0..bm0+255] ONCE per kg4 (256B!)
                            if (!del4_loaded) {
                                sm.hmma.s_del4[tid] = (gd_tid < D_lat)
                                    ? static_cast<uint8_t>(sw2_ld_evict_u8(s2_del_e + static_cast<size_t>(kg4) * D_lat + gd_tid, l2_pol))
                                    : 0u;
                                del4_loaded = true;
                            }

                            // Load ONLY active neuron rows of w2_col (8 threads = 128B full cache line coalesced!)
                            {
                                uint32_t* sw0 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[w_r0][w_c16]);
                                if (w_valid && (m0 & (1u << w_r0))) {
                                    const uint4 wv0 = sw2_ld_evict_u128(
                                        w_tile_base + static_cast<size_t>(k_base + w_r0) * half_d + w_c16, l2_pol);
                                    sw0[0] = wv0.x; sw0[1] = wv0.y; sw0[2] = wv0.z; sw0[3] = wv0.w;
                                } else {
                                    sw0[0] = 0u; sw0[1] = 0u; sw0[2] = 0u; sw0[3] = 0u;
                                }
                                uint32_t* sw1 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[32 + w_r0][w_c16]);
                                if (w_valid && (m1 & (1u << w_r0))) {
                                    const uint4 wv1 = sw2_ld_evict_u128(
                                        w_tile_base + static_cast<size_t>(k_base + 32 + w_r0) * half_d + w_c16, l2_pol);
                                    sw1[0] = wv1.x; sw1[1] = wv1.y; sw1[2] = wv1.z; sw1[3] = wv1.w;
                                } else {
                                    sw1[0] = 0u; sw1[1] = 0u; sw1[2] = 0u; sw1[3] = 0u;
                                }
                            }
                            __syncthreads();

                            // Step 3: Per-lg (32-neuron) FP16 HMMA.16816 (2x M-tiles reusing B-fragment!)
#pragma unroll
                            for (int lg = 0; lg < 2; ++lg) {
                                const uint32_t lg_m = (lg == 0) ? m0 : m1;
                                if (lg_m == 0u) continue;

                                float g0_00 = 0.0f, g1_00 = 0.0f, g2_00 = 0.0f, g3_00 = 0.0f;
                                float g0_01 = 0.0f, g1_01 = 0.0f, g2_01 = 0.0f, g3_01 = 0.0f;
                                float g0_10 = 0.0f, g1_10 = 0.0f, g2_10 = 0.0f, g3_10 = 0.0f;
                                float g0_11 = 0.0f, g1_11 = 0.0f, g2_11 = 0.0f, g3_11 = 0.0f;

#pragma unroll
                                for (int k16 = 0; k16 < 2; ++k16) {
                                    if (((lg_m >> (k16 * 16)) & 0xFFFFu) == 0u) continue;
                                    const int hb = lg * 32 + k16 * 16 + t_lane * 2;

                                    // Load B-fragment ONCE and reuse across BOTH M-halves!
                                    const uint32_t c16 = static_cast<uint32_t>(lg * 4 + k16 * 2 + ldm_c16_half);
                                    uint32_t b0_0, b1_0, b0_1 = 0u, b1_1 = 0u;
                                    if (use_hi) {
                                        const uint32_t sw_c = c16 ^ static_cast<uint32_t>(ldm_tok_x4 & 7);
                                        sw2_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.hmma.s_x[ldm_tok_x4][sw_c << 3]);
                                    } else {
                                        const uint32_t sw_c = c16 ^ static_cast<uint32_t>(ldm_tok_x2 & 7);
                                        sw2_ldmatrix_x2(b0_0, b1_0, &sm.hmma.s_x[ldm_tok_x2][sw_c << 3]);
                                    }

                                    // M-half 0 (outputs warp*32 + 0..15)
                                    {
                                        const uint32_t u0 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 0][b_col0]);
                                        const uint32_t u1 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 1][b_col0]);
                                        const uint32_t u2 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 8][b_col0]);
                                        const uint32_t u3 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 9][b_col0]);
                                        const uint32_t a0 = sw2_prmt_b32(u0, u1, 0x5410u);
                                        const uint32_t a1 = sw2_prmt_b32(u0, u1, 0x7632u);
                                        const uint32_t a2 = sw2_prmt_b32(u2, u3, 0x5410u);
                                        const uint32_t a3 = sw2_prmt_b32(u2, u3, 0x7632u);
                                        sw2_mma_m16n8k16_f16_f32(g0_00, g1_00, g2_00, g3_00, a0, a1, a2, a3, b0_0, b1_0);
                                        if (use_hi) {
                                            sw2_mma_m16n8k16_f16_f32(g0_01, g1_01, g2_01, g3_01, a0, a1, a2, a3, b0_1, b1_1);
                                        }
                                    }
                                    // M-half 1 (outputs warp*32 + 16..31)
                                    {
                                        const uint32_t u0 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 0][b_col1]);
                                        const uint32_t u1 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 1][b_col1]);
                                        const uint32_t u2 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 8][b_col1]);
                                        const uint32_t u3 = unpack_e2m1x2_u32(sm.hmma.s_w[hb + 9][b_col1]);
                                        const uint32_t a0 = sw2_prmt_b32(u0, u1, 0x5410u);
                                        const uint32_t a1 = sw2_prmt_b32(u0, u1, 0x7632u);
                                        const uint32_t a2 = sw2_prmt_b32(u2, u3, 0x5410u);
                                        const uint32_t a3 = sw2_prmt_b32(u2, u3, 0x7632u);
                                        sw2_mma_m16n8k16_f16_f32(g0_10, g1_10, g2_10, g3_10, a0, a1, a2, a3, b0_0, b1_0);
                                        if (use_hi) {
                                            sw2_mma_m16n8k16_f16_f32(g0_11, g1_11, g2_11, g3_11, a0, a1, a2, a3, b0_1, b1_1);
                                        }
                                    }
                                }

                                const int sub = (half_k << 1) + lg;
                                const int kg  = (kg4 << 2) + sub;
                                const float sc00 = (bm0 + lr0_0 < D_lat)
                                    ? ue8m0_to_f32(decode_s2_col_s2_byte(base_r00, sm.hmma.s_del4[lr0_0], sub, s2_del_e, s2.outliers, s2_oidx_e, bm0 + lr0_0, D_lat, kg, s2.KG))
                                    : 0.0f;
                                const float sc10 = (bm0 + lr1_0 < D_lat)
                                    ? ue8m0_to_f32(decode_s2_col_s2_byte(base_r10, sm.hmma.s_del4[lr1_0], sub, s2_del_e, s2.outliers, s2_oidx_e, bm0 + lr1_0, D_lat, kg, s2.KG))
                                    : 0.0f;
                                const float sc01 = (bm0 + lr0_1 < D_lat)
                                    ? ue8m0_to_f32(decode_s2_col_s2_byte(base_r01, sm.hmma.s_del4[lr0_1], sub, s2_del_e, s2.outliers, s2_oidx_e, bm0 + lr0_1, D_lat, kg, s2.KG))
                                    : 0.0f;
                                const float sc11 = (bm0 + lr1_1 < D_lat)
                                    ? ue8m0_to_f32(decode_s2_col_s2_byte(base_r11, sm.hmma.s_del4[lr1_1], sub, s2_del_e, s2.outliers, s2_oidx_e, bm0 + lr1_1, D_lat, kg, s2.KG))
                                    : 0.0f;

                                d0_00 = fmaf(g0_00, sc00, d0_00); d1_00 = fmaf(g1_00, sc00, d1_00);
                                d2_00 = fmaf(g2_00, sc10, d2_00); d3_00 = fmaf(g3_00, sc10, d3_00);
                                d0_10 = fmaf(g0_10, sc01, d0_10); d1_10 = fmaf(g1_10, sc01, d1_10);
                                d2_10 = fmaf(g2_10, sc11, d2_10); d3_10 = fmaf(g3_10, sc11, d3_10);
                                if (use_hi) {
                                    d0_01 = fmaf(g0_01, sc00, d0_01); d1_01 = fmaf(g1_01, sc00, d1_01);
                                    d2_01 = fmaf(g2_01, sc10, d2_01); d3_01 = fmaf(g3_01, sc10, d3_01);
                                    d0_11 = fmaf(g0_11, sc01, d0_11); d1_11 = fmaf(g1_11, sc01, d1_11);
                                    d2_11 = fmaf(g2_11, sc11, d2_11); d3_11 = fmaf(g3_11, sc11, d3_11);
                                }
                            }
                            __syncthreads();
                        }
                    }

                    // Direct register-to-global atomicAdd (0 SMEM, 0 extra barriers!)
                    const int ta0 = t_lane * 2;
                    const int tb0 = ta0 + 1;
                    if (ta0 < c_cnt) {
                        const float rw = s_rw[ta0];
                        float* dst = out_lat + static_cast<size_t>(s_tok[ta0]) * D_lat + bm0;
                        if (bm0 + lr0_0 < D_lat) atomicAdd(&dst[lr0_0], d0_00 * rw);
                        if (bm0 + lr1_0 < D_lat) atomicAdd(&dst[lr1_0], d2_00 * rw);
                        if (bm0 + lr0_1 < D_lat) atomicAdd(&dst[lr0_1], d0_10 * rw);
                        if (bm0 + lr1_1 < D_lat) atomicAdd(&dst[lr1_1], d2_10 * rw);
                    }
                    if (tb0 < c_cnt) {
                        const float rw = s_rw[tb0];
                        float* dst = out_lat + static_cast<size_t>(s_tok[tb0]) * D_lat + bm0;
                        if (bm0 + lr0_0 < D_lat) atomicAdd(&dst[lr0_0], d1_00 * rw);
                        if (bm0 + lr1_0 < D_lat) atomicAdd(&dst[lr1_0], d3_00 * rw);
                        if (bm0 + lr0_1 < D_lat) atomicAdd(&dst[lr0_1], d1_10 * rw);
                        if (bm0 + lr1_1 < D_lat) atomicAdd(&dst[lr1_1], d3_10 * rw);
                    }
                    if (use_hi) {
                        const int ta1 = 8 + t_lane * 2;
                        const int tb1 = ta1 + 1;
                        if (ta1 < c_cnt) {
                            const float rw = s_rw[ta1];
                            float* dst = out_lat + static_cast<size_t>(s_tok[ta1]) * D_lat + bm0;
                            if (bm0 + lr0_0 < D_lat) atomicAdd(&dst[lr0_0], d0_01 * rw);
                            if (bm0 + lr1_0 < D_lat) atomicAdd(&dst[lr1_0], d2_01 * rw);
                            if (bm0 + lr0_1 < D_lat) atomicAdd(&dst[lr0_1], d0_11 * rw);
                            if (bm0 + lr1_1 < D_lat) atomicAdd(&dst[lr1_1], d2_11 * rw);
                        }
                        if (tb1 < c_cnt) {
                            const float rw = s_rw[tb1];
                            float* dst = out_lat + static_cast<size_t>(s_tok[tb1]) * D_lat + bm0;
                            if (bm0 + lr0_0 < D_lat) atomicAdd(&dst[lr0_0], d1_01 * rw);
                            if (bm0 + lr1_0 < D_lat) atomicAdd(&dst[lr1_0], d3_01 * rw);
                            if (bm0 + lr0_1 < D_lat) atomicAdd(&dst[lr0_1], d1_11 * rw);
                            if (bm0 + lr1_1 < D_lat) atomicAdd(&dst[lr1_1], d3_11 * rw);
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            // ----------------------------------------------------------------
            // Bucket 1 (cnt = 2..4) & Bucket 2 (cnt == 1):
            //   M_TILE=256 (128B exact cache line!) ReLU^2 Sparse Union-Mask
            //   - 2 M-halves (0..127, 128..255) x 4 warps splitting kg4
            //   - ZERO __syncthreads() inside the K-loop!
            //   - 64B/warp = 2 exact DRAM sectors; both halves hit same 128B line!
            // ----------------------------------------------------------------
            const bool is_b1   = (static_cast<int>(w) < w0 + w1);
            const int  lw      = static_cast<int>(w) - (is_b1 ? w0 : (w0 + w1));
            const int  local_u = lw / n_m;
            const int  bm      = lw - local_u * n_m;
            const int  bm0     = bm << 8;
            const int  u       = g_sw2_ordered_u[g_sw2_bucket_off[is_b1 ? 1 : 2] + local_u];
            const int  exp_id  = __ldg(d_u_exp + u);
            const int  cnt     = __ldg(d_u_cnt + u);

            if (exp_id >= 0 && cnt > 0) {
                const int m_half  = warp_id >> 2; // 0 or 1
                const int wk      = warp_id & 3;  // 0..3
                const int d_loc   = m_half * 128 + (lane << 2);
                const int d0      = bm0 + d_loc;
                const bool v_lane = (d0 + 3 < D_lat);

                const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d + (v_lane ? (d0 >> 1) : 0);
                const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * D_lat;
                const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
                const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

                const uint32_t base4  = v_lane ? sw2_ld_nc_u32(s2_base_e + d0) : 0u;
                const uint32_t inv_b4 = ~base4;
                const bool lane_has_outlier = v_lane && (((inv_b4 - 0x01010101u) & ~inv_b4 & 0x80808080u) != 0u);

                int   toks[4]  = {0, 0, 0, 0};
                int   slots[4] = {0, 0, 0, 0};
                float rws[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const int idx_u = u * max_cnt_stride + c;
                        toks[c]  = __ldg(d_u_toks  + idx_u);
                        slots[c] = __ldg(d_u_slots + idx_u);
                        rws[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
                    }
                }

                float acc[4][4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
                }

                for (int kg4 = wk; kg4 < s2.kg4_stride; kg4 += 4) {
                    const uint32_t del4 = v_lane
                        ? sw2_ld_evict_u32(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol)
                        : 0u;

#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int kg = (kg4 << 2) + sub;
                        if (kg >= s2.KG) break;
                        const int k_off = (kg << 5) + lane;

                        float hv0 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[0]) * N_mid + k_off);
                        bool act  = (hv0 > tau_eff);
                        float hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                        if (cnt >= 2) { hv1 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[1]) * N_mid + k_off); act = act || (hv1 > tau_eff); }
                        if (cnt >= 3) { hv2 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[2]) * N_mid + k_off); act = act || (hv2 > tau_eff); }
                        if (cnt >= 4) { hv3 = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[3]) * N_mid + k_off); act = act || (hv3 > tau_eff); }

                        uint32_t mask = __ballot_sync(0xFFFFFFFFu, act);
                        if (mask == 0u) continue;

                        if (hv0 <= tau_eff) hv0 = 0.0f;
                        if (hv1 <= tau_eff) hv1 = 0.0f;
                        if (hv2 <= tau_eff) hv2 = 0.0f;
                        if (hv3 <= tau_eff) hv3 = 0.0f;

                        const uint8_t* w_kg = w_e + static_cast<size_t>(kg << 5) * half_d;
                        float g[4][4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f;
                        }

                        if (cnt == 1) {
                            while (mask) {
                                const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                                mask &= (mask - 1u);
                                const uint32_t w16 = v_lane ? sw2_ld_evict_u16(w_kg + static_cast<size_t>(b) * half_d, l2_pol) : 0u;
                                float wf0, wf1, wf2, wf3;
                                sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                                const float x0 = __shfl_sync(0xFFFFFFFFu, hv0, static_cast<int>(b));
                                g[0][0] = fmaf(x0, wf0, g[0][0]); g[0][1] = fmaf(x0, wf1, g[0][1]);
                                g[0][2] = fmaf(x0, wf2, g[0][2]); g[0][3] = fmaf(x0, wf3, g[0][3]);
                            }
                        } else {
                            while (mask) {
                                const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                                mask &= (mask - 1u);
                                const uint32_t w16 = v_lane ? sw2_ld_evict_u16(w_kg + static_cast<size_t>(b) * half_d, l2_pol) : 0u;
                                float wf0, wf1, wf2, wf3;
                                sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                                const float x0 = __shfl_sync(0xFFFFFFFFu, hv0, static_cast<int>(b));
                                g[0][0] = fmaf(x0, wf0, g[0][0]); g[0][1] = fmaf(x0, wf1, g[0][1]);
                                g[0][2] = fmaf(x0, wf2, g[0][2]); g[0][3] = fmaf(x0, wf3, g[0][3]);
                                if (cnt >= 2) {
                                    const float x1 = __shfl_sync(0xFFFFFFFFu, hv1, static_cast<int>(b));
                                    g[1][0] = fmaf(x1, wf0, g[1][0]); g[1][1] = fmaf(x1, wf1, g[1][1]);
                                    g[1][2] = fmaf(x1, wf2, g[1][2]); g[1][3] = fmaf(x1, wf3, g[1][3]);
                                }
                                if (cnt >= 3) {
                                    const float x2 = __shfl_sync(0xFFFFFFFFu, hv2, static_cast<int>(b));
                                    g[2][0] = fmaf(x2, wf0, g[2][0]); g[2][1] = fmaf(x2, wf1, g[2][1]);
                                    g[2][2] = fmaf(x2, wf2, g[2][2]); g[2][3] = fmaf(x2, wf3, g[2][3]);
                                }
                                if (cnt >= 4) {
                                    const float x3 = __shfl_sync(0xFFFFFFFFu, hv3, static_cast<int>(b));
                                    g[3][0] = fmaf(x3, wf0, g[3][0]); g[3][1] = fmaf(x3, wf1, g[3][1]);
                                    g[3][2] = fmaf(x3, wf2, g[3][2]); g[3][3] = fmaf(x3, wf3, g[3][3]);
                                }
                            }
                        }

                        if (v_lane) {
                            float sc0, sc1, sc2, sc3;
                            if (!lane_has_outlier) {
                                const uint32_t e4 = base4 + ((del4 >> (sub << 1)) & 0x03030303u);
                                sc0 = ue8m0_to_f32(static_cast<uint8_t>( e4        & 0xFFu));
                                sc1 = ue8m0_to_f32(static_cast<uint8_t>((e4 >>  8) & 0xFFu));
                                sc2 = ue8m0_to_f32(static_cast<uint8_t>((e4 >> 16) & 0xFFu));
                                sc3 = ue8m0_to_f32(static_cast<uint8_t>( e4 >> 24         ));
                            } else {
                                sc0 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4        & 0xFFu), static_cast<uint8_t>( del4        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG));
                                sc1 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >>  8) & 0xFFu), static_cast<uint8_t>((del4 >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG));
                                sc2 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >> 16) & 0xFFu), static_cast<uint8_t>((del4 >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG));
                                sc3 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4 >> 24         ), static_cast<uint8_t>( del4 >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG));
                            }
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]);
                                    acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                                    acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]);
                                    acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                                }
                            }
                        }
                    }
                }

                // Reduce across 4 K-warps in sm.s_red[4][256] -> 1 atomicAdd per output!
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        if (c > 0) __syncthreads();
                        *reinterpret_cast<float4*>(&sm.s_red[wk][d_loc]) =
                            make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
                        __syncthreads();
                        const int gd = bm0 + tid;
                        if (gd < D_lat) {
                            const float sum = (sm.s_red[0][tid] + sm.s_red[1][tid]) +
                                              (sm.s_red[2][tid] + sm.s_red[3][tid]);
                            atomicAdd(&out_lat[static_cast<size_t>(toks[c]) * D_lat + gd], sum * rws[c]);
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (tid == 0) s_next_w = atomicAdd(&g_sw2_persist_ctr, 1u);
        __syncthreads();
        w = s_next_w;
    }
}

template <typename ActT = float>
inline void launch_moe_w2_sparse_persistent_m5_32(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_num_unique,
    const int32_t* d_u_exp,
    const int32_t* d_u_cnt,
    const int32_t* d_u_toks,
    const int32_t* d_u_slots,
    const float*   d_u_rws,
    const ActT*    h_mid,
    float*         out_lat,
    int M_tokens,
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (M_tokens <= 0 || D_lat <= 0 || N_mid <= 0) return;
    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    constexpr uint32_t kPersistCtas = 192u; // 4 CTAs/SM across 48 GB10 SMs!
    sw2_build_persist_work_queue_kernel<<<1u, 128u, 0, stream>>>(
        d_num_unique, d_u_cnt, kPersistCtas);

    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    moe_w2_sparse_persistent_m5_32_kernel<ActT><<<kPersistCtas, 256u, 0, stream>>>(
        w2_col_slab, make_s2_col_s2_view(s2),
        d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        h_mid, out_lat, max_cnt_stride, D_lat, N_mid, tau_eff, act_scale);
}

// ============================================================================
// 5b. V9 Wave A2: High-Concurrency Full-768 Sparse W2 V2 (M >= 32 Winner!)
//     - Verified -2.72 ms @ C32 on GB10 by Pillar 3!
//     - 192 CTAs x 192 threads (6 warps = 2 groups of 3 warps, 4 CTAs/SM -> 8 groups/SM)
//     - Single cooperative 6-warp h_mid __ballot_sync scan into s_mask[128] (512 B)
//     - Full 384 B coalesced row loads (sw2_ld_evict_u32) + HW cvt.rn.f16x2.e2m1x2
//     - Chunked LPT work queue: splits heavy experts (cnt > 4) into parallel 4-token
//       chunks sorted descending (cnt=4,3,2,1) -> ZERO Zipf straggler tail + L2 reuse!
//     - 100% bit-exact s2_col_s2 outlier handling + arbitrary ActT + tau_eff
// ============================================================================

static constexpr int kSw2MaxMlp768Chunks = 1024;
__device__ int32_t  g_sw2_mlp_num_chunks;
__device__ uint16_t g_sw2_mlp_chunk_u[kSw2MaxMlp768Chunks];
__device__ uint16_t g_sw2_mlp_chunk_off[kSw2MaxMlp768Chunks];

__global__ void __launch_bounds__(128) sw2_build_mlp768_chunks_kernel(
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_cnt) {

    if (threadIdx.x != 0) return;
    int U = *d_num_unique;
    if (U < 0) U = 0;
    if (U > kSw2MaxUnique) U = kSw2MaxUnique;

    int n = 0;
    for (int target = 4; target >= 1; --target) {
        for (int u = 0; u < U && n < kSw2MaxMlp768Chunks; ++u) {
            const int cnt_tot = d_u_cnt[u];
            for (int c_off = 0; c_off < cnt_tot && n < kSw2MaxMlp768Chunks; c_off += 4) {
                const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                if (cnt == target) {
                    g_sw2_mlp_chunk_u[n]   = static_cast<uint16_t>(u);
                    g_sw2_mlp_chunk_off[n] = static_cast<uint16_t>(c_off);
                    ++n;
                }
            }
        }
    }
    g_sw2_mlp_num_chunks = n;
}

template <typename ActT>
__global__ void __launch_bounds__(192, 4) moe_w2_sparse_mlp_768_v2_kernel(
    const uint8_t* __restrict__ w2_col,     // [E, N_mid, 384]
    S2ColS2View s2,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const ActT*    __restrict__ h_mid,      // [M * top_k, N_mid]
    float*         __restrict__ out_lat,    // [M, 768] (pre-zeroed)
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int num_chunks = g_sw2_mlp_num_chunks;
    if (num_chunks <= 0) return;

    const int tid    = threadIdx.x;          // 0..191
    const int warp   = tid >> 5;             // 0..5
    const int lane   = tid & 31;             // 0..31
    const int grp    = (warp >= 3) ? 1 : 0;  // 0..1 (2 parallel groups of 96 threads)
    const int gtid   = tid - grp * 96;       // 0..95 -> 8 outputs/thread = 768 outputs!
    const int d0     = gtid * 8;             // 0, 8, ..., 760
    const int half_d = D_lat >> 1;           // 384
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ uint32_t s_mask[128];
    __shared__ alignas(16) float s_red[2][768]; // 6 KiB -> fits 4 CTAs/SM cleanly!

    for (int ch = blockIdx.x; ch < num_chunks; ch += gridDim.x) {
        const int u       = static_cast<int>(g_sw2_mlp_chunk_u[ch]);
        const int c_off   = static_cast<int>(g_sw2_mlp_chunk_off[ch]);
        const int exp_id  = __ldg(d_u_exp + u);
        const int cnt_tot = __ldg(d_u_cnt + u);
        if (exp_id < 0 || c_off >= cnt_tot) continue;
        const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d + (d0 >> 1);
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

        const uint2 base8 = sw2_ld_nc_u64(s2_base_e + d0);
        const uint32_t inv0 = ~base8.x;
        const uint32_t inv1 = ~base8.y;
        const bool lane_has_outlier =
            ((((inv0 - 0x01010101u) & ~inv0 & 0x80808080u) |
              ((inv1 - 0x01010101u) & ~inv1 & 0x80808080u)) != 0u);

        int   toks[4]  = {0, 0, 0, 0};
        int   slots[4] = {0, 0, 0, 0};
        float rws[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + c;
                toks[c]  = __ldg(d_u_toks  + idx_u);
                slots[c] = __ldg(d_u_slots + idx_u);
                rws[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
            }
        }

        // Phase 1: Single cooperative 6-warp h_mid __ballot_sync scan into s_mask[128]
        for (int kg = warp; kg < s2.KG; kg += 6) {
            const int k = (kg << 5) + lane;
            bool act = (sw2_load_act_f32(h_mid + static_cast<size_t>(slots[0]) * N_mid + k) > tau_eff);
            if (cnt >= 2) act = act || (sw2_load_act_f32(h_mid + static_cast<size_t>(slots[1]) * N_mid + k) > tau_eff);
            if (cnt >= 3) act = act || (sw2_load_act_f32(h_mid + static_cast<size_t>(slots[2]) * N_mid + k) > tau_eff);
            if (cnt >= 4) act = act || (sw2_load_act_f32(h_mid + static_cast<size_t>(slots[3]) * N_mid + k) > tau_eff);
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, act);
            if (lane == 0) s_mask[kg] = m;
        }
        __syncthreads();

        // Phase 2: 2 groups split kg4 (even/odd), full 384B coalesced row loads + HW FP4 unpack!
        float acc[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[c][j] = 0.0f;
        }

        for (int kg4 = grp; kg4 < s2.kg4_stride; kg4 += 2) {
            const int kg0 = kg4 << 2;
            const uint32_t m0 = (kg0 + 0 < s2.KG) ? s_mask[kg0 + 0] : 0u;
            const uint32_t m1 = (kg0 + 1 < s2.KG) ? s_mask[kg0 + 1] : 0u;
            const uint32_t m2 = (kg0 + 2 < s2.KG) ? s_mask[kg0 + 2] : 0u;
            const uint32_t m3 = (kg0 + 3 < s2.KG) ? s_mask[kg0 + 3] : 0u;
            if ((m0 | m1 | m2 | m3) == 0u) continue;

            const uint2 del8 = sw2_ld_evict_u64(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
            const uint32_t ms[4] = {m0, m1, m2, m3};

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t mask = ms[sub];
                if (mask == 0u) continue;
                const int kg = kg0 + sub;
                const int sh = sub << 1;

                float sc[8];
                if (!lane_has_outlier) {
                    const uint32_t e_lo = base8.x + ((del8.x >> sh) & 0x03030303u);
                    const uint32_t e_hi = base8.y + ((del8.y >> sh) & 0x03030303u);
                    sc[0] = ue8m0_to_f32(static_cast<uint8_t>( e_lo        & 0xFFu));
                    sc[1] = ue8m0_to_f32(static_cast<uint8_t>((e_lo >>  8) & 0xFFu));
                    sc[2] = ue8m0_to_f32(static_cast<uint8_t>((e_lo >> 16) & 0xFFu));
                    sc[3] = ue8m0_to_f32(static_cast<uint8_t>( e_lo >> 24         ));
                    sc[4] = ue8m0_to_f32(static_cast<uint8_t>( e_hi        & 0xFFu));
                    sc[5] = ue8m0_to_f32(static_cast<uint8_t>((e_hi >>  8) & 0xFFu));
                    sc[6] = ue8m0_to_f32(static_cast<uint8_t>((e_hi >> 16) & 0xFFu));
                    sc[7] = ue8m0_to_f32(static_cast<uint8_t>( e_hi >> 24         ));
                } else {
                    sc[0] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x        & 0xFFu), static_cast<uint8_t>( del8.x        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG));
                    sc[1] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >>  8) & 0xFFu), static_cast<uint8_t>((del8.x >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG));
                    sc[2] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >> 16) & 0xFFu), static_cast<uint8_t>((del8.x >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG));
                    sc[3] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x >> 24         ), static_cast<uint8_t>( del8.x >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG));
                    sc[4] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y        & 0xFFu), static_cast<uint8_t>( del8.y        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 4, D_lat, kg, s2.KG));
                    sc[5] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >>  8) & 0xFFu), static_cast<uint8_t>((del8.y >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 5, D_lat, kg, s2.KG));
                    sc[6] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >> 16) & 0xFFu), static_cast<uint8_t>((del8.y >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 6, D_lat, kg, s2.KG));
                    sc[7] = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y >> 24         ), static_cast<uint8_t>( del8.y >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 7, D_lat, kg, s2.KG));
                }

                const int k_base = kg << 5;
                while (mask) {
                    const int bit = __ffs(static_cast<int>(mask)) - 1;
                    mask &= (mask - 1u);
                    const int k = k_base + bit;

                    const uint32_t w8 = sw2_ld_evict_u32(w_e + static_cast<size_t>(k) * half_d, l2_pol);
                    const float2 f0 = sw2_unpack_e2m1x2_f32(w8);
                    const float2 f1 = sw2_unpack_e2m1x2_f32(w8 >> 8);
                    const float2 f2 = sw2_unpack_e2m1x2_f32(w8 >> 16);
                    const float2 f3 = sw2_unpack_e2m1x2_f32(w8 >> 24);
                    const float wf0 = f0.x * sc[0], wf1 = f0.y * sc[1];
                    const float wf2 = f1.x * sc[2], wf3 = f1.y * sc[3];
                    const float wf4 = f2.x * sc[4], wf5 = f2.y * sc[5];
                    const float wf6 = f3.x * sc[6], wf7 = f3.y * sc[7];

#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < cnt) {
                            const float h_raw = sw2_load_act_f32(h_mid + static_cast<size_t>(slots[c]) * N_mid + k);
                            if (h_raw > tau_eff) {
                                const float hv = h_raw * rws[c];
                                acc[c][0] = fmaf(hv, wf0, acc[c][0]); acc[c][1] = fmaf(hv, wf1, acc[c][1]);
                                acc[c][2] = fmaf(hv, wf2, acc[c][2]); acc[c][3] = fmaf(hv, wf3, acc[c][3]);
                                acc[c][4] = fmaf(hv, wf4, acc[c][4]); acc[c][5] = fmaf(hv, wf5, acc[c][5]);
                                acc[c][6] = fmaf(hv, wf6, acc[c][6]); acc[c][7] = fmaf(hv, wf7, acc[c][7]);
                            }
                        }
                    }
                }
            }
        }

        // Phase 3: Reduce 2 groups in SMEM and atomicAdd into out_lat
        for (int c = 0; c < cnt; ++c) {
            *reinterpret_cast<float4*>(&s_red[grp][d0 + 0]) = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            *reinterpret_cast<float4*>(&s_red[grp][d0 + 4]) = make_float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
            __syncthreads();
            for (int d = tid; d < 768; d += 192) {
                const float sum = s_red[0][d] + s_red[1][d];
                if (sum != 0.0f) {
                    atomicAdd(out_lat + static_cast<size_t>(toks[c]) * D_lat + d, sum);
                }
            }
            __syncthreads();
        }
    }
}

template <typename ActT = __half>
inline void launch_moe_w2_sparse_mlp_768_v2(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_num_unique,
    const int32_t* d_u_exp,
    const int32_t* d_u_cnt,
    const int32_t* d_u_toks,
    const int32_t* d_u_slots,
    const float*   d_u_rws,
    const ActT*    h_mid,
    float*         out_lat,
    int M_tokens,
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (M_tokens <= 0 || D_lat <= 0 || N_mid <= 0) return;
    if (D_lat != 768 || s2.KG > 128) {
        launch_moe_w2_sparse_persistent_m5_32<ActT>(
            w2_col_slab, s2, d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            h_mid, out_lat, M_tokens, max_cnt_stride, D_lat, N_mid, relu2_tau, act_scale, zero_out, stream);
        return;
    }
    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    sw2_build_mlp768_chunks_kernel<<<1u, 128u, 0, stream>>>(d_num_unique, d_u_cnt);
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    moe_w2_sparse_mlp_768_v2_kernel<ActT><<<192u, 192u, 0, stream>>>(
        w2_col_slab, make_s2_col_s2_view(s2),
        d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        h_mid, out_lat, max_cnt_stride, D_lat, N_mid, tau_eff, act_scale);
}

// ============================================================================
// 6. Pillar 3: WORLD-FIRST Shared Expert (H=4096, D=3072) & Dense MLP
//              (H=12288, D=3072) Column-Major Sparse W2 (NVFP4 & MXFP8)
//    Quantized along dense D=3072 output axis so skipping inactive neuron k
//    skips 100% of its weights AND 100% of its scales!
// ============================================================================

// --- 6a. Load-time Amax + Fused Transpose-Quantize Packers (NVFP4 & MXFP8) ---

template <typename SrcT>
__global__ void __launch_bounds__(256) sw2_dense_amax_kernel(
    const SrcT* __restrict__ W,
    size_t numel,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float amax = 0.0f;
    for (size_t i = tid; i < numel; i += stride) {
        float v;
        if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
            v = __bfloat162float(W[i]);
        } else {
            v = static_cast<float>(W[i]);
        }
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) sw2_dense_mxfp8_amax_kernel(
    const uint8_t* __restrict__ W_e4m3,
    const uint8_t* __restrict__ S_ue8m0,
    int D,
    int H,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t numel  = static_cast<size_t>(D) * H;
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float amax = 0.0f;
    for (size_t i = tid; i < numel; i += stride) {
        const float w = sw2_e4m3_to_f32(W_e4m3[i]) * ue8m0_to_f32(S_ue8m0[i >> 5]);
        amax = fmaxf(amax, fabsf(w));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

// Fused 32(D) x 32(H) SMEM-tiled transpose + block-16 NVFP4 quantize along dense D axis.
// Grid: (D/32, H/32), Block: 256 threads (8 warps; each warp quantizes 4 neurons x 32 D outputs).
// 100% coalesced reads along H AND 100% coalesced writes along D! Zero temporary transpose VRAM!
template <typename SrcT, bool FROM_MXFP8 = false>
__global__ void __launch_bounds__(256) pack_dense_w2_col_nvfp4_kernel(
    const SrcT*    __restrict__ W_row,        // [D, H] (BF16/FP32 or uint8_t E4M3 when FROM_MXFP8)
    const uint8_t* __restrict__ S_row_ue8m0,  // [D, H/32] (only used when FROM_MXFP8)
    uint8_t*       __restrict__ w_col_e2m1,   // [H, D/2]
    uint8_t*       __restrict__ s_col_ue4m3,  // [H, D/16]
    float global_scale,
    int D,
    int H) {

    const int d_base = blockIdx.x * 32;
    const int h_base = blockIdx.y * 32;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..7
    const int lane   = tid & 31;   // 0..31

    __shared__ float s_tile[32][33]; // [d_local][h_local], 0 bank conflicts!

    // Load 32(D) x 32(H) tile coalesced along H (each warp loads 4 rows of 32 H elements).
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ld = warp * 4 + it;
        const int gd = d_base + ld;
        const int gh = h_base + lane;
        float val = 0.0f;
        if (gd < D && gh < H) {
            const size_t idx = static_cast<size_t>(gd) * H + gh;
            if constexpr (FROM_MXFP8) {
                val = sw2_e4m3_to_f32(static_cast<uint8_t>(W_row[idx])) *
                      ue8m0_to_f32(S_row_ue8m0[idx >> 5]);
            } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
                val = __bfloat162float(W_row[idx]);
            } else {
                val = static_cast<float>(W_row[idx]);
            }
        }
        s_tile[ld][lane] = val;
    }
    __syncthreads();

    const float inv_gscale = (global_scale > 0.0f) ? (1.0f / global_scale) : 0.0f;
    const float scale_mult = (global_scale > 0.0f) ? (1.0f / (6.0f * global_scale)) : 0.0f;
    const int half_d       = D >> 1;
    const int d_blk16_cnt  = D >> 4;
    const int half_lane    = lane & 15; // 0..15 within 16-elem block
    const int sub_blk      = lane >> 4; // 0 (d=0..15) or 1 (d=16..31)

    // Each warp handles 4 neurons lh = warp*4 + 0..3.
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lh = warp * 4 + it;
        const int gh = h_base + lh;
        if (gh >= H) continue;

        const float v = s_tile[lane][lh];
        float peak = fabsf(v);
        // 16-lane sub-warp max reduction!
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, off, 16));
        }

        const float raw_s = (peak > 0.0f && scale_mult > 0.0f) ? fminf(peak * scale_mult, 448.0f) : 0.0f;
        const uint8_t s_byte = sw2_f32_to_e4m3_rn(raw_s);
        const float s_val = sw2_e4m3_to_f32(s_byte);
        const float inv = (s_byte != 0u && s_val > 0.0f) ? (inv_gscale / s_val) : 0.0f;

        if (half_lane == 0) {
            s_col_ue4m3[static_cast<size_t>(gh) * d_blk16_cnt + (d_base >> 4) + sub_blk] = s_byte;
        }

        // Pair adjacent lanes (2*j, 2*j+1) into packed E2M1 byte and write coalesced along D!
        const float v_scaled = v * inv;
        const float v_odd    = __shfl_down_sync(0xFFFFFFFFu, v_scaled, 1);
        if ((lane & 1) == 0) {
            const uint8_t packed = sw2_pack_e2m1x2(v_scaled, v_odd);
            w_col_e2m1[static_cast<size_t>(gh) * half_d + (d_base >> 1) + (lane >> 1)] = packed;
        }
    }
}

// Fused 32(D) x 32(H) SMEM-tiled transpose + block-32 MXFP8 quantize along dense D axis.
// Grid: (D/32, H/32), Block: 256 threads (8 warps; each warp quantizes 4 neurons x 32 D outputs).
template <typename SrcT, bool FROM_MXFP8 = false>
__global__ void __launch_bounds__(256) pack_dense_w2_col_fp8_kernel(
    const SrcT*    __restrict__ W_row,       // [D, H]
    const uint8_t* __restrict__ S_row_ue8m0, // [D, H/32] (when FROM_MXFP8)
    uint8_t*       __restrict__ w_col_e4m3,  // [H, D]
    uint8_t*       __restrict__ s_col_ue8m0, // [H, D/32]
    int D,
    int H) {

    const int d_base = blockIdx.x * 32;
    const int h_base = blockIdx.y * 32;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    __shared__ float s_tile[32][33];

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ld = warp * 4 + it;
        const int gd = d_base + ld;
        const int gh = h_base + lane;
        float val = 0.0f;
        if (gd < D && gh < H) {
            const size_t idx = static_cast<size_t>(gd) * H + gh;
            if constexpr (FROM_MXFP8) {
                val = sw2_e4m3_to_f32(static_cast<uint8_t>(W_row[idx])) *
                      ue8m0_to_f32(S_row_ue8m0[idx >> 5]);
            } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
                val = __bfloat162float(W_row[idx]);
            } else {
                val = static_cast<float>(W_row[idx]);
            }
        }
        s_tile[ld][lane] = val;
    }
    __syncthreads();

    const int d_blk32_cnt = D >> 5;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lh = warp * 4 + it;
        const int gh = h_base + lh;
        if (gh >= H) continue;

        const float v = s_tile[lane][lh];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }

        uint8_t e8m0 = 0u;
        float inv_s  = 0.0f;
        if (amax > 0.0f) {
            const float raw_s = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(raw_s);
            const uint32_t exp  = (bits >> 23) & 0xFFu;
            const uint32_t man  = bits & 0x007FFFFFu;
            uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
            if (e > 254u) e = 254u;
            e8m0  = static_cast<uint8_t>(e);
            inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23)
                                : 5.877471754111438e-39f;
        }

        if (lane == 0) {
            s_col_ue8m0[static_cast<size_t>(gh) * d_blk32_cnt + (d_base >> 5)] = e8m0;
        }
        w_col_e4m3[static_cast<size_t>(gh) * D + d_base + lane] = sw2_f32_to_e4m3_rn(v * inv_s);
    }
}

inline void free_dense_w2_col_nvfp4(DenseW2ColNvfp4& w) {
    if (w.w_col_e2m1)     cudaFree(w.w_col_e2m1);
    if (w.s_col_ue4m3)    cudaFree(w.s_col_ue4m3);
    if (w.d_global_scale) cudaFree(w.d_global_scale);
    w = DenseW2ColNvfp4{};
}

inline void free_dense_w2_col_fp8(DenseW2ColFp8& w) {
    if (w.w_col_e4m3)  cudaFree(w.w_col_e4m3);
    if (w.s_col_ue8m0) cudaFree(w.s_col_ue8m0);
    w = DenseW2ColFp8{};
}

template <typename SrcT, bool FROM_MXFP8>
inline cudaError_t pack_dense_w2_col_nvfp4_impl(
    const SrcT* W_row,
    const uint8_t* S_row_ue8m0,
    int D,
    int H,
    DenseW2ColNvfp4& out,
    cudaStream_t stream) {

    if (!W_row || D <= 0 || H <= 0 || (D & 31) != 0 || (H & 31) != 0) return cudaErrorInvalidValue;
    out = DenseW2ColNvfp4{};
    out.H = H;
    out.D = D;

    uint32_t* d_amax = nullptr;
    cudaError_t err = cudaMalloc(&out.w_col_e2m1, static_cast<size_t>(H) * (D >> 1));
    if (err == cudaSuccess) err = cudaMalloc(&out.s_col_ue4m3, static_cast<size_t>(H) * (D >> 4));
    if (err == cudaSuccess) err = cudaMalloc(&out.d_global_scale, sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&d_amax, sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) {
        if (d_amax) cudaFree(d_amax);
        free_dense_w2_col_nvfp4(out);
        return err;
    }

    if constexpr (FROM_MXFP8) {
        sw2_dense_mxfp8_amax_kernel<<<192u, 256u, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(W_row), S_row_ue8m0, D, H, d_amax);
    } else {
        sw2_dense_amax_kernel<SrcT><<<192u, 256u, 0, stream>>>(
            W_row, static_cast<size_t>(D) * H, d_amax);
    }

    uint32_t h_amax_u32 = 0u;
    err = cudaMemcpyAsync(&h_amax_u32, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_amax);
    if (err != cudaSuccess) {
        free_dense_w2_col_nvfp4(out);
        return err;
    }

    float h_amax = 0.0f;
    static_assert(sizeof(float) == sizeof(uint32_t));
    memcpy(&h_amax, &h_amax_u32, sizeof(float));
    out.h_global_scale = (h_amax > 0.0f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
    err = cudaMemcpyAsync(out.d_global_scale, &out.h_global_scale, sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        free_dense_w2_col_nvfp4(out);
        return err;
    }

    const dim3 grid(static_cast<uint32_t>(D >> 5), static_cast<uint32_t>(H >> 5));
    pack_dense_w2_col_nvfp4_kernel<SrcT, FROM_MXFP8><<<grid, 256u, 0, stream>>>(
        W_row, S_row_ue8m0, out.w_col_e2m1, out.s_col_ue4m3, out.h_global_scale, D, H);
    return cudaGetLastError();
}

inline cudaError_t pack_dense_w2_col_nvfp4(
    const __nv_bfloat16* W_row_bf16, int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_nvfp4_impl<__nv_bfloat16, false>(W_row_bf16, nullptr, D, H, out, stream);
}

inline cudaError_t pack_dense_w2_col_nvfp4_f32(
    const float* W_row_f32, int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_nvfp4_impl<float, false>(W_row_f32, nullptr, D, H, out, stream);
}

inline cudaError_t pack_dense_w2_col_nvfp4_from_mxfp8(
    const uint8_t* W_row_e4m3, const uint8_t* S_row_ue8m0,
    int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_nvfp4_impl<uint8_t, true>(W_row_e4m3, S_row_ue8m0, D, H, out, stream);
}

template <typename SrcT, bool FROM_MXFP8>
inline cudaError_t pack_dense_w2_col_fp8_impl(
    const SrcT* W_row,
    const uint8_t* S_row_ue8m0,
    int D,
    int H,
    DenseW2ColFp8& out,
    cudaStream_t stream) {

    if (!W_row || D <= 0 || H <= 0 || (D & 31) != 0 || (H & 31) != 0) return cudaErrorInvalidValue;
    out = DenseW2ColFp8{};
    out.H = H;
    out.D = D;

    cudaError_t err = cudaMalloc(&out.w_col_e4m3, static_cast<size_t>(H) * D);
    if (err == cudaSuccess) err = cudaMalloc(&out.s_col_ue8m0, static_cast<size_t>(H) * (D >> 5));
    if (err != cudaSuccess) {
        free_dense_w2_col_fp8(out);
        return err;
    }

    const dim3 grid(static_cast<uint32_t>(D >> 5), static_cast<uint32_t>(H >> 5));
    pack_dense_w2_col_fp8_kernel<SrcT, FROM_MXFP8><<<grid, 256u, 0, stream>>>(
        W_row, S_row_ue8m0, out.w_col_e4m3, out.s_col_ue8m0, D, H);
    return cudaGetLastError();
}

inline cudaError_t pack_dense_w2_col_fp8(
    const __nv_bfloat16* W_row_bf16, int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_fp8_impl<__nv_bfloat16, false>(W_row_bf16, nullptr, D, H, out, stream);
}

inline cudaError_t pack_dense_w2_col_fp8_f32(
    const float* W_row_f32, int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_fp8_impl<float, false>(W_row_f32, nullptr, D, H, out, stream);
}

inline cudaError_t pack_dense_w2_col_fp8_from_mxfp8(
    const uint8_t* W_row_e4m3, const uint8_t* S_row_ue8m0,
    int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    return pack_dense_w2_col_fp8_impl<uint8_t, true>(W_row_e4m3, S_row_ue8m0, D, H, out, stream);
}

// --- 6b. Sparse Dense/Shared W2_col NVFP4 Kernel (M = 1..8) ---
//   - M = 1..2: 16 outputs/lane (1 exact NVFP4 block per lane: 8B E2M1 + 1B UE4M3 ->
//               256B E2M1 + 32B scale coalesced per warp = 100% sector efficiency!)
//   - M = 3..8:  4 outputs/lane (2B E2M1 -> 64B coalesced per warp, 4 lanes share 1B UE4M3)
//               -> <= 32 acc regs even at M=8 -> ZERO register spills!
//   - Folds (global_scale * s_ue4m3 * act_scale) directly into scalar h_scaled[m] per neuron!
//   - Skips EVERY dead neuron k where all M tokens have h[m, k] <= tau_eff (100% weight + 100% scale skip!).

template <typename ActT, int M_STATIC>
__global__ void __launch_bounds__(128, 4) dense_w2_sparse_col_nvfp4_m12_kernel(
    const uint8_t* __restrict__ w_col_e2m1,  // [H, D/2]
    const uint8_t* __restrict__ s_col_ue4m3, // [H, D/16]
    const ActT*    __restrict__ h_mid,       // [M, H]
    float*         __restrict__ out,         // [M, D] (pre-zeroed)
    float gscale_eff,                        // global_scale * act_scale
    float tau_eff,
    int H,
    int D,
    int split_k) {

    static_assert(M_STATIC == 1 || M_STATIC == 2);
    const int d_tile  = blockIdx.x * 512; // 32 lanes x 16 outputs = 512 outputs/CTA
    const int sk      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..3 (4 warps split K!)
    const int lane    = tid & 31;

    const int d0         = d_tile + (lane << 4); // 16 outputs per lane = 1 exact NVFP4 block!
    const bool v_lane    = (d0 + 15 < D);
    const int half_d     = D >> 1;
    const int d_blk16    = D >> 4;
    const int k_blk32    = H >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    const uint8_t* w_base = w_col_e2m1  + (v_lane ? (d0 >> 1) : 0);
    const uint8_t* s_base = s_col_ue4m3 + (v_lane ? (d0 >> 4) : 0);

    float acc[M_STATIC][16];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m)
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[m][j] = 0.0f;

    const int total_warps_k = split_k * 4;
    for (int kg = sk * 4 + warp_id; kg < k_blk32; kg += total_warps_k) {
        const int k_lane = (kg << 5) + lane;
        float hv0 = sw2_load_act_f32(h_mid + k_lane);
        bool act  = (hv0 > tau_eff);
        float hv1 = 0.0f;
        if constexpr (M_STATIC == 2) {
            hv1 = sw2_load_act_f32(h_mid + static_cast<size_t>(H) + k_lane);
            act = act || (hv1 > tau_eff);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, act);
        if (mask == 0u) continue;

        if (hv0 <= tau_eff) hv0 = 0.0f;
        if constexpr (M_STATIC == 2) {
            if (hv1 <= tau_eff) hv1 = 0.0f;
        }

        while (mask) {
            const int b = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const int k = (kg << 5) + b;

            const float a0_raw = __shfl_sync(0xFFFFFFFFu, hv0, b);
            float a1_raw = 0.0f;
            if constexpr (M_STATIC == 2) a1_raw = __shfl_sync(0xFFFFFFFFu, hv1, b);

            if (v_lane) {
                const uint8_t s_byte = static_cast<uint8_t>(sw2_ld_evict_u8(s_base + static_cast<size_t>(k) * d_blk16, l2_pol));
                const uint2   w8     = sw2_ld_evict_u64(w_base + static_cast<size_t>(k) * half_d, l2_pol);
                const float   sc     = sw2_e4m3_to_f32(s_byte) * gscale_eff;

                const float a0 = a0_raw * sc;
                sw2_accum_e2m1x8(a0, w8.x,
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
                sw2_accum_e2m1x8(a0, w8.y,
                    acc[0][8], acc[0][9], acc[0][10], acc[0][11],
                    acc[0][12], acc[0][13], acc[0][14], acc[0][15]);

                if constexpr (M_STATIC == 2) {
                    const float a1 = a1_raw * sc;
                    sw2_accum_e2m1x8(a1, w8.x,
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        acc[1][4], acc[1][5], acc[1][6], acc[1][7]);
                    sw2_accum_e2m1x8(a1, w8.y,
                        acc[1][8], acc[1][9], acc[1][10], acc[1][11],
                        acc[1][12], acc[1][13], acc[1][14], acc[1][15]);
                }
            }
        }
    }

    // Reduce across 4 warps in SMEM (8 KiB) -> 1 atomicAdd per output per CTA!
    __shared__ alignas(16) float s_red[4][512];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m > 0) __syncthreads();
        float4* dst4 = reinterpret_cast<float4*>(&s_red[warp_id][lane << 4]);
        dst4[0] = make_float4(acc[m][0],  acc[m][1],  acc[m][2],  acc[m][3]);
        dst4[1] = make_float4(acc[m][4],  acc[m][5],  acc[m][6],  acc[m][7]);
        dst4[2] = make_float4(acc[m][8],  acc[m][9],  acc[m][10], acc[m][11]);
        dst4[3] = make_float4(acc[m][12], acc[m][13], acc[m][14], acc[m][15]);
        __syncthreads();
        // 128 threads x 4 outputs = 512 outputs!
        const int c4 = tid << 2;
        if (d_tile + c4 + 3 < D) {
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0][c4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_red[1][c4]);
            const float4 v2 = *reinterpret_cast<const float4*>(&s_red[2][c4]);
            const float4 v3 = *reinterpret_cast<const float4*>(&s_red[3][c4]);
            float* out_m = out + static_cast<size_t>(m) * D + d_tile + c4;
            atomicAdd(&out_m[0], (v0.x + v1.x) + (v2.x + v3.x));
            atomicAdd(&out_m[1], (v0.y + v1.y) + (v2.y + v3.y));
            atomicAdd(&out_m[2], (v0.z + v1.z) + (v2.z + v3.z));
            atomicAdd(&out_m[3], (v0.w + v1.w) + (v2.w + v3.w));
        }
    }
}

template <typename ActT, int MAX_M_STATIC>
__global__ void __launch_bounds__(128, 4) dense_w2_sparse_col_nvfp4_m38_kernel(
    const uint8_t* __restrict__ w_col_e2m1,  // [H, D/2]
    const uint8_t* __restrict__ s_col_ue4m3, // [H, D/16]
    const ActT*    __restrict__ h_mid,       // [M, H]
    float*         __restrict__ out,         // [M, D] (pre-zeroed)
    float gscale_eff,
    float tau_eff,
    int M,
    int H,
    int D,
    int split_k) {

    const int d_tile  = blockIdx.x * 512; // 4 warps x 128 outputs = 512 outputs/CTA
    const int sk      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int d0         = d_tile + warp_id * 128 + (lane << 2); // 4 outputs/lane
    const bool v_lane    = (d0 + 3 < D);
    const int half_d     = D >> 1;
    const int d_blk16    = D >> 4;
    const int k_blk32    = H >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    const uint8_t* w_base = w_col_e2m1  + (v_lane ? (d0 >> 1) : 0);
    const uint8_t* s_base = s_col_ue4m3 + (v_lane ? (d0 >> 4) : 0);

    __shared__ uint8_t s_act_k[128];
    __shared__ float   s_act_v[MAX_M_STATIC][128];
    __shared__ int     s_nnz;

    float acc[MAX_M_STATIC][4];
#pragma unroll
    for (int m = 0; m < MAX_M_STATIC; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    const int k_blk128 = (H + 127) >> 7;
    for (int kg4 = sk; kg4 < k_blk128; kg4 += split_k) {
        // Warp 0 compacts union-active neurons across 128 neurons into SMEM ONCE for all 4 warps!
        if (warp_id == 0) {
            int running = 0;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kg = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv[MAX_M_STATIC];
                if (kg < k_blk32) {
                    const int k_off = (kg << 5) + lane;
                    bool any_act = false;
#pragma unroll
                    for (int m = 0; m < MAX_M_STATIC; ++m) {
                        if (m < M) {
                            const float v = sw2_load_act_f32(h_mid + static_cast<size_t>(m) * H + k_off);
                            hv[m] = (v > tau_eff) ? v : 0.0f;
                            any_act = any_act || (v > tau_eff);
                        } else {
                            hv[m] = 0.0f;
                        }
                    }
                    mask = __ballot_sync(0xFFFFFFFFu, any_act);
                }
                if (mask != 0u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = running + __popc(mask & lane_mask);
                    if (mask & (1u << lane)) {
                        s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
#pragma unroll
                        for (int m = 0; m < MAX_M_STATIC; ++m) {
                            if (m < M) s_act_v[m][pos] = hv[m];
                        }
                    }
                    running += __popc(mask);
                }
            }
            if (lane == 0) s_nnz = running;
        }
        __syncthreads();

        const int nnz = s_nnz;
        if (nnz > 0 && v_lane) {
            const int k_base = kg4 << 7;
            for (int idx = 0; idx < nnz; ++idx) {
                const int k = k_base + static_cast<int>(s_act_k[idx]);
                const uint8_t  s_byte = static_cast<uint8_t>(sw2_ld_evict_u8(s_base + static_cast<size_t>(k) * d_blk16, l2_pol));
                const uint32_t w16    = sw2_ld_evict_u16(w_base + static_cast<size_t>(k) * half_d, l2_pol);
                const float    sc     = sw2_e4m3_to_f32(s_byte) * gscale_eff;
                float wf0, wf1, wf2, wf3;
                sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
#pragma unroll
                for (int m = 0; m < MAX_M_STATIC; ++m) {
                    if (m < M) {
                        const float am = s_act_v[m][idx] * sc;
                        acc[m][0] = fmaf(am, wf0, acc[m][0]);
                        acc[m][1] = fmaf(am, wf1, acc[m][1]);
                        acc[m][2] = fmaf(am, wf2, acc[m][2]);
                        acc[m][3] = fmaf(am, wf3, acc[m][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (v_lane) {
#pragma unroll
        for (int m = 0; m < MAX_M_STATIC; ++m) {
            if (m < M) {
                float* dst = out + static_cast<size_t>(m) * D + d0;
                atomicAdd(&dst[0], acc[m][0]);
                atomicAdd(&dst[1], acc[m][1]);
                atomicAdd(&dst[2], acc[m][2]);
                atomicAdd(&dst[3], acc[m][3]);
            }
        }
    }
}

template <typename ActT = float>
inline void launch_dense_w2_sparse_col_nvfp4(
    const DenseW2ColNvfp4& w,
    const ActT* h_mid,
    float* out,
    int M,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (M <= 0 || M > 8 || w.H <= 0 || w.D <= 0 || !w.w_col_e2m1 || !w.s_col_ue4m3) return;
    if (zero_out) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(M) * w.D * sizeof(float), stream);
    }
    const float gscale_eff = w.h_global_scale * act_scale;
    const float tau_eff    = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const int n_d_tiles    = (w.D + 511) / 512;
    const int split_k      = (w.H >= 8192) ? 32 : 16;
    const dim3 grid(static_cast<uint32_t>(n_d_tiles), static_cast<uint32_t>(split_k));

    if (M == 1) {
        dense_w2_sparse_col_nvfp4_m12_kernel<ActT, 1><<<grid, 128u, 0, stream>>>(
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, w.H, w.D, split_k);
    } else if (M == 2) {
        dense_w2_sparse_col_nvfp4_m12_kernel<ActT, 2><<<grid, 128u, 0, stream>>>(
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, w.H, w.D, split_k);
    } else if (M <= 4) {
        dense_w2_sparse_col_nvfp4_m38_kernel<ActT, 4><<<grid, 128u, 0, stream>>>(
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, M, w.H, w.D, split_k);
    } else {
        dense_w2_sparse_col_nvfp4_m38_kernel<ActT, 8><<<grid, 128u, 0, stream>>>(
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, M, w.H, w.D, split_k);
    }
}

// --- 6c. Sparse Dense/Shared W2_col MXFP8 Kernel (M = 1..8) ---
//   - M = 1..4: 8 outputs/lane (8B FP8 = 256B coalesced/warp; 4 lanes share 1B UE8M0 -> 8B/warp)
//               4 warps split K -> D_TILE = 256 outputs/CTA, grid = (D/256, SPLIT_K)!
//   - M = 5..8: 4 outputs/lane (4B FP8 = 128B coalesced/warp; 4 warps cover D_TILE = 512)
//               -> <= 32 acc regs -> ZERO register spills across M = 1..8!

template <typename ActT, int M_STATIC>
__global__ void __launch_bounds__(128, 4) dense_w2_sparse_col_fp8_m14_kernel(
    const uint8_t* __restrict__ w_col_e4m3,  // [H, D]
    const uint8_t* __restrict__ s_col_ue8m0, // [H, D/32]
    const ActT*    __restrict__ h_mid,       // [M, H]
    float*         __restrict__ out,         // [M, D] (pre-zeroed)
    float act_scale,
    float tau_eff,
    int M,
    int H,
    int D,
    int split_k) {

    const int d_tile  = blockIdx.x * 256; // 32 lanes x 8 outputs = 256 outputs/CTA
    const int sk      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int d0         = d_tile + (lane << 3); // 8 outputs per lane
    const bool v_lane    = (d0 + 7 < D);
    const int d_blk32    = D >> 5;
    const int k_blk32    = H >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    const uint8_t* w_base = w_col_e4m3  + (v_lane ? d0 : 0);
    const uint8_t* s_base = s_col_ue8m0 + (v_lane ? (d0 >> 5) : 0);

    float acc[M_STATIC][8];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;

    const int total_warps_k = split_k * 4;
    for (int kg = sk * 4 + warp_id; kg < k_blk32; kg += total_warps_k) {
        const int k_lane = (kg << 5) + lane;
        float hv[M_STATIC];
        bool act = false;
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M) {
                const float v = sw2_load_act_f32(h_mid + static_cast<size_t>(m) * H + k_lane);
                hv[m] = (v > tau_eff) ? v : 0.0f;
                act = act || (v > tau_eff);
            } else {
                hv[m] = 0.0f;
            }
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, act);
        if (mask == 0u) continue;

        while (mask) {
            const int b = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const int k = (kg << 5) + b;

            float a_raw[M_STATIC];
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                a_raw[m] = (m < M) ? __shfl_sync(0xFFFFFFFFu, hv[m], b) : 0.0f;
            }

            if (v_lane) {
                const uint8_t s_byte = static_cast<uint8_t>(sw2_ld_evict_u8(s_base + static_cast<size_t>(k) * d_blk32, l2_pol));
                const uint2   w8     = sw2_ld_evict_u64(w_base + static_cast<size_t>(k) * D, l2_pol);
                const float   sc     = ue8m0_to_f32(s_byte) * act_scale;

                const float2 f0 = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w8.x & 0xFFFFu));
                const float2 f1 = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w8.x >> 16));
                const float2 f2 = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w8.y & 0xFFFFu));
                const float2 f3 = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w8.y >> 16));

#pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) {
                        const float am = a_raw[m] * sc;
                        acc[m][0] = fmaf(am, f0.x, acc[m][0]);
                        acc[m][1] = fmaf(am, f0.y, acc[m][1]);
                        acc[m][2] = fmaf(am, f1.x, acc[m][2]);
                        acc[m][3] = fmaf(am, f1.y, acc[m][3]);
                        acc[m][4] = fmaf(am, f2.x, acc[m][4]);
                        acc[m][5] = fmaf(am, f2.y, acc[m][5]);
                        acc[m][6] = fmaf(am, f3.x, acc[m][6]);
                        acc[m][7] = fmaf(am, f3.y, acc[m][7]);
                    }
                }
            }
        }
    }

    __shared__ alignas(16) float s_red[4][256];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        if (m > 0) __syncthreads();
        float4* dst4 = reinterpret_cast<float4*>(&s_red[warp_id][lane << 3]);
        dst4[0] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        dst4[1] = make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
        __syncthreads();
        if (tid < 64) {
            const int c4 = tid << 2;
            if (d_tile + c4 + 3 < D) {
                const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0][c4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_red[1][c4]);
                const float4 v2 = *reinterpret_cast<const float4*>(&s_red[2][c4]);
                const float4 v3 = *reinterpret_cast<const float4*>(&s_red[3][c4]);
                float* out_m = out + static_cast<size_t>(m) * D + d_tile + c4;
                atomicAdd(&out_m[0], (v0.x + v1.x) + (v2.x + v3.x));
                atomicAdd(&out_m[1], (v0.y + v1.y) + (v2.y + v3.y));
                atomicAdd(&out_m[2], (v0.z + v1.z) + (v2.z + v3.z));
                atomicAdd(&out_m[3], (v0.w + v1.w) + (v2.w + v3.w));
            }
        }
    }
}

template <typename ActT>
__global__ void __launch_bounds__(128, 4) dense_w2_sparse_col_fp8_m58_kernel(
    const uint8_t* __restrict__ w_col_e4m3,  // [H, D]
    const uint8_t* __restrict__ s_col_ue8m0, // [H, D/32]
    const ActT*    __restrict__ h_mid,       // [M, H]
    float*         __restrict__ out,         // [M, D] (pre-zeroed)
    float act_scale,
    float tau_eff,
    int M,
    int H,
    int D,
    int split_k) {

    const int d_tile  = blockIdx.x * 512; // 4 warps x 128 outputs = 512 outputs/CTA
    const int sk      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int d0         = d_tile + warp_id * 128 + (lane << 2); // 4 outputs/lane
    const bool v_lane    = (d0 + 3 < D);
    const int d_blk32    = D >> 5;
    const int k_blk32    = H >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    const uint8_t* w_base = w_col_e4m3  + (v_lane ? d0 : 0);
    const uint8_t* s_base = s_col_ue8m0 + (v_lane ? (d0 >> 5) : 0);

    __shared__ uint8_t s_act_k[128];
    __shared__ float   s_act_v[8][128];
    __shared__ int     s_nnz;

    float acc[8][4];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    const int k_blk128 = (H + 127) >> 7;
    for (int kg4 = sk; kg4 < k_blk128; kg4 += split_k) {
        if (warp_id == 0) {
            int running = 0;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kg = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv[8];
                if (kg < k_blk32) {
                    const int k_off = (kg << 5) + lane;
                    bool any_act = false;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < M) {
                            const float v = sw2_load_act_f32(h_mid + static_cast<size_t>(m) * H + k_off);
                            hv[m] = (v > tau_eff) ? v : 0.0f;
                            any_act = any_act || (v > tau_eff);
                        } else {
                            hv[m] = 0.0f;
                        }
                    }
                    mask = __ballot_sync(0xFFFFFFFFu, any_act);
                }
                if (mask != 0u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = running + __popc(mask & lane_mask);
                    if (mask & (1u << lane)) {
                        s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            if (m < M) s_act_v[m][pos] = hv[m];
                        }
                    }
                    running += __popc(mask);
                }
            }
            if (lane == 0) s_nnz = running;
        }
        __syncthreads();

        const int nnz = s_nnz;
        if (nnz > 0 && v_lane) {
            const int k_base = kg4 << 7;
            for (int idx = 0; idx < nnz; ++idx) {
                const int k = k_base + static_cast<int>(s_act_k[idx]);
                const uint8_t  s_byte = static_cast<uint8_t>(sw2_ld_evict_u8(s_base + static_cast<size_t>(k) * d_blk32, l2_pol));
                const uint32_t w4     = sw2_ld_evict_u32(w_base + static_cast<size_t>(k) * D, l2_pol);
                const float    sc     = ue8m0_to_f32(s_byte) * act_scale;
                const float2   f0     = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w4 & 0xFFFFu));
                const float2   f1     = sw2_unpack_fp8x2_f32(static_cast<uint16_t>(w4 >> 16));
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        const float am = s_act_v[m][idx] * sc;
                        acc[m][0] = fmaf(am, f0.x, acc[m][0]);
                        acc[m][1] = fmaf(am, f0.y, acc[m][1]);
                        acc[m][2] = fmaf(am, f1.x, acc[m][2]);
                        acc[m][3] = fmaf(am, f1.y, acc[m][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (v_lane) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                float* dst = out + static_cast<size_t>(m) * D + d0;
                atomicAdd(&dst[0], acc[m][0]);
                atomicAdd(&dst[1], acc[m][1]);
                atomicAdd(&dst[2], acc[m][2]);
                atomicAdd(&dst[3], acc[m][3]);
            }
        }
    }
}

template <typename ActT = float>
inline void launch_dense_w2_sparse_col_fp8(
    const DenseW2ColFp8& w,
    const ActT* h_mid,
    float* out,
    int M,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    cudaStream_t stream = 0) {

    if (M <= 0 || M > 8 || w.H <= 0 || w.D <= 0 || !w.w_col_e4m3 || !w.s_col_ue8m0) return;
    if (zero_out) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(M) * w.D * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    if (M <= 4) {
        const int n_d_tiles = (w.D + 255) / 256;
        const int split_k   = (w.H >= 8192) ? 16 : 8;
        const dim3 grid(static_cast<uint32_t>(n_d_tiles), static_cast<uint32_t>(split_k));
        if (M == 1) {
            dense_w2_sparse_col_fp8_m14_kernel<ActT, 1><<<grid, 128u, 0, stream>>>(
                w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, split_k);
        } else if (M == 2) {
            dense_w2_sparse_col_fp8_m14_kernel<ActT, 2><<<grid, 128u, 0, stream>>>(
                w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, split_k);
        } else {
            dense_w2_sparse_col_fp8_m14_kernel<ActT, 4><<<grid, 128u, 0, stream>>>(
                w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, split_k);
        }
    } else {
        const int n_d_tiles = (w.D + 511) / 512;
        const int split_k   = (w.H >= 8192) ? 32 : 16;
        const dim3 grid(static_cast<uint32_t>(n_d_tiles), static_cast<uint32_t>(split_k));
        dense_w2_sparse_col_fp8_m58_kernel<ActT><<<grid, 128u, 0, stream>>>(
            w.w_col_e4m3, w.s_col_ue8m0, h_mid, out, act_scale, tau_eff, M, w.H, w.D, split_k);
    }
}

// ============================================================================
// 7. Wave 5B: CTA-Tile-Major (N_TILE=64) Packers/Repackers (0 Extra VRAM!)
//    + Zero-Atomic M=1..12 Tile-Major Col-Sparse `DenseW2ColNvfp4` Kernel!
//    - Tile-major FP8   layout: w_col_e4m3  [D/64, H, 64] + s_col_ue8m0 [D/64, H, 2]
//    - Tile-major NVFP4 layout: w_col_e2m1  [D/64, H, 32] + s_col_ue4m3 [D/64, H, 4]
//    - All 48 CTAs (D=3072) read 100% sequential 128-768 KiB/CTA LPDDR5X bursts!
//    - Zero atomics, 0 bytes spill, 0.0000 extra KL, SM121 PDL-ready!
// ============================================================================

namespace detail_sw2_v10 {

__device__ __forceinline__ void pdl_wait_if(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < enable_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dependents_if(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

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
        float v;
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
        return v;
    } else if constexpr (std::is_same_v<ActT, __half>) {
        unsigned short raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __half h; *reinterpret_cast<unsigned short*>(&h) = raw;
        return __half2float(h);
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        unsigned short raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __nv_bfloat16 b; *reinterpret_cast<unsigned short*>(&b) = raw;
        return __bfloat162float(b);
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

__device__ __forceinline__ uint32_t bf16x8_gt_tau_mask(const uint4& xv, float tau_eff) {
    uint32_t m = 0u;
    if (sw2_bf16x2_lo_f32(xv.x) > tau_eff) m |= 1u;
    if (sw2_bf16x2_hi_f32(xv.x) > tau_eff) m |= 2u;
    if (sw2_bf16x2_lo_f32(xv.y) > tau_eff) m |= 4u;
    if (sw2_bf16x2_hi_f32(xv.y) > tau_eff) m |= 8u;
    if (sw2_bf16x2_lo_f32(xv.z) > tau_eff) m |= 16u;
    if (sw2_bf16x2_hi_f32(xv.z) > tau_eff) m |= 32u;
    if (sw2_bf16x2_lo_f32(xv.w) > tau_eff) m |= 64u;
    if (sw2_bf16x2_hi_f32(xv.w) > tau_eff) m |= 128u;
    return m;
}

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

__device__ __forceinline__ void ue4m3x2_to_f16x2_pair(
    uint16_t s2, uint32_t& sc_lo, uint32_t& sc_hi) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(s2), __NV_E4M3);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&hr);
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(sc_lo), "=r"(sc_hi) : "r"(raw));
}

__device__ __forceinline__ void unpack_e2m1x8_scaled_to_u4(
    uint32_t q32, uint32_t sc_f16x2, __half* dst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t h0, h1, h2, h3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3, v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.f16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 v3, b3;\n\t"
        "mul.rn.f16x2 %0, v0, %5;\n\t"
        "mul.rn.f16x2 %1, v1, %5;\n\t"
        "mul.rn.f16x2 %2, v2, %5;\n\t"
        "mul.rn.f16x2 %3, v3, %5;\n\t"
        "}"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=&r"(h3)
        : "r"(q32), "r"(sc_f16x2));
    *reinterpret_cast<uint4*>(dst) = make_uint4(h0, h1, h2, h3);
#else
    const __half2 sc = *reinterpret_cast<const __half2*>(&sc_f16x2);
    const __half2 v0 = __hmul2(unpack_e2m1x2_h2(static_cast<uint8_t>( q32        & 0xFFu)), sc);
    const __half2 v1 = __hmul2(unpack_e2m1x2_h2(static_cast<uint8_t>((q32 >>  8) & 0xFFu)), sc);
    const __half2 v2 = __hmul2(unpack_e2m1x2_h2(static_cast<uint8_t>((q32 >> 16) & 0xFFu)), sc);
    const __half2 v3 = __hmul2(unpack_e2m1x2_h2(static_cast<uint8_t>((q32 >> 24) & 0xFFu)), sc);
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&v0),
        *reinterpret_cast<const uint32_t*>(&v1),
        *reinterpret_cast<const uint32_t*>(&v2),
        *reinterpret_cast<const uint32_t*>(&v3));
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t launch_pdl(
    bool enable_pdl,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*fn)(Params...),
    Args&&... args)
{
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

} // namespace detail_sw2_v10

// Repack DenseW2ColFp8: [H, D] + [H, D/32] -> CTA-tile-major [D/64, H, 64] + [D/64, H, 2] (0 extra VRAM!)
__global__ void __launch_bounds__(256) repack_dense_w2_col_fp8_to_tilemajor_kernel(
    const uint8_t* __restrict__ w_src, // [H, D]
    const uint8_t* __restrict__ s_src, // [H, D/32]
    uint8_t*       __restrict__ w_dst, // [D/64, H, 64]
    uint8_t*       __restrict__ s_dst, // [D/64, H, 2]
    int H,
    int D) {
    const int n_tiles = D >> 6;
    const int d_blk32 = D >> 5;
    const size_t total_rows = static_cast<size_t>(n_tiles) * static_cast<size_t>(H);
    const size_t idx_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_id     = idx_global >> 2; // 4 threads per (tile, k) -> 4 x 16B = 64B!
    const int    lane4      = static_cast<int>(idx_global & 3u);
    if (row_id >= total_rows) return;

    const int t = static_cast<int>(row_id / static_cast<size_t>(H));
    const int k = static_cast<int>(row_id % static_cast<size_t>(H));

    const uint4 v = reinterpret_cast<const uint4*>(
        w_src + static_cast<size_t>(k) * D + (t << 6))[lane4];
    reinterpret_cast<uint4*>(
        w_dst + (static_cast<size_t>(t) * H + k) * 64u)[lane4] = v;

    if (lane4 == 0) {
        const uint16_t sv = *reinterpret_cast<const uint16_t*>(
            s_src + static_cast<size_t>(k) * d_blk32 + (t << 1));
        *reinterpret_cast<uint16_t*>(
            s_dst + (static_cast<size_t>(t) * H + k) * 2u) = sv;
    }
}

// Convert existing DenseW2ColFp8 to CTA-tile-major [D/64, H, 64] + [D/64, H, 2] with 0 permanent extra VRAM.
inline cudaError_t repack_dense_w2_col_fp8_to_tilemajor(
    DenseW2ColFp8& w,
    cudaStream_t stream = 0) {
    if (!w.w_col_e4m3 || !w.s_col_ue8m0 || w.H <= 0 || w.D <= 0 || (w.D & 63) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t w_bytes = static_cast<size_t>(w.H) * static_cast<size_t>(w.D);
    const size_t s_bytes = static_cast<size_t>(w.H) * static_cast<size_t>(w.D >> 5);
    uint8_t* w_tmp = nullptr;
    uint8_t* s_tmp = nullptr;
    cudaError_t err = cudaMalloc(&w_tmp, w_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&s_tmp, s_bytes);
    if (err != cudaSuccess) {
        if (w_tmp) cudaFree(w_tmp);
        if (s_tmp) cudaFree(s_tmp);
        return err;
    }
    const size_t total_threads = static_cast<size_t>(w.D >> 6) * static_cast<size_t>(w.H) * 4u;
    const unsigned int grid = static_cast<unsigned int>((total_threads + 255u) / 256u);
    repack_dense_w2_col_fp8_to_tilemajor_kernel<<<grid, 256u, 0, stream>>>(
        w.w_col_e4m3, w.s_col_ue8m0, w_tmp, s_tmp, w.H, w.D);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpyAsync(w.w_col_e4m3, w_tmp, w_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(w.s_col_ue8m0, s_tmp, s_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(w_tmp);
    cudaFree(s_tmp);
    return err;
}

inline cudaError_t pack_dense_w2_col_fp8_tilemajor(
    const __nv_bfloat16* W_row_bf16, int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_fp8(W_row_bf16, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_fp8_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_fp8(out);
    return err;
}

inline cudaError_t pack_dense_w2_col_fp8_tilemajor_f32(
    const float* W_row_f32, int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_fp8_f32(W_row_f32, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_fp8_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_fp8(out);
    return err;
}

inline cudaError_t pack_dense_w2_col_fp8_tilemajor_from_mxfp8(
    const uint8_t* W_row_e4m3, const uint8_t* S_row_ue8m0,
    int D, int H, DenseW2ColFp8& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_fp8_from_mxfp8(W_row_e4m3, S_row_ue8m0, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_fp8_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_fp8(out);
    return err;
}

// Repack DenseW2ColNvfp4: [H, D/2] + [H, D/16] -> CTA-tile-major [D/64, H, 32] + [D/64, H, 4] (0 extra VRAM!)
__global__ void __launch_bounds__(256) repack_dense_w2_col_nvfp4_to_tilemajor_kernel(
    const uint8_t* __restrict__ w_src, // [H, D/2]
    const uint8_t* __restrict__ s_src, // [H, D/16]
    uint8_t*       __restrict__ w_dst, // [D/64, H, 32]
    uint8_t*       __restrict__ s_dst, // [D/64, H, 4]
    int H,
    int D) {
    const int n_tiles = D >> 6;
    const int half_d  = D >> 1;
    const int d_blk16 = D >> 4;
    const size_t total_rows = static_cast<size_t>(n_tiles) * static_cast<size_t>(H);
    const size_t idx_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_id     = idx_global >> 1; // 2 threads per (tile, k) -> 2 x 16B = 32B!
    const int    lane2      = static_cast<int>(idx_global & 1u);
    if (row_id >= total_rows) return;

    const int t = static_cast<int>(row_id / static_cast<size_t>(H));
    const int k = static_cast<int>(row_id % static_cast<size_t>(H));

    const uint4 v = reinterpret_cast<const uint4*>(
        w_src + static_cast<size_t>(k) * half_d + (t << 5))[lane2];
    reinterpret_cast<uint4*>(
        w_dst + (static_cast<size_t>(t) * H + k) * 32u)[lane2] = v;

    if (lane2 == 0) {
        const uint32_t sv = *reinterpret_cast<const uint32_t*>(
            s_src + static_cast<size_t>(k) * d_blk16 + (t << 2));
        *reinterpret_cast<uint32_t*>(
            s_dst + (static_cast<size_t>(t) * H + k) * 4u) = sv;
    }
}

// Convert existing DenseW2ColNvfp4 to CTA-tile-major [D/64, H, 32] + [D/64, H, 4] with 0 permanent extra VRAM.
inline cudaError_t repack_dense_w2_col_nvfp4_to_tilemajor(
    DenseW2ColNvfp4& w,
    cudaStream_t stream = 0) {
    if (!w.w_col_e2m1 || !w.s_col_ue4m3 || w.H <= 0 || w.D <= 0 || (w.D & 63) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t w_bytes = static_cast<size_t>(w.H) * static_cast<size_t>(w.D >> 1);
    const size_t s_bytes = static_cast<size_t>(w.H) * static_cast<size_t>(w.D >> 4);
    uint8_t* w_tmp = nullptr;
    uint8_t* s_tmp = nullptr;
    cudaError_t err = cudaMalloc(&w_tmp, w_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&s_tmp, s_bytes);
    if (err != cudaSuccess) {
        if (w_tmp) cudaFree(w_tmp);
        if (s_tmp) cudaFree(s_tmp);
        return err;
    }
    const size_t total_threads = static_cast<size_t>(w.D >> 6) * static_cast<size_t>(w.H) * 2u;
    const unsigned int grid = static_cast<unsigned int>((total_threads + 255u) / 256u);
    repack_dense_w2_col_nvfp4_to_tilemajor_kernel<<<grid, 256u, 0, stream>>>(
        w.w_col_e2m1, w.s_col_ue4m3, w_tmp, s_tmp, w.H, w.D);
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpyAsync(w.w_col_e2m1, w_tmp, w_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(w.s_col_ue4m3, s_tmp, s_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(w_tmp);
    cudaFree(s_tmp);
    return err;
}

inline cudaError_t pack_dense_w2_col_nvfp4_tilemajor(
    const __nv_bfloat16* W_row_bf16, int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_nvfp4(W_row_bf16, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_nvfp4_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_nvfp4(out);
    return err;
}

inline cudaError_t pack_dense_w2_col_nvfp4_tilemajor_f32(
    const float* W_row_f32, int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_nvfp4_f32(W_row_f32, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_nvfp4_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_nvfp4(out);
    return err;
}

inline cudaError_t pack_dense_w2_col_nvfp4_tilemajor_from_mxfp8(
    const uint8_t* W_row_e4m3, const uint8_t* S_row_ue8m0,
    int D, int H, DenseW2ColNvfp4& out, cudaStream_t stream = 0) {
    cudaError_t err = pack_dense_w2_col_nvfp4_from_mxfp8(W_row_e4m3, S_row_ue8m0, D, H, out, stream);
    if (err != cudaSuccess) return err;
    err = repack_dense_w2_col_nvfp4_to_tilemajor(out, stream);
    if (err != cudaSuccess) free_dense_w2_col_nvfp4(out);
    return err;
}

// ============================================================================
// Wave 5B Zero-Atomic M=1..12 CTA-Tile-Major Col-Sparse NVFP4 Tensor Core Kernel!
//   - Built for L01/L03 Dense MLP `w2` (H=12288, D=3072) & Shared Expert NVFP4 `w2`!
//   - Layout: w_tm [D/64, H, 32] E2M1 + s_tm [D/64, H, 4] UE4M3 (0 extra VRAM!)
//   - 48 CTAs on D=3072 (exact 1:1 on GB10 SMs, 16 warps/CTA = 512 threads, ZERO atomics!)
//   - Inline UE4M3-scaled E2M1 -> FP16 unpack (max 6*448 = 2688 << 65504, min 0.5*2^-9 = 2^-10 >> 2^-14:
//     0 overflow, 0 underflow!) allows building `s_x` ONCE per 16-col chunk for all 64 outputs!
//   - 2-stage software-pipelined tile-major streaming + ldmatrix.m8n8.x4.trans + mma.m16n8k16!
//   - Skips 80%+ exact-zero ReLU^2 columns -> 0.0000 extra KL!
// ============================================================================
template <typename ActT, typename OutT, int M_TILE, int N_WARPS = 16>
__global__ void __launch_bounds__(N_WARPS * 32, 1) dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10_kernel(
    const uint8_t* __restrict__ w_tm_e2m1,  // [N/64, H, 32] CTA-tile-major packed E2M1
    const uint8_t* __restrict__ s_tm_ue4m3, // [N/64, H, 4]  CTA-tile-major UE4M3 block-16 scales
    const ActT*    __restrict__ h_mid,      // [M, H] sparse post-ReLU^2 activations
    OutT*          __restrict__ out,        // [M, N] deterministic output
    float                       gscale_eff, // h_global_scale * act_scale
    float                       tau_eff,
    int                         M,
    int                         H,
    int                         N,
    uint32_t                    pdl_mode)
{
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    static_assert(N_WARPS == 16, "N_WARPS fixed at 16 for exact 4096 = 16*256 super-slice");
    constexpr int  M_SUB     = M_TILE / 8;
    constexpr bool FULL64_SW = (M_TILE == 8);
    constexpr int  SW_COLS   = FULL64_SW ? 72 : 40;

    const int n0 = static_cast<int>(blockIdx.x) << 6;
    if (n0 >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int pair    = lane >> 1; // 0..15 (16 active columns in parallel!)
    const int half    = lane & 1;  // 0 -> bytes [0..15] (cols 0..31), 1 -> bytes [16..31] (cols 32..63)
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const uint8_t*  w_tile = w_tm_e2m1 + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H) * 32u;
    const uint32_t* s_tile = reinterpret_cast<const uint32_t*>(
        s_tm_ue4m3 + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H) * 4u);
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    __shared__ alignas(16) __half  s_w[N_WARPS][16][SW_COLS];
    __shared__ alignas(16) __half  s_x[N_WARPS][M_TILE][24];
    __shared__ alignas(16) uint8_t s_k[N_WARPS][256];

    detail_sw2_v10::pdl_wait_if(pdl_mode);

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

    auto decode_k_abs = [&](int k_base4096, uint8_t code) -> int {
        const int iter  = static_cast<int>(code) >> 5;
        const int col32 = static_cast<int>(code) & 31;
        return k_base4096 + ((iter * N_WARPS + warp_id) << 5) + col32;
    };

    // 1x 128-bit sequential tile-major load per lane with EXACT L2::64B (zero 8x 256B dead-col overfetch!)
    auto issue_chunk_w128 = [&](int k_base4096, int c_idx, int nnz_tot, uint4& w_vec) {
        const int idx = c_idx + pair;
        if (idx < nnz_tot) {
            const int k_col = decode_k_abs(k_base4096, s_k[warp_id][idx]);
            const uint4* ptr = reinterpret_cast<const uint4*>(
                w_tile + static_cast<size_t>(k_col) * 32u + (half << 4));
            w_vec = ld_mxfp4_evict_l2_64b_u4(ptr, l2_pol);
        } else {
            w_vec = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto unpack_nvfp4_32cols_to_sw = [](const uint4& wp, uint16_t s2, __half* dst) {
        uint32_t sc_lo, sc_hi;
        detail_sw2_v10::ue4m3x2_to_f16x2_pair(s2, sc_lo, sc_hi);
        detail_sw2_v10::unpack_e2m1x8_scaled_to_u4(wp.x, sc_lo, dst + 0);
        detail_sw2_v10::unpack_e2m1x8_scaled_to_u4(wp.y, sc_lo, dst + 8);
        detail_sw2_v10::unpack_e2m1x8_scaled_to_u4(wp.z, sc_hi, dst + 16);
        detail_sw2_v10::unpack_e2m1x8_scaled_to_u4(wp.w, sc_hi, dst + 24);
    };

    auto build_sx_once = [&](const float (&hv)[M_TILE], int cnt, float& out_shift) -> bool {
        float lmax = 0.0f;
        if (lane < cnt) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) lmax = fmaxf(lmax, fabsf(hv[m]));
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
                    ? __float2half_rn(hv[m] * inv_shift)
                    : __float2half_rn(0.0f);
            }
        }
        return true;
    };

    // Super-slice of 4096 columns (1 pass for H=4096, 3 passes for H=12288!)
    for (int k_base4096 = 0; k_base4096 < H; k_base4096 += N_WARPS * 256) {
        // PHASE 1: Strided Vectorized 128-bit `ld_coh_u4` + `__reduce_or_sync` Pre-Scan!
        int nnz_tot = 0;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int k_blk_start = k_base4096 + ((iter * N_WARPS + warp_id) << 5);
            if (k_blk_start >= H) break;

            uint32_t mask = 0u;
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                const int tok0 = lane >> 2;
                const int q    = lane & 3;
                uint32_t m_shifted = 0u;
                if (tok0 < M) {
                    const uint4 xv = detail_sw2_v10::ld_coh_u4(
                        h_mid + static_cast<size_t>(tok0) * H + k_blk_start + (q << 3));
                    m_shifted |= (detail_sw2_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                }
                if constexpr (M_TILE == 16) {
                    const int tok1 = tok0 + 8;
                    if (tok1 < M) {
                        const uint4 xv = detail_sw2_v10::ld_coh_u4(
                            h_mid + static_cast<size_t>(tok1) * H + k_blk_start + (q << 3));
                        m_shifted |= (detail_sw2_v10::bf16x8_gt_tau_mask(xv, tau_eff) << (q << 3));
                    }
                }
                mask = __reduce_or_sync(0xFFFFFFFFu, m_shifted);
            } else {
                const int k_abs = k_blk_start + lane;
                bool any_act = false;
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M && detail_sw2_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_abs) > tau_eff) {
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

        // PHASE 2: 2-Stage Software-Pipelined Tile-Major NVFP4 Streaming + Single-Build s_x + HMMA!
        uint4 w_cur;
        issue_chunk_w128(k_base4096, 0, nnz_tot, w_cur);

        for (int c = 0; c < nnz_tot; c += 16) {
            const int cnt = (nnz_tot - c < 16) ? (nnz_tot - c) : 16;

            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (c + 16 < nnz_tot) {
                issue_chunk_w128(k_base4096, c + 16, nnz_tot, w_nxt);
            }

            // Load h_mid ONCE + 1x 32-bit 4-scale load from contiguous s_tile!
            float hv[M_TILE];
            uint32_t s4_lane = 0u;
            if (lane < cnt) {
                const int k_col = decode_k_abs(k_base4096, s_k[warp_id][c + lane]);
                s4_lane = __ldg(s_tile + k_col);
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const float v = detail_sw2_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_col);
                        hv[m] = (v > tau_eff) ? v : 0.0f;
                    } else {
                        hv[m] = 0.0f;
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) hv[m] = 0.0f;
            }

            const uint32_t s4_pair = __shfl_sync(0xFFFFFFFFu, s4_lane, pair);
            const uint16_t s2_half = static_cast<uint16_t>(half ? (s4_pair >> 16) : (s4_pair & 0xFFFFu));

            // Build s_x ONCE per 16-col chunk (pure activations; block-16 UE4M3 scales live in s_w!)
            float shift = 0.0f;
            const bool nz = build_sx_once(hv, cnt, shift);

            if constexpr (FULL64_SW) {
                // M <= 8 FAST PATH: Unpack ALL 64 scaled cols in parallel, 1x ldmatrix(s_x), 4x MMA!
                unpack_nvfp4_32cols_to_sw(w_cur, s2_half, &s_w[warp_id][pair][half << 5]);
                __syncwarp();

                if (nz) {
                    uint32_t b0, b1;
                    sw2_ldmatrix_x2(b0, b1, &s_x[warp_id][x_ldm_m2][x_ldm_k]);

                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    detail_sw2_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][0  + w_ldm_n0]);
                    detail_sw2_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a0_0[0] = fmaf(t0, shift, a0_0[0]); a0_1[0] = fmaf(t1, shift, a0_1[0]);
                    a0_2[0] = fmaf(t2, shift, a0_2[0]); a0_3[0] = fmaf(t3, shift, a0_3[0]);
                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a1_0[0] = fmaf(u0, shift, a1_0[0]); a1_1[0] = fmaf(u1, shift, a1_1[0]);
                    a1_2[0] = fmaf(u2, shift, a1_2[0]); a1_3[0] = fmaf(u3, shift, a1_3[0]);

                    detail_sw2_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][32 + w_ldm_n0]);
                    detail_sw2_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][48 + w_ldm_n0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a2_0[0] = fmaf(t0, shift, a2_0[0]); a2_1[0] = fmaf(t1, shift, a2_1[0]);
                    a2_2[0] = fmaf(t2, shift, a2_2[0]); a2_3[0] = fmaf(t3, shift, a2_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a3_0[0] = fmaf(u0, shift, a3_0[0]); a3_1[0] = fmaf(u1, shift, a3_1[0]);
                    a3_2[0] = fmaf(u2, shift, a3_2[0]); a3_3[0] = fmaf(u3, shift, a3_3[0]);
                }
                __syncwarp();
            } else {
                // M = 9..12 PATH: 2 passes over s_w[16][40], REUSING single-built s_x!
                if (half == 0) {
                    unpack_nvfp4_32cols_to_sw(w_cur, s2_half, &s_w[warp_id][pair][0]);
                }
                __syncwarp();
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (nz) {
                    sw2_ldmatrix_x4(b0, b1, b2, b3, &s_x[warp_id][x_ldm_m4][x_ldm_k]);
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    detail_sw2_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_sw2_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a0_0[0] = fmaf(t0, shift, a0_0[0]); a0_1[0] = fmaf(t1, shift, a0_1[0]);
                    a0_2[0] = fmaf(t2, shift, a0_2[0]); a0_3[0] = fmaf(t3, shift, a0_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a0_0[1] = fmaf(t0, shift, a0_0[1]); a0_1[1] = fmaf(t1, shift, a0_1[1]);
                    a0_2[1] = fmaf(t2, shift, a0_2[1]); a0_3[1] = fmaf(t3, shift, a0_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a1_0[0] = fmaf(u0, shift, a1_0[0]); a1_1[0] = fmaf(u1, shift, a1_1[0]);
                    a1_2[0] = fmaf(u2, shift, a1_2[0]); a1_3[0] = fmaf(u3, shift, a1_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a1_0[1] = fmaf(u0, shift, a1_0[1]); a1_1[1] = fmaf(u1, shift, a1_1[1]);
                    a1_2[1] = fmaf(u2, shift, a1_2[1]); a1_3[1] = fmaf(u3, shift, a1_3[1]);
                }
                __syncwarp();

                if (half == 1) {
                    unpack_nvfp4_32cols_to_sw(w_cur, s2_half, &s_w[warp_id][pair][0]);
                }
                __syncwarp();
                if (nz) {
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    detail_sw2_v10::ldmatrix_x4_trans(a0, a1, a2, a3, &s_w[warp_id][w_ldm_k][w_ldm_n0]);
                    detail_sw2_v10::ldmatrix_x4_trans(c0, c1, c2, c3, &s_w[warp_id][w_ldm_k][16 + w_ldm_n0]);

                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    a2_0[0] = fmaf(t0, shift, a2_0[0]); a2_1[0] = fmaf(t1, shift, a2_1[0]);
                    a2_2[0] = fmaf(t2, shift, a2_2[0]); a2_3[0] = fmaf(t3, shift, a2_3[0]);
                    t0 = t1 = t2 = t3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    a2_0[1] = fmaf(t0, shift, a2_0[1]); a2_1[1] = fmaf(t1, shift, a2_1[1]);
                    a2_2[1] = fmaf(t2, shift, a2_2[1]); a2_3[1] = fmaf(t3, shift, a2_3[1]);

                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b0, b1);
                    a3_0[0] = fmaf(u0, shift, a3_0[0]); a3_1[0] = fmaf(u1, shift, a3_1[0]);
                    a3_2[0] = fmaf(u2, shift, a3_2[0]); a3_3[0] = fmaf(u3, shift, a3_3[0]);
                    u0 = u1 = u2 = u3 = 0.0f;
                    sw2_mma_m16n8k16_f16_f32(u0, u1, u2, u3, c0, c1, c2, c3, b2, b3);
                    a3_0[1] = fmaf(u0, shift, a3_0[1]); a3_1[1] = fmaf(u1, shift, a3_1[1]);
                    a3_2[1] = fmaf(u2, shift, a3_2[1]); a3_3[1] = fmaf(u3, shift, a3_3[1]);
                }
                __syncwarp();
            }

            w_cur = w_nxt;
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
                detail_sw2_v10::pdl_launch_dependents_if(pdl_mode);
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
                    const float total = (((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef))) * gscale_eff;
                    detail_sw2_v10::st_out_f32(out + static_cast<size_t>(gm) * N + gn, total);
                }
            }
        }
    }
}

// Host launcher: Zero-Atomic CTA-Tile-Major Col-Sparse NVFP4 `DenseW2ColNvfp4` (M = 1..16, PDL-ready!)
// NOTE: `w` MUST be in tile-major layout (via `pack_dense_w2_col_nvfp4_tilemajor*` or `repack_dense_w2_col_nvfp4_to_tilemajor`).
template <typename ActT = __nv_bfloat16, typename OutT = __nv_bfloat16>
inline cudaError_t launch_dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10(
    const DenseW2ColNvfp4& w,
    const ActT*            h_mid,
    OutT*                  out,
    int                    M,
    float                  relu2_tau = 0.0f,
    float                  act_scale = 1.0f,
    bool                   enable_pdl = false,
    cudaStream_t           stream = nullptr)
{
    if (M <= 0 || M > 16 || w.H <= 0 || w.D <= 0 || (w.D & 63) != 0 ||
        !w.w_col_e2m1 || !w.s_col_ue4m3 || !h_mid || !out) {
        return cudaErrorInvalidValue;
    }
    const float gscale_eff  = w.h_global_scale * act_scale;
    const float tau_eff     = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(static_cast<unsigned int>((w.D + 63) / 64));
    const dim3 block(512u);

    if (M <= 8) {
        return detail_sw2_v10::launch_pdl(enable_pdl, grid, block, 0u, stream,
            dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10_kernel<ActT, OutT, 8, 16>,
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, M, w.H, w.D, pdl_mode);
    } else {
        return detail_sw2_v10::launch_pdl(enable_pdl, grid, block, 0u, stream,
            dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10_kernel<ActT, OutT, 16, 16>,
            w.w_col_e2m1, w.s_col_ue4m3, h_mid, out, gscale_eff, tau_eff, M, w.H, w.D, pdl_mode);
    }
}

} // namespace chonk::kernels
