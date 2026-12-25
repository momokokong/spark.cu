#pragma once

// ============================================================================
// spark.cu v11-turbo (`FITQ-EoRA`) — Zero-Spill Blackwell `sm_121a` Engine
//   Unified Fractional Trellis (`2.0 / 2.5 / 3.0 / 3.5 bpw`, `g64`, Zero-LUT)
//   + Dual-Codec Dispatch (`CODEC_3INSTP_F16` vs `CODEC_FITQ_SYAV_I8` DP4A / TC)
//   + Three Architecture-Aware Geometry Kernel Families (0 Spills, SM121 PDL!):
//
//   Family A — Dense `2D 16x16` Hadamard `FITQ-EoRA`
//              (`GDP wqkv_gate`, `GDP wo` w/ SmoothQuant alpha=0.5, `Shared W1`,
//               `DSA wqkv/wo`, `Dense W1`):
//       * 1-pass PDL-overlapped `V_r @ (x * sq_scale)` + `x_perp` + `WHT-16` prep
//       * 192-CTA wave-aligned `2D 16x16` GEMM for M=1..16 (BOTH `3INST+` FP16x2
//         AND `FITQ SyAv/Q2` INT8x4 `DP4A` / `mma.m16n8k32.s8`!)
//       * Fused output `WHT-16` + `U_r @ z_eora` + optional `clamped_relu2`!
//
//   Family B — MoE `W1` 1D Right-WHT64 `FITQ-{2.0, 2.5, 3.0, 3.5}b` + EoRA-First EE
//       * Fixes ALL 3 `v10` bottlenecks:
//         (i)  1-pass PDL-overlapped `V_16 + Bent-WHT64` prep (kills 192x V16 reads!)
//         (ii) Coalesced `__ldg` `uint2` `S_g64` loads (kills 3x 2B sector thrash!)
//         (iii) Decode trellis weights ONCE across all `cnt` surviving tokens
//               (`TILE_R=128`, plus `mma.m16n8k16.f16` / `mma.m16n8k32.s8` TC for cnt>=5!)
//       * Optional `d_h_nz_mask` bitmask output for zero-overhead W2 block skipping!
//
//   Family C — 1D Left-Rotated Output-Axis (`Q_WHT64 W2`) Column-Sparse
//              (`MoE W2` D=768 & `Shared W2` D=3072, `2.0/2.5/3.0/3.5 bpw`):
//       * NEVER 2D-rotates `W2` and NEVER INT8-quantizes `ReLU^2` activations!
//       * Preserves 100% exact `clamped_relu2` column zero-skipping!
//       * 4-warp parallel cross-`sub` `kg4` compaction + dynamic `SPLIT_K=6`
//         + optional `d_h_nz_mask` + 4-col coalesced `uint4` burst streaming
//         + exact scalar FP32 `h_mid[k]` FMA + single epilogue `Q_WHT64^T`!
// ============================================================================

#include "v11_fitq_eora_format.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace spark_v11::fitq_kernels {

using namespace spark_v11::fitq_eora;

// ============================================================================
// 0. Low-Level Blackwell `sm_121a` Load, PDL, MMA, Reduction & WHT Primitives
// ============================================================================

__device__ __forceinline__ uint64_t v11_l2_evict_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void v11_pdl_wait(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl != 0u) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void v11_pdl_launch_dep(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t launch_pdl_v11(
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

// 128-bit streaming load WITHOUT L2::256B overfetch (for sparse MoE W1 & MoE W2!)
__device__ __forceinline__ uint4 v11_ld_evict_u4(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// 128-bit streaming load WITH L2::256B prefetch (for contiguous Dense Family A!)
__device__ __forceinline__ uint4 v11_ld_evict_u4_256b(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t v11_ld_evict_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint2 v11_ld_evict_u2(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 v11_ld_coh_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float v11_clamped_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ float v11_reduce4(float v) {
    const uint32_t m = 0xFu << (threadIdx.x & 28);
    v += __shfl_xor_sync(m, v, 2, 4);
    v += __shfl_xor_sync(m, v, 1, 4);
    return v;
}

__device__ __forceinline__ float v11_reduce8(float v) {
    const uint32_t m = 0xFFu << (threadIdx.x & 24);
    v += __shfl_xor_sync(m, v, 4, 8);
    v += __shfl_xor_sync(m, v, 2, 8);
    v += __shfl_xor_sync(m, v, 1, 8);
    return v;
}

__device__ __forceinline__ float v11_reduce32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float2 v11_fp8x2_to_f32x2(uint16_t raw2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

template <typename T>
__device__ __forceinline__ float v11_load_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, float>) {
        return *ptr;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(*ptr);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(*ptr);
    } else {
        return static_cast<float>(*ptr);
    }
}

template <typename T>
__device__ __forceinline__ void v11_store_f32(T* ptr, float v) {
    if constexpr (std::is_same_v<T, float>) {
        *ptr = v;
    } else if constexpr (std::is_same_v<T, __half>) {
        *ptr = __float2half_rn(v);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        *ptr = __float2bfloat16_rn(v);
    } else {
        *ptr = static_cast<T>(v);
    }
}

// Hardware Blackwell Tensor Core MMAs (`m16n8k16.f16` & `m16n8k32.s8`)
__device__ __forceinline__ void v11_mma_m16n8k16_f16(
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

__device__ __forceinline__ void v11_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Fast In-Register WHT-16, Forward Bent-WHT-64 (`H_64 * D_bent`), and Inverse Bent-WHT-64 (`D_bent * H_64`)
__device__ __forceinline__ float v11_wht16_warp_f32(float v, int lane16) {
    const uint32_t m16 = 0xFFFFu << (threadIdx.x & 16);
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        const float o = __shfl_xor_sync(m16, v, s, 16);
        v = ((lane16 & s) != 0) ? (o - v) : (v + o);
    }
    return v * 0.25f;
}

__device__ __forceinline__ void v11_wht64_bent_fwd_warp_f32(
    float& v0, float& v1, int wlane) {
    if ((kWht64BentSignMask >> wlane) & 1ULL)        v0 = -v0;
    if ((kWht64BentSignMask >> (wlane + 32)) & 1ULL) v1 = -v1;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        const bool hi = (wlane & s) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    const float a = v0, b = v1;
    v0 = (a + b) * 0.125f;
    v1 = (a - b) * 0.125f;
}

// Exact transpose/inverse Q_{WHT64}^T = D_bent * H_64!
__device__ __forceinline__ void v11_wht64_bent_inv_warp_f32(
    float& v0, float& v1, int wlane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        const bool hi = (wlane & s) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    const float a = v0, b = v1;
    v0 = (a + b) * 0.125f;
    v1 = (a - b) * 0.125f;
    if ((kWht64BentSignMask >> wlane) & 1ULL)        v0 = -v0;
    if ((kWht64BentSignMask >> (wlane + 32)) & 1ULL) v1 = -v1;
}

// ============================================================================
// 1. Device Zero-LUT Fractional Trellis Decoders (`2.0 / 2.5 / 3.0 / 3.5 bpw`)
//    0-Spill, 0.0-ULP Bit-Exact With `src/v11_fitq_eora_format.hpp` & Python!
// ============================================================================

__device__ __forceinline__ __half2 v11_3instp_decode_state16_h2(
    uint32_t state16, uint32_t lcg_b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t h = state16 * k3InstpLcgA + lcg_b;
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, 0x5250;" : "=r"(a) : "r"(h), "r"(k3InstpExpC));
    asm("prmt.b32 %0, %1, %2, 0x7371;" : "=r"(b) : "r"(h), "r"(k3InstpExpC));
    const __half2 x  = __hadd2(*reinterpret_cast<const __half2*>(&a),
                               *reinterpret_cast<const __half2*>(&b));
    const __half2 x2 = __hmul2(x, x);
    const uint32_t ap = (static_cast<uint32_t>(k3InstpCubicAlphaH16) << 16) | k3InstpCubicAlphaH16;
    const uint32_t op = (static_cast<uint32_t>(kFp16OneBits) << 16) | kFp16OneBits;
    const __half2 s  = __hfma2(*reinterpret_cast<const __half2*>(&ap), x2,
                               *reinterpret_cast<const __half2*>(&op));
    return __hmul2(x, s);
#else
    float lo, hi;
    v11_3instp_decode_state16_f32(state16, 0u, lo, hi);
    return __floats2half2_rn(lo, hi);
#endif
}

// Device-fast unpack of `s_g64` (optional 3-bit seed in LSBs -> 0.03 ops/weight!)
__device__ __forceinline__ void v11_unpack_s_g64_dev(
    uint16_t raw_s16, bool seeded_scale3, float& sc_f32, uint32_t& lcg_b) {
    if (seeded_scale3) {
        const uint32_t seed3 = static_cast<uint32_t>(raw_s16 & 7u);
        const uint16_t masked = static_cast<uint16_t>(raw_s16 & 0xFFF8u);
        sc_f32 = __half2float(*reinterpret_cast<const __half*>(&masked));
        lcg_b  = k3InstpLcgB + seed3 * k3InstpSeedStride;
    } else {
        sc_f32 = __half2float(*reinterpret_cast<const __half*>(&raw_s16));
        lcg_b  = k3InstpLcgB;
    }
}

// Direct-register 3INST+ state extraction for B_WORDS=4 (`2.0b`, 0 SMEM reads, matches v10!)
__device__ __forceinline__ uint32_t v11_3instp_state16_b4_reg(
    uint32_t cur_w, uint32_t prev_w, int p) {
    if (p == 0) return __funnelshift_r(prev_w, cur_w, 20u) & 0xFFFFu;
    if (p == 1) return __funnelshift_r(prev_w, cur_w, 24u) & 0xFFFFu;
    if (p == 2) return __funnelshift_r(prev_w, cur_w, 28u) & 0xFFFFu;
    if (p == 3) return cur_w & 0xFFFFu;
    if (p == 4) return (cur_w >> 4) & 0xFFFFu;
    if (p == 5) return (cur_w >> 8) & 0xFFFFu;
    if (p == 6) return (cur_w >> 12) & 0xFFFFu;
    return cur_w >> 16;
}

// Direct-register SyAv s8x4 decode for B_WORDS=4 (`2.0b`, 0 SMEM reads!)
__device__ __forceinline__ uint32_t v11_syav_s8x4_b4_reg(
    const uint4& q, int t) {
    const uint32_t w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
    uint32_t x;
    switch (t) {
        case  0: x = __funnelshift_l(w0, w3,  8u); break;
        case  1: x = __funnelshift_l(w0, w3, 16u); break;
        case  2: x = __funnelshift_l(w0, w3, 24u); break;
        case  3: x = w0; break;
        case  4: x = __funnelshift_l(w1, w0,  8u); break;
        case  5: x = __funnelshift_l(w1, w0, 16u); break;
        case  6: x = __funnelshift_l(w1, w0, 24u); break;
        case  7: x = w1; break;
        case  8: x = __funnelshift_l(w2, w1,  8u); break;
        case  9: x = __funnelshift_l(w2, w1, 16u); break;
        case 10: x = __funnelshift_l(w2, w1, 24u); break;
        case 11: x = w2; break;
        case 12: x = __funnelshift_l(w3, w2,  8u); break;
        case 13: x = __funnelshift_l(w3, w2, 16u); break;
        case 14: x = __funnelshift_l(w3, w2, 24u); break;
        default: x = w3; break;
    }
    return v11_fitq_syav_u8x4(x, t) ^ 0x80808080u;
}

// Compile-time state extraction from SMEM pointer `w_g64[0..B_WORDS-1]` (ZERO register spills!)
template <int B_WORDS>
__device__ __forceinline__ uint32_t v11_3instp_state16_smem(
    const uint32_t* __restrict__ w_g64, int t) {
    constexpr int TOTAL_BITS = 32 * B_WORDS;
    int bit_pos = (t + 1) * B_WORDS - 16;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int wi = bit_pos >> 5;
    const int bo = bit_pos & 31;
    if (bo <= 16) {
        return (w_g64[wi] >> bo) & 0xFFFFu;
    }
    const int wi_next = (wi + 1 == B_WORDS) ? 0 : (wi + 1);
    return __funnelshift_r(w_g64[wi], w_g64[wi_next], static_cast<uint32_t>(bo)) & 0xFFFFu;
}

// Compile-time FITQ SyAv/Q2 s8x4 decode from SMEM pointer `w_g64[0..B_WORDS-1]` (0 spills!)
template <int B_WORDS>
__device__ __forceinline__ uint32_t v11_syav_s8x4_smem(
    const uint32_t* __restrict__ w_g64, int t) {
    return v11_fitq_decode_step_s8x4<B_WORDS>(w_g64, t);
}

// Compile-time register-only 3INST+ state extraction (ZERO SMEM reads, ZERO dynamic index -> 0 spills!)
template <int B_WORDS, int T_STEP>
__device__ __forceinline__ uint32_t v11_3instp_state16_reg(const uint32_t (&w)[B_WORDS]) {
    constexpr int TOTAL_BITS = 32 * B_WORDS;
    constexpr int RAW_POS    = (T_STEP + 1) * B_WORDS - 16;
    constexpr int BIT_POS    = (RAW_POS < 0) ? (RAW_POS + TOTAL_BITS) : RAW_POS;
    constexpr int WI         = BIT_POS >> 5;
    constexpr int BO         = BIT_POS & 31;
    if constexpr (BO <= 16) {
        return (w[WI] >> BO) & 0xFFFFu;
    } else {
        constexpr int WI_NEXT = (WI + 1 == B_WORDS) ? 0 : (WI + 1);
        return __funnelshift_r(w[WI], w[WI_NEXT], static_cast<uint32_t>(BO)) & 0xFFFFu;
    }
}

// Compile-time register-only FITQ SyAv / Q2 signed int8x4 decode (ZERO SMEM reads, 0 spills!)
template <int B_WORDS, int T_STEP>
__device__ __forceinline__ uint32_t v11_syav_s8x4_reg(const uint32_t (&w)[B_WORDS]) {
    if constexpr (B_WORDS == 7) {
        constexpr int RAW_POS = (T_STEP + 1) * 6 - 24;
        constexpr int START   = (RAW_POS < 0) ? (RAW_POS + 96) : RAW_POS;
        constexpr int WI      = START >> 5;
        constexpr int BO      = START & 31;
        uint32_t w32;
        if constexpr (BO == 0) {
            w32 = w[WI];
        } else {
            constexpr int WI_NEXT = (WI + 1 == 3) ? 0 : (WI + 1);
            w32 = __funnelshift_l(w[WI_NEXT], w[WI], static_cast<uint32_t>(BO));
        }
        const uint32_t x24 = w32 >> 8;
        const uint32_t A   = x24 * v11_q2_k0(T_STEP);
        const uint32_t cv  = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv  = (w[3 + (T_STEP >> 2)] >> (2 * (T_STEP & 3))) & 0x03030303u;
        const uint32_t r   = cv + (fv << 2);
        return (r + kQ2AddBiasU32) ^ 0x80808080u;
    } else {
        constexpr int KS      = (B_WORDS == 4) ? 8 : ((B_WORDS == 5) ? 10 : 12);
        constexpr int B_BITS  = 16 * KS;
        constexpr int RAW_POS = (T_STEP + 1) * KS - 32;
        constexpr int START   = (RAW_POS < 0) ? (RAW_POS + B_BITS) : RAW_POS;
        constexpr int WI      = START >> 5;
        constexpr int BO      = START & 31;
        uint32_t x;
        if constexpr (BO == 0) {
            x = w[WI];
        } else {
            constexpr int WI_NEXT = (WI + 1 == B_WORDS) ? 0 : (WI + 1);
            x = __funnelshift_l(w[WI_NEXT], w[WI], static_cast<uint32_t>(BO));
        }
        return v11_fitq_syav_u8x4(x, T_STEP) ^ 0x80808080u;
    }
}

// Compile-time unrolled g64 3INST+ register dot against M_STATIC L1/L2-streaming FP16 vectors
template <int B_WORDS, int M_STATIC, int SUB = 0>
__device__ __forceinline__ void v11_dot_g64_3instp_stream(
    const uint32_t (&w)[B_WORDS],
    uint32_t lcg_b,
    const uint4* __restrict__ x_base_u4, // X_rot_h + g*64 as uint4*
    int k_u4_stride,
    int mc,
    __half2 (&d)[M_STATIC]) {
    constexpr int T0 = SUB * 4;
    const __half2 w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 0>(w), lcg_b);
    const __half2 w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 1>(w), lcg_b);
    const __half2 w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 2>(w), lcg_b);
    const __half2 w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 3>(w), lcg_b);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) {
            const uint4 xv = v11_ld_coh_u4(x_base_u4 + static_cast<size_t>(m) * k_u4_stride + SUB);
            d[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d[m]);
            d[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d[m]);
            d[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d[m]);
            d[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d[m]);
        }
    }
    if constexpr (SUB + 1 < 8) {
        v11_dot_g64_3instp_stream<B_WORDS, M_STATIC, SUB + 1>(w, lcg_b, x_base_u4, k_u4_stride, mc, d);
    }
}

// Compile-time unrolled g64 SyAv/Q2 register DP4A dot against M_STATIC L1/L2-streaming INT8 vectors
template <int B_WORDS, int M_STATIC, int SUB = 0>
__device__ __forceinline__ void v11_dot_g64_syav_stream(
    const uint32_t (&w)[B_WORDS],
    const uint4* __restrict__ x_base_u4, // X_rot_i8 + g*64 as uint4*
    int k_u4_stride,
    int mc,
    int32_t (&id)[M_STATIC]) {
    constexpr int T0 = SUB * 4;
    const int32_t ws0 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 0>(w));
    const int32_t ws1 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 1>(w));
    const int32_t ws2 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 2>(w));
    const int32_t ws3 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 3>(w));
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < mc) {
            const uint4 xv = v11_ld_coh_u4(x_base_u4 + static_cast<size_t>(m) * k_u4_stride + SUB);
            id[m] = __dp4a(ws0, static_cast<int32_t>(xv.x), id[m]);
            id[m] = __dp4a(ws1, static_cast<int32_t>(xv.y), id[m]);
            id[m] = __dp4a(ws2, static_cast<int32_t>(xv.z), id[m]);
            id[m] = __dp4a(ws3, static_cast<int32_t>(xv.w), id[m]);
        }
    }
    if constexpr (SUB + 1 < 4) {
        v11_dot_g64_syav_stream<B_WORDS, M_STATIC, SUB + 1>(w, x_base_u4, k_u4_stride, mc, id);
    }
}

// Single-token MoE W1 compile-time register dot (ZERO SMEM reads, minimal regs!)
template <int B_WORDS, int SUB = 0>
__device__ __forceinline__ void v11_dot_g64_3instp_t1_ptr(
    const uint32_t (&w)[B_WORDS],
    uint32_t lcg_b,
    const uint4* __restrict__ x_g_u4,
    __half2& d0) {
    constexpr int T0 = SUB * 4;
    const __half2 w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 0>(w), lcg_b);
    const __half2 w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 1>(w), lcg_b);
    const __half2 w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 2>(w), lcg_b);
    const __half2 w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_reg<B_WORDS, T0 + 3>(w), lcg_b);
    const uint4 xv = x_g_u4[SUB];
    d0 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d0);
    d0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d0);
    d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d0);
    d0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d0);
    if constexpr (SUB + 1 < 8) {
        v11_dot_g64_3instp_t1_ptr<B_WORDS, SUB + 1>(w, lcg_b, x_g_u4, d0);
    }
}

template <int B_WORDS, int SUB = 0>
__device__ __forceinline__ void v11_dot_g64_syav_t1_ptr(
    const uint32_t (&w)[B_WORDS],
    const uint4* __restrict__ x_g_u4,
    int32_t& id0) {
    constexpr int T0 = SUB * 4;
    const int32_t ws0 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 0>(w));
    const int32_t ws1 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 1>(w));
    const int32_t ws2 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 2>(w));
    const int32_t ws3 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, T0 + 3>(w));
    const uint4 xv = x_g_u4[SUB];
    id0 = __dp4a(ws0, static_cast<int32_t>(xv.x), id0);
    id0 = __dp4a(ws1, static_cast<int32_t>(xv.y), id0);
    id0 = __dp4a(ws2, static_cast<int32_t>(xv.z), id0);
    id0 = __dp4a(ws3, static_cast<int32_t>(xv.w), id0);
    if constexpr (SUB + 1 < 4) {
        v11_dot_g64_syav_t1_ptr<B_WORDS, SUB + 1>(w, x_g_u4, id0);
    }
}

// Unpack signed int8x4 -> 4 floats (used in W2 where ReLU^2 activations stay exact FP32!)
__device__ __forceinline__ void v11_s8x4_to_f32x4(
    uint32_t s8x4, float bias, float sc,
    float& f0, float& f1, float& f2, float& f3) {
    const int32_t v = static_cast<int32_t>(s8x4);
    const int32_t i0 = (v << 24) >> 24;
    const int32_t i1 = (v << 16) >> 24;
    const int32_t i2 = (v <<  8) >> 24;
    const int32_t i3 =  v        >> 24;
    f0 = (static_cast<float>(i0) + bias) * sc;
    f1 = (static_cast<float>(i1) + bias) * sc;
    f2 = (static_cast<float>(i2) + bias) * sc;
    f3 = (static_cast<float>(i3) + bias) * sc;
}

// Quantize 64 FP32 rotated activations into per-g64 symmetric INT8 + scale + exact FP32 sum
__device__ __forceinline__ void v11_quant_g64_to_i8_warp(
    float v0, float v1, int wlane,
    int8_t* __restrict__ dst_i8,
    float*  __restrict__ dst_sc,
    float*  __restrict__ dst_sum) {
    const float amax_lane = fmaxf(fabsf(v0), fabsf(v1));
    float amax = amax_lane;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    dst_i8[wlane]      = static_cast<int8_t>(q0);
    dst_i8[wlane + 32] = static_cast<int8_t>(q1);

    // Exact FP32 sum of quantized x_rot for SyAv `+1.64453125f` centre offset correction!
    const float sum_q = v11_reduce32(static_cast<float>(q0 + q1)) * sc;
    if (wlane == 0) {
        *dst_sc  = sc;
        *dst_sum = sum_q;
    }
}

// ============================================================================
// 2. FAMILY A — Dense `2D 16x16` Hadamard `FITQ-EoRA` (`GDP wqkv_gate`,
//    `GDP wo` w/ SmoothQuant alpha=0.5, `Shared W1`, `DSA`, `Dense W1`)
// ============================================================================

// Workspace for 1-pass PDL-overlapped Dense prologue (`< 256 KiB` even at M=16, K=3072!)
struct V11DensePrepBuffers {
    float*   z_eora;     // [M, R_max] FP32 (nullptr if R == 0)
    __half*  x_rot_h;    // [M, K]     FP16 WHT-16(x_perp)
    int8_t*  x_rot_i8;   // [M, K]     INT8 symmetric per-g64 WHT-16(x_perp)
    float*   x_rot_sc;   // [M, K/64]  FP32 per-g64 activation scales
    float*   x_rot_sum;  // [M, K/64]  FP32 per-g64 activation sums (for SyAv bias!)
};

// Prologue Stage 1: Compute `z_eora[m, r] = dot(V_r[r], x[m] * sq_scale)` reading `V_r` ONCE!
//   Wave 6A: Single-pass up to M<=8 with vectorized `uint4` loads on V_r (8x fewer loads, 0 spills!)
template <typename InT, int MAX_M>
__global__ void __launch_bounds__(256, 4) fitq_v11_dense_prep_z_kernel(
    const InT*    __restrict__ X_in,       // [M, K]
    const __half* __restrict__ sq_scale,   // [K] nullable SmoothQuant alpha=0.5 scale
    const __half* __restrict__ V_eora,     // [R, K] FP16 orthonormal basis
    float*        __restrict__ Z_eora,     // [M, R] FP32 output
    int M, int K, int R,
    uint32_t enable_pdl) {

    const int r = static_cast<int>(blockIdx.x);
    if (r >= R) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* v_u4  = reinterpret_cast<const uint4*>(V_eora + static_cast<size_t>(r) * K);
    const uint4* sq_u4 = (sq_scale != nullptr) ? reinterpret_cast<const uint4*>(sq_scale) : nullptr;
    const int k_u4 = K >> 3;
    __shared__ float s_wsum[8][8];

    // Process up to 8 tokens per pass (1 single pass over V_r for ALL decode/spec M <= 8!)
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = (M - m0 < 8) ? (M - m0) : 8;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int u = tid; u < k_u4; u += 256) {
            const uint4 vv = __ldg(v_u4 + u);
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
            float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
            float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
            if (sq_u4 != nullptr) {
                const uint4 sv = __ldg(sq_u4 + u);
                const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
                const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
                const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
                const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
                v0.x *= s0.x; v0.y *= s0.y; v1.x *= s1.x; v1.y *= s1.y;
                v2.x *= s2.x; v2.y *= s2.y; v3.x *= s3.x; v3.y *= s3.y;
            }
            const int k0 = u << 3;
            for (int j = 0; j < mc; ++j) {
                const InT* xm = X_in + static_cast<size_t>(m0 + j) * K + k0;
                float a = acc[j];
                if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
                    const uint4 xv = v11_ld_coh_u4(xm);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    a = fmaf(v0.x, x0.x, fmaf(v0.y, x0.y, fmaf(v1.x, x1.x, fmaf(v1.y, x1.y,
                        fmaf(v2.x, x2.x, fmaf(v2.y, x2.y, fmaf(v3.x, x3.x, fmaf(v3.y, x3.y, a))))))));
                } else if constexpr (std::is_same_v<InT, __half>) {
                    const uint4 xv = v11_ld_coh_u4(xm);
                    const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                    const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                    const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                    const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                    a = fmaf(v0.x, x0.x, fmaf(v0.y, x0.y, fmaf(v1.x, x1.x, fmaf(v1.y, x1.y,
                        fmaf(v2.x, x2.x, fmaf(v2.y, x2.y, fmaf(v3.x, x3.x, fmaf(v3.y, x3.y, a))))))));
                } else {
                    a = fmaf(v0.x, v11_load_f32(xm + 0), fmaf(v0.y, v11_load_f32(xm + 1), a));
                    a = fmaf(v1.x, v11_load_f32(xm + 2), fmaf(v1.y, v11_load_f32(xm + 3), a));
                    a = fmaf(v2.x, v11_load_f32(xm + 4), fmaf(v2.y, v11_load_f32(xm + 5), a));
                    a = fmaf(v3.x, v11_load_f32(xm + 6), fmaf(v3.y, v11_load_f32(xm + 7), a));
                }
                acc[j] = a;
            }
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                const float ws = v11_reduce32(acc[j]);
                if (lane == 0) s_wsum[j][warp] = ws;
            }
        }
        __syncthreads();
        if (warp < mc) {
            float t = (lane < 8) ? s_wsum[warp][lane] : 0.0f;
            t = v11_reduce8(t);
            if (lane == 0) Z_eora[static_cast<size_t>(m0 + warp) * R + r] = t;
        }
        __syncthreads();
    }
    if (tid == 0) v11_pdl_launch_dep(enable_pdl);
}

// Prologue Stage 2: Compute `x_perp = x*sq - V_r^T z_eora`, apply `WHT-16`, emit FP16 or INT8!
//   Wave 6A: Reads `V_eora` ONCE across up to 8 tokens (M x fewer V_r reads!), 0 spills!
template <typename InT, bool PROJECT_X_PERP>
__global__ void __launch_bounds__(128, 4) fitq_v11_dense_prep_xrot_kernel(
    const InT*    __restrict__ X_in,       // [M, K]
    const __half* __restrict__ sq_scale,   // [K] nullable
    const __half* __restrict__ V_eora,     // [R, K] nullable
    const float*  __restrict__ Z_eora,     // [M, R] nullable
    __half*       __restrict__ X_rot_h,    // [M, K] nullable
    int8_t*       __restrict__ X_rot_i8,   // [M, K] nullable
    float*        __restrict__ X_rot_sc,   // [M, K/64] nullable
    float*        __restrict__ X_rot_sum,  // [M, K/64] nullable
    int M, int K, int R,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);
    const int G    = K >> 6;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = static_cast<int>(blockIdx.x) * 4 + warp; // 4 g64 groups per CTA
    if (g >= G) return;

    const int k0 = (g << 6) + lane;
    const int k1 = k0 + 32;
    const float sq0 = (sq_scale != nullptr) ? __half2float(__ldg(sq_scale + k0)) : 1.0f;
    const float sq1 = (sq_scale != nullptr) ? __half2float(__ldg(sq_scale + k1)) : 1.0f;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = (M - m0 < 8) ? (M - m0) : 8;
        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                v0[j] = v11_load_f32(X_in + static_cast<size_t>(m0 + j) * K + k0) * sq0;
                v1[j] = v11_load_f32(X_in + static_cast<size_t>(m0 + j) * K + k1) * sq1;
            } else {
                v0[j] = 0.0f; v1[j] = 0.0f;
            }
        }

        if constexpr (PROJECT_X_PERP) {
            if (V_eora != nullptr && Z_eora != nullptr && R > 0) {
                for (int r = 0; r < R; ++r) {
                    const __half* vr = V_eora + static_cast<size_t>(r) * K;
                    const float vr0 = __half2float(__ldg(vr + k0));
                    const float vr1 = __half2float(__ldg(vr + k1));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < mc) {
                            const float zr = __ldg(Z_eora + static_cast<size_t>(m0 + j) * R + r);
                            v0[j] = fmaf(-vr0, zr, v0[j]);
                            v1[j] = fmaf(-vr1, zr, v1[j]);
                        }
                    }
                }
            }
        }

#pragma unroll 1
        for (int j = 0; j < mc; ++j) {
            const float r0 = v11_wht16_warp_f32(v0[j], lane & 15);
            const float r1 = v11_wht16_warp_f32(v1[j], lane & 15);
            const int m = m0 + j;
            if (X_rot_h != nullptr) {
                X_rot_h[static_cast<size_t>(m) * K + k0] = __float2half_rn(r0);
                X_rot_h[static_cast<size_t>(m) * K + k1] = __float2half_rn(r1);
            }
            if (X_rot_i8 != nullptr) {
                v11_quant_g64_to_i8_warp(
                    r0, r1, lane,
                    X_rot_i8 + static_cast<size_t>(m) * K + (g << 6),
                    X_rot_sc + static_cast<size_t>(m) * G + g,
                    X_rot_sum + static_cast<size_t>(m) * G + g);
            }
        }
    }
    if (tid == 0) v11_pdl_launch_dep(enable_pdl);
}

// Family A Epilogue Helper: Output `WHT-16` + Coalesced `uint4` `U_r @ z_eora` + optional `clamped_relu2`
template <typename OutT>
__device__ __forceinline__ void fitq_v11_dense_2d_epilogue_row16(
    float (&s_y16)[4][16],           // [mc, 16] rotated pre-WHT16 sums in SMEM
    int tile_row0, int mc, int m0, int N,
    const __half* __restrict__ U_eora,
    const float*  __restrict__ Z_eora,
    int R,
    OutT*         __restrict__ Y_out,
    bool apply_relu2, float clamp_scale, float out_scale,
    uint64_t l2_pol) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Coalesced 128-bit load of U_eora[row0..row0+15, 0..R-1] across ALL 128 threads (up to R=64!)
    __shared__ alignas(16) __half s_u_eora[16][64];
    const bool use_smem_u = (U_eora != nullptr && Z_eora != nullptr && R > 0 && R <= 64 && ((R & 7) == 0));
    if (use_smem_u) {
        const int r_u4 = R >> 3; // 4 for R=32, 6 for R=48, 8 for R=64
        const int tot = 16 * r_u4;
        for (int i = tid; i < tot; i += 128) {
            const int ri  = i / r_u4;
            const int u4i = i - ri * r_u4;
            const int gr  = tile_row0 + ri;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < N) {
                const uint4* src = reinterpret_cast<const uint4*>(U_eora + static_cast<size_t>(gr) * R);
                v = v11_ld_evict_u4_256b(src + u4i, l2_pol);
            }
            reinterpret_cast<uint4*>(s_u_eora[ri])[u4i] = v;
        }
        __syncthreads();
    }

    if (warp < mc && lane < 16) {
        const int row = tile_row0 + lane;
        float val = v11_wht16_warp_f32(s_y16[warp][lane], lane);
        if (row < N) {
            if (U_eora != nullptr && Z_eora != nullptr && R > 0) {
                const float* zm = Z_eora + static_cast<size_t>(m0 + warp) * R;
                if (use_smem_u) {
                    const __half* ur = s_u_eora[lane];
                    for (int r = 0; r < R; ++r) val = fmaf(__half2float(ur[r]), __ldg(zm + r), val);
                } else {
                    const __half* ur = U_eora + static_cast<size_t>(row) * R;
                    for (int r = 0; r < R; ++r) val = fmaf(__half2float(__ldg(ur + r)), __ldg(zm + r), val);
                }
            }
            if (apply_relu2) {
                val = v11_clamped_relu2(val, clamp_scale) * out_scale;
            }
            v11_store_f32(Y_out + static_cast<size_t>(m0 + warp) * N + row, val);
        }
    }
}

// Compile-time zero-bank-conflict branchless strided-32 SMEM extractors (`s_w[word_idx][lane]`)
template <int B_WORDS>
__device__ __forceinline__ uint32_t v11_3instp_state16_smem32(
    const uint32_t (*__restrict__ w_col)[32], int lane, int t) {
    constexpr int TOTAL_BITS = 32 * B_WORDS;
    int bit_pos = (t + 1) * B_WORDS - 16;
    bit_pos += (bit_pos < 0) ? TOTAL_BITS : 0;
    const int wi = bit_pos >> 5;
    const int bo = bit_pos & 31;
    const int wi_next = (wi + 1 < B_WORDS) ? (wi + 1) : 0;
    return __funnelshift_r(w_col[wi][lane], w_col[wi_next][lane], static_cast<uint32_t>(bo)) & 0xFFFFu;
}

template <int B_WORDS>
__device__ __forceinline__ uint32_t v11_syav_s8x4_smem32(
    const uint32_t (*__restrict__ w_col)[32], int lane, int t) {
    if constexpr (B_WORDS == 7) {
        int start = (t + 1) * 6 - 24;
        if (start < 0) start += 96;
        const int wi = start >> 5;
        const int bo = start & 31;
        uint32_t w32;
        if (bo == 0) {
            w32 = w_col[wi][lane];
        } else {
            const int wi_next = (wi + 1 == 3) ? 0 : (wi + 1);
            w32 = __funnelshift_l(w_col[wi_next][lane], w_col[wi][lane], static_cast<uint32_t>(bo));
        }
        const uint32_t x24 = w32 >> 8;
        const uint32_t A   = x24 * v11_q2_k0(t);
        const uint32_t cv  = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv  = (w_col[3 + (t >> 2)][lane] >> (2 * (t & 3))) & 0x03030303u;
        const uint32_t r   = cv + (fv << 2);
        return (r + kQ2AddBiasU32) ^ 0x80808080u;
    } else {
        constexpr int KS     = (B_WORDS == 4) ? 8 : ((B_WORDS == 5) ? 10 : 12);
        constexpr int B_BITS = 16 * KS;
        int start = (t + 1) * KS - 32;
        if (start < 0) start += B_BITS;
        const int wi = start >> 5;
        const int bo = start & 31;
        uint32_t x;
        if (bo == 0) {
            x = w_col[wi][lane];
        } else {
            const int wi_next = (wi + 1 == B_WORDS) ? 0 : (wi + 1);
            x = __funnelshift_l(w_col[wi_next][lane], w_col[wi][lane], static_cast<uint32_t>(bo));
        }
        return v11_fitq_syav_u8x4(x, t) ^ 0x80808080u;
    }
}

// ============================================================================
// Family A Wave-6A High-Occupancy 16-Row x 8-Group Full-Burst `stream_gemv` (0 Conflicts, 0 Spills!)
//   - 16 rows/CTA (exact 1 WHT-16 tile -> 1152 CTAs = 24 waves for GDP wqkv_gate, 192 for GDP wo!)
//   - Each K-step streams 8 consecutive g64 groups per row = 128B/160B/192B/224B CONTIGUOUS per row
//     (exact DRAM burst coalescing, 2x fewer K-iters & barriers, 0 L2::256B overfetch!)
//   - Warp `w` (0..3) owns groups `2*w` (`lane 0..15`) and `2*w+1` (`lane 16..31`) in 100% LOCKSTEP:
//       * Transposed SMEM `w[2][4*B_WORDS][32]` indexed by `[w*B_WORDS + wi][lane]` -> 0 BANK CONFLICTS!
//       * Coalesced `s_x` SMEM broadcast (16-way hw broadcast per half-warp, 0 global X loads in inner loop!)
//       * 2-stage `uint4` weight prefetch overlapping ALU + `<= 64-96` regs, `0 bytes` spill!
// ============================================================================
template <
    int  B_WORDS,
    int  M_STATIC,
    typename OutT,
    bool USE_DP4A      = false,
    bool SEEDED_SCALE3 = true>
__global__ void __launch_bounds__(128, (M_STATIC <= 1 ? 8 : (M_STATIC <= 5 ? 5 : 4))) fitq_v11_dense_2d_stream_gemv_kernel(
    const uint32_t* __restrict__ W_trellis, // [N, (K/64) * B_WORDS] uint32
    const uint16_t* __restrict__ S_g64,     // [N, K/64] FP16
    const __half*   __restrict__ U_eora,    // [N, R] nullable
    const float*    __restrict__ Z_eora,    // [M, R] nullable
    const __half*   __restrict__ X_rot_h,   // [M, K] FP16 (iff !USE_DP4A)
    const int8_t*   __restrict__ X_rot_i8,  // [M, K] INT8 (iff USE_DP4A)
    const float*    __restrict__ X_rot_sc,  // [M, K/64] FP32 (iff USE_DP4A)
    const float*    __restrict__ X_rot_sum, // [M, K/64] FP32 (iff USE_DP4A)
    OutT*           __restrict__ Y_out,     // [M, N]
    int M, int N, int K, int R,
    bool apply_relu2, float clamp_scale, float out_scale,
    uint32_t enable_pdl) {

    const int tile  = static_cast<int>(blockIdx.x);
    const int row0  = tile << 4; // 16 rows per CTA (exact 1 WHT-16 tile!)
    if (row0 >= N) return;

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int lane  = tid & 31;                      // 0..31 -> (half<<4) | row_l
    const int row_l = lane & 15;                     // 0..15
    const int half  = lane >> 4;                     // 0 (even g) or 1 (odd g)
    const int g_loc = (warp << 1) | half;            // 0..7
    const int g_row = row0 + row_l;
    const bool r_ok = (g_row < N);

    const int G            = K >> 6; // multiple of 4 (K % 256 == 0)
    const int row_stride_w = G * B_WORDS;
    const uint64_t l2_pol  = v11_l2_evict_policy();
    constexpr float kSyAvBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    // Precompute coalesced 128B..224B-per-row weight load mapping ONCE outside K-loop!
    //   16 rows x 8 groups = 16 * (2*B_WORDS) uint4 = 128, 160, 192, or 224 uint4!
    constexpr int ROW_U4 = 2 * B_WORDS; // 8, 10, 12, 14 contiguous uint4s per row!
    constexpr int TOT_U4 = 16 * ROW_U4;
    const int r0_ld   = tid / ROW_U4;
    const int u0_ld   = tid - r0_ld * ROW_U4;
    const int gr0_ld  = row0 + r0_ld;
    const bool ok0_ld = (gr0_ld < N);
    const uint32_t* wptr0 = ok0_ld ? (W_trellis + static_cast<size_t>(gr0_ld) * row_stride_w) : nullptr;

    const int idx1    = tid + 128;
    const bool has1   = (B_WORDS > 4) && (idx1 < TOT_U4);
    const int r1_ld   = has1 ? (idx1 / ROW_U4) : 0;
    const int u1_ld   = has1 ? (idx1 - r1_ld * ROW_U4) : 0;
    const int gr1_ld  = row0 + r1_ld;
    const bool ok1_ld = has1 && (gr1_ld < N);
    const uint32_t* wptr1 = ok1_ld ? (W_trellis + static_cast<size_t>(gr1_ld) * row_stride_w) : nullptr;

    // Scales: 16 rows x 8 groups = 128 uint16 -> exact 1 coalesced scale per thread!
    const int sr_ld   = tid >> 3; // 0..15
    const int sg_ld   = tid & 7;  // 0..7
    const bool sok_ld = ((row0 + sr_ld) < N);
    const uint16_t* sptr = sok_ld ? (S_g64 + static_cast<size_t>(row0 + sr_ld) * G + sg_ld) : nullptr;

    // Map each loaded word `(r_ld, word_in_8g)` -> transposed `w[buf][word_in_even_odd][lane_idx]`:
    //   group `gl = word / B_WORDS` (0..7) -> `w_slot = (gl >> 1) * B_WORDS + (word % B_WORDS)`,
    //   `lane_idx = ((gl & 1) << 4) | r_ld`!
    //   So during compute, lane `(half<<4)|row_l` in `warp` reads `w[buf][warp*B_WORDS + wi][lane]`
    //   with EXACT ZERO BANK CONFLICTS across all 32 lanes!
    auto store_u4_trans = [&](uint32_t (*dst_w)[32], int r_ld, int u_ld, const uint4& q) {
        const uint32_t vs[4] = {q.x, q.y, q.z, q.w};
        const int wbase = u_ld << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int widx = wbase + j;
            const int gl   = widx / B_WORDS;
            const int wi   = widx - gl * B_WORDS;
            const int wslot = (gl >> 1) * B_WORDS + wi;
            const int lidx  = ((gl & 1) << 4) | r_ld;
            dst_w[wslot][lidx] = vs[j];
        }
    };

    // Union SMEM: K-loop weights/scales/X shares with Epilogue U_eora (<= 14 KiB total!)
    __shared__ union {
        struct {
            alignas(16) uint32_t w[2][4 * B_WORDS][32];
            uint16_t sc[2][4][32]; // [buf][warp][(half<<4)|row_l]
            alignas(16) uint4    xh[2][8][USE_DP4A ? 1 : M_STATIC][USE_DP4A ? 1 : 8];
            alignas(16) uint4    xi[2][8][USE_DP4A ? M_STATIC : 1][USE_DP4A ? 4 : 1];
            float                xsc[2][8][USE_DP4A ? M_STATIC : 1];
            float                xsum[2][8][USE_DP4A ? M_STATIC : 1];
        } kloop;
        struct {
            alignas(16) __half u[16][64]; // 2,048 B
        } epi;
    } smem_u;
    __shared__ float s_y4[4][M_STATIC][16];

    auto prefetch_chunk = [&](int g_off, uint4& out0, uint4& out1, uint16_t& outs) {
        const int rem_g = G - g_off;
        const int max_u4 = (rem_g >= 8) ? ROW_U4 : B_WORDS;
        const int w_off = g_off * B_WORDS;
        out0 = (ok0_ld && u0_ld < max_u4)
            ? v11_ld_evict_u4_256b(reinterpret_cast<const uint4*>(wptr0 + w_off) + u0_ld, l2_pol)
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (B_WORDS > 4) {
            out1 = (ok1_ld && u1_ld < max_u4)
                ? v11_ld_evict_u4_256b(reinterpret_cast<const uint4*>(wptr1 + w_off) + u1_ld, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        outs = (sok_ld && sg_ld < rem_g) ? __ldg(sptr + g_off) : 0u;
    };

    // Stage-0 LPDDR5X weight & scale prefetch BEFORE `v11_pdl_wait`!
    uint4 pf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t pfs = 0u;
    prefetch_chunk(0, pf0, pf1, pfs);

    v11_pdl_wait(enable_pdl);

    const int k_xh_u4 = K >> 3;
    const int k_xi_u4 = K >> 4;
    const int sc_lidx = ((sg_ld & 1) << 4) | sr_ld;
    const int sc_w    = sg_ld >> 1;

    for (int m0 = 0; m0 < M; m0 += M_STATIC) {
        const int mc = (M - m0 < M_STATIC) ? (M - m0) : M_STATIC;

        if (m0 > 0) prefetch_chunk(0, pf0, pf1, pfs);

        float acc[M_STATIC];
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

        const uint4* xh_m0 = USE_DP4A ? nullptr
            : reinterpret_cast<const uint4*>(X_rot_h + static_cast<size_t>(m0) * K);
        const uint4* xi_m0 = USE_DP4A
            ? reinterpret_cast<const uint4*>(X_rot_i8 + static_cast<size_t>(m0) * K) : nullptr;

        int buf = 0;
        for (int g_base = 0; g_base < G; g_base += 8) {
            const int g_cnt = (G - g_base < 8) ? (G - g_base) : 8;

            // 1. Commit prefetched 128B..224B-per-row weights + coalesced X tile + 1 barrier!
            store_u4_trans(smem_u.kloop.w[buf], r0_ld, u0_ld, pf0);
            if constexpr (B_WORDS > 4) {
                if (has1) store_u4_trans(smem_u.kloop.w[buf], r1_ld, u1_ld, pf1);
            }
            smem_u.kloop.sc[buf][sc_w][sc_lidx] = pfs;

            if constexpr (!USE_DP4A) {
                const int xu4_per_m = g_cnt << 3; // 64 (or 32 on tail)
                const int tot_xu4 = mc * xu4_per_m;
                for (int i = tid; i < tot_xu4; i += 128) {
                    const int mj  = i / xu4_per_m;
                    const int idx = i - mj * xu4_per_m;
                    smem_u.kloop.xh[buf][idx >> 3][mj][idx & 7] =
                        v11_ld_coh_u4(xh_m0 + static_cast<size_t>(mj) * k_xh_u4 + (g_base << 3) + idx);
                }
            } else {
                const int xu4_per_m = g_cnt << 2; // 32 (or 16 on tail)
                const int tot_xu4 = mc * xu4_per_m;
                for (int i = tid; i < tot_xu4; i += 128) {
                    const int mj  = i / xu4_per_m;
                    const int idx = i - mj * xu4_per_m;
                    smem_u.kloop.xi[buf][idx >> 2][mj][idx & 3] =
                        v11_ld_coh_u4(xi_m0 + static_cast<size_t>(mj) * k_xi_u4 + (g_base << 2) + idx);
                }
                const int tot_s = mc * g_cnt;
                if (tid < tot_s) {
                    const int mj = tid / g_cnt;
                    const int gi = tid - mj * g_cnt;
                    const size_t sg_idx = static_cast<size_t>(m0 + mj) * G + g_base + gi;
                    smem_u.kloop.xsc[buf][gi][mj]  = X_rot_sc[sg_idx];
                    smem_u.kloop.xsum[buf][gi][mj] = X_rot_sum[sg_idx];
                }
            }
            __syncthreads();

            // 2. Issue Stage-(k+1) LPDDR5X prefetch BEFORE compute so DRAM fetch overlaps ALU!
            const int g_nxt = g_base + 8;
            if (g_nxt < G) prefetch_chunk(g_nxt, pf0, pf1, pfs);

            // 3. Zero-Bank-Conflict 16-Way Broadcast Compute (100% Lockstep!)
            if (r_ok && g_loc < g_cnt) {
                const uint32_t (*w_col)[32] = &smem_u.kloop.w[buf][warp * B_WORDS];
                const uint16_t s_cur = smem_u.kloop.sc[buf][warp][lane];

                if constexpr (!USE_DP4A) {
                    float sc_f;
                    uint32_t lcg_b;
                    v11_unpack_s_g64_dev(s_cur, SEEDED_SCALE3, sc_f, lcg_b);
                    __half2 d[M_STATIC];
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) d[m] = __float2half2_rn(0.0f);

                    if constexpr (B_WORDS == 4) {
                        const uint32_t rw0 = w_col[0][lane], rw1 = w_col[1][lane];
                        const uint32_t rw2 = w_col[2][lane], rw3 = w_col[3][lane];
#pragma unroll 1
                        for (int sub = 0; sub < 8; ++sub) {
                            const int wi = sub >> 1;
                            const int p0 = (sub & 1) << 2;
                            const uint32_t cw = (wi == 0) ? rw0 : ((wi == 1) ? rw1 : ((wi == 2) ? rw2 : rw3));
                            const uint32_t pw = (wi == 0) ? rw3 : ((wi == 1) ? rw0 : ((wi == 2) ? rw1 : rw2));
                            const __half2 w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 0), lcg_b);
                            const __half2 w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 1), lcg_b);
                            const __half2 w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 2), lcg_b);
                            const __half2 w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 3), lcg_b);
#pragma unroll
                            for (int m = 0; m < M_STATIC; ++m) {
                                if (m < mc) {
                                    const uint4 xv = smem_u.kloop.xh[buf][g_loc][m][sub];
                                    d[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d[m]);
                                    d[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d[m]);
                                    d[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d[m]);
                                    d[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d[m]);
                                }
                            }
                        }
                    } else {
#pragma unroll 1
                        for (int sub = 0; sub < 8; ++sub) {
                            const int t0 = sub << 2;
                            const __half2 w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem32<B_WORDS>(w_col, lane, t0 + 0), lcg_b);
                            const __half2 w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem32<B_WORDS>(w_col, lane, t0 + 1), lcg_b);
                            const __half2 w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem32<B_WORDS>(w_col, lane, t0 + 2), lcg_b);
                            const __half2 w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem32<B_WORDS>(w_col, lane, t0 + 3), lcg_b);
#pragma unroll
                            for (int m = 0; m < M_STATIC; ++m) {
                                if (m < mc) {
                                    const uint4 xv = smem_u.kloop.xh[buf][g_loc][m][sub];
                                    d[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d[m]);
                                    d[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d[m]);
                                    d[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d[m]);
                                    d[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d[m]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        if (m < mc) {
                            const float2 fv = __half22float2(d[m]);
                            acc[m] = fmaf(fv.x + fv.y, sc_f, acc[m]);
                        }
                    }
                } else {
                    const float w_sc = __half2float(*reinterpret_cast<const __half*>(&s_cur));
                    int32_t id[M_STATIC];
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) id[m] = 0;

#pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const int t0 = sub << 2;
                        const int32_t ws0 = static_cast<int32_t>(v11_syav_s8x4_smem32<B_WORDS>(w_col, lane, t0 + 0));
                        const int32_t ws1 = static_cast<int32_t>(v11_syav_s8x4_smem32<B_WORDS>(w_col, lane, t0 + 1));
                        const int32_t ws2 = static_cast<int32_t>(v11_syav_s8x4_smem32<B_WORDS>(w_col, lane, t0 + 2));
                        const int32_t ws3 = static_cast<int32_t>(v11_syav_s8x4_smem32<B_WORDS>(w_col, lane, t0 + 3));
#pragma unroll
                        for (int m = 0; m < M_STATIC; ++m) {
                            if (m < mc) {
                                const uint4 xv = smem_u.kloop.xi[buf][g_loc][m][sub];
                                id[m] = __dp4a(ws0, static_cast<int32_t>(xv.x), id[m]);
                                id[m] = __dp4a(ws1, static_cast<int32_t>(xv.y), id[m]);
                                id[m] = __dp4a(ws2, static_cast<int32_t>(xv.z), id[m]);
                                id[m] = __dp4a(ws3, static_cast<int32_t>(xv.w), id[m]);
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        if (m < mc) {
                            acc[m] = fmaf(static_cast<float>(id[m]) * smem_u.kloop.xsc[buf][g_loc][m], w_sc, acc[m]);
                            if constexpr (B_WORDS != 7) {
                                acc[m] = fmaf(kSyAvBias * w_sc, smem_u.kloop.xsum[buf][g_loc][m], acc[m]);
                            }
                        }
                    }
                }
            }
            buf ^= 1;
        }

        // Reduce even/odd halves in-warp (1 shuffle!) -> store 4 warp partials `s_y4[warp][m][row_l]`
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < mc) {
                const float v2 = acc[m] + __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
                if (half == 0) s_y4[warp][m][row_l] = v2;
            }
        }
        __syncthreads();

        // Epilogue: Coalesced 128-bit load of `U_eora[row0..row0+15, 0..R-1]` into union SMEM!
        const bool use_smem_u = (U_eora != nullptr && Z_eora != nullptr && R > 0 && R <= 64 && ((R & 7) == 0));
        if (use_smem_u) {
            const int r_u4 = R >> 3;
            const int tot = 16 * r_u4;
            for (int i = tid; i < tot; i += 128) {
                const int ri  = i / r_u4;
                const int u4i = i - ri * r_u4;
                const int gr  = row0 + ri;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const uint4* src = reinterpret_cast<const uint4*>(U_eora + static_cast<size_t>(gr) * R);
                    v = v11_ld_evict_u4_256b(src + u4i, l2_pol);
                }
                reinterpret_cast<uint4*>(smem_u.epi.u[ri])[u4i] = v;
            }
            __syncthreads();
        }

        // All 8 half-warps finalize up to 8 tokens in parallel (100% active at M=8!)
        const int tok_l = (warp << 1) | half;
        if (tok_l < mc) {
            const float sum4 = s_y4[0][tok_l][row_l] + s_y4[1][tok_l][row_l]
                             + s_y4[2][tok_l][row_l] + s_y4[3][tok_l][row_l];
            float val = v11_wht16_warp_f32(sum4, row_l);
            if (r_ok) {
                if (U_eora != nullptr && Z_eora != nullptr && R > 0) {
                    const float* zm = Z_eora + static_cast<size_t>(m0 + tok_l) * R;
                    if (use_smem_u) {
                        const __half* ur = smem_u.epi.u[row_l];
                        for (int r = 0; r < R; ++r) val = fmaf(__half2float(ur[r]), __ldg(zm + r), val);
                    } else {
                        const __half* ur = U_eora + static_cast<size_t>(g_row) * R;
                        for (int r = 0; r < R; ++r) val = fmaf(__half2float(__ldg(ur + r)), __ldg(zm + r), val);
                    }
                }
                if (apply_relu2) val = v11_clamped_relu2(val, clamp_scale) * out_scale;
                v11_store_f32(Y_out + static_cast<size_t>(m0 + tok_l) * N + g_row, val);
            }
        }
        if (m0 + M_STATIC < M) __syncthreads();
    }
    if (tid == 0) v11_pdl_launch_dep(enable_pdl);
}

// Family A Kernel 1: `CODEC_3INSTP_F16` (`L=16, V=2, B_WORDS in {4,5,6,7}`, exact FP16x2!)
//   192 CTAs x 128 threads, 16 rows/tile, 100%-coalesced 128-bit super-block loads, 0 spills!
template <int B_WORDS, typename OutT, bool SEEDED_SCALE3 = true>
__global__ void __launch_bounds__(128, 4) fitq_v11_dense_2d_3instp_kernel(
    const uint32_t* __restrict__ W_trellis, // [N, (K/64) * B_WORDS] uint32
    const uint16_t* __restrict__ S_g64,     // [N, K/64] FP16 (optional seed3 in bits 0..2)
    const __half*   __restrict__ U_eora,    // [N, R] nullable
    const float*    __restrict__ Z_eora,    // [M, R] nullable
    const __half*   __restrict__ X_rot_h,   // [M, K] FP16 WHT-16(x_perp)
    OutT*           __restrict__ Y_out,     // [M, N]
    int M, int N, int K, int R,
    bool apply_relu2, float clamp_scale, float out_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int row_l = tid >> 3;                      // 0..15 (16 rows per tile!)
    const int col_l = tid & 7;                       // 0..7  (4 groups x 2 halves/group!)
    const int g_loc = col_l >> 1;                    // 0..3
    const int half  = col_l & 1;                     // 0 (steps 0..15) or 1 (steps 16..31)

    const int G = K >> 6;                            // K / 64 (multiple of 4: 12, 24, 48...)
    const int row_stride_w = G * B_WORDS;
    const uint64_t l2_pol = v11_l2_evict_policy();

    // SMEM: 16 rows x 4 groups x B_WORDS u32 (<= 1,792 B) + scales (128 B) + X tile (2,048 B)
    __shared__ alignas(16) uint32_t s_w[16][4 * B_WORDS];
    __shared__ uint16_t s_sc[16][4];
    __shared__ alignas(16) uint4 s_x[4][4][8]; // [mc<=4][g_loc 0..3][8 uint4 = 64 FP16]
    __shared__ float s_y16[4][16];

    const int n_tiles = (N + 15) >> 4;
    for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = tile << 4;

        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mc = (M - m0 < 4) ? (M - m0) : 4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (int g_base = 0; g_base < G; g_base += 4) {
                // 1. Coalesced 128-bit load of 16 rows x 4 groups (= 16 * B_WORDS uint4!)
                constexpr int TOTAL_WU4 = 16 * B_WORDS;
                for (int i = tid; i < TOTAL_WU4; i += 128) {
                    const int r_i  = i / B_WORDS;
                    const int u4_i = i - r_i * B_WORDS;
                    const int gr   = row0 + r_i;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (gr < N) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            W_trellis + static_cast<size_t>(gr) * row_stride_w + g_base * B_WORDS);
                        v = v11_ld_evict_u4_256b(src + u4_i, l2_pol);
                    }
                    reinterpret_cast<uint4*>(s_w[r_i])[u4_i] = v;
                }
                // Coalesced load of 16 x 4 scales (`64` uint16 = 16 uint2!)
                if (tid < 64) {
                    const int r_i = tid >> 2;
                    const int g_i = tid & 3;
                    const int gr  = row0 + r_i;
                    s_sc[r_i][g_i] = (gr < N)
                        ? __ldg(S_g64 + static_cast<size_t>(gr) * G + g_base + g_i) : 0u;
                }
                // Coalesced 128-bit load of `mc x 256` FP16 activations (`mc * 32` uint4!)
                const int tot_xu4 = mc << 5;
                for (int i = tid; i < tot_xu4; i += 128) {
                    const int mj  = i >> 5;
                    const int idx = i & 31;
                    const int gi  = idx >> 3;
                    const int sub = idx & 7;
                    const uint4* xs = reinterpret_cast<const uint4*>(
                        X_rot_h + static_cast<size_t>(m0 + mj) * K + (g_base << 6));
                    s_x[mj][gi][sub] = v11_ld_coh_u4(xs + idx);
                }
                __syncthreads();

                // 2. Decode 16 pairs (32 weights) ONCE and dot against all `mc` tokens!
                float sc_f;
                uint32_t lcg_b;
                v11_unpack_s_g64_dev(s_sc[row_l][g_loc], SEEDED_SCALE3, sc_f, lcg_b);
                const uint32_t* w_g = &s_w[row_l][g_loc * B_WORDS];

                __half2 d0 = __float2half2_rn(0.0f);
                __half2 d1 = __float2half2_rn(0.0f);
                __half2 d2 = __float2half2_rn(0.0f);
                __half2 d3 = __float2half2_rn(0.0f);
                const int t_start = half << 4;
                const int sub_base = half << 2;

#pragma unroll 4
                for (int sub = 0; sub < 4; ++sub) {
                    const int t0 = t_start + (sub << 2);
                    const __half2 w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, t0 + 0), lcg_b);
                    const __half2 w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, t0 + 1), lcg_b);
                    const __half2 w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, t0 + 2), lcg_b);
                    const __half2 w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, t0 + 3), lcg_b);

                    const int sx = sub_base + sub;
                    {
                        const uint4 xv = s_x[0][g_loc][sx];
                        d0 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d0);
                        d0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d0);
                        d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d0);
                        d0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d0);
                    }
                    if (mc >= 2) {
                        const uint4 xv = s_x[1][g_loc][sx];
                        d1 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d1);
                        d1 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d1);
                        d1 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d1);
                        d1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d1);
                    }
                    if (mc >= 3) {
                        const uint4 xv = s_x[2][g_loc][sx];
                        d2 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d2);
                        d2 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d2);
                        d2 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d2);
                        d2 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d2);
                    }
                    if (mc >= 4) {
                        const uint4 xv = s_x[3][g_loc][sx];
                        d3 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d3);
                        d3 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d3);
                        d3 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d3);
                        d3 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d3);
                    }
                }
                const float2 f0 = __half22float2(d0); acc0 = fmaf(f0.x + f0.y, sc_f, acc0);
                if (mc >= 2) { const float2 f1 = __half22float2(d1); acc1 = fmaf(f1.x + f1.y, sc_f, acc1); }
                if (mc >= 3) { const float2 f2 = __half22float2(d2); acc2 = fmaf(f2.x + f2.y, sc_f, acc2); }
                if (mc >= 4) { const float2 f3 = __half22float2(d3); acc3 = fmaf(f3.x + f3.y, sc_f, acc3); }
                __syncthreads();
            }

            // Reduce 8 lanes/row -> s_y16[0..mc-1][row_l]
            acc0 = v11_reduce8(acc0);
            if (mc >= 2) acc1 = v11_reduce8(acc1);
            if (mc >= 3) acc2 = v11_reduce8(acc2);
            if (mc >= 4) acc3 = v11_reduce8(acc3);
            if (col_l == 0) {
                s_y16[0][row_l] = acc0;
                if (mc >= 2) s_y16[1][row_l] = acc1;
                if (mc >= 3) s_y16[2][row_l] = acc2;
                if (mc >= 4) s_y16[3][row_l] = acc3;
            }
            __syncthreads();

            fitq_v11_dense_2d_epilogue_row16<OutT>(
                s_y16, row0, mc, m0, N, U_eora, Z_eora, R, Y_out,
                apply_relu2, clamp_scale, out_scale, l2_pol);
            __syncthreads();
        }
    }
}

// Family A Kernel 2: `CODEC_FITQ_SYAV_I8` (`V=4` `INT8x4` `DP4A` for M=1..4!)
//   Double-buffered SMEM (1 barrier / 4 groups!), L2::256B streaming, vectorized U_eora, 0 spills!
template <int B_WORDS, typename OutT>
__global__ void __launch_bounds__(128, 4) fitq_v11_dense_2d_dp4a_kernel(
    const uint32_t* __restrict__ W_trellis, // [N, (K/64) * B_WORDS] uint32
    const uint16_t* __restrict__ S_g64,     // [N, K/64] FP16
    const __half*   __restrict__ U_eora,    // [N, R] nullable
    const float*    __restrict__ Z_eora,    // [M, R] nullable
    const int8_t*   __restrict__ X_rot_i8,  // [M, K] INT8
    const float*    __restrict__ X_rot_sc,  // [M, K/64] FP32
    const float*    __restrict__ X_rot_sum, // [M, K/64] FP32
    OutT*           __restrict__ Y_out,     // [M, N]
    int M, int N, int K, int R,
    bool apply_relu2, float clamp_scale, float out_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const int tid   = static_cast<int>(threadIdx.x);
    const int row_l = tid >> 3;       // 0..15
    const int col_l = tid & 7;        // 0..7
    const int g_loc = col_l >> 1;     // 0..3
    const int half  = col_l & 1;      // 0 (steps 0..7) or 1 (steps 8..15)
    constexpr float kBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    const int G = K >> 6;
    const int row_stride_w = G * B_WORDS;
    const uint64_t l2_pol = v11_l2_evict_policy();

    // Double-buffered SMEM -> 1 single `__syncthreads()` per 4-group super-block!
    __shared__ alignas(16) uint32_t s_w[2][16][4 * B_WORDS];
    __shared__ uint16_t s_sc[2][16][4];
    __shared__ alignas(16) uint32_t s_xi8[2][4][4][16];
    __shared__ float s_xsc[2][4][4];
    __shared__ float s_xsum[2][4][4];
    __shared__ float s_y16[4][16];

    const int n_tiles = (N + 15) >> 4;
    const int mc = (M < 4) ? M : 4;

    for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = tile << 4;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        int buf = 0;
        for (int g_base = 0; g_base < G; g_base += 4) {
            constexpr int TOTAL_WU4 = 16 * B_WORDS;
            for (int i = tid; i < TOTAL_WU4; i += 128) {
                const int r_i  = i / B_WORDS;
                const int u4_i = i - r_i * B_WORDS;
                const int gr   = row0 + r_i;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        W_trellis + static_cast<size_t>(gr) * row_stride_w + g_base * B_WORDS);
                    v = v11_ld_evict_u4_256b(src + u4_i, l2_pol);
                }
                reinterpret_cast<uint4*>(s_w[buf][r_i])[u4_i] = v;
            }
            if (tid < 64) {
                const int r_i = tid >> 2;
                const int g_i = tid & 3;
                const int gr  = row0 + r_i;
                s_sc[buf][r_i][g_i] = (gr < N)
                    ? __ldg(S_g64 + static_cast<size_t>(gr) * G + g_base + g_i) : 0u;
            }
            const int tot_xu4 = mc << 4;
            for (int i = tid; i < tot_xu4; i += 128) {
                const int mj  = i >> 4;
                const int idx = i & 15;
                const int gi  = idx >> 2;
                const int sub = idx & 3;
                const uint4* xs = reinterpret_cast<const uint4*>(
                    X_rot_i8 + static_cast<size_t>(mj) * K + (g_base << 6));
                reinterpret_cast<uint4*>(s_xi8[buf][mj][gi])[sub] = v11_ld_coh_u4(xs + idx);
            }
            if (tid < mc * 4) {
                const int mj = tid >> 2;
                const int gi = tid & 3;
                s_xsc[buf][mj][gi]  = X_rot_sc[static_cast<size_t>(mj) * G + g_base + gi];
                s_xsum[buf][mj][gi] = X_rot_sum[static_cast<size_t>(mj) * G + g_base + gi];
            }
            __syncthreads();

            const uint16_t raw_s = s_sc[buf][row_l][g_loc];
            const float w_sc = __half2float(*reinterpret_cast<const __half*>(&raw_s));
            const uint32_t* w_g = &s_w[buf][row_l][g_loc * B_WORDS];
            const int t_base = half << 3;

            int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int t = t_base + s;
                const int32_t ws = static_cast<int32_t>(v11_syav_s8x4_smem<B_WORDS>(w_g, t));
                id0 = __dp4a(ws, static_cast<int32_t>(s_xi8[buf][0][g_loc][t]), id0);
                if (mc >= 2) id1 = __dp4a(ws, static_cast<int32_t>(s_xi8[buf][1][g_loc][t]), id1);
                if (mc >= 3) id2 = __dp4a(ws, static_cast<int32_t>(s_xi8[buf][2][g_loc][t]), id2);
                if (mc >= 4) id3 = __dp4a(ws, static_cast<int32_t>(s_xi8[buf][3][g_loc][t]), id3);
            }

            acc0 = fmaf(static_cast<float>(id0) * s_xsc[buf][0][g_loc], w_sc, acc0);
            if (mc >= 2) acc1 = fmaf(static_cast<float>(id1) * s_xsc[buf][1][g_loc], w_sc, acc1);
            if (mc >= 3) acc2 = fmaf(static_cast<float>(id2) * s_xsc[buf][2][g_loc], w_sc, acc2);
            if (mc >= 4) acc3 = fmaf(static_cast<float>(id3) * s_xsc[buf][3][g_loc], w_sc, acc3);

            if constexpr (B_WORDS != 7) {
                if (half == 0) {
                    const float bw = kBias * w_sc;
                    acc0 = fmaf(bw, s_xsum[buf][0][g_loc], acc0);
                    if (mc >= 2) acc1 = fmaf(bw, s_xsum[buf][1][g_loc], acc1);
                    if (mc >= 3) acc2 = fmaf(bw, s_xsum[buf][2][g_loc], acc2);
                    if (mc >= 4) acc3 = fmaf(bw, s_xsum[buf][3][g_loc], acc3);
                }
            }
            buf ^= 1;
        }

        acc0 = v11_reduce8(acc0);
        if (mc >= 2) acc1 = v11_reduce8(acc1);
        if (mc >= 3) acc2 = v11_reduce8(acc2);
        if (mc >= 4) acc3 = v11_reduce8(acc3);
        if (col_l == 0) {
            s_y16[0][row_l] = acc0;
            if (mc >= 2) s_y16[1][row_l] = acc1;
            if (mc >= 3) s_y16[2][row_l] = acc2;
            if (mc >= 4) s_y16[3][row_l] = acc3;
        }
        __syncthreads();

        fitq_v11_dense_2d_epilogue_row16<OutT>(
            s_y16, row0, mc, 0, N, U_eora, Z_eora, R, Y_out,
            apply_relu2, clamp_scale, out_scale, l2_pol);
        __syncthreads();
    }
}

// Family A Kernel 3: `CODEC_FITQ_SYAV_I8` Blackwell `mma.m16n8k32.s8` TC (SINGLE-PASS M=1..16!!)
//   Reads `W_trellis` ONCE across ALL M <= 16 tokens (1 or 2 8-token MMA accumulators),
//   double-buffered SMEM (1 barrier / 4 groups!), vectorized uint4 U_eora epilogue, 0 spills!
template <int B_WORDS, typename OutT, bool TWO_M8 = false>
__global__ void __launch_bounds__(128, 4) fitq_v11_dense_2d_mma_s8_kernel(
    const uint32_t* __restrict__ W_trellis, // [N, (K/64) * B_WORDS] uint32
    const uint16_t* __restrict__ S_g64,     // [N, K/64] FP16
    const __half*   __restrict__ U_eora,    // [N, R] nullable
    const float*    __restrict__ Z_eora,    // [M, R] nullable
    const int8_t*   __restrict__ X_rot_i8,  // [M, K] INT8
    const float*    __restrict__ X_rot_sc,  // [M, K/64] FP32
    const float*    __restrict__ X_rot_sum, // [M, K/64] FP32
    OutT*           __restrict__ Y_out,     // [M, N]
    int M, int N, int K, int R,
    bool apply_relu2, float clamp_scale, float out_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    constexpr int MAX_TOK = TWO_M8 ? 16 : 8;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;   // 0..3 -> owns g_loc = warp!
    const int lane  = tid & 31;
    const int grp   = lane >> 2;  // 0..7  (MMA rows: grp and grp+8)
    const int t4    = lane & 3;   // 0..3  (MMA k4-step: t4 and t4+4; cols: t4*2, t4*2+1)
    constexpr float kBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    const int G = K >> 6;
    const int row_stride_w = G * B_WORDS;
    const uint64_t l2_pol = v11_l2_evict_policy();

    // Double-buffered weight/scale/X SMEM -> 1 single `__syncthreads()` per 4-group super-block!
    __shared__ alignas(16) uint32_t s_w[2][16][4 * B_WORDS];
    __shared__ uint16_t s_sc[2][16][4];
    __shared__ alignas(16) uint32_t s_xi8[2][MAX_TOK][4][16]; // 4 KiB (M<=8) or 8 KiB (M<=16)
    __shared__ float s_xsc[2][MAX_TOK][4];
    __shared__ float s_xsum[2][MAX_TOK][4];
    __shared__ float s_wpart[4][MAX_TOK][16]; // 2 KiB (M<=8) or 4 KiB (M<=16)

    const int n_tiles = (N + 15) >> 4;
    const int mc = (M < MAX_TOK) ? M : MAX_TOK;

    for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = tile << 4;
        float fa0 = 0.0f, fa1 = 0.0f, fa2 = 0.0f, fa3 = 0.0f;
        float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f, fb3 = 0.0f;

        int buf = 0;
        for (int g_base = 0; g_base < G; g_base += 4) {
            constexpr int TOTAL_WU4 = 16 * B_WORDS;
            for (int i = tid; i < TOTAL_WU4; i += 128) {
                const int r_i  = i / B_WORDS;
                const int u4_i = i - r_i * B_WORDS;
                const int gr   = row0 + r_i;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        W_trellis + static_cast<size_t>(gr) * row_stride_w + g_base * B_WORDS);
                    v = v11_ld_evict_u4_256b(src + u4_i, l2_pol);
                }
                reinterpret_cast<uint4*>(s_w[buf][r_i])[u4_i] = v;
            }
            if (tid < 64) {
                const int r_i = tid >> 2;
                const int g_i = tid & 3;
                const int gr  = row0 + r_i;
                s_sc[buf][r_i][g_i] = (gr < N)
                    ? __ldg(S_g64 + static_cast<size_t>(gr) * G + g_base + g_i) : 0u;
            }
            const int tot_xu4 = mc << 4;
            for (int i = tid; i < tot_xu4; i += 128) {
                const int mj  = i >> 4;
                const int idx = i & 15;
                const int gi  = idx >> 2;
                const int sub = idx & 3;
                const uint4* xs = reinterpret_cast<const uint4*>(
                    X_rot_i8 + static_cast<size_t>(mj) * K + (g_base << 6));
                reinterpret_cast<uint4*>(s_xi8[buf][mj][gi])[sub] = v11_ld_coh_u4(xs + idx);
            }
            for (int i = tid; i < MAX_TOK * 4; i += 128) {
                const int mj = i >> 2;
                const int gi = i & 3;
                s_xsc[buf][mj][gi]  = (mj < mc) ? X_rot_sc[static_cast<size_t>(mj) * G + g_base + gi] : 0.0f;
                s_xsum[buf][mj][gi] = (mj < mc) ? X_rot_sum[static_cast<size_t>(mj) * G + g_base + gi] : 0.0f;
            }
            __syncthreads();

            const uint32_t* w_lo = &s_w[buf][grp][warp * B_WORDS];
            const uint32_t* w_hi = &s_w[buf][grp + 8][warp * B_WORDS];

            int32_t da0 = 0, da1 = 0, da2 = 0, da3 = 0;
            int32_t db0 = 0, db1 = 0, db2 = 0, db3 = 0;

            // Decode weights ONCE for BOTH [0..7] and [8..15] token tiles!
            {
                const uint32_t a0 = v11_syav_s8x4_smem<B_WORDS>(w_lo, t4);
                const uint32_t a1 = v11_syav_s8x4_smem<B_WORDS>(w_hi, t4);
                const uint32_t a2 = v11_syav_s8x4_smem<B_WORDS>(w_lo, t4 + 4);
                const uint32_t a3 = v11_syav_s8x4_smem<B_WORDS>(w_hi, t4 + 4);
                v11_mma_m16n8k32_s8(da0, da1, da2, da3, a0, a1, a2, a3,
                                    s_xi8[buf][grp][warp][t4], s_xi8[buf][grp][warp][t4 + 4]);
                if constexpr (TWO_M8) {
                    v11_mma_m16n8k32_s8(db0, db1, db2, db3, a0, a1, a2, a3,
                                        s_xi8[buf][grp + 8][warp][t4], s_xi8[buf][grp + 8][warp][t4 + 4]);
                }
            }
            {
                const uint32_t a0 = v11_syav_s8x4_smem<B_WORDS>(w_lo, t4 + 8);
                const uint32_t a1 = v11_syav_s8x4_smem<B_WORDS>(w_hi, t4 + 8);
                const uint32_t a2 = v11_syav_s8x4_smem<B_WORDS>(w_lo, t4 + 12);
                const uint32_t a3 = v11_syav_s8x4_smem<B_WORDS>(w_hi, t4 + 12);
                v11_mma_m16n8k32_s8(da0, da1, da2, da3, a0, a1, a2, a3,
                                    s_xi8[buf][grp][warp][t4 + 8], s_xi8[buf][grp][warp][t4 + 12]);
                if constexpr (TWO_M8) {
                    v11_mma_m16n8k32_s8(db0, db1, db2, db3, a0, a1, a2, a3,
                                        s_xi8[buf][grp + 8][warp][t4 + 8], s_xi8[buf][grp + 8][warp][t4 + 12]);
                }
            }

            const uint16_t rs_lo = s_sc[buf][grp][warp];
            const uint16_t rs_hi = s_sc[buf][grp + 8][warp];
            const float wsc_lo = __half2float(*reinterpret_cast<const __half*>(&rs_lo));
            const float wsc_hi = __half2float(*reinterpret_cast<const __half*>(&rs_hi));
            const int c0 = t4 << 1;
            const int c1 = c0 + 1;

            fa0 = fmaf(static_cast<float>(da0) * s_xsc[buf][c0][warp], wsc_lo, fa0);
            fa1 = fmaf(static_cast<float>(da1) * s_xsc[buf][c1][warp], wsc_lo, fa1);
            fa2 = fmaf(static_cast<float>(da2) * s_xsc[buf][c0][warp], wsc_hi, fa2);
            fa3 = fmaf(static_cast<float>(da3) * s_xsc[buf][c1][warp], wsc_hi, fa3);
            if constexpr (B_WORDS != 7) {
                const float xs0 = s_xsum[buf][c0][warp] * kBias;
                const float xs1 = s_xsum[buf][c1][warp] * kBias;
                fa0 = fmaf(xs0, wsc_lo, fa0); fa1 = fmaf(xs1, wsc_lo, fa1);
                fa2 = fmaf(xs0, wsc_hi, fa2); fa3 = fmaf(xs1, wsc_hi, fa3);
            }
            if constexpr (TWO_M8) {
                const int d0 = c0 + 8;
                const int d1 = c1 + 8;
                fb0 = fmaf(static_cast<float>(db0) * s_xsc[buf][d0][warp], wsc_lo, fb0);
                fb1 = fmaf(static_cast<float>(db1) * s_xsc[buf][d1][warp], wsc_lo, fb1);
                fb2 = fmaf(static_cast<float>(db2) * s_xsc[buf][d0][warp], wsc_hi, fb2);
                fb3 = fmaf(static_cast<float>(db3) * s_xsc[buf][d1][warp], wsc_hi, fb3);
                if constexpr (B_WORDS != 7) {
                    const float xs0 = s_xsum[buf][d0][warp] * kBias;
                    const float xs1 = s_xsum[buf][d1][warp] * kBias;
                    fb0 = fmaf(xs0, wsc_lo, fb0); fb1 = fmaf(xs1, wsc_lo, fb1);
                    fb2 = fmaf(xs0, wsc_hi, fb2); fb3 = fmaf(xs1, wsc_hi, fb3);
                }
            }
            buf ^= 1;
        }

        const int c0 = t4 << 1;
        const int c1 = c0 + 1;
        s_wpart[warp][c0][grp]     = fa0;
        s_wpart[warp][c1][grp]     = fa1;
        s_wpart[warp][c0][grp + 8] = fa2;
        s_wpart[warp][c1][grp + 8] = fa3;
        if constexpr (TWO_M8) {
            s_wpart[warp][c0 + 8][grp]     = fb0;
            s_wpart[warp][c1 + 8][grp]     = fb1;
            s_wpart[warp][c0 + 8][grp + 8] = fb2;
            s_wpart[warp][c1 + 8][grp + 8] = fb3;
        }
        __syncthreads();

        // Coalesced 128-bit load of U_eora[row0..row0+15, 0..R-1] into SMEM across all 128 threads!
        __shared__ alignas(16) __half s_u_eora[16][64];
        const bool use_smem_u = (U_eora != nullptr && Z_eora != nullptr && R > 0 && R <= 64 && ((R & 7) == 0));
        if (use_smem_u) {
            const int r_u4 = R >> 3;
            const int tot = 16 * r_u4;
            for (int i = tid; i < tot; i += 128) {
                const int ri  = i / r_u4;
                const int u4i = i - ri * r_u4;
                const int gr  = row0 + ri;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const uint4* src = reinterpret_cast<const uint4*>(U_eora + static_cast<size_t>(gr) * R);
                    v = v11_ld_evict_u4_256b(src + u4i, l2_pol);
                }
                reinterpret_cast<uint4*>(s_u_eora[ri])[u4i] = v;
            }
            __syncthreads();
        }

        // Finalize up to 16 tokens in 1 or 2 passes of 8 tokens (all 128 threads active!)
        for (int tok_base = 0; tok_base < mc; tok_base += 8) {
            const int tok_l = tok_base + (warp << 1) + (lane >> 4);
            const int r16   = lane & 15;
            if (tok_l < mc) {
                const float sum4 = s_wpart[0][tok_l][r16] + s_wpart[1][tok_l][r16]
                                 + s_wpart[2][tok_l][r16] + s_wpart[3][tok_l][r16];
                float val = v11_wht16_warp_f32(sum4, r16);
                const int row = row0 + r16;
                if (row < N) {
                    if (U_eora != nullptr && Z_eora != nullptr && R > 0) {
                        const float* zm = Z_eora + static_cast<size_t>(tok_l) * R;
                        if (use_smem_u) {
                            const __half* ur = s_u_eora[r16];
                            for (int r = 0; r < R; ++r) val = fmaf(__half2float(ur[r]), __ldg(zm + r), val);
                        } else {
                            const __half* ur = U_eora + static_cast<size_t>(row) * R;
                            for (int r = 0; r < R; ++r) val = fmaf(__half2float(__ldg(ur + r)), __ldg(zm + r), val);
                        }
                    }
                    if (apply_relu2) val = v11_clamped_relu2(val, clamp_scale) * out_scale;
                    v11_store_f32(Y_out + static_cast<size_t>(tok_l) * N + row, val);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. FAMILY B — MoE `W1` 1D Right Bent-WHT64 `FITQ-{2.0,2.5,3.0,3.5}b`
//    + EoRA-First Early-Exit (`r=16`, `x_perp`), ALL 3 `v10` Bugs Fixed!
// ============================================================================

static constexpr int kV11MoeKLat    = 768;
static constexpr int kV11MoeG64     = 12;   // 768 / 64
static constexpr int kV11MoeEoraR   = 16;

struct V11MoeW1PrepBuffers {
    float*   z_raw;      // [M, 16]   FP32
    float*   x_pnorm;    // [M]       FP32
    __half*  x_rot_h;    // [M, 768]  FP16 Bent-WHT64(x_perp)
    int8_t*  x_rot_i8;   // [M, 768]  INT8 per-g64
    float*   x_rot_sc;   // [M, 12]   FP32
    float*   x_rot_sum;  // [M, 12]   FP32
};

// Fix (i): Parallel M-CTA `V_16 + Bent-WHT64` Prep Kernel (1 CTA per token -> M x faster!)
template <bool PROJECT_X_PERP = true>
__global__ void __launch_bounds__(128, 4) fitq_v11_moe_w1_prep_x_kernel(
    const __half* __restrict__ X_lat_h,    // [M, 768] FP16
    const __half* __restrict__ V16_shared, // [16, 768] FP16 orthonormal
    V11MoeW1PrepBuffers        buf,
    int M,
    uint32_t enable_pdl) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wlane = tid & 31;
    const int grp8  = tid >> 3;  // 0..15 (16 rows of V_16)
    const int lane8 = tid & 7;

    __shared__ uint4 s_x[96]; // 1.5 KiB (8 CTAs/SM!)
    __shared__ float s_z[16];
    __shared__ float s_xsq;

    if (tid < 96) {
        const uint4* x4 = reinterpret_cast<const uint4*>(X_lat_h);
        s_x[tid] = v11_ld_coh_u4(x4 + static_cast<size_t>(m) * 96u + tid);
    }
    __syncthreads();

    const uint4* v_row = reinterpret_cast<const uint4*>(V16_shared + static_cast<size_t>(grp8) * kV11MoeKLat);
    float za = 0.0f, sq = 0.0f;
#pragma unroll 4
    for (int c = 0; c < 12; ++c) {
        const int u4i = (c << 3) + lane8;
        const uint4 vv = __ldg(v_row + u4i);
        const uint4 xv = s_x[u4i];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
        const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
        const float2 xf0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 xf1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 xf2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 xf3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        za = fmaf(vf0.x, xf0.x, za); za = fmaf(vf0.y, xf0.y, za);
        za = fmaf(vf1.x, xf1.x, za); za = fmaf(vf1.y, xf1.y, za);
        za = fmaf(vf2.x, xf2.x, za); za = fmaf(vf2.y, xf2.y, za);
        za = fmaf(vf3.x, xf3.x, za); za = fmaf(vf3.y, xf3.y, za);
        if (grp8 == 0) {
            sq = fmaf(xf0.x, xf0.x, sq); sq = fmaf(xf0.y, xf0.y, sq);
            sq = fmaf(xf1.x, xf1.x, sq); sq = fmaf(xf1.y, xf1.y, sq);
            sq = fmaf(xf2.x, xf2.x, sq); sq = fmaf(xf2.y, xf2.y, sq);
            sq = fmaf(xf3.x, xf3.x, sq); sq = fmaf(xf3.y, xf3.y, sq);
        }
    }
    const float zv = v11_reduce8(za);
    if (lane8 == 0) {
        s_z[grp8] = zv;
        buf.z_raw[static_cast<size_t>(m) * 16u + grp8] = zv;
    }
    if (grp8 == 0) {
        const float sv = v11_reduce8(sq);
        if (lane8 == 0) s_xsq = sv;
    }
    __syncthreads();

    if (tid == 0) {
        float zn2 = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) { const float z = s_z[r]; zn2 = fmaf(z, z, zn2); }
        buf.x_pnorm[m] = sqrtf(fmaxf(0.0f, s_xsq - zn2));
    }

    const __half* sm = reinterpret_cast<const __half*>(s_x);
    for (int gi = 0; gi < 3; ++gi) {
        const int g  = warp + (gi << 2);
        const int k0 = (g << 6) + wlane;
        const int k1 = k0 + 32;
        float v0 = __half2float(sm[k0]);
        float v1 = __half2float(sm[k1]);
        if constexpr (PROJECT_X_PERP) {
#pragma unroll 4
            for (int r = 0; r < 16; ++r) {
                const float zr = s_z[r];
                const __half* vr = V16_shared + static_cast<size_t>(r) * kV11MoeKLat;
                v0 = fmaf(-__half2float(__ldg(vr + k0)), zr, v0);
                v1 = fmaf(-__half2float(__ldg(vr + k1)), zr, v1);
            }
        }
        v11_wht64_bent_fwd_warp_f32(v0, v1, wlane);
        if (buf.x_rot_h != nullptr) {
            buf.x_rot_h[static_cast<size_t>(m) * kV11MoeKLat + k0] = __float2half_rn(v0);
            buf.x_rot_h[static_cast<size_t>(m) * kV11MoeKLat + k1] = __float2half_rn(v1);
        }
        if (buf.x_rot_i8 != nullptr) {
            v11_quant_g64_to_i8_warp(
                v0, v1, wlane,
                buf.x_rot_i8 + static_cast<size_t>(m) * kV11MoeKLat + (g << 6),
                buf.x_rot_sc + static_cast<size_t>(m) * kV11MoeG64 + g,
                buf.x_rot_sum + static_cast<size_t>(m) * kV11MoeG64 + g);
        }
    }
    if (tid == 0) v11_pdl_launch_dep(enable_pdl);
}

// Compact 4-register EoRA r=16 Hyb dot product (bit-exact with v10 Turbo-B!)
__device__ __forceinline__ float v11_eora16_dot_packed(
    float u0_f, float u_scale_f,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const float (&z_row)[16]) {
    float tail = 0.0f;
    {
        const float2 p0 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w0 & 0xFFFFu));
        const float2 p1 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w0 >> 16));
        tail = fmaf(p0.x, z_row[ 1], tail); tail = fmaf(p0.y, z_row[ 2], tail);
        tail = fmaf(p1.x, z_row[ 3], tail); tail = fmaf(p1.y, z_row[ 4], tail);
    }
    {
        const float2 p2 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w1 & 0xFFFFu));
        const float2 p3 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w1 >> 16));
        tail = fmaf(p2.x, z_row[ 5], tail); tail = fmaf(p2.y, z_row[ 6], tail);
        tail = fmaf(p3.x, z_row[ 7], tail); tail = fmaf(p3.y, z_row[ 8], tail);
    }
    {
        const float2 p4 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w2 & 0xFFFFu));
        const float2 p5 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w2 >> 16));
        tail = fmaf(p4.x, z_row[ 9], tail); tail = fmaf(p4.y, z_row[10], tail);
        tail = fmaf(p5.x, z_row[11], tail); tail = fmaf(p5.y, z_row[12], tail);
    }
    {
        const float2 p6 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w3 & 0xFFFFu));
        const float2 p7 = v11_fp8x2_to_f32x2(static_cast<uint16_t>(w3 >> 16));
        tail = fmaf(p6.x, z_row[13], tail); tail = fmaf(p6.y, z_row[14], tail);
        tail = fmaf(p7.x, z_row[15], tail);
    }
    return fmaf(u0_f, z_row[0], u_scale_f * tail);
}

// Family B Unified MoE W1 Kernel (`TILE_R=128`, `B_WORDS in {4,5,6,7}`, BOTH codecs!):
//   - `USE_DP4A == false`: `CODEC_3INSTP_F16` (exact FP16x2 + `mma.m16n8k16.f16` TC for cnt>=5!)
//   - `USE_DP4A == true` : `CODEC_FITQ_SYAV_I8` (`__dp4a` for cnt<=4 + `mma.m16n8k32.s8` TC for cnt>=5!)
//   - Fixes ALL 3 v10 bugs: 1-pass prep, coalesced `__ldg` `uint2` S_g64, decode ONCE across all `cnt`!
template <
    int  B_WORDS,
    int  MAX_M,
    bool USE_DP4A        = false,
    bool USE_LIST_DEDUP  = false,
    bool SEEDED_SCALE3   = true>
__global__ void __launch_bounds__(128, 4) moe_w1_fitq_eora_v11_kernel(
    const uint32_t* const*         __restrict__ W_trellis_ptrs, // [E] each [N_mid, 12 * B_WORDS]
    const V11U16HybRowRaw* const*  __restrict__ U16_hyb_ptrs,   // [E] each [N_mid] (24 B/row)
    const uint16_t* const*         __restrict__ S_g64_ptrs,     // [E] each [N_mid, 12]
    const float* const*            __restrict__ U_col_sc_ptrs,  // [E] nullable; each [16]
    V11MoeW1PrepBuffers                         prep,
    const int32_t*                 __restrict__ d_num_unique,   // [1] (or nullptr for M=1 topk_ids mode!)
    const int32_t*                 __restrict__ d_unique_exp,   // [max_u] (or topk_ids[top_k] when M=1)
    const uint8_t*                 __restrict__ d_unique_mask,  // [max_u] (iff !USE_LIST_DEDUP && d_num_unique!=nullptr)
    const int32_t*                 __restrict__ d_unique_slot,  // [max_u * slot_stride]
    const int32_t*                 __restrict__ d_u_cnt,        // [max_u] (iff USE_LIST_DEDUP)
    const int32_t*                 __restrict__ d_u_toks,       // [max_u * slot_stride]
    const int32_t*                 __restrict__ d_u_slots,      // [max_u * slot_stride]
    __half*                        __restrict__ H_mid_h,        // [M * TOP_K, N_mid] FP16
    uint32_t*                      __restrict__ d_h_nz_mask,    // [M * TOP_K, N_mid/32] nullable!
    int M_tokens,
    int top_k_or_stride,
    int N_mid,
    float c_eora,
    float tau_z,
    float clamp_scale,
    const uint32_t*                __restrict__ w1_alive_mask,
    uint64_t*                      __restrict__ d_skip_stats,
    uint32_t                                    enable_pdl) {

    v11_pdl_wait(enable_pdl);

    constexpr int TILE_R  = 128;
    constexpr int TILE_U4 = (TILE_R * 24) / 16; // 192 uint4 = 3,072 B
    constexpr int ROW_W   = kV11MoeG64 * B_WORDS;
    constexpr int ROW_U4  = ROW_W >> 2;         // 12 / 15 / 18 / 21 uint4 per row!
    constexpr float kSyAvBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    const bool is_t1_direct = (d_num_unique == nullptr);
    const int U = is_t1_direct ? top_k_or_stride : (*d_num_unique);
    if (U <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wlane = tid & 31;
    const int grp4  = tid >> 2;  // 0..31 (32 groups of 4 lanes)
    const int lane4 = tid & 3;   // 0..3

    const bool  do_early = (c_eora > 0.0f && c_eora < 50.0f);
    const float c_eff    = (c_eora >= 1.0f) ? (c_eora * 1.008f) : c_eora;
    const float eps_e    = (c_eora >= 1.0f) ? 1e-4f : 0.0f;
    const int   eff_M    = (M_tokens < MAX_M) ? M_tokens : MAX_M;

    // LPT order for multi-token dedup
    __shared__ uint8_t s_cnt_lpt[160];
    __shared__ uint8_t s_u_order[160];
    const bool use_lpt = (!is_t1_direct && U <= 160);
    if (use_lpt) {
        for (int u = tid; u < U; u += 128) {
            uint8_t cv;
            if constexpr (USE_LIST_DEDUP) {
                int c = d_u_cnt[u];
                cv = static_cast<uint8_t>((c > MAX_M) ? MAX_M : ((c < 0) ? 0 : c));
            } else {
                cv = static_cast<uint8_t>(__popc(static_cast<uint32_t>(d_unique_mask[u])));
            }
            s_cnt_lpt[u] = cv;
        }
        __syncthreads();
        if (tid == 0) {
            int pos = 0;
            for (int c = MAX_M; c >= 1; --c) {
                for (int u = 0; u < U; ++u) {
                    if (s_cnt_lpt[u] == static_cast<uint8_t>(c)) s_u_order[pos++] = static_cast<uint8_t>(u);
                }
            }
            for (int u = 0; u < U; ++u) {
                if (s_cnt_lpt[u] == 0u) s_u_order[pos++] = static_cast<uint8_t>(u);
            }
        }
    }

    // L2-hot prepped activations: cache in SMEM only for small MAX_M <= 4; stream from L1/L2 for MAX_M >= 8
    // to keep SMEM <= 10 KiB -> 6+ CTAs/SM occupancy!
    constexpr bool CACHE_X_SMEM = (MAX_M <= 4);
    __shared__ alignas(16) uint4    s_x_h[(!USE_DP4A && CACHE_X_SMEM) ? MAX_M : 1][(!USE_DP4A && CACHE_X_SMEM) ? 96 : 1];
    __shared__ alignas(16) uint32_t s_x_i8[(USE_DP4A && CACHE_X_SMEM) ? MAX_M : 1][(USE_DP4A && CACHE_X_SMEM) ? 192 : 1];
    __shared__ float    s_x_sc[USE_DP4A ? MAX_M : 1][12];
    __shared__ float    s_x_sum[USE_DP4A ? MAX_M : 1][12];
    __shared__ float    s_z_raw[MAX_M][16];
    __shared__ float    s_z_eff[MAX_M][16];
    __shared__ float    s_x_pnorm[MAX_M];

    __shared__ int      s_act_toks[MAX_M];
    __shared__ int      s_act_slots[MAX_M];
    __shared__ int      s_cnt;
    __shared__ int      s_exp_id;

    __shared__ alignas(16) uint4    s_u16_u4[TILE_U4];         // 3,072 B
    __shared__ __half               s_y_eora_h[TILE_R][MAX_M]; // 256 B * MAX_M
    __shared__ uint8_t              s_surv_loc[TILE_R];
    __shared__ uint32_t             s_n_surv;
    // Coalesced 4-group super-block staging (omitted for B_WORDS==4 when !USE_DP4A!)
    __shared__ alignas(16) uint32_t s_wg[(B_WORDS == 4 && !USE_DP4A) ? 1 : 32][(B_WORDS == 4 && !USE_DP4A) ? 1 : 4 * B_WORDS];
    __shared__ alignas(8) uint16_t  s_sg_row[32][12];          // 768 B (coalesced uint2 __ldg!)

    // Load prepped activations from L2 ONCE per CTA (when CACHE_X_SMEM)!
    if constexpr (!USE_DP4A) {
        if constexpr (CACHE_X_SMEM) {
            const uint4* xh4 = reinterpret_cast<const uint4*>(prep.x_rot_h);
            for (int i = tid; i < eff_M * 96; i += 128) {
                const int m = i / 96;
                const int j = i - m * 96;
                s_x_h[m][j] = v11_ld_coh_u4(xh4 + i);
            }
        }
    } else {
        if constexpr (CACHE_X_SMEM) {
            const uint4* xi4 = reinterpret_cast<const uint4*>(prep.x_rot_i8);
            for (int i = tid; i < eff_M * 48; i += 128) {
                const int m = i / 48;
                const int j = i - m * 48;
                reinterpret_cast<uint4*>(s_x_i8[m])[j] = v11_ld_coh_u4(xi4 + i);
            }
        }
        for (int i = tid; i < eff_M * 12; i += 128) {
            const int m = i / 12;
            const int g = i - m * 12;
            s_x_sc[m][g]  = prep.x_rot_sc[i];
            s_x_sum[m][g] = prep.x_rot_sum[i];
        }
    }
    for (int i = tid; i < eff_M * 16; i += 128) {
        const int m = i >> 4;
        const int r = i & 15;
        const float zv = prep.z_raw[i];
        s_z_raw[m][r] = zv;
        if (U_col_sc_ptrs == nullptr) s_z_eff[m][r] = zv;
    }
    if (tid < eff_M) s_x_pnorm[tid] = prep.x_pnorm[tid];
    __syncthreads();

    const int n_tiles     = (N_mid + TILE_R - 1) / TILE_R;
    const int total_tiles = U * n_tiles;
    const uint64_t l2_pol = v11_l2_evict_policy();
    int prev_u = -1;

    for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles; tile_id += static_cast<int>(gridDim.x)) {
        const int u_ord    = tile_id / n_tiles;
        const int tile_idx = tile_id - u_ord * n_tiles;
        const int u        = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;

        __syncthreads();
        if (tid == 0) {
            if (u != prev_u) {
                s_exp_id = d_unique_exp[u];
                if (is_t1_direct) {
                    s_act_toks[0]  = 0;
                    s_act_slots[0] = u;
                    s_cnt = 1;
                } else if constexpr (USE_LIST_DEDUP) {
                    int c = d_u_cnt[u];
                    if (c > MAX_M) c = MAX_M;
                    for (int i = 0; i < c; ++i) {
                        s_act_toks[i]  = d_u_toks[u * top_k_or_stride + i];
                        s_act_slots[i] = d_u_slots[u * top_k_or_stride + i];
                    }
                    s_cnt = c;
                } else {
                    int c = 0;
                    uint32_t mm = static_cast<uint32_t>(d_unique_mask[u]);
                    while (mm != 0u && c < MAX_M) {
                        const int t = __ffs(static_cast<int>(mm)) - 1;
                        mm &= (mm - 1u);
                        s_act_toks[c]  = t;
                        s_act_slots[c] = d_unique_slot[u * top_k_or_stride + t];
                        ++c;
                    }
                    s_cnt = c;
                }
            }
            s_n_surv = 0u;
        }
        __syncthreads();

        const int exp_id = s_exp_id;
        const int cnt    = s_cnt;
        if (u != prev_u && exp_id >= 0 && U_col_sc_ptrs != nullptr) {
            const float* cs_e = U_col_sc_ptrs[exp_id];
            for (int idx = tid; idx < cnt * 16; idx += 128) {
                const int i = idx >> 4;
                const int r = idx & 15;
                const int t = s_act_toks[i];
                const float cs = (cs_e != nullptr) ? __ldg(cs_e + r) : 1.0f;
                s_z_eff[t][r] = s_z_raw[t][r] * cs;
            }
        }
        prev_u = u;

        const int tile_row0 = tile_idx * TILE_R;
        if (tile_row0 >= N_mid || exp_id < 0 || cnt <= 0) continue;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;
        const int tile_rows = tile_end - tile_row0;

        // Fast w1_alive_mask tile skip
        const uint32_t* alive_e = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;
        uint32_t alive_w = 0xFFFFFFFFu;
        bool any_alive_tile = true;
        if (alive_e != nullptr) {
            const uint32_t a0 = __ldg(alive_e + ((tile_row0 +  0) >> 5));
            const uint32_t a1 = (tile_row0 + 32 < N_mid) ? __ldg(alive_e + ((tile_row0 + 32) >> 5)) : 0u;
            const uint32_t a2 = (tile_row0 + 64 < N_mid) ? __ldg(alive_e + ((tile_row0 + 64) >> 5)) : 0u;
            const uint32_t a3 = (tile_row0 + 96 < N_mid) ? __ldg(alive_e + ((tile_row0 + 96) >> 5)) : 0u;
            any_alive_tile = ((a0 | a1 | a2 | a3) != 0u);
            alive_w = (warp == 0) ? a0 : ((warp == 1) ? a1 : ((warp == 2) ? a2 : a3));
        }

        if (!any_alive_tile) {
            if (tid < tile_rows) {
                for (int i = 0; i < cnt; ++i) {
                    H_mid_h[static_cast<size_t>(s_act_slots[i]) * N_mid + tile_row0 + tid] = __float2half_rn(0.0f);
                }
            }
            if (d_h_nz_mask != nullptr && wlane == 0) {
                const int w_idx = (tile_row0 >> 5) + warp;
                if ((w_idx << 5) < N_mid) {
                    for (int i = 0; i < cnt; ++i) {
                        d_h_nz_mask[static_cast<size_t>(s_act_slots[i]) * (N_mid >> 5) + w_idx] = 0u;
                    }
                }
            }
            if (d_skip_stats != nullptr && tid == 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]),
                          static_cast<unsigned long long>(tile_rows));
            }
            continue;
        }

        // ---- PHASE 1: Coalesced 128-bit EoRA Burst Load (24 B/row) ----
        const V11U16HybRowRaw* u16_base = U16_hyb_ptrs[exp_id] + tile_row0;
        if (tile_rows == TILE_R) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(u16_base);
            for (int i = tid; i < TILE_U4; i += 128) {
                s_u16_u4[i] = v11_ld_evict_u4(src_u4 + i, l2_pol);
            }
        } else {
            const int n_u2 = tile_rows * 3;
            uint2* dst_u2 = reinterpret_cast<uint2*>(s_u16_u4);
            const uint2* src_u2 = reinterpret_cast<const uint2*>(u16_base);
            for (int i = tid; i < n_u2; i += 128) dst_u2[i] = v11_ld_evict_u2(src_u2 + i, l2_pol);
        }
        __syncthreads();

        // All 128 threads screen 1 row each in parallel!
        {
            const int loc_r  = tid;
            const int row    = tile_row0 + loc_r;
            const bool valid = (loc_r < tile_rows);
            bool alive = valid && (((alive_w >> wlane) & 1u) != 0u);
            bool surv = false, dead_sk = false, eora_sk = false;

            if (alive) {
                const V11U16HybRowRaw& ur = reinterpret_cast<const V11U16HybRowRaw*>(s_u16_u4)[loc_r];
                const float pnorm = __half2float(*reinterpret_cast<const __half*>(&ur.perp_norm_f16));
                if (pnorm < 0.0f) {
                    alive = false;
                    dead_sk = true;
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ur.u_fp8);
                    const uint32_t pw0 = p32[0], pw1 = p32[1], pw2 = p32[2], pw3 = p32[3];
                    const float u0_f = __half2float(*reinterpret_cast<const __half*>(&ur.u0_f16));
                    const float usc_f = __half2float(*reinterpret_cast<const __half*>(&ur.u_scale_f16));

                    bool any_surv = !do_early;
                    for (int i = 0; i < cnt; ++i) {
                        const int t = s_act_toks[i];
                        const float ye = v11_eora16_dot_packed(u0_f, usc_f, pw0, pw1, pw2, pw3, s_z_eff[t]);
                        s_y_eora_h[loc_r][i] = __float2half_rn(ye);
                        if (do_early) {
                            const float ub = fmaf(c_eff, pnorm * s_x_pnorm[t], ye);
                            if (ub + eps_e > tau_z) any_surv = true;
                        }
                    }
                    surv = any_surv;
                    if (!surv) eora_sk = true;
                }
            } else if (valid) {
                dead_sk = true;
            }

            if (valid && !surv) {
                for (int i = 0; i < cnt; ++i) {
                    H_mid_h[static_cast<size_t>(s_act_slots[i]) * N_mid + row] = __float2half_rn(0.0f);
                }
            }

            if (d_skip_stats != nullptr) {
                const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, alive);
                const uint32_t m_dk = __ballot_sync(0xFFFFFFFFu, dead_sk);
                const uint32_t m_ek = __ballot_sync(0xFFFFFFFFu, eora_sk);
                if (wlane == 0) {
                    if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                    if (m_dk) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_dk)));
                    if (m_ek) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_ek)));
                }
            }

            const uint32_t m_surv = __ballot_sync(0xFFFFFFFFu, surv);
            const int wn = __popc(m_surv);
            uint32_t wbase = 0u;
            if (wlane == 0 && wn > 0) wbase = atomicAdd(&s_n_surv, static_cast<uint32_t>(wn));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (surv) {
                const uint32_t dst = wbase + static_cast<uint32_t>(__popc(m_surv & ((1u << wlane) - 1u)));
                s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
            }
        }

        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);
        if (n_surv == 0) {
            if (d_h_nz_mask != nullptr && wlane == 0) {
                const int w_idx = (tile_row0 >> 5) + warp;
                if ((w_idx << 5) < N_mid) {
                    for (int i = 0; i < cnt; ++i) {
                        d_h_nz_mask[static_cast<size_t>(s_act_slots[i]) * (N_mid >> 5) + w_idx] = 0u;
                    }
                }
            }
            continue;
        }

        // ---- PHASE 2: 100% Warp-Coherent Survivors Only ----
        const uint32_t* w_base = W_trellis_ptrs[exp_id];
        const uint16_t* s_base = (S_g64_ptrs != nullptr) ? S_g64_ptrs[exp_id] : nullptr;
        const V11U16HybRowRaw* s_u16_rows = reinterpret_cast<const V11U16HybRowRaw*>(s_u16_u4);
        const uint32_t sub4_mask = 0xFu << (tid & 28);

        bool did_mma = false;
        // Fix (iii): If `cnt >= 5` AND `USE_DP4A`, use Blackwell `mma.m16n8k32.s8` TC!
        //   (Or for `cnt <= 4` / `3INST+`, decode ONCE across all `cnt` tokens!)
        if constexpr (USE_DP4A) {
            if (cnt >= 5) {
                did_mma = true;
                // Warp-level `mma.m16n8k32.s8`: 4 warps each take 16 surviving rows!
                const int grp = wlane >> 2; // 0..7
                const int t4  = wlane & 3;  // 0..3
                for (int s0 = warp * 16; s0 < n_surv; s0 += 64) {
                    const int s_cnt = (n_surv - s0 < 16) ? (n_surv - s0) : 16;
                    // Load 16 surviving rows' scales coalesced (12 u16 = 3 u2 via __ldg!)
                    const int r_lo_idx = s0 + grp;
                    const int r_hi_idx = s0 + grp + 8;
                    const int loc_lo = (r_lo_idx < n_surv) ? static_cast<int>(s_surv_loc[r_lo_idx]) : -1;
                    const int loc_hi = (r_hi_idx < n_surv) ? static_cast<int>(s_surv_loc[r_hi_idx]) : -1;
                    const int row_lo = (loc_lo >= 0) ? (tile_row0 + loc_lo) : -1;
                    const int row_hi = (loc_hi >= 0) ? (tile_row0 + loc_hi) : -1;

                    // Process tokens in 8-token MMA tiles (1 pass for cnt<=8, 2 passes for cnt<=16)
                    for (int bi = 0; bi < cnt; bi += 8) {
                        const int bc = (cnt - bi < 8) ? (cnt - bi) : 8;
                        const int tok_g = (grp < bc) ? s_act_toks[bi + grp] : s_act_toks[0];
                        const int tok_c0 = (2 * t4 < bc) ? s_act_toks[bi + 2 * t4] : s_act_toks[0];
                        const int tok_c1 = (2 * t4 + 1 < bc) ? s_act_toks[bi + 2 * t4 + 1] : s_act_toks[0];

                        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                        // Loop over 3 super-blocks of 4 g64 groups (= 12 groups = 768!)
                        for (int sb = 0; sb < 3; ++sb) {
                            const int g_base = sb << 2;
                            // Each of the 4 lanes in `grp` loads B_WORDS u4 for row_lo & row_hi into s_wg!
                            const int slot_lo = warp * 8 + grp; // wait: 16 rows/warp -> stage 1 g64 at a time?
                            (void)slot_lo;
                            // Stage 1 g64 group at a time in warp registers/SMEM (`32 * 4 * B_WORDS` -> 16 rows x 1 group x B_WORDS <= 112 u32/warp!)
                            for (int gl = 0; gl < 4; ++gl) {
                                const int g = g_base + gl;
                                // Load g-th g64 block of row_lo & row_hi into s_wg[warp*8 + grp] (use 2 slots -> 16 rows/warp!)
                                // Wait: s_wg has 32 rows x (4*B_WORDS)! Warp owns 8 rows x 4 slots = 32 slots -> enough for 16 rows x 2!
                                uint32_t* dst_lo = &s_wg[warp * 8 + grp][0];
                                uint32_t* dst_hi = &s_wg[warp * 8 + grp][B_WORDS];
                                if (row_lo >= 0) {
                                    const uint32_t* src = w_base + static_cast<size_t>(row_lo) * ROW_W + g * B_WORDS;
                                    for (int wi = t4; wi < B_WORDS; wi += 4) dst_lo[wi] = __ldg(src + wi);
                                } else {
                                    for (int wi = t4; wi < B_WORDS; wi += 4) dst_lo[wi] = 0u;
                                }
                                if (row_hi >= 0) {
                                    const uint32_t* src = w_base + static_cast<size_t>(row_hi) * ROW_W + g * B_WORDS;
                                    for (int wi = t4; wi < B_WORDS; wi += 4) dst_hi[wi] = __ldg(src + wi);
                                } else {
                                    for (int wi = t4; wi < B_WORDS; wi += 4) dst_hi[wi] = 0u;
                                }
                                __syncwarp();

                                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                {
                                    const uint32_t a0 = v11_syav_s8x4_smem<B_WORDS>(dst_lo, t4);
                                    const uint32_t a1 = v11_syav_s8x4_smem<B_WORDS>(dst_hi, t4);
                                    const uint32_t a2 = v11_syav_s8x4_smem<B_WORDS>(dst_lo, t4 + 4);
                                    const uint32_t a3 = v11_syav_s8x4_smem<B_WORDS>(dst_hi, t4 + 4);
                                    const uint32_t* xi_tok = CACHE_X_SMEM
                                        ? s_x_i8[tok_g]
                                        : reinterpret_cast<const uint32_t*>(prep.x_rot_i8 + static_cast<size_t>(tok_g) * kV11MoeKLat);
                                    const uint32_t b0 = CACHE_X_SMEM ? xi_tok[(g << 4) + t4]     : __ldg(xi_tok + (g << 4) + t4);
                                    const uint32_t b1 = CACHE_X_SMEM ? xi_tok[(g << 4) + t4 + 4] : __ldg(xi_tok + (g << 4) + t4 + 4);
                                    v11_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                                }
                                {
                                    const uint32_t a0 = v11_syav_s8x4_smem<B_WORDS>(dst_lo, t4 + 8);
                                    const uint32_t a1 = v11_syav_s8x4_smem<B_WORDS>(dst_hi, t4 + 8);
                                    const uint32_t a2 = v11_syav_s8x4_smem<B_WORDS>(dst_lo, t4 + 12);
                                    const uint32_t a3 = v11_syav_s8x4_smem<B_WORDS>(dst_hi, t4 + 12);
                                    const uint32_t* xi_tok = CACHE_X_SMEM
                                        ? s_x_i8[tok_g]
                                        : reinterpret_cast<const uint32_t*>(prep.x_rot_i8 + static_cast<size_t>(tok_g) * kV11MoeKLat);
                                    const uint32_t b0 = CACHE_X_SMEM ? xi_tok[(g << 4) + t4 + 8]  : __ldg(xi_tok + (g << 4) + t4 + 8);
                                    const uint32_t b1 = CACHE_X_SMEM ? xi_tok[(g << 4) + t4 + 12] : __ldg(xi_tok + (g << 4) + t4 + 12);
                                    v11_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                                }

                                float wsc_lo = 0.0f, wsc_hi = 0.0f;
                                if (row_lo >= 0) {
                                    const uint16_t rs = (s_base != nullptr)
                                        ? __ldg(s_base + static_cast<size_t>(row_lo) * kV11MoeG64 + g)
                                        : s_u16_rows[loc_lo].row_sc_f16;
                                    wsc_lo = __half2float(*reinterpret_cast<const __half*>(&rs));
                                }
                                if (row_hi >= 0) {
                                    const uint16_t rs = (s_base != nullptr)
                                        ? __ldg(s_base + static_cast<size_t>(row_hi) * kV11MoeG64 + g)
                                        : s_u16_rows[loc_hi].row_sc_f16;
                                    wsc_hi = __half2float(*reinterpret_cast<const __half*>(&rs));
                                }

                                const float xsc0 = s_x_sc[tok_c0][g];
                                const float xsc1 = s_x_sc[tok_c1][g];
                                f0 = fmaf(static_cast<float>(d0) * xsc0, wsc_lo, f0);
                                f1 = fmaf(static_cast<float>(d1) * xsc1, wsc_lo, f1);
                                f2 = fmaf(static_cast<float>(d2) * xsc0, wsc_hi, f2);
                                f3 = fmaf(static_cast<float>(d3) * xsc1, wsc_hi, f3);
                                if constexpr (B_WORDS != 7) {
                                    const float xs0 = s_x_sum[tok_c0][g] * kSyAvBias;
                                    const float xs1 = s_x_sum[tok_c1][g] * kSyAvBias;
                                    f0 = fmaf(xs0, wsc_lo, f0); f1 = fmaf(xs1, wsc_lo, f1);
                                    f2 = fmaf(xs0, wsc_hi, f2); f3 = fmaf(xs1, wsc_hi, f3);
                                }
                                __syncwarp();
                            }
                        }
                        // Write activated outputs for the 4 (row, tok) entries owned by this lane!
                        const int c0 = bi + (t4 << 1);
                        const int c1 = c0 + 1;
                        if (row_lo >= 0) {
                            if (c0 < cnt) {
                                const float z = f0 + __half2float(s_y_eora_h[loc_lo][c0]);
                                H_mid_h[static_cast<size_t>(s_act_slots[c0]) * N_mid + row_lo] =
                                    __float2half_rn(v11_clamped_relu2(z, clamp_scale) * 0.25f);
                            }
                            if (c1 < cnt) {
                                const float z = f1 + __half2float(s_y_eora_h[loc_lo][c1]);
                                H_mid_h[static_cast<size_t>(s_act_slots[c1]) * N_mid + row_lo] =
                                    __float2half_rn(v11_clamped_relu2(z, clamp_scale) * 0.25f);
                            }
                        }
                        if (row_hi >= 0) {
                            if (c0 < cnt) {
                                const float z = f2 + __half2float(s_y_eora_h[loc_hi][c0]);
                                H_mid_h[static_cast<size_t>(s_act_slots[c0]) * N_mid + row_hi] =
                                    __float2half_rn(v11_clamped_relu2(z, clamp_scale) * 0.25f);
                            }
                            if (c1 < cnt) {
                                const float z = f3 + __half2float(s_y_eora_h[loc_hi][c1]);
                                H_mid_h[static_cast<size_t>(s_act_slots[c1]) * N_mid + row_hi] =
                                    __float2half_rn(v11_clamped_relu2(z, clamp_scale) * 0.25f);
                            }
                        }
                    }
                    (void)s_cnt;
                }
            }
        }

        // Standard 32-group x 4-lane survivor path (M=1..4 for DP4A, ALL M=1..16 for 3INST+!):
        //   Fix (ii): Coalesced 8-byte `uint2` `__ldg` for S_g64 (3 lanes x 8B = 24B = 1 sector!)
        //   Fix (iii): Decodes trellis weight ONCE across up to 4 tokens per pass (0 spills!)
        if (!did_mma) for (int idx = grp4; idx < n_surv; idx += 32) {
            const int loc_r = static_cast<int>(s_surv_loc[idx]);
            const int s_row = tile_row0 + loc_r;

            // Fix (ii): Coalesced 8-byte `uint2` `__ldg` for all 12 FP16 scales (0 L1::no_allocate 2B thrash!)
            if (s_base != nullptr) {
                if (lane4 < 3) {
                    const uint2* s_u2 = reinterpret_cast<const uint2*>(s_base + static_cast<size_t>(s_row) * kV11MoeG64);
                    reinterpret_cast<uint2*>(s_sg_row[grp4])[lane4] = __ldg(s_u2 + lane4);
                }
            } else {
                const uint16_t rsc = s_u16_rows[loc_r].row_sc_f16;
                s_sg_row[grp4][lane4]     = rsc;
                s_sg_row[grp4][lane4 + 4] = rsc;
                s_sg_row[grp4][lane4 + 8] = rsc;
            }
            __syncwarp(sub4_mask);

            const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
                w_base + static_cast<size_t>(s_row) * ROW_W);
            const uint4* xh_all = USE_DP4A ? nullptr : reinterpret_cast<const uint4*>(prep.x_rot_h);
            const uint4* xi_all = USE_DP4A ? reinterpret_cast<const uint4*>(prep.x_rot_i8) : nullptr;

            // Lean single-token fast path (handles ~96% of MoE experts at M=1..5 with <= 64 regs!)
            if (cnt == 1) {
                const int t0 = s_act_toks[0];
                float a0 = 0.0f;
#pragma unroll 1
                for (int sb = 0; sb < 3; ++sb) {
                    const int g = (sb << 2) + lane4;
                    const uint16_t raw_s = s_sg_row[grp4][g];
                    uint32_t w_reg[B_WORDS];
                    if constexpr (B_WORDS == 4) {
                        const uint4 qv = v11_ld_evict_u4(w_row_u4 + g, l2_pol);
                        w_reg[0] = qv.x; w_reg[1] = qv.y; w_reg[2] = qv.z; w_reg[3] = qv.w;
                    } else {
                        const uint4* sb_src = w_row_u4 + sb * B_WORDS;
                        uint4* sb_dst = reinterpret_cast<uint4*>(s_wg[grp4]);
                        for (int u = lane4; u < B_WORDS; u += 4) sb_dst[u] = v11_ld_evict_u4(sb_src + u, l2_pol);
                        __syncwarp(sub4_mask);
                        const uint32_t* w_g = &s_wg[grp4][lane4 * B_WORDS];
#pragma unroll
                        for (int j = 0; j < B_WORDS; ++j) w_reg[j] = w_g[j];
                    }
                    if constexpr (!USE_DP4A) {
                        float sc_f; uint32_t lcg_b;
                        v11_unpack_s_g64_dev(raw_s, SEEDED_SCALE3 && (s_base != nullptr), sc_f, lcg_b);
                        __half2 d0 = __float2half2_rn(0.0f);
                        const uint4* xg = CACHE_X_SMEM ? (&s_x_h[t0][g << 3]) : (xh_all + static_cast<size_t>(t0) * 96u + (g << 3));
                        v11_dot_g64_3instp_t1_ptr<B_WORDS>(w_reg, lcg_b, xg, d0);
                        const float2 f0 = __half22float2(d0);
                        a0 = fmaf(f0.x + f0.y, sc_f, a0);
                    } else {
                        const float sc_f = __half2float(*reinterpret_cast<const __half*>(&raw_s));
                        int32_t id0 = 0;
                        const uint4* xg = CACHE_X_SMEM
                            ? (reinterpret_cast<const uint4*>(s_x_i8[t0]) + (g << 2))
                            : (xi_all + static_cast<size_t>(t0) * 48u + (g << 2));
                        v11_dot_g64_syav_t1_ptr<B_WORDS>(w_reg, xg, id0);
                        a0 = fmaf(static_cast<float>(id0) * s_x_sc[t0][g], sc_f, a0);
                        if constexpr (B_WORDS != 7) a0 = fmaf(kSyAvBias * sc_f, s_x_sum[t0][g], a0);
                    }
                    if constexpr (B_WORDS > 4) __syncwarp(sub4_mask);
                }
                a0 = v11_reduce4(a0);
                if (lane4 == 0) {
                    const float z0 = a0 + __half2float(s_y_eora_h[loc_r][0]);
                    H_mid_h[static_cast<size_t>(s_act_slots[0]) * N_mid + s_row] =
                        __float2half_rn(v11_clamped_relu2(z0, clamp_scale) * 0.25f);
                }
                continue;
            }

            // Multi-token path (`cnt >= 2`): decode ONCE across up to 4 tokens per pass, 0 spills!
            for (int bi = 0; bi < cnt; bi += 4) {
                const int bc = (cnt - bi < 4) ? (cnt - bi) : 4;
                const int t0 = s_act_toks[bi + 0];
                const int t1 = (bc >= 2) ? s_act_toks[bi + 1] : t0;
                const int t2 = (bc >= 3) ? s_act_toks[bi + 2] : t0;
                const int t3 = (bc >= 4) ? s_act_toks[bi + 3] : t0;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#pragma unroll 1
                for (int sb = 0; sb < 3; ++sb) {
                    const int g = (sb << 2) + lane4;
                    const uint16_t raw_s = s_sg_row[grp4][g];
                    uint32_t w_reg[B_WORDS];

                    if constexpr (B_WORDS == 4) {
                        const uint4 qv = v11_ld_evict_u4(w_row_u4 + g, l2_pol);
                        w_reg[0] = qv.x; w_reg[1] = qv.y; w_reg[2] = qv.z; w_reg[3] = qv.w;
                    } else {
                        const uint4* sb_src = w_row_u4 + sb * B_WORDS;
                        uint4* sb_dst = reinterpret_cast<uint4*>(s_wg[grp4]);
                        for (int u = lane4; u < B_WORDS; u += 4) {
                            sb_dst[u] = v11_ld_evict_u4(sb_src + u, l2_pol);
                        }
                        __syncwarp(sub4_mask);
                        const uint32_t* w_g = &s_wg[grp4][lane4 * B_WORDS];
#pragma unroll
                        for (int j = 0; j < B_WORDS; ++j) w_reg[j] = w_g[j];
                    }

                    if constexpr (!USE_DP4A) {
                        float sc_f;
                        uint32_t lcg_b;
                        v11_unpack_s_g64_dev(raw_s, SEEDED_SCALE3 && (s_base != nullptr), sc_f, lcg_b);
                        __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
                        __half2 d2 = __float2half2_rn(0.0f), d3 = __float2half2_rn(0.0f);
                        const int x_u4_base = g << 3;
                        const uint4* x0 = CACHE_X_SMEM ? (&s_x_h[t0][x_u4_base]) : (xh_all + static_cast<size_t>(t0) * 96u + x_u4_base);
                        const uint4* x1 = CACHE_X_SMEM ? (&s_x_h[t1][x_u4_base]) : (xh_all + static_cast<size_t>(t1) * 96u + x_u4_base);
                        const uint4* x2 = CACHE_X_SMEM ? (&s_x_h[t2][x_u4_base]) : (xh_all + static_cast<size_t>(t2) * 96u + x_u4_base);
                        const uint4* x3 = CACHE_X_SMEM ? (&s_x_h[t3][x_u4_base]) : (xh_all + static_cast<size_t>(t3) * 96u + x_u4_base);

#pragma unroll 1
                        for (int sub = 0; sub < 8; ++sub) {
                            const int ts = sub << 2;
                            __half2 w0, w1, w2, w3;
                            if constexpr (B_WORDS == 4) {
                                const int wi = sub >> 1;
                                const int p0 = (sub & 1) << 2;
                                const uint32_t cw = (wi == 0) ? w_reg[0] : ((wi == 1) ? w_reg[1] : ((wi == 2) ? w_reg[2] : w_reg[3]));
                                const uint32_t pw = (wi == 0) ? w_reg[3] : ((wi == 1) ? w_reg[0] : ((wi == 2) ? w_reg[1] : w_reg[2]));
                                w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 0), lcg_b);
                                w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 1), lcg_b);
                                w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 2), lcg_b);
                                w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_b4_reg(cw, pw, p0 + 3), lcg_b);
                            } else {
                                const uint32_t* w_g = &s_wg[grp4][lane4 * B_WORDS];
                                w0 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, ts + 0), lcg_b);
                                w1 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, ts + 1), lcg_b);
                                w2 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, ts + 2), lcg_b);
                                w3 = v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(w_g, ts + 3), lcg_b);
                            }
                            {
                                const uint4 xv = CACHE_X_SMEM ? x0[sub] : v11_ld_coh_u4(x0 + sub);
                                d0 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d0);
                                d0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d0);
                                d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d0);
                                d0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d0);
                            }
                            if (bc >= 2) {
                                const uint4 xv = CACHE_X_SMEM ? x1[sub] : v11_ld_coh_u4(x1 + sub);
                                d1 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d1);
                                d1 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d1);
                                d1 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d1);
                                d1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d1);
                            }
                            if (bc >= 3) {
                                const uint4 xv = CACHE_X_SMEM ? x2[sub] : v11_ld_coh_u4(x2 + sub);
                                d2 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d2);
                                d2 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d2);
                                d2 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d2);
                                d2 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d2);
                            }
                            if (bc >= 4) {
                                const uint4 xv = CACHE_X_SMEM ? x3[sub] : v11_ld_coh_u4(x3 + sub);
                                d3 = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), d3);
                                d3 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), d3);
                                d3 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), d3);
                                d3 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), d3);
                            }
                        }

                        const float2 f0 = __half22float2(d0); a0 = fmaf(f0.x + f0.y, sc_f, a0);
                        if (bc >= 2) { const float2 f1 = __half22float2(d1); a1 = fmaf(f1.x + f1.y, sc_f, a1); }
                        if (bc >= 3) { const float2 f2 = __half22float2(d2); a2 = fmaf(f2.x + f2.y, sc_f, a2); }
                        if (bc >= 4) { const float2 f3 = __half22float2(d3); a3 = fmaf(f3.x + f3.y, sc_f, a3); }
                    } else {
                        const float sc_f = __half2float(*reinterpret_cast<const __half*>(&raw_s));
                        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
                        const int x_u4_base = g << 2;
                        const uint4* x0 = CACHE_X_SMEM ? (reinterpret_cast<const uint4*>(s_x_i8[t0]) + x_u4_base) : (xi_all + static_cast<size_t>(t0) * 48u + x_u4_base);
                        const uint4* x1 = CACHE_X_SMEM ? (reinterpret_cast<const uint4*>(s_x_i8[t1]) + x_u4_base) : (xi_all + static_cast<size_t>(t1) * 48u + x_u4_base);
                        const uint4* x2 = CACHE_X_SMEM ? (reinterpret_cast<const uint4*>(s_x_i8[t2]) + x_u4_base) : (xi_all + static_cast<size_t>(t2) * 48u + x_u4_base);
                        const uint4* x3 = CACHE_X_SMEM ? (reinterpret_cast<const uint4*>(s_x_i8[t3]) + x_u4_base) : (xi_all + static_cast<size_t>(t3) * 48u + x_u4_base);

                        auto step4q = [&](auto sub_tag) {
                            constexpr int SUB = decltype(sub_tag)::value;
                            constexpr int TS  = SUB * 4;
                            const int32_t ws0 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, TS + 0>(w_reg));
                            const int32_t ws1 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, TS + 1>(w_reg));
                            const int32_t ws2 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, TS + 2>(w_reg));
                            const int32_t ws3 = static_cast<int32_t>(v11_syav_s8x4_reg<B_WORDS, TS + 3>(w_reg));
                            {
                                const uint4 xv = CACHE_X_SMEM ? x0[SUB] : v11_ld_coh_u4(x0 + SUB);
                                id0 = __dp4a(ws0, static_cast<int32_t>(xv.x), id0);
                                id0 = __dp4a(ws1, static_cast<int32_t>(xv.y), id0);
                                id0 = __dp4a(ws2, static_cast<int32_t>(xv.z), id0);
                                id0 = __dp4a(ws3, static_cast<int32_t>(xv.w), id0);
                            }
                            if (bc >= 2) {
                                const uint4 xv = CACHE_X_SMEM ? x1[SUB] : v11_ld_coh_u4(x1 + SUB);
                                id1 = __dp4a(ws0, static_cast<int32_t>(xv.x), id1);
                                id1 = __dp4a(ws1, static_cast<int32_t>(xv.y), id1);
                                id1 = __dp4a(ws2, static_cast<int32_t>(xv.z), id1);
                                id1 = __dp4a(ws3, static_cast<int32_t>(xv.w), id1);
                            }
                            if (bc >= 3) {
                                const uint4 xv = CACHE_X_SMEM ? x2[SUB] : v11_ld_coh_u4(x2 + SUB);
                                id2 = __dp4a(ws0, static_cast<int32_t>(xv.x), id2);
                                id2 = __dp4a(ws1, static_cast<int32_t>(xv.y), id2);
                                id2 = __dp4a(ws2, static_cast<int32_t>(xv.z), id2);
                                id2 = __dp4a(ws3, static_cast<int32_t>(xv.w), id2);
                            }
                            if (bc >= 4) {
                                const uint4 xv = CACHE_X_SMEM ? x3[SUB] : v11_ld_coh_u4(x3 + SUB);
                                id3 = __dp4a(ws0, static_cast<int32_t>(xv.x), id3);
                                id3 = __dp4a(ws1, static_cast<int32_t>(xv.y), id3);
                                id3 = __dp4a(ws2, static_cast<int32_t>(xv.z), id3);
                                id3 = __dp4a(ws3, static_cast<int32_t>(xv.w), id3);
                            }
                        };
                        step4q(std::integral_constant<int, 0>{}); step4q(std::integral_constant<int, 1>{});
                        step4q(std::integral_constant<int, 2>{}); step4q(std::integral_constant<int, 3>{});

                        a0 = fmaf(static_cast<float>(id0) * s_x_sc[t0][g], sc_f, a0);
                        if (bc >= 2) a1 = fmaf(static_cast<float>(id1) * s_x_sc[t1][g], sc_f, a1);
                        if (bc >= 3) a2 = fmaf(static_cast<float>(id2) * s_x_sc[t2][g], sc_f, a2);
                        if (bc >= 4) a3 = fmaf(static_cast<float>(id3) * s_x_sc[t3][g], sc_f, a3);
                        if constexpr (B_WORDS != 7) {
                            const float bw = kSyAvBias * sc_f;
                            a0 = fmaf(bw, s_x_sum[t0][g], a0);
                            if (bc >= 2) a1 = fmaf(bw, s_x_sum[t1][g], a1);
                            if (bc >= 3) a2 = fmaf(bw, s_x_sum[t2][g], a2);
                            if (bc >= 4) a3 = fmaf(bw, s_x_sum[t3][g], a3);
                        }
                    }
                    if constexpr (B_WORDS > 4) __syncwarp(sub4_mask);
                }

                a0 = v11_reduce4(a0);
                if (bc >= 2) a1 = v11_reduce4(a1);
                if (bc >= 3) a2 = v11_reduce4(a2);
                if (bc >= 4) a3 = v11_reduce4(a3);

                if (lane4 == 0) {
                    const float z0 = a0 + __half2float(s_y_eora_h[loc_r][bi + 0]);
                    H_mid_h[static_cast<size_t>(s_act_slots[bi + 0]) * N_mid + s_row] =
                        __float2half_rn(v11_clamped_relu2(z0, clamp_scale) * 0.25f);
                    if (bc >= 2) {
                        const float z1 = a1 + __half2float(s_y_eora_h[loc_r][bi + 1]);
                        H_mid_h[static_cast<size_t>(s_act_slots[bi + 1]) * N_mid + s_row] =
                            __float2half_rn(v11_clamped_relu2(z1, clamp_scale) * 0.25f);
                    }
                    if (bc >= 3) {
                        const float z2 = a2 + __half2float(s_y_eora_h[loc_r][bi + 2]);
                        H_mid_h[static_cast<size_t>(s_act_slots[bi + 2]) * N_mid + s_row] =
                            __float2half_rn(v11_clamped_relu2(z2, clamp_scale) * 0.25f);
                    }
                    if (bc >= 4) {
                        const float z3 = a3 + __half2float(s_y_eora_h[loc_r][bi + 3]);
                        H_mid_h[static_cast<size_t>(s_act_slots[bi + 3]) * N_mid + s_row] =
                            __float2half_rn(v11_clamped_relu2(z3, clamp_scale) * 0.25f);
                    }
                }
            }
        }

        if (d_h_nz_mask != nullptr) {
            __syncthreads();
            const int row = tile_row0 + tid;
            const int w_idx = (tile_row0 >> 5) + warp;
            if ((w_idx << 5) < N_mid) {
                for (int i = 0; i < cnt; ++i) {
                    const int sl = s_act_slots[i];
                    const bool nz = (row < N_mid) &&
                        (__half2float(H_mid_h[static_cast<size_t>(sl) * N_mid + row]) > 0.0f);
                    const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, nz);
                    if (wlane == 0) {
                        d_h_nz_mask[static_cast<size_t>(sl) * (N_mid >> 5) + w_idx] = m_nz;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. FAMILY C — 1D Left-Rotated Output-Axis (`Q_WHT64 W2`) Column-Sparse
//    (`MoE W2` D=768 & `Shared W2` D=3072, `2.0 / 2.5 / 3.0 / 3.5 bpw`)
//    - NEVER 2D-rotated! NEVER INT8-quantizes `ReLU^2` activations!
//    - 100% exact `clamped_relu2` column zero-skipping + cross-`sub` `kg4` batching
//      + dynamic `SPLIT_K=6` + optional `d_h_nz_mask` + single epilogue `Q_WHT64^T`!
// ============================================================================

template <
    int  B_WORDS,
    typename ActT,
    bool USE_SYAV        = false,
    bool IS_MASK         = true,
    int  MAX_M           = 8,
    int  SPLIT_K         = 6,
    bool SEEDED_SCALE3   = true>
__global__ void __launch_bounds__(192, 5) moe_w2_left_wht64_colsp_v11_kernel(
    const uint32_t* const* __restrict__ W2_col_ptrs, // [E] each [N_mid, 12 * B_WORDS] (col-major!)
    const uint16_t* const* __restrict__ S2_col_ptrs, // [E] each [N_mid, 12] FP16
    const int32_t*         __restrict__ d_num_unique,// [1] (or nullptr for M=1 direct topk_ids!)
    const int32_t*         __restrict__ d_u_exp,     // [U] (or topk_ids[top_k])
    const uint8_t*         __restrict__ d_u_mask,    // [U] (iff IS_MASK && d_num_unique!=nullptr)
    const int32_t*         __restrict__ d_u_cnt,     // [U] (iff !IS_MASK && d_num_unique!=nullptr)
    const int32_t*         __restrict__ d_u_toks,    // [U * stride]
    const int32_t*         __restrict__ d_u_slots,   // [U * stride]
    const float*           __restrict__ d_u_rws,     // [U * stride] (or topk_w[top_k] when M=1!)
    const ActT*            __restrict__ h_mid,       // [M * top_k, N_mid]
    const uint32_t*        __restrict__ d_h_nz_mask, // [M * top_k, N_mid/32] nullable!
    float*                 __restrict__ out_lat,     // [M, 768] FP32 (pre-zeroed)
    int top_k_or_stride,
    int N_mid,
    float tau_eff,
    float act_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const bool is_t1_direct = (d_num_unique == nullptr);
    const int U = is_t1_direct ? top_k_or_stride : (*d_num_unique);
    if (U <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..191
    const int warp_id = tid >> 5;                      // 0..5 -> owns g_a = 2*w, g_b = 2*w+1!
    const int lane    = tid & 31;                      // 0..31
    constexpr int COL_W  = kV11MoeG64 * B_WORDS;       // 48 / 60 / 72 / 84 u32
    constexpr int COL_U4 = COL_W >> 2;                 // 12 / 15 / 18 / 21 uint4 per active col!
    constexpr float kSyAvBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    const int KG         = N_mid >> 5;                 // 128 for N_mid=4096
    const int kg4_stride = (KG + 3) >> 2;              // 32 for N_mid=4096
    const uint64_t l2_pol = v11_l2_evict_policy();

    // Compact in-CTA LPT chunk list (0 separate task-builder launch!)
    static constexpr int kMaxChunks = 160;
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ int32_t  s_num_chunks;

    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];

    // Cross-sub unified `kg4` compaction buffers (all 4 subs compacted into 1 list [0..nnz_tot)!)
    __shared__ uint8_t  s_sub_k[4][32];
    __shared__ float    s_sub_v[4][4][32];
    __shared__ uint8_t  s_sub_nnz[4];
    __shared__ uint8_t  s_act_k[128];
    __shared__ float    s_act_v[4][128];
    __shared__ int32_t  s_nnz_tot;

    // Double-buffered 8-column coalesced `uint4` burst staging (120..168 uint4s = ALL 192 threads!)
    //   ONLY 1 `__syncthreads()` per 8 active columns (`4x` fewer barriers than 4-col!)
    __shared__ alignas(16) uint32_t s_col_w[2][8][COL_W];
    __shared__ uint16_t             s_col_s[2][8][12];
    // Warp epilogue transpose buffer (`6 * 64 * 4 B = 1,536 B`) for exact `Q_WHT64^T`!
    __shared__ float                s_ep[6][64];

    if (tid == 0) {
        int n = 0;
        if (is_t1_direct) {
            for (int u = 0; u < U && n < kMaxChunks; ++u) {
                s_ch_u[n]   = static_cast<uint8_t>(u);
                s_ch_off[n] = 0u;
                s_ch_cnt[n] = 1u;
                ++n;
            }
        } else {
            const int u_lim = (U < 160) ? U : 160;
            for (int target = 4; target >= 1; --target) {
                for (int u = 0; u < u_lim && n < kMaxChunks; ++u) {
                    const int cnt_tot = IS_MASK
                        ? __popc(static_cast<uint32_t>(__ldg(d_u_mask + u)))
                        : __ldg(d_u_cnt + u);
                    for (int c_off = 0; c_off < cnt_tot && n < kMaxChunks; c_off += 4) {
                        const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                        if (cnt == target) {
                            s_ch_u[n]   = static_cast<uint8_t>(u);
                            s_ch_off[n] = static_cast<uint8_t>(c_off);
                            s_ch_cnt[n] = static_cast<uint8_t>(cnt);
                            ++n;
                        }
                    }
                }
            }
        }
        s_num_chunks = n;
    }
    __syncthreads();

    const int num_chunks  = s_num_chunks;
    const int total_tiles = num_chunks * SPLIT_K;
    const int kg4_step    = (kg4_stride + SPLIT_K - 1) / SPLIT_K;

    const int g_a = warp_id << 1;
    const int g_b = g_a + 1;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch      = tile / SPLIT_K;
        const int sk      = tile - ch * SPLIT_K;
        const int kg4_beg = sk * kg4_step;
        if (kg4_beg >= kg4_stride) continue;
        int kg4_end = kg4_beg + kg4_step;
        if (kg4_end > kg4_stride) kg4_end = kg4_stride;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = __ldg(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid == 0) {
            if (is_t1_direct) {
                s_tok[0]  = 0;
                s_slot[0] = u;
                s_rw[0]   = __ldg(d_u_rws + u) * act_scale;
                for (int c = 1; c < 4; ++c) { s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f; }
            } else if constexpr (IS_MASK) {
                uint32_t m = static_cast<uint32_t>(__ldg(d_u_mask + u));
                for (int skip = 0; skip < c_off && m != 0u; ++skip) m &= (m - 1u);
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt && m != 0u) {
                        const int tok = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        s_tok[c]  = tok;
                        s_slot[c] = __ldg(d_u_slots + u * top_k_or_stride + tok);
                        s_rw[c]   = __ldg(d_u_rws   + u * top_k_or_stride + tok) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const int idx_u = u * top_k_or_stride + c_off + c;
                        s_tok[c]  = __ldg(d_u_toks  + idx_u);
                        s_slot[c] = __ldg(d_u_slots + idx_u);
                        s_rw[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t* w2_e = W2_col_ptrs[exp_id];
        const uint16_t* s2_e = S2_col_ptrs[exp_id];

        // Per-lane accumulators for 4 outputs (2 in g_a + 2 in g_b for 3INST+; OR 4 in g_a/g_b for SyAv!)
        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        const int sl0 = s_slot[0], sl1 = s_slot[1], sl2 = s_slot[2], sl3 = s_slot[3];

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            // 1. 4-warp parallel exact `clamped_relu2` compaction across sub=0..3!
            if (warp_id < 4) {
                const int sub = warp_id;
                const int kg  = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;

                bool skip_kg = (kg >= KG);
                if (!skip_kg && d_h_nz_mask != nullptr) {
                    uint32_t nz_or = __ldg(d_h_nz_mask + static_cast<size_t>(sl0) * KG + kg);
                    if (cnt >= 2) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl1) * KG + kg);
                    if (cnt >= 3) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl2) * KG + kg);
                    if (cnt >= 4) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl3) * KG + kg);
                    skip_kg = (nz_or == 0u);
                }
                if (!skip_kg) {
                    const int k_off = (kg << 5) + lane;
                    hv0 = v11_load_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                    bool act = (hv0 > tau_eff);
                    if (cnt >= 2) {
                        hv1 = v11_load_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off);
                        act = act || (hv1 > tau_eff);
                    }
                    if (cnt >= 3) {
                        hv2 = v11_load_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off);
                        act = act || (hv2 > tau_eff);
                    }
                    if (cnt >= 4) {
                        hv3 = v11_load_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off);
                        act = act || (hv3 > tau_eff);
                    }
                    mask = __ballot_sync(0xFFFFFFFFu, act);
                }
                if (mask != 0u) {
                    const int pos = __popc(mask & ((1u << lane) - 1u));
                    if (mask & (1u << lane)) {
                        s_sub_k[sub][pos]    = static_cast<uint8_t>((sub << 5) + lane);
                        s_sub_v[sub][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                        if (cnt >= 2) s_sub_v[sub][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                        if (cnt >= 3) s_sub_v[sub][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                        if (cnt >= 4) s_sub_v[sub][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                    }
                }
                if (lane == 0) s_sub_nnz[sub] = static_cast<uint8_t>(__popc(mask));
            }
            __syncthreads();

            // Cross-`sub` merge into contiguous [0..nnz_tot) (parallel across warp 0..3!)
            const int n0 = static_cast<int>(s_sub_nnz[0]);
            const int n1 = static_cast<int>(s_sub_nnz[1]);
            const int n2 = static_cast<int>(s_sub_nnz[2]);
            const int n3 = static_cast<int>(s_sub_nnz[3]);
            const int nnz_tot = n0 + n1 + n2 + n3;
            if (nnz_tot == 0) continue;

            if (warp_id < 4) {
                const int sub = warp_id;
                const int off = (sub == 0) ? 0 : ((sub == 1) ? n0 : ((sub == 2) ? (n0 + n1) : (n0 + n1 + n2)));
                const int ns  = static_cast<int>(s_sub_nnz[sub]);
                if (lane < ns) {
                    const int dst = off + lane;
                    s_act_k[dst]    = s_sub_k[sub][lane];
                    s_act_v[0][dst] = s_sub_v[sub][0][lane];
                    if (cnt >= 2) s_act_v[1][dst] = s_sub_v[sub][1][lane];
                    if (cnt >= 3) s_act_v[2][dst] = s_sub_v[sub][2][lane];
                    if (cnt >= 4) s_act_v[3][dst] = s_sub_v[sub][3][lane];
                }
            }
            if (tid == 0) s_nnz_tot = nnz_tot;
            __syncthreads();

            const int k_base = kg4 << 7;

            // 2. True 2-Stage Software-Pipelined 8-Column Coalesced `uint4` Burst Streaming!
            //    Prefetches next 8-column burst into registers WHILE computing current 8 columns!
            int cbuf = 0;
            {
                const int bc0 = (nnz_tot < 8) ? nnz_tot : 8;
                const int tot_u4 = bc0 * COL_U4;
                if (tid < tot_u4) {
                    const int ci  = tid / COL_U4;
                    const int u4i = tid - ci * COL_U4;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(k_g) * COL_W);
                    reinterpret_cast<uint4*>(s_col_w[0][ci])[u4i] = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < bc0 * 12) {
                    const int ci  = tid / 12;
                    const int gi  = tid - ci * 12;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    s_col_s[0][ci][gi] = __ldg(s2_e + static_cast<size_t>(k_g) * kV11MoeG64 + gi);
                }
                __syncthreads();
            }

            for (int idx = 0; idx < nnz_tot; idx += 8) {
                const int bc = (nnz_tot - idx < 8) ? (nnz_tot - idx) : 8;
                const int idx_n = idx + 8;
                const bool has_next = (idx_n < nnz_tot);
                const int bc_n = has_next ? ((nnz_tot - idx_n < 8) ? (nnz_tot - idx_n) : 8) : 0;

                // Issue next 8-column LPDDR5X prefetch into registers BEFORE computing `cbuf`!
                uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
                uint16_t pf_s = 0u;
                const int tot_u4_n = bc_n * COL_U4;
                if (tid < tot_u4_n) {
                    const int ci  = tid / COL_U4;
                    const int u4i = tid - ci * COL_U4;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(k_g) * COL_W);
                    pf_w = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < bc_n * 12) {
                    const int ci  = tid / 12;
                    const int gi  = tid - ci * 12;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    pf_s = __ldg(s2_e + static_cast<size_t>(k_g) * kV11MoeG64 + gi);
                }

                for (int ci = 0; ci < bc; ++ci) {
                    const float h0 = s_act_v[0][idx + ci];
                    const float h1 = (cnt >= 2) ? s_act_v[1][idx + ci] : 0.0f;
                    const float h2 = (cnt >= 3) ? s_act_v[2][idx + ci] : 0.0f;
                    const float h3 = (cnt >= 4) ? s_act_v[3][idx + ci] : 0.0f;

                    float w0, w1, w2, w3;
                    if constexpr (!USE_SYAV) {
                        float sca, scb;
                        uint32_t lb_a, lb_b;
                        v11_unpack_s_g64_dev(s_col_s[cbuf][ci][g_a], SEEDED_SCALE3, sca, lb_a);
                        v11_unpack_s_g64_dev(s_col_s[cbuf][ci][g_b], SEEDED_SCALE3, scb, lb_b);
                        const float2 fa = __half22float2(v11_3instp_decode_state16_h2(
                            v11_3instp_state16_smem<B_WORDS>(&s_col_w[cbuf][ci][g_a * B_WORDS], lane), lb_a));
                        const float2 fb = __half22float2(v11_3instp_decode_state16_h2(
                            v11_3instp_state16_smem<B_WORDS>(&s_col_w[cbuf][ci][g_b * B_WORDS], lane), lb_b));
                        w0 = fa.x * sca; w1 = fa.y * sca;
                        w2 = fb.x * scb; w3 = fb.y * scb;
                    } else {
                        const int g_cur = (lane < 16) ? g_a : g_b;
                        const int step  = lane & 15;
                        const uint16_t rs = s_col_s[cbuf][ci][g_cur];
                        const float sc = __half2float(*reinterpret_cast<const __half*>(&rs));
                        const uint32_t s8 = v11_syav_s8x4_smem<B_WORDS>(&s_col_w[cbuf][ci][g_cur * B_WORDS], step);
                        v11_s8x4_to_f32x4(s8, kSyAvBias, sc, w0, w1, w2, w3);
                    }

                    acc[0][0] = fmaf(h0, w0, acc[0][0]); acc[0][1] = fmaf(h0, w1, acc[0][1]);
                    acc[0][2] = fmaf(h0, w2, acc[0][2]); acc[0][3] = fmaf(h0, w3, acc[0][3]);
                    if (cnt >= 2) {
                        acc[1][0] = fmaf(h1, w0, acc[1][0]); acc[1][1] = fmaf(h1, w1, acc[1][1]);
                        acc[1][2] = fmaf(h1, w2, acc[1][2]); acc[1][3] = fmaf(h1, w3, acc[1][3]);
                    }
                    if (cnt >= 3) {
                        acc[2][0] = fmaf(h2, w0, acc[2][0]); acc[2][1] = fmaf(h2, w1, acc[2][1]);
                        acc[2][2] = fmaf(h2, w2, acc[2][2]); acc[2][3] = fmaf(h2, w3, acc[2][3]);
                    }
                    if (cnt >= 4) {
                        acc[3][0] = fmaf(h3, w0, acc[3][0]); acc[3][1] = fmaf(h3, w1, acc[3][1]);
                        acc[3][2] = fmaf(h3, w2, acc[3][2]); acc[3][3] = fmaf(h3, w3, acc[3][3]);
                    }
                }

                if (has_next) {
                    const int nbuf = cbuf ^ 1;
                    if (tid < tot_u4_n) {
                        const int ci  = tid / COL_U4;
                        const int u4i = tid - ci * COL_U4;
                        reinterpret_cast<uint4*>(s_col_w[nbuf][ci])[u4i] = pf_w;
                    }
                    if (tid < bc_n * 12) {
                        const int ci  = tid / 12;
                        const int gi  = tid - ci * 12;
                        s_col_s[nbuf][ci][gi] = pf_s;
                    }
                    __syncthreads();
                    cbuf = nbuf;
                }
            }
            __syncthreads();
        }

        // ---- EPILOGUE: Apply `Q_WHT64^T = D_bent * H_64` ONCE per g64 block + atomicAdd! ----
        for (int c = 0; c < cnt; ++c) {
            const float rw = s_rw[c];
            float* out_m = out_lat + static_cast<size_t>(s_tok[c]) * kV11MoeKLat;

            if constexpr (!USE_SYAV) {
                // Group g_a: transpose (2*lane, 2*lane+1) -> (lane, lane+32) via s_ep[warp_id]
                s_ep[warp_id][2 * lane]     = acc[c][0];
                s_ep[warp_id][2 * lane + 1] = acc[c][1];
                __syncwarp();
                float v0 = s_ep[warp_id][lane];
                float v1 = s_ep[warp_id][lane + 32];
                v11_wht64_bent_inv_warp_f32(v0, v1, lane);
                atomicAdd(out_m + (g_a << 6) + lane,      v0 * rw);
                atomicAdd(out_m + (g_a << 6) + lane + 32, v1 * rw);
                __syncwarp();

                // Group g_b
                s_ep[warp_id][2 * lane]     = acc[c][2];
                s_ep[warp_id][2 * lane + 1] = acc[c][3];
                __syncwarp();
                v0 = s_ep[warp_id][lane];
                v1 = s_ep[warp_id][lane + 32];
                v11_wht64_bent_inv_warp_f32(v0, v1, lane);
                atomicAdd(out_m + (g_b << 6) + lane,      v0 * rw);
                atomicAdd(out_m + (g_b << 6) + lane + 32, v1 * rw);
                __syncwarp();
            } else {
                // Lanes 0..15 hold g_a (4 vals each), Lanes 16..31 hold g_b (4 vals each)!
                if (lane < 16) {
                    s_ep[warp_id][4 * lane + 0] = acc[c][0];
                    s_ep[warp_id][4 * lane + 1] = acc[c][1];
                    s_ep[warp_id][4 * lane + 2] = acc[c][2];
                    s_ep[warp_id][4 * lane + 3] = acc[c][3];
                }
                __syncwarp();
                float v0 = s_ep[warp_id][lane];
                float v1 = s_ep[warp_id][lane + 32];
                v11_wht64_bent_inv_warp_f32(v0, v1, lane);
                atomicAdd(out_m + (g_a << 6) + lane,      v0 * rw);
                atomicAdd(out_m + (g_a << 6) + lane + 32, v1 * rw);
                __syncwarp();

                if (lane >= 16) {
                    const int s = lane - 16;
                    s_ep[warp_id][4 * s + 0] = acc[c][0];
                    s_ep[warp_id][4 * s + 1] = acc[c][1];
                    s_ep[warp_id][4 * s + 2] = acc[c][2];
                    s_ep[warp_id][4 * s + 3] = acc[c][3];
                }
                __syncwarp();
                v0 = s_ep[warp_id][lane];
                v1 = s_ep[warp_id][lane + 32];
                v11_wht64_bent_inv_warp_f32(v0, v1, lane);
                atomicAdd(out_m + (g_b << 6) + lane,      v0 * rw);
                atomicAdd(out_m + (g_b << 6) + lane + 32, v1 * rw);
                __syncwarp();
            }
        }
        __syncthreads();
    }
}

// Family C Shared W2 Kernel (`D_out = 3072 = 48 x g64`, `N_mid = 4096`, ZERO atomics!)
//   48 CTAs (1 CTA/SM, 128 threads = 4 warps -> each CTA owns 1 g64 output block = 64 outputs!)
//   OR 16 CTAs x 3 g64 blocks. 48 CTAs = EXACT 1 CTA/SM on GB10, ZERO atomics!
template <
    int  B_WORDS,
    typename ActT,
    typename OutT,
    bool USE_SYAV      = false,
    bool SEEDED_SCALE3 = true>
__global__ void __launch_bounds__(128, 4) shared_w2_left_wht64_colsp_v11_kernel(
    const uint32_t* __restrict__ W2_col,      // [N_mid, (D_out/64) * B_WORDS] col-major!
    const uint16_t* __restrict__ S2_col,      // [N_mid, D_out/64] FP16
    const ActT*     __restrict__ h_mid,       // [M, N_mid]
    const uint32_t* __restrict__ d_h_nz_mask, // [M, N_mid/32] nullable!
    OutT*           __restrict__ Y_out,       // [M, D_out]
    int M, int D_out, int N_mid,
    float tau_eff, float act_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const int G_out = D_out >> 6; // 48 for D_out = 3072
    const int g_out = static_cast<int>(blockIdx.x);
    if (g_out >= G_out) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                      // 0..3
    const int lane    = tid & 31;
    const int COL_W   = G_out * B_WORDS;
    const int KG      = N_mid >> 5;
    const int kg4_n   = (KG + 3) >> 2;
    constexpr float kSyAvBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;

    __shared__ uint8_t  s_sub_k[4][32];
    __shared__ float    s_sub_v[4][4][32];
    __shared__ uint8_t  s_sub_nnz[4];
    __shared__ uint8_t  s_act_k[128];
    __shared__ float    s_act_v[4][128];
    __shared__ uint32_t s_col_w[4][B_WORDS];
    __shared__ uint16_t s_col_s[4];
    __shared__ float    s_ep[64];
    __shared__ float    s_part[4][4][64]; // [warp][mc<=4][64] = 4 KiB

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = (M - m0 < 4) ? (M - m0) : 4;
        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        for (int kg4 = 0; kg4 < kg4_n; ++kg4) {
            const int sub = warp_id;
            const int kg  = (kg4 << 2) + sub;
            uint32_t mask = 0u;
            float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
            bool skip_kg = (kg >= KG);
            if (!skip_kg && d_h_nz_mask != nullptr) {
                uint32_t nz = __ldg(d_h_nz_mask + static_cast<size_t>(m0) * KG + kg);
                if (mc >= 2) nz |= __ldg(d_h_nz_mask + static_cast<size_t>(m0 + 1) * KG + kg);
                if (mc >= 3) nz |= __ldg(d_h_nz_mask + static_cast<size_t>(m0 + 2) * KG + kg);
                if (mc >= 4) nz |= __ldg(d_h_nz_mask + static_cast<size_t>(m0 + 3) * KG + kg);
                skip_kg = (nz == 0u);
            }
            if (!skip_kg) {
                const int k_off = (kg << 5) + lane;
                hv0 = v11_load_f32(h_mid + static_cast<size_t>(m0) * N_mid + k_off);
                bool act = (hv0 > tau_eff);
                if (mc >= 2) { hv1 = v11_load_f32(h_mid + static_cast<size_t>(m0 + 1) * N_mid + k_off); act = act || (hv1 > tau_eff); }
                if (mc >= 3) { hv2 = v11_load_f32(h_mid + static_cast<size_t>(m0 + 2) * N_mid + k_off); act = act || (hv2 > tau_eff); }
                if (mc >= 4) { hv3 = v11_load_f32(h_mid + static_cast<size_t>(m0 + 3) * N_mid + k_off); act = act || (hv3 > tau_eff); }
                mask = __ballot_sync(0xFFFFFFFFu, act);
            }
            if (mask != 0u) {
                const int pos = __popc(mask & ((1u << lane) - 1u));
                if (mask & (1u << lane)) {
                    s_sub_k[sub][pos]    = static_cast<uint8_t>((sub << 5) + lane);
                    s_sub_v[sub][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                    if (mc >= 2) s_sub_v[sub][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                    if (mc >= 3) s_sub_v[sub][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                    if (mc >= 4) s_sub_v[sub][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                }
            }
            if (lane == 0) s_sub_nnz[sub] = static_cast<uint8_t>(__popc(mask));
            __syncthreads();

            const int n0 = s_sub_nnz[0], n1 = s_sub_nnz[1], n2 = s_sub_nnz[2], n3 = s_sub_nnz[3];
            const int nnz_tot = n0 + n1 + n2 + n3;
            if (nnz_tot == 0) continue;

            const int off = (sub == 0) ? 0 : ((sub == 1) ? n0 : ((sub == 2) ? (n0 + n1) : (n0 + n1 + n2)));
            if (lane < static_cast<int>(s_sub_nnz[sub])) {
                const int dst = off + lane;
                s_act_k[dst]    = s_sub_k[sub][lane];
                s_act_v[0][dst] = s_sub_v[sub][0][lane];
                if (mc >= 2) s_act_v[1][dst] = s_sub_v[sub][1][lane];
                if (mc >= 3) s_act_v[2][dst] = s_sub_v[sub][2][lane];
                if (mc >= 4) s_act_v[3][dst] = s_sub_v[sub][3][lane];
            }
            __syncthreads();

            const int k_base = kg4 << 7;
            // Each warp `warp_id` processes active column `idx = warp_id, warp_id+4, ...`!
            for (int idx = warp_id; idx < nnz_tot; idx += 4) {
                const int k_g = k_base + static_cast<int>(s_act_k[idx]);
                const uint32_t* w_src = W2_col + static_cast<size_t>(k_g) * COL_W + g_out * B_WORDS;
                if (lane < B_WORDS) s_col_w[warp_id][lane] = __ldg(w_src + lane);
                if (lane == 0) s_col_s[warp_id] = __ldg(S2_col + static_cast<size_t>(k_g) * G_out + g_out);
                __syncwarp();

                const float h0 = s_act_v[0][idx];
                const float h1 = (mc >= 2) ? s_act_v[1][idx] : 0.0f;
                const float h2 = (mc >= 3) ? s_act_v[2][idx] : 0.0f;
                const float h3 = (mc >= 4) ? s_act_v[3][idx] : 0.0f;

                if constexpr (!USE_SYAV) {
                    float sc; uint32_t lb;
                    v11_unpack_s_g64_dev(s_col_s[warp_id], SEEDED_SCALE3, sc, lb);
                    const float2 f = __half22float2(v11_3instp_decode_state16_h2(
                        v11_3instp_state16_smem<B_WORDS>(s_col_w[warp_id], lane), lb));
                    const float w0 = f.x * sc, w1 = f.y * sc;
                    acc[0][0] = fmaf(h0, w0, acc[0][0]); acc[0][1] = fmaf(h0, w1, acc[0][1]);
                    if (mc >= 2) { acc[1][0] = fmaf(h1, w0, acc[1][0]); acc[1][1] = fmaf(h1, w1, acc[1][1]); }
                    if (mc >= 3) { acc[2][0] = fmaf(h2, w0, acc[2][0]); acc[2][1] = fmaf(h2, w1, acc[2][1]); }
                    if (mc >= 4) { acc[3][0] = fmaf(h3, w0, acc[3][0]); acc[3][1] = fmaf(h3, w1, acc[3][1]); }
                } else {
                    if (lane < 16) {
                        const uint16_t rs = s_col_s[warp_id];
                        const float sc = __half2float(*reinterpret_cast<const __half*>(&rs));
                        const uint32_t s8 = v11_syav_s8x4_smem<B_WORDS>(s_col_w[warp_id], lane);
                        float w0, w1, w2, w3;
                        v11_s8x4_to_f32x4(s8, kSyAvBias, sc, w0, w1, w2, w3);
                        acc[0][0] = fmaf(h0, w0, acc[0][0]); acc[0][1] = fmaf(h0, w1, acc[0][1]);
                        acc[0][2] = fmaf(h0, w2, acc[0][2]); acc[0][3] = fmaf(h0, w3, acc[0][3]);
                        if (mc >= 2) {
                            acc[1][0] = fmaf(h1, w0, acc[1][0]); acc[1][1] = fmaf(h1, w1, acc[1][1]);
                            acc[1][2] = fmaf(h1, w2, acc[1][2]); acc[1][3] = fmaf(h1, w3, acc[1][3]);
                        }
                        if (mc >= 3) {
                            acc[2][0] = fmaf(h2, w0, acc[2][0]); acc[2][1] = fmaf(h2, w1, acc[2][1]);
                            acc[2][2] = fmaf(h2, w2, acc[2][2]); acc[2][3] = fmaf(h2, w3, acc[2][3]);
                        }
                        if (mc >= 4) {
                            acc[3][0] = fmaf(h3, w0, acc[3][0]); acc[3][1] = fmaf(h3, w1, acc[3][1]);
                            acc[3][2] = fmaf(h3, w2, acc[3][2]); acc[3][3] = fmaf(h3, w3, acc[3][3]);
                        }
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }

        // Reduce 4 warps -> apply `Q_WHT64^T` ONCE -> direct coalesced store (ZERO atomics!)
        for (int c = 0; c < mc; ++c) {
            if constexpr (!USE_SYAV) {
                s_part[warp_id][c][2 * lane]     = acc[c][0];
                s_part[warp_id][c][2 * lane + 1] = acc[c][1];
            } else if (lane < 16) {
                s_part[warp_id][c][4 * lane + 0] = acc[c][0];
                s_part[warp_id][c][4 * lane + 1] = acc[c][1];
                s_part[warp_id][c][4 * lane + 2] = acc[c][2];
                s_part[warp_id][c][4 * lane + 3] = acc[c][3];
            }
        }
        __syncthreads();

        if (warp_id < mc) {
            const int c = warp_id;
            float v0 = s_part[0][c][lane] + s_part[1][c][lane] + s_part[2][c][lane] + s_part[3][c][lane];
            float v1 = s_part[0][c][lane + 32] + s_part[1][c][lane + 32]
                     + s_part[2][c][lane + 32] + s_part[3][c][lane + 32];
            v11_wht64_bent_inv_warp_f32(v0, v1, lane);
            OutT* out_m = Y_out + static_cast<size_t>(m0 + c) * D_out + (g_out << 6);
            v11_store_f32(out_m + lane,      v0 * act_scale);
            v11_store_f32(out_m + lane + 32, v1 * act_scale);
        }
        __syncthreads();
    }
    (void)s_ep;
}

// ============================================================================
// 5. Clean CUDA-Graph-Safe & PDL-Aware Host Dispatch APIs (All 3 Families!)
// ============================================================================

// --- Family A Launcher (Dense 2D 16x16 FITQ-EoRA) ---
template <typename InT, typename OutT>
inline cudaError_t launch_dense_2d_fitq_eora_v11(
    V11TrellisRate      rate,
    V11TrellisCodec     codec,
    const uint32_t*     W_trellis,
    const uint16_t*     S_g64,
    const __half*       sq_scale,   // nullable (GDP wo alpha=0.5)
    const __half*       V_eora,     // nullable [R, K]
    const __half*       U_eora,     // nullable [N, R]
    const InT*          X_in,       // [M, K]
    V11DensePrepBuffers prep,
    OutT*               Y_out,      // [M, N]
    int M, int N, int K, int R,
    bool project_x_perp  = true,
    bool seeded_scale3   = true,
    bool apply_relu2     = false,
    float clamp_scale    = 16.0f,
    float out_scale      = 1.0f,
    bool enable_pdl      = true,
    cudaStream_t stream  = 0) {

    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 255) != 0 || (N & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    const uint32_t pdl_u = enable_pdl ? 1u : 0u;

    // Step 1: 1-pass V_r @ (x * sq) prologue (reads V_r ONCE!)
    if (R > 0 && V_eora != nullptr && prep.z_eora != nullptr) {
        cudaError_t e = launch_pdl_v11(
            enable_pdl, dim3(R), dim3(256), 0u, stream,
            fitq_v11_dense_prep_z_kernel<InT, 16>,
            X_in, sq_scale, V_eora, prep.z_eora, M, K, R, pdl_u);
        if (e != cudaSuccess) return e;
    }

    // Step 2: x_perp + WHT-16 (compute ONLY the active codec's activation buffer!)
    const bool use_syav = (codec == V11TrellisCodec::CODEC_FITQ_SYAV_I8);
    __half*  dst_h   = use_syav ? nullptr : prep.x_rot_h;
    int8_t*  dst_i8  = use_syav ? prep.x_rot_i8  : nullptr;
    float*   dst_sc  = use_syav ? prep.x_rot_sc  : nullptr;
    float*   dst_sum = use_syav ? prep.x_rot_sum : nullptr;

    const int G = K >> 6;
    dim3 prep_grid((G + 3) >> 2);
    cudaError_t e2 = project_x_perp
        ? launch_pdl_v11(
            enable_pdl, prep_grid, dim3(128), 0u, stream,
            fitq_v11_dense_prep_xrot_kernel<InT, true>,
            X_in, sq_scale, V_eora, prep.z_eora,
            dst_h, dst_i8, dst_sc, dst_sum,
            M, K, R, pdl_u)
        : launch_pdl_v11(
            enable_pdl, prep_grid, dim3(128), 0u, stream,
            fitq_v11_dense_prep_xrot_kernel<InT, false>,
            X_in, sq_scale, V_eora, prep.z_eora,
            dst_h, dst_i8, dst_sc, dst_sum,
            M, K, R, pdl_u);
    if (e2 != cudaSuccess) return e2;

    // Step 3: Wave-6A 16-Row x 8-Group Full-Burst `stream_gemv` (1152 CTAs = exact 24 waves!)
    const int n_tiles16 = (N + 15) >> 4;
    const int mma_ctas  = (n_tiles16 < 192) ? n_tiles16 : 192;

    auto dispatch_stream = [&](auto b_tag, auto m_tag, auto dp_tag) -> cudaError_t {
        constexpr int  BW = decltype(b_tag)::value;
        constexpr int  MS = decltype(m_tag)::value;
        constexpr bool DP = decltype(dp_tag)::value;
        if constexpr (!DP) {
            if (seeded_scale3) {
                return launch_pdl_v11(
                    enable_pdl, dim3(n_tiles16), dim3(128), 0u, stream,
                    fitq_v11_dense_2d_stream_gemv_kernel<BW, MS, OutT, false, true>,
                    W_trellis, S_g64, U_eora, prep.z_eora,
                    prep.x_rot_h, nullptr, nullptr, nullptr, Y_out,
                    M, N, K, R, apply_relu2, clamp_scale, out_scale, pdl_u);
            }
        }
        return launch_pdl_v11(
            enable_pdl, dim3(n_tiles16), dim3(128), 0u, stream,
            fitq_v11_dense_2d_stream_gemv_kernel<BW, MS, OutT, DP, false>,
            W_trellis, S_g64, U_eora, prep.z_eora,
            prep.x_rot_h, prep.x_rot_i8, prep.x_rot_sc, prep.x_rot_sum, Y_out,
            M, N, K, R, apply_relu2, clamp_scale, out_scale, pdl_u);
    };

    auto dispatch_b = [&](auto b_tag) -> cudaError_t {
        constexpr int BW = decltype(b_tag)::value;
        if (use_syav) {
            if (M > 8) {
                return launch_pdl_v11(
                    enable_pdl, dim3(mma_ctas), dim3(128), 0u, stream,
                    fitq_v11_dense_2d_mma_s8_kernel<BW, OutT, true>,
                    W_trellis, S_g64, U_eora, prep.z_eora,
                    prep.x_rot_i8, prep.x_rot_sc, prep.x_rot_sum, Y_out,
                    M, N, K, R, apply_relu2, clamp_scale, out_scale, pdl_u);
            }
            if (M == 1) return dispatch_stream(b_tag, std::integral_constant<int, 1>{}, std::true_type{});
            if (M <= 4) return dispatch_stream(b_tag, std::integral_constant<int, 4>{}, std::true_type{});
            if (M == 5) return dispatch_stream(b_tag, std::integral_constant<int, 5>{}, std::true_type{});
            if (M == 6) return dispatch_stream(b_tag, std::integral_constant<int, 6>{}, std::true_type{});
            return dispatch_stream(b_tag, std::integral_constant<int, 8>{}, std::true_type{});
        }
        if (M == 1) return dispatch_stream(b_tag, std::integral_constant<int, 1>{}, std::false_type{});
        if (M <= 4) return dispatch_stream(b_tag, std::integral_constant<int, 4>{}, std::false_type{});
        if (M == 5) return dispatch_stream(b_tag, std::integral_constant<int, 5>{}, std::false_type{});
        if (M == 6) return dispatch_stream(b_tag, std::integral_constant<int, 6>{}, std::false_type{});
        return dispatch_stream(b_tag, std::integral_constant<int, 8>{}, std::false_type{});
    };

    switch (rate) {
        case V11TrellisRate::RATE_2P0: return dispatch_b(std::integral_constant<int, 4>{});
        case V11TrellisRate::RATE_2P5: return dispatch_b(std::integral_constant<int, 5>{});
        case V11TrellisRate::RATE_3P0: return dispatch_b(std::integral_constant<int, 6>{});
        case V11TrellisRate::RATE_3P5: return dispatch_b(std::integral_constant<int, 7>{});
        default: return cudaErrorInvalidValue;
    }
}

// --- Family B Launcher (MoE W1 1D Right-WHT64 FITQ + EoRA-First Early-Exit) ---
inline cudaError_t launch_moe_w1_fitq_eora_v11(
    V11TrellisRate                rate,
    V11TrellisCodec               codec,
    const uint32_t* const*        W_trellis_ptrs,
    const V11U16HybRowRaw* const* U16_hyb_ptrs,
    const uint16_t* const*        S_g64_ptrs,
    const float* const*           U_col_sc_ptrs,
    const __half*                 V16_shared,
    const __half*                 X_lat_h,
    V11MoeW1PrepBuffers           prep,
    const int32_t*                d_num_unique,  // nullptr => M=1 direct topk_ids
    const int32_t*                d_unique_exp,  // [U] or topk_ids[top_k]
    const uint8_t*                d_unique_mask, // nullable
    const int32_t*                d_unique_slot, // nullable
    const int32_t*                d_u_cnt,       // nullable (non-null => list dedup)
    const int32_t*                d_u_toks,      // nullable
    const int32_t*                d_u_slots,     // nullable
    __half*                       H_mid_h,
    uint32_t*                     d_h_nz_mask,   // nullable
    int M, int top_k_or_stride, int N_mid,
    float c_eora          = 0.45f,
    float tau_z           = 0.0f,
    float clamp_scale     = 16.0f,
    const uint32_t* w1_alive_mask = nullptr,
    uint64_t*       d_skip_stats  = nullptr,
    bool project_x_perp   = true,
    bool seeded_scale3    = true,
    bool enable_pdl       = true,
    cudaStream_t stream   = 0) {

    if (M < 1 || M > 16 || N_mid <= 0) return cudaErrorInvalidValue;
    const uint32_t pdl_u = enable_pdl ? 1u : 0u;
    const bool use_list  = (d_u_cnt != nullptr);
    const bool use_dp4a  = (codec == V11TrellisCodec::CODEC_FITQ_SYAV_I8);

    // Fix (i): Parallel M-CTA `V_16 + Bent-WHT64` prep (compute ONLY active codec's buffer!)
    V11MoeW1PrepBuffers prep_active = prep;
    if (use_dp4a) {
        prep_active.x_rot_h = nullptr;
    } else {
        prep_active.x_rot_i8  = nullptr;
        prep_active.x_rot_sc  = nullptr;
        prep_active.x_rot_sum = nullptr;
    }
    cudaError_t ep = project_x_perp
        ? launch_pdl_v11(enable_pdl, dim3(M), dim3(128), 0u, stream,
                         fitq_v11_moe_w1_prep_x_kernel<true>, X_lat_h, V16_shared, prep_active, M, pdl_u)
        : launch_pdl_v11(enable_pdl, dim3(M), dim3(128), 0u, stream,
                         fitq_v11_moe_w1_prep_x_kernel<false>, X_lat_h, V16_shared, prep_active, M, pdl_u);
    if (ep != cudaSuccess) return ep;

    const int grid_ctas = (d_num_unique == nullptr) ? 160 : 192;

    auto dispatch = [&](auto b_tag, auto m_tag, auto dp_tag, auto ls_tag) -> cudaError_t {
        constexpr int  BW = decltype(b_tag)::value;
        constexpr int  MM = decltype(m_tag)::value;
        constexpr bool DP = decltype(dp_tag)::value;
        constexpr bool LS = decltype(ls_tag)::value;
        if (seeded_scale3 && !DP) {
            return launch_pdl_v11(
                enable_pdl, dim3(grid_ctas), dim3(128), 0u, stream,
                moe_w1_fitq_eora_v11_kernel<BW, MM, DP, LS, true>,
                W_trellis_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, prep,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                d_u_cnt, d_u_toks, d_u_slots, H_mid_h, d_h_nz_mask,
                M, top_k_or_stride, N_mid, c_eora, tau_z, clamp_scale,
                w1_alive_mask, d_skip_stats, pdl_u);
        }
        return launch_pdl_v11(
            enable_pdl, dim3(grid_ctas), dim3(128), 0u, stream,
            moe_w1_fitq_eora_v11_kernel<BW, MM, DP, LS, false>,
            W_trellis_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, prep,
            d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
            d_u_cnt, d_u_toks, d_u_slots, H_mid_h, d_h_nz_mask,
            M, top_k_or_stride, N_mid, c_eora, tau_z, clamp_scale,
            w1_alive_mask, d_skip_stats, pdl_u);
    };

    auto dispatch_m = [&](auto b_tag) -> cudaError_t {
        if (M == 1) {
            return use_dp4a
                ? dispatch(b_tag, std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{})
                : dispatch(b_tag, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
        } else if (M <= 8) {
            if (use_list) {
                return use_dp4a
                    ? dispatch(b_tag, std::integral_constant<int, 8>{}, std::true_type{}, std::true_type{})
                    : dispatch(b_tag, std::integral_constant<int, 8>{}, std::false_type{}, std::true_type{});
            }
            return use_dp4a
                ? dispatch(b_tag, std::integral_constant<int, 8>{}, std::true_type{}, std::false_type{})
                : dispatch(b_tag, std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{});
        } else {
            return use_dp4a
                ? dispatch(b_tag, std::integral_constant<int, 16>{}, std::true_type{}, std::true_type{})
                : dispatch(b_tag, std::integral_constant<int, 16>{}, std::false_type{}, std::true_type{});
        }
    };

    switch (rate) {
        case V11TrellisRate::RATE_2P0: return dispatch_m(std::integral_constant<int, 4>{});
        case V11TrellisRate::RATE_2P5: return dispatch_m(std::integral_constant<int, 5>{});
        case V11TrellisRate::RATE_3P0: return dispatch_m(std::integral_constant<int, 6>{});
        case V11TrellisRate::RATE_3P5: return dispatch_m(std::integral_constant<int, 7>{});
        default: return cudaErrorInvalidValue;
    }
}

// --- Family C Launcher 1 (MoE W2 1D Left-WHT64 Column-Sparse, D_out=768) ---
template <typename ActT>
inline cudaError_t launch_moe_w2_left_wht64_colsp_v11(
    V11TrellisRate         rate,
    V11TrellisCodec        codec,
    const uint32_t* const* W2_col_ptrs,
    const uint16_t* const* S2_col_ptrs,
    const int32_t*         d_num_unique, // nullptr => M=1 direct topk_ids
    const int32_t*         d_u_exp,
    const uint8_t*         d_u_mask,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const float*           d_u_rws,
    const ActT*            h_mid,
    const uint32_t*        d_h_nz_mask,  // nullable
    float*                 out_lat,      // [M, 768] pre-zeroed
    int M, int top_k_or_stride, int N_mid,
    float tau_eff         = 0.0f,
    float act_scale       = 4.0f,        // compensates W1's *0.25f!
    bool seeded_scale3    = true,
    bool enable_pdl       = true,
    cudaStream_t stream   = 0) {

    if (M < 1 || M > 16 || N_mid <= 0) return cudaErrorInvalidValue;
    const uint32_t pdl_u = enable_pdl ? 1u : 0u;
    const bool use_syav  = (codec == V11TrellisCodec::CODEC_FITQ_SYAV_I8);
    const bool is_mask   = (d_u_cnt == nullptr);
    const int  grid_ctas = 192;

    auto dispatch = [&](auto b_tag, auto sy_tag, auto mk_tag, auto mm_tag, auto sk_tag) -> cudaError_t {
        constexpr int  BW = decltype(b_tag)::value;
        constexpr bool SY = decltype(sy_tag)::value;
        constexpr bool MK = decltype(mk_tag)::value;
        constexpr int  MM = decltype(mm_tag)::value;
        constexpr int  SK = decltype(sk_tag)::value;
        if (seeded_scale3 && !SY) {
            return launch_pdl_v11(
                enable_pdl, dim3(grid_ctas), dim3(192), 0u, stream,
                moe_w2_left_wht64_colsp_v11_kernel<BW, ActT, SY, MK, MM, SK, true>,
                W2_col_ptrs, S2_col_ptrs, d_num_unique, d_u_exp, d_u_mask,
                d_u_cnt, d_u_toks, d_u_slots, d_u_rws, h_mid, d_h_nz_mask, out_lat,
                top_k_or_stride, N_mid, tau_eff, act_scale, pdl_u);
        }
        return launch_pdl_v11(
            enable_pdl, dim3(grid_ctas), dim3(192), 0u, stream,
            moe_w2_left_wht64_colsp_v11_kernel<BW, ActT, SY, MK, MM, SK, false>,
            W2_col_ptrs, S2_col_ptrs, d_num_unique, d_u_exp, d_u_mask,
            d_u_cnt, d_u_toks, d_u_slots, d_u_rws, h_mid, d_h_nz_mask, out_lat,
            top_k_or_stride, N_mid, tau_eff, act_scale, pdl_u);
    };

    auto dispatch_opts = [&](auto b_tag) -> cudaError_t {
        if (M == 1 && d_num_unique == nullptr) {
            // Dynamic SPLIT_K=16 for M=1 -> 160 CTAs (full GB10 48-SM saturation!)
            return use_syav
                ? dispatch(b_tag, std::true_type{}, std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{})
                : dispatch(b_tag, std::false_type{}, std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{});
        }
        if (is_mask) {
            if (M <= 4) {
                return use_syav
                    ? dispatch(b_tag, std::true_type{}, std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{})
                    : dispatch(b_tag, std::false_type{}, std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{});
            } else if (M == 5) {
                return use_syav
                    ? dispatch(b_tag, std::true_type{}, std::true_type{}, std::integral_constant<int, 5>{}, std::integral_constant<int, 6>{})
                    : dispatch(b_tag, std::false_type{}, std::true_type{}, std::integral_constant<int, 5>{}, std::integral_constant<int, 6>{});
            }
            return use_syav
                ? dispatch(b_tag, std::true_type{}, std::true_type{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 6>{})
                : dispatch(b_tag, std::false_type{}, std::true_type{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 6>{});
        }
        return use_syav
            ? dispatch(b_tag, std::true_type{}, std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 6>{})
            : dispatch(b_tag, std::false_type{}, std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 6>{});
    };

    switch (rate) {
        case V11TrellisRate::RATE_2P0: return dispatch_opts(std::integral_constant<int, 4>{});
        case V11TrellisRate::RATE_2P5: return dispatch_opts(std::integral_constant<int, 5>{});
        case V11TrellisRate::RATE_3P0: return dispatch_opts(std::integral_constant<int, 6>{});
        case V11TrellisRate::RATE_3P5: return dispatch_opts(std::integral_constant<int, 7>{});
        default: return cudaErrorInvalidValue;
    }
}

// Per-expert mixed-rate (`2.0 / 2.5 / 3.0 / 3.5 bpw`, e.g. 128-hi 3.5b / 384-base 3.0b)
// Family C MoE W2 kernel (`CODEC_3INSTP_F16`, 0 spills, precomputes lane bit offsets ONCE per tile!)
template <
    typename ActT,
    bool IS_MASK       = true,
    int  SPLIT_K       = 6,
    bool SEEDED_SCALE3 = true>
__global__ void __launch_bounds__(192, 5) moe_w2_left_wht64_colsp_mixed_v11_kernel(
    const uint32_t* const* __restrict__ W2_col_ptrs, // [E] each [N_mid, 12 * bw_e]
    const uint16_t* const* __restrict__ S2_col_ptrs, // [E] each [N_mid, 12] FP16
    const uint8_t*         __restrict__ d_exp_rates, // [E] V11TrellisRate per expert
    const int32_t*         __restrict__ d_num_unique,// [1] (or nullptr for M=1 direct topk_ids!)
    const int32_t*         __restrict__ d_u_exp,     // [U] (or topk_ids[top_k])
    const uint8_t*         __restrict__ d_u_mask,    // [U] (iff IS_MASK && d_num_unique!=nullptr)
    const int32_t*         __restrict__ d_u_cnt,     // [U] (iff !IS_MASK && d_num_unique!=nullptr)
    const int32_t*         __restrict__ d_u_toks,    // [U * stride]
    const int32_t*         __restrict__ d_u_slots,   // [U * stride]
    const float*           __restrict__ d_u_rws,     // [U * stride] (or topk_w[top_k] when M=1!)
    const ActT*            __restrict__ h_mid,       // [M * top_k, N_mid]
    const uint32_t*        __restrict__ d_h_nz_mask, // [M * top_k, N_mid/32] nullable!
    float*                 __restrict__ out_lat,     // [M, 768] FP32 (pre-zeroed)
    int top_k_or_stride,
    int N_mid,
    float tau_eff,
    float act_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const bool is_t1_direct = (d_num_unique == nullptr);
    const int U = is_t1_direct ? top_k_or_stride : (*d_num_unique);
    if (U <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..191
    const int warp_id = tid >> 5;                      // 0..5 -> owns g_a = 2*w, g_b = 2*w+1!
    const int lane    = tid & 31;                      // 0..31
    constexpr int MAX_COL_W = kV11MoeG64 * 7;          // 84 u32 (max B_WORDS=7 for 3.5b)

    const int KG         = N_mid >> 5;
    const int kg4_stride = (KG + 3) >> 2;
    const uint64_t l2_pol = v11_l2_evict_policy();

    static constexpr int kMaxChunks = 160;
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ int32_t  s_num_chunks;

    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];

    __shared__ uint8_t  s_sub_k[4][32];
    __shared__ float    s_sub_v[4][4][32];
    __shared__ uint8_t  s_sub_nnz[4];
    __shared__ uint8_t  s_act_k[128];
    __shared__ float    s_act_v[4][128];

    __shared__ alignas(16) uint32_t s_col_w[2][8][MAX_COL_W];
    __shared__ uint16_t             s_col_s[2][8][12];
    __shared__ float                s_ep[6][64];

    if (tid == 0) {
        int n = 0;
        if (is_t1_direct) {
            for (int u = 0; u < U && n < kMaxChunks; ++u) {
                s_ch_u[n]   = static_cast<uint8_t>(u);
                s_ch_off[n] = 0u;
                s_ch_cnt[n] = 1u;
                ++n;
            }
        } else {
            const int u_lim = (U < 160) ? U : 160;
            for (int target = 4; target >= 1; --target) {
                for (int u = 0; u < u_lim && n < kMaxChunks; ++u) {
                    const int cnt_tot = IS_MASK
                        ? __popc(static_cast<uint32_t>(__ldg(d_u_mask + u)))
                        : __ldg(d_u_cnt + u);
                    for (int c_off = 0; c_off < cnt_tot && n < kMaxChunks; c_off += 4) {
                        const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                        if (cnt == target) {
                            s_ch_u[n]   = static_cast<uint8_t>(u);
                            s_ch_off[n] = static_cast<uint8_t>(c_off);
                            s_ch_cnt[n] = static_cast<uint8_t>(cnt);
                            ++n;
                        }
                    }
                }
            }
        }
        s_num_chunks = n;
    }
    __syncthreads();

    const int num_chunks  = s_num_chunks;
    const int total_tiles = num_chunks * SPLIT_K;
    const int kg4_step    = (kg4_stride + SPLIT_K - 1) / SPLIT_K;

    const int g_a = warp_id << 1;
    const int g_b = g_a + 1;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch      = tile / SPLIT_K;
        const int sk      = tile - ch * SPLIT_K;
        const int kg4_beg = sk * kg4_step;
        if (kg4_beg >= kg4_stride) continue;
        int kg4_end = kg4_beg + kg4_step;
        if (kg4_end > kg4_stride) kg4_end = kg4_stride;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = __ldg(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid == 0) {
            if (is_t1_direct) {
                s_tok[0]  = 0;
                s_slot[0] = u;
                s_rw[0]   = __ldg(d_u_rws + u) * act_scale;
                for (int c = 1; c < 4; ++c) { s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f; }
            } else if constexpr (IS_MASK) {
                uint32_t m = static_cast<uint32_t>(__ldg(d_u_mask + u));
                for (int skip = 0; skip < c_off && m != 0u; ++skip) m &= (m - 1u);
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt && m != 0u) {
                        const int tok = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        s_tok[c]  = tok;
                        s_slot[c] = __ldg(d_u_slots + u * top_k_or_stride + tok);
                        s_rw[c]   = __ldg(d_u_rws   + u * top_k_or_stride + tok) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const int idx_u = u * top_k_or_stride + c_off + c;
                        s_tok[c]  = __ldg(d_u_toks  + idx_u);
                        s_slot[c] = __ldg(d_u_slots + idx_u);
                        s_rw[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t* w2_e = W2_col_ptrs[exp_id];
        const uint16_t* s2_e = S2_col_ptrs[exp_id];
        const int bw = static_cast<int>(v11_rate_words_per_g64(
            static_cast<V11TrellisRate>(__ldg(d_exp_rates + exp_id))));
        if (bw < 4 || bw > 7) continue;

        // Precompute CTA-uniform strides & lane-constant circular bit extraction ONCE per expert tile!
        const int col_w  = kV11MoeG64 * bw;
        const int col_u4 = col_w >> 2; // 12 / 15 / 18 / 21
        const int g_a_off = g_a * bw;
        const int g_b_off = g_b * bw;
        const int total_bits = bw << 5;
        int bit_pos = (lane + 1) * bw - 16;
        if (bit_pos < 0) bit_pos += total_bits;
        const int wi_l      = bit_pos >> 5;
        const uint32_t bo_l = static_cast<uint32_t>(bit_pos & 31);
        const int wi_next_l = (wi_l + 1 == bw) ? 0 : (wi_l + 1);
        const bool need_fs  = (bo_l > 16u);

        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        const int sl0 = s_slot[0], sl1 = s_slot[1], sl2 = s_slot[2], sl3 = s_slot[3];

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            if (warp_id < 4) {
                const int sub = warp_id;
                const int kg  = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;

                bool skip_kg = (kg >= KG);
                if (!skip_kg && d_h_nz_mask != nullptr) {
                    uint32_t nz_or = __ldg(d_h_nz_mask + static_cast<size_t>(sl0) * KG + kg);
                    if (cnt >= 2) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl1) * KG + kg);
                    if (cnt >= 3) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl2) * KG + kg);
                    if (cnt >= 4) nz_or |= __ldg(d_h_nz_mask + static_cast<size_t>(sl3) * KG + kg);
                    skip_kg = (nz_or == 0u);
                }
                if (!skip_kg) {
                    const int k_off = (kg << 5) + lane;
                    hv0 = v11_load_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                    bool act = (hv0 > tau_eff);
                    if (cnt >= 2) { hv1 = v11_load_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off); act = act || (hv1 > tau_eff); }
                    if (cnt >= 3) { hv2 = v11_load_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off); act = act || (hv2 > tau_eff); }
                    if (cnt >= 4) { hv3 = v11_load_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off); act = act || (hv3 > tau_eff); }
                    mask = __ballot_sync(0xFFFFFFFFu, act);
                }
                if (mask != 0u) {
                    const int pos = __popc(mask & ((1u << lane) - 1u));
                    if (mask & (1u << lane)) {
                        s_sub_k[sub][pos]    = static_cast<uint8_t>((sub << 5) + lane);
                        s_sub_v[sub][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                        if (cnt >= 2) s_sub_v[sub][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                        if (cnt >= 3) s_sub_v[sub][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                        if (cnt >= 4) s_sub_v[sub][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                    }
                }
                if (lane == 0) s_sub_nnz[sub] = static_cast<uint8_t>(__popc(mask));
            }
            __syncthreads();

            const int n0 = static_cast<int>(s_sub_nnz[0]);
            const int n1 = static_cast<int>(s_sub_nnz[1]);
            const int n2 = static_cast<int>(s_sub_nnz[2]);
            const int n3 = static_cast<int>(s_sub_nnz[3]);
            const int nnz_tot = n0 + n1 + n2 + n3;
            if (nnz_tot == 0) continue;

            if (warp_id < 4) {
                const int sub = warp_id;
                const int off = (sub == 0) ? 0 : ((sub == 1) ? n0 : ((sub == 2) ? (n0 + n1) : (n0 + n1 + n2)));
                const int ns  = static_cast<int>(s_sub_nnz[sub]);
                if (lane < ns) {
                    const int dst = off + lane;
                    s_act_k[dst]    = s_sub_k[sub][lane];
                    s_act_v[0][dst] = s_sub_v[sub][0][lane];
                    if (cnt >= 2) s_act_v[1][dst] = s_sub_v[sub][1][lane];
                    if (cnt >= 3) s_act_v[2][dst] = s_sub_v[sub][2][lane];
                    if (cnt >= 4) s_act_v[3][dst] = s_sub_v[sub][3][lane];
                }
            }
            __syncthreads();

            const int k_base = kg4 << 7;
            int cbuf = 0;
            {
                const int bc0 = (nnz_tot < 8) ? nnz_tot : 8;
                const int tot_u4 = bc0 * col_u4;
                if (tid < tot_u4) {
                    const int ci  = tid / col_u4;
                    const int u4i = tid - ci * col_u4;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(k_g) * col_w);
                    reinterpret_cast<uint4*>(s_col_w[0][ci])[u4i] = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < bc0 * 12) {
                    const int ci  = tid / 12;
                    const int gi  = tid - ci * 12;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    s_col_s[0][ci][gi] = __ldg(s2_e + static_cast<size_t>(k_g) * kV11MoeG64 + gi);
                }
                __syncthreads();
            }

            for (int idx = 0; idx < nnz_tot; idx += 8) {
                const int bc = (nnz_tot - idx < 8) ? (nnz_tot - idx) : 8;
                const int idx_n = idx + 8;
                const bool has_next = (idx_n < nnz_tot);
                const int bc_n = has_next ? ((nnz_tot - idx_n < 8) ? (nnz_tot - idx_n) : 8) : 0;

                uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
                uint16_t pf_s = 0u;
                const int tot_u4_n = bc_n * col_u4;
                if (tid < tot_u4_n) {
                    const int ci  = tid / col_u4;
                    const int u4i = tid - ci * col_u4;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(k_g) * col_w);
                    pf_w = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < bc_n * 12) {
                    const int ci  = tid / 12;
                    const int gi  = tid - ci * 12;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    pf_s = __ldg(s2_e + static_cast<size_t>(k_g) * kV11MoeG64 + gi);
                }

                for (int ci = 0; ci < bc; ++ci) {
                    const float h0 = s_act_v[0][idx + ci];
                    const float h1 = (cnt >= 2) ? s_act_v[1][idx + ci] : 0.0f;
                    const float h2 = (cnt >= 3) ? s_act_v[2][idx + ci] : 0.0f;
                    const float h3 = (cnt >= 4) ? s_act_v[3][idx + ci] : 0.0f;

                    float sca, scb;
                    uint32_t lb_a, lb_b;
                    v11_unpack_s_g64_dev(s_col_s[cbuf][ci][g_a], SEEDED_SCALE3, sca, lb_a);
                    v11_unpack_s_g64_dev(s_col_s[cbuf][ci][g_b], SEEDED_SCALE3, scb, lb_b);
                    const uint32_t* wa = &s_col_w[cbuf][ci][g_a_off];
                    const uint32_t* wb = &s_col_w[cbuf][ci][g_b_off];
                    const uint32_t st_a = need_fs
                        ? (__funnelshift_r(wa[wi_l], wa[wi_next_l], bo_l) & 0xFFFFu)
                        : ((wa[wi_l] >> bo_l) & 0xFFFFu);
                    const uint32_t st_b = need_fs
                        ? (__funnelshift_r(wb[wi_l], wb[wi_next_l], bo_l) & 0xFFFFu)
                        : ((wb[wi_l] >> bo_l) & 0xFFFFu);
                    const float2 fa = __half22float2(v11_3instp_decode_state16_h2(st_a, lb_a));
                    const float2 fb = __half22float2(v11_3instp_decode_state16_h2(st_b, lb_b));
                    const float w0 = fa.x * sca, w1 = fa.y * sca;
                    const float w2 = fb.x * scb, w3 = fb.y * scb;

                    acc[0][0] = fmaf(h0, w0, acc[0][0]); acc[0][1] = fmaf(h0, w1, acc[0][1]);
                    acc[0][2] = fmaf(h0, w2, acc[0][2]); acc[0][3] = fmaf(h0, w3, acc[0][3]);
                    if (cnt >= 2) {
                        acc[1][0] = fmaf(h1, w0, acc[1][0]); acc[1][1] = fmaf(h1, w1, acc[1][1]);
                        acc[1][2] = fmaf(h1, w2, acc[1][2]); acc[1][3] = fmaf(h1, w3, acc[1][3]);
                    }
                    if (cnt >= 3) {
                        acc[2][0] = fmaf(h2, w0, acc[2][0]); acc[2][1] = fmaf(h2, w1, acc[2][1]);
                        acc[2][2] = fmaf(h2, w2, acc[2][2]); acc[2][3] = fmaf(h2, w3, acc[2][3]);
                    }
                    if (cnt >= 4) {
                        acc[3][0] = fmaf(h3, w0, acc[3][0]); acc[3][1] = fmaf(h3, w1, acc[3][1]);
                        acc[3][2] = fmaf(h3, w2, acc[3][2]); acc[3][3] = fmaf(h3, w3, acc[3][3]);
                    }
                }

                if (has_next) {
                    const int nbuf = cbuf ^ 1;
                    if (tid < tot_u4_n) {
                        const int ci  = tid / col_u4;
                        const int u4i = tid - ci * col_u4;
                        reinterpret_cast<uint4*>(s_col_w[nbuf][ci])[u4i] = pf_w;
                    }
                    if (tid < bc_n * 12) {
                        const int ci  = tid / 12;
                        const int gi  = tid - ci * 12;
                        s_col_s[nbuf][ci][gi] = pf_s;
                    }
                    __syncthreads();
                    cbuf = nbuf;
                }
            }
            __syncthreads();
        }

        for (int c = 0; c < cnt; ++c) {
            const float rw = s_rw[c];
            float* out_m = out_lat + static_cast<size_t>(s_tok[c]) * kV11MoeKLat;

            s_ep[warp_id][2 * lane]     = acc[c][0];
            s_ep[warp_id][2 * lane + 1] = acc[c][1];
            __syncwarp();
            float v0 = s_ep[warp_id][lane];
            float v1 = s_ep[warp_id][lane + 32];
            v11_wht64_bent_inv_warp_f32(v0, v1, lane);
            atomicAdd(out_m + (g_a << 6) + lane,      v0 * rw);
            atomicAdd(out_m + (g_a << 6) + lane + 32, v1 * rw);
            __syncwarp();

            s_ep[warp_id][2 * lane]     = acc[c][2];
            s_ep[warp_id][2 * lane + 1] = acc[c][3];
            __syncwarp();
            v0 = s_ep[warp_id][lane];
            v1 = s_ep[warp_id][lane + 32];
            v11_wht64_bent_inv_warp_f32(v0, v1, lane);
            atomicAdd(out_m + (g_b << 6) + lane,      v0 * rw);
            atomicAdd(out_m + (g_b << 6) + lane + 32, v1 * rw);
            __syncwarp();
        }
        __syncthreads();
    }
}

template <typename ActT>
inline cudaError_t launch_moe_w2_left_wht64_colsp_mixed_v11(
    const uint32_t* const* W2_col_ptrs,
    const uint16_t* const* S2_col_ptrs,
    const uint8_t*         d_exp_rates,
    const int32_t*         d_num_unique,
    const int32_t*         d_u_exp,
    const uint8_t*         d_u_mask,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const float*           d_u_rws,
    const ActT*            h_mid,
    const uint32_t*        d_h_nz_mask,
    float*                 out_lat,
    int M, int top_k_or_stride, int N_mid,
    float tau_eff         = 0.0f,
    float act_scale       = 4.0f,
    bool seeded_scale3    = true,
    bool enable_pdl       = true,
    cudaStream_t stream   = 0) {

    if (M < 1 || M > 16 || N_mid <= 0 || d_exp_rates == nullptr) return cudaErrorInvalidValue;
    const uint32_t pdl_u = enable_pdl ? 1u : 0u;
    const bool is_mask   = (d_u_cnt == nullptr);
    const int  grid_ctas = 192;

    auto dispatch = [&](auto mk_tag, auto sk_tag) -> cudaError_t {
        constexpr bool MK = decltype(mk_tag)::value;
        constexpr int  SK = decltype(sk_tag)::value;
        if (seeded_scale3) {
            return launch_pdl_v11(
                enable_pdl, dim3(grid_ctas), dim3(192), 0u, stream,
                moe_w2_left_wht64_colsp_mixed_v11_kernel<ActT, MK, SK, true>,
                W2_col_ptrs, S2_col_ptrs, d_exp_rates, d_num_unique, d_u_exp, d_u_mask,
                d_u_cnt, d_u_toks, d_u_slots, d_u_rws, h_mid, d_h_nz_mask, out_lat,
                top_k_or_stride, N_mid, tau_eff, act_scale, pdl_u);
        }
        return launch_pdl_v11(
            enable_pdl, dim3(grid_ctas), dim3(192), 0u, stream,
            moe_w2_left_wht64_colsp_mixed_v11_kernel<ActT, MK, SK, false>,
            W2_col_ptrs, S2_col_ptrs, d_exp_rates, d_num_unique, d_u_exp, d_u_mask,
            d_u_cnt, d_u_toks, d_u_slots, d_u_rws, h_mid, d_h_nz_mask, out_lat,
            top_k_or_stride, N_mid, tau_eff, act_scale, pdl_u);
    };

    if (M == 1 && d_num_unique == nullptr) {
        return dispatch(std::true_type{}, std::integral_constant<int, 16>{});
    }
    if (is_mask) {
        return dispatch(std::true_type{}, std::integral_constant<int, 6>{});
    }
    return dispatch(std::false_type{}, std::integral_constant<int, 6>{});
}

// High-Throughput Coalesced Split-K Shared/Dense W2 Kernel (`3INST+`, 8 g_out/CTA = 128..224B DRAM burst!)
//   - 6 g_tile x split_k CTAs (48 CTAs for N_mid=4096, 96 CTAs for N_mid=12288)
//   - Each CTA owns 8 contiguous g_out blocks (100% coalesced uint4 loads, 6x LESS DRAM traffic!)
//   - Double-buffered 8-column pipelining + MAX_C in {4, 8} (1-pass for M=1..8!)
//   - Zero spills (`<= 64` regs) + exact bit-identical math (only FP32 sum order differs)!
template <
    int  B_WORDS,
    int  MAX_C,
    typename ActT,
    bool SEEDED_SCALE3 = true>
__global__ void __launch_bounds__(128, 4) shared_w2_left_wht64_colsp_splitk_v11_kernel(
    const uint32_t* __restrict__ W2_col,      // [N_mid, G_out * B_WORDS]
    const uint16_t* __restrict__ S2_col,      // [N_mid, G_out]
    const ActT*     __restrict__ h_mid,       // [M, N_mid]
    const uint32_t* __restrict__ d_h_nz_mask, // [M, N_mid/32] nullable
    float*          __restrict__ Y_rot_f32,   // [M, D_out] pre-zeroed FP32 rotated accumulator
    int M, int D_out, int N_mid,
    float tau_eff,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);

    const int G_out   = D_out >> 6; // 48
    const int g_tile  = static_cast<int>(blockIdx.x); // 0..(G_out/8 - 1)
    const int sk      = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int g_base  = g_tile << 3;
    if (g_base + 7 >= G_out) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                      // 0..3
    const int lane    = tid & 31;
    const int COL_W   = G_out * B_WORDS;
    const int KG      = N_mid >> 5;
    const int kg4_n   = (KG + 3) >> 2;
    const int kg4_beg = (kg4_n * sk) / split_k;
    const int kg4_end = (kg4_n * (sk + 1)) / split_k;
    if (kg4_beg >= kg4_end) return;

    const uint64_t l2_pol = v11_l2_evict_policy();
    constexpr int TILE_W  = 8 * B_WORDS; // 32, 40, 48, 56 uint32
    constexpr int TILE_U4 = 2 * B_WORDS; // 8, 10, 12, 14 uint4 contiguous per active col!

    // Precompute lane's constant 3INST+ bit-extraction coordinates ONCE outside all loops!
    constexpr int TOTAL_BITS = 32 * B_WORDS;
    int bit_pos = (lane + 1) * B_WORDS - 16;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int wi_l      = bit_pos >> 5;
    const uint32_t bo_l = static_cast<uint32_t>(bit_pos & 31);
    const int wi_next_l = (wi_l + 1 == B_WORDS) ? 0 : (wi_l + 1);
    const bool need_fs  = (bo_l > 16u);

    const int ga_loc = warp_id << 1;      // 0, 2, 4, 6
    const int gb_loc = ga_loc + 1;        // 1, 3, 5, 7
    const int g_a    = g_base + ga_loc;
    const int g_b    = g_base + gb_loc;

    __shared__ uint8_t  s_sub_k[4][32];
    __shared__ float    s_sub_v[4][MAX_C][32];
    __shared__ uint8_t  s_sub_nnz[4];
    __shared__ uint8_t  s_act_k[128];
    __shared__ float    s_act_v[MAX_C][128];
    __shared__ alignas(16) uint32_t s_col_w[2][8][TILE_W];
    __shared__ uint16_t s_col_s[2][8][8];
    __shared__ float    s_ep[4][64];

    for (int m0 = 0; m0 < M; m0 += MAX_C) {
        const int mc = (M - m0 < MAX_C) ? (M - m0) : MAX_C;
        float acc[MAX_C][4];
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            const int sub = warp_id;
            const int kg  = (kg4 << 2) + sub;
            uint32_t mask = 0u;
            float hv[MAX_C];
#pragma unroll
            for (int c = 0; c < MAX_C; ++c) hv[c] = 0.0f;
            bool skip_kg = (kg >= KG);
            if (!skip_kg && d_h_nz_mask != nullptr) {
                uint32_t nz = 0u;
#pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    if (c < mc) nz |= __ldg(d_h_nz_mask + static_cast<size_t>(m0 + c) * KG + kg);
                }
                skip_kg = (nz == 0u);
            }
            if (!skip_kg) {
                const int k_off = (kg << 5) + lane;
                bool act = false;
#pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    if (c < mc) {
                        hv[c] = v11_load_f32(h_mid + static_cast<size_t>(m0 + c) * N_mid + k_off);
                        act = act || (hv[c] > tau_eff);
                    }
                }
                mask = __ballot_sync(0xFFFFFFFFu, act);
            }
            if (mask != 0u) {
                const int pos = __popc(mask & ((1u << lane) - 1u));
                if (mask & (1u << lane)) {
                    s_sub_k[sub][pos] = static_cast<uint8_t>((sub << 5) + lane);
#pragma unroll
                    for (int c = 0; c < MAX_C; ++c) {
                        if (c < mc) s_sub_v[sub][c][pos] = (hv[c] > tau_eff) ? hv[c] : 0.0f;
                    }
                }
            }
            if (lane == 0) s_sub_nnz[sub] = static_cast<uint8_t>(__popc(mask));
            __syncthreads();

            const int n0 = s_sub_nnz[0], n1 = s_sub_nnz[1], n2 = s_sub_nnz[2], n3 = s_sub_nnz[3];
            const int nnz_tot = n0 + n1 + n2 + n3;
            if (nnz_tot == 0) continue;

            const int off = (sub == 0) ? 0 : ((sub == 1) ? n0 : ((sub == 2) ? (n0 + n1) : (n0 + n1 + n2)));
            if (lane < static_cast<int>(s_sub_nnz[sub])) {
                const int dst = off + lane;
                s_act_k[dst] = s_sub_k[sub][lane];
#pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    if (c < mc) s_act_v[c][dst] = s_sub_v[sub][c][lane];
                }
            }
            __syncthreads();

            const int k_base = kg4 << 7;
            int cbuf = 0;
            {
                const int bc0 = (nnz_tot < 8) ? nnz_tot : 8;
                const int tot_u4 = bc0 * TILE_U4;
                if (tid < tot_u4) {
                    const int ci  = tid / TILE_U4;
                    const int u4i = tid - ci * TILE_U4;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        W2_col + static_cast<size_t>(k_g) * COL_W + g_base * B_WORDS);
                    reinterpret_cast<uint4*>(s_col_w[0][ci])[u4i] = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < (bc0 << 3)) {
                    const int ci = tid >> 3;
                    const int gi = tid & 7;
                    const int k_g = k_base + static_cast<int>(s_act_k[ci]);
                    s_col_s[0][ci][gi] = __ldg(S2_col + static_cast<size_t>(k_g) * G_out + g_base + gi);
                }
                __syncthreads();
            }

            for (int idx = 0; idx < nnz_tot; idx += 8) {
                const int bc = (nnz_tot - idx < 8) ? (nnz_tot - idx) : 8;
                const int idx_n = idx + 8;
                const bool has_next = (idx_n < nnz_tot);
                const int bc_n = has_next ? ((nnz_tot - idx_n < 8) ? (nnz_tot - idx_n) : 8) : 0;

                uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
                uint16_t pf_s = 0u;
                const int tot_u4_n = bc_n * TILE_U4;
                if (tid < tot_u4_n) {
                    const int ci  = tid / TILE_U4;
                    const int u4i = tid - ci * TILE_U4;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        W2_col + static_cast<size_t>(k_g) * COL_W + g_base * B_WORDS);
                    pf_w = v11_ld_evict_u4(src + u4i, l2_pol);
                }
                if (tid < (bc_n << 3)) {
                    const int ci = tid >> 3;
                    const int gi = tid & 7;
                    const int k_g = k_base + static_cast<int>(s_act_k[idx_n + ci]);
                    pf_s = __ldg(S2_col + static_cast<size_t>(k_g) * G_out + g_base + gi);
                }

                for (int ci = 0; ci < bc; ++ci) {
                    float sca, scb;
                    uint32_t lb_a, lb_b;
                    v11_unpack_s_g64_dev(s_col_s[cbuf][ci][ga_loc], SEEDED_SCALE3, sca, lb_a);
                    v11_unpack_s_g64_dev(s_col_s[cbuf][ci][gb_loc], SEEDED_SCALE3, scb, lb_b);
                    const uint32_t* wa = &s_col_w[cbuf][ci][ga_loc * B_WORDS];
                    const uint32_t* wb = &s_col_w[cbuf][ci][gb_loc * B_WORDS];
                    const uint32_t st_a = need_fs
                        ? (__funnelshift_r(wa[wi_l], wa[wi_next_l], bo_l) & 0xFFFFu)
                        : ((wa[wi_l] >> bo_l) & 0xFFFFu);
                    const uint32_t st_b = need_fs
                        ? (__funnelshift_r(wb[wi_l], wb[wi_next_l], bo_l) & 0xFFFFu)
                        : ((wb[wi_l] >> bo_l) & 0xFFFFu);
                    const float2 fa = __half22float2(v11_3instp_decode_state16_h2(st_a, lb_a));
                    const float2 fb = __half22float2(v11_3instp_decode_state16_h2(st_b, lb_b));
                    const float w0 = fa.x * sca, w1 = fa.y * sca;
                    const float w2 = fb.x * scb, w3 = fb.y * scb;

#pragma unroll
                    for (int c = 0; c < MAX_C; ++c) {
                        if (c < mc) {
                            const float hc = s_act_v[c][idx + ci];
                            acc[c][0] = fmaf(hc, w0, acc[c][0]);
                            acc[c][1] = fmaf(hc, w1, acc[c][1]);
                            acc[c][2] = fmaf(hc, w2, acc[c][2]);
                            acc[c][3] = fmaf(hc, w3, acc[c][3]);
                        }
                    }
                }

                if (has_next) {
                    const int nbuf = cbuf ^ 1;
                    if (tid < tot_u4_n) {
                        const int ci  = tid / TILE_U4;
                        const int u4i = tid - ci * TILE_U4;
                        reinterpret_cast<uint4*>(s_col_w[nbuf][ci])[u4i] = pf_w;
                    }
                    if (tid < (bc_n << 3)) {
                        const int ci = tid >> 3;
                        const int gi = tid & 7;
                        s_col_s[nbuf][ci][gi] = pf_s;
                    }
                    __syncthreads();
                    cbuf = nbuf;
                }
            }
            __syncthreads();
        }

        // Coalesced atomicAdd in rotated space (deferred Q_WHT64^T runs ONCE in epilogue!)
        for (int c = 0; c < mc; ++c) {
            float* out_m = Y_rot_f32 + static_cast<size_t>(m0 + c) * D_out;
            s_ep[warp_id][2 * lane]     = acc[c][0];
            s_ep[warp_id][2 * lane + 1] = acc[c][1];
            __syncwarp();
            atomicAdd(out_m + (g_a << 6) + lane,      s_ep[warp_id][lane]);
            atomicAdd(out_m + (g_a << 6) + lane + 32, s_ep[warp_id][lane + 32]);
            __syncwarp();

            s_ep[warp_id][2 * lane]     = acc[c][2];
            s_ep[warp_id][2 * lane + 1] = acc[c][3];
            __syncwarp();
            atomicAdd(out_m + (g_b << 6) + lane,      s_ep[warp_id][lane]);
            atomicAdd(out_m + (g_b << 6) + lane + 32, s_ep[warp_id][lane + 32]);
            __syncwarp();
        }
        __syncthreads();
    }
    if (tid == 0) v11_pdl_launch_dep(enable_pdl);
}

// Epilogue: Reads Y_rot_f32, zeroes it in-place for next call, applies Q_WHT64^T * act_scale, stores OutT!
template <typename OutT>
__global__ void __launch_bounds__(128, 4) shared_w2_wht64_epilogue_v11_kernel(
    float* __restrict__ Y_rot_f32,
    OutT*  __restrict__ Y_out,
    int M, int D_out, float act_scale,
    uint32_t enable_pdl) {

    v11_pdl_wait(enable_pdl);
    const int G_out = D_out >> 6;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int idx   = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx >= M * G_out) return;

    const int m     = idx / G_out;
    const int g_out = idx - m * G_out;
    const size_t base = static_cast<size_t>(m) * D_out + (g_out << 6);
    float v0 = Y_rot_f32[base + lane];
    float v1 = Y_rot_f32[base + lane + 32];
    Y_rot_f32[base + lane]      = 0.0f;
    Y_rot_f32[base + lane + 32] = 0.0f;
    v11_wht64_bent_inv_warp_f32(v0, v1, lane);
    v11_store_f32(Y_out + base + lane,      v0 * act_scale);
    v11_store_f32(Y_out + base + lane + 32, v1 * act_scale);
}

// --- Family C Launcher 2 (Shared W2 1D Left-WHT64 Column-Sparse, D_out=3072) ---
template <typename ActT, typename OutT>
inline cudaError_t launch_shared_w2_left_wht64_colsp_v11(
    V11TrellisRate  rate,
    V11TrellisCodec codec,
    const uint32_t* W2_col,
    const uint16_t* S2_col,
    const ActT*     h_mid,
    const uint32_t* d_h_nz_mask,
    OutT*           Y_out,
    int M, int D_out, int N_mid,
    float tau_eff         = 0.0f,
    float act_scale       = 1.0f,
    bool seeded_scale3    = true,
    bool enable_pdl       = true,
    cudaStream_t stream   = 0,
    float* f32_rot_scratch = nullptr) {

    if (M <= 0 || D_out <= 0 || (D_out & 63) != 0 || N_mid <= 0) return cudaErrorInvalidValue;
    const int G_out = D_out >> 6;
    const uint32_t pdl_u = enable_pdl ? 1u : 0u;
    const bool use_syav  = (codec == V11TrellisCodec::CODEC_FITQ_SYAV_I8);

    // Fast coalesced Split-K path (8 g_out/CTA = 128..224B burst, 48..96 CTAs, 1-pass up to M=8!)
    if (!use_syav && f32_rot_scratch != nullptr && (G_out & 7) == 0 && M <= 16) {
        const int g_tiles = G_out >> 3;
        const int kg4_n   = ((N_mid >> 5) + 3) >> 2;
        int split_k = (N_mid >= 8192) ? 16 : 8;
        if (M == 1 && N_mid >= 4096) split_k = 16;
        if (split_k > kg4_n) split_k = kg4_n;
        if (split_k < 1) split_k = 1;

        auto dispatch_sk = [&](auto b_tag, auto mc_tag) -> cudaError_t {
            constexpr int BW = decltype(b_tag)::value;
            constexpr int MC = decltype(mc_tag)::value;
            cudaError_t err;
            if (seeded_scale3) {
                err = launch_pdl_v11(
                    enable_pdl, dim3(g_tiles, split_k), dim3(128), 0u, stream,
                    shared_w2_left_wht64_colsp_splitk_v11_kernel<BW, MC, ActT, true>,
                    W2_col, S2_col, h_mid, d_h_nz_mask, f32_rot_scratch,
                    M, D_out, N_mid, tau_eff, pdl_u);
            } else {
                err = launch_pdl_v11(
                    enable_pdl, dim3(g_tiles, split_k), dim3(128), 0u, stream,
                    shared_w2_left_wht64_colsp_splitk_v11_kernel<BW, MC, ActT, false>,
                    W2_col, S2_col, h_mid, d_h_nz_mask, f32_rot_scratch,
                    M, D_out, N_mid, tau_eff, pdl_u);
            }
            if (err != cudaSuccess) return err;
            const int ep_blocks = (M * G_out + 3) >> 2;
            return launch_pdl_v11(
                enable_pdl, dim3(ep_blocks), dim3(128), 0u, stream,
                shared_w2_wht64_epilogue_v11_kernel<OutT>,
                f32_rot_scratch, Y_out, M, D_out, act_scale, pdl_u);
        };

        auto dispatch_rate = [&](auto b_tag) -> cudaError_t {
            if (M <= 4) return dispatch_sk(b_tag, std::integral_constant<int, 4>{});
            return dispatch_sk(b_tag, std::integral_constant<int, 8>{});
        };

        switch (rate) {
            case V11TrellisRate::RATE_2P0: return dispatch_rate(std::integral_constant<int, 4>{});
            case V11TrellisRate::RATE_2P5: return dispatch_rate(std::integral_constant<int, 5>{});
            case V11TrellisRate::RATE_3P0: return dispatch_rate(std::integral_constant<int, 6>{});
            case V11TrellisRate::RATE_3P5: return dispatch_rate(std::integral_constant<int, 7>{});
            default: return cudaErrorInvalidValue;
        }
    }

    auto dispatch = [&](auto b_tag) -> cudaError_t {
        constexpr int BW = decltype(b_tag)::value;
        if (use_syav) {
            return launch_pdl_v11(
                enable_pdl, dim3(G_out), dim3(128), 0u, stream,
                shared_w2_left_wht64_colsp_v11_kernel<BW, ActT, OutT, true, false>,
                W2_col, S2_col, h_mid, d_h_nz_mask, Y_out,
                M, D_out, N_mid, tau_eff, act_scale, pdl_u);
        }
        if (seeded_scale3) {
            return launch_pdl_v11(
                enable_pdl, dim3(G_out), dim3(128), 0u, stream,
                shared_w2_left_wht64_colsp_v11_kernel<BW, ActT, OutT, false, true>,
                W2_col, S2_col, h_mid, d_h_nz_mask, Y_out,
                M, D_out, N_mid, tau_eff, act_scale, pdl_u);
        }
        return launch_pdl_v11(
            enable_pdl, dim3(G_out), dim3(128), 0u, stream,
            shared_w2_left_wht64_colsp_v11_kernel<BW, ActT, OutT, false, false>,
            W2_col, S2_col, h_mid, d_h_nz_mask, Y_out,
            M, D_out, N_mid, tau_eff, act_scale, pdl_u);
    };

    switch (rate) {
        case V11TrellisRate::RATE_2P0: return dispatch(std::integral_constant<int, 4>{});
        case V11TrellisRate::RATE_2P5: return dispatch(std::integral_constant<int, 5>{});
        case V11TrellisRate::RATE_3P0: return dispatch(std::integral_constant<int, 6>{});
        case V11TrellisRate::RATE_3P5: return dispatch(std::integral_constant<int, 7>{});
        default: return cudaErrorInvalidValue;
    }
}

} // namespace spark_v11::fitq_kernels
