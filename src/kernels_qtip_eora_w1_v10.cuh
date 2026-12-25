#pragma once

// ============================================================================
// spark.cu v10-turbo — Pillar 2B (Turbo-B):
//   Zero-Spill `3INST` QTIP-2b + Decoupled SVD-EoRA r=16 Hyb `W1` Engine
//   with EoRA-First Conformal Early-Exit for Blackwell `sm_121a` (GB10)
//
// Mathematical & Microarchitectural Architecture:
//   1. Exact Decoupled SVD-EoRA + WHT-64 QTIP-2b Decomposition:
//        W1 ≈ U_{16,hyb} @ V_16 + W_{1,perp},
//      where V_16 ∈ R^{16 x 768} is orthonormal (top-16 eigenvectors of H_w1,
//      capturing ~76.3% of activation energy, 24 KiB shared per layer!),
//      U_{16,hyb} ∈ R^{N_mid x 16} stores col-0 in FP16 (~70% energy) and
//      cols 1..15 in IEEE FP8 E4M3FN, and W_{1,perp} is quantized in the
//      Bent-WHT-64 rotated domain via a 16-bit (L=16, V=2, K=2) bitshift
//      trellis with lookup-free `3INST` register-ALU decoding (192 B/row!).
//
//      For each token x[m] ∈ R^{768} (Step 0, single-pass V_16 load ONCE/CTA!):
//        z_eora[m]      = V_16 @ x[m]                               (16 floats)
//        x_perp[m]      = x[m] - V_16^T @ z_eora[m]   (when PROJECT_X_PERP=true)
//        x_perp_norm[m] = ||x_perp[m]||_2 = sqrt(max(0, ||x||^2 - ||z_eora||^2))
//        x_rot[m]       = Q_{WHT64} @ x_perp[m]       (in-place in SMEM s_x_rot)
//      Then for every neuron row r ∈ [0..N_mid-1]:
//        y[m, r] = y_eora[m, r] + y_perp[m, r]
//                = dot(U_{16,hyb}[r], z_eora[m]) + dot(w_qtip_rot[r], x_rot[m])
//      Exact Cauchy-Schwarz Upper Bound (since Q_{WHT64} is orthogonal):
//        |y_perp[m, r]| <= ||w_qtip_rot[r]||_2 * ||x_perp[m]||_2
//                        = perp_norm[r] * x_perp_norm[m]
//
//   2. 2-Phase Tiled-128/64 SMEM-Compacted Execution (ZERO Divergence, ZERO Spills):
//      - Phase 1 (EoRA-First Screen — ONLY 24 B/row = 3,072 B / 128-row tile!!):
//          Coalesced 128-bit burst (`192 x uint4` for TILE_R=128 via L2::evict_first)
//          loads all TILE_R `U16HybRow` structs into SMEM. All 128 threads screen
//          1 row each (100% CTA utilization, ZERO idle warps!), unpack col-0 FP16 +
//          8x hardware cvt.rn.f16x2.e4m3x2 for cols 1..15, store `y_eora[loc_r][i]`
//          into SMEM, and test:
//            `y_eora[m] + c_eora * perp_norm[r] * x_perp_norm[m] <= tau_z`
//          * `c_eora == 0.0f`: bypass early-exit -> 100% decode (exact parity!)
//          * `c_eora == 1.0f`: mathematically exact Cauchy-Schwarz upper bound
//                              (0.0 bit-exact error vs c_eora=0!)
//          * `c_eora == 0.40..0.60`: conformal early-exit skipping 55-80% of
//                              192 B/row QTIP trellis reads at cos >= 0.9999!
//          Pruned rows write `0.0h` directly and NEVER TOUCH the QTIP stream!
//          Surviving rows compact their 1-byte local index into `s_surv_loc[TILE_R]`
//          via warp-aggregated ballot+atomicAdd (exact Wave 2B-1 pattern!).
//      - Single `__syncthreads()`!
//      - Phase 2 (100% Warp-Coherent Survivors Only — 4 lanes/row = 32 rows/CTA):
//          All 32 4-lane groups iterate linearly `idx = grp; idx < n_surv; idx += 32`,
//          loading `192 B/row` (`12 x uint4` = `3 x uint4`/lane via L2::evict_first),
//          decoding 64 weights/group in registers via `3INST` ALU (`IMAD+PRMT+PRMT+HADD2`,
//          ZERO LUT, ZERO SMEM bank conflicts, peak 4 weight regs!), accumulating
//          `y_perp[m]` against bank-conflict-free `s_x_rot`, adding `s_y_eora[loc_r]`,
//          applying `clamped_relu2(z, clamp_scale) * 0.25f`, and writing exact
//          `H_mid_h` feeding straight into `moe_w2_sparse_v10_m4_12`!
//
//   3. Exact Binary Format Contract (for Wave 4A lock with v10_qtip_eora_format.hpp):
//      - `V16`           : [16, 768] __half, row-major orthonormal basis (24 KiB/layer)
//      - `U16_hyb[e]`    : [N_mid]   U16HybRow (24 B/row, 8 B aligned -> 96 KiB/expert)
//            bytes  0.. 1: __half  u0           (col-0 FP16)
//            bytes  2.. 3: __half  u_scale      (per-row FP16 scale for cols 1..15)
//            bytes  4.. 5: __half  perp_norm    (||w_{r,perp}||_2; < 0 marks dead row)
//            bytes  6.. 7: __half  qtip_row_sc  (per-row QTIP scale when S_g64==nullptr)
//            bytes  8..22: uint8_t u_fp8[15]    (cols 1..15 IEEE FP8 E4M3FN)
//            byte      23: uint8_t pad_zero     (MUST be 0x00 -> exact FP8 +0.0)
//      - `W_qtip[e]`     : [N_mid, 12] uint4 (192 B/row = 12 WHT-64 groups x 16 B)
//            Each group g ∈ [0..11] is a 128-bit circular tail-biting L=16, V=2, K=2
//            bitshift trellis `{w0, w1, w2, w3}` (32 steps x 4 bits = 64 weights).
//            At step p ∈ [0..7] inside word `cur` with previous word `prev`
//            (prev = {w3, w0, w1, w2} for words {0, 1, 2, 3}):
//              p=0: state16 = funnelshift_r(prev, cur, 20) & 0xFFFF
//              p=1: state16 = funnelshift_r(prev, cur, 24) & 0xFFFF
//              p=2: state16 = funnelshift_r(prev, cur, 28) & 0xFFFF
//              p=3: state16 =  cur        & 0xFFFF
//              p=4: state16 = (cur >>  4) & 0xFFFF
//              p=5: state16 = (cur >>  8) & 0xFFFF
//              p=6: state16 = (cur >> 12) & 0xFFFF
//              p=7: state16 = (cur >> 16) & 0xFFFF
//            3INST ALU decode of `state16` -> half2(w_lo, w_hi):
//              h = state16 * 89226354u + 64248484u  (mod 2^32)
//              b0 = h & 0xFF, b1 = (h>>8)&0xFF, b2 = (h>>16)&0xFF, b3 = (h>>24)&0xFF
//              w_lo = (8.0h + b0/128h) + (-8.0h - b1/128h) = (b0 - b1) / 128.0f
//              w_hi = (8.0h + b2/128h) + (-8.0h - b3/128h) = (b2 - b3) / 128.0f
//            (100% bit-exact in FP16 by Sterbenz's lemma; zero rounding error!)
//      - `S_g64[e]`      : optional [N_mid, 12] __half per-group-64 scales (24 B/row;
//                          when nullptr, uses `U16HybRow::qtip_row_sc` -> 0 B scale DRAM!)
//      - `U_col_sc[e]`   : optional [16] float per-column scale for U16_hyb (col 0..15;
//                          folded into z_eora ONCE per expert -> 0 inner-loop cost!)
// ============================================================================

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace spark_v10::qtip_eora_w1 {

// ============================================================================
// 0. Exact Format Constants & Self-Contained Binary Structs
// ============================================================================

static constexpr int      kQtipKLat             = 768;
static constexpr int      kQtipGroupSize        = 64;
static constexpr int      kQtipNumGroups        = kQtipKLat / kQtipGroupSize; // 12 groups of 64
static constexpr int      kQtipRowBytes         = kQtipNumGroups * 16;        // 192 B/row (2.000 bpw)
static constexpr int      kEoraRank             = 16;

// QTIP 3INST LCG constants (Tseng et al., NeurIPS 2024) + Sterbenz-exact +/-8.0h exponent pair
static constexpr uint32_t kQtip3InstLcgA        = 89226354u;  // 0x05517572u
static constexpr uint32_t kQtip3InstLcgB        = 64248484u;  // 0x03D45EA4u
static constexpr uint32_t kQtip3InstExpC        = 0xC8004800u;// bytes: [4]=0x00,[5]=0x48(+8h),[6]=0x00,[7]=0xC8(-8h)
static constexpr float    kQtip3InstInvStep     = 1.0f / 128.0f;

// Bent-function Rademacher sign mask for WHT-64 (matches chonk::kernels::kWht64BentSignMask)
static constexpr uint64_t kQtipWht64BentSignMask = 0x8777788878887888ULL;

// 24-byte EoRA-First Hybrid Row (128 rows = 3,072 B = 192 x uint4 coalesced burst!)
struct alignas(8) U16HybRow {
    __half  u0;          // bytes  0.. 1: Col 0 of U_16 in exact FP16 (~70% H_w1 energy)
    __half  u_scale;     // bytes  2.. 3: Per-row FP16 scale for cols 1..15 FP8 E4M3FN
    __half  perp_norm;   // bytes  4.. 5: Exact ||w_{r,perp}||_2 in FP16 (< 0.0h => dead row skip!)
    __half  qtip_row_sc; // bytes  6.. 7: Per-row QTIP-2b fallback scale (used when S_g64_ptrs == nullptr)
    uint8_t u_fp8[15];   // bytes  8..22: Cols 1..15 of U_16 in IEEE FP8 E4M3FN
    uint8_t pad_zero;    // byte      23: MUST be 0x00 (exact FP8 +0.0 for 8x fp8x2 unpack!)
};
static_assert(sizeof(U16HybRow) == 24, "U16HybRow must be exactly 24 bytes");
static_assert(alignof(U16HybRow) == 8, "U16HybRow must be 8-byte aligned");

// Optional per-layer descriptor convenience struct for model.cu integration
struct QtipEoraW1LayerPtrs {
    const uint4* const*     w_qtip_ptrs     = nullptr; // [E] each [N_mid, 12] uint4 (192 B/row)
    const U16HybRow* const* u16_hyb_ptrs    = nullptr; // [E] each [N_mid] U16HybRow (24 B/row)
    const __half* const*    s_g64_ptrs      = nullptr; // [E] nullable; each [N_mid, 12] __half (24 B/row)
    const float* const*     u_col_sc_ptrs   = nullptr; // [E] nullable; each [16] float per-col FP8 scales
    const __half*           v16_shared      = nullptr; // [16, 768] __half layer-shared orthonormal basis
    const uint32_t*         w1_alive_mask   = nullptr; // [E, N_mid/32] nullable dead-neuron bitmask
};

// ============================================================================
// 1. Low-Level Blackwell sm_121a Load, Reduce & FP8 Helpers
// ============================================================================

__device__ __forceinline__ uint4 qt_ld_evict_u4(const uint4* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint2 qt_ld_evict_u2(const uint2* ptr, uint64_t pol) {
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

__device__ __forceinline__ __half qt_ld_evict_h(const __half* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t raw;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(raw) : "l"(ptr), "l"(pol));
    return *reinterpret_cast<const __half*>(&raw);
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ float qt_reduce4(float v) {
    const uint32_t sub_mask = 0xFu << (threadIdx.x & 28);
    v += __shfl_xor_sync(sub_mask, v, 2, 4);
    v += __shfl_xor_sync(sub_mask, v, 1, 4);
    return v;
}

__device__ __forceinline__ float qt_reduce8(float v) {
    const uint32_t sub_mask = 0xFFu << (threadIdx.x & 24);
    v += __shfl_xor_sync(sub_mask, v, 4, 8);
    v += __shfl_xor_sync(sub_mask, v, 2, 8);
    v += __shfl_xor_sync(sub_mask, v, 1, 8);
    return v;
}

__device__ __forceinline__ float2 qt_fp8x2_to_f32x2(uint16_t raw2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

__host__ inline float qt_fp8_e4m3_to_f32_host(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val;
    if (e == 0u) {
        val = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        val = (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, static_cast<int>(e) - 7);
    }
    return s ? -val : val;
}

__host__ inline uint8_t qt_f32_to_fp8_e4m3_host(float x) {
    if (std::isnan(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    uint8_t best_code = 0u;
    float best_err = ax;
    for (uint8_t c = 1u; c <= 0x7Eu; ++c) {
        const float v = qt_fp8_e4m3_to_f32_host(c);
        const float err = std::fabs(ax - v);
        if (err < best_err || (err == best_err && (c & 1u) == 0u)) {
            best_err = err;
            best_code = c;
        }
    }
    return (best_code == 0u) ? 0u : static_cast<uint8_t>(sign | best_code);
}

// ============================================================================
// 2. Bit-Exact `3INST` Register-ALU Trellis Decoder (ZERO LUT, ZERO Spills!)
// ============================================================================

__host__ __device__ __forceinline__ void qtip_3inst_decode_state16_f32(
    uint32_t state16, float& w_lo, float& w_hi) {
    const uint32_t h  = (state16 & 0xFFFFu) * kQtip3InstLcgA + kQtip3InstLcgB;
    const int32_t  b0 = static_cast<int32_t>( h        & 0xFFu);
    const int32_t  b1 = static_cast<int32_t>((h >>  8) & 0xFFu);
    const int32_t  b2 = static_cast<int32_t>((h >> 16) & 0xFFu);
    const int32_t  b3 = static_cast<int32_t>((h >> 24) & 0xFFu);
    w_lo = static_cast<float>(b0 - b1) * kQtip3InstInvStep;
    w_hi = static_cast<float>(b2 - b3) * kQtip3InstInvStep;
}

// Device 4-ALU-Instruction `3INST` Decoder: 16-bit state -> __half2(w_lo, w_hi)
//   Inst 1: IMAD     h = state16 * 89226354u + 64248484u
//   Inst 2: PRMT.B32 a = {0x48, b2, 0x48, b0}   -> half2(+8.0 + b0/128, +8.0 + b2/128)
//   Inst 3: PRMT.B32 b = {0xC8, b3, 0xC8, b1}   -> half2(-8.0 - b1/128, -8.0 - b3/128)
//   Inst 4: HADD2    w = __hadd2(a, b)          -> half2((b0-b1)/128,   (b2-b3)/128)
//   Bit-exact to qtip_3inst_decode_state16_f32 for ALL 65,536 states (Sterbenz's lemma)!
__device__ __forceinline__ __half2 qtip_3inst_decode_state16(uint32_t state16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t h = state16 * kQtip3InstLcgA + kQtip3InstLcgB;
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, 0x5250;" : "=r"(a) : "r"(h), "r"(kQtip3InstExpC));
    asm("prmt.b32 %0, %1, %2, 0x7371;" : "=r"(b) : "r"(h), "r"(kQtip3InstExpC));
    return __hadd2(*reinterpret_cast<const __half2*>(&a),
                   *reinterpret_cast<const __half2*>(&b));
#else
    float lo, hi;
    qtip_3inst_decode_state16_f32(state16, lo, hi);
    return __floats2half2_rn(lo, hi);
#endif
}

__host__ __device__ __forceinline__ uint32_t qtip_extract_state16(
    uint32_t cur_word, uint32_t prev_word, int p) {
    if (p == 0) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 20u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 20) & 0xFFFFu;
#endif
    } else if (p == 1) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 24u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 24) & 0xFFFFu;
#endif
    } else if (p == 2) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 28u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 28) & 0xFFFFu;
#endif
    } else if (p == 3) {
        return cur_word & 0xFFFFu;
    } else if (p == 4) {
        return (cur_word >> 4) & 0xFFFFu;
    } else if (p == 5) {
        return (cur_word >> 8) & 0xFFFFu;
    } else if (p == 6) {
        return (cur_word >> 12) & 0xFFFFu;
    } else {
        return cur_word >> 16;
    }
}

// Decode 16x 2-bit trellis codes from a uint32_t stream -> 8 x __half2 (16 FP16 weights!)
__device__ __forceinline__ void qtip_3inst_decode_u32(
    uint32_t cur_word, __half2 (&out)[8], uint32_t prev_word = 0u) {
    out[0] = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 20u) & 0xFFFFu);
    out[1] = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 24u) & 0xFFFFu);
    out[2] = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 28u) & 0xFFFFu);
    out[3] = qtip_3inst_decode_state16( cur_word        & 0xFFFFu);
    out[4] = qtip_3inst_decode_state16((cur_word >>  4) & 0xFFFFu);
    out[5] = qtip_3inst_decode_state16((cur_word >>  8) & 0xFFFFu);
    out[6] = qtip_3inst_decode_state16((cur_word >> 12) & 0xFFFFu);
    out[7] = qtip_3inst_decode_state16( cur_word >> 16);
}

__device__ __forceinline__ void qtip_3inst_decode_u32_lo8(
    uint32_t cur_word, uint32_t prev_word,
    __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
    w0 = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 20u) & 0xFFFFu);
    w1 = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 24u) & 0xFFFFu);
    w2 = qtip_3inst_decode_state16(__funnelshift_r(prev_word, cur_word, 28u) & 0xFFFFu);
    w3 = qtip_3inst_decode_state16( cur_word & 0xFFFFu);
}

__device__ __forceinline__ void qtip_3inst_decode_u32_hi8(
    uint32_t cur_word,
    __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
    w0 = qtip_3inst_decode_state16((cur_word >>  4) & 0xFFFFu);
    w1 = qtip_3inst_decode_state16((cur_word >>  8) & 0xFFFFu);
    w2 = qtip_3inst_decode_state16((cur_word >> 12) & 0xFFFFu);
    w3 = qtip_3inst_decode_state16( cur_word >> 16);
}

__host__ __device__ inline void qtip_3inst_decode_u32_f32(
    uint32_t cur_word, uint32_t prev_word, float (&out)[16]) {
    for (int p = 0; p < 8; ++p) {
        const uint32_t st = qtip_extract_state16(cur_word, prev_word, p);
        qtip_3inst_decode_state16_f32(st, out[2 * p], out[2 * p + 1]);
    }
}

__host__ __device__ inline void qtip_3inst_decode_g64_f32(
    const uint4& g64, float (&out)[64]) {
    const uint32_t words[4] = {g64.x, g64.y, g64.z, g64.w};
    const uint32_t prevs[4] = {g64.w, g64.x, g64.y, g64.z};
    for (int wi = 0; wi < 4; ++wi) {
        float w16[16];
        qtip_3inst_decode_u32_f32(words[wi], prevs[wi], w16);
        for (int j = 0; j < 16; ++j) out[wi * 16 + j] = w16[j];
    }
}

// ============================================================================
// 3. Fast In-Register WHT-16 & Bent-WHT-64 Rotation Primitives
// ============================================================================

__device__ __forceinline__ float qtip_wht16_warp_f32(float v, int lane16) {
    const uint32_t m16 = 0xFFFFu << (threadIdx.x & 16);
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        const float o = __shfl_xor_sync(m16, v, s, 16);
        v = ((lane16 & s) != 0) ? (o - v) : (v + o);
    }
    return v * 0.25f;
}

__device__ __forceinline__ void qtip_wht64_bent_warp_f32(
    float& v0, float& v1, int wlane) {
    if ((kQtipWht64BentSignMask >> wlane) & 1ULL)        v0 = -v0;
    if ((kQtipWht64BentSignMask >> (wlane + 32)) & 1ULL) v1 = -v1;

#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        const bool hi = (wlane & s) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }

    const float a = v0;
    const float b = v1;
    v0 = (a + b) * 0.125f;
    v1 = (a - b) * 0.125f;
}

__host__ inline void qtip_wht64_bent_host_f64(const double* in64, double* out64) {
    double buf[64];
    for (int i = 0; i < 64; ++i) {
        const double sgn = ((kQtipWht64BentSignMask >> i) & 1ULL) ? -1.0 : 1.0;
        buf[i] = in64[i] * sgn;
    }
    for (int len = 1; len < 64; len <<= 1) {
        for (int base = 0; base < 64; base += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = buf[base + j];
                const double b = buf[base + j + len];
                buf[base + j]       = a + b;
                buf[base + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) out64[i] = buf[i] * 0.125;
}

// ============================================================================
// 4. Compact Register-Optimal QTIP-2b Group-64 Dot Helpers (0 Spills!)
// ============================================================================

__device__ __forceinline__ __half2 qt_hfma2_4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, const uint4& x8, __half2 acc) {
    acc = __hfma2(w0, *reinterpret_cast<const __half2*>(&x8.x), acc);
    acc = __hfma2(w1, *reinterpret_cast<const __half2*>(&x8.y), acc);
    acc = __hfma2(w2, *reinterpret_cast<const __half2*>(&x8.z), acc);
    acc = __hfma2(w3, *reinterpret_cast<const __half2*>(&x8.w), acc);
    return acc;
}

__device__ __forceinline__ void qtip_dot_g64_1tok(
    const uint4& g64,
    float sc,
    const uint4 (&sX_tok)[8][12],
    int g,
    float& acc) {

    __half2 bd = __float2half2_rn(0.0f);
    __half2 w0, w1, w2, w3;

    // Word 0 (prev = g64.w)
    qtip_3inst_decode_u32_lo8(g64.x, g64.w, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[0][g], bd);
    qtip_3inst_decode_u32_hi8(g64.x, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[1][g], bd);

    // Word 1 (prev = g64.x)
    qtip_3inst_decode_u32_lo8(g64.y, g64.x, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[2][g], bd);
    qtip_3inst_decode_u32_hi8(g64.y, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[3][g], bd);

    // Word 2 (prev = g64.y)
    qtip_3inst_decode_u32_lo8(g64.z, g64.y, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[4][g], bd);
    qtip_3inst_decode_u32_hi8(g64.z, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[5][g], bd);

    // Word 3 (prev = g64.z)
    qtip_3inst_decode_u32_lo8(g64.w, g64.z, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[6][g], bd);
    qtip_3inst_decode_u32_hi8(g64.w, w0, w1, w2, w3);
    bd = qt_hfma2_4(w0, w1, w2, w3, sX_tok[7][g], bd);

    const float2 d2 = __half22float2(bd);
    acc = fmaf(d2.x + d2.y, sc, acc);
}

template <int MAX_M>
__device__ __forceinline__ void qtip_dot_g64_2tok(
    const uint4& g64,
    float sc,
    const uint4 (&sX)[MAX_M][8][12],
    int g,
    int t0, int t1,
    float& a0, float& a1) {

    const uint32_t words[4] = {g64.x, g64.y, g64.z, g64.w};
    const uint32_t prevs[4] = {g64.w, g64.x, g64.y, g64.z};
    __half2 d0 = __float2half2_rn(0.0f);
    __half2 d1 = __float2half2_rn(0.0f);

#pragma unroll 1
    for (int wi = 0; wi < 4; ++wi) {
        __half2 w0, w1, w2, w3;
        qtip_3inst_decode_u32_lo8(words[wi], prevs[wi], w0, w1, w2, w3);
        d0 = qt_hfma2_4(w0, w1, w2, w3, sX[t0][wi * 2][g], d0);
        d1 = qt_hfma2_4(w0, w1, w2, w3, sX[t1][wi * 2][g], d1);

        qtip_3inst_decode_u32_hi8(words[wi], w0, w1, w2, w3);
        d0 = qt_hfma2_4(w0, w1, w2, w3, sX[t0][wi * 2 + 1][g], d0);
        d1 = qt_hfma2_4(w0, w1, w2, w3, sX[t1][wi * 2 + 1][g], d1);
    }
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    a0 = fmaf(f0.x + f0.y, sc, a0);
    a1 = fmaf(f1.x + f1.y, sc, a1);
}

// ============================================================================
// 5. Single-Pass Multi-Token Step 0 (Reads V_16 ONCE across ALL M tokens,
//    0 extra SMEM via in-place s_x_rot transform, 8x-16x less L2 traffic!)
// ============================================================================
template <int MAX_M, bool PROJECT_X_PERP>
__device__ __forceinline__ void qtip_eora_step0_prep_tokens(
    const __half* __restrict__ X_lat_h,        // [M, 768] FP16
    const __half* __restrict__ V16_shared,     // [16, 768] FP16 orthonormal basis
    int eff_M,
    float (&s_z_raw)[MAX_M][kEoraRank],        // Output: exact V_16 @ x[m]
    float (&s_x_pnorm)[MAX_M],                 // Output: exact ||x_perp[m]||_2
    uint4 (&s_x_rot)[MAX_M][8][12]) {          // Output: bank-conflict-free WHT-64(x_perp[m])

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..3
    const int wlane = tid & 31;   // 0..31
    const int grp8  = tid >> 3;   // 0..15 (16 rows of V_16)
    const int lane8 = tid & 7;    // 0..7

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(X_lat_h);

    // 5a. Load X_lat_h[0..eff_M-1] directly into s_x_rot[m][sub][g] (raw!) & compute ||x[m]||^2
    if (tid < 96) {
        const int g   = tid >> 3; // 0..11
        const int sub = tid & 7;  // 0..7
        for (int m = 0; m < eff_M; ++m) {
            const uint4 xv = chonk::kernels::ld_nc_u4(x_u4_all + static_cast<size_t>(m) * 96u + tid);
            s_x_rot[m][sub][g] = xv;
        }
    }
    __syncthreads();

    // 5b. Compute ||x[m]||^2 (for each m) & z_eora[m][0..15] = V_16 @ x[m] reading V_16 ONCE!
    //     Process tokens in chunks of up to 8 to keep register footprint tiny (0 spills even at M=16!)
    const uint4* v_row_u4 = reinterpret_cast<const uint4*>(
        V16_shared + static_cast<size_t>(grp8) * kQtipKLat);

    constexpr int CHUNK_M = (MAX_M <= 8) ? MAX_M : 8;
    for (int m0 = 0; m0 < eff_M; m0 += CHUNK_M) {
        const int mc = (eff_M - m0 < CHUNK_M) ? (eff_M - m0) : CHUNK_M;
        float z_acc[CHUNK_M];
        float x_sq[CHUNK_M];
#pragma unroll
        for (int j = 0; j < CHUNK_M; ++j) { z_acc[j] = 0.0f; x_sq[j] = 0.0f; }

#pragma unroll 2
        for (int c = 0; c < 12; ++c) {
            const int u4_idx = c * 8 + lane8;
            const int g   = u4_idx >> 3;
            const int sub = u4_idx & 7;
            // Read V_16 ONCE and dot against all mc tokens in this chunk!
            const uint4 vv = chonk::kernels::ld_nc_u4(v_row_u4 + u4_idx);
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
            const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
            const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));

            for (int j = 0; j < mc; ++j) {
                const uint4 xv = s_x_rot[m0 + j][sub][g];
                const float2 xf0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 xf1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 xf2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 xf3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));

                z_acc[j] = fmaf(vf0.x, xf0.x, z_acc[j]);
                z_acc[j] = fmaf(vf0.y, xf0.y, z_acc[j]);
                z_acc[j] = fmaf(vf1.x, xf1.x, z_acc[j]);
                z_acc[j] = fmaf(vf1.y, xf1.y, z_acc[j]);
                z_acc[j] = fmaf(vf2.x, xf2.x, z_acc[j]);
                z_acc[j] = fmaf(vf2.y, xf2.y, z_acc[j]);
                z_acc[j] = fmaf(vf3.x, xf3.x, z_acc[j]);
                z_acc[j] = fmaf(vf3.y, xf3.y, z_acc[j]);

                // Only group 0 computes ||x[m]||^2 (avoids extra warp reductions!)
                if (grp8 == 0) {
                    x_sq[j] = fmaf(xf0.x, xf0.x, x_sq[j]);
                    x_sq[j] = fmaf(xf0.y, xf0.y, x_sq[j]);
                    x_sq[j] = fmaf(xf1.x, xf1.x, x_sq[j]);
                    x_sq[j] = fmaf(xf1.y, xf1.y, x_sq[j]);
                    x_sq[j] = fmaf(xf2.x, xf2.x, x_sq[j]);
                    x_sq[j] = fmaf(xf2.y, xf2.y, x_sq[j]);
                    x_sq[j] = fmaf(xf3.x, xf3.x, x_sq[j]);
                    x_sq[j] = fmaf(xf3.y, xf3.y, x_sq[j]);
                }
            }
        }
        for (int j = 0; j < mc; ++j) {
            const float zv = qt_reduce8(z_acc[j]);
            if (lane8 == 0) s_z_raw[m0 + j][grp8] = zv;
            if (grp8 == 0) {
                const float sqv = qt_reduce8(x_sq[j]);
                if (lane8 == 0) s_x_pnorm[m0 + j] = sqv; // Temp store ||x[m]||^2
            }
        }
    }
    __syncthreads();

    // 5c. Finalize exact x_perp_norm[m] = sqrt(max(0, ||x[m]||^2 - ||z_eora[m]||^2)) in parallel!
    if (tid < eff_M) {
        float z_n2 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kEoraRank; ++r) {
            const float zr = s_z_raw[tid][r];
            z_n2 = fmaf(zr, zr, z_n2);
        }
        s_x_pnorm[tid] = sqrtf(fmaxf(0.0f, s_x_pnorm[tid] - z_n2));
    }

    // 5d. In-place project x_perp = x - V_16^T z_eora (reading V_16 ONCE per group!) + Bent-WHT-64!
    for (int m0 = 0; m0 < eff_M; m0 += CHUNK_M) {
        const int mc = (eff_M - m0 < CHUNK_M) ? (eff_M - m0) : CHUNK_M;
#pragma unroll 1
        for (int gi = 0; gi < 3; ++gi) {
            const int g  = warp + gi * 4; // 0..11 (each warp owns 3 disjoint groups!)
            const int k0 = g * 64 + wlane;
            const int k1 = k0 + 32;
            const int sub0 = wlane >> 3;
            const int sub1 = 4 + sub0;
            const int off  = wlane & 7;

            float v0[CHUNK_M], v1[CHUNK_M];
            for (int j = 0; j < mc; ++j) {
                v0[j] = __half2float(reinterpret_cast<const __half*>(&s_x_rot[m0 + j][sub0][g])[off]);
                v1[j] = __half2float(reinterpret_cast<const __half*>(&s_x_rot[m0 + j][sub1][g])[off]);
            }

            if constexpr (PROJECT_X_PERP) {
#pragma unroll 4
                for (int r = 0; r < kEoraRank; ++r) {
                    const __half* vr = V16_shared + static_cast<size_t>(r) * kQtipKLat;
                    const float vr0 = __half2float(__ldg(vr + k0));
                    const float vr1 = __half2float(__ldg(vr + k1));
                    for (int j = 0; j < mc; ++j) {
                        const float zr = s_z_raw[m0 + j][r];
                        v0[j] = fmaf(-vr0, zr, v0[j]);
                        v1[j] = fmaf(-vr1, zr, v1[j]);
                    }
                }
            }

            for (int j = 0; j < mc; ++j) {
                qtip_wht64_bent_warp_f32(v0[j], v1[j], wlane);
                reinterpret_cast<__half*>(&s_x_rot[m0 + j][sub0][g])[off] = __float2half_rn(v0[j]);
                reinterpret_cast<__half*>(&s_x_rot[m0 + j][sub1][g])[off] = __float2half_rn(v1[j]);
            }
        }
    }
    __syncthreads();
}

// Compact 4-register EoRA dot product directly from packed FP8 uint32[4]
__device__ __forceinline__ float qtip_eora_dot_packed(
    float u0_f,
    float u_scale_f,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const float (&z_row)[kEoraRank]) {

    float tail = 0.0f;
    {
        const float2 p0 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w0 & 0xFFFFu));
        const float2 p1 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w0 >> 16));
        tail = fmaf(p0.x, z_row[ 1], tail);
        tail = fmaf(p0.y, z_row[ 2], tail);
        tail = fmaf(p1.x, z_row[ 3], tail);
        tail = fmaf(p1.y, z_row[ 4], tail);
    }
    {
        const float2 p2 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w1 & 0xFFFFu));
        const float2 p3 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w1 >> 16));
        tail = fmaf(p2.x, z_row[ 5], tail);
        tail = fmaf(p2.y, z_row[ 6], tail);
        tail = fmaf(p3.x, z_row[ 7], tail);
        tail = fmaf(p3.y, z_row[ 8], tail);
    }
    {
        const float2 p4 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w2 & 0xFFFFu));
        const float2 p5 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w2 >> 16));
        tail = fmaf(p4.x, z_row[ 9], tail);
        tail = fmaf(p4.y, z_row[10], tail);
        tail = fmaf(p5.x, z_row[11], tail);
        tail = fmaf(p5.y, z_row[12], tail);
    }
    {
        const float2 p6 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w3 & 0xFFFFu));
        const float2 p7 = qt_fp8x2_to_f32x2(static_cast<uint16_t>(w3 >> 16));
        tail = fmaf(p6.x, z_row[13], tail);
        tail = fmaf(p6.y, z_row[14], tail);
        tail = fmaf(p7.x, z_row[15], tail);
    }
    return fmaf(u0_f, z_row[0], u_scale_f * tail);
}

// ============================================================================
// 6a. M=1 Zero-Spill 2-Phase Tiled-128 QTIP-2b + EoRA-First W1 Kernel
//     - TILE_R = 128 -> ALL 128 threads active in Phase 1 (0 idle warps!),
//       ~25..38 survivors -> full 32-group Phase 2 wave, 2x fewer barriers!
//     - SMEM: ~5.5 KiB -> 8 CTAs/SM max occupancy on GB10 (sm_121a)!
// ============================================================================
template <bool PROJECT_X_PERP = true, int TILE_R = 128>
__global__ void __launch_bounds__(128, 6) moe_w1_qtip_eora_v10_t1_kernel(
    const uint4* const*     __restrict__ W_qtip_ptrs,   // [E] each [N_mid, 12] uint4 (192 B/row)
    const U16HybRow* const* __restrict__ U16_hyb_ptrs,  // [E] each [N_mid] U16HybRow (24 B/row)
    const __half* const*    __restrict__ S_g64_ptrs,    // [E] nullable; each [N_mid, 12] __half
    const float* const*     __restrict__ U_col_sc_ptrs, // [E] nullable; each [16] float
    const __half*           __restrict__ V16_shared,    // [16, 768] __half orthonormal basis
    const int32_t*          __restrict__ topk_ids,      // [TOP_K]
    const __half*           __restrict__ X_lat_h,       // [768] FP16
    __half*                 __restrict__ H_mid_h,       // [TOP_K, N_mid] FP16 (clamped_relu2 * 0.25f)
    int top_k,
    int N_mid,
    int K_lat,
    float c_eora,                                       // 0.0f = full decode; 1.0f = exact; 0.40..0.60 = conformal
    float tau_z,                                        // Default 0.0f
    float clamp_scale,                                  // Default 16.0f
    const uint32_t*         __restrict__ w1_alive_mask  = nullptr,
    uint64_t*               __restrict__ d_skip_stats   = nullptr) {

    (void)K_lat;
    static_assert(TILE_R == 64 || TILE_R == 128, "TILE_R must be 64 or 128");
    constexpr int TILE_U4 = (TILE_R * 24) / 16; // 96 (64) or 192 (128)

    const int tid   = threadIdx.x;
    const int wlane = tid & 31;
    const int grp4  = tid >> 2;  // 0..31 -> 32 groups of 4 lanes
    const int lane4 = tid & 3;   // 0..3

    const bool  do_early = (c_eora > 0.0f && c_eora < 50.0f);
    const float c_eff    = (c_eora >= 1.0f) ? (c_eora * 1.008f) : c_eora;
    const float eps_e    = (c_eora >= 1.0f) ? 1e-4f : 0.0f;

    __shared__ uint4    s_x_rot[1][8][12]; // 1,536 B
    __shared__ float    s_z_raw[1][kEoraRank];
    __shared__ float    s_z_eff[kEoraRank];
    __shared__ float    s_x_pnorm[1];
    __shared__ uint4    s_u16_u4[TILE_U4]; // 3,072 B for TILE_R=128
    __shared__ float    s_y_eora[TILE_R];  // 512 B for TILE_R=128
    __shared__ uint8_t  s_surv_loc[TILE_R];
    __shared__ uint32_t s_n_surv;

    // Step 0: ONCE per CTA!
    qtip_eora_step0_prep_tokens<1, PROJECT_X_PERP>(
        X_lat_h, V16_shared, 1,
        s_z_raw, s_x_pnorm, s_x_rot);

    const float x_pn = s_x_pnorm[0];
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const int n_tiles = (N_mid + TILE_R - 1) / TILE_R;
    const int total_tiles = top_k * n_tiles;
    const int g0 = lane4;
    const int g1 = lane4 + 4;
    const int g2 = lane4 + 8;

    int prev_exp = -2;

    for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles; tile_id += static_cast<int>(gridDim.x)) {
        const int slot      = tile_id / n_tiles;
        const int t_idx     = tile_id - slot * n_tiles;
        const int exp_id    = topk_ids[slot];
        const int tile_row0 = t_idx * TILE_R;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;
        const int tile_rows = tile_end - tile_row0;
        __half* h_out = H_mid_h + static_cast<size_t>(slot) * static_cast<size_t>(N_mid);

        if (exp_id < 0) {
            for (int r = tile_row0 + tid; r < tile_end; r += 128) h_out[r] = __float2half_rn(0.0f);
            continue;
        }

        __syncthreads();
        if (exp_id != prev_exp) {
            if (tid < kEoraRank) {
                const float cs = (U_col_sc_ptrs != nullptr && U_col_sc_ptrs[exp_id] != nullptr)
                    ? __ldg(U_col_sc_ptrs[exp_id] + tid) : 1.0f;
                s_z_eff[tid] = s_z_raw[0][tid] * cs;
            }
            prev_exp = exp_id;
        }
        if (tid == 0) s_n_surv = 0u;

        // Check w1_alive_mask across the TILE_R rows
        const uint32_t* alive_e = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;
        uint32_t alive_w = 0xFFFFFFFFu;
        bool any_alive_tile = true;
        if (alive_e != nullptr) {
            const uint32_t a0 = __ldg(alive_e + ((tile_row0 +  0) >> 5));
            const uint32_t a1 = (tile_row0 + 32 < N_mid) ? __ldg(alive_e + ((tile_row0 + 32) >> 5)) : 0u;
            uint32_t a2 = 0u, a3 = 0u;
            if constexpr (TILE_R == 128) {
                a2 = (tile_row0 + 64 < N_mid) ? __ldg(alive_e + ((tile_row0 + 64) >> 5)) : 0u;
                a3 = (tile_row0 + 96 < N_mid) ? __ldg(alive_e + ((tile_row0 + 96) >> 5)) : 0u;
            }
            any_alive_tile = ((a0 | a1 | a2 | a3) != 0u);
            const int w_id = tid >> 5;
            alive_w = (w_id == 0) ? a0 : ((w_id == 1) ? a1 : ((w_id == 2) ? a2 : a3));
        }

        if (!any_alive_tile) {
            if (tid < tile_rows) h_out[tile_row0 + tid] = __float2half_rn(0.0f);
            if (d_skip_stats != nullptr && tid == 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]),
                          static_cast<unsigned long long>(tile_rows));
            }
            continue;
        }

        // ---- PHASE 1: Coalesced 128-bit EoRA Burst Load (ONLY 24 B/row!) ----
        const U16HybRow* u16_base = U16_hyb_ptrs[exp_id] + tile_row0;
        if (tile_rows == TILE_R) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(u16_base);
            for (int i = tid; i < TILE_U4; i += 128) {
                s_u16_u4[i] = qt_ld_evict_u4(src_u4 + i, l2_pol);
            }
        } else {
            const int n_u2 = tile_rows * 3;
            uint2* dst_u2 = reinterpret_cast<uint2*>(s_u16_u4);
            const uint2* src_u2 = reinterpret_cast<const uint2*>(u16_base);
            for (int i = tid; i < n_u2; i += 128) dst_u2[i] = qt_ld_evict_u2(src_u2 + i, l2_pol);
        }
        __syncthreads();

        // All TILE_R threads (ALL 128 threads for TILE_R=128!) screen 1 row each in parallel!
        if (tid < TILE_R) {
            const int loc_r  = tid;
            const int row    = tile_row0 + loc_r;
            const bool valid = (loc_r < tile_rows);
            bool alive = valid && (((alive_w >> wlane) & 1u) != 0u);

            bool surv = false;
            bool dead_sk = false;
            bool eora_sk = false;

            if (alive) {
                const U16HybRow& ur = reinterpret_cast<const U16HybRow*>(s_u16_u4)[loc_r];
                const float pnorm = __half2float(ur.perp_norm);
                if (pnorm < 0.0f) {
                    alive = false;
                    dead_sk = true;
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ur.u_fp8);
                    const float ye = qtip_eora_dot_packed(
                        __half2float(ur.u0), __half2float(ur.u_scale),
                        p32[0], p32[1], p32[2], p32[3], s_z_eff);
                    s_y_eora[loc_r] = ye;

                    if (do_early) {
                        const float ub = fmaf(c_eff, pnorm * x_pn, ye);
                        if (ub + eps_e > tau_z) surv = true;
                        else eora_sk = true;
                    } else {
                        surv = true;
                    }
                }
            } else if (valid) {
                dead_sk = true;
            }

            if (valid && !surv) {
                h_out[row] = __float2half_rn(0.0f);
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

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);
        if (n_surv == 0) continue;

        // ---- PHASE 2: 100% Warp-Coherent Survivors Only (32 groups x 4 lanes!) ----
        const uint4* w_qtip_base    = W_qtip_ptrs[exp_id];
        const __half* s_g64_base    = (S_g64_ptrs != nullptr) ? S_g64_ptrs[exp_id] : nullptr;
        const U16HybRow* s_u16_rows = reinterpret_cast<const U16HybRow*>(s_u16_u4);

        for (int idx = grp4; idx < n_surv; idx += 32) {
            const int loc_r = static_cast<int>(s_surv_loc[idx]);
            const int s_row = tile_row0 + loc_r;

            const uint4* w_row = w_qtip_base + static_cast<size_t>(s_row) * 12u;
            const uint4 q0 = qt_ld_evict_u4(w_row + g0, l2_pol);
            const uint4 q1 = qt_ld_evict_u4(w_row + g1, l2_pol);
            const uint4 q2 = qt_ld_evict_u4(w_row + g2, l2_pol);

            float sc0, sc1, sc2;
            if (s_g64_base != nullptr) {
                const __half* sr = s_g64_base + static_cast<size_t>(s_row) * 12u;
                sc0 = __half2float(qt_ld_evict_h(sr + g0, l2_pol));
                sc1 = __half2float(qt_ld_evict_h(sr + g1, l2_pol));
                sc2 = __half2float(qt_ld_evict_h(sr + g2, l2_pol));
            } else {
                const float rsc = __half2float(s_u16_rows[loc_r].qtip_row_sc);
                sc0 = rsc; sc1 = rsc; sc2 = rsc;
            }

            float acc = 0.0f;
            qtip_dot_g64_1tok(q0, sc0, s_x_rot[0], g0, acc);
            qtip_dot_g64_1tok(q1, sc1, s_x_rot[0], g1, acc);
            qtip_dot_g64_1tok(q2, sc2, s_x_rot[0], g2, acc);
            acc = qt_reduce4(acc);

            if (lane4 == 0) {
                const float z_tot = acc + s_y_eora[loc_r];
                const float h = chonk::kernels::clamped_relu2(z_tot, clamp_scale);
                h_out[s_row] = __float2half_rn(h * 0.25f);
            }
        }
    }
}

// ============================================================================
// 6b. Unified M=1..16 Zero-Spill 2-Phase Tiled-128/64 QTIP-2b + EoRA-First Kernel
//     - TILE_R=128 for M <= 8 (all 128 threads active in Phase 1, 2x fuller Phase 2!)
//     - TILE_R=64  for M = 9..16 (keeps SMEM <= 32 KiB -> 3-4 CTAs/SM!)
//     - Single-pass V_16 Step 0 (8x-16x less L2 traffic!) | LPT ordering | 0 Spills!
// ============================================================================
template <int MAX_M, bool USE_LIST_DEDUP = false, bool PROJECT_X_PERP = true, int TILE_R = 128>
__global__ void __launch_bounds__(128, 4) moe_w1_qtip_eora_v10_kernel(
    const uint4* const*     __restrict__ W_qtip_ptrs,   // [E] each [N_mid, 12] uint4 (192 B/row)
    const U16HybRow* const* __restrict__ U16_hyb_ptrs,  // [E] each [N_mid] U16HybRow (24 B/row)
    const __half* const*    __restrict__ S_g64_ptrs,    // [E] nullable; each [N_mid, 12] __half
    const float* const*     __restrict__ U_col_sc_ptrs, // [E] nullable; each [16] float
    const __half*           __restrict__ V16_shared,    // [16, 768] __half orthonormal basis
    const int32_t*          __restrict__ d_num_unique,  // [1]
    const int32_t*          __restrict__ d_unique_exp,  // [max_u]
    const uint8_t*          __restrict__ d_unique_mask, // [max_u] (used iff !USE_LIST_DEDUP)
    const int32_t*          __restrict__ d_unique_slot, // [max_u * slot_stride]
    const int32_t*          __restrict__ d_u_cnt,       // [max_u] (used iff USE_LIST_DEDUP)
    const int32_t*          __restrict__ d_u_toks,      // [max_u * slot_stride]
    const int32_t*          __restrict__ d_u_slots,     // [max_u * slot_stride]
    const __half*           __restrict__ X_lat_h,       // [M, 768] FP16
    __half*                 __restrict__ H_mid_h,       // [M * TOP_K, N_mid] FP16 (clamped_relu2 * 0.25f)
    int M_tokens,
    int slot_stride,
    int N_mid,
    int K_lat,
    float c_eora,
    float tau_z,
    float clamp_scale,
    const uint32_t*         __restrict__ w1_alive_mask  = nullptr,
    uint64_t*               __restrict__ d_skip_stats   = nullptr) {

    (void)K_lat;
    static_assert(TILE_R == 64 || TILE_R == 128, "TILE_R must be 64 or 128");
    constexpr int TILE_U4 = (TILE_R * 24) / 16;

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid   = threadIdx.x;
    const int wlane = tid & 31;
    const int grp4  = tid >> 2;  // 0..31 -> 32 groups of 4 lanes
    const int lane4 = tid & 3;   // 0..3

    const bool  do_early = (c_eora > 0.0f && c_eora < 50.0f);
    const float c_eff    = (c_eora >= 1.0f) ? (c_eora * 1.008f) : c_eora;
    const float eps_e    = (c_eora >= 1.0f) ? 1e-4f : 0.0f;

    __shared__ uint8_t s_cnt_lpt[160];
    __shared__ uint8_t s_u_order[160];
    const bool use_lpt = (U <= 160);
    if (use_lpt) {
        for (int u = tid; u < U; u += 128) {
            uint8_t c_val;
            if constexpr (USE_LIST_DEDUP) {
                int cv = d_u_cnt[u];
                c_val = static_cast<uint8_t>((cv > MAX_M) ? MAX_M : ((cv < 0) ? 0 : cv));
            } else {
                c_val = static_cast<uint8_t>(__popc(static_cast<uint32_t>(d_unique_mask[u])));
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

    __shared__ uint4    s_x_rot[MAX_M][8][12];         // 1.5 KiB * MAX_M
    __shared__ float    s_z_raw[MAX_M][kEoraRank];     // 64 B * MAX_M
    __shared__ float    s_z_eff[MAX_M][kEoraRank];     // 64 B * MAX_M (pre-scaled by U_col_sc!)
    __shared__ float    s_x_pnorm[MAX_M];              // 4 B * MAX_M
    __shared__ int      s_act_toks[MAX_M];
    __shared__ int      s_act_slots[MAX_M];
    __shared__ int      s_cnt;
    __shared__ int      s_exp_id;
    __shared__ uint4    s_u16_u4[TILE_U4];             // 3,072 B (128) or 1,536 B (64)
    __shared__ float    s_y_eora[TILE_R][MAX_M];       // 512 B * MAX_M (128) or 256 B * MAX_M (64)
    __shared__ uint8_t  s_surv_loc[TILE_R];
    __shared__ uint32_t s_n_surv;

    const int eff_M = (M_tokens < MAX_M) ? M_tokens : MAX_M;

    // Step 0: Single-pass V_16 load ONCE per CTA!
    qtip_eora_step0_prep_tokens<MAX_M, PROJECT_X_PERP>(
        X_lat_h, V16_shared, eff_M,
        s_z_raw, s_x_pnorm, s_x_rot);

    // Initialize s_z_eff = s_z_raw when U_col_sc_ptrs == nullptr (so we NEVER touch it in tile loop!)
    if (U_col_sc_ptrs == nullptr) {
        for (int idx = tid; idx < eff_M * kEoraRank; idx += 128) {
            const int m = idx >> 4;
            const int r = idx & 15;
            s_z_eff[m][r] = s_z_raw[m][r];
        }
        __syncthreads();
    }

    const int n_tiles     = (N_mid + TILE_R - 1) / TILE_R;
    const int total_tiles = U * n_tiles;
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const int g0 = lane4;
    const int g1 = lane4 + 4;
    const int g2 = lane4 + 8;

    int prev_u = -1;

    for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles; tile_id += static_cast<int>(gridDim.x)) {
        const int u_ord    = tile_id / n_tiles;
        const int tile_idx = tile_id - u_ord * n_tiles;
        const int u        = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;

        __syncthreads();
        if (tid == 0) {
            if (u != prev_u) {
                s_exp_id = d_unique_exp[u];
                if constexpr (USE_LIST_DEDUP) {
                    int c = d_u_cnt[u];
                    if (c > MAX_M) c = MAX_M;
                    for (int i = 0; i < c; ++i) {
                        s_act_toks[i]  = d_u_toks[u * slot_stride + i];
                        s_act_slots[i] = d_u_slots[u * slot_stride + i];
                    }
                    s_cnt = c;
                } else {
                    int c = 0;
                    uint32_t mm = static_cast<uint32_t>(d_unique_mask[u]);
                    while (mm != 0u && c < MAX_M) {
                        const int t = __ffs(static_cast<int>(mm)) - 1;
                        mm &= (mm - 1u);
                        s_act_toks[c]  = t;
                        s_act_slots[c] = d_unique_slot[u * slot_stride + t];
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
            for (int idx = tid; idx < cnt * kEoraRank; idx += 128) {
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

        // Optional w1_alive_mask fast tile skip
        const uint32_t* alive_e = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;
        uint32_t alive_w = 0xFFFFFFFFu;
        bool any_alive_tile = true;
        if (alive_e != nullptr) {
            const uint32_t a0 = __ldg(alive_e + ((tile_row0 +  0) >> 5));
            const uint32_t a1 = (tile_row0 + 32 < N_mid) ? __ldg(alive_e + ((tile_row0 + 32) >> 5)) : 0u;
            uint32_t a2 = 0u, a3 = 0u;
            if constexpr (TILE_R == 128) {
                a2 = (tile_row0 + 64 < N_mid) ? __ldg(alive_e + ((tile_row0 + 64) >> 5)) : 0u;
                a3 = (tile_row0 + 96 < N_mid) ? __ldg(alive_e + ((tile_row0 + 96) >> 5)) : 0u;
            }
            any_alive_tile = ((a0 | a1 | a2 | a3) != 0u);
            const int w_id = tid >> 5;
            alive_w = (w_id == 0) ? a0 : ((w_id == 1) ? a1 : ((w_id == 2) ? a2 : a3));
        }

        if (!any_alive_tile) {
            if (tid < tile_rows) {
                for (int i = 0; i < cnt; ++i) {
                    H_mid_h[static_cast<size_t>(s_act_slots[i]) * static_cast<size_t>(N_mid) + tile_row0 + tid] =
                        __float2half_rn(0.0f);
                }
            }
            if (d_skip_stats != nullptr && tid == 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]),
                          static_cast<unsigned long long>(tile_rows));
            }
            continue;
        }

        // ---- PHASE 1: Coalesced 128-bit EoRA Burst Load (ONLY 24 B/row!) ----
        const U16HybRow* u16_base = U16_hyb_ptrs[exp_id] + tile_row0;
        if (tile_rows == TILE_R) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(u16_base);
            for (int i = tid; i < TILE_U4; i += 128) {
                s_u16_u4[i] = qt_ld_evict_u4(src_u4 + i, l2_pol);
            }
        } else {
            const int n_u2 = tile_rows * 3;
            uint2* dst_u2 = reinterpret_cast<uint2*>(s_u16_u4);
            const uint2* src_u2 = reinterpret_cast<const uint2*>(u16_base);
            for (int i = tid; i < n_u2; i += 128) dst_u2[i] = qt_ld_evict_u2(src_u2 + i, l2_pol);
        }
        __syncthreads();

        const int t0_fast = s_act_toks[0];
        const int s0_fast = s_act_slots[0];
        const int s1_fast = (cnt >= 2) ? s_act_slots[1] : s0_fast;

        if (tid < TILE_R) {
            const int loc_r  = tid;
            const int row    = tile_row0 + loc_r;
            const bool valid = (loc_r < tile_rows);
            bool alive = valid && (((alive_w >> wlane) & 1u) != 0u);

            bool surv = false;
            bool dead_sk = false;
            bool eora_sk = false;

            if (alive) {
                const U16HybRow& ur = reinterpret_cast<const U16HybRow*>(s_u16_u4)[loc_r];
                const float pnorm = __half2float(ur.perp_norm);
                if (pnorm < 0.0f) {
                    alive = false;
                    dead_sk = true;
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ur.u_fp8);
                    const uint32_t pw0 = p32[0], pw1 = p32[1], pw2 = p32[2], pw3 = p32[3];
                    const float u0_f = __half2float(ur.u0);
                    const float u_scale_f = __half2float(ur.u_scale);

                    bool any_surv = !do_early;
                    for (int i = 0; i < cnt; ++i) {
                        const int t = s_act_toks[i];
                        const float ye = qtip_eora_dot_packed(u0_f, u_scale_f, pw0, pw1, pw2, pw3, s_z_eff[t]);
                        s_y_eora[loc_r][i] = ye;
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

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);
        if (n_surv == 0) continue;

        // ---- PHASE 2: 100% Warp-Coherent Survivors Only (32 groups x 4 lanes!) ----
        const uint4* w_qtip_base    = W_qtip_ptrs[exp_id];
        const __half* s_g64_base    = (S_g64_ptrs != nullptr) ? S_g64_ptrs[exp_id] : nullptr;
        const U16HybRow* s_u16_rows = reinterpret_cast<const U16HybRow*>(s_u16_u4);

        for (int idx = grp4; idx < n_surv; idx += 32) {
            const int loc_r = static_cast<int>(s_surv_loc[idx]);
            const int s_row = tile_row0 + loc_r;

            const uint4* w_row = w_qtip_base + static_cast<size_t>(s_row) * 12u;
            const uint4 q0 = qt_ld_evict_u4(w_row + g0, l2_pol);
            const uint4 q1 = qt_ld_evict_u4(w_row + g1, l2_pol);
            const uint4 q2 = qt_ld_evict_u4(w_row + g2, l2_pol);

            float sc0, sc1, sc2;
            if (s_g64_base != nullptr) {
                const __half* sr = s_g64_base + static_cast<size_t>(s_row) * 12u;
                sc0 = __half2float(qt_ld_evict_h(sr + g0, l2_pol));
                sc1 = __half2float(qt_ld_evict_h(sr + g1, l2_pol));
                sc2 = __half2float(qt_ld_evict_h(sr + g2, l2_pol));
            } else {
                const float rsc = __half2float(s_u16_rows[loc_r].qtip_row_sc);
                sc0 = rsc; sc1 = rsc; sc2 = rsc;
            }

            if (cnt == 1) {
                float a0 = 0.0f;
                qtip_dot_g64_1tok(q0, sc0, s_x_rot[t0_fast], g0, a0);
                qtip_dot_g64_1tok(q1, sc1, s_x_rot[t0_fast], g1, a0);
                qtip_dot_g64_1tok(q2, sc2, s_x_rot[t0_fast], g2, a0);
                a0 = qt_reduce4(a0);
                if (lane4 == 0) {
                    const float z0 = a0 + s_y_eora[loc_r][0];
                    H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + s_row] =
                        __float2half_rn(chonk::kernels::clamped_relu2(z0, clamp_scale) * 0.25f);
                }
            } else {
                for (int bi = 0; bi < cnt; bi += 2) {
                    const int t0 = s_act_toks[bi];
                    if (bi + 1 < cnt) {
                        const int t1 = s_act_toks[bi + 1];
                        float a0 = 0.0f, a1 = 0.0f;
                        qtip_dot_g64_2tok<MAX_M>(q0, sc0, s_x_rot, g0, t0, t1, a0, a1);
                        qtip_dot_g64_2tok<MAX_M>(q1, sc1, s_x_rot, g1, t0, t1, a0, a1);
                        qtip_dot_g64_2tok<MAX_M>(q2, sc2, s_x_rot, g2, t0, t1, a0, a1);
                        a0 = qt_reduce4(a0);
                        a1 = qt_reduce4(a1);
                        if (lane4 == 0) {
                            H_mid_h[static_cast<size_t>(s_act_slots[bi]) * static_cast<size_t>(N_mid) + s_row] =
                                __float2half_rn(chonk::kernels::clamped_relu2(a0 + s_y_eora[loc_r][bi], clamp_scale) * 0.25f);
                            H_mid_h[static_cast<size_t>(s_act_slots[bi + 1]) * static_cast<size_t>(N_mid) + s_row] =
                                __float2half_rn(chonk::kernels::clamped_relu2(a1 + s_y_eora[loc_r][bi + 1], clamp_scale) * 0.25f);
                        }
                    } else {
                        float a0 = 0.0f;
                        qtip_dot_g64_1tok(q0, sc0, s_x_rot[t0], g0, a0);
                        qtip_dot_g64_1tok(q1, sc1, s_x_rot[t0], g1, a0);
                        qtip_dot_g64_1tok(q2, sc2, s_x_rot[t0], g2, a0);
                        a0 = qt_reduce4(a0);
                        if (lane4 == 0) {
                            H_mid_h[static_cast<size_t>(s_act_slots[bi]) * static_cast<size_t>(N_mid) + s_row] =
                                __float2half_rn(chonk::kernels::clamped_relu2(a0 + s_y_eora[loc_r][bi], clamp_scale) * 0.25f);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. Clean CUDA-Graph-Safe Host Launchers (M=1, M=2..8 Mask, M=4..16 List)
//    Exact same dedup inputs & H_mid_h output contract as kernels_bitplane_w1_v10.cuh!
// ============================================================================

inline cudaError_t launch_moe_w1_qtip_eora_v10_t1(
    const uint4* const*     W_qtip_ptrs,
    const U16HybRow* const* U16_hyb_ptrs,
    const __half*           V16_shared,
    const int32_t*          topk_ids,
    const __half*           X_lat_h,
    __half*                 H_mid_h,
    int                     top_k          = 10,
    int                     N_mid          = 4096,
    int                     K_lat          = kQtipKLat,
    float                   c_eora         = 0.45f,
    float                   tau_z          = 0.0f,
    float                   clamp_scale    = 16.0f,
    const __half* const*    S_g64_ptrs     = nullptr,
    const float* const*     U_col_sc_ptrs  = nullptr,
    const uint32_t*         w1_alive_mask  = nullptr,
    uint64_t*               d_skip_stats   = nullptr,
    bool                    project_x_perp = true,
    cudaStream_t            stream         = 0) {

    if (K_lat != kQtipKLat || N_mid <= 0 || top_k <= 0) return cudaErrorInvalidValue;
    const int n_tiles = (N_mid + 127) / 128;
    const int total_tiles = top_k * n_tiles; // 320 tiles for top_k=10, N_mid=4096
    // 160 CTAs -> exact 2 tiles/CTA (0 SM tail!) and only 160 Step-0 executions!
    const int grid_ctas = (total_tiles <= 160) ? total_tiles : 160;
    if (project_x_perp) {
        moe_w1_qtip_eora_v10_t1_kernel<true, 128><<<grid_ctas, 128, 0, stream>>>(
            W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
            topk_ids, X_lat_h, H_mid_h, top_k, N_mid, K_lat,
            c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
    } else {
        moe_w1_qtip_eora_v10_t1_kernel<false, 128><<<grid_ctas, 128, 0, stream>>>(
            W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
            topk_ids, X_lat_h, H_mid_h, top_k, N_mid, K_lat,
            c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_moe_w1_qtip_eora_v10_mask(
    const uint4* const*     W_qtip_ptrs,
    const U16HybRow* const* U16_hyb_ptrs,
    const __half*           V16_shared,
    const int32_t*          d_num_unique,
    const int32_t*          d_unique_exp,
    const uint8_t*          d_unique_mask,
    const int32_t*          d_unique_slot,
    const __half*           X_lat_h,
    __half*                 H_mid_h,
    int                     M,
    int                     slot_stride    = 0,
    int                     N_mid          = 4096,
    int                     K_lat          = kQtipKLat,
    float                   c_eora         = 0.45f,
    float                   tau_z          = 0.0f,
    float                   clamp_scale    = 16.0f,
    const __half* const*    S_g64_ptrs     = nullptr,
    const float* const*     U_col_sc_ptrs  = nullptr,
    const uint32_t*         w1_alive_mask  = nullptr,
    uint64_t*               d_skip_stats   = nullptr,
    bool                    project_x_perp = true,
    cudaStream_t            stream         = 0) {

    if (M < 1 || M > 8 || K_lat != kQtipKLat || N_mid <= 0) return cudaErrorInvalidValue;
    const int eff_stride = (slot_stride > 0) ? slot_stride : M;

    if (M <= 4) {
        const int grid_ctas = 192; // 4 CTAs/SM x 48 SMs (TILE_R=128, ~12.5 KiB SMEM)
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<4, false, true, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<4, false, false, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    } else if (M == 5) {
        const int grid_ctas = 192; // 4 CTAs/SM x 48 SMs (TILE_R=128, ~14.7 KiB SMEM)
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<5, false, true, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<5, false, false, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    } else {
        const int grid_ctas = 192; // 4 CTAs/SM x 48 SMs (TILE_R=128, ~21.0 KiB SMEM!)
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<8, false, true, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<8, false, false, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
                nullptr, nullptr, nullptr, X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    }
    return cudaGetLastError();
}

inline cudaError_t launch_moe_w1_qtip_eora_v10_list(
    const uint4* const*     W_qtip_ptrs,
    const U16HybRow* const* U16_hyb_ptrs,
    const __half*           V16_shared,
    const int32_t*          d_num_unique,
    const int32_t*          d_unique_exp,
    const int32_t*          d_u_cnt,
    const int32_t*          d_u_toks,
    const int32_t*          d_u_slots,
    const __half*           X_lat_h,
    __half*                 H_mid_h,
    int                     M,
    int                     max_cnt_stride = 16,
    int                     N_mid          = 4096,
    int                     K_lat          = kQtipKLat,
    float                   c_eora         = 0.45f,
    float                   tau_z          = 0.0f,
    float                   clamp_scale    = 16.0f,
    const __half* const*    S_g64_ptrs     = nullptr,
    const float* const*     U_col_sc_ptrs  = nullptr,
    const uint32_t*         w1_alive_mask  = nullptr,
    uint64_t*               d_skip_stats   = nullptr,
    bool                    project_x_perp = true,
    cudaStream_t            stream         = 0) {

    if (M < 1 || M > 16 || K_lat != kQtipKLat || N_mid <= 0) return cudaErrorInvalidValue;

    if (M <= 4) {
        const int grid_ctas = 192;
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<4, true, true, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<4, true, false, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    } else if (M <= 8) {
        const int grid_ctas = 192;
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<8, true, true, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<8, true, false, 128><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    } else if (M <= 12) {
        const int grid_ctas = 192; // TILE_R=64 -> ~25.2 KiB SMEM
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<12, true, true, 64><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<12, true, false, 64><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    } else {
        const int grid_ctas = 144; // TILE_R=64 -> ~32.6 KiB SMEM (3 CTAs/SM!)
        if (project_x_perp) {
            moe_w1_qtip_eora_v10_kernel<16, true, true, 64><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        } else {
            moe_w1_qtip_eora_v10_kernel<16, true, false, 64><<<grid_ctas, 128, 0, stream>>>(
                W_qtip_ptrs, U16_hyb_ptrs, S_g64_ptrs, U_col_sc_ptrs, V16_shared,
                d_num_unique, d_unique_exp, nullptr, nullptr,
                d_u_cnt, d_u_toks, d_u_slots, X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
                c_eora, tau_z, clamp_scale, w1_alive_mask, d_skip_stats);
        }
    }
    return cudaGetLastError();
}

} // namespace spark_v10::qtip_eora_w1
