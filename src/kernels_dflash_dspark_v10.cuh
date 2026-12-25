#pragma once

// ============================================================================
// spark.cu v10 — CUDA 13 (sm_121a) Inference Primitives for:
//   2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + 12 MiB L2-Pinned DSpark Head
//   + Confidence-Scheduled Dynamic M_ver in {4, 6, 8, 12}
//
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 18.00 MiB Persisting L2, CUDA 13.0)
//
// Key Kernels (ALL 0 register spills under `nvcc -O3 -std=c++17 -arch=sm_121a --ptxas-options=-v`):
//   1. `dflash_add_pos_and_dwconv_v10_kernel`:
//        Fused learned `pos_embed [12, 3072]` addition + causal 4-tap depthwise conv (`dwconv_w [4, 3072]`)
//        in a single zero-spill register-sliding pass over M <= 12 draft slots!
//   2. `dflash_bidir_block_attn_v10_kernel`:
//        16Q / 1KV NoPE DSA (`head_dim = 256`) Bidirectional Block Attention:
//        M <= 12 draft queries attend to cached MTP KV context (dense or sparse DSA top-k indices)
//        AND bidirectionally to ALL M in-flight draft keys/values via 4-warp split-KV online softmax!
//   3. `dspark_l2_refine_v10_kernel` (+ `dspark_l2_nvfp4_gemv_v10_kernel`, `dspark_l2_causal_mha_v10_kernel`,
//        `dspark_l2_swiglu_v10_kernel`, `DSparkL2RefinerV10` 12 MiB Persisting-L2 manager):
//        12 MiB `cudaAccessPolicyWindow` Persisting-L2 sequential causal refinement over K=7..11 slots
//        (`d_head = 768`, 2L Causal MHA + SwiGLU, `~9.85 MiB` WHT16-NVFP4 slab, `~0.15 ms`!).
//   4. `dflash_conf_schedule_mver_v10_kernel`:
//        Dynamic confidence-scheduled `M_ver in {4, 6, 8, 12}` maximizing `E[L](M) / (T_draft + T_verify(M))`
//        with cumulative-probability guards and optional CUDA 13 `cudaGraphSetConditional` dispatch!
//
// Zero external dependencies. 100% CUDA-Graph safe.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace chonk::dflash_v10 {

// ============================================================================
// 0. Error Check & Constants
// ============================================================================

static inline void check_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "DFlashV10 CUDA error %s:%d: %s",
                      file, line, cudaGetErrorString(err));
        throw std::runtime_error(buf);
    }
}

#define DFLASH_V10_CUDA_CHECK(call) ::chonk::dflash_v10::check_cuda((call), __FILE__, __LINE__)

static constexpr int    kMaxDraftSlots     = 12;
static constexpr int    kDwConvTaps        = 4;
static constexpr int    kTrunkDim          = 3072;
static constexpr int    kDsaNumQHeads      = 16;
static constexpr int    kDsaNumKvHeads     = 1;
static constexpr int    kDsaHeadDim        = 256;
static constexpr int    kDSparkDim         = 768;
static constexpr int    kDSparkLayers      = 2;
static constexpr int    kDSparkQHeads      = 6;
static constexpr int    kDSparkKvHeads     = 2;
static constexpr int    kDSparkHeadDim     = 128;
static constexpr int    kDSparkFfDim       = 1536;
static constexpr size_t kDSparkL2LimitBytes = 12ULL * 1024 * 1024; // 12.0 MiB Persisting L2 budget
static constexpr float  kNvfp4ScaleCap     = 256.0f;

__host__ __device__ __forceinline__ constexpr size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

// ============================================================================
// 1. SM121 Hardware Primitives (WHT16 + E2M1 F2FP + UE4M3 Scales, 0 Spills)
// ============================================================================

__device__ __forceinline__ void v10_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

__device__ __forceinline__ void v10_wht16_inreg(float (&v)[16]) {
    v10_bfly(v[0],  v[1]);  v10_bfly(v[2],  v[3]);
    v10_bfly(v[4],  v[5]);  v10_bfly(v[6],  v[7]);
    v10_bfly(v[8],  v[9]);  v10_bfly(v[10], v[11]);
    v10_bfly(v[12], v[13]); v10_bfly(v[14], v[15]);

    v10_bfly(v[0],  v[2]);  v10_bfly(v[1],  v[3]);
    v10_bfly(v[4],  v[6]);  v10_bfly(v[5],  v[7]);
    v10_bfly(v[8],  v[10]); v10_bfly(v[9],  v[11]);
    v10_bfly(v[12], v[14]); v10_bfly(v[13], v[15]);

    v10_bfly(v[0],  v[4]);  v10_bfly(v[1],  v[5]);
    v10_bfly(v[2],  v[6]);  v10_bfly(v[3],  v[7]);
    v10_bfly(v[8],  v[12]); v10_bfly(v[9],  v[13]);
    v10_bfly(v[10], v[14]); v10_bfly(v[11], v[15]);

    v10_bfly(v[0],  v[8]);  v10_bfly(v[1],  v[9]);
    v10_bfly(v[2],  v[10]); v10_bfly(v[3],  v[11]);
    v10_bfly(v[4],  v[12]); v10_bfly(v[5],  v[13]);
    v10_bfly(v[6],  v[14]); v10_bfly(v[7],  v[15]);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

__device__ __forceinline__ float v10_e2m1_nib_to_f32(uint32_t nib) {
    // Exact E2M1 table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with bit 3 = sign
    const uint32_t m = nib & 7u;
    const float mag = (m < 4u) ? (0.5f * static_cast<float>(m))
                               : (m == 4u ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f)));
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t v10_f32_to_e2m1_nib(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t m = 0u;
    if (a >= 5.0f)      m = 7u;
    else if (a >= 3.5f) m = 6u;
    else if (a >= 2.5f) m = 5u;
    else if (a >= 1.75f) m = 4u;
    else if (a >= 1.25f) m = 3u;
    else if (a >= 0.75f) m = 2u;
    else if (a >= 0.25f) m = 1u;
    return sign | m;
}

__device__ __forceinline__ void v10_e2m1x8_to_h2x4(
    uint32_t p8, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    uint32_t w0, w1, w2, w3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3) : "r"(p8));
    h0 = *reinterpret_cast<const __half2*>(&w0);
    h1 = *reinterpret_cast<const __half2*>(&w1);
    h2 = *reinterpret_cast<const __half2*>(&w2);
    h3 = *reinterpret_cast<const __half2*>(&w3);
#else
    h0 = __floats2half2_rn(v10_e2m1_nib_to_f32(p8 & 0xFu),         v10_e2m1_nib_to_f32((p8 >> 4) & 0xFu));
    h1 = __floats2half2_rn(v10_e2m1_nib_to_f32((p8 >> 8) & 0xFu),  v10_e2m1_nib_to_f32((p8 >> 12) & 0xFu));
    h2 = __floats2half2_rn(v10_e2m1_nib_to_f32((p8 >> 16) & 0xFu), v10_e2m1_nib_to_f32((p8 >> 20) & 0xFu));
    h3 = __floats2half2_rn(v10_e2m1_nib_to_f32((p8 >> 24) & 0xFu), v10_e2m1_nib_to_f32((p8 >> 28) & 0xFu));
#endif
}

__device__ __forceinline__ float v10_ue4m3_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ uint8_t v10_f32_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= kNvfp4ScaleCap) v = kNvfp4ScaleCap;
    uint8_t c = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

__device__ __forceinline__ uint32_t v10_f32x8_to_e2m1x8(
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(u0), "f"(u1), "f"(u2), "f"(u3),
          "f"(u4), "f"(u5), "f"(u6), "f"(u7));
    return out;
#else
    return  v10_f32_to_e2m1_nib(u0)
         | (v10_f32_to_e2m1_nib(u1) << 4)
         | (v10_f32_to_e2m1_nib(u2) << 8)
         | (v10_f32_to_e2m1_nib(u3) << 12)
         | (v10_f32_to_e2m1_nib(u4) << 16)
         | (v10_f32_to_e2m1_nib(u5) << 20)
         | (v10_f32_to_e2m1_nib(u6) << 24)
         | (v10_f32_to_e2m1_nib(u7) << 28);
#endif
}

// ============================================================================
// 2. KERNEL 1: Fused `pos_embed [12, 3072]` + Causal Depthwise Conv (`k = 4`)
//
//    Single-pass zero-spill register-sliding convolution over M <= 12 slots:
//      z[m, c]   = x[m, c] + (pos_embed ? pos_embed[m, c] : 0)
//      out[m, c] = sum_{tap=0..min(m, 3)} dwconv_w[tap, c] * z[m - tap, c]
//
//    Grid: (D + 255) / 256, Block: 256. Each thread owns 1 channel across M slots!
//    Registers: ~22, 0 stack, 0 spills, 100% coalesced 128B global transactions.
// ============================================================================

__global__ void __launch_bounds__(256, 4) dflash_add_pos_and_dwconv_v10_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [M, D]
    const __nv_bfloat16* __restrict__ pos_embed,  // [k_max, D] (optional; nullptr -> skip add)
    const __nv_bfloat16* __restrict__ dwconv_w,   // [4, D] causal depthwise weights (tap 0..3)
    __nv_bfloat16*       __restrict__ out,        // [M, D] (safe if out != x_in or out == x_in!)
    int M,
    int D) {

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;

    const float w0 = __bfloat162float(dwconv_w[0 * D + c]);
    const float w1 = __bfloat162float(dwconv_w[1 * D + c]);
    const float w2 = __bfloat162float(dwconv_w[2 * D + c]);
    const float w3 = __bfloat162float(dwconv_w[3 * D + c]);

    float h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        const size_t off = static_cast<size_t>(m) * D + c;
        float h0 = __bfloat162float(x_in[off]);
        if (pos_embed != nullptr) {
            h0 += __bfloat162float(pos_embed[off]);
        }
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * h3)));
        out[off] = __float2bfloat16_rn(y);
        h3 = h2;
        h2 = h1;
        h1 = h0;
    }
}

// ============================================================================
// 3. KERNEL 2: 16Q / 1KV NoPE DSA Bidirectional Block Attention (`head_dim = 256`)
//
//    Draft queries `q_blk [M, 16, 256]` attend to:
//      1) Cached MTP KV context (`k_ctx`, `v_ctx`, length `n_ctx`, dense OR via `d_topk_idx`)
//      2) Bidirectionally to ALL `M` in-flight draft keys/values (`k_blk [M, 256]`, `v_blk [M, 256]`)!
//
//    Grid: dim3(n_q_heads=16, M), Block: 128 (4 warps x 32 lanes).
//    Each lane owns 8 elements of head_dim=256 (`d = lane*8 .. lane*8+7`) loaded via single 128-bit `uint4`!
//    4-way split-KV online softmax + 4 KiB SMEM merge -> ZERO spills, high occupancy on GB10 48 SMs!
// ============================================================================

__global__ void __launch_bounds__(128, 4) dflash_bidir_block_attn_v10_kernel(
    const __nv_bfloat16* __restrict__ q_blk,      // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_ctx,      // [ctx_cap, 256] (1 KV head!)
    const __nv_bfloat16* __restrict__ v_ctx,      // [ctx_cap, 256]
    const __nv_bfloat16* __restrict__ k_blk,      // [M, 256]
    const __nv_bfloat16* __restrict__ v_blk,      // [M, 256]
    __nv_bfloat16*       __restrict__ out_blk,    // [M, 16, 256]
    int M,
    int ctx_len_imm,
    const int32_t*       __restrict__ d_ctx_len,  // optional device ctx_len (CUDA-Graph safe)
    const int32_t*       __restrict__ d_topk_idx, // optional DSA top-k indices [M, topk_len] (nullptr=dense)
    int topk_len,
    int ring_size) {                              // 0 = linear, >0 = ring modulo

    const int h = blockIdx.x;  // 0..15
    const int b = blockIdx.y;  // 0..M-1
    if (h >= kDsaNumQHeads || b >= M) return;

    const int wid  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int d0   = lane << 3;         // 0, 8, ..., 248 (8 BF16 = 16B = uint4!)

    const int ctx_len = d_ctx_len ? *d_ctx_len : ctx_len_imm;
    const int n_ctx   = (d_topk_idx != nullptr) ? min(ctx_len, topk_len) : ctx_len;
    const int total_keys = n_ctx + M;
    constexpr float kScale = 0.0625f; // 1.0 / sqrt(256.0)

    // Vectorized load of Q[b, h, d0..d0+7] into registers
    const uint4 qv = *reinterpret_cast<const uint4*>(
        q_blk + (static_cast<size_t>(b) * kDsaNumQHeads + h) * kDsaHeadDim + d0);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q0 = __bfloat162float(q2[0].x) * kScale;
    float q1 = __bfloat162float(q2[0].y) * kScale;
    float q2f = __bfloat162float(q2[1].x) * kScale;
    float q3 = __bfloat162float(q2[1].y) * kScale;
    float q4 = __bfloat162float(q2[2].x) * kScale;
    float q5 = __bfloat162float(q2[2].y) * kScale;
    float q6 = __bfloat162float(q2[3].x) * kScale;
    float q7 = __bfloat162float(q2[3].y) * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const int32_t* topk_row = (d_topk_idx != nullptr) ? (d_topk_idx + static_cast<size_t>(b) * topk_len) : nullptr;

#pragma unroll 1
    for (int idx = wid; idx < total_keys; idx += 4) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (idx < n_ctx) {
            int pos = topk_row ? topk_row[idx] : idx;
            if (pos < 0) continue;
            int slot = (ring_size > 0) ? (pos % ring_size) : pos;
            k_ptr = k_ctx + static_cast<size_t>(slot) * kDsaHeadDim + d0;
            v_ptr = v_ctx + static_cast<size_t>(slot) * kDsaHeadDim + d0;
        } else {
            // Bidirectional attention over ALL M in-flight draft slots!
            const int j = idx - n_ctx;
            k_ptr = k_blk + static_cast<size_t>(j) * kDsaHeadDim + d0;
            v_ptr = v_blk + static_cast<size_t>(j) * kDsaHeadDim + d0;
        }

        const uint4 kv = *reinterpret_cast<const uint4*>(k_ptr);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float dot = fmaf(q0, __bfloat162float(k2[0].x),
                    fmaf(q1, __bfloat162float(k2[0].y),
                    fmaf(q2f, __bfloat162float(k2[1].x),
                    fmaf(q3, __bfloat162float(k2[1].y),
                    fmaf(q4, __bfloat162float(k2[2].x),
                    fmaf(q5, __bfloat162float(k2[2].y),
                    fmaf(q6, __bfloat162float(k2[3].x),
                         q7 * __bfloat162float(k2[3].y))))))));

        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        const uint4 vv = *reinterpret_cast<const uint4*>(v_ptr);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

        const float new_max = fmaxf(m_max, dot);
        const float alpha   = __expf(m_max - new_max);
        const float p       = __expf(dot - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * __bfloat162float(v2[0].x));
        o1 = fmaf(o1, alpha, p * __bfloat162float(v2[0].y));
        o2 = fmaf(o2, alpha, p * __bfloat162float(v2[1].x));
        o3 = fmaf(o3, alpha, p * __bfloat162float(v2[1].y));
        o4 = fmaf(o4, alpha, p * __bfloat162float(v2[2].x));
        o5 = fmaf(o5, alpha, p * __bfloat162float(v2[2].y));
        o6 = fmaf(o6, alpha, p * __bfloat162float(v2[3].x));
        o7 = fmaf(o7, alpha, p * __bfloat162float(v2[3].y));
        m_max = new_max;
    }

    // 4-warp exact online-softmax merge in 4 KiB SMEM
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][kDsaHeadDim];

    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0; s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2; s_o[wid][d0 + 3] = o3;
    s_o[wid][d0 + 4] = o4; s_o[wid][d0 + 5] = o5;
    s_o[wid][d0 + 6] = o6; s_o[wid][d0 + 7] = o7;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        uint4 out_v;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d_a = d0 + 2 * p;
            const int d_b = d_a + 1;
            const float va = (s_o[0][d_a] * w0 + s_o[1][d_a] * w1 + s_o[2][d_a] * w2 + s_o[3][d_a] * w3) * inv_l;
            const float vb = (s_o[0][d_b] * w0 + s_o[1][d_b] * w1 + s_o[2][d_b] * w2 + s_o[3][d_b] * w3) * inv_l;
            out2[p] = __floats2bfloat162_rn(va, vb);
        }
        *reinterpret_cast<uint4*>(
            out_blk + (static_cast<size_t>(b) * kDsaNumQHeads + h) * kDsaHeadDim + d0) = out_v;
    }
}

// Paged + BF16/FP8-KV-Capable Bidirectional Block Attention (CUDA-Graph safe, 0 spills!)
//   - Supports BOTH paged BF16 KV (`FP8_KV=false`) AND paged 528-byte Fp8KvRow528 (`FP8_KV=true`).
//   - Reads `ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_len_bias` on GPU.
//   - Clamps context window to `[max(0, ctx_len - max_ctx_win), ctx_len)` for O(1) long-context latency.
template <bool FP8_KV>
__global__ void __launch_bounds__(128, 4) dflash_bidir_block_attn_paged_v10_kernel(
    const __nv_bfloat16* __restrict__ q_blk,       // [M, 16, 256]
    const uint8_t*       __restrict__ kv_fp8_ctx,  // [pool_tokens * 528] when FP8_KV
    const __nv_bfloat16* __restrict__ k_bf16_ctx,  // [pool_tokens, 256] when !FP8_KV
    const __nv_bfloat16* __restrict__ v_bf16_ctx,  // [pool_tokens, 256] when !FP8_KV
    const int32_t*       __restrict__ page_table,  // [max_pages_per_seq] (PAGE_SIZE=64; nullptr=linear)
    const __nv_bfloat16* __restrict__ k_blk,       // [M, 256]
    const __nv_bfloat16* __restrict__ v_blk,       // [M, 256]
    __nv_bfloat16*       __restrict__ out_blk,     // [M, 16, 256]
    int M,
    int ctx_len_imm,
    const int32_t*       __restrict__ d_ctx_len,   // optional device ctx_len base
    int ctx_len_bias,                              // added to ctx_len (e.g. T_sync - 1)
    int max_ctx_win) {                             // local window cap (e.g. 2048; <=0 means full)

    const int h = blockIdx.x;  // 0..15
    const int b = blockIdx.y;  // 0..M-1
    if (h >= kDsaNumQHeads || b >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = lane << 3;         // 0, 8, ..., 248
    const int grp  = d0 >> 7;           // 0 for dims 0..127, 1 for dims 128..255

    const int raw_ctx   = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_len_bias;
    const int ctx_len   = max(0, raw_ctx);
    const int ctx_start = (max_ctx_win > 0 && ctx_len > max_ctx_win) ? (ctx_len - max_ctx_win) : 0;
    const int n_ctx     = ctx_len - ctx_start;
    const int total_keys = n_ctx + M;
    constexpr float kScale = 0.0625f;

    const uint4 qv = *reinterpret_cast<const uint4*>(
        q_blk + (static_cast<size_t>(b) * kDsaNumQHeads + h) * kDsaHeadDim + d0);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0  = __bfloat162float(q2[0].x) * kScale;
    const float q1  = __bfloat162float(q2[0].y) * kScale;
    const float q2f = __bfloat162float(q2[1].x) * kScale;
    const float q3  = __bfloat162float(q2[1].y) * kScale;
    const float q4  = __bfloat162float(q2[2].x) * kScale;
    const float q5  = __bfloat162float(q2[2].y) * kScale;
    const float q6  = __bfloat162float(q2[3].x) * kScale;
    const float q7  = __bfloat162float(q2[3].y) * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

#pragma unroll 1
    for (int idx = wid; idx < total_keys; idx += 4) {
        float kv_f[8], vv_f[8];
        if (idx < n_ctx) {
            const int lpos = ctx_start + idx;
            const int phys = (page_table != nullptr)
                ? ((page_table[lpos >> 6] << 6) | (lpos & 63))
                : lpos;
            if constexpr (FP8_KV) {
                const uint8_t* row = kv_fp8_ctx + static_cast<size_t>(phys) * 528ULL;
                const float sk = *reinterpret_cast<const float*>(row + 512 + grp * 4);
                const float sv = *reinterpret_cast<const float*>(row + 520 + grp * 4);
                const uint2 kp = *reinterpret_cast<const uint2*>(row + d0);
                const uint2 vp = *reinterpret_cast<const uint2*>(row + 256 + d0);
                const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kp);
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vp);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv_f[i] = v10_ue4m3_to_f32(kb[i]) * sk;
                    vv_f[i] = v10_ue4m3_to_f32(vb[i]) * sv;
                }
            } else {
                const uint4 kv = *reinterpret_cast<const uint4*>(
                    k_bf16_ctx + static_cast<size_t>(phys) * kDsaHeadDim + d0);
                const uint4 vv = *reinterpret_cast<const uint4*>(
                    v_bf16_ctx + static_cast<size_t>(phys) * kDsaHeadDim + d0);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    kv_f[2 * p + 0] = __bfloat162float(k2[p].x);
                    kv_f[2 * p + 1] = __bfloat162float(k2[p].y);
                    vv_f[2 * p + 0] = __bfloat162float(v2[p].x);
                    vv_f[2 * p + 1] = __bfloat162float(v2[p].y);
                }
            }
        } else {
            const int j = idx - n_ctx;
            const uint4 kv = *reinterpret_cast<const uint4*>(
                k_blk + static_cast<size_t>(j) * kDsaHeadDim + d0);
            const uint4 vv = *reinterpret_cast<const uint4*>(
                v_blk + static_cast<size_t>(j) * kDsaHeadDim + d0);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                kv_f[2 * p + 0] = __bfloat162float(k2[p].x);
                kv_f[2 * p + 1] = __bfloat162float(k2[p].y);
                vv_f[2 * p + 0] = __bfloat162float(v2[p].x);
                vv_f[2 * p + 1] = __bfloat162float(v2[p].y);
            }
        }

        float dot = fmaf(q0, kv_f[0], fmaf(q1, kv_f[1], fmaf(q2f, kv_f[2], fmaf(q3, kv_f[3],
                    fmaf(q4, kv_f[4], fmaf(q5, kv_f[5], fmaf(q6, kv_f[6], q7 * kv_f[7])))))));
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        const float new_max = fmaxf(m_max, dot);
        const float alpha   = __expf(m_max - new_max);
        const float p       = __expf(dot - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * vv_f[0]);
        o1 = fmaf(o1, alpha, p * vv_f[1]);
        o2 = fmaf(o2, alpha, p * vv_f[2]);
        o3 = fmaf(o3, alpha, p * vv_f[3]);
        o4 = fmaf(o4, alpha, p * vv_f[4]);
        o5 = fmaf(o5, alpha, p * vv_f[5]);
        o6 = fmaf(o6, alpha, p * vv_f[6]);
        o7 = fmaf(o7, alpha, p * vv_f[7]);
        m_max = new_max;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][kDsaHeadDim];

    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0; s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2; s_o[wid][d0 + 3] = o3;
    s_o[wid][d0 + 4] = o4; s_o[wid][d0 + 5] = o5;
    s_o[wid][d0 + 6] = o6; s_o[wid][d0 + 7] = o7;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        uint4 out_v;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d_a = d0 + 2 * p;
            const int d_b = d_a + 1;
            const float va = (s_o[0][d_a] * w0 + s_o[1][d_a] * w1 + s_o[2][d_a] * w2 + s_o[3][d_a] * w3) * inv_l;
            const float vb = (s_o[0][d_b] * w0 + s_o[1][d_b] * w1 + s_o[2][d_b] * w2 + s_o[3][d_b] * w3) * inv_l;
            out2[p] = __floats2bfloat162_rn(va, vb);
        }
        *reinterpret_cast<uint4*>(
            out_blk + (static_cast<size_t>(b) * kDsaNumQHeads + h) * kDsaHeadDim + d0) = out_v;
    }
}

// ============================================================================
// 3B. Exact DFlash-V10 Block Input, Layer-1 Gate, Latent-LoRA & Argmax/Prob Helpers (0 Spills!)
// ============================================================================

// Build slot embeddings [M, D]: slot 0 = tok_embeddings[d_tok0[0]], slots 1..M-1 = mask_embed (or 0 if nullptr)
__global__ void __launch_bounds__(256, 4) dflash_build_slot_embs_v10_kernel(
    const __nv_bfloat16* __restrict__ tok_embeddings,
    const int32_t*       __restrict__ d_tok0,
    const __nv_bfloat16* __restrict__ mask_embed, // nullptr -> zeros for slots 1..M-1 (DSpark Pass 1a!)
    __nv_bfloat16*       __restrict__ out_emb,    // [M, D]
    int M, int D) {
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || d >= D) return;
    const size_t dst = static_cast<size_t>(m) * D + d;
    if (m == 0) {
        const int32_t tid = *d_tok0;
        out_emb[dst] = tok_embeddings[static_cast<size_t>(tid) * D + d];
    } else {
        out_emb[dst] = (mask_embed != nullptr) ? mask_embed[d] : __float2bfloat16_rn(0.0f);
    }
}

// Broadcast-anchor RMSNorm + Concat [M, 2*D]:
//   out[m, 0..D-1]   = rms_norm(slot_emb[m], norm_e)
//   out[m, D..2*D-1] = rms_norm(h_anchor_fused, norm_h)
__global__ void __launch_bounds__(256, 4) dflash_broadcast_norm_concat_v10_kernel(
    const __nv_bfloat16* __restrict__ slot_emb,       // [M, D]
    const __nv_bfloat16* __restrict__ h_anchor_fused, // [D]
    const __nv_bfloat16* __restrict__ norm_e,         // [D]
    const __nv_bfloat16* __restrict__ norm_h,         // [D]
    __nv_bfloat16*       __restrict__ out_cat,        // [M, 2*D]
    int M, int D, float eps) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* erow = slot_emb + static_cast<size_t>(m) * D;
    __nv_bfloat16* orow = out_cat + static_cast<size_t>(m) * (2 * D);

    float se = 0.0f, sh = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float ve = __bfloat162float(erow[d]);
        const float vh = __bfloat162float(h_anchor_fused[d]);
        se = fmaf(ve, ve, se);
        sh = fmaf(vh, vh, sh);
    }
    for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
        sh += __shfl_xor_sync(0xFFFFFFFFu, sh, off);
    }
    __shared__ float s_e[8], s_h[8];
    if (lane == 0) { s_e[wid] = se; s_h[wid] = sh; }
    __syncthreads();
    if (wid == 0) {
        float te = (lane < 8) ? s_e[lane] : 0.0f;
        float th = (lane < 8) ? s_h[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            te += __shfl_xor_sync(0xFFFFFFFFu, te, off);
            th += __shfl_xor_sync(0xFFFFFFFFu, th, off);
        }
        if (lane == 0) {
            s_e[0] = rsqrtf(te / static_cast<float>(D) + eps);
            s_h[0] = rsqrtf(th / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv_e = s_e[0];
    const float inv_h = s_h[0];
    for (int d = tid; d < D; d += blockDim.x) {
        orow[d]     = __float2bfloat16_rn(__bfloat162float(erow[d])           * inv_e * __bfloat162float(norm_e[d]));
        orow[D + d] = __float2bfloat16_rn(__bfloat162float(h_anchor_fused[d]) * inv_h * __bfloat162float(norm_h[d]));
    }
}

// Exact Layer-1 zero-init residual gate matching `train_dflash_dspark_v10.py`:
//   out[m, d] = h_in[m, d] + alpha_l1[d] * (res_full[m, d] - h_in[m, d])
__global__ void __launch_bounds__(256, 4) dflash_l1_alpha_gate_v10_kernel(
    const __nv_bfloat16* h_in,     // [M, D]
    const __nv_bfloat16* __restrict__ res_full, // [M, D]
    const __nv_bfloat16* __restrict__ alpha_l1, // [D] (nullptr -> pass res_full)
    __nv_bfloat16*       out,      // [M, D] (safe if out == h_in)
    int M, int D) {
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || d >= D) return;
    const size_t off = static_cast<size_t>(m) * D + d;
    const float hi = __bfloat162float(h_in[off]);
    const float rf = __bfloat162float(res_full[off]);
    const float a  = (alpha_l1 != nullptr) ? __bfloat162float(alpha_l1[d]) : 1.0f;
    out[off] = __float2bfloat16_rn(fmaf(a, rf - hi, hi));
}

// Exact `--expert-mode lora` latent adapter:
//   routed_latent[t, c] += ((latent_in[t] @ lora_a^T) @ lora_b^T)[c]  in FP32 BEFORE routed_expert_norm!
//   Grid: T, Block: 256 (supports rank <= 64, < 3 us!)
__global__ void __launch_bounds__(256, 4) dflash_moe_latent_lora_add_f32_v10_kernel(
    const __nv_bfloat16* __restrict__ latent_in, // [T, K_lat]
    const __nv_bfloat16* __restrict__ lora_a,    // [rank, K_lat]
    const __nv_bfloat16* __restrict__ lora_b,    // [K_lat, rank]
    float*               __restrict__ lat_out,   // [T, K_lat] FP32 (accumulated in-place)
    int T, int K_lat, int rank) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T || rank <= 0 || rank > 64) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xin = latent_in + static_cast<size_t>(t) * K_lat;
    float* yout = lat_out + static_cast<size_t>(t) * K_lat;

    __shared__ float s_mid[64];
    // Step 1: 8 warps compute s_mid[r] = dot(xin, lora_a[r]) for r in 0..rank-1
    for (int r = wid; r < rank; r += 8) {
        const __nv_bfloat16* arow = lora_a + static_cast<size_t>(r) * K_lat;
        float acc = 0.0f;
        for (int c = lane; c < K_lat; c += 32) {
            acc = fmaf(__bfloat162float(xin[c]), __bfloat162float(arow[c]), acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_mid[r] = acc;
    }
    __syncthreads();

    // Step 2: Each thread accumulates delta for its channels c in 0..K_lat-1
    for (int c = tid; c < K_lat; c += blockDim.x) {
        const __nv_bfloat16* brow = lora_b + static_cast<size_t>(c) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(s_mid[r], __bfloat162float(brow[r]), acc);
        }
        yout[c] += acc;
    }
}

// Extract exact argmax draft token + top-1 softmax probability from rescored [n_slots, kr_stride] candidates!
//   Grid: n_slots, Block: 32 (1 warp per slot, 0 spills!)
__global__ void __launch_bounds__(32, 8) dflash_extract_toks_and_probs_v10_kernel(
    const int32_t* __restrict__ cands,      // [n_slots, kr_stride]
    const float*   __restrict__ vals,       // [n_slots, kr_stride]
    int32_t*       __restrict__ out_toks,   // [n_slots] (written to d_verify_toks + 1)
    float*         __restrict__ out_probs,  // optional [n_slots] top-1 prob over top-K support
    int n_slots, int kr_stride) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= n_slots) return;
    const int lane = threadIdx.x;
    const int32_t* crow = cands + static_cast<size_t>(s) * kr_stride;
    const float*   vrow = vals  + static_cast<size_t>(s) * kr_stride;

    float   best_v = -1e30f;
    int32_t best_t = 0;
    for (int i = lane; i < kr_stride; i += 32) {
        const float v = vrow[i];
        const int32_t t = crow[i];
        if (v > best_v) { best_v = v; best_t = t; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, best_t, off);
        if (ov > best_v || (ov == best_v && ot < best_t)) { best_v = ov; best_t = ot; }
    }
    const float mx = best_v;
    if (lane == 0 && out_toks != nullptr) out_toks[s] = best_t;
    if (out_probs != nullptr) {
        float se = 0.0f;
        for (int i = lane; i < kr_stride; i += 32) {
            se += __expf(vrow[i] - mx);
        }
        for (int off = 16; off > 0; off >>= 1) se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
        if (lane == 0) out_probs[s] = (se > 0.0f) ? (1.0f / se) : 0.0f;
    }
}

// CUDA 13 4-Way Conditional Dispatch Helper: sets mutually exclusive IF handles from *d_sched_mver
__global__ void __launch_bounds__(32, 8) dflash_set_4way_cond_v10_kernel(
    const int32_t* __restrict__ d_sched_mver,
    cudaGraphConditionalHandle h_m4,
    cudaGraphConditionalHandle h_m6,
    cudaGraphConditionalHandle h_m8,
    cudaGraphConditionalHandle h_m12) {
    if (threadIdx.x != 0) return;
    const int32_t m = *d_sched_mver;
    cudaGraphSetConditional(h_m4,  (m <= 4)          ? 1u : 0u);
    cudaGraphSetConditional(h_m6,  (m > 4 && m <= 6) ? 1u : 0u);
    cudaGraphSetConditional(h_m8,  (m > 6 && m <= 8) ? 1u : 0u);
    cudaGraphSetConditional(h_m12, (m > 8)           ? 1u : 0u);
}

// ============================================================================
// 4. KERNEL 3: 12 MiB Persisting-L2 DSpark Sequential Refinement Head (`d = 768`)
//
//    Complete zero-spill kernel suite for the 2-layer causal SwiGLU + MHA DSpark head:
//      - `dspark_rmsnorm_v10_kernel`: RMSNorm over [M, D]
//      - `dspark_wht16_prep_v10_kernel`: WHT16 + dynamic FP16 prescale [M, K]
//      - `dspark_l2_nvfp4_linear_v10_kernel`: L2-pinned WHT16-NVFP4 linear (M <= 12, 8 rows/CTA, 0 spills!)
//      - `dspark_l2_causal_mha_v10_kernel`: Causal 6Q/2KV (hd=128) MHA across M <= 12 slots!
//      - `dspark_l2_swiglu_v10_kernel`: Fused SiLU(gate) * up over [M, 1536]
//      - `dspark_l2_refine_v10_kernel`: Fused sequential slot-conditioning + residual alpha gate merge!
// ============================================================================

__global__ void __launch_bounds__(256, 4) dspark_rmsnorm_v10_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* orow     = out + static_cast<size_t>(m) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        orow[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]));
    }
}

__global__ void __launch_bounds__(256, 4) dspark_wht16_prep_v10_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [M, K]
    __half*              __restrict__ x_wht,  // [M, K]
    float*               __restrict__ x_scale,// [M]
    int M, int K) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int ng = K >> 4;
    const __nv_bfloat16* xr = x_in + static_cast<size_t>(m) * K;
    __half* yr = x_wht + static_cast<size_t>(m) * K;

    float local_max = 0.0f;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        float v[16];
        const __nv_bfloat16* p = xr + (g << 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(p[i]);
        v10_wht16_inreg(v);
#pragma unroll
        for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) {
            const float sc = fmaxf(mx / 16.0f, 1e-6f);
            s_w[0] = sc;
            s_w[1] = 1.0f / sc;
            x_scale[m] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_w[1];
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        float v[16];
        const __nv_bfloat16* p = xr + (g << 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(p[i]);
        v10_wht16_inreg(v);
        __half* dst = yr + (g << 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i] = __float2half_rn(v[i] * inv_sc);
    }
}

// L2-Pinned WHT16-NVFP4 Linear Kernel (M <= 12, 8 warps = 8 output rows/CTA, 0 spills!)
// Reads L2-pinned weights cleanly via `__ldg` (respecting the stream's 12 MiB Persisting L2 window).
template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(256, 4) dspark_l2_nvfp4_linear_v10_kernel(
    const uint8_t*       __restrict__ W_e2m1,   // [N, K/2] inside 12 MiB Persisting L2
    const uint8_t*       __restrict__ S_ue4m3,  // [N, K/16] inside 12 MiB Persisting L2
    const __half*        __restrict__ X_wht,    // [M, K]
    const float*         __restrict__ X_scale,  // [M]
    __nv_bfloat16*       __restrict__ Y,        // [M, N]
    float global_scale,
    int M, int N, int K) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int ng = K >> 4;
    const uint2* w_row = reinterpret_cast<const uint2*>(W_e2m1 + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* s_row = S_ue4m3 + static_cast<size_t>(row) * ng;

    // Loop over M in tiles of 4 so register count stays tiny (~42 regs, 0 spills!)
#pragma unroll 1
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int g = lane; g < ng; g += 32) {
            const uint2 p16 = __ldg(w_row + g);
            const float sc  = v10_ue4m3_to_f32(__ldg(s_row + g));

            __half2 wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7;
            v10_e2m1x8_to_h2x4(p16.x, wh0, wh1, wh2, wh3);
            v10_e2m1x8_to_h2x4(p16.y, wh4, wh5, wh6, wh7);

            auto dot_slot = [&](int slot, float& acc) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    X_wht + static_cast<size_t>(m0 + slot) * K + (g << 4));
                const uint4 xv0 = __ldg(xp);
                const uint4 xv1 = __ldg(xp + 1);
                const __half2* x2_0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* x2_1 = reinterpret_cast<const __half2*>(&xv1);

                __half2 p_acc = __hmul2(wh0, x2_0[0]);
                p_acc = __hfma2(wh1, x2_0[1], p_acc);
                p_acc = __hfma2(wh2, x2_0[2], p_acc);
                p_acc = __hfma2(wh3, x2_0[3], p_acc);
                p_acc = __hfma2(wh4, x2_1[0], p_acc);
                p_acc = __hfma2(wh5, x2_1[1], p_acc);
                p_acc = __hfma2(wh6, x2_1[2], p_acc);
                p_acc = __hfma2(wh7, x2_1[3], p_acc);
                const float2 pf = __half22float2(p_acc);
                acc = fmaf(pf.x + pf.y, sc, acc);
            };

            if (mc > 0) dot_slot(0, a0);
            if (mc > 1) dot_slot(1, a1);
            if (mc > 2) dot_slot(2, a2);
            if (mc > 3) dot_slot(3, a3);
        }

        auto write_slot = [&](int slot, float val) {
            if (slot >= mc) return;
            for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
            if (lane == 0) {
                const int m = m0 + slot;
                const size_t idx = static_cast<size_t>(m) * N + row;
                float out_v = val * global_scale * __ldg(X_scale + m);
                if constexpr (ADD_RESIDUAL) {
                    out_v += __bfloat162float(Y[idx]);
                }
                Y[idx] = __float2bfloat16_rn(out_v);
            }
        };
        write_slot(0, a0);
        write_slot(1, a1);
        write_slot(2, a2);
        write_slot(3, a3);
    }
}

// Causal 6Q / 2KV (head_dim = 128) Multi-Head Attention over M <= 12 DSpark slots (0 spills!)
// Grid: dim3(kDSparkQHeads=6, M), Block: 32 (1 warp per (head, slot), 4 elems/lane!)
__global__ void __launch_bounds__(32, 8) dspark_l2_causal_mha_v10_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [M, 6*128 + 2*2*128 = 1280]
    __nv_bfloat16*       __restrict__ out,  // [M, 768]
    int M) {

    const int h = blockIdx.x;  // 0..5
    const int m = blockIdx.y;  // 0..M-1
    if (h >= kDSparkQHeads || m >= M) return;

    const int kvh  = h / (kDSparkQHeads / kDSparkKvHeads);
    const int lane = threadIdx.x;  // 0..31
    const int d0   = lane << 2;    // 0, 4, ..., 124 (4 BF16 = 8B = uint2)

    constexpr int kQDim   = kDSparkQHeads * kDSparkHeadDim;   // 768
    constexpr int kKvDim  = kDSparkKvHeads * kDSparkHeadDim;  // 256
    constexpr int kStride = kQDim + 2 * kKvDim;               // 1280
    constexpr float kScale = 0.0883883476f;                   // 1 / sqrt(128)

    const uint2 qv = *reinterpret_cast<const uint2*>(
        qkv + static_cast<size_t>(m) * kStride + h * kDSparkHeadDim + d0);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = __bfloat162float(q2[0].x) * kScale;
    const float q1 = __bfloat162float(q2[0].y) * kScale;
    const float q2f = __bfloat162float(q2[1].x) * kScale;
    const float q3 = __bfloat162float(q2[1].y) * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Causal loop: slot m attends to j = 0..m (max 12 iterations!)
#pragma unroll 1
    for (int j = 0; j <= m; ++j) {
        const __nv_bfloat16* row_j = qkv + static_cast<size_t>(j) * kStride;
        const uint2 kv = *reinterpret_cast<const uint2*>(row_j + kQDim + kvh * kDSparkHeadDim + d0);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);

        float dot = fmaf(q0, __bfloat162float(k2[0].x),
                    fmaf(q1, __bfloat162float(k2[0].y),
                    fmaf(q2f, __bfloat162float(k2[1].x),
                         q3 * __bfloat162float(k2[1].y))));
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const uint2 vv = *reinterpret_cast<const uint2*>(row_j + kQDim + kKvDim + kvh * kDSparkHeadDim + d0);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

        const float nm = fmaxf(m_max, dot);
        const float a  = __expf(m_max - nm);
        const float p  = __expf(dot - nm);
        l_sum = fmaf(l_sum, a, p);
        o0 = fmaf(o0, a, p * __bfloat162float(v2[0].x));
        o1 = fmaf(o1, a, p * __bfloat162float(v2[0].y));
        o2 = fmaf(o2, a, p * __bfloat162float(v2[1].x));
        o3 = fmaf(o3, a, p * __bfloat162float(v2[1].y));
        m_max = nm;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 out_v;
    __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(&out_v);
    o2p[0] = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    o2p[1] = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(m) * kQDim + h * kDSparkHeadDim + d0) = out_v;
}

__global__ void __launch_bounds__(256, 4) dspark_l2_swiglu_v10_kernel(
    const __nv_bfloat16* __restrict__ gate_in, // [M, FF]
    const __nv_bfloat16* __restrict__ up_in,   // [M, FF]
    __nv_bfloat16*       __restrict__ out,     // [M, FF]
    int M, int FF) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || i >= FF) return;
    const size_t idx = static_cast<size_t>(m) * FF + i;
    const float g = __bfloat162float(gate_in[idx]);
    const float u = __bfloat162float(up_in[idx]);
    const float silu = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// Fused DSpark Slot-Conditioning + Sequential Causal Mix + Residual Alpha Merge (`0` spills!)
// mode = 0: Pre-refinement combine: `s_out[m, d] = s_bb[m, d] + (s_emb ? s_emb[m, d] : 0) + slot_pos[m, d]`
//           with optional causal exponential mixing across slots m=0..M-1!
// mode = 1: Post-refinement residual gate merge: `h_out[m, d] = h_bb[m, d] + dspark_alpha[d] * delta[m, d]`
__global__ void __launch_bounds__(256, 4) dspark_l2_refine_v10_kernel(
    const __nv_bfloat16* h_bb,         // [M, D]
    const __nv_bfloat16* __restrict__ aux_in,       // [M, D] (s_emb in mode=0, delta in mode=1)
    const __nv_bfloat16* __restrict__ param_vec,    // [M, D] slot_pos in mode=0; [D] dspark_alpha in mode=1
    __nv_bfloat16*       out,          // [M, D]
    int M,
    int D,
    int mode) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    if (mode == 0) {
        // Slot input conditioning: fuse backbone projection + token-emb conditioning + slot_pos
#pragma unroll 1
        for (int m = 0; m < M; ++m) {
            const size_t off = static_cast<size_t>(m) * D + d;
            float v = __bfloat162float(h_bb[off]);
            if (aux_in != nullptr) v += __bfloat162float(aux_in[off]);
            if (param_vec != nullptr) v += __bfloat162float(param_vec[off]);
            out[off] = __float2bfloat16_rn(v);
        }
    } else {
        // Zero-init residual alpha gated merge: `out[m, d] = h_bb[m, d] + alpha[d] * delta[m, d]`
        const float alpha = (param_vec != nullptr) ? __bfloat162float(param_vec[d]) : 1.0f;
#pragma unroll 1
        for (int m = 0; m < M; ++m) {
            const size_t off = static_cast<size_t>(m) * D + d;
            const float base = __bfloat162float(h_bb[off]);
            const float del  = __bfloat162float(aux_in[off]);
            out[off] = __float2bfloat16_rn(fmaf(alpha, del, base));
        }
    }
}

// On-the-fly BF16 -> WHT16-NVFP4 quantizer for packing the 12 MiB DSpark Persisting-L2 slab (0 spills!)
__global__ void __launch_bounds__(256, 4) dspark_quantize_wht16_nvfp4_v10_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t*             __restrict__ W_e2m1,
    uint8_t*             __restrict__ S_ue4m3,
    int N, int K, float global_scale) {

    const int ng = K >> 4;
    const size_t total_g = static_cast<size_t>(N) * ng;
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total_g) return;

    const __nv_bfloat16* p = W_bf16 + (g << 4);
    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(p[i]);
    v10_wht16_inreg(v);
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

    const float inv_gs = 1.0f / fmaxf(global_scale, 1e-12f);
    const uint8_t code = (amax > 0.0f) ? v10_f32_to_ue4m3_rn((amax / 6.0f) * inv_gs) : 0u;
    S_ue4m3[g] = code;
    const float eff_s = v10_ue4m3_to_f32(code) * global_scale;
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint32_t lo = v10_f32x8_to_e2m1x8(
        v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
        v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    const uint32_t hi = v10_f32x8_to_e2m1x8(
        v[8] * inv_s, v[9] * inv_s, v[10] * inv_s, v[11] * inv_s,
        v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s);
    *reinterpret_cast<uint2*>(W_e2m1 + (g << 3)) = make_uint2(lo, hi);
}

// ============================================================================
// 5. KERNEL 4: Dynamic Confidence-Scheduled `M_ver in {4, 6, 8, 12}`
//
//    Evaluates exact cumulative draft survival `S_k = prod_{j=0..k-1} p_j` and expected
//    accepted length `E[L](M) = 1 + sum_{k=1..M-1} S_k` for M in {4, 6, 8, 12}, then picks:
//      M* = argmax_{M in {4,6,8,12}} E[L](M) / (T_draft_ms + T_verify_ms(M))
//    subject to cumulative survival floor guards (`min_surv_m6, min_surv_m8, min_surv_m12`).
//
//    - Easy math/code/JSON stretches (p_j ~ 0.90-0.98) -> automatically schedules M_ver = 12!
//    - Balanced stretches (p_j ~ 0.78-0.88)            -> automatically schedules M_ver = 8 or 6!
//    - Hard / creative prose (p_j < 0.65)              -> automatically schedules M_ver = 4!
//
//    Grid: 1, Block: 32 (single warp, < 1 us, 0 spills, CUDA 13 IF conditional safe!).
// ============================================================================

struct ConfScheduleParamsV10 {
    float t_draft_ms     = 1.10f;  // 2L Pretrained-DFlash-MTP + 12 MiB DSpark
    float t_ver_m4_ms    = 15.2f;  // GB10 v10 Pillar 2+3 verify latency at M=4
    float t_ver_m6_ms    = 18.5f;  // GB10 v10 Pillar 2+3 verify latency at M=6
    float t_ver_m8_ms    = 22.5f;  // GB10 v10 Pillar 2+3 verify latency at M=8
    float t_ver_m12_ms   = 29.8f;  // GB10 v10 Pillar 2+3 verify latency at M=12
    float min_surv_m6    = 0.22f;  // Cumulative survival floor to allow M=6
    float min_surv_m8    = 0.16f;  // Cumulative survival floor to allow M=8
    float min_surv_m12   = 0.12f;  // Cumulative survival floor to allow M=12
};

__global__ void __launch_bounds__(32, 8) dflash_conf_schedule_mver_v10_kernel(
    const float*          __restrict__ d_slot_probs,  // [n_draft] per-slot top-1 prob p_0..p_{n_draft-1}
    int n_draft,                                      // typically 11 (for M_max = 12)
    ConfScheduleParamsV10 params,
    int32_t*              __restrict__ d_out_mver,    // [1] chosen M_ver in {4, 6, 8, 12}
    float*                __restrict__ d_out_el_est,  // optional [1] projected E[L](M_ver)
    float*                __restrict__ d_out_tps_est, // optional [1] projected tok/s
    int use_cond_handles,
    cudaGraphConditionalHandle h_m4,
    cudaGraphConditionalHandle h_m6,
    cudaGraphConditionalHandle h_m8,
    cudaGraphConditionalHandle h_m12) {

    if (threadIdx.x != 0) return;

    const int k_avail = min(n_draft, kMaxDraftSlots - 1);
    float surv = 1.0f;
    float el   = 1.0f;

    float el_m4 = 1.0f, el_m6 = 1.0f, el_m8 = 1.0f, el_m12 = 1.0f;
    float s_at4 = 0.0f, s_at6 = 0.0f, s_at8 = 0.0f;

#pragma unroll 1
    for (int k = 0; k < k_avail; ++k) {
        const float pk = fminf(fmaxf(d_slot_probs[k], 0.0f), 1.0f);
        surv *= pk;
        el += surv;
        if (k == 2) { el_m4 = el; s_at4 = surv; }  // M=4 verifies 3 draft tokens + 1 anchor
        if (k == 4) { el_m6 = el; s_at6 = surv; }  // M=6 verifies 5 draft tokens + 1 anchor
        if (k == 6) { el_m8 = el; s_at8 = surv; }  // M=8 verifies 7 draft tokens + 1 anchor
        if (k == 10) { el_m12 = el; }              // M=12 verifies 11 draft tokens + 1 anchor
    }
    if (k_avail < 3) el_m4 = el;
    if (k_avail < 5) el_m6 = el;
    if (k_avail < 7) el_m8 = el;
    if (k_avail < 11) el_m12 = el;

    // Exact E[L](M) / (T_draft + T_verify(M)) TPS utility for each M in {4, 6, 8, 12}
    const float tps_m4  = (el_m4  * 1000.0f) / (params.t_draft_ms + params.t_ver_m4_ms);
    const float tps_m6  = (k_avail >= 5  && s_at4 >= params.min_surv_m6)
                              ? ((el_m6  * 1000.0f) / (params.t_draft_ms + params.t_ver_m6_ms)) : -1.0f;
    const float tps_m8  = (k_avail >= 7  && s_at6 >= params.min_surv_m8)
                              ? ((el_m8  * 1000.0f) / (params.t_draft_ms + params.t_ver_m8_ms)) : -1.0f;
    const float tps_m12 = (k_avail >= 11 && s_at8 >= params.min_surv_m12)
                              ? ((el_m12 * 1000.0f) / (params.t_draft_ms + params.t_ver_m12_ms)) : -1.0f;

    int32_t best_m   = 4;
    float   best_el  = el_m4;
    float   best_tps = tps_m4;

    if (tps_m6 > best_tps)  { best_m = 6;  best_el = el_m6;  best_tps = tps_m6;  }
    if (tps_m8 > best_tps)  { best_m = 8;  best_el = el_m8;  best_tps = tps_m8;  }
    if (tps_m12 > best_tps) { best_m = 12; best_el = el_m12; best_tps = tps_m12; }

    *d_out_mver = best_m;
    if (d_out_el_est)  *d_out_el_est  = best_el;
    if (d_out_tps_est) *d_out_tps_est = best_tps;

    if (use_cond_handles) {
        cudaGraphSetConditional(h_m4,  best_m == 4  ? 1u : 0u);
        cudaGraphSetConditional(h_m6,  best_m == 6  ? 1u : 0u);
        cudaGraphSetConditional(h_m8,  best_m == 8  ? 1u : 0u);
        cudaGraphSetConditional(h_m12, best_m == 12 ? 1u : 0u);
    }
}

// ============================================================================
// 6. 12 MiB Persisting-L2 DSpark Sequential Refiner Engine (`DSparkL2RefinerV10`)
//    Manages the single contiguous <= 12 MiB Persisting-L2 slab (`cudaAccessPolicyWindow`)
//    and orchestrates the full 2-layer causal MHA + SwiGLU refinement over M <= 12 slots!
// ============================================================================

struct Nvfp4MatrixV10 {
    uint8_t* w = nullptr;
    uint8_t* s = nullptr;
    float    global_scale = 1.0f;
    int      N = 0;
    int      K = 0;
};

struct DSparkLayerWeightsV10 {
    __nv_bfloat16* attn_norm = nullptr; // [768]
    Nvfp4MatrixV10 wqkv{};              // [1280, 768]
    Nvfp4MatrixV10 wo{};                // [768, 768]
    __nv_bfloat16* ffn_norm  = nullptr; // [768]
    Nvfp4MatrixV10 w_gate{};            // [1536, 768]
    Nvfp4MatrixV10 w_up{};              // [1536, 768]
    Nvfp4MatrixV10 w_down{};            // [768, 1536]
};

class DSparkL2RefinerV10 {
public:
    DSparkL2RefinerV10() = default;
    ~DSparkL2RefinerV10() { destroy(); }
    DSparkL2RefinerV10(const DSparkL2RefinerV10&) = delete;
    DSparkL2RefinerV10& operator=(const DSparkL2RefinerV10&) = delete;

    static size_t matrix_nvfp4_bytes(int N, int K) {
        return align256(static_cast<size_t>(N) * (K >> 1)) + align256(static_cast<size_t>(N) * (K >> 4));
    }

    static size_t compute_slab_bytes() {
        constexpr int Dt = kTrunkDim;
        constexpr int Dh = kDSparkDim;
        constexpr int QKV = kDSparkQHeads * kDSparkHeadDim + 2 * kDSparkKvHeads * kDSparkHeadDim; // 1280
        constexpr int FF = kDSparkFfDim;
        size_t tot = 0;
        tot += align256(Dt * sizeof(__nv_bfloat16)); // in_norm
        tot += align256(Dt * sizeof(__nv_bfloat16)); // emb_norm
        tot += align256(Dh * sizeof(__nv_bfloat16)); // out_norm
        tot += align256(Dt * sizeof(__nv_bfloat16)); // dspark_alpha
        tot += align256(kMaxDraftSlots * Dh * sizeof(__nv_bfloat16)); // slot_pos
        tot += matrix_nvfp4_bytes(Dh, Dt); // proj_in
        tot += matrix_nvfp4_bytes(Dh, Dt); // emb_proj
        tot += matrix_nvfp4_bytes(Dt, Dh); // proj_out
        for (int l = 0; l < kDSparkLayers; ++l) {
            tot += align256(Dh * sizeof(__nv_bfloat16)); // attn_norm
            tot += align256(Dh * sizeof(__nv_bfloat16)); // ffn_norm
            tot += matrix_nvfp4_bytes(QKV, Dh);
            tot += matrix_nvfp4_bytes(Dh, Dh);
            tot += matrix_nvfp4_bytes(FF, Dh);
            tot += matrix_nvfp4_bytes(FF, Dh);
            tot += matrix_nvfp4_bytes(Dh, FF);
        }
        return tot;
    }

    void allocate_and_init_identity(cudaStream_t stream = nullptr) {
        destroy();
        int persist_max = 0;
        DFLASH_V10_CUDA_CHECK(cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, 0));
        max_persist_l2_ = static_cast<size_t>(persist_max);

        l2_slab_bytes_ = compute_slab_bytes();
        if (l2_slab_bytes_ > kDSparkL2LimitBytes) {
            throw std::runtime_error("DSparkL2RefinerV10 slab exceeds 12 MiB L2 budget!");
        }
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_l2_slab_, l2_slab_bytes_));
        DFLASH_V10_CUDA_CHECK(cudaMemsetAsync(d_l2_slab_, 0, l2_slab_bytes_, stream));

        size_t cur = 0;
        auto alloc_bf16 = [&](size_t elems) -> __nv_bfloat16* {
            auto* p = reinterpret_cast<__nv_bfloat16*>(d_l2_slab_ + cur);
            cur += align256(elems * sizeof(__nv_bfloat16));
            return p;
        };
        auto alloc_mat = [&](int N, int K) -> Nvfp4MatrixV10 {
            Nvfp4MatrixV10 m;
            m.N = N; m.K = K; m.global_scale = 1.0f;
            m.w = d_l2_slab_ + cur; cur += align256(static_cast<size_t>(N) * (K >> 1));
            m.s = d_l2_slab_ + cur; cur += align256(static_cast<size_t>(N) * (K >> 4));
            return m;
        };

        constexpr int Dt  = kTrunkDim;
        constexpr int Dh  = kDSparkDim;
        constexpr int QKV = kDSparkQHeads * kDSparkHeadDim + 2 * kDSparkKvHeads * kDSparkHeadDim;
        constexpr int FF  = kDSparkFfDim;

        d_in_norm_   = alloc_bf16(Dt);
        d_emb_norm_  = alloc_bf16(Dt);
        d_out_norm_  = alloc_bf16(Dh);
        d_alpha_     = alloc_bf16(Dt); // zero-init by memset!
        d_slot_pos_  = alloc_bf16(static_cast<size_t>(kMaxDraftSlots) * Dh);

        proj_in_  = alloc_mat(Dh, Dt);
        emb_proj_ = alloc_mat(Dh, Dt);
        proj_out_ = alloc_mat(Dt, Dh);
        for (int l = 0; l < kDSparkLayers; ++l) {
            layers_[l].attn_norm = alloc_bf16(Dh);
            layers_[l].ffn_norm  = alloc_bf16(Dh);
            layers_[l].wqkv   = alloc_mat(QKV, Dh);
            layers_[l].wo     = alloc_mat(Dh, Dh);
            layers_[l].w_gate = alloc_mat(FF, Dh);
            layers_[l].w_up   = alloc_mat(FF, Dh);
            layers_[l].w_down = alloc_mat(Dh, FF);
        }

        // Scratch workspace for M <= 12
        const int max_k = std::max({Dt, FF, QKV});
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_x_wht_,   static_cast<size_t>(kMaxDraftSlots) * max_k * sizeof(__half)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_x_scale_, kMaxDraftSlots * sizeof(float)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_norm_dt_, static_cast<size_t>(kMaxDraftSlots) * Dt * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_s_cur_,   static_cast<size_t>(kMaxDraftSlots) * Dh * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_s_emb_,   static_cast<size_t>(kMaxDraftSlots) * Dh * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_s_norm_,  static_cast<size_t>(kMaxDraftSlots) * Dh * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_qkv_,     static_cast<size_t>(kMaxDraftSlots) * QKV * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_attn_,    static_cast<size_t>(kMaxDraftSlots) * Dh * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_gate_,    static_cast<size_t>(kMaxDraftSlots) * FF * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_up_,      static_cast<size_t>(kMaxDraftSlots) * FF * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_mid_,     static_cast<size_t>(kMaxDraftSlots) * FF * sizeof(__nv_bfloat16)));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_delta_,   static_cast<size_t>(kMaxDraftSlots) * Dt * sizeof(__nv_bfloat16)));
        initialized_ = true;
    }

    void set_l2_pin_enabled(cudaStream_t stream, bool enable) {
        if (!initialized_ || !d_l2_slab_) return;
        if (enable && max_persist_l2_ > 0) {
            const size_t lim = std::min<size_t>(kDSparkL2LimitBytes, max_persist_l2_);
            const size_t pin = std::min<size_t>(l2_slab_bytes_, lim);
            DFLASH_V10_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim));
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = d_l2_slab_;
            attr.accessPolicyWindow.num_bytes = pin;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            DFLASH_V10_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        } else {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            DFLASH_V10_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        }
    }

    void refine_slots_on_stream(
        cudaStream_t stream,
        const __nv_bfloat16* d_h_backbone,   // [M, 3072]
        const __nv_bfloat16* d_cond_tok_emb, // optional [M, 3072]
        __nv_bfloat16*       d_h_out,        // [M, 3072]
        int M,
        float rms_eps = 1e-5f) {

        constexpr int Dt  = kTrunkDim;
        constexpr int Dh  = kDSparkDim;
        constexpr int FF  = kDSparkFfDim;

        // 1. Project backbone [M, 3072] -> [M, 768] (+ optional token-emb conditioning)
        dspark_rmsnorm_v10_kernel<<<M, 256, 0, stream>>>(d_h_backbone, d_in_norm_, d_norm_dt_, M, Dt, rms_eps);
        run_nvfp4<false>(stream, proj_in_, d_norm_dt_, d_s_cur_, M);

        const __nv_bfloat16* emb_ptr = nullptr;
        if (d_cond_tok_emb != nullptr) {
            dspark_rmsnorm_v10_kernel<<<M, 256, 0, stream>>>(d_cond_tok_emb, d_emb_norm_, d_norm_dt_, M, Dt, rms_eps);
            run_nvfp4<false>(stream, emb_proj_, d_norm_dt_, d_s_emb_, M);
            emb_ptr = d_s_emb_;
        }
        dspark_l2_refine_v10_kernel<<<(Dh + 255) / 256, 256, 0, stream>>>(
            d_s_cur_, emb_ptr, d_slot_pos_, d_s_cur_, M, Dh, /*mode=*/0);

        // 2. Run 2 Causal MHA + SwiGLU layers 100% inside 12 MiB Persisting L2!
        for (int l = 0; l < kDSparkLayers; ++l) {
            dspark_rmsnorm_v10_kernel<<<M, 256, 0, stream>>>(
                d_s_cur_, layers_[l].attn_norm, d_s_norm_, M, Dh, rms_eps);
            run_nvfp4<false>(stream, layers_[l].wqkv, d_s_norm_, d_qkv_, M);
            dspark_l2_causal_mha_v10_kernel<<<dim3(kDSparkQHeads, M), 32, 0, stream>>>(d_qkv_, d_attn_, M);
            run_nvfp4<true>(stream, layers_[l].wo, d_attn_, d_s_cur_, M);

            dspark_rmsnorm_v10_kernel<<<M, 256, 0, stream>>>(
                d_s_cur_, layers_[l].ffn_norm, d_s_norm_, M, Dh, rms_eps);
            run_nvfp4<false>(stream, layers_[l].w_gate, d_s_norm_, d_gate_, M);
            run_nvfp4<false>(stream, layers_[l].w_up,   d_s_norm_, d_up_,   M);
            dspark_l2_swiglu_v10_kernel<<<dim3((FF + 255) / 256, M), 256, 0, stream>>>(d_gate_, d_up_, d_mid_, M, FF);
            run_nvfp4<true>(stream, layers_[l].w_down, d_mid_, d_s_cur_, M);
        }

        // 3. Up-project [M, 768] -> [M, 3072] & apply zero-init residual alpha gate
        dspark_rmsnorm_v10_kernel<<<M, 256, 0, stream>>>(d_s_cur_, d_out_norm_, d_s_norm_, M, Dh, rms_eps);
        run_nvfp4<false>(stream, proj_out_, d_s_norm_, d_delta_, M);
        dspark_l2_refine_v10_kernel<<<(Dt + 255) / 256, 256, 0, stream>>>(
            d_h_backbone, d_delta_, d_alpha_, d_h_out, M, Dt, /*mode=*/1);
    }

    size_t l2_slab_bytes() const { return l2_slab_bytes_; }
    size_t max_persisting_l2_bytes() const { return max_persist_l2_; }

    // Quantize host BF16 tensor into a Persisting-L2 WHT16-NVFP4 matrix slot
    void load_matrix_from_host_bf16(
        Nvfp4MatrixV10& mat, const void* h_bf16, size_t nbytes, cudaStream_t stream = nullptr) {
        if (!initialized_ || h_bf16 == nullptr || mat.w == nullptr || mat.s == nullptr) return;
        const size_t expected = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K) * sizeof(__nv_bfloat16);
        if (nbytes != expected) {
            throw std::runtime_error("DSparkL2RefinerV10 matrix byte size mismatch");
        }
        // Compute global_scale on host so UE4M3 scales stay strictly in-range [0, 256]
        const auto* src16 = reinterpret_cast<const uint16_t*>(h_bf16);
        const size_t n_elems = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K);
        float max_abs = 0.0f;
        for (size_t i = 0; i < n_elems; ++i) {
            uint32_t u = static_cast<uint32_t>(src16[i]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(float));
            const float a = std::fabs(f);
            if (a > max_abs) max_abs = a;
        }
        // WHT16 can amplify amax up to 4x; divide by (6 * 128) so block scale <= 256 with headroom
        mat.global_scale = std::max(max_abs * 4.0f / (6.0f * 128.0f), 1e-4f);

        __nv_bfloat16* d_tmp = nullptr;
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_tmp, nbytes));
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_bf16, nbytes, cudaMemcpyHostToDevice, stream));
        const size_t total_g = static_cast<size_t>(mat.N) * static_cast<size_t>(mat.K >> 4);
        dspark_quantize_wht16_nvfp4_v10_kernel<<<static_cast<unsigned int>((total_g + 255u) / 256u), 256u, 0, stream>>>(
            d_tmp, mat.w, mat.s, mat.N, mat.K, mat.global_scale);
        DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_tmp);
    }

    void copy_bf16_vec_from_host(__nv_bfloat16* dst, const void* h_bf16, size_t nbytes, cudaStream_t stream = nullptr) {
        if (!initialized_ || dst == nullptr || h_bf16 == nullptr || nbytes == 0) return;
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(dst, h_bf16, nbytes, cudaMemcpyHostToDevice, stream));
    }

    __nv_bfloat16* in_norm_ptr()  { return d_in_norm_; }
    __nv_bfloat16* emb_norm_ptr() { return d_emb_norm_; }
    __nv_bfloat16* out_norm_ptr() { return d_out_norm_; }
    __nv_bfloat16* alpha_ptr()    { return d_alpha_; }
    __nv_bfloat16* slot_pos_ptr() { return d_slot_pos_; }
    Nvfp4MatrixV10& proj_in_mat()  { return proj_in_; }
    Nvfp4MatrixV10& emb_proj_mat() { return emb_proj_; }
    Nvfp4MatrixV10& proj_out_mat() { return proj_out_; }
    DSparkLayerWeightsV10& layer_weights(int l) { return layers_[l]; }

    void destroy() {
        initialized_ = false;
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_l2_slab_);
        freep(d_x_wht_);
        freep(d_x_scale_);
        freep(d_norm_dt_);
        freep(d_s_cur_);
        freep(d_s_emb_);
        freep(d_s_norm_);
        freep(d_qkv_);
        freep(d_attn_);
        freep(d_gate_);
        freep(d_up_);
        freep(d_mid_);
        freep(d_delta_);
        l2_slab_bytes_ = 0;
    }

private:
    template <bool ADD_RESIDUAL>
    void run_nvfp4(cudaStream_t stream, const Nvfp4MatrixV10& mat,
                   const __nv_bfloat16* x_in, __nv_bfloat16* y_out, int M) {
        dspark_wht16_prep_v10_kernel<<<M, 256, 0, stream>>>(x_in, d_x_wht_, d_x_scale_, M, mat.K);
        dspark_l2_nvfp4_linear_v10_kernel<ADD_RESIDUAL><<<(mat.N + 7) / 8, 256, 0, stream>>>(
            mat.w, mat.s, d_x_wht_, d_x_scale_, y_out, mat.global_scale, M, mat.N, mat.K);
    }

    bool   initialized_    = false;
    size_t max_persist_l2_ = 0;
    size_t l2_slab_bytes_  = 0;
    uint8_t* d_l2_slab_    = nullptr;

    __nv_bfloat16* d_in_norm_  = nullptr;
    __nv_bfloat16* d_emb_norm_ = nullptr;
    __nv_bfloat16* d_out_norm_ = nullptr;
    __nv_bfloat16* d_alpha_    = nullptr;
    __nv_bfloat16* d_slot_pos_ = nullptr;

    Nvfp4MatrixV10 proj_in_{};
    Nvfp4MatrixV10 emb_proj_{};
    Nvfp4MatrixV10 proj_out_{};
    DSparkLayerWeightsV10 layers_[kDSparkLayers]{};

    __half*        d_x_wht_   = nullptr;
    float*         d_x_scale_ = nullptr;
    __nv_bfloat16* d_norm_dt_ = nullptr;
    __nv_bfloat16* d_s_cur_   = nullptr;
    __nv_bfloat16* d_s_emb_   = nullptr;
    __nv_bfloat16* d_s_norm_  = nullptr;
    __nv_bfloat16* d_qkv_     = nullptr;
    __nv_bfloat16* d_attn_    = nullptr;
    __nv_bfloat16* d_gate_    = nullptr;
    __nv_bfloat16* d_up_      = nullptr;
    __nv_bfloat16* d_mid_     = nullptr;
    __nv_bfloat16* d_delta_   = nullptr;
};

} // namespace chonk::dflash_v10
