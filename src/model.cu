#include "model.hpp"
#include "kernels_mxfp4.cuh"
#include "kernels_int4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_gdp.cuh"
#include "kernels_dsa.cuh"
#include "kernels_misc.cuh"
#include "kernels_sm121_prefill.cuh"
#include "kernels_moe_adaptive.cuh"
#include "kernels_mxfp4_w25.cuh"
#include "kernels_q3nl_linear.cuh"
#include "kernels_dflash2.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_nvfp4_wht16.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_prefill_v8.cuh"
#include "kernels_spectral_w1_v9.cuh"
#include "kernels_peagle3_v9.cuh"
#include "prefill_fp8.cuh"
#include "prefill_nvfp4.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#if defined(__linux__)
#include <fcntl.h>
#endif

namespace chonk {

using namespace chonk::kernels;

#define CHONK_CUDA_CHECK(call)                                                           \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error: ") +                       \
                                     cudaGetErrorString(err__) + " at " +                \
                                     __FILE__ + ":" + std::to_string(__LINE__));         \
        }                                                                                \
    } while (0)

#define CHONK_CUBLAS_CHECK(call)                                                         \
    do {                                                                                 \
        cublasStatus_t st__ = (call);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                             \
            throw std::runtime_error(std::string("cuBLAS error: ") +                     \
                                     std::to_string(static_cast<int>(st__)) + " at " +   \
                                     __FILE__ + ":" + std::to_string(__LINE__));         \
        }                                                                                \
    } while (0)

// ============================================================================
// Small Helper Kernels (BF16<->FP32 conversion & fast GPU argmax)
// ============================================================================
__global__ static void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

__global__ static void bf16_to_half_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__bfloat162float(in[i]));
}

// ============================================================================
// V7 3-Tap Zero-Init Residual EAGLE-3 Kernels (Unit RMSNorm eps=1e-5 + Top-16)
// ============================================================================

// Pack src [T, D] BF16 -> dst [T, 3, D] slot `tap_slot` with unit-weight RMSNorm (eps=1e-5, FP32 accum, RN BF16)
__global__ static void eagle3_pack_tap_unit_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T, int D, int tap_slot, float eps) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* srow = src + static_cast<size_t>(t) * D;
    __nv_bfloat16* drow = dst + (static_cast<size_t>(t) * 3 + tap_slot) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        const float v = __bfloat162float(srow[d]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (bdim >> 5); ++w) tot += s_warp[w];
        s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int d = tid; d < D; d += bdim) {
        drow[d] = __float2bfloat16_rn(__bfloat162float(srow[d]) * inv);
    }
}

// Build h_cat [T, 3*D] BF16 = concat(h_0, h_1, rms_norm_unit(h_2, eps)) from taps [T, 3, D] BF16
// (h_0 and h_1 in taps are already unit-RMSNorm'd at capture; h_2 is verbatim d_final_hidden_)
__global__ static void eagle3_build_hcat_bf16_kernel(
    const __nv_bfloat16* __restrict__ taps, // [T, 3, D]
    __nv_bfloat16* __restrict__ h_cat,      // [T, 3 * D]
    int T, int D, float eps) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* t0 = taps + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* t1 = taps + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* t2 = taps + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* dst = h_cat + static_cast<size_t>(t) * (3 * D);

    float sq2 = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        dst[d]         = t0[d];
        dst[D + d]     = t1[d];
        const float v2 = __bfloat162float(t2[d]);
        sq2 = fmaf(v2, v2, sq2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq2 += __shfl_xor_sync(0xFFFFFFFFu, sq2, off);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq2;
    __syncthreads();
    __shared__ float s_inv2;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (bdim >> 5); ++w) tot += s_warp[w];
        s_inv2 = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv2 = s_inv2;
    for (int d = tid; d < D; d += bdim) {
        dst[2 * D + d] = __float2bfloat16_rn(__bfloat162float(t2[d]) * inv2);
    }
}

// Exact 2-Pass Top-16 Extraction from FP32 Logits [M, V] (deterministic smaller-id tie-break!)
// Pass 1: Grid = dim3(32, M), Block = 256 -> [M, 32, 16]
__global__ static void eagle3_topk16_pass1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int M, int V) {

    const int chunk = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const int chunk_sz = (V + 31) / 32;
    const int start = chunk * chunk_sz;
    const int end = (start + chunk_sz < V) ? (start + chunk_sz) : V;
    const float* row = logits + static_cast<size_t>(m) * V;

    __shared__ int32_t s_picked;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float reg_v[40];
    int32_t reg_i[40];
    int n_loc = 0;
    for (int idx = start + tid; idx < end && n_loc < 40; idx += bdim) {
        reg_v[n_loc] = row[idx];
        reg_i[n_loc] = idx;
        ++n_loc;
    }

    for (int k = 0; k < 16; ++k) {
        float best_v = -3.4e38f;
        int32_t best_i = 0x7FFFFFFF;
        for (int r = 0; r < n_loc; ++r) {
            if (reg_v[r] > best_v || (reg_v[r] == best_v && reg_i[r] < best_i)) {
                best_v = reg_v[r];
                best_i = reg_i[r];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wv[lane] : -3.4e38f;
            int32_t id = (lane < 8) ? s_wi[lane] : 0x7FFFFFFF;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0) {
                s_picked = id;
                part_vals[(static_cast<size_t>(m) * 32 + chunk) * 16 + k] = v;
                part_ids[(static_cast<size_t>(m) * 32 + chunk) * 16 + k] = id;
            }
        }
        __syncthreads();
        const int32_t win_id = s_picked;
        for (int r = 0; r < n_loc; ++r) {
            if (reg_i[r] == win_id) reg_v[r] = -3.4e38f;
        }
    }
}

// Pass 2: Grid = M, Block = 256 -> merges 32*16 = 512 candidates into exact global Top-16 [M, 16]
__global__ static void eagle3_topk16_pass2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int M) {

    const int m = blockIdx.x;
    if (m >= M) return;

    const float* pv = part_vals + static_cast<size_t>(m) * 512;
    const int32_t* pi = part_ids + static_cast<size_t>(m) * 512;

    float reg_v[2];
    int32_t reg_i[2];
    reg_v[0] = pv[threadIdx.x];
    reg_i[0] = pi[threadIdx.x];
    reg_v[1] = pv[threadIdx.x + 256];
    reg_i[1] = pi[threadIdx.x + 256];

    __shared__ int32_t s_win;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int k = 0; k < 16; ++k) {
        float best_v = reg_v[0];
        int32_t best_i = reg_i[0];
        if (reg_v[1] > best_v || (reg_v[1] == best_v && reg_i[1] < best_i)) {
            best_v = reg_v[1];
            best_i = reg_i[1];
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wv[lane] : -3.4e38f;
            int32_t id = (lane < 8) ? s_wi[lane] : 0x7FFFFFFF;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0) {
                s_win = id;
                out_vals[static_cast<size_t>(m) * 16 + k] = v;
                out_ids[static_cast<size_t>(m) * 16 + k] = id;
            }
        }
        __syncthreads();
        const int32_t win_id = s_win;
        if (reg_i[0] == win_id) reg_v[0] = -3.4e38f;
        if (reg_i[1] == win_id) reg_v[1] = -3.4e38f;
    }
}

__global__ static void bf16_to_half_div16_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__bfloat162float(in[i]) * 0.0625f);
}

__global__ static void split_dsa_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [T, 4608]
    __nv_bfloat16* __restrict__ q,         // [T, 4096]
    __nv_bfloat16* __restrict__ k,         // [T, 256]
    __nv_bfloat16* __restrict__ v,         // [T, 256]
    int T) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * 4608;
    if (idx >= total) return;
    int t = static_cast<int>(idx / 4608);
    int c = static_cast<int>(idx % 4608);
    __nv_bfloat16 val = qkv[idx];
    if (c < 4096)      q[static_cast<size_t>(t) * 4096 + c] = val;
    else if (c < 4352) k[static_cast<size_t>(t) * 256 + (c - 4096)] = val;
    else               v[static_cast<size_t>(t) * 256 + (c - 4352)] = val;
}

__global__ static void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

__global__ static void argmax_f32_kernel(const float* __restrict__ logits, int V, uint64_t* __restrict__ packed_best) {
    float best_v = -INFINITY;
    int best_i = 0;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(V); i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int>(i);
        }
    }
    // Warp reduce
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((threadIdx.x & 31) == 0 && best_v > -INFINITY) {
        atomic_max_logit_row(packed_best, best_v, best_i, V);
    }
}

// V4 Track C: Single-CTA Top-2 extractor on 512 exact rescored draft candidates (<2 us!)
// Guarantees *dst_top2 != *dst_top1 so speculative tree alt-branch b0 is ALWAYS distinct from a0.
__global__ static void draft_top2_from_rescore_kernel(
    const int32_t* __restrict__ cand_ids,   // [N] (N=512)
    const float*   __restrict__ cand_vals,  // [N]
    int N,
    int32_t* __restrict__ dst_top1,
    int32_t* __restrict__ dst_top2) {

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto push_top2 = [](float v, int32_t id, float& v1, int32_t& i1, float& v2, int32_t& i2) {
        if (id < 0) return;
        if (id == i1) {
            if (v > v1) v1 = v;
            return;
        }
        if (v > v1 || (v == v1 && (i1 < 0 || id < i1))) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = id;
        } else if (id == i2) {
            if (v > v2) v2 = v;
        } else if (v > v2 || (v == v2 && (i2 < 0 || id < i2))) {
            v2 = v; i2 = id;
        }
    };

    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = -1, i2 = -1;
    for (int k = tid; k < N; k += blockDim.x) {
        push_top2(cand_vals[k], cand_ids[k], v1, i1, v2, i2);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, offset);
        int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, offset);
        float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, offset);
        int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, offset);
        push_top2(ov1, oi1, v1, i1, v2, i2);
        push_top2(ov2, oi2, v1, i1, v2, i2);
    }

    __shared__ float sv1[8], sv2[8];
    __shared__ int32_t si1[8], si2[8];
    if (lane == 0) {
        sv1[warp] = v1; si1[warp] = i1;
        sv2[warp] = v2; si2[warp] = i2;
    }
    __syncthreads();

    if (tid == 0) {
        float bv1 = -INFINITY, bv2 = -INFINITY;
        int32_t bi1 = -1, bi2 = -1;
        for (int w = 0; w < 8; ++w) {
            push_top2(sv1[w], si1[w], bv1, bi1, bv2, bi2);
            push_top2(sv2[w], si2[w], bv1, bi1, bv2, bi2);
        }
        if (bi1 < 0) bi1 = 0;
        if (bi2 < 0 || bi2 == bi1) bi2 = (bi1 == 0) ? 1 : 0;
        *dst_top1 = bi1;
        *dst_top2 = bi2;
    }
}

// V6 1-Kernel Vectorized GDP Rollback across all 32 GDP layers (1 launch instead of 128 cudaMemcpyAsync!)
// Grid = (num_gdp_layers), Block = 256
__global__ static void rollback_gdp_slot_kernel(
    float* const* __restrict__ dst_S,
    const float* const* __restrict__ src_S_ckpt,
    __nv_bfloat16* const* __restrict__ dst_cq,
    const __nv_bfloat16* const* __restrict__ src_cq_ckpt,
    __nv_bfloat16* const* __restrict__ dst_ck,
    const __nv_bfloat16* const* __restrict__ src_ck_ckpt,
    __nv_bfloat16* const* __restrict__ dst_cv,
    const __nv_bfloat16* const* __restrict__ src_cv_ckpt,
    int ckpt_idx) {

    const int l = blockIdx.x;
    const int tid = threadIdx.x;

    constexpr int kS_U4  = (24 * 64 * 128 * sizeof(float)) / 16;          // 49152
    constexpr int kCq_U4 = (24 * 3 * 128 * sizeof(__nv_bfloat16)) / 16;   // 1152
    constexpr int kCk_U4 = (24 * 3 * 3 * 128 * sizeof(__nv_bfloat16)) / 16; // 3456
    constexpr int kCv_U4 = (24 * 3 * 3 * 64 * sizeof(__nv_bfloat16)) / 16;  // 1728

    const size_t ck = static_cast<size_t>(ckpt_idx);
    uint4* dS = reinterpret_cast<uint4*>(dst_S[l]);
    const uint4* sS = reinterpret_cast<const uint4*>(src_S_ckpt[l]) + ck * kS_U4;
    for (int i = tid; i < kS_U4; i += blockDim.x) {
        dS[i] = ld_cs_u4(sS + i);
    }
    uint4* dQ = reinterpret_cast<uint4*>(dst_cq[l]);
    const uint4* sQ = reinterpret_cast<const uint4*>(src_cq_ckpt[l]) + ck * kCq_U4;
    for (int i = tid; i < kCq_U4; i += blockDim.x) {
        dQ[i] = ld_cs_u4(sQ + i);
    }
    uint4* dK = reinterpret_cast<uint4*>(dst_ck[l]);
    const uint4* sK = reinterpret_cast<const uint4*>(src_ck_ckpt[l]) + ck * kCk_U4;
    for (int i = tid; i < kCk_U4; i += blockDim.x) {
        dK[i] = ld_cs_u4(sK + i);
    }
    uint4* dV = reinterpret_cast<uint4*>(dst_cv[l]);
    const uint4* sV = reinterpret_cast<const uint4*>(src_cv_ckpt[l]) + ck * kCv_U4;
    for (int i = tid; i < kCv_U4; i += blockDim.x) {
        dV[i] = ld_cs_u4(sV + i);
    }
}

// Ensure any active per-slot Think-Guard bias token is present inside the 512 candidates before exact rescore!
// Grid = (M), Block = 256
__global__ static void ensure_bias_tok_in_cands_kernel(
    int32_t* __restrict__ cand_ids,         // [M, 512]
    const int32_t* __restrict__ d_bias_tok, // [B]
    const float* __restrict__ d_bias_val,   // [B]
    int B, int V_per, int V) {

    const int row = blockIdx.x;
    const int b = (V_per > 0) ? (row / V_per) : row;
    if (b >= B) return;
    const int32_t btok = d_bias_tok[b];
    const float bval = d_bias_val[b];
    if (btok < 0 || btok >= V || bval == 0.0f) return;

    int32_t* ids = cand_ids + static_cast<size_t>(row) * 512;
    const int tid = threadIdx.x;
    const int found = (ids[tid] == btok || ids[tid + 256] == btok) ? 1 : 0;
    const int any_found = __syncthreads_or(found);
    if (!any_found && tid == 0) {
        ids[511] = btok;
    }
}

// Apply optional per-slot Think-Guard logit bias to rescored Top-512 scores & compute exact argmax -> d_cs_best_[0..M-1]
// Grid = (M), Block = 256
__global__ static void apply_bias_and_argmax_top512_kernel(
    const int32_t* __restrict__ cand_ids,   // [M, 512]
    float* __restrict__ cand_vals,          // [M, 512]
    const int32_t* __restrict__ d_bias_tok, // [B] or nullptr
    const float* __restrict__ d_bias_val,   // [B] or nullptr
    uint64_t* __restrict__ packed_best,     // [M]
    int B, int V_per, int V) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int b = (V_per > 0) ? (row / V_per) : row;
    const int32_t btok = (d_bias_tok != nullptr && b < B) ? d_bias_tok[b] : -1;
    const float bval = (d_bias_val != nullptr && b < B) ? d_bias_val[b] : 0.0f;

    const int32_t* ids = cand_ids + static_cast<size_t>(row) * 512;
    float* vals = cand_vals + static_cast<size_t>(row) * 512;

    const int k0 = tid;
    const int k1 = tid + 256;
    const int32_t id0 = ids[k0];
    const int32_t id1 = ids[k1];
    float v0 = vals[k0];
    float v1 = vals[k1];
    if (btok >= 0 && bval != 0.0f) {
        if (id0 == btok) { v0 += bval; vals[k0] = v0; }
        if (id1 == btok) { v1 += bval; vals[k1] = v1; }
    }

    float best_v = -INFINITY;
    int32_t best_i = 0;
    if (id0 >= 0 && id0 < V) { best_v = v0; best_i = id0; }
    if (id1 >= 0 && id1 < V && (v1 > best_v || (v1 == best_v && id1 < best_i))) {
        best_v = v1; best_i = id1;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov; best_i = oi;
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();

    if (tid == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w]; bi = si[w];
            }
        }
        uint32_t ordered = float_to_ordered_u32(bv);
        uint32_t tie = static_cast<uint32_t>(V - 1 - bi);
        packed_best[row] = (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(tie);
    }
}

// V7 Zero-KL Helper: Pack ONLY Indexer K into FP8 cache when kv_pos + T <= 2048 (non-graph prefill)!
// Saves idx_weights_proj + idx_q_norm + idx_wq_b across all 8 DSA layers while keeping st.idx_k_fp8 exact!
// Grid = (T), Block = 32 threads (1 warp per token)
__global__ static void dsa_indexer_pack_k_only_kernel(
    const __nv_bfloat16* __restrict__ k_idx_in,  // [T, 128] (post k_norm LayerNorm)
    uint8_t* __restrict__ k_cache_fp8,           // [pool_tokens, 128]
    float* __restrict__ k_cache_scale,           // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= T || lane >= 32) return;

    const __nv_bfloat16* src = k_idx_in + static_cast<size_t>(t) * 128;
    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const int phys = kv_phys_pos(page_table, pos_start + t);
    uint8_t* dst = k_cache_fp8 + static_cast<size_t>(phys) * 128;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) k_cache_scale[phys] = scale;
}

// V7 Zero-KL MTP Helper: Dense (<=topk) or Sink+Local-Window (>topk) index fill, skipping all 8 MTP indexer kernels!
// Exact for all seq_len <= 2048; preserves 64 attention sinks + 1984 local window for >2048 (0.0000 trunk KL!).
// Grid = (T), Block = 256 threads
__global__ static void mtp_local_window_topk_kernel(
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    int pos_start,
    const int32_t* __restrict__ d_pos_start,
    int topk,
    int T,
    int pos_offset = 0) {

    const int p0 = ((d_pos_start != nullptr) ? *d_pos_start : pos_start) + pos_offset;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = p0 + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }
    const int n_sink = (topk > 128) ? 64 : 0;
    const int base_recent = seq_len - (topk - n_sink);
    for (int i = tid; i < topk; i += blockDim.x) {
        out_row[i] = (i < n_sink) ? i : (base_recent + (i - n_sink));
    }
    if (tid == 0) topk_len[t] = topk;
}

// V8: Unpack compact bit-exact s2_col_s2 -> [E, KG, D_lat] s2_col into reusable 48 MiB prefill scratch!
// 1 CTA per expert (512 CTAs x 256 threads instead of 196,608 CTAs): reads base once & del4 once per 4 kg!
__global__ static void unpack_s2_col_s2_to_s2_col_kernel(
    S2ColS2View s2,
    uint8_t* __restrict__ dst_s2_col,
    int E, int D_lat, int KG) {

    const int e = blockIdx.x;
    if (e >= E) return;
    const uint8_t* del_e = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * D_lat;
    const int32_t* oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * D_lat) : nullptr;
    uint8_t* dst_e = dst_s2_col + static_cast<size_t>(e) * KG * D_lat;
    const int kg4_n = KG >> 2;

    for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
        const uint8_t base_val = __ldg(s2.base + static_cast<size_t>(e) * D_lat + d);
        if (base_val != 0xFFu) {
#pragma unroll 4
            for (int kg4 = 0; kg4 < kg4_n; ++kg4) {
                const uint8_t del4 = __ldg(del_e + static_cast<size_t>(kg4) * D_lat + d);
                const int kg0 = kg4 << 2;
                dst_e[static_cast<size_t>(kg0 + 0) * D_lat + d] = static_cast<uint8_t>(base_val + ((del4 >> 0) & 3u));
                dst_e[static_cast<size_t>(kg0 + 1) * D_lat + d] = static_cast<uint8_t>(base_val + ((del4 >> 2) & 3u));
                dst_e[static_cast<size_t>(kg0 + 2) * D_lat + d] = static_cast<uint8_t>(base_val + ((del4 >> 4) & 3u));
                dst_e[static_cast<size_t>(kg0 + 3) * D_lat + d] = static_cast<uint8_t>(base_val + ((del4 >> 6) & 3u));
            }
        } else {
            for (int kg = 0; kg < KG; ++kg) {
                dst_e[static_cast<size_t>(kg) * D_lat + d] =
                    decode_s2_col_s2_byte(base_val, 0u, kg & 3, del_e, s2.outliers, oidx_e, d, D_lat, kg, KG);
            }
        }
    }
}

// V8: Build causal seq_lens [T] on GPU for Grouped-Slot HMMA DSA Indexer (100% CUDA Graph safe!)
__global__ static void build_dsa_seq_lens_single_kernel(
    const int32_t* __restrict__ d_pos,
    int pos_host,
    int T,
    int32_t* __restrict__ d_seq_lens) {
    const int t = threadIdx.x;
    if (t < T) {
        const int p0 = (d_pos != nullptr) ? *d_pos : pos_host;
        d_seq_lens[t] = p0 + t + 1;
    }
}

// V8: Build causal seq_lens [B * T_per_seq] and per-row slot_ids [B * T_per_seq] for Batched DSA v8!
__global__ static void build_dsa_seq_lens_and_row_slots_batch_kernel(
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_valid_lens,
    int B,
    int T_per_seq,
    int32_t* __restrict__ d_seq_lens,
    int32_t* __restrict__ d_row_slots) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int M = B * T_per_seq;
    if (idx >= M) return;
    const int b = idx / T_per_seq;
    const int lt = idx - b * T_per_seq;
    d_row_slots[idx] = d_batch_slots[b];
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) {
        d_seq_lens[idx] = 0;
    } else {
        d_seq_lens[idx] = d_batch_pos[b] + lt + 1;
    }
}

// V7 Zero-KL Batched MTP Helper: Dense (<=topk) or Sink+Local-Window (>topk) index fill for run_dsa_batch!
// Grid = (B * T_seq), Block = 256 threads
__global__ static void mtp_local_window_topk_batch_kernel(
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_batch_pos,
    int topk,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) {
        if (tid == 0) topk_len[idx] = 0;
        return;
    }
    const int seq_len = d_batch_pos[b] + lt + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(idx) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[idx] = seq_len;
        return;
    }
    const int n_sink = (topk > 128) ? 64 : 0;
    const int base_recent = seq_len - (topk - n_sink);
    for (int i = tid; i < topk; i += blockDim.x) {
        out_row[i] = (i < n_sink) ? i : (base_recent + (i - n_sink));
    }
    if (tid == 0) topk_len[idx] = topk;
}

// Vectorized 128-bit Coalesced Symmetric INT4-g32 -> BF16 dequantizer for cuBLAS fallback (e.g. 17 <= M <= 31)
__global__ static void dequant_sym_int4_g32_to_bf16_kernel(
    const uint8_t* __restrict__ W_int4,  // [N, K/2] packed LOP3 sym INT4 (u4 = q + 8)
    const __half* __restrict__ S_g32,    // [N, K/32] FP16 symmetric scale
    __nv_bfloat16* __restrict__ W_bf16,  // [N, K]
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 2;
    const int lane4 = static_cast<int>(tid_global & 3);
    if (blk >= total_blocks) return;

    const float sc = __half2float(__ldg(S_g32 + blk));
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(W_int4) + blk * 4 + lane4);

    auto mk = [&](int shift) -> uint32_t {
        float q0 = static_cast<float>((word >> shift) & 0xFu) - 8.0f;
        float q1 = static_cast<float>((word >> (16 + shift)) & 0xFu) - 8.0f;
        __nv_bfloat162 b2 = __floats2bfloat162_rn(q0 * sc, q1 * sc);
        return *reinterpret_cast<const uint32_t*>(&b2);
    };
    uint4 out;
    out.x = mk(0); out.y = mk(4); out.z = mk(8); out.w = mk(12);
    reinterpret_cast<uint4*>(W_bf16)[blk * 4 + lane4] = out;
}

// ============================================================================
// V9 Spectral W1 State + Small Device Control Helpers
// ============================================================================
struct SpectralW1EngineState {
    std::vector<spark_v9::spectral_w1::SpectralW1Layer> layers;
    spark_v9::spectral_w1::SpectralW1Scratch scratch_main;
    spark_v9::spectral_w1::SpectralW1Scratch scratch_moe;

    void free_all() {
        for (auto& l : layers) l.free_device();
        layers.clear();
        scratch_main.free_device();
        scratch_moe.free_device();
    }
};

// Sets device-pointer tree/chain masks from d_morph_mode (0=Chain-4 [0->1->2->3->4], 1=Tree-5 [0->1->2->3, 0->4=b0])
// Also copies top1 -> verify_toks[1], (when Tree) top2 -> verify_toks[4], and sets CUDA 13 IF handle for Chain-only step 3!
__global__ static void v9_morph_set_masks_kernel(
    const uint32_t* __restrict__ d_mode,
    const int32_t*  __restrict__ d_top4_toks,
    int32_t*        __restrict__ d_verify_toks,
    uint32_t*       __restrict__ d_packed_parents,
    uint64_t*       __restrict__ d_packed_anc_masks,
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaGraphConditionalHandle h_if_chain,
#else
    uint64_t h_if_chain,
#endif
    bool set_cond) {
    if (threadIdx.x != 0) return;
    const uint32_t mode = *d_mode;
    d_verify_toks[1] = d_top4_toks[0];
    if (mode != 0u) {
        // Tree-5: 0=root -> 1=a0 -> 2=a1 -> 3=a2, and 0 -> 4=b0(top2)
        d_verify_toks[4] = d_top4_toks[1];
        *d_packed_parents   = 0x0000210Fu;
        *d_packed_anc_masks = 0x000000110F070301ULL;
    } else {
        // Chain-4: 0=root -> 1=a0 -> 2=a1 -> 3=a2 -> 4=a3 (a3 drafted in conditional IF branch!)
        *d_packed_parents   = 0x0003210Fu;
        *d_packed_anc_masks = 0x0000001F0F070301ULL;
    }
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (set_cond) {
        cudaGraphSetConditional(h_if_chain, (mode == 0u) ? 1u : 0u);
    }
#else
    (void)h_if_chain; (void)set_cond;
#endif
}

// Initializes CUDA 13 WHILE cumprod state from d0 DraftConfOut (runs right after MTP sync)!
__global__ static void v9_while_init_from_d0_kernel(
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaGraphConditionalHandle h_while,
#else
    uint64_t h_while,
#endif
    const chonk::kernels::DraftConfOut* __restrict__ d_conf,
    float*   __restrict__ d_p_cum,
    int32_t* __restrict__ d_step_idx,
    int32_t* __restrict__ d_actual_k,
    int32_t* __restrict__ d_verify_toks,
    int32_t max_k,
    float   p0_thresh) {
    if (threadIdx.x != 0) return;
    const float p0 = d_conf->prob;
    d_verify_toks[1] = d_conf->tok;
    *d_p_cum    = p0;
    *d_step_idx = 0;
    *d_actual_k = 0;
    const bool keep_going = (max_k > 1) && (p0 >= p0_thresh);
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaGraphSetConditional(h_while, keep_going ? 1u : 0u);
#else
    (void)h_while; (void)keep_going;
#endif
}

// Writes draft token into d_verify_toks[2 + step_idx] inside CUDA 13 WHILE loop!
__global__ static void v9_while_record_draft_kernel(
    const int32_t* __restrict__ d_tok_in,
    const int32_t* __restrict__ d_step_idx,
    int32_t*       __restrict__ d_verify_toks) {
    if (threadIdx.x != 0) return;
    const int s = *d_step_idx;
    if (s >= 0 && s < 29) {
        d_verify_toks[s + 2] = *d_tok_in;
    }
}

// ============================================================================
// NemoChonkEngine Lifecycle & Memory Helpers
// ============================================================================

NemoChonkEngine::~NemoChonkEngine() {
    free_all();
}

void* NemoChonkEngine::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    CHONK_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    allocated_bytes_ += bytes;
    return ptr;
}

static void free_linear(LinearWeight& lw) {
    if (lw.w_fp8) { cudaFree(lw.w_fp8); lw.w_fp8 = nullptr; }
    if (lw.w_mxfp4) { cudaFree(lw.w_mxfp4); lw.w_mxfp4 = nullptr; }
    if (lw.s_ue8m0) { cudaFree(lw.s_ue8m0); lw.s_ue8m0 = nullptr; }
    if (lw.w_int4) { cudaFree(lw.w_int4); lw.w_int4 = nullptr; }
    if (lw.sm_int4) { cudaFree(lw.sm_int4); lw.sm_int4 = nullptr; }
    if (lw.s_sym_int4) { cudaFree(lw.s_sym_int4); lw.s_sym_int4 = nullptr; }
    lw.is_sym_int4 = false;
    if (lw.w_w3) { cudaFree(lw.w_w3); lw.w_w3 = nullptr; }
    if (lw.qnl_mag) { cudaFree(lw.qnl_mag); lw.qnl_mag = nullptr; }
    if (lw.qnl_sgn) { cudaFree(lw.qnl_sgn); lw.qnl_sgn = nullptr; }
    if (lw.qnl_scale) { cudaFree(lw.qnl_scale); lw.qnl_scale = nullptr; }
    if (lw.w_bf16) { cudaFree(lw.w_bf16); lw.w_bf16 = nullptr; }
    if (lw.nvfp4.w_e2m1 != nullptr &&
        (lw.nvfp4.w_e2m1 == lw.wht16.w_e2m1 ||
         lw.nvfp4.s_ue4m3 == lw.wht16.s_ue4m3 ||
         lw.nvfp4.s_ue4m3 == lw.wht16.s_ue4m3_swiz ||
         (lw.nvfp4.d_global_scale != nullptr && lw.nvfp4.d_global_scale == lw.wht16.d_global_scale))) {
        lw.nvfp4 = Nvfp4PackedWeight{};
    }
    nvfp4_free_packed_weight(lw.nvfp4);
    free_wht16_nvfp4_weight(lw.wht16);
    free_dense_w2_col_fp8(lw.dense_w2_col_fp8);
}

static void free_wide_conn(WideResConnWeights& c) {
    if (c.read_logit) { cudaFree(c.read_logit); c.read_logit = nullptr; }
    if (c.write_logit) { cudaFree(c.write_logit); c.write_logit = nullptr; }
    if (c.retention_logit) { cudaFree(c.retention_logit); c.retention_logit = nullptr; }
}

static void free_dsa_w(DsaLayerWeights& w) {
    if (w.attention_norm) cudaFree(w.attention_norm);
    free_wide_conn(w.conn);
    free_linear(w.wqkv); free_linear(w.wo);
    if (w.idx_q_norm_w) cudaFree(w.idx_q_norm_w);
    if (w.idx_q_norm_b) cudaFree(w.idx_q_norm_b);
    free_linear(w.idx_wq_b);
    free_linear(w.idx_wk);
    if (w.idx_k_norm_w) cudaFree(w.idx_k_norm_w);
    if (w.idx_k_norm_b) cudaFree(w.idx_k_norm_b);
    free_linear(w.idx_weights_proj);
    w = DsaLayerWeights{};
}

static void free_moe_w(ShortcutMoeWeights& w) {
    if (w.shortcut_read_logit) cudaFree(w.shortcut_read_logit);
    if (w.shortcut_pre_norm) cudaFree(w.shortcut_pre_norm);
    if (w.ffn_norm) cudaFree(w.ffn_norm);
    free_wide_conn(w.ffn_conn);
    free_linear(w.gate);
    if (w.router_biases) cudaFree(w.router_biases);
    free_linear(w.down_proj);
    if (w.latent_norm) cudaFree(w.latent_norm);
    free_linear(w.up_proj);
    free_linear(w.shared_w1);
    free_linear(w.shared_w2);
    if (w.exp_w1_slab) cudaFree(w.exp_w1_slab);
    if (w.exp_s1_slab) cudaFree(w.exp_s1_slab);
    if (w.exp_w2_slab) cudaFree(w.exp_w2_slab);
    if (w.exp_s2_slab) cudaFree(w.exp_s2_slab);
    if (w.d_w1_ptrs) cudaFree(w.d_w1_ptrs);
    if (w.d_s1_ptrs) cudaFree(w.d_s1_ptrs);
    if (w.d_w2_ptrs) cudaFree(w.d_w2_ptrs);
    if (w.d_s2_ptrs) cudaFree(w.d_s2_ptrs);
    if (w.s1_s2_slab) cudaFree(w.s1_s2_slab);
    if (w.s2_s2_base_slab) cudaFree(w.s2_s2_base_slab);
    if (w.s2_s2_delta_slab) cudaFree(w.s2_s2_delta_slab);
    if (w.d_s1_s2_ptrs) cudaFree(w.d_s1_s2_ptrs);
    if (w.d_s2_s2_base_ptrs) cudaFree(w.d_s2_s2_base_ptrs);
    if (w.d_s2_s2_delta_ptrs) cudaFree(w.d_s2_s2_delta_ptrs);
    if (w.wht64_w1_mag_slab) cudaFree(w.wht64_w1_mag_slab);
    if (w.wht64_w1_sgn_slab) cudaFree(w.wht64_w1_sgn_slab);
    if (w.wht64_s1_slab) cudaFree(w.wht64_s1_slab);
    if (w.wht64_w2_mag_slab) cudaFree(w.wht64_w2_mag_slab);
    if (w.wht64_w2_sgn_slab) cudaFree(w.wht64_w2_sgn_slab);
    if (w.wht64_s2_slab) cudaFree(w.wht64_s2_slab);
    if (w.d_wht64_w1_mag_ptrs) cudaFree(w.d_wht64_w1_mag_ptrs);
    if (w.d_wht64_w1_sgn_ptrs) cudaFree(w.d_wht64_w1_sgn_ptrs);
    if (w.d_wht64_s1_ptrs) cudaFree(w.d_wht64_s1_ptrs);
    if (w.d_wht64_w2_mag_ptrs) cudaFree(w.d_wht64_w2_mag_ptrs);
    if (w.d_wht64_w2_sgn_ptrs) cudaFree(w.d_wht64_w2_sgn_ptrs);
    if (w.d_wht64_s2_ptrs) cudaFree(w.d_wht64_s2_ptrs);
    free_s2_col_s2_table(w.s2_col_s2);
    if (w.w1_alive_mask) { cudaFree(w.w1_alive_mask); w.w1_alive_mask = nullptr; }
    w = ShortcutMoeWeights{};
}

void NemoChonkEngine::destroy_graphs() {
    if (g_trunk_m1_) { cudaGraphExecDestroy(g_trunk_m1_); g_trunk_m1_ = nullptr; }
    if (g_trunk_m1_sample_) { cudaGraphExecDestroy(g_trunk_m1_sample_); g_trunk_m1_sample_ = nullptr; }
    if (g_trunk_m4_) { cudaGraphExecDestroy(g_trunk_m4_); g_trunk_m4_ = nullptr; }
    for (int i = 0; i <= kMaxVerifySlots; ++i) {
        if (g_mtp_step_[i]) { cudaGraphExecDestroy(g_mtp_step_[i]); g_mtp_step_[i] = nullptr; }
    }
    for (int d = 0; d < 4; ++d) {
        if (g_mtp_round0_[d]) { cudaGraphExecDestroy(g_mtp_round0_[d]); g_mtp_round0_[d] = nullptr; }
        g_mtp_round0_key_[d] = -1;
        if (g_mtp_round0_sample_[d]) { cudaGraphExecDestroy(g_mtp_round0_sample_[d]); g_mtp_round0_sample_[d] = nullptr; }
        g_mtp_round0_sample_key_[d] = -1;
        for (int i = 0; i <= kMaxVerifySlots; ++i) {
            if (g_mtp_round_[d][i]) { cudaGraphExecDestroy(g_mtp_round_[d][i]); g_mtp_round_[d][i] = nullptr; }
            g_mtp_round_key_[d][i] = -1;
            if (g_mtp_round_sample_[d][i]) { cudaGraphExecDestroy(g_mtp_round_sample_[d][i]); g_mtp_round_sample_[d][i] = nullptr; }
            g_mtp_round_sample_key_[d][i] = -1;
            if (g_mtp_c1_fused_[d][i]) { cudaGraphExecDestroy(g_mtp_c1_fused_[d][i]); g_mtp_c1_fused_[d][i] = nullptr; }
            g_mtp_c1_fused_key_[d][i] = -1;
            if (g_mtp_c1_fused_sample_[d][i]) { cudaGraphExecDestroy(g_mtp_c1_fused_sample_[d][i]); g_mtp_c1_fused_sample_[d][i] = nullptr; }
            g_mtp_c1_fused_sample_key_[d][i] = -1;
            if (g_mtp_c1_fused_sample_gpu_[d][i]) { cudaGraphExecDestroy(g_mtp_c1_fused_sample_gpu_[d][i]); g_mtp_c1_fused_sample_gpu_[d][i] = nullptr; }
            g_mtp_c1_fused_sample_gpu_key_[d][i] = -1;
        }
    }
    for (int b = 0; b <= kMaxMtpBatchSlots; ++b) {
        if (g_batch_mtp3_[b]) { cudaGraphExecDestroy(g_batch_mtp3_[b]); g_batch_mtp3_[b] = nullptr; }
        g_batch_mtp3_key_[b] = -1;
        if (g_batch_mtp3_sample_[b]) { cudaGraphExecDestroy(g_batch_mtp3_sample_[b]); g_batch_mtp3_sample_[b] = nullptr; }
        g_batch_mtp3_sample_key_[b] = -1;
    }
    for (int b = 0; b <= kMaxBatchSlots; ++b) {
        if (g_batch_m1_[b]) { cudaGraphExecDestroy(g_batch_m1_[b]); g_batch_m1_[b] = nullptr; }
        g_batch_m1_key_[b] = -1;
    }
    for (int m = 0; m <= kMaxVerifySlots; ++m) {
        if (g_trunk_verify_c1_[m]) { cudaGraphExecDestroy(g_trunk_verify_c1_[m]); g_trunk_verify_c1_[m] = nullptr; }
        g_trunk_verify_c1_key_[m] = -1;
        if (g_trunk_verify_c1_sample_[m]) { cudaGraphExecDestroy(g_trunk_verify_c1_sample_[m]); g_trunk_verify_c1_sample_[m] = nullptr; }
        g_trunk_verify_c1_sample_key_[m] = -1;
        if (g_dflash_draft_[m]) { cudaGraphExecDestroy(g_dflash_draft_[m]); g_dflash_draft_[m] = nullptr; }
        g_dflash_draft_key_[m] = -1;
        if (g_mtp_c1_sync_[m]) { cudaGraphExecDestroy(g_mtp_c1_sync_[m]); g_mtp_c1_sync_[m] = nullptr; }
        g_mtp_c1_sync_key_[m] = -1;
        if (g_mtp_c1_tree5_[m]) { cudaGraphExecDestroy(g_mtp_c1_tree5_[m]); g_mtp_c1_tree5_[m] = nullptr; }
        g_mtp_c1_tree5_key_[m] = -1;
        if (g_mtp_c1_tree6_[m]) { cudaGraphExecDestroy(g_mtp_c1_tree6_[m]); g_mtp_c1_tree6_[m] = nullptr; }
        g_mtp_c1_tree6_key_[m] = -1;
        if (g_mtp_c1_tree5_sample_gpu_[m]) { cudaGraphExecDestroy(g_mtp_c1_tree5_sample_gpu_[m]); g_mtp_c1_tree5_sample_gpu_[m] = nullptr; }
        g_mtp_c1_tree5_sample_gpu_key_[m] = -1;
        if (g_mtp_c1_morph_[m]) { cudaGraphExecDestroy(g_mtp_c1_morph_[m]); g_mtp_c1_morph_[m] = nullptr; }
        g_mtp_c1_morph_key_[m] = -1;
        if (g_mtp_c1_while_[m]) { cudaGraphExecDestroy(g_mtp_c1_while_[m]); g_mtp_c1_while_[m] = nullptr; }
        g_mtp_c1_while_key_[m] = -1;
    }
    if (g_mtp_c1_step1_) { cudaGraphExecDestroy(g_mtp_c1_step1_); g_mtp_c1_step1_ = nullptr; }
    g_mtp_c1_step1_key_ = -1;
    if (g_peagle3_p_draft_) { cudaGraphExecDestroy(g_peagle3_p_draft_); g_peagle3_p_draft_ = nullptr; }
    if (g_peagle3_p_graph_) { cudaGraphDestroy(g_peagle3_p_graph_); g_peagle3_p_graph_ = nullptr; }
    g_peagle3_p_key_ = -1;
}

void NemoChonkEngine::free_gdp_chunk_ws() {
    if (!gdp_chunk_ws_) return;
    auto* ws = static_cast<GdpChunkWorkspace*>(gdp_chunk_ws_);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(ws->Q_conv); f(ws->K_conv); f(ws->V_conv); f(ws->O_raw);
    f(ws->W_wy); f(ws->U_wy); f(ws->K_end); f(ws->Q_sc); f(ws->P_intra); f(ws->chunk_decay);
    delete ws;
    gdp_chunk_ws_ = nullptr;
}

void NemoChonkEngine::ensure_gdp_chunk_ws(int T) {
    int req = std::min(std::max(T, 64), kPrefillChunkSize);
    if (gdp_chunk_ws_ != nullptr) {
        auto* ws = static_cast<GdpChunkWorkspace*>(gdp_chunk_ws_);
        if (req <= ws->max_T) return;
        free_gdp_chunk_ws();
    }
    auto* ws = new GdpChunkWorkspace{};
    ws->max_T = req;
    const size_t max_chunks = static_cast<size_t>((req + 15) / 16);
    const size_t BT = static_cast<size_t>(req);
    auto alloc_t = [&](auto*& p, size_t n) { CHONK_CUDA_CHECK(cudaMalloc(&p, n * sizeof(*p))); };
    alloc_t(ws->Q_conv, BT * 3072);
    alloc_t(ws->K_conv, BT * 9216);
    alloc_t(ws->V_conv, BT * 4608);
    alloc_t(ws->O_raw,  BT * 1536);
    alloc_t(ws->W_wy,   max_chunks * 24 * 48 * 128);
    alloc_t(ws->U_wy,   max_chunks * 24 * 48 * 64);
    alloc_t(ws->K_end,  max_chunks * 24 * 48 * 128);
    alloc_t(ws->Q_sc,   max_chunks * 24 * 16 * 128);
    alloc_t(ws->P_intra,max_chunks * 24 * 16 * 48);
    alloc_t(ws->chunk_decay, max_chunks * 24);
    gdp_chunk_ws_ = ws;
}

void NemoChonkEngine::free_scratch() {
    destroy_graphs();
    // Clear any L2 persisting window referencing d_moe_w2_tmp_ before freeing scratch!
    if (d_moe_w2_tmp_ != nullptr) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio  = 0.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        if (stream_ != nullptr)     cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        if (gdp_stream_ != nullptr) cudaStreamSetAttribute(gdp_stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        cudaGetLastError();
    }
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_token_ids_); f(d_kv_pos_); f(d_mtp_pos_); f(d_mtp_sync_toks_); f(d_verify_toks_); f(d_target_toks_);
    f(d_fp8_x_h_); f(d_int4_gsum_); f(d_fp8_x_h_moe_); f(d_int4_gsum_moe_); f(d_moe_w2_tmp_); f(d_mtp_h_in_); f(d_mtp_h_alt_);
    f(d_streams_); f(d_normed_); f(d_sc_normed_); f(d_mix_out_);
    f(d_ffn_mid_); f(d_ffn_out_); f(d_routed_out_);
    f(d_gdp_qkvz_); f(d_gdp_ab_); f(d_gdp_y_);
    f(d_dsa_qkv_); f(d_dsa_q_); f(d_dsa_k_); f(d_dsa_v_); f(d_dsa_o_);
    f(d_idx_qin_); f(d_idx_q_); f(d_idx_k_raw_); f(d_idx_k_); f(d_idx_w_);
    f(d_idx_q_fp8_); f(d_idx_w_tilde_); f(d_idx_scores_); f(d_idx_topk_); f(d_idx_topk_len_);
    f(d_router_logits_); f(d_topk_ids_); f(d_topk_w_);
    f(d_lat_in_bf16_); f(d_lat_in_f32_); f(d_lat_in_h_); f(d_moe_h_mid_); f(d_moe_h_mid_h_);
    f(d_lat_out_f32_); f(d_lat_out_bf16_); f(d_lat_normed_);
    f(d_moe_num_unique_); f(d_moe_unique_exp_); f(d_moe_unique_mask_); f(d_moe_unique_slot_); f(d_moe_unique_rw_);
    f(d_moe_u_cnt_); f(d_moe_u_toks_); f(d_moe_u_slots_); f(d_moe_u_rws_);
    f(d_batch_slots_); f(d_batch_kv_pos_); f(d_batch_mtp_pos_); f(d_batch_sync_len_);
    f(d_batch_sync_toks_); f(d_batch_verify_toks_); f(d_batch_target_toks_);
    f(d_batch_bias_tok_); f(d_batch_bias_val_); f(d_img_positions_); f(d_batch_sync_h_in_);
    f(d_moe_pf_offsets_); f(d_moe_pf_toks_); f(d_moe_pf_slots_); f(d_moe_pf_weights_);
    f(d_moe_a_fp8_); f(d_moe_sa_); f(d_moe_h_fp8_); f(d_moe_sh_);
    if (d_moe_pf_tiles_v8_) { cudaFree(d_moe_pf_tiles_v8_); d_moe_pf_tiles_v8_ = nullptr; }
    f(d_moe_pf_num_tiles_v8_); f(d_moe_pf_k128_mask_);
    f(d_moe_a_fp4_lo_); f(d_moe_sa_lo_);
    f(d_qmma_x_e4m3_); f(d_qmma_x_sf_T_); f(d_qmma_w_sf_T_);
    f(d_x_wht_bf16_); f(d_ffn_out_f32_);
    f(d_dsa_seq_lens_); f(d_dsa_row_slots_);
    if (d_leviathan_res_) { cudaFree(d_leviathan_res_); d_leviathan_res_ = nullptr; }
    f(d_lev_draft_toks_);
    f(d_draft_gsum_); f(d_draft_tmp_v1_); f(d_draft_tmp_i1_); f(d_draft_tmp_v2_); f(d_draft_tmp_i2_);
    f(d_draft_cands_); f(d_sample_vals_);
    if (d_draft_sample_params_) { cudaFree(d_draft_sample_params_); d_draft_sample_params_ = nullptr; }
    if (d_draft_conf_) { cudaFree(d_draft_conf_); d_draft_conf_ = nullptr; }
    if (h_draft_conf_pinned_) { cudaFreeHost(h_draft_conf_pinned_); h_draft_conf_pinned_ = nullptr; }
    f(d_draft_rescore_vals_); f(d_draft_saved_ids_); f(d_draft_saved_probs_);
    f(d_moe_gate_done_cnt_);
    f(d_morph_mode_); f(d_morph_packed_parents_); f(d_morph_packed_anc_masks_); f(d_morph_top4_toks_);
    f(d_while_p_cum_); f(d_while_step_idx_); f(d_while_actual_k_);
    f(d_tree_n_steps_out_); f(d_tree_path_out_); f(d_draft_saved_probs_b0_);
    f(d_peagle3_ctx_len_); f(d_peagle3_min_prob_); f(d_peagle3_run_p2_); f(d_peagle3_h_out_);
    f(d_batch_sync_taps_in_); f(d_mtp_3tap_cat_); f(d_mtp_3tap_out_);
    f(d_mtp_emb_); f(d_mtp_fused_); f(d_mtp_res_);
    f(d_logits_); f(d_h_seg_norms_); f(d_cs_best_);
}

void NemoChonkEngine::free_all() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (gdp_stream_) cudaStreamSynchronize(gdp_stream_);
    free_dflash2();
    if (spectral_w1_state_) {
        auto* sw = static_cast<SpectralW1EngineState*>(spectral_w1_state_);
        sw->free_all();
        delete sw;
        spectral_w1_state_ = nullptr;
    }
    if (peagle3_engine_) {
        auto* pe = static_cast<chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_);
        pe->destroy();
        delete pe;
        peagle3_engine_ = nullptr;
    }
    free_scratch();
    free_gdp_chunk_ws();
    if (fp8_prefill_ctx_) {
        delete static_cast<CublasLtFp8Context*>(fp8_prefill_ctx_);
        fp8_prefill_ctx_ = nullptr;
    }
    if (nvfp4_prefill_ctx_) {
        delete static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_);
        nvfp4_prefill_ctx_ = nullptr;
    }
    if (d_final_hidden_) { cudaFree(d_final_hidden_); d_final_hidden_ = nullptr; }
    if (d_eagle3_taps_) { cudaFree(d_eagle3_taps_); d_eagle3_taps_ = nullptr; }
    if (d_mtp_h_out_) { cudaFree(d_mtp_h_out_); d_mtp_h_out_ = nullptr; }
    hidden_cap_tokens_ = 0;
    eagle3_capture_taps_ = false;
    if (d_prefill_w_bf16_) { cudaFree(d_prefill_w_bf16_); d_prefill_w_bf16_ = nullptr; }
    if (d_prefill_s2_col_tmp_) { cudaFree(d_prefill_s2_col_tmp_); d_prefill_s2_col_tmp_ = nullptr; }
    if (d_tok_embeddings_) { cudaFree(d_tok_embeddings_); d_tok_embeddings_ = nullptr; }
    if (d_readout_logit_) { cudaFree(d_readout_logit_); d_readout_logit_ = nullptr; }
    if (d_final_norm_) { cudaFree(d_final_norm_); d_final_norm_ = nullptr; }
    free_linear(w_lm_head_);
    if (d_lm_head_seg_norms_) { cudaFree(d_lm_head_seg_norms_); d_lm_head_seg_norms_ = nullptr; }
    if (d_draft_mxfp4_w_) { cudaFree(d_draft_mxfp4_w_); d_draft_mxfp4_w_ = nullptr; }
    if (d_draft_mxfp4_s_) { cudaFree(d_draft_mxfp4_s_); d_draft_mxfp4_s_ = nullptr; }
    if (d_draft_w2_w_) { cudaFree(d_draft_w2_w_); d_draft_w2_w_ = nullptr; }
    if (d_draft_w2_sm_) { cudaFree(d_draft_w2_sm_); d_draft_w2_sm_ = nullptr; }
    if (d_draft_int4_w_) { cudaFree(d_draft_int4_w_); d_draft_int4_w_ = nullptr; }
    if (d_draft_int4_sm_) { cudaFree(d_draft_int4_sm_); d_draft_int4_sm_ = nullptr; }
    if (d_draft_row_to_vocab_) { cudaFree(d_draft_row_to_vocab_); d_draft_row_to_vocab_ = nullptr; }
    draft_vocab_size_ = 0;
    draft_shortlist_band0_size_ = 0;
    draft_shortlist_mtp_size_ = 0;

    for (auto& g : gdp_w_) {
        if (g.attention_norm) cudaFree(g.attention_norm);
        free_wide_conn(g.conn);
        free_linear(g.wqkv_gate); free_linear(g.w_decay_beta); free_linear(g.wo);
        if (g.q_conv1d) cudaFree(g.q_conv1d);
        if (g.k_conv1d) cudaFree(g.k_conv1d);
        if (g.v_conv1d) cudaFree(g.v_conv1d);
        if (g.A_log) cudaFree(g.A_log);
        if (g.dt_bias) cudaFree(g.dt_bias);
        if (g.o_norm) cudaFree(g.o_norm);
    }
    gdp_w_.clear();

    for (auto& d : dsa_w_) free_dsa_w(d);
    dsa_w_.clear();

    for (auto& df : dense_w_) {
        if (df.ffn_norm) cudaFree(df.ffn_norm);
        free_wide_conn(df.conn);
        free_linear(df.w1); free_linear(df.w2);
    }
    dense_w_.clear();

    for (auto& m : moe_w_) free_moe_w(m);
    moe_w_.clear();

    if (mtp_w_.loaded) {
        free_linear(mtp_w_.fc_3tap);
        if (mtp_w_.norm_e) cudaFree(mtp_w_.norm_e);
        if (mtp_w_.norm_h) cudaFree(mtp_w_.norm_h);
        free_linear(mtp_w_.mtp_linear);
        if (mtp_w_.mtp_norm) cudaFree(mtp_w_.mtp_norm);
        free_dsa_w(mtp_w_.dsa);
        free_moe_w(mtp_w_.moe);
        mtp_w_ = MtpWeights{};
    }

    for (int s = 0; s < kMaxBatchSlots; ++s) {
        for (auto& gs : gdp_slots_[s]) {
            if (gs.S) cudaFree(gs.S);
            if (gs.conv_q) cudaFree(gs.conv_q);
            if (gs.conv_k) cudaFree(gs.conv_k);
            if (gs.conv_v) cudaFree(gs.conv_v);
            if (gs.S_ckpt) cudaFree(gs.S_ckpt);
            if (gs.conv_q_ckpt) cudaFree(gs.conv_q_ckpt);
            if (gs.conv_k_ckpt) cudaFree(gs.conv_k_ckpt);
            if (gs.conv_v_ckpt) cudaFree(gs.conv_v_ckpt);
            if (gs.S_shadow) cudaFree(gs.S_shadow);
            if (gs.conv_q_shadow) cudaFree(gs.conv_q_shadow);
            if (gs.conv_k_shadow) cudaFree(gs.conv_k_shadow);
            if (gs.conv_v_shadow) cudaFree(gs.conv_v_shadow);
            if (gs.delta_cache_base) cudaFree(gs.delta_cache_base);
        }
        gdp_slots_[s].clear();
        slot_pages_[s].clear();
        slot_seq_len_[s] = 0;
        slot_mtp_pos_[s] = 0;
        slot_in_use_[s] = (s == 0);
    }
    for (auto& bp : gdp_batch_ptrs_) {
        if (bp.d_S) cudaFree(bp.d_S);
        if (bp.d_cq) cudaFree(bp.d_cq);
        if (bp.d_ck) cudaFree(bp.d_ck);
        if (bp.d_cv) cudaFree(bp.d_cv);
        if (bp.d_S_ckpt) cudaFree(bp.d_S_ckpt);
        if (bp.d_cq_ckpt) cudaFree(bp.d_cq_ckpt);
        if (bp.d_ck_ckpt) cudaFree(bp.d_ck_ckpt);
        if (bp.d_cv_ckpt) cudaFree(bp.d_cv_ckpt);
        if (bp.d_S_shadow) cudaFree(bp.d_S_shadow);
        if (bp.d_cq_shadow) cudaFree(bp.d_cq_shadow);
        if (bp.d_ck_shadow) cudaFree(bp.d_ck_shadow);
        if (bp.d_cv_shadow) cudaFree(bp.d_cv_shadow);
        if (bp.d_S_fp8) cudaFree(bp.d_S_fp8);
        if (bp.d_S_sc) cudaFree(bp.d_S_sc);
        if (bp.d_S_fp8_shadow) cudaFree(bp.d_S_fp8_shadow);
        if (bp.d_S_sc_shadow) cudaFree(bp.d_S_sc_shadow);
        if (bp.d_slot_caches) cudaFree(bp.d_slot_caches);
    }
    gdp_batch_ptrs_.clear();
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        if (gdp_fp8_live_[s].s_fp8) { cudaFree(gdp_fp8_live_[s].s_fp8); gdp_fp8_live_[s].s_fp8 = nullptr; }
        if (gdp_fp8_live_[s].s_scale) { cudaFree(gdp_fp8_live_[s].s_scale); gdp_fp8_live_[s].s_scale = nullptr; }
        gdp_fp8_live_[s] = GdpStateFp8Slab{};
    }
    for (int s = 0; s < kMaxMtpBatchSlots; ++s) {
        if (gdp_fp8_shadow_[s].s_fp8) { cudaFree(gdp_fp8_shadow_[s].s_fp8); gdp_fp8_shadow_[s].s_fp8 = nullptr; }
        if (gdp_fp8_shadow_[s].s_scale) { cudaFree(gdp_fp8_shadow_[s].s_scale); gdp_fp8_shadow_[s].s_scale = nullptr; }
        gdp_fp8_shadow_[s] = GdpStateFp8Slab{};
    }
    if (d_gdp_S_prefill_tmp_) { cudaFree(d_gdp_S_prefill_tmp_); d_gdp_S_prefill_tmp_ = nullptr; }
    auto f_cgb = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f_cgb(d_cgb_S_dst_); f_cgb(d_cgb_S_src_);
    f_cgb(d_cgb_S8_dst_); f_cgb(d_cgb_Sc_dst_); f_cgb(d_cgb_S8_src_); f_cgb(d_cgb_Sc_src_);
    f_cgb(d_cgb_cq_dst_); f_cgb(d_cgb_ck_dst_); f_cgb(d_cgb_cv_dst_);
    f_cgb(d_cgb_cq_src_); f_cgb(d_cgb_ck_src_); f_cgb(d_cgb_cv_src_);
    f_cgb(d_cgb_caches_); f_cgb(d_cgb_n_steps_); f_cgb(d_cgb_paths_); f_cgb(d_cgb_copy_shadow_);
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        auto& rb = gdp_rb_ptrs_[s];
        if (rb.d_dst_S) cudaFree(rb.d_dst_S);
        if (rb.d_src_S) cudaFree(rb.d_src_S);
        if (rb.d_dst_cq) cudaFree(rb.d_dst_cq);
        if (rb.d_src_cq) cudaFree(rb.d_src_cq);
        if (rb.d_dst_ck) cudaFree(rb.d_dst_ck);
        if (rb.d_src_ck) cudaFree(rb.d_src_ck);
        if (rb.d_dst_cv) cudaFree(rb.d_dst_cv);
        if (rb.d_src_cv) cudaFree(rb.d_src_cv);
        if (rb.d_S_in) cudaFree(rb.d_S_in);
        if (rb.d_cq_in) cudaFree(rb.d_cq_in);
        if (rb.d_ck_in) cudaFree(rb.d_ck_in);
        if (rb.d_cv_in) cudaFree(rb.d_cv_in);
        if (rb.d_layer_caches) cudaFree(rb.d_layer_caches);
        rb = GdpSlotRollbackPtrs{};
    }
    if (d_page_tables_) { cudaFree(d_page_tables_); d_page_tables_ = nullptr; }
    if (d_slot_verify_hidden_) { cudaFree(d_slot_verify_hidden_); d_slot_verify_hidden_ = nullptr; }
    if (d_slot_verify_taps_) { cudaFree(d_slot_verify_taps_); d_slot_verify_taps_ = nullptr; }
    free_kv_pages_.clear();
    kv_page_refcnt_.clear();
    total_kv_pages_ = 0;
    used_kv_pages_ = 0;
    max_pages_per_seq_ = 0;
    max_allocated_page_id_ = -1;

    auto free_dsa_st = [](DsaLayerState& s) {
        if (s.using_vmm || s.kv_slab.is_allocated() || s.idx_k_slab.is_allocated() || s.idx_s_slab.is_allocated()) {
            if (s.kv_fp8 == s.kv_slab.data()) s.kv_fp8 = nullptr;
            if (s.idx_k_fp8 == s.idx_k_slab.data()) s.idx_k_fp8 = nullptr;
            if (s.idx_k_scale == s.idx_s_slab.data()) s.idx_k_scale = nullptr;
            s.kv_slab.release();
            s.idx_k_slab.release();
            s.idx_s_slab.release();
            s.using_vmm = false;
        }
        if (s.kv_fp8) { cudaFree(s.kv_fp8); s.kv_fp8 = nullptr; }
        if (s.idx_k_fp8) { cudaFree(s.idx_k_fp8); s.idx_k_fp8 = nullptr; }
        if (s.idx_k_scale) { cudaFree(s.idx_k_scale); s.idx_k_scale = nullptr; }
        if (s.k_bf16) { cudaFree(s.k_bf16); s.k_bf16 = nullptr; }
        if (s.v_bf16) { cudaFree(s.v_bf16); s.v_bf16 = nullptr; }
    };
    for (auto& ds : dsa_state_) free_dsa_st(ds);
    dsa_state_.clear();
    free_dsa_st(mtp_dsa_state_);

    for (int s = 0; s < kMaxPrefixSlots; ++s) {
        for (auto* p : prefix_snap_[s].S) if (p) cudaFree(p);
        if (prefix_snap_[s].S_fp8.s_fp8) cudaFree(prefix_snap_[s].S_fp8.s_fp8);
        if (prefix_snap_[s].S_fp8.s_scale) cudaFree(prefix_snap_[s].S_fp8.s_scale);
        for (auto* p : prefix_snap_[s].conv_q) if (p) cudaFree(p);
        for (auto* p : prefix_snap_[s].conv_k) if (p) cudaFree(p);
        for (auto* p : prefix_snap_[s].conv_v) if (p) cudaFree(p);
        if (prefix_snap_[s].d_S_ptrs) cudaFree(prefix_snap_[s].d_S_ptrs);
        if (prefix_snap_[s].d_cq_ptrs) cudaFree(prefix_snap_[s].d_cq_ptrs);
        if (prefix_snap_[s].d_ck_ptrs) cudaFree(prefix_snap_[s].d_ck_ptrs);
        if (prefix_snap_[s].d_cv_ptrs) cudaFree(prefix_snap_[s].d_cv_ptrs);
        if (prefix_snap_[s].last_hidden) { cudaFree(prefix_snap_[s].last_hidden); prefix_snap_[s].last_hidden = nullptr; }
        if (prefix_snap_[s].last_taps) { cudaFree(prefix_snap_[s].last_taps); prefix_snap_[s].last_taps = nullptr; }
        prefix_snap_[s] = PrefixSnapshot{};
    }
    prefix_lru_tick_ = 0;
    last_restored_slot_ = 0;

    if (cublas_handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    if (ev_gdp_ready_) { cudaEventDestroy(ev_gdp_ready_); ev_gdp_ready_ = nullptr; }
    if (ev_gdp_done_)  { cudaEventDestroy(ev_gdp_done_);  ev_gdp_done_ = nullptr; }
    if (ev_moe_fork_)  { cudaEventDestroy(ev_moe_fork_);  ev_moe_fork_ = nullptr; }
    if (ev_moe_join_)  { cudaEventDestroy(ev_moe_join_);  ev_moe_join_ = nullptr; }
    if (gdp_stream_)   { cudaStreamDestroy(gdp_stream_);  gdp_stream_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    allocated_bytes_ = 0;
}

// ============================================================================
// Streaming Weight Loaders (with POSIX_FADV_DONTNEED Page-Cache Eviction!)
// ============================================================================

__nv_bfloat16* NemoChonkEngine::load_bf16(
    const SafetensorsLoader& st, const std::string& name, const SafetensorsLoader* overlay) {
    const SafetensorsLoader& src = (overlay != nullptr && overlay->has(name)) ? *overlay : st;
    const TensorView& tv = src.require(name);
    if (tv.dtype != DType::BF16) {
        throw std::runtime_error("Expected BF16 for " + name + ", got " + dtype_name(tv.dtype));
    }
    auto* d_ptr = static_cast<__nv_bfloat16*>(gpu_alloc(tv.nbytes));
    CHONK_CUDA_CHECK(cudaMemcpy(d_ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice));
    return d_ptr;
}

float* NemoChonkEngine::load_f32(
    const SafetensorsLoader& st, const std::string& name, const SafetensorsLoader* overlay) {
    const SafetensorsLoader& src = (overlay != nullptr && overlay->has(name)) ? *overlay : st;
    const TensorView& tv = src.require(name);
    if (tv.dtype != DType::FP32) {
        throw std::runtime_error("Expected F32 for " + name + ", got " + dtype_name(tv.dtype));
    }
    auto* d_ptr = static_cast<float*>(gpu_alloc(tv.nbytes));
    CHONK_CUDA_CHECK(cudaMemcpy(d_ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice));
    return d_ptr;
}

LinearWeight NemoChonkEngine::load_linear(
    const SafetensorsLoader& st, const std::string& weight_name, WeightDType target_dtype,
    const SafetensorsLoader* overlay, bool allow_sym_int4, bool pack_sparse_w2_col,
    __nv_bfloat16* fold_onorm_w) {

    const SafetensorsLoader& src = (overlay != nullptr && overlay->has(weight_name)) ? *overlay : st;
    const TensorView& wtv = src.require(weight_name);
    if (wtv.ndim() != 2) {
        throw std::runtime_error("Expected 2D weight for " + weight_name);
    }
    LinearWeight lw;
    lw.out_dim = static_cast<int>(wtv.dim(0));
    lw.in_dim = static_cast<int>(wtv.dim(1));

    std::string qscale_name = weight_name;
    const std::string suffix = ".weight";
    if (qscale_name.size() > suffix.size() &&
        qscale_name.compare(qscale_name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        qscale_name.replace(qscale_name.size() - suffix.size(), suffix.size(), ".qscale_weight");
    }
    const TensorView* qtv = src.find(qscale_name);

    const bool do_sparse_w2_col = pack_sparse_w2_col && (lw.out_dim % 32 == 0) && (lw.in_dim % 32 == 0);
    auto pack_sparse_from_bf16 = [&](const __nv_bfloat16* d_w_bf16) {
        if (!do_sparse_w2_col) return;
        CHONK_CUDA_CHECK(pack_dense_w2_col_fp8(d_w_bf16, lw.out_dim, lw.in_dim, lw.dense_w2_col_fp8, stream_));
        allocated_bytes_ += static_cast<size_t>(lw.in_dim) * lw.out_dim +
                            static_cast<size_t>(lw.in_dim) * (lw.out_dim / 32);
    };

    if (target_dtype == WeightDType::WHT16_NVFP4 && (lw.in_dim % 16 == 0)) {
        // V8 Online 19-step MSE WHT-16 NVFP4 + Frobenius norm comp + 128x4 swizzle (0 duplicate prefill VRAM!)
        lw.dtype = WeightDType::WHT16_NVFP4;
        const bool pad_pf = opts_.use_nvfp4_prefill && lw.out_dim >= 256 && (lw.out_dim & 15) == 0 &&
                            (lw.in_dim & 63) == 0 && lw.out_dim <= kNvfp4MaxN && lw.in_dim <= kNvfp4MaxK;
        if (!alloc_wht16_nvfp4_weight(lw.out_dim, lw.in_dim, lw.wht16, pad_pf)) {
            throw std::runtime_error("alloc_wht16_nvfp4_weight failed for " + weight_name);
        }
        const size_t w_rows = pad_pf ? wht16_nvfp4_pad128(lw.out_dim) : static_cast<size_t>(lw.out_dim);
        allocated_bytes_ += wht16_nvfp4_align256(w_rows * (static_cast<size_t>(lw.in_dim) >> 1)) +
                            wht16_nvfp4_align256(static_cast<size_t>(lw.out_dim) * (static_cast<size_t>(lw.in_dim) >> 4)) +
                            (pad_pf ? wht16_nvfp4_align256(wht16_nvfp4_pad128(lw.out_dim) * wht16_nvfp4_pad4(lw.in_dim >> 4)) : 0ULL) +
                            256ULL;
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        if (fold_onorm_w != nullptr) {
            CHONK_CUDA_CHECK(launch_fold_onorm_into_bf16_wo(
                tmp_w, fold_onorm_w, lw.out_dim, lw.in_dim, 1.0f, 1e-6f, stream_));
        }
        pack_sparse_from_bf16(tmp_w);
        CHONK_CUDA_CHECK(quantize_bf16_to_wht16_nvfp4(tmp_w, lw.out_dim, lw.in_dim, lw.wht16, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
        return lw;
    }

    if (target_dtype == WeightDType::INT4 && (lw.in_dim % 32 == 0)) {
        lw.dtype = WeightDType::INT4;
        lw.w_int4 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 2)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        size_t total_blocks = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);

        if (allow_sym_int4 && opts_.sym_int4) {
            // V7 Symmetric INT4-g32 (4.50 bpw, zero min/gsum32) for trunk GDP/DSA/Shared/Dense!
            // Pre-pack NVFP4 from exact tmp_w BF16 BEFORE quantizing so nvfp4_prefill stays 100% intact!
            if (opts_.use_nvfp4_prefill && lw.out_dim >= 256 && (lw.out_dim & 15) == 0 && (lw.in_dim & 63) == 0 &&
                lw.out_dim <= kNvfp4MaxN && lw.in_dim <= kNvfp4MaxK) {
                if (!nvfp4_prefill_ctx_) {
                    auto* ctx = new CublasLtNvfp4Context();
                    if (ctx->init()) nvfp4_prefill_ctx_ = ctx;
                    else delete ctx;
                }
                if (nvfp4_prefill_ctx_) {
                    static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_)->pack_weight_bf16(
                        tmp_w, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                }
            }
            lw.is_sym_int4 = true;
            lw.s_sym_int4 = static_cast<__half*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32) * sizeof(__half)));
            quantize_bf16_to_sym_int4_g32_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_w, lw.w_int4, lw.s_sym_int4, lw.out_dim, lw.in_dim);
        } else {
            // World-Record E32 Mode: MSE-clipped Asymmetric INT4-g32 (0.625 B/elem, ~2x lower MSE than MXFP4!)
            lw.sm_int4 = static_cast<__half2*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32) * sizeof(__half2)));
            quantize_bf16_to_int4_g32_mse_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_w, lw.w_int4, lw.sm_int4, lw.out_dim, lw.in_dim);
        }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::Q3NL && (lw.in_dim % 64 == 0)) {
        // V4 Track D: Bent-WHT-64 Lloyd-Max Q3_NL-g64 (3.25 bpw, FP16 TC MMA @ 273 GB/s!)
        lw.dtype = WeightDType::Q3NL;
        lw.qnl_mag   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 4)));
        lw.qnl_sgn   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 8)));
        lw.qnl_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 64) * sizeof(__half)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_wht64_q3nl(tmp_w, lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, lw.out_dim, lw.in_dim, stream_);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::Q2NL && (lw.in_dim % 64 == 0)) {
        // V4 Track D: Bent-WHT-64 Lloyd-Max Q2_NL-g64 (2.25 bpw, FP16 TC MMA!)
        lw.dtype = WeightDType::Q2NL;
        lw.qnl_mag   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 4)));
        lw.qnl_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 64) * sizeof(__half)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_wht64_q2nl(tmp_w, lw.qnl_mag, lw.qnl_scale, lw.out_dim, lw.in_dim, stream_);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::W3 && (lw.in_dim % 32 == 0)) {
        // Ultra Mode: MSE-clipped Asymmetric W3-g32 (0.500 B/elem, 1 uint4 / 32 weights!)
        lw.dtype = WeightDType::W3;
        lw.w_w3  = static_cast<uint4*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32) * sizeof(uint4)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        size_t total_blocks = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);
        quantize_bf16_to_w3_g32_mse_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_w3, lw.out_dim, lw.in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::MXFP4 && (lw.in_dim % 32 == 0)) {
        // Turbo Mode: online block-32 MXFP4 (E2M1 + UE8M0) quantization -> 4x bandwidth vs BF16!
        lw.dtype = WeightDType::MXFP4;
        lw.w_mxfp4 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 2)));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));

        size_t total_blocks = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);
        quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_mxfp4, lw.s_ue8m0, lw.out_dim, lw.in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (qtv != nullptr) {
        // Exact SPEC.md §4.1 load-time BF16 + F32 qscale_weight -> MXFP8 (F8_E4M3 + UE8M0)
        lw.dtype = WeightDType::FP8;
        size_t fp8_bytes = static_cast<size_t>(lw.out_dim) * lw.in_dim;
        size_t sc_bytes = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);
        lw.w_fp8 = static_cast<uint8_t*>(gpu_alloc(fp8_bytes));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(sc_bytes));

        __nv_bfloat16* tmp_w = nullptr;
        float* tmp_s = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_s, qtv->nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_s, qtv->data, qtv->nbytes, cudaMemcpyHostToDevice));

        size_t total_blocks = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);
        int grid = static_cast<int>((total_blocks + 7) / 8);
        quantize_bf16_with_qscale_to_mxfp8_kernel<<<grid, 256, 0, stream_>>>(
            tmp_w, tmp_s, lw.w_fp8, lw.s_ue8m0, lw.out_dim, lw.in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

        cudaFree(tmp_w);
        cudaFree(tmp_s);
    } else if (target_dtype == WeightDType::FP8 && (lw.in_dim % 32 == 0)) {
        // Speed Mode: online block-32 MXFP8 quantization of BF16 weight
        lw.dtype = WeightDType::FP8;
        lw.w_fp8 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * lw.in_dim));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
        CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));

        size_t total_blocks = static_cast<size_t>(lw.out_dim) * (lw.in_dim / 32);
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_fp8, lw.s_ue8m0, lw.out_dim, lw.in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else {
        lw.dtype = WeightDType::BF16;
        lw.w_bf16 = load_bf16(src, weight_name);
    }
    if (do_sparse_w2_col && lw.dense_w2_col_fp8.w_col_e4m3 == nullptr) {
        if (lw.dtype == WeightDType::FP8 && lw.w_fp8 != nullptr && lw.s_ue8m0 != nullptr) {
            CHONK_CUDA_CHECK(pack_dense_w2_col_fp8_from_mxfp8(
                lw.w_fp8, lw.s_ue8m0, lw.out_dim, lw.in_dim, lw.dense_w2_col_fp8, stream_));
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            __nv_bfloat16* tmp_w = nullptr;
            CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, wtv.nbytes));
            CHONK_CUDA_CHECK(cudaMemcpy(tmp_w, wtv.data, wtv.nbytes, cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(pack_dense_w2_col_fp8(tmp_w, lw.out_dim, lw.in_dim, lw.dense_w2_col_fp8, stream_));
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaFree(tmp_w);
        }
        allocated_bytes_ += static_cast<size_t>(lw.in_dim) * lw.out_dim +
                            static_cast<size_t>(lw.in_dim) * (lw.out_dim / 32);
    }
    return lw;
}

LinearWeight NemoChonkEngine::load_fused_linear(
    const SafetensorsLoader& st, const std::vector<std::string>& weight_names, WeightDType target_dtype,
    const SafetensorsLoader* overlay, bool allow_sym_int4) {

    int total_out = 0;
    int in_dim = -1;
    bool all_have_qscale = true;
    std::vector<const TensorView*> wtvs, qtvs;
    for (const auto& wn : weight_names) {
        const SafetensorsLoader& src = (overlay != nullptr && overlay->has(wn)) ? *overlay : st;
        const TensorView& wtv = src.require(wn);
        if (wtv.ndim() != 2) throw std::runtime_error("Expected 2D weight for " + wn);
        if (in_dim < 0) in_dim = static_cast<int>(wtv.dim(1));
        else if (in_dim != static_cast<int>(wtv.dim(1))) throw std::runtime_error("Mismatched in_dim in fused linear");
        total_out += static_cast<int>(wtv.dim(0));
        wtvs.push_back(&wtv);

        std::string qn = wn;
        const std::string suf = ".weight";
        if (qn.size() > suf.size() && qn.compare(qn.size() - suf.size(), suf.size(), suf) == 0) {
            qn.replace(qn.size() - suf.size(), suf.size(), ".qscale_weight");
        }
        const TensorView* qtv = src.find(qn);
        if (qtv == nullptr) all_have_qscale = false;
        qtvs.push_back(qtv);
    }

    LinearWeight lw;
    lw.out_dim = total_out;
    lw.in_dim = in_dim;

    size_t total_bf16_bytes = static_cast<size_t>(total_out) * in_dim * sizeof(__nv_bfloat16);
    if (target_dtype == WeightDType::WHT16_NVFP4 && (in_dim % 16 == 0)) {
        lw.dtype = WeightDType::WHT16_NVFP4;
        const bool pad_pf = opts_.use_nvfp4_prefill && lw.out_dim >= 256 && (lw.out_dim & 15) == 0 &&
                            (lw.in_dim & 63) == 0 && lw.out_dim <= kNvfp4MaxN && lw.in_dim <= kNvfp4MaxK;
        if (!alloc_wht16_nvfp4_weight(lw.out_dim, lw.in_dim, lw.wht16, pad_pf)) {
            throw std::runtime_error("alloc_wht16_nvfp4_weight failed for fused linear");
        }
        const size_t w_rows = pad_pf ? wht16_nvfp4_pad128(lw.out_dim) : static_cast<size_t>(lw.out_dim);
        allocated_bytes_ += wht16_nvfp4_align256(w_rows * (static_cast<size_t>(lw.in_dim) >> 1)) +
                            wht16_nvfp4_align256(static_cast<size_t>(lw.out_dim) * (static_cast<size_t>(lw.in_dim) >> 4)) +
                            (pad_pf ? wht16_nvfp4_align256(wht16_nvfp4_pad128(lw.out_dim) * wht16_nvfp4_pad4(lw.in_dim >> 4)) : 0ULL) +
                            256ULL;
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        CHONK_CUDA_CHECK(quantize_bf16_to_wht16_nvfp4(tmp_w, lw.out_dim, lw.in_dim, lw.wht16, stream_));
        cudaFree(tmp_w);
        return lw;
    }
    if (target_dtype == WeightDType::INT4 && (in_dim % 32 == 0)) {
        lw.dtype = WeightDType::INT4;
        lw.w_int4 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 2)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        size_t total_blocks = static_cast<size_t>(total_out) * (in_dim / 32);
        if (allow_sym_int4 && opts_.sym_int4) {
            if (opts_.use_nvfp4_prefill && lw.out_dim >= 256 && (lw.out_dim & 15) == 0 && (lw.in_dim & 63) == 0 &&
                lw.out_dim <= kNvfp4MaxN && lw.in_dim <= kNvfp4MaxK) {
                if (!nvfp4_prefill_ctx_) {
                    auto* ctx = new CublasLtNvfp4Context();
                    if (ctx->init()) nvfp4_prefill_ctx_ = ctx;
                    else delete ctx;
                }
                if (nvfp4_prefill_ctx_) {
                    static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_)->pack_weight_bf16(
                        tmp_w, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                }
            }
            lw.is_sym_int4 = true;
            lw.s_sym_int4 = static_cast<__half*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32) * sizeof(__half)));
            quantize_bf16_to_sym_int4_g32_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_w, lw.w_int4, lw.s_sym_int4, total_out, in_dim);
        } else {
            lw.sm_int4 = static_cast<__half2*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32) * sizeof(__half2)));
            quantize_bf16_to_int4_g32_mse_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_w, lw.w_int4, lw.sm_int4, total_out, in_dim);
        }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::Q3NL && (in_dim % 64 == 0)) {
        lw.dtype = WeightDType::Q3NL;
        lw.qnl_mag   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 4)));
        lw.qnl_sgn   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 8)));
        lw.qnl_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 64) * sizeof(__half)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        launch_quantize_bf16_to_wht64_q3nl(tmp_w, lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, total_out, in_dim, stream_);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::Q2NL && (in_dim % 64 == 0)) {
        lw.dtype = WeightDType::Q2NL;
        lw.qnl_mag   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 4)));
        lw.qnl_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 64) * sizeof(__half)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        launch_quantize_bf16_to_wht64_q2nl(tmp_w, lw.qnl_mag, lw.qnl_scale, total_out, in_dim, stream_);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::W3 && (in_dim % 32 == 0)) {
        lw.dtype = WeightDType::W3;
        lw.w_w3  = static_cast<uint4*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32) * sizeof(uint4)));
        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        size_t total_blocks = static_cast<size_t>(total_out) * (in_dim / 32);
        quantize_bf16_to_w3_g32_mse_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_w3, total_out, in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (target_dtype == WeightDType::MXFP4 && (in_dim % 32 == 0)) {
        lw.dtype = WeightDType::MXFP4;
        lw.w_mxfp4 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 2)));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        size_t total_blocks = static_cast<size_t>(total_out) * (in_dim / 32);
        quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_mxfp4, lw.s_ue8m0, total_out, in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else if (all_have_qscale) {
        lw.dtype = WeightDType::FP8;
        lw.w_fp8 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * in_dim));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32)));

        __nv_bfloat16* tmp_w = nullptr;
        float* tmp_s = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_s, static_cast<size_t>(total_out) * (in_dim / 32) * sizeof(float)));
        size_t w_off = 0, s_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_s) + s_off, qtvs[i]->data, qtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
            s_off += qtvs[i]->nbytes;
        }
        size_t total_blocks = static_cast<size_t>(total_out) * (in_dim / 32);
        quantize_bf16_with_qscale_to_mxfp8_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, tmp_s, lw.w_fp8, lw.s_ue8m0, total_out, in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
        cudaFree(tmp_s);
    } else if (target_dtype == WeightDType::FP8 && (in_dim % 32 == 0)) {
        lw.dtype = WeightDType::FP8;
        lw.w_fp8 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * in_dim));
        lw.s_ue8m0 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(total_out) * (in_dim / 32)));

        __nv_bfloat16* tmp_w = nullptr;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_w, total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(tmp_w) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
        size_t total_blocks = static_cast<size_t>(total_out) * (in_dim / 32);
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
            tmp_w, lw.w_fp8, lw.s_ue8m0, total_out, in_dim);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_w);
    } else {
        lw.dtype = WeightDType::BF16;
        lw.w_bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(total_bf16_bytes));
        size_t w_off = 0;
        for (size_t i = 0; i < wtvs.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(lw.w_bf16) + w_off, wtvs[i]->data, wtvs[i]->nbytes, cudaMemcpyHostToDevice));
            w_off += wtvs[i]->nbytes;
        }
    }
    return lw;
}

void NemoChonkEngine::load_wide_conn(const SafetensorsLoader& st, const std::string& prefix, WideResConnWeights& c) {
    c.read_logit = load_bf16(st, prefix + ".reader.read_logit");
    c.write_logit = load_bf16(st, prefix + ".writer.write_logit");
    c.retention_logit = load_bf16(st, prefix + ".writer.discount.retention_logit");
}

void NemoChonkEngine::load_gdp_weights(const SafetensorsLoader& st, int ckpt_idx, GdpLayerWeights& w) {
    std::string p = "layers." + std::to_string(ckpt_idx);
    w.attention_norm = load_bf16(st, p + ".attention_norm.weight");
    load_wide_conn(st, p + ".attention_connection", w.conn);
    // Fuse [wq(3072); wk(9216); wv(4608); wo_gate(1536)] -> ONE 18432x3072 GEMV!
    w.wqkv_gate = load_fused_linear(st, {
        p + ".attention.wq.weight",
        p + ".attention.wk.weight",
        p + ".attention.wv.weight",
        p + ".attention.wo_gate.weight"
    }, opts_.quant_gdp, nullptr, true);
    // Fuse [w_decay(24); w_beta(72)] -> ONE 96x3072 BF16 GEMV (always exact BF16!)
    w.w_decay_beta = load_fused_linear(st, {
        p + ".attention.w_decay.weight",
        p + ".attention.w_beta.weight"
    }, WeightDType::BF16);
    w.q_conv1d = load_bf16(st, p + ".attention.q_conv1d.weight");
    w.k_conv1d = load_bf16(st, p + ".attention.k_conv1d.weight");
    w.v_conv1d = load_bf16(st, p + ".attention.v_conv1d.weight");
    w.A_log    = load_bf16(st, p + ".attention.decay.A_log");
    w.dt_bias  = load_bf16(st, p + ".attention.decay.dt_bias");
    w.o_norm   = load_bf16(st, p + ".attention.o_norm.weight");

    // V9 KL-Budget Arbitrage on GDP wo:
    //   - Keep top-5 highest-o_norm GDP wo (L68, L70, L66, L61, L54) in FP8 (exact checkpoint MXFP8)
    //   - Quantize smooth GDP wo to WHT16-NVFP4 WITHOUT alpha=1.0 o_norm folding (folding 45x spikes into
    //     block-16 WHT16 inflates block scale by 45x and degrades the 15 neighbor columns -> 0.22 KL!).
    //     When keep_gdp_wo_fp8 is explicitly overridden, respect it for clean KL A/B!
    WeightDType wo_dt = opts_.keep_gdp_wo_fp8 ? WeightDType::FP8 : opts_.quant_gdp;
    __nv_bfloat16* fold_onorm = nullptr;
    if (opts_.v9_kl_arbitrage && !opts_.keep_gdp_wo_fp8) {
        const bool is_top5_wo = (ckpt_idx == 68 || ckpt_idx == 70 || ckpt_idx == 66 ||
                                 ckpt_idx == 61 || ckpt_idx == 54);
        const bool is_top8_wo = is_top5_wo ||
                                (opts_.v9_kl_arb_wo_topk >= 8 &&
                                 (ckpt_idx == 63 || ckpt_idx == 52 || ckpt_idx == 59));
        wo_dt = is_top8_wo ? WeightDType::FP8 : WeightDType::WHT16_NVFP4;
    }
    w.wo = load_linear(st, p + ".attention.wo.weight", wo_dt, nullptr, true, false, fold_onorm);
}

void NemoChonkEngine::load_dsa_weights(
    const SafetensorsLoader& st, const std::string& p, bool has_wide_res, DsaLayerWeights& w,
    const SafetensorsLoader* overlay) {
    w.attention_norm = load_bf16(st, p + ".attention_norm.weight", overlay);
    if (has_wide_res) {
        load_wide_conn(st, p + ".attention_connection", w.conn);
    }
    // Fuse [wq(4096); wk(256); wv(256)] -> ONE 4608x3072 projection (quant_dsa on trunk; quant_mtp on MTP!)
    // Keep sparse indexer weights (idx_wq_b, idx_wk, idx_weights_proj) exact BF16/MXFP8 for 100% top-2048 recall!
    const WeightDType dsa_dt = has_wide_res ? opts_.quant_dsa : opts_.quant_mtp;
    w.wqkv = load_fused_linear(st, {
        p + ".attention.wq.weight",
        p + ".attention.wk.weight",
        p + ".attention.wv.weight"
    }, dsa_dt, overlay, has_wide_res);
    w.wo = load_linear(st, p + ".attention.wo.weight", dsa_dt, overlay, has_wide_res);

    w.idx_q_norm_w     = load_bf16(st, p + ".attention.indexer.q_input_norm.weight", overlay);
    w.idx_q_norm_b     = load_bf16(st, p + ".attention.indexer.q_input_norm.bias", overlay);
    w.idx_wq_b         = load_linear(st, p + ".attention.indexer.wq_b.weight", WeightDType::BF16, overlay);
    w.idx_wk           = load_linear(st, p + ".attention.indexer.wk.weight", WeightDType::BF16, overlay);
    w.idx_k_norm_w     = load_bf16(st, p + ".attention.indexer.k_norm.weight", overlay);
    w.idx_k_norm_b     = load_bf16(st, p + ".attention.indexer.k_norm.bias", overlay);
    w.idx_weights_proj = load_linear(st, p + ".attention.indexer.weights_proj.weight", WeightDType::BF16, overlay);
}

void NemoChonkEngine::convert_moe_to_wht64_on_gpu(ShortcutMoeWeights& w, bool is_q3) {
    const int E = cfg_.moe.num_experts;
    const int N_mid = cfg_.moe.expert_hidden_dim;
    const int K_lat = cfg_.moe.expert_latent_dim;

    const size_t w1_mag_one = static_cast<size_t>(N_mid) * (K_lat / 4);
    const size_t w1_sgn_one = static_cast<size_t>(N_mid) * (K_lat / 8);
    const size_t s1_one     = static_cast<size_t>(N_mid) * (K_lat / 64);
    const size_t w2_mag_one = static_cast<size_t>(K_lat) * (N_mid / 4);
    const size_t w2_sgn_one = static_cast<size_t>(K_lat) * (N_mid / 8);
    const size_t s2_one     = static_cast<size_t>(K_lat) * (N_mid / 64);

    w.wht64_w1_mag_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w1_mag_one));
    w.wht64_s1_slab     = static_cast<__half*>(gpu_alloc(static_cast<size_t>(E) * s1_one * sizeof(__half)));
    w.wht64_w2_mag_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w2_mag_one));
    w.wht64_s2_slab     = static_cast<__half*>(gpu_alloc(static_cast<size_t>(E) * s2_one * sizeof(__half)));
    if (is_q3) {
        w.wht64_w1_sgn_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w1_sgn_one));
        w.wht64_w2_sgn_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w2_sgn_one));
    }

    const size_t w1_groups = static_cast<size_t>(E) * s1_one;
    const size_t w2_groups = static_cast<size_t>(E) * s2_one;
    if (is_q3) {
        quantize_mxfp4_to_wht64_q3nl_kernel<<<static_cast<int>((w1_groups + 7) / 8), 256, 0, stream_>>>(
            w.exp_w1_slab, w.exp_s1_slab,
            w.wht64_w1_mag_slab, w.wht64_w1_sgn_slab, w.wht64_s1_slab, E * N_mid, K_lat);
        quantize_mxfp4_to_wht64_q3nl_kernel<<<static_cast<int>((w2_groups + 7) / 8), 256, 0, stream_>>>(
            w.exp_w2_slab, w.exp_s2_slab,
            w.wht64_w2_mag_slab, w.wht64_w2_sgn_slab, w.wht64_s2_slab, E * K_lat, N_mid);
    } else {
        quantize_mxfp4_to_wht64_q2nl_kernel<<<static_cast<int>((w1_groups + 7) / 8), 256, 0, stream_>>>(
            w.exp_w1_slab, w.exp_s1_slab,
            w.wht64_w1_mag_slab, w.wht64_s1_slab, E * N_mid, K_lat);
        quantize_mxfp4_to_wht64_q2nl_kernel<<<static_cast<int>((w2_groups + 7) / 8), 256, 0, stream_>>>(
            w.exp_w2_slab, w.exp_s2_slab,
            w.wht64_w2_mag_slab, w.wht64_s2_slab, E * K_lat, N_mid);
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<const uint8_t*> h_w1_mag(E), h_w1_sgn(E, nullptr), h_w2_mag(E), h_w2_sgn(E, nullptr);
    std::vector<const __half*>  h_s1(E), h_s2(E);
    for (int e = 0; e < E; ++e) {
        h_w1_mag[e] = w.wht64_w1_mag_slab + static_cast<size_t>(e) * w1_mag_one;
        h_s1[e]     = w.wht64_s1_slab     + static_cast<size_t>(e) * s1_one;
        h_w2_mag[e] = w.wht64_w2_mag_slab + static_cast<size_t>(e) * w2_mag_one;
        h_s2[e]     = w.wht64_s2_slab     + static_cast<size_t>(e) * s2_one;
        if (is_q3) {
            h_w1_sgn[e] = w.wht64_w1_sgn_slab + static_cast<size_t>(e) * w1_sgn_one;
            h_w2_sgn[e] = w.wht64_w2_sgn_slab + static_cast<size_t>(e) * w2_sgn_one;
        }
    }

    w.d_wht64_w1_mag_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    w.d_wht64_s1_ptrs     = static_cast<const __half**>(gpu_alloc(E * sizeof(__half*)));
    w.d_wht64_w2_mag_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    w.d_wht64_s2_ptrs     = static_cast<const __half**>(gpu_alloc(E * sizeof(__half*)));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w1_mag_ptrs, h_w1_mag.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_s1_ptrs,     h_s1.data(),     E * sizeof(__half*),  cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w2_mag_ptrs, h_w2_mag.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_s2_ptrs,     h_s2.data(),     E * sizeof(__half*),  cudaMemcpyHostToDevice));
    if (is_q3) {
        w.d_wht64_w1_sgn_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
        w.d_wht64_w2_sgn_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w1_sgn_ptrs, h_w1_sgn.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w2_sgn_ptrs, h_w2_sgn.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    w.wht64_has_any_q3 = is_q3;
}

void NemoChonkEngine::load_moe_wht64_file(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open WHT-64 MoE file: " + path);

    MoeWht64FileHeader fh{};
    if (std::fread(&fh, sizeof(fh), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("Truncated MoeWht64FileHeader in: " + path);
    }
    if (std::memcmp(fh.magic, kMoeWht64Magic, 8) != 0 || fh.version != kMoeWht64FormatVersion) {
        std::fclose(fp);
        throw std::runtime_error("Invalid magic/version in WHT-64 MoE file: " + path);
    }
    if (fh.wht64_sign_mask != kWht64BentSignMask || fh.group_size != 64 ||
        static_cast<int>(fh.num_experts) != cfg_.moe.num_experts ||
        static_cast<int>(fh.n_mid) != cfg_.moe.expert_hidden_dim ||
        static_cast<int>(fh.k_lat) != cfg_.moe.expert_latent_dim) {
        std::fclose(fp);
        throw std::runtime_error("Geometry/sign-mask mismatch in WHT-64 MoE file: " + path);
    }

    std::vector<MoeWht64LayerHeader> lhs(fh.num_layers);
    if (fh.num_layers > 0 && std::fread(lhs.data(), sizeof(MoeWht64LayerHeader), fh.num_layers, fp) != fh.num_layers) {
        std::fclose(fp);
        throw std::runtime_error("Truncated layer headers in WHT-64 MoE file: " + path);
    }

    // Map checkpoint layer index -> moe_w_ index (ckpt_layer_idx < 0 maps to mtp_w_.moe!)
    std::unordered_map<int, int> ckpt_to_moe_slot;
    for (const auto& b : cfg_.blocks) {
        if (b.moe_slot >= 0) ckpt_to_moe_slot[b.ckpt_layer_idx] = b.moe_slot;
    }

    const int E = cfg_.moe.num_experts;
    const int N_mid = cfg_.moe.expert_hidden_dim;
    const int K_lat = cfg_.moe.expert_latent_dim;
    const size_t w1_mag_one = static_cast<size_t>(N_mid) * (K_lat / 4);
    const size_t w1_sgn_one = static_cast<size_t>(N_mid) * (K_lat / 8);
    const size_t s1_one     = static_cast<size_t>(N_mid) * (K_lat / 64);
    const size_t w2_mag_one = static_cast<size_t>(K_lat) * (N_mid / 4);
    const size_t w2_sgn_one = static_cast<size_t>(K_lat) * (N_mid / 8);
    const size_t s2_one     = static_cast<size_t>(K_lat) * (N_mid / 64);
    const size_t s1_one_b   = s1_one * sizeof(__half);
    const size_t s2_one_b   = s2_one * sizeof(__half);
    const size_t pad_e      = ((static_cast<size_t>(E) + 63ULL) & ~63ULL) - static_cast<size_t>(E);

    // Reusable per-layer host staging buffers (zero VRAM fragmentation, single H2D per slab!)
    std::vector<uint8_t> h_w1_mag_buf(static_cast<size_t>(E) * w1_mag_one);
    std::vector<uint8_t> h_s1_buf(static_cast<size_t>(E) * s1_one_b);
    std::vector<uint8_t> h_w2_mag_buf(static_cast<size_t>(E) * w2_mag_one);
    std::vector<uint8_t> h_s2_buf(static_cast<size_t>(E) * s2_one_b);
    std::vector<uint8_t> h_w1_sgn_buf, h_w2_sgn_buf;
    std::vector<uint8_t> w1_bits(E + pad_e), w2_bits(E + pad_e);

    size_t wht64_vram_bytes = 0;
    int loaded_layers = 0;

    for (const auto& lh : lhs) {
        ShortcutMoeWeights* target = nullptr;
        if (lh.ckpt_layer_idx < 0) {
            // Preserve native MXFP4 routed experts on mtp_layers.0 when --quant-mtp bf16|fp8 is set,
            // and never overwrite mtp_w_.moe if already converted via --mtp-moe-quant!
            const bool keep_mtp_exact = (opts_.quant_mtp == WeightDType::BF16 || opts_.quant_mtp == WeightDType::FP8);
            target = (mtp_w_.loaded && !keep_mtp_exact && mtp_w_.moe.d_wht64_w1_mag_ptrs == nullptr) ? &mtp_w_.moe : nullptr;
        } else {
            auto it = ckpt_to_moe_slot.find(lh.ckpt_layer_idx);
            if (it != ckpt_to_moe_slot.end()) {
                target = &moe_w_[it->second];
            } else if (lh.ckpt_layer_idx >= 0 && lh.ckpt_layer_idx < static_cast<int>(moe_w_.size())) {
                target = &moe_w_[lh.ckpt_layer_idx];
            }
        }
        if (!target) continue;

        if (std::fseek(fp, static_cast<long>(lh.data_offset), SEEK_SET) != 0) {
            std::fclose(fp);
            throw std::runtime_error("fseek failed in WHT-64 MoE file");
        }
        if (std::fread(w1_bits.data(), 1, E + pad_e, fp) != static_cast<size_t>(E) + pad_e ||
            std::fread(w2_bits.data(), 1, E + pad_e, fp) != static_cast<size_t>(E) + pad_e) {
            std::fclose(fp);
            throw std::runtime_error("Truncated bit-allocation table in WHT-64 MoE file");
        }

        size_t n_w1_q3 = 0, n_w2_q3 = 0;
        for (int e = 0; e < E; ++e) {
            if (w1_bits[e] == 3) ++n_w1_q3;
            if (w2_bits[e] == 3) ++n_w2_q3;
        }
        h_w1_sgn_buf.resize(n_w1_q3 * w1_sgn_one);
        h_w2_sgn_buf.resize(n_w2_q3 * w2_sgn_one);

        size_t q3_i1 = 0, q3_i2 = 0;
        std::vector<int> e_to_q3_1(E, -1), e_to_q3_2(E, -1);
        for (int e = 0; e < E; ++e) {
            if (std::fread(h_w1_mag_buf.data() + static_cast<size_t>(e) * w1_mag_one, 1, w1_mag_one, fp) != w1_mag_one) {
                std::fclose(fp); throw std::runtime_error("Truncated W1 mag in WHT-64 MoE file");
            }
            if (w1_bits[e] == 3) {
                e_to_q3_1[e] = static_cast<int>(q3_i1);
                if (std::fread(h_w1_sgn_buf.data() + q3_i1 * w1_sgn_one, 1, w1_sgn_one, fp) != w1_sgn_one) {
                    std::fclose(fp); throw std::runtime_error("Truncated W1 sgn in WHT-64 MoE file");
                }
                ++q3_i1;
            }
            if (std::fread(h_s1_buf.data() + static_cast<size_t>(e) * s1_one_b, 1, s1_one_b, fp) != s1_one_b) {
                std::fclose(fp); throw std::runtime_error("Truncated S1 in WHT-64 MoE file");
            }

            if (std::fread(h_w2_mag_buf.data() + static_cast<size_t>(e) * w2_mag_one, 1, w2_mag_one, fp) != w2_mag_one) {
                std::fclose(fp); throw std::runtime_error("Truncated W2 mag in WHT-64 MoE file");
            }
            if (w2_bits[e] == 3) {
                e_to_q3_2[e] = static_cast<int>(q3_i2);
                if (std::fread(h_w2_sgn_buf.data() + q3_i2 * w2_sgn_one, 1, w2_sgn_one, fp) != w2_sgn_one) {
                    std::fclose(fp); throw std::runtime_error("Truncated W2 sgn in WHT-64 MoE file");
                }
                ++q3_i2;
            }
            if (std::fread(h_s2_buf.data() + static_cast<size_t>(e) * s2_one_b, 1, s2_one_b, fp) != s2_one_b) {
                std::fclose(fp); throw std::runtime_error("Truncated S2 in WHT-64 MoE file");
            }
        }

        auto& w = *target;
        const size_t sz_w1_mag = static_cast<size_t>(E) * w1_mag_one;
        const size_t sz_s1     = static_cast<size_t>(E) * s1_one_b;
        const size_t sz_w2_mag = static_cast<size_t>(E) * w2_mag_one;
        const size_t sz_s2     = static_cast<size_t>(E) * s2_one_b;
        const size_t sz_w1_sgn = n_w1_q3 * w1_sgn_one;
        const size_t sz_w2_sgn = n_w2_q3 * w2_sgn_one;

        w.wht64_w1_mag_slab = static_cast<uint8_t*>(gpu_alloc(sz_w1_mag));
        w.wht64_s1_slab     = static_cast<__half*>(gpu_alloc(sz_s1));
        w.wht64_w2_mag_slab = static_cast<uint8_t*>(gpu_alloc(sz_w2_mag));
        w.wht64_s2_slab     = static_cast<__half*>(gpu_alloc(sz_s2));
        CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_w1_mag_slab, h_w1_mag_buf.data(), sz_w1_mag, cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_s1_slab,     h_s1_buf.data(),     sz_s1,     cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_w2_mag_slab, h_w2_mag_buf.data(), sz_w2_mag, cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_s2_slab,     h_s2_buf.data(),     sz_s2,     cudaMemcpyHostToDevice));
        wht64_vram_bytes += sz_w1_mag + sz_s1 + sz_w2_mag + sz_s2;

        if (n_w1_q3 > 0) {
            w.wht64_w1_sgn_slab = static_cast<uint8_t*>(gpu_alloc(sz_w1_sgn));
            CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_w1_sgn_slab, h_w1_sgn_buf.data(), sz_w1_sgn, cudaMemcpyHostToDevice));
            wht64_vram_bytes += sz_w1_sgn;
        }
        if (n_w2_q3 > 0) {
            w.wht64_w2_sgn_slab = static_cast<uint8_t*>(gpu_alloc(sz_w2_sgn));
            CHONK_CUDA_CHECK(cudaMemcpy(w.wht64_w2_sgn_slab, h_w2_sgn_buf.data(), sz_w2_sgn, cudaMemcpyHostToDevice));
            wht64_vram_bytes += sz_w2_sgn;
        }

        std::vector<const uint8_t*> h_w1_mag(E), h_w1_sgn(E, nullptr), h_w2_mag(E), h_w2_sgn(E, nullptr);
        std::vector<const __half*>  h_s1(E), h_s2(E);
        for (int e = 0; e < E; ++e) {
            h_w1_mag[e] = w.wht64_w1_mag_slab + static_cast<size_t>(e) * w1_mag_one;
            h_s1[e]     = w.wht64_s1_slab     + static_cast<size_t>(e) * s1_one;
            h_w2_mag[e] = w.wht64_w2_mag_slab + static_cast<size_t>(e) * w2_mag_one;
            h_s2[e]     = w.wht64_s2_slab     + static_cast<size_t>(e) * s2_one;
            if (e_to_q3_1[e] >= 0) h_w1_sgn[e] = w.wht64_w1_sgn_slab + static_cast<size_t>(e_to_q3_1[e]) * w1_sgn_one;
            if (e_to_q3_2[e] >= 0) h_w2_sgn[e] = w.wht64_w2_sgn_slab + static_cast<size_t>(e_to_q3_2[e]) * w2_sgn_one;
        }

        w.d_wht64_w1_mag_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
        w.d_wht64_s1_ptrs     = static_cast<const __half**>(gpu_alloc(E * sizeof(__half*)));
        w.d_wht64_w2_mag_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
        w.d_wht64_s2_ptrs     = static_cast<const __half**>(gpu_alloc(E * sizeof(__half*)));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w1_mag_ptrs, h_w1_mag.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_s1_ptrs,     h_s1.data(),     E * sizeof(__half*),  cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w2_mag_ptrs, h_w2_mag.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_s2_ptrs,     h_s2.data(),     E * sizeof(__half*),  cudaMemcpyHostToDevice));
        if (n_w1_q3 > 0) {
            w.d_wht64_w1_sgn_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
            CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w1_sgn_ptrs, h_w1_sgn.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        if (n_w2_q3 > 0) {
            w.d_wht64_w2_sgn_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
            CHONK_CUDA_CHECK(cudaMemcpy(w.d_wht64_w2_sgn_ptrs, h_w2_sgn.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        w.wht64_has_any_q3 = (n_w1_q3 > 0 || n_w2_q3 > 0);
        ++loaded_layers;

#if defined(__linux__)
        posix_fadvise(fileno(fp), static_cast<off_t>(lh.data_offset), static_cast<off_t>(lh.data_bytes), POSIX_FADV_DONTNEED);
#endif
    }

    std::fclose(fp);
    if (opts_.verbose) {
        std::printf("  [WHT-64 MoE] Loaded %d/%u layers from %s | avg_bpw=%.3f | VRAM=%.2f GiB | keep_mxfp4_prefill=%d\n",
                    loaded_layers, fh.num_layers, path.c_str(), fh.avg_bpw,
                    static_cast<double>(wht64_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                    int(opts_.keep_mxfp4_prefill));
    }
}

void NemoChonkEngine::load_moe_weights(
    const SafetensorsLoader& st, const std::string& p, bool has_wide_res,
    ShortcutMoeWeights& w, std::vector<uint8_t>& stage_buf, bool skip_mxfp4_slabs,
    const SafetensorsLoader* overlay, int ckpt_idx) {

    if (has_wide_res) {
        w.shortcut_read_logit = load_bf16(st, p + ".shortcut_moe_reader.read_logit", overlay);
        load_wide_conn(st, p + ".ffn_connection", w.ffn_conn);
    }
    w.shortcut_pre_norm = load_bf16(st, p + ".shortcut_moe_pre_norm.weight", overlay);
    w.ffn_norm          = load_bf16(st, p + ".ffn_norm.weight", overlay);
    // V4 Track C: --quant-mtp bf16|fp8 keeps ALL of mtp_layers.0 at full precision for EAGLE-3 V2/V3!
    const bool keep_mtp_exact = (!has_wide_res) &&
                                (opts_.quant_mtp == WeightDType::BF16 || opts_.quant_mtp == WeightDType::FP8);
    WeightDType gate_dt = keep_mtp_exact ? opts_.quant_mtp : opts_.quant_router;
    WeightDType lat_dt  = keep_mtp_exact ? opts_.quant_mtp : opts_.quant_latent;
    WeightDType sh_dt   = has_wide_res ? opts_.quant_shared : opts_.quant_mtp;
    // V9 KL-Budget Arbitrage: protect top-4 high-crest shared_w1 (L45, L66, L64, L09) in FP8;
    // keep ReLU^2-spiky shared_w2 in exact FP8 (+ DenseW2ColFp8 sparse W2: 0.000 KL & ~1.2 bpw!) when v9_shared_w2_fp8!
    WeightDType sh_w1_dt = sh_dt;
    WeightDType sh_w2_dt = sh_dt;
    if (opts_.v9_kl_arbitrage && has_wide_res) {
        if (ckpt_idx == 45 || ckpt_idx == 66 || ckpt_idx == 64 || ckpt_idx == 9) {
            sh_w1_dt = WeightDType::FP8;
            sh_w2_dt = WeightDType::FP8;
        }
        if (opts_.v9_shared_w2_fp8) {
            sh_w2_dt = WeightDType::FP8;
        }
    }
    w.gate              = load_linear(st, p + ".gate.weight", gate_dt, overlay); // Forced FP32 output!
    w.router_biases     = load_f32(st, p + ".router_biases", overlay);
    w.down_proj         = load_linear(st, p + ".routed_expert_down_proj.weight", lat_dt, overlay);
    w.latent_norm       = load_bf16(st, p + ".routed_expert_norm.weight", overlay);
    w.up_proj           = load_linear(st, p + ".routed_expert_up_proj.weight", lat_dt, overlay);
    w.shared_w1         = load_linear(st, p + ".shared_experts.w1.weight", sh_w1_dt, overlay, has_wide_res);
    w.shared_w2         = load_linear(st, p + ".shared_experts.w2.weight", sh_w2_dt, overlay, has_wide_res, false);

    if (skip_mxfp4_slabs) return;

    // Pack all 512 MXFP4 routed experts using 16 Grace ARMv9 CPU threads into reusable staging buffer
    // -> 4 bulk cudaMemcpy calls per layer instead of 2,048 synchronous per-tensor copies (10x faster load!)
    const int E = cfg_.moe.num_experts;
    const size_t w1_one = static_cast<size_t>(cfg_.moe.expert_hidden_dim) * (cfg_.moe.expert_latent_dim / 2);
    const size_t s1_one = static_cast<size_t>(cfg_.moe.expert_hidden_dim) * (cfg_.moe.expert_latent_dim / 32);
    const size_t w2_one = static_cast<size_t>(cfg_.moe.expert_latent_dim) * (cfg_.moe.expert_hidden_dim / 2);
    const size_t s2_one = static_cast<size_t>(cfg_.moe.expert_latent_dim) * (cfg_.moe.expert_hidden_dim / 32);

    w.exp_w1_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w1_one));
    w.exp_s1_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * s1_one));
    w.exp_w2_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * w2_one));
    w.exp_s2_slab = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * s2_one));

    std::vector<const uint8_t*> src_w1(E), src_s1(E), src_w2(E), src_s2(E);
    std::vector<const uint8_t*> h_w1p(E), h_s1p(E), h_w2p(E), h_s2p(E);
    for (int e = 0; e < E; ++e) {
        std::string ep = p + ".experts." + std::to_string(e);
        const SafetensorsLoader& esrc = (overlay != nullptr && overlay->has(ep + ".w1.weight")) ? *overlay : st;
        src_w1[e] = esrc.require(ep + ".w1.weight").data;
        src_s1[e] = esrc.require(ep + ".w1.weight_scale").data;
        src_w2[e] = esrc.require(ep + ".w2.weight").data;
        src_s2[e] = esrc.require(ep + ".w2.weight_scale").data;
        h_w1p[e] = w.exp_w1_slab + static_cast<size_t>(e) * w1_one;
        h_s1p[e] = w.exp_s1_slab + static_cast<size_t>(e) * s1_one;
        h_w2p[e] = w.exp_w2_slab + static_cast<size_t>(e) * w2_one;
        h_s2p[e] = w.exp_s2_slab + static_cast<size_t>(e) * s2_one;
    }

    auto copy_slab_mt = [&](const std::vector<const uint8_t*>& srcs, size_t one_bytes, uint8_t* gpu_dst) {
        const size_t total_bytes = static_cast<size_t>(E) * one_bytes;
        if (stage_buf.size() < total_bytes) stage_buf.resize(total_bytes);
        uint8_t* dst_host = stage_buf.data();

        constexpr int NUM_THREADS = 16;
        std::vector<std::thread> workers;
        workers.reserve(NUM_THREADS);
        int per_t = (E + NUM_THREADS - 1) / NUM_THREADS;
        for (int t = 0; t < NUM_THREADS; ++t) {
            int e0 = t * per_t;
            int e1 = std::min(E, e0 + per_t);
            if (e0 >= e1) break;
            workers.emplace_back([&, e0, e1]() {
                for (int e = e0; e < e1; ++e) {
                    std::memcpy(dst_host + static_cast<size_t>(e) * one_bytes, srcs[e], one_bytes);
                }
            });
        }
        for (auto& th : workers) th.join();
        CHONK_CUDA_CHECK(cudaMemcpy(gpu_dst, dst_host, total_bytes, cudaMemcpyHostToDevice));
    };

    copy_slab_mt(src_w1, w1_one, w.exp_w1_slab);
    copy_slab_mt(src_s1, s1_one, w.exp_s1_slab);
    copy_slab_mt(src_w2, w2_one, w.exp_w2_slab);
    copy_slab_mt(src_s2, s2_one, w.exp_s2_slab);

    // Evict just-faulted OS page cache once per MoE layer (~1.63 GiB) so RAM never double-buffers!
    for (size_t s = 0; s < st.num_shards(); ++s) {
        st.advise_dontneed_shard(static_cast<int>(s));
    }

    const MoeQuantMode eff_moe_q = has_wide_res
        ? opts_.quant_moe
        : ((opts_.mtp_moe_quant != MoeQuantMode::Mxfp4)
               ? opts_.mtp_moe_quant
               : (keep_mtp_exact ? MoeQuantMode::Mxfp4 : opts_.quant_moe));
    if (eff_moe_q == MoeQuantMode::Q2Nl || eff_moe_q == MoeQuantMode::Q3Nl) {
        convert_moe_to_wht64_on_gpu(w, eff_moe_q == MoeQuantMode::Q3Nl);
        // On MTP (!has_wide_res), always free MXFP4 slabs immediately (saves 1.63 GiB; MTP uses chunked WHT-64 if T>16!)
        if (!has_wide_res || !opts_.keep_mxfp4_prefill) {
            cudaFree(w.exp_w1_slab); w.exp_w1_slab = nullptr;
            cudaFree(w.exp_s1_slab); w.exp_s1_slab = nullptr;
            cudaFree(w.exp_w2_slab); w.exp_w2_slab = nullptr;
            cudaFree(w.exp_s2_slab); w.exp_s2_slab = nullptr;
            const size_t freed = static_cast<size_t>(E) * (w1_one + s1_one + w2_one + s2_one);
            if (allocated_bytes_ >= freed) allocated_bytes_ -= freed;
            return;
        }
    }

    w.d_w1_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    w.d_s1_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    w.d_w2_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    w.d_s2_ptrs = static_cast<const uint8_t**>(gpu_alloc(E * sizeof(uint8_t*)));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_w1_ptrs, h_w1p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_s1_ptrs, h_s1p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_w2_ptrs, h_w2p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHONK_CUDA_CHECK(cudaMemcpy(w.d_s2_ptrs, h_s2p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    // V8 All-4-Site ReLU^2 Activation-Sparse w2_col + s2_col_s2 (in-place transpose + free 1.43 GiB exp_s2_slab!)
    const int K_lat = cfg_.moe.expert_latent_dim;
    const int N_mid = cfg_.moe.expert_hidden_dim;
    if (opts_.use_sparse_w2 && eff_moe_q == MoeQuantMode::Mxfp4 &&
        K_lat == 768 && N_mid == 4096 &&
        w.exp_w2_slab != nullptr && w.exp_s2_slab != nullptr) {
        CHONK_CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
            w.exp_w2_slab, w.exp_s2_slab, E, K_lat, N_mid, w.s2_col_s2, 16, nullptr, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        w.has_w2_col = true;
        allocated_bytes_ += w.s2_col_s2.vram_bytes();
        // Permanently free raw row-major exp_s2_slab (48 MiB/layer = 1.43 GiB across 29 layers!);
        // prefill unpacks s2_col_s2 -> single reusable 48 MiB scratch buffer in <0.04 ms!
        cudaFree(w.exp_s2_slab);
        w.exp_s2_slab = nullptr;
        if (w.d_s2_ptrs) { cudaFree(w.d_s2_ptrs); w.d_s2_ptrs = nullptr; }
        const size_t freed_s2 = static_cast<size_t>(E) * s2_one;
        if (allocated_bytes_ >= freed_s2) allocated_bytes_ -= freed_s2;
    }

    // Wave-3 Zero-KL MXFP4-S2: pack 100% bit-exact 2-bit relative UE8M0 scales for trunk MXFP4 MoE layers!
    if (opts_.use_mxfp4_s2 && has_wide_res && eff_moe_q == MoeQuantMode::Mxfp4 &&
        K_lat == 768 && N_mid == 4096 && w.exp_s1_slab != nullptr) {
        const size_t s1_s2_one = static_cast<size_t>(N_mid);
        w.s1_s2_slab   = static_cast<uint64_t*>(gpu_alloc(static_cast<size_t>(E) * s1_s2_one * sizeof(uint64_t)));
        w.d_s1_s2_ptrs = static_cast<const uint64_t**>(gpu_alloc(static_cast<size_t>(E) * sizeof(uint64_t*)));
        std::vector<const uint64_t*> h_s1_s2p(E);
        const int g1 = (N_mid + 255) / 256;
        for (int e = 0; e < E; ++e) {
            uint64_t* s1_dst = w.s1_s2_slab + static_cast<size_t>(e) * s1_s2_one;
            pack_mxfp4_s2_w1_kernel<<<g1, 256, 0, stream_>>>(h_s1p[e], s1_dst, N_mid, K_lat);
            h_s1_s2p[e] = s1_dst;
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(w.d_s1_s2_ptrs, h_s1_s2p.data(), static_cast<size_t>(E) * sizeof(uint64_t*), cudaMemcpyHostToDevice, stream_));

        // Only pack legacy row-major s2_s2 when w2_col + s2_col_s2 is NOT active!
        if (!w.has_w2_col && w.exp_s2_slab != nullptr) {
            const size_t s2_base_one  = static_cast<size_t>(K_lat);
            const size_t s2_delta_one = static_cast<size_t>(K_lat) * 32;
            w.s2_s2_base_slab    = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * s2_base_one));
            w.s2_s2_delta_slab   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(E) * s2_delta_one));
            w.d_s2_s2_base_ptrs  = static_cast<const uint8_t**>(gpu_alloc(static_cast<size_t>(E) * sizeof(uint8_t*)));
            w.d_s2_s2_delta_ptrs = static_cast<const uint8_t**>(gpu_alloc(static_cast<size_t>(E) * sizeof(uint8_t*)));
            std::vector<const uint8_t*> h_s2_bp(E), h_s2_dp(E);
            const int g2 = (K_lat + 255) / 256;
            for (int e = 0; e < E; ++e) {
                uint8_t* s2b_dst = w.s2_s2_base_slab  + static_cast<size_t>(e) * s2_base_one;
                uint8_t* s2d_dst = w.s2_s2_delta_slab + static_cast<size_t>(e) * s2_delta_one;
                pack_mxfp4_s2_w2_kernel<<<g2, 256, 0, stream_>>>(h_s2p[e], s2b_dst, s2d_dst, K_lat, N_mid);
                h_s2_bp[e] = s2b_dst;
                h_s2_dp[e] = s2d_dst;
            }
            CHONK_CUDA_CHECK(cudaMemcpyAsync(w.d_s2_s2_base_ptrs,  h_s2_bp.data(), static_cast<size_t>(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(w.d_s2_s2_delta_ptrs, h_s2_dp.data(), static_cast<size_t>(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
        }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Wave 2A / V9 Wave A1 Zero-KL Static Dead-Neuron Mask (`w1_alive_mask`, 256 KiB/layer, 0.00000 KL!):
    // Marks 100% of exact-zero W2 columns (18.1% in L05, 6.9% avg in L05-L21) AND dead W1 rows dead!
    if (eff_moe_q == MoeQuantMode::Mxfp4 && w.exp_w1_slab != nullptr && (N_mid & 31) == 0 && (K_lat & 7) == 0) {
        const size_t mask_words = static_cast<size_t>(E) * static_cast<size_t>(N_mid >> 5);
        w.w1_alive_mask = static_cast<uint32_t*>(gpu_alloc(mask_words * sizeof(uint32_t)));
        if (w.has_w2_col && w.exp_w2_slab != nullptr) {
            launch_build_dead_w2_alive_mask(
                w.exp_w2_slab, w.w1_alive_mask, E, N_mid, K_lat,
                w.s2_col_s2.base, w.s2_col_s2.deltas, w.s2_col_s2.outliers, w.s2_col_s2.outlier_idx,
                w.s2_col_s2.kg4_stride, w.exp_w1_slab, false, nullptr, stream_);
        } else {
            dim3 g_mask(((N_mid >> 5) + 3) / 4, E);
            dim3 b_mask(32, 4);
            build_moe_w1_alive_mask_kernel<<<g_mask, b_mask, 0, stream_>>>(
                w.exp_w1_slab, w.exp_w2_slab, w.w1_alive_mask, E, N_mid, K_lat, w.has_w2_col);
        }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void NemoChonkEngine::load(const std::string& model_dir, const EngineOptions& opts) {
    free_all();
    opts_ = opts;
    auto t0 = std::chrono::steady_clock::now();

    CHONK_CUDA_CHECK(cudaStreamCreate(&stream_));
    CHONK_CUDA_CHECK(cudaStreamCreateWithFlags(&gdp_stream_, cudaStreamNonBlocking));
    CHONK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gdp_ready_, cudaEventDisableTiming));
    CHONK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gdp_done_, cudaEventDisableTiming));
    CHONK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_fork_, cudaEventDisableTiming));
    CHONK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_join_, cudaEventDisableTiming));
    // GB10 sm_121a Persisting L2 Cache reservation: reserve ONLY 2 MiB (enough for 750 KiB d_moe_w2_tmp_)
    // so 22 MiB of GB10's 24 MiB L2 stays available for prefill OMMA/QMMA/cuBLAS/WideResid/GDP!
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.persistingL2CacheMaxSize > 0) {
            const size_t pin_bytes = std::min(size_t(2ULL << 20), static_cast<size_t>(prop.persistingL2CacheMaxSize));
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
            cudaGetLastError(); // clear any unsupported-platform status cleanly
        }
    }
    cublasHandle_t ch = nullptr;
    CHONK_CUBLAS_CHECK(cublasCreate(&ch));
    CHONK_CUBLAS_CHECK(cublasSetStream(ch, stream_));
    cublas_handle_ = ch;
    cfg_ = NemoChonkConfig::load_from_file(model_dir + "/params.json");
    if (opts_.verbose) cfg_.print_summary();

    SafetensorsLoader st;
    st.open(model_dir);
    if (opts_.verbose) st.print_summary();

    // Top-level language weights (vision encoder intentionally skipped on text-only path!)
    d_tok_embeddings_ = load_bf16(st, "tok_embeddings.weight");
    d_readout_logit_  = load_bf16(st, "wide_residual_readout.read_logit");
    d_final_norm_     = load_bf16(st, "norm.weight");
    w_lm_head_        = load_linear(st, "output.weight", opts_.quant_lm_head);

    if (opts_.enable_cs_lm_head && w_lm_head_.dtype == WeightDType::BF16) {
        d_lm_head_seg_norms_ = static_cast<__half*>(gpu_alloc(static_cast<size_t>(cfg_.vocab_size) * 16 * sizeof(__half)));
        precompute_lm_head_seg_norms_bf16_kernel<<<(cfg_.vocab_size + 3) / 4, 128, 0, stream_>>>(
            w_lm_head_.w_bf16, d_lm_head_seg_norms_, cfg_.vocab_size);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Build ultra-fast quantized Draft LM Head (configurable super-hot 32K/64K Tekken shortlist OR 123.7K ASCII OR 262K -> 0.000 trunk KL!)
    if (opts_.draft_head != DraftHeadMode::None) {
        const TensorView& otv = st.require("output.weight");
        const size_t row_bytes = static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16);
        std::vector<int32_t> eff_shortlist;
        // V7 Fix: NEVER truncate eff_shortlist at load time when fast_lm_head == true!
        // Trunk fast LM head needs full 262,144-row tiered shortlist (Band 0 = 141K Latin+ASCII, Band 1 = 121K UTF-8 -> 0.0000 trunk KL!);
        // opts_.draft_vocab_size (e.g. 32768) is applied ONLY inside mtp_w2_scan_rows(allow_shortlist)!
        if (!opts_.fast_lm_head && opts_.draft_vocab_size > 0 && opts_.draft_vocab_size < cfg_.vocab_size) {
            if (!opts_.draft_shortlist_ids.empty()) {
                int take = std::min(opts_.draft_vocab_size, static_cast<int>(opts_.draft_shortlist_ids.size()));
                eff_shortlist.assign(opts_.draft_shortlist_ids.begin(), opts_.draft_shortlist_ids.begin() + take);
            } else {
                eff_shortlist.resize(opts_.draft_vocab_size);
                for (int i = 0; i < opts_.draft_vocab_size; ++i) eff_shortlist[i] = i;
            }
        } else if (!opts_.draft_shortlist_ids.empty() &&
                   static_cast<int>(opts_.draft_shortlist_ids.size()) <= cfg_.vocab_size) {
            eff_shortlist = opts_.draft_shortlist_ids;
        }
        const bool use_sl = !eff_shortlist.empty();
        draft_vocab_size_ = use_sl ? static_cast<int>(eff_shortlist.size()) : cfg_.vocab_size;
        draft_shortlist_band0_size_ = (use_sl && opts_.draft_shortlist_band0_size > 0 &&
                                       opts_.draft_shortlist_band0_size <= draft_vocab_size_)
                                          ? opts_.draft_shortlist_band0_size
                                          : draft_vocab_size_;
        draft_shortlist_mtp_size_ = (use_sl && opts_.draft_shortlist_mtp_size > 0 &&
                                     opts_.draft_shortlist_mtp_size <= draft_shortlist_band0_size_)
                                        ? opts_.draft_shortlist_mtp_size
                                        : 0;

        __nv_bfloat16* tmp_out = nullptr;
        size_t tmp_bytes = static_cast<size_t>(draft_vocab_size_) * row_bytes;
        CHONK_CUDA_CHECK(cudaMalloc(&tmp_out, tmp_bytes));

        if (use_sl) {
            d_draft_row_to_vocab_ = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * sizeof(int32_t)));
            CHONK_CUDA_CHECK(cudaMemcpy(d_draft_row_to_vocab_, eff_shortlist.data(),
                                        static_cast<size_t>(draft_vocab_size_) * sizeof(int32_t), cudaMemcpyHostToDevice));
            std::vector<uint8_t> gathered(tmp_bytes);
            const uint8_t* src_base = static_cast<const uint8_t*>(otv.data);
            constexpr int NT = 16;
            std::vector<std::thread> workers;
            int per_t = (draft_vocab_size_ + NT - 1) / NT;
            for (int t = 0; t < NT; ++t) {
                int r0 = t * per_t;
                int r1 = std::min(draft_vocab_size_, r0 + per_t);
                if (r0 >= r1) break;
                workers.emplace_back([&, r0, r1]() {
                    for (int r = r0; r < r1; ++r) {
                        int vid = eff_shortlist[r];
                        std::memcpy(gathered.data() + static_cast<size_t>(r) * row_bytes,
                                    src_base + static_cast<size_t>(vid) * row_bytes, row_bytes);
                    }
                });
            }
            for (auto& th : workers) th.join();
            CHONK_CUDA_CHECK(cudaMemcpy(tmp_out, gathered.data(), tmp_bytes, cudaMemcpyHostToDevice));
            if (opts_.verbose) {
                std::printf("  [DraftHead] Built tiered multilingual shortlist: %d / %d vocab rows (Band 0 Latin+ASCII+CJK+Emoji=%d, MTP hot=%d -> 0.000 trunk KL across ALL UTF-8!)\n",
                            draft_vocab_size_, cfg_.vocab_size, draft_shortlist_band0_size_, mtp_w2_scan_rows(true));
            }
        } else {
            CHONK_CUDA_CHECK(cudaMemcpy(tmp_out, otv.data, otv.nbytes, cudaMemcpyHostToDevice));
        }

        if (opts_.draft_head == DraftHeadMode::Mxfp4) {
            d_draft_mxfp4_w_ = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 2)));
            d_draft_mxfp4_s_ = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 32)));
            size_t total_blocks = static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 32);
            quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_out, d_draft_mxfp4_w_, d_draft_mxfp4_s_, draft_vocab_size_, cfg_.dim);
        } else if (opts_.draft_head == DraftHeadMode::W2) {
            d_draft_w2_w_ = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 4)));
            d_draft_w2_sm_ = static_cast<__half2*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 64) * sizeof(__half2)));
            size_t total_groups = static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 64);
            quantize_bf16_to_w2_g64_kernel<<<static_cast<int>((total_groups + 7) / 8), 256, 0, stream_>>>(
                tmp_out, d_draft_w2_w_, d_draft_w2_sm_, draft_vocab_size_, cfg_.dim);
        } else if (opts_.draft_head == DraftHeadMode::Int4) {
            d_draft_int4_w_ = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 2)));
            d_draft_int4_sm_ = static_cast<__half2*>(gpu_alloc(static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 32) * sizeof(__half2)));
            size_t total_blocks = static_cast<size_t>(draft_vocab_size_) * (cfg_.dim / 32);
            quantize_bf16_to_int4_g32_mse_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256, 0, stream_>>>(
                tmp_out, d_draft_int4_w_, d_draft_int4_sm_, draft_vocab_size_, cfg_.dim);
        }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(tmp_out);
    }

    gdp_w_.resize(cfg_.num_gdp_layers);
    dsa_w_.resize(cfg_.num_dsa_layers);
    dense_w_.resize(cfg_.num_dense_mlp_layers);
    moe_w_.resize(cfg_.num_moe_layers);

    // Reusable 768 MiB host staging buffer for 16-thread bulk MoE slab copies (freed right after load!)
    std::vector<uint8_t> stage_buf;
    stage_buf.reserve(static_cast<size_t>(cfg_.moe.num_experts) *
                      static_cast<size_t>(cfg_.moe.expert_hidden_dim) *
                      static_cast<size_t>(cfg_.moe.expert_latent_dim / 2));

    // If loading offline WHT-64 MoE file with --free-mxfp4-prefill, pre-peek layer headers to skip redundant MXFP4 reads!
    std::unordered_set<int> wht64_file_layers;
    if (opts_.quant_moe == MoeQuantMode::Wht64File && !opts_.moe_wht64_file.empty() && !opts_.keep_mxfp4_prefill) {
        if (std::FILE* fp = std::fopen(opts_.moe_wht64_file.c_str(), "rb")) {
            MoeWht64FileHeader fh{};
            if (std::fread(&fh, sizeof(fh), 1, fp) == 1 && std::memcmp(fh.magic, kMoeWht64Magic, 8) == 0) {
                std::vector<MoeWht64LayerHeader> lhs(fh.num_layers);
                if (fh.num_layers > 0 && std::fread(lhs.data(), sizeof(MoeWht64LayerHeader), fh.num_layers, fp) == fh.num_layers) {
                    for (const auto& lh : lhs) wht64_file_layers.insert(lh.ckpt_layer_idx);
                }
            }
            std::fclose(fp);
        }
    }

    int dense_slot = 0;
    for (const auto& b : cfg_.blocks) {
        if (opts_.verbose && (b.block_idx % 8 == 0 || b.block_idx == static_cast<int>(cfg_.blocks.size()) - 1)) {
            std::printf("  Loading block %2d/%zu (layers.%d, %s) | GPU alloc=%.2f GiB...\n",
                        b.block_idx + 1, cfg_.blocks.size(), b.ckpt_layer_idx, block_kind_name(b.kind),
                        static_cast<double>(allocated_bytes_) / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }
        std::string lp = "layers." + std::to_string(b.ckpt_layer_idx);
        const bool skip_mxfp4 = (!opts_.keep_mxfp4_prefill) &&
                                (wht64_file_layers.count(b.ckpt_layer_idx) > 0 || wht64_file_layers.count(b.moe_slot) > 0);
        switch (b.kind) {
            case BlockKind::GDP:
                load_gdp_weights(st, b.ckpt_layer_idx, gdp_w_[b.gdp_slot]);
                break;
            case BlockKind::DENSE_MLP: {
                const bool is_last_dense = (dense_slot == cfg_.num_dense_mlp_layers - 1);
                WeightDType dense_dt = (is_last_dense && opts_.keep_last_dense_fp8) ? WeightDType::FP8 : opts_.quant_dense;
                // V9 KL-Budget Arbitrage: downgrade smooth early dense MLPs (L01, L03) to WHT16-NVFP4, keep L69/L71 FP8!
                if (opts_.v9_kl_arbitrage) {
                    dense_dt = (b.ckpt_layer_idx == 1 || b.ckpt_layer_idx == 3)
                        ? WeightDType::WHT16_NVFP4 : WeightDType::FP8;
                }
                auto& df = dense_w_[dense_slot++];
                df.ffn_norm = load_bf16(st, lp + ".ffn_norm.weight");
                load_wide_conn(st, lp + ".ffn_connection", df.conn);
                df.w1 = load_linear(st, lp + ".ffn.ffn.w1.weight", dense_dt, nullptr, true);
                df.w2 = load_linear(st, lp + ".ffn.ffn.w2.weight", dense_dt, nullptr, true, opts_.use_sparse_w2);
                break;
            }
            case BlockKind::DSA:
                load_dsa_weights(st, lp, true, dsa_w_[b.dsa_slot]);
                break;
            case BlockKind::SHORTCUT_MOE_DSA:
                load_dsa_weights(st, lp, true, dsa_w_[b.dsa_slot]);
                load_moe_weights(st, lp, true, moe_w_[b.moe_slot], stage_buf, skip_mxfp4, nullptr, b.ckpt_layer_idx);
                break;
            case BlockKind::SHORTCUT_MOE_GDP:
                load_gdp_weights(st, b.ckpt_layer_idx, gdp_w_[b.gdp_slot]);
                load_moe_weights(st, lp, true, moe_w_[b.moe_slot], stage_buf, skip_mxfp4, nullptr, b.ckpt_layer_idx);
                break;
            default:
                throw std::runtime_error("Unsupported standalone MoE block");
        }
    }

    if (opts_.verbose && opts_.use_mxfp4_s2) {
        int s2_layers = 0;
        for (const auto& m : moe_w_) {
            if (m.d_s1_s2_ptrs != nullptr) ++s2_layers;
        }
        if (s2_layers > 0) {
            const size_t E = static_cast<size_t>(cfg_.moe.num_experts);
            const size_t N_mid = static_cast<size_t>(cfg_.moe.expert_hidden_dim);
            const size_t K_lat = static_cast<size_t>(cfg_.moe.expert_latent_dim);
            const size_t per_layer = E * (N_mid * sizeof(uint64_t) + K_lat + K_lat * 32) +
                                     E * (sizeof(uint64_t*) + 2 * sizeof(uint8_t*));
            std::printf("  [MXFP4-S2] Packed %d trunk MoE layers (%.2f GiB VRAM -> 100%% bit-exact 2-bit relative UE8M0 scales!)\n",
                        s2_layers, static_cast<double>(per_layer * s2_layers) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    if (opts_.load_mtp && cfg_.mtp.enabled) {
        SafetensorsLoader patch_st;
        const SafetensorsLoader* patch_ptr = nullptr;
        if (!opts_.eagle3_mtp_patch.empty()) {
            patch_st.open(opts_.eagle3_mtp_patch);
            patch_ptr = &patch_st;
            if (opts_.verbose) {
                std::printf("  [EAGLE-3 MTP] Overlaying %zu tensors from %s (0.0000 trunk KL impact)\n",
                            patch_st.num_tensors(), opts_.eagle3_mtp_patch.c_str());
            }
        }
        if (opts_.verbose) std::printf("  Loading MTP-3 drafter (mtp_layers.0)...\n");
        mtp_w_.norm_e     = load_bf16(st, "mtp_norm_e.weight", patch_ptr);
        mtp_w_.norm_h     = load_bf16(st, "mtp_norm_h.weight", patch_ptr);
        mtp_w_.mtp_linear = load_linear(st, "mtp_linear.weight", opts_.quant_mtp, patch_ptr);
        mtp_w_.mtp_norm   = load_bf16(st, "mtp_norm.weight", patch_ptr);
        if ((patch_ptr != nullptr && patch_ptr->has("mtp_fc_3tap.weight")) || st.has("mtp_fc_3tap.weight")) {
            mtp_w_.fc_3tap = load_linear(st, "mtp_fc_3tap.weight", opts_.quant_mtp, patch_ptr);
            if (mtp_w_.fc_3tap.out_dim != cfg_.dim || mtp_w_.fc_3tap.in_dim != 3 * cfg_.dim) {
                throw std::runtime_error(
                    "mtp_fc_3tap.weight shape mismatch: expected [" + std::to_string(cfg_.dim) +
                    ", " + std::to_string(3 * cfg_.dim) + "], got [" +
                    std::to_string(mtp_w_.fc_3tap.out_dim) + ", " +
                    std::to_string(mtp_w_.fc_3tap.in_dim) + "]");
            }
            mtp_w_.has_3tap = true;
            if (opts_.verbose) {
                std::printf("  [EAGLE-3 3-Tap] Loaded mtp_fc_3tap.weight [%d x %d] (dtype=%d, taps={%d,%d,%d})\n",
                            mtp_w_.fc_3tap.out_dim, mtp_w_.fc_3tap.in_dim, static_cast<int>(mtp_w_.fc_3tap.dtype),
                            kEagle3Taps[0], kEagle3Taps[1], kEagle3Taps[2]);
            }
        }
        load_dsa_weights(st, "mtp_layers.0", false, mtp_w_.dsa, patch_ptr);
        const bool keep_mtp_exact = (opts_.quant_mtp == WeightDType::BF16 || opts_.quant_mtp == WeightDType::FP8);
        const bool skip_mtp_mxfp4 = (!keep_mtp_exact) && (opts_.mtp_moe_quant == MoeQuantMode::Mxfp4) &&
                                    (!opts_.keep_mxfp4_prefill) && (wht64_file_layers.count(-1) > 0);
        load_moe_weights(st, "mtp_layers.0", false, mtp_w_.moe, stage_buf, skip_mtp_mxfp4, patch_ptr);
        mtp_w_.loaded = true;
        if (patch_ptr != nullptr) {
            for (size_t s = 0; s < patch_st.num_shards(); ++s) patch_st.advise_dontneed_shard(static_cast<int>(s));
            patch_st.close();
        }
    }

    // Release staging buffer & evict any residual OS page cache across all 4 shards!
    stage_buf.clear();
    stage_buf.shrink_to_fit();
    for (size_t s = 0; s < st.num_shards(); ++s) st.advise_dontneed_shard(static_cast<int>(s));
    st.close();

    // Mode B: Load offline Hessian-LDLQ Bent-WHT-64 Q2_NL/Q3_NL MoE weights if specified!
    if (opts_.quant_moe == MoeQuantMode::Wht64File && !opts_.moe_wht64_file.empty()) {
        load_moe_wht64_file(opts_.moe_wht64_file);
    }
    // V5: Load offline Hessian-LDLQ Non-MoE (GDP/DSA/Shared/Dense/Latent) weights if specified!
    if (!opts_.nonmoe_wht64_file.empty()) {
        load_nonmoe_wht64_file(opts_.nonmoe_wht64_file);
    }

    // V6: Pre-pack all trunk dense LinearWeights into Blackwell NVFP4 (~1.86 GiB, ZERO prefill weight unpack!)
    if (opts_.use_nvfp4_prefill) {
        if (!nvfp4_prefill_ctx_) {
            auto* ctx = new CublasLtNvfp4Context();
            if (ctx->init()) {
                ctx->set_autotune_enabled(true);
                nvfp4_prefill_ctx_ = ctx;
            } else {
                delete ctx;
            }
        }
        if (nvfp4_prefill_ctx_) {
            auto* nv4 = static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_);
            size_t nv4_bytes = 0;
            int nv4_cnt = 0;
            auto pack_nvfp4_lw = [&](LinearWeight& lw) {
                if (lw.out_dim < 256 || (lw.out_dim & 15) != 0 || (lw.in_dim & 63) != 0) return;
                if (lw.out_dim > kNvfp4MaxN || lw.in_dim > kNvfp4MaxK) return;
                // V8: WHT16_NVFP4 already carries 128x4 swizzled s_ue4m3_swiz on its own w_e2m1 -> 0 duplicate VRAM!
                if (lw.dtype == WeightDType::WHT16_NVFP4) return;
                if (lw.nvfp4.w_e2m1 != nullptr) {
                    nv4_bytes += nvfp4_packed_alloc_bytes(lw.out_dim, lw.in_dim);
                    ++nv4_cnt;
                    return;
                }
                if      (lw.dtype == WeightDType::FP8)   nv4->pack_weight_mxfp8(lw.w_fp8, lw.s_ue8m0, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.dtype == WeightDType::W3)    nv4->pack_weight_w3_g32(lw.w_w3, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.dtype == WeightDType::INT4 && !lw.is_sym_int4) nv4->pack_weight_int4_g32(lw.w_int4, lw.sm_int4, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.dtype == WeightDType::MXFP4) nv4->pack_weight_mxfp4(lw.w_mxfp4, lw.s_ue8m0, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.dtype == WeightDType::Q3NL)  nv4->pack_weight_q3nl_g64(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.dtype == WeightDType::Q2NL)  nv4->pack_weight_q2nl_g64(lw.qnl_mag, lw.qnl_scale, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                else if (lw.w_bf16 != nullptr)           nv4->pack_weight_bf16(lw.w_bf16, lw.out_dim, lw.in_dim, lw.nvfp4, stream_);
                if (lw.nvfp4.w_e2m1 != nullptr) {
                    nv4_bytes += nvfp4_packed_alloc_bytes(lw.out_dim, lw.in_dim);
                    ++nv4_cnt;
                }
            };
            for (auto& g : gdp_w_) {
                pack_nvfp4_lw(g.wqkv_gate);
                pack_nvfp4_lw(g.wo);
            }
            for (auto& d : dsa_w_) {
                pack_nvfp4_lw(d.wqkv);
                pack_nvfp4_lw(d.wo);
                pack_nvfp4_lw(d.idx_wq_b);
            }
            for (auto& df : dense_w_) {
                pack_nvfp4_lw(df.w1);
                pack_nvfp4_lw(df.w2);
            }
            for (auto& m : moe_w_) {
                pack_nvfp4_lw(m.shared_w1);
                pack_nvfp4_lw(m.shared_w2);
                pack_nvfp4_lw(m.down_proj);
                pack_nvfp4_lw(m.up_proj);
            }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            allocated_bytes_ += nv4_bytes;
            if (opts_.verbose) {
                std::printf("  [NVFP4 Prefill] Pre-packed %d trunk dense projections (%.2f GiB VRAM -> 0 on-the-fly weight unpack!)\n",
                            nv4_cnt, static_cast<double>(nv4_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    // V9 Wave A1: Build Spectral Conformal W1 descriptors on GPU (< 0.3s total, auto-gated by var_r16 >= 0.58f!)
    if (opts_.w1_spectral_c > 0.0f && opts_.quant_moe == MoeQuantMode::Mxfp4 && !moe_w_.empty()) {
        auto t_sw0 = std::chrono::steady_clock::now();
        auto* sw = new SpectralW1EngineState();
        sw->layers.resize(moe_w_.size());
        CHONK_CUDA_CHECK(sw->scratch_main.allocate(8, cfg_.moe.num_experts_per_tok, cfg_.moe.expert_hidden_dim));
        CHONK_CUDA_CHECK(sw->scratch_moe.allocate(8, cfg_.moe.num_experts_per_tok, cfg_.moe.expert_hidden_dim));

        // Map moe_slot -> ckpt_layer_idx
        std::vector<int> moe_slot_to_ckpt(moe_w_.size(), -1);
        for (const auto& blk : cfg_.blocks) {
            if (blk.moe_slot >= 0 && static_cast<size_t>(blk.moe_slot) < moe_slot_to_ckpt.size()) {
                moe_slot_to_ckpt[blk.moe_slot] = blk.ckpt_layer_idx;
            }
        }

        // Optional SPW1H001 empirical H_w1 [768, 768] basis file (explicit --w1-spectral-hfile or auto-detect!)
        std::string hfile_used;
        std::unordered_map<int, std::vector<float>> h_w1_by_ckpt;
        auto try_load_hfile = [&](const std::string& p) -> bool {
            if (p.empty()) return false;
            std::ifstream ifs(p, std::ios::binary);
            if (!ifs) return false;
            char magic[8] = {};
            uint32_t nl = 0, kl = 0;
            ifs.read(magic, 8);
            ifs.read(reinterpret_cast<char*>(&nl), sizeof(uint32_t));
            ifs.read(reinterpret_cast<char*>(&kl), sizeof(uint32_t));
            if (!ifs || std::memcmp(magic, "SPW1H001", 8) != 0 || nl == 0 ||
                static_cast<int>(kl) != cfg_.moe.expert_latent_dim) {
                return false;
            }
            std::vector<int32_t> ckpt_ids(nl);
            ifs.read(reinterpret_cast<char*>(ckpt_ids.data()), static_cast<std::streamsize>(nl * sizeof(int32_t)));
            if (!ifs) return false;
            const size_t elems = static_cast<size_t>(kl) * static_cast<size_t>(kl);
            for (uint32_t i = 0; i < nl; ++i) {
                std::vector<float> mat(elems);
                ifs.read(reinterpret_cast<char*>(mat.data()), static_cast<std::streamsize>(elems * sizeof(float)));
                if (!ifs) return false;
                h_w1_by_ckpt[ckpt_ids[i]] = std::move(mat);
            }
            hfile_used = p;
            return true;
        };
        if (!opts_.w1_spectral_hfile.empty()) {
            if (!try_load_hfile(opts_.w1_spectral_hfile)) {
                throw std::runtime_error("Failed to load --w1-spectral-hfile: " + opts_.w1_spectral_hfile);
            }
        } else {
            const char* home_env = std::getenv("HOME");
            std::vector<std::string> candidates = {
                model_dir + "/spectral_w1_hw1_v9.bin",
                model_dir + "/../spectral_w1_hw1_v9.bin"
            };
            if (home_env && home_env[0] != '\0') {
                candidates.push_back(std::string(home_env) + "/nemochonk-lab/models/spectral_w1_hw1_v9.bin");
            }
            for (const auto& cp : candidates) {
                if (try_load_hfile(cp)) break;
            }
        }

        float* d_H_tmp = nullptr;
        const size_t h_elems = static_cast<size_t>(cfg_.moe.expert_latent_dim) * static_cast<size_t>(cfg_.moe.expert_latent_dim);
        if (!h_w1_by_ckpt.empty()) {
            CHONK_CUDA_CHECK(cudaMalloc(&d_H_tmp, h_elems * sizeof(float)));
        }

        int n_enabled = 0;
        int n_used_h = 0;
        size_t sw_bytes = 0;
        float min_v16 = 1.0f, max_v16 = 0.0f, sum_v16 = 0.0f;
        int n_built = 0;
        for (size_t m = 0; m < moe_w_.size(); ++m) {
            const auto& mw = moe_w_[m];
            // Auto-protect early MoE layers L05 & L07 (moe_slot 0..1) from spectral W1 pruning!
            if (m < 2) continue;
            if (mw.d_w1_ptrs == nullptr || mw.d_s1_ptrs == nullptr) continue;
            const uint8_t* wd_fp8 = mw.down_proj.is_fp8() ? mw.down_proj.w_fp8 : nullptr;
            const uint8_t* sd_fp8 = mw.down_proj.is_fp8() ? mw.down_proj.s_ue8m0 : nullptr;
            const __nv_bfloat16* wd_bf16 = (mw.down_proj.dtype == WeightDType::BF16) ? mw.down_proj.w_bf16 : nullptr;

            const float* d_H_opt = nullptr;
            auto it_h = h_w1_by_ckpt.find(moe_slot_to_ckpt[m]);
            if (d_H_tmp != nullptr && it_h != h_w1_by_ckpt.end()) {
                CHONK_CUDA_CHECK(cudaMemcpyAsync(d_H_tmp, it_h->second.data(), h_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
                d_H_opt = d_H_tmp;
                ++n_used_h;
            }
            if (!d_H_opt && !wd_fp8 && !wd_bf16) continue;
            CHONK_CUDA_CHECK(spark_v9::spectral_w1::build_spectral_w1_layer_gpu(
                sw->layers[m], mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_s1_s2_ptrs, mw.w1_alive_mask,
                wd_fp8, sd_fp8, wd_bf16,
                cfg_.moe.num_experts, cfg_.moe.expert_hidden_dim, cfg_.moe.expert_latent_dim, cfg_.dim,
                0.58f, opts_.w1_spectral_r1, false, d_H_opt, 6, stream_));
            const float v16 = sw->layers[m].var_captured_r16;
            min_v16 = std::min(min_v16, v16);
            max_v16 = std::max(max_v16, v16);
            sum_v16 += v16;
            ++n_built;
            if (sw->layers[m].enabled) {
                ++n_enabled;
                sw_bytes += sw->layers[m].vram_bytes();
            } else {
                // Free unused sketches on auto-protected early layers to save VRAM!
                sw->layers[m].free_device();
            }
        }
        if (d_H_tmp != nullptr) cudaFree(d_H_tmp);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        spectral_w1_state_ = sw;
        allocated_bytes_ += sw_bytes;
        if (opts_.verbose) {
            double sw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sw0).count();
            std::printf("  [SpectralW1] Built %d/%zu auto-gated MoE layers in %.1f ms (c=%.2f, tau=%.2f, r1=%d, H_w1=%d/%zu%s%s, var_r16=%.3f..%.3f avg=%.3f, %.2f GiB VRAM)\n",
                        n_enabled, moe_w_.size(), sw_ms, opts_.w1_spectral_c, opts_.w1_spectral_tau,
                        int(opts_.w1_spectral_r1), n_used_h, moe_w_.size(),
                        hfile_used.empty() ? "" : " from ", hfile_used.c_str(),
                        min_v16, max_v16, n_built ? (sum_v16 / n_built) : 0.0f,
                        static_cast<double>(sw_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // V9 Wave A4: Load optional L2-Pinned P-EAGLE-3 / AR-EAGLE-3 drafter (`--peagle3 <path.safetensors>`)
    if (!opts_.peagle3_path.empty()) {
        auto* pe = new chonk::peagle3_v9::PEagle3V9Engine();
        pe->load(opts_.peagle3_path, 4, stream_);
        peagle3_engine_ = pe;
        eagle3_capture_taps_ = true;
        allocated_bytes_ += pe->dram_bytes();
        if (opts_.verbose) {
            std::printf("  [PEagle3-V9] Loaded %s (arch=%s, d=%d, L=%d, B=%d, L2=%.2f MiB, DRAM=%.2f MiB)\n",
                        opts_.peagle3_path.c_str(),
                        (pe->config().arch == chonk::peagle3_v9::DraftArch::AREAGLE3_V9) ? "areagle3_v9" : "peagle3_v9",
                        pe->config().d_draft, pe->config().n_layers, pe->config().block_size,
                        static_cast<double>(pe->l2_slab_bytes()) / (1024.0 * 1024.0),
                        static_cast<double>(pe->dram_bytes()) / (1024.0 * 1024.0));
        }
    }

    // Initialize all graph key arrays to -1 cleanly!
    destroy_graphs();

    // Allocate kMaxBatchSlots independent GDP recurrent/conv state slots:
    //   - V9 (use_gdp_v8 && gdp_state_fp8): 6.094 MiB/slot contiguous FP8 E4M3 + FP16-scale slabs (4x less DRAM!)
    //   - V8 (use_gdp_v8 && !gdp_state_fp8): FP32 Deferred-Commit Ping-Pong Shadow + DeltaCache (ZERO S_ckpt!)
    //   - Legacy (!use_gdp_v8): S_ckpt on slots 0..15 (100% identical to v7!)
    const bool has_dflash = !opts_.dflash_dir.empty();
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8;
    if (use_fp8_s) {
        d_gdp_S_prefill_tmp_ = static_cast<float*>(gpu_alloc(24ULL * 64 * 128 * sizeof(float)));
    }
    auto alloc_fp8_slab = [&](GdpStateFp8Slab& slab) {
        slab.num_layers = cfg_.num_gdp_layers;
        slab.s_fp8   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(slab.num_layers) * GdpStateFp8Slab::layer_fp8_bytes()));
        slab.s_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(slab.num_layers) * GdpStateFp8Slab::layer_scale_bytes()));
    };
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        if (use_fp8_s) {
            alloc_fp8_slab(gdp_fp8_live_[s]);
            if (s < kMaxMtpBatchSlots) alloc_fp8_slab(gdp_fp8_shadow_[s]);
        }
        gdp_slots_[s].resize(cfg_.num_gdp_layers);
        for (auto& gs : gdp_slots_[s]) {
            if (!use_fp8_s) {
                gs.S = static_cast<float*>(gpu_alloc(24ULL * 64 * 128 * sizeof(float)));
            }
            gs.conv_q = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 128 * sizeof(__nv_bfloat16)));
            gs.conv_k = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16)));
            gs.conv_v = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16)));
            if (opts_.use_gdp_v8) {
                if (s < kMaxMtpBatchSlots) {
                    if (!use_fp8_s) {
                        gs.S_shadow = static_cast<float*>(gpu_alloc(24ULL * 64 * 128 * sizeof(float)));
                    }
                    gs.conv_q_shadow = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 128 * sizeof(__nv_bfloat16)));
                    gs.conv_k_shadow = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16)));
                    gs.conv_v_shadow = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16)));
                    const size_t t_cap = static_cast<size_t>((s < 4) ? kMaxVerifySlots : 8);
                    const size_t b_kpost = align256(t_cap * 24ULL * 3 * 128 * sizeof(float));
                    const size_t b_vpost = align256(t_cap * 24ULL * 3 * 64 * sizeof(__nv_bfloat16));
                    const size_t b_dec   = align256(t_cap * 24ULL * sizeof(float));
                    const size_t b_beta  = align256(t_cap * 24ULL * 3 * sizeof(float));
                    const size_t b_rq    = align256(t_cap * 24ULL * 128 * sizeof(__nv_bfloat16));
                    const size_t b_rk    = align256(t_cap * 24ULL * 3 * 128 * sizeof(__nv_bfloat16));
                    const size_t b_rv    = align256(t_cap * 24ULL * 3 * 64 * sizeof(__nv_bfloat16));
                    uint8_t* base = static_cast<uint8_t*>(gpu_alloc(b_kpost + b_vpost + b_dec + b_beta + b_rq + b_rk + b_rv));
                    gs.delta_cache_base = base;
                    size_t off = 0;
                    gs.delta_cache.k_post = reinterpret_cast<float*>(base + off); off += b_kpost;
                    gs.delta_cache.v_post = reinterpret_cast<__nv_bfloat16*>(base + off); off += b_vpost;
                    gs.delta_cache.decay  = reinterpret_cast<float*>(base + off); off += b_dec;
                    gs.delta_cache.beta   = reinterpret_cast<float*>(base + off); off += b_beta;
                    gs.delta_cache.q_post = nullptr;
                    gs.delta_cache.raw_q  = reinterpret_cast<__nv_bfloat16*>(base + off); off += b_rq;
                    gs.delta_cache.raw_k  = reinterpret_cast<__nv_bfloat16*>(base + off); off += b_rk;
                    gs.delta_cache.raw_v  = reinterpret_cast<__nv_bfloat16*>(base + off);
                }
            } else if (s < 16) {
                const size_t n_ckpts = static_cast<size_t>((s < 4) ? 16 : 9);
                gs.S_ckpt      = static_cast<float*>(gpu_alloc(n_ckpts * 24ULL * 64 * 128 * sizeof(float)));
                gs.conv_q_ckpt = static_cast<__nv_bfloat16*>(gpu_alloc(n_ckpts * 24ULL * 3 * 128 * sizeof(__nv_bfloat16)));
                gs.conv_k_ckpt = static_cast<__nv_bfloat16*>(gpu_alloc(n_ckpts * 24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16)));
                gs.conv_v_ckpt = static_cast<__nv_bfloat16*>(gpu_alloc(n_ckpts * 24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16)));
            }
        }
        slot_in_use_[s] = (s == 0);
        slot_seq_len_[s] = 0;
        slot_mtp_pos_[s] = 0;
        slot_pages_[s].clear();
    }
    if (has_dflash) {
        load_dflash2(opts_.dflash_dir);
    }
    // Build per-GDP-layer device pointer tables [kMaxBatchSlots] for zero-recapture batched CUDA Graphs!
    gdp_batch_ptrs_.resize(cfg_.num_gdp_layers);
    for (int l = 0; l < cfg_.num_gdp_layers; ++l) {
        auto& bp = gdp_batch_ptrs_[l];
        float* h_S[kMaxBatchSlots];
        __nv_bfloat16* h_cq[kMaxBatchSlots];
        __nv_bfloat16* h_ck[kMaxBatchSlots];
        __nv_bfloat16* h_cv[kMaxBatchSlots];
        float* h_S_ck[kMaxBatchSlots];
        __nv_bfloat16* h_cq_ck[kMaxBatchSlots];
        __nv_bfloat16* h_ck_ck[kMaxBatchSlots];
        __nv_bfloat16* h_cv_ck[kMaxBatchSlots];
        float* h_S_sh[kMaxBatchSlots];
        __nv_bfloat16* h_cq_sh[kMaxBatchSlots];
        __nv_bfloat16* h_ck_sh[kMaxBatchSlots];
        __nv_bfloat16* h_cv_sh[kMaxBatchSlots];
        GdpDeltaCache h_caches[kMaxBatchSlots];
        for (int s = 0; s < kMaxBatchSlots; ++s) {
            h_S[s]     = gdp_slots_[s][l].S;
            h_cq[s]    = gdp_slots_[s][l].conv_q;
            h_ck[s]    = gdp_slots_[s][l].conv_k;
            h_cv[s]    = gdp_slots_[s][l].conv_v;
            h_S_ck[s]  = gdp_slots_[s][l].S_ckpt;
            h_cq_ck[s] = gdp_slots_[s][l].conv_q_ckpt;
            h_ck_ck[s] = gdp_slots_[s][l].conv_k_ckpt;
            h_cv_ck[s] = gdp_slots_[s][l].conv_v_ckpt;
            h_S_sh[s]  = gdp_slots_[s][l].S_shadow ? gdp_slots_[s][l].S_shadow : gdp_slots_[s][l].S;
            h_cq_sh[s] = gdp_slots_[s][l].conv_q_shadow ? gdp_slots_[s][l].conv_q_shadow : gdp_slots_[s][l].conv_q;
            h_ck_sh[s] = gdp_slots_[s][l].conv_k_shadow ? gdp_slots_[s][l].conv_k_shadow : gdp_slots_[s][l].conv_k;
            h_cv_sh[s] = gdp_slots_[s][l].conv_v_shadow ? gdp_slots_[s][l].conv_v_shadow : gdp_slots_[s][l].conv_v;
            h_caches[s] = gdp_slots_[s][l].delta_cache;
        }
        bp.d_S         = static_cast<float**>(gpu_alloc(kMaxBatchSlots * sizeof(float*)));
        bp.d_cq        = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        bp.d_ck        = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        bp.d_cv        = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        bp.d_S_ckpt    = static_cast<float**>(gpu_alloc(kMaxBatchSlots * sizeof(float*)));
        bp.d_cq_ckpt   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        bp.d_ck_ckpt   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        bp.d_cv_ckpt   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S, h_S, sizeof(h_S), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cq, h_cq, sizeof(h_cq), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_ck, h_ck, sizeof(h_ck), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cv, h_cv, sizeof(h_cv), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_ckpt, h_S_ck, sizeof(h_S_ck), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cq_ckpt, h_cq_ck, sizeof(h_cq_ck), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_ck_ckpt, h_ck_ck, sizeof(h_ck_ck), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cv_ckpt, h_cv_ck, sizeof(h_cv_ck), cudaMemcpyHostToDevice));
        if (opts_.use_gdp_v8) {
            bp.d_S_shadow    = static_cast<float**>(gpu_alloc(kMaxBatchSlots * sizeof(float*)));
            bp.d_cq_shadow   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
            bp.d_ck_shadow   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
            bp.d_cv_shadow   = static_cast<__nv_bfloat16**>(gpu_alloc(kMaxBatchSlots * sizeof(__nv_bfloat16*)));
            bp.d_slot_caches = static_cast<GdpDeltaCache*>(gpu_alloc(kMaxBatchSlots * sizeof(GdpDeltaCache)));
            CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_shadow, h_S_sh, sizeof(h_S_sh), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cq_shadow, h_cq_sh, sizeof(h_cq_sh), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(bp.d_ck_shadow, h_ck_sh, sizeof(h_ck_sh), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(bp.d_cv_shadow, h_cv_sh, sizeof(h_cv_sh), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(bp.d_slot_caches, h_caches, sizeof(h_caches), cudaMemcpyHostToDevice));
            if (use_fp8_s) {
                uint8_t* h_S8[kMaxBatchSlots];
                __half*  h_Sc[kMaxBatchSlots];
                uint8_t* h_S8_sh[kMaxBatchSlots];
                __half*  h_Sc_sh[kMaxBatchSlots];
                for (int s = 0; s < kMaxBatchSlots; ++s) {
                    h_S8[s]    = gdp_fp8_live_[s].layer_fp8(l);
                    h_Sc[s]    = gdp_fp8_live_[s].layer_scale(l);
                    h_S8_sh[s] = (s < kMaxMtpBatchSlots) ? gdp_fp8_shadow_[s].layer_fp8(l) : h_S8[s];
                    h_Sc_sh[s] = (s < kMaxMtpBatchSlots) ? gdp_fp8_shadow_[s].layer_scale(l) : h_Sc[s];
                }
                bp.d_S_fp8        = static_cast<uint8_t**>(gpu_alloc(kMaxBatchSlots * sizeof(uint8_t*)));
                bp.d_S_sc         = static_cast<__half**>(gpu_alloc(kMaxBatchSlots * sizeof(__half*)));
                bp.d_S_fp8_shadow = static_cast<uint8_t**>(gpu_alloc(kMaxBatchSlots * sizeof(uint8_t*)));
                bp.d_S_sc_shadow  = static_cast<__half**>(gpu_alloc(kMaxBatchSlots * sizeof(__half*)));
                CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_fp8, h_S8, sizeof(h_S8), cudaMemcpyHostToDevice));
                CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_sc, h_Sc, sizeof(h_Sc), cudaMemcpyHostToDevice));
                CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_fp8_shadow, h_S8_sh, sizeof(h_S8_sh), cudaMemcpyHostToDevice));
                CHONK_CUDA_CHECK(cudaMemcpy(bp.d_S_sc_shadow, h_Sc_sh, sizeof(h_Sc_sh), cudaMemcpyHostToDevice));
            }
        }
    }

    // V9 1-Launch Batched GDP Commit staging buffers (max kMaxMtpBatchSlots * num_gdp_layers)
    if (opts_.use_gdp_v8 && cfg_.num_gdp_layers > 0) {
        const size_t max_bl = static_cast<size_t>(kMaxMtpBatchSlots) * static_cast<size_t>(cfg_.num_gdp_layers);
        if (use_fp8_s) {
            d_cgb_S8_dst_ = static_cast<uint8_t**>(gpu_alloc(max_bl * sizeof(uint8_t*)));
            d_cgb_Sc_dst_ = static_cast<__half**>(gpu_alloc(max_bl * sizeof(__half*)));
            d_cgb_S8_src_ = static_cast<const uint8_t**>(gpu_alloc(max_bl * sizeof(const uint8_t*)));
            d_cgb_Sc_src_ = static_cast<const __half**>(gpu_alloc(max_bl * sizeof(const __half*)));
        } else {
            d_cgb_S_dst_ = static_cast<float**>(gpu_alloc(max_bl * sizeof(float*)));
            d_cgb_S_src_ = static_cast<const float**>(gpu_alloc(max_bl * sizeof(const float*)));
        }
        d_cgb_cq_dst_ = static_cast<__nv_bfloat16**>(gpu_alloc(max_bl * sizeof(__nv_bfloat16*)));
        d_cgb_ck_dst_ = static_cast<__nv_bfloat16**>(gpu_alloc(max_bl * sizeof(__nv_bfloat16*)));
        d_cgb_cv_dst_ = static_cast<__nv_bfloat16**>(gpu_alloc(max_bl * sizeof(__nv_bfloat16*)));
        d_cgb_cq_src_ = static_cast<const __nv_bfloat16**>(gpu_alloc(max_bl * sizeof(const __nv_bfloat16*)));
        d_cgb_ck_src_ = static_cast<const __nv_bfloat16**>(gpu_alloc(max_bl * sizeof(const __nv_bfloat16*)));
        d_cgb_cv_src_ = static_cast<const __nv_bfloat16**>(gpu_alloc(max_bl * sizeof(const __nv_bfloat16*)));
        d_cgb_caches_ = static_cast<GdpDeltaCache*>(gpu_alloc(max_bl * sizeof(GdpDeltaCache)));
        d_cgb_n_steps_ = static_cast<int32_t*>(gpu_alloc(kMaxMtpBatchSlots * sizeof(int32_t)));
        d_cgb_paths_ = static_cast<uint32_t*>(gpu_alloc(kMaxMtpBatchSlots * sizeof(uint32_t)));
        d_cgb_copy_shadow_ = static_cast<uint8_t*>(gpu_alloc(kMaxMtpBatchSlots * sizeof(uint8_t)));
    }

    // Build per-slot 32-layer GDP rollback / V8 shadow-commit & catchup-replay pointer tables!
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        const int n_gdp = cfg_.num_gdp_layers;
        if (opts_.use_gdp_v8) {
            if (s >= kMaxMtpBatchSlots) continue;
            std::vector<float*> h_dst_S(n_gdp);
            std::vector<const float*> h_src_S(n_gdp), h_in_S(n_gdp);
            std::vector<__nv_bfloat16*> h_dst_cq(n_gdp), h_dst_ck(n_gdp), h_dst_cv(n_gdp);
            std::vector<const __nv_bfloat16*> h_src_cq(n_gdp), h_src_ck(n_gdp), h_src_cv(n_gdp);
            std::vector<const __nv_bfloat16*> h_in_cq(n_gdp), h_in_ck(n_gdp), h_in_cv(n_gdp);
            std::vector<GdpDeltaCache> h_lc(n_gdp);
            for (int l = 0; l < n_gdp; ++l) {
                h_dst_S[l]  = gdp_slots_[s][l].S;
                h_src_S[l]  = gdp_slots_[s][l].S_shadow;
                h_in_S[l]   = gdp_slots_[s][l].S;
                h_dst_cq[l] = gdp_slots_[s][l].conv_q;
                h_src_cq[l] = gdp_slots_[s][l].conv_q_shadow;
                h_in_cq[l]  = gdp_slots_[s][l].conv_q;
                h_dst_ck[l] = gdp_slots_[s][l].conv_k;
                h_src_ck[l] = gdp_slots_[s][l].conv_k_shadow;
                h_in_ck[l]  = gdp_slots_[s][l].conv_k;
                h_dst_cv[l] = gdp_slots_[s][l].conv_v;
                h_src_cv[l] = gdp_slots_[s][l].conv_v_shadow;
                h_in_cv[l]  = gdp_slots_[s][l].conv_v;
                h_lc[l]     = gdp_slots_[s][l].delta_cache;
            }
            auto& rb = gdp_rb_ptrs_[s];
            rb.d_dst_S  = static_cast<float**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(float*)));
            rb.d_src_S  = static_cast<const float**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const float*)));
            rb.d_dst_cq = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_cq = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_dst_ck = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_ck = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_dst_cv = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_cv = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_S_in   = static_cast<const float**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const float*)));
            rb.d_cq_in  = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_ck_in  = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_cv_in  = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_layer_caches = static_cast<GdpDeltaCache*>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(GdpDeltaCache)));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_S,  h_dst_S.data(),  static_cast<size_t>(n_gdp) * sizeof(float*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_S,  h_src_S.data(),  static_cast<size_t>(n_gdp) * sizeof(const float*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_cq, h_dst_cq.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_cq, h_src_cq.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_ck, h_dst_ck.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_ck, h_src_ck.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_cv, h_dst_cv.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_cv, h_src_cv.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_S_in,   h_in_S.data(),   static_cast<size_t>(n_gdp) * sizeof(const float*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_cq_in,  h_in_cq.data(),  static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_ck_in,  h_in_ck.data(),  static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_cv_in,  h_in_cv.data(),  static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_layer_caches, h_lc.data(), static_cast<size_t>(n_gdp) * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));
        } else if (s < 16) {
            std::vector<float*> h_dst_S(n_gdp);
            std::vector<const float*> h_src_S(n_gdp);
            std::vector<__nv_bfloat16*> h_dst_cq(n_gdp), h_dst_ck(n_gdp), h_dst_cv(n_gdp);
            std::vector<const __nv_bfloat16*> h_src_cq(n_gdp), h_src_ck(n_gdp), h_src_cv(n_gdp);
            for (int l = 0; l < n_gdp; ++l) {
                h_dst_S[l]  = gdp_slots_[s][l].S;
                h_src_S[l]  = gdp_slots_[s][l].S_ckpt;
                h_dst_cq[l] = gdp_slots_[s][l].conv_q;
                h_src_cq[l] = gdp_slots_[s][l].conv_q_ckpt;
                h_dst_ck[l] = gdp_slots_[s][l].conv_k;
                h_src_ck[l] = gdp_slots_[s][l].conv_k_ckpt;
                h_dst_cv[l] = gdp_slots_[s][l].conv_v;
                h_src_cv[l] = gdp_slots_[s][l].conv_v_ckpt;
            }
            auto& rb = gdp_rb_ptrs_[s];
            rb.d_dst_S  = static_cast<float**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(float*)));
            rb.d_src_S  = static_cast<const float**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const float*)));
            rb.d_dst_cq = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_cq = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_dst_ck = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_ck = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            rb.d_dst_cv = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*)));
            rb.d_src_cv = static_cast<const __nv_bfloat16**>(gpu_alloc(static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*)));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_S,  h_dst_S.data(),  static_cast<size_t>(n_gdp) * sizeof(float*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_S,  h_src_S.data(),  static_cast<size_t>(n_gdp) * sizeof(const float*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_cq, h_dst_cq.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_cq, h_src_cq.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_ck, h_dst_ck.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_ck, h_src_ck.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_dst_cv, h_dst_cv.data(), static_cast<size_t>(n_gdp) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
            CHONK_CUDA_CHECK(cudaMemcpy(rb.d_src_cv, h_src_cv.data(), static_cast<size_t>(n_gdp) * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
        }
    }

    // Auto-size Global Paged FP8/BF16 KV Pool (PAGE_SIZE = 64, supports up to 1M ctx / >5M KV tokens!)
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        free_vram = 32ULL << 30;
    }
    const size_t trunk_bytes_per_tok = static_cast<size_t>(cfg_.num_dsa_layers) * (
        (cfg_.dsa.fp8_kv_cache ? sizeof(Fp8KvRow528) : (512ULL * sizeof(__nv_bfloat16))) + 128ULL + sizeof(float));
    const bool mtp_use_fp8_kv = cfg_.mtp.dsa.fp8_kv_cache || opts_.mtp_fp8_kv;
    const size_t mtp_bytes_per_tok = mtp_w_.loaded
        ? ((mtp_use_fp8_kv ? sizeof(Fp8KvRow528) : (512ULL * sizeof(__nv_bfloat16))) + 128ULL + sizeof(float))
        : 0ULL;
    const size_t kv_bytes_per_tok = trunk_bytes_per_tok + mtp_bytes_per_tok;

    const size_t max_safe_toks = std::max<size_t>(
        static_cast<size_t>(opts_.max_seq_len),
        static_cast<size_t>((static_cast<double>(free_vram) * 0.45) / static_cast<double>(kv_bytes_per_tok)));
    int target_pool_toks = 0;
    if (opts_.kv_pool_tokens > 0) {
        target_pool_toks = std::max(opts_.kv_pool_tokens, opts_.max_seq_len);
    } else if (opts_.kv_pool_tokens < 0) {
        target_pool_toks = static_cast<int>(std::min<size_t>(5242880ULL, max_safe_toks));
    } else {
        size_t desired = std::max<size_t>(static_cast<size_t>(opts_.max_seq_len) * 4ULL, 131072ULL);
        target_pool_toks = static_cast<int>(std::min<size_t>(std::min<size_t>(desired, 5242880ULL), max_safe_toks));
    }
    total_kv_pages_ = std::max((target_pool_toks + kKvPageSize - 1) / kKvPageSize,
                               (opts_.max_seq_len + kKvPageSize - 1) / kKvPageSize);
    const size_t pool_tokens = static_cast<size_t>(total_kv_pages_) * kKvPageSize;
    max_pages_per_seq_ = (opts_.max_seq_len + kKvPageSize - 1) / kKvPageSize;

    // Allocate Global Paged DSA KV pools (Trunk: 528 B/tok FP8; MTP: FP8 or BF16) + FP8 Indexer K cache
    // V8: Demand-paged VmmSlab reserves contiguous VA upfront (CUDA Graph safe!) and commits 2 MiB granules on demand!
    const bool try_vmm = opts_.use_vmm_kv && VmmSlab::is_vmm_available(0);
    const size_t vmm_init_toks = std::min<size_t>(pool_tokens, 4096ULL);
    auto alloc_dsa_pool = [&](DsaLayerState& ds, bool use_fp8) {
        ds.fp8_kv = use_fp8;
        if (try_vmm && ds.fp8_kv) {
            const bool ok_kv = ds.kv_slab.reserve(pool_tokens * sizeof(Fp8KvRow528), VmmSlab::kDefaultGranuleBytes, vmm_init_toks * sizeof(Fp8KvRow528), 0);
            const bool ok_ik = ds.idx_k_slab.reserve(pool_tokens * 128ULL, VmmSlab::kDefaultGranuleBytes, vmm_init_toks * 128ULL, 0);
            const bool ok_is = ds.idx_s_slab.reserve(pool_tokens * sizeof(float), VmmSlab::kDefaultGranuleBytes, vmm_init_toks * sizeof(float), 0);
            if (ok_kv && ok_ik && ok_is) {
                ds.using_vmm = true;
                ds.kv_fp8      = ds.kv_slab.data_as<Fp8KvRow528>();
                ds.idx_k_fp8   = ds.idx_k_slab.data_as<uint8_t>();
                ds.idx_k_scale = ds.idx_s_slab.data_as<float>();
                allocated_bytes_ += ds.kv_slab.committed_bytes() + ds.idx_k_slab.committed_bytes() + ds.idx_s_slab.committed_bytes();
                return;
            }
            ds.kv_slab.release();
            ds.idx_k_slab.release();
            ds.idx_s_slab.release();
        }
        ds.using_vmm = false;
        if (ds.fp8_kv) {
            ds.kv_fp8 = static_cast<Fp8KvRow528*>(gpu_alloc(pool_tokens * sizeof(Fp8KvRow528)));
        } else {
            ds.k_bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(pool_tokens * 256 * sizeof(__nv_bfloat16)));
            ds.v_bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(pool_tokens * 256 * sizeof(__nv_bfloat16)));
        }
        ds.idx_k_fp8   = static_cast<uint8_t*>(gpu_alloc(pool_tokens * 128));
        ds.idx_k_scale = static_cast<float*>(gpu_alloc(pool_tokens * sizeof(float)));
    };
    dsa_state_.resize(cfg_.num_dsa_layers);
    for (auto& ds : dsa_state_) alloc_dsa_pool(ds, cfg_.dsa.fp8_kv_cache);
    if (mtp_w_.loaded) alloc_dsa_pool(mtp_dsa_state_, mtp_use_fp8_kv);
    max_allocated_page_id_ = try_vmm ? static_cast<int>(vmm_init_toks / kKvPageSize) - 1 : total_kv_pages_ - 1;

    d_page_tables_ = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(kMaxBatchSlots) * max_pages_per_seq_ * sizeof(int32_t)));
    CHONK_CUDA_CHECK(cudaMemset(d_page_tables_, 0, static_cast<size_t>(kMaxBatchSlots) * max_pages_per_seq_ * sizeof(int32_t)));
    d_slot_verify_hidden_ = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(kMaxBatchSlots) * kMaxVerifySlots * cfg_.dim * sizeof(__nv_bfloat16)));
    CHONK_CUDA_CHECK(cudaMemset(d_slot_verify_hidden_, 0, static_cast<size_t>(kMaxBatchSlots) * kMaxVerifySlots * cfg_.dim * sizeof(__nv_bfloat16)));
    if (mtp_w_.has_3tap) {
        const size_t tap_pool_bytes = static_cast<size_t>(kMaxBatchSlots) * kMaxVerifySlots * 3 * cfg_.dim * sizeof(__nv_bfloat16);
        d_slot_verify_taps_ = static_cast<__nv_bfloat16*>(gpu_alloc(tap_pool_bytes));
        CHONK_CUDA_CHECK(cudaMemset(d_slot_verify_taps_, 0, tap_pool_bytes));
    }

    // Populate free page stack in reverse so slot 0 cold prefills pop identity pages 0, 1, 2...
    free_kv_pages_.resize(total_kv_pages_);
    for (int i = 0; i < total_kv_pages_; ++i) free_kv_pages_[i] = total_kv_pages_ - 1 - i;
    kv_page_refcnt_.assign(total_kv_pages_, 0);
    used_kv_pages_ = 0;

    // 32-Slot Radix/GDP Prefix Cache is lazy-allocated on demand in ensure_prefix_slot_allocated()!
    for (int s = 0; s < kMaxPrefixSlots; ++s) prefix_snap_[s] = PrefixSnapshot{};
    prefix_lru_tick_ = 0;
    last_restored_slot_ = 0;

    ensure_scratch(64);
    ensure_hidden_capacity(512);
    for (int s = 0; s < kMaxBatchSlots; ++s) reset_slot(s);
    slot_in_use_[0] = true;

    // Warm up cuBLAS Tensor Core kernels ONCE at load time (eliminates ~165 ms cold lazy-init penalty on first prefill!)
    if (cublas_handle_ != nullptr && d_normed_ != nullptr && d_mix_out_ != nullptr) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(static_cast<cublasHandle_t>(cublas_handle_), CUBLAS_OP_T, CUBLAS_OP_N,
                     32, 16, 32, &alpha,
                     d_normed_, CUDA_R_16BF, 32,
                     d_normed_, CUDA_R_16BF, 32,
                     &beta, d_mix_out_, CUDA_R_16BF, 32,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    if (opts_.verbose) {
        std::printf("[NemoChonkEngine] Loaded in %.2f s | GPU=%.2f GiB | KV Pool=%d tok (%d pages x 64, %.2f GiB) | max_seq=%d | prefix_slots=%d | gdp=%d sh=%d lat=%d lm=%d draft=%d(%d)\n",
                    sec, static_cast<double>(allocated_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    total_kv_pages_ * kKvPageSize, total_kv_pages_,
                    static_cast<double>(pool_tokens * kv_bytes_per_tok) / (1024.0 * 1024.0 * 1024.0),
                    opts_.max_seq_len, opts_.prefix_cache_slots,
                    int(opts_.quant_gdp), int(opts_.quant_shared), int(opts_.quant_latent),
                    int(opts_.quant_lm_head), int(opts_.draft_head), draft_vocab_size_);
    }
}

void NemoChonkEngine::ensure_hidden_capacity(int total_T) {
    const bool need_e3_taps = (mtp_w_.has_3tap || eagle3_capture_taps_);
    if (d_final_hidden_ != nullptr && total_T <= hidden_cap_tokens_ &&
        (!need_e3_taps || d_eagle3_taps_ != nullptr)) return;
    destroy_graphs();
    if (d_final_hidden_) { cudaFree(d_final_hidden_); d_final_hidden_ = nullptr; }
    if (d_eagle3_taps_) { cudaFree(d_eagle3_taps_); d_eagle3_taps_ = nullptr; }
    if (d_mtp_h_out_) { cudaFree(d_mtp_h_out_); d_mtp_h_out_ = nullptr; }
    hidden_cap_tokens_ = std::max(total_T, 512);
    const size_t bytes = static_cast<size_t>(hidden_cap_tokens_) * cfg_.dim * sizeof(__nv_bfloat16);
    CHONK_CUDA_CHECK(cudaMalloc(&d_final_hidden_, bytes));
    CHONK_CUDA_CHECK(cudaMalloc(&d_mtp_h_out_, bytes));
    if (need_e3_taps) {
        CHONK_CUDA_CHECK(cudaMalloc(&d_eagle3_taps_, bytes * 3));
    }
}

void NemoChonkEngine::ensure_prefill_w_buf() {
    if (d_prefill_w_bf16_ != nullptr) return;
    CHONK_CUDA_CHECK(cudaMalloc(&d_prefill_w_bf16_, kPrefillWMaxElems * sizeof(__nv_bfloat16)));
}

void NemoChonkEngine::ensure_prefill_s2_col_tmp() {
    if (d_prefill_s2_col_tmp_ != nullptr) return;
    const size_t bytes = static_cast<size_t>(cfg_.moe.num_experts) *
                         static_cast<size_t>(cfg_.moe.expert_hidden_dim >> 5) *
                         static_cast<size_t>(cfg_.moe.expert_latent_dim);
    CHONK_CUDA_CHECK(cudaMalloc(&d_prefill_s2_col_tmp_, bytes));
}

void NemoChonkEngine::ensure_scratch(int T) {
    const int eff_chunk = effective_prefill_chunk();
    int req = std::min(T, eff_chunk);
    if (d_streams_ != nullptr && req <= max_batch_tokens_) return;
    free_scratch();
    // Round up to multiple of 16 (clamped to eff_chunk) so QMMA/NVFP4 M_pad padding never overflows Y!
    int rounded = (std::max(req, 64) + 15) & ~15;
    max_batch_tokens_ = std::min(rounded, eff_chunk);
    const size_t B = static_cast<size_t>(max_batch_tokens_);
    const size_t B_gdp = std::min<size_t>(B, 4096ULL); // 2 x 4096 GDP sub-passes keep d_gdp_qkvz_ at 144 MiB!
    const size_t D = static_cast<size_t>(cfg_.dim);

    auto alloc_t = [&](auto*& p, size_t n) {
        CHONK_CUDA_CHECK(cudaMalloc(&p, n * sizeof(*p)));
    };
    alloc_t(d_token_ids_, B);
    alloc_t(d_kv_pos_, 1);
    alloc_t(d_mtp_pos_, 1);
    alloc_t(d_mtp_sync_toks_, kMaxVerifySlots);
    alloc_t(d_verify_toks_, kMaxVerifySlots);
    alloc_t(d_target_toks_, kMaxVerifySlots);
    alloc_t(d_fp8_x_h_, B * cfg_.hidden_dim);
    alloc_t(d_int4_gsum_, B * (cfg_.hidden_dim / 32));
    alloc_t(d_fp8_x_h_moe_, static_cast<size_t>(kMaxBatchSlots) * cfg_.hidden_dim);
    alloc_t(d_int4_gsum_moe_, static_cast<size_t>(kMaxBatchSlots) * (cfg_.hidden_dim / 32));
    alloc_t(d_moe_w2_tmp_, 50ULL * 5 * 768);
    alloc_t(d_mtp_h_in_, B * D);
    alloc_t(d_mtp_h_alt_, D);
    alloc_t(d_streams_, B * 3 * D);
    alloc_t(d_normed_, B * D);
    alloc_t(d_sc_normed_, B * D);
    alloc_t(d_mix_out_, B * D);
    alloc_t(d_ffn_mid_, B * cfg_.hidden_dim);
    alloc_t(d_ffn_out_, B * D);
    alloc_t(d_routed_out_, B * D);

    alloc_t(d_gdp_qkvz_, B_gdp * 18432);
    alloc_t(d_gdp_ab_, B_gdp * 96);
    alloc_t(d_gdp_y_, B_gdp * 1536);

    alloc_t(d_dsa_qkv_, B * 4608);
    alloc_t(d_dsa_q_, B * 4096);
    alloc_t(d_dsa_k_, B * 256);
    alloc_t(d_dsa_v_, B * 256);
    alloc_t(d_dsa_o_, B * 4096);
    CHONK_CUDA_CHECK(cudaMemset(d_dsa_o_, 0, B * 4096 * sizeof(__nv_bfloat16)));
    alloc_t(d_idx_qin_, B * 3072);
    alloc_t(d_idx_q_, B * 512);
    alloc_t(d_idx_k_raw_, B * 128);
    alloc_t(d_idx_k_, B * 128);
    alloc_t(d_idx_w_, B * 4);
    alloc_t(d_idx_q_fp8_, B * 512);
    alloc_t(d_idx_w_tilde_, B * 4);
    alloc_t(d_idx_scores_, std::min<size_t>(B, kIdxScoreTile) * static_cast<size_t>(opts_.max_seq_len));
    alloc_t(d_idx_topk_, B * 2048);
    alloc_t(d_idx_topk_len_, B);

    alloc_t(d_router_logits_, B * 512);
    alloc_t(d_topk_ids_, B * 10);
    alloc_t(d_topk_w_, B * 10);
    alloc_t(d_lat_in_bf16_, B * 768);
    alloc_t(d_lat_in_f32_, B * 768);
    alloc_t(d_lat_in_h_, B * 768);
    alloc_t(d_moe_h_mid_, 16ULL * 10 * 4096); // FP32 fallback only used for T<=16!
    alloc_t(d_moe_h_mid_h_, 64ULL * 10 * 4096); // FP16 used for T<=64 v8 sparse decode!
    alloc_t(d_lat_out_f32_, B * 768);
    alloc_t(d_lat_out_bf16_, B * 768);
    alloc_t(d_lat_normed_, B * 768);
    alloc_t(d_moe_num_unique_, 1);
    alloc_t(d_moe_unique_exp_, 512);
    alloc_t(d_moe_unique_mask_, 80);
    alloc_t(d_moe_unique_slot_, 80 * 8);
    alloc_t(d_moe_unique_rw_, 80 * 8);
    alloc_t(d_moe_gate_done_cnt_, 2);
    CHONK_CUDA_CHECK(cudaMemset(d_moe_gate_done_cnt_, 0, 2 * sizeof(int32_t)));
    alloc_t(d_morph_mode_, 1);
    alloc_t(d_morph_packed_parents_, 1);
    alloc_t(d_morph_packed_anc_masks_, 1);
    alloc_t(d_morph_top4_toks_, 4);
    alloc_t(d_while_p_cum_, 1);
    alloc_t(d_while_step_idx_, 1);
    alloc_t(d_while_actual_k_, 1);
    alloc_t(d_tree_n_steps_out_, 1);
    alloc_t(d_tree_path_out_, 1);
    alloc_t(d_draft_saved_probs_b0_, 512);
    alloc_t(d_peagle3_ctx_len_, 1);
    alloc_t(d_peagle3_min_prob_, 1);
    alloc_t(d_peagle3_run_p2_, 1);
    alloc_t(d_peagle3_h_out_, 8 * D);
    alloc_t(d_moe_u_cnt_, 512);
    alloc_t(d_moe_u_toks_, 512 * 64);
    alloc_t(d_moe_u_slots_, 512 * 64);
    alloc_t(d_moe_u_rws_, 512 * 64);
    alloc_t(d_batch_slots_, kMaxBatchSlots);
    alloc_t(d_batch_kv_pos_, kMaxBatchSlots);
    alloc_t(d_batch_mtp_pos_, kMaxBatchSlots);
    alloc_t(d_batch_sync_len_, kMaxBatchSlots);
    alloc_t(d_batch_sync_toks_, kMaxBatchSlots);
    alloc_t(d_batch_verify_toks_, kMaxMtpBatchSlots * 4);
    alloc_t(d_batch_target_toks_, kMaxBatchSlots);
    alloc_t(d_batch_bias_tok_, kMaxBatchSlots);
    alloc_t(d_batch_bias_val_, kMaxBatchSlots);
    alloc_t(d_img_positions_, kMaxVisionImgTokens);
    alloc_t(d_batch_sync_h_in_, static_cast<size_t>(kMaxBatchSlots) * D);
    alloc_t(d_moe_pf_offsets_, 513);
    alloc_t(d_moe_pf_toks_, B * 10);
    alloc_t(d_moe_pf_slots_, B * 10);
    alloc_t(d_moe_pf_weights_, B * 10);
    alloc_t(d_moe_a_fp8_, B * 768);
    alloc_t(d_moe_sa_, B * 24);
    alloc_t(d_moe_h_fp8_, B * 10 * 4096);
    alloc_t(d_moe_sh_, B * 10 * 128);
    // V8 prefill / sparse / DSA / Leviathan scratch
    const size_t max_tiles_v8 = static_cast<size_t>(cfg_.moe.num_experts) + (B * 10 + 127ULL) / 128ULL;
    CHONK_CUDA_CHECK(cudaMalloc(&d_moe_pf_tiles_v8_, max_tiles_v8 * sizeof(MoeTileMetaV8)));
    alloc_t(d_moe_pf_num_tiles_v8_, 1);
    alloc_t(d_moe_pf_k128_mask_, max_tiles_v8);
    alloc_t(d_moe_a_fp4_lo_, B * 384);
    alloc_t(d_moe_sa_lo_, B * 24);
    alloc_t(d_qmma_x_e4m3_, B * cfg_.hidden_dim);
    alloc_t(d_qmma_x_sf_T_, (cfg_.hidden_dim / 128) * B);
    alloc_t(d_qmma_w_sf_T_, (cfg_.hidden_dim / 128) * 18432ULL);
    alloc_t(d_x_wht_bf16_, B * cfg_.hidden_dim);
    alloc_t(d_ffn_out_f32_, static_cast<size_t>(kMaxBatchSlots) * D);
    alloc_t(d_dsa_seq_lens_, kMaxBatchSlots);
    alloc_t(d_dsa_row_slots_, kMaxBatchSlots);
    CHONK_CUDA_CHECK(cudaMalloc(&d_leviathan_res_, sizeof(LeviathanResult)));
    alloc_t(d_lev_draft_toks_, kMaxVerifySlots);
    alloc_t(d_draft_gsum_, static_cast<size_t>(kMaxBatchSlots) * 64);
    alloc_t(d_draft_tmp_v1_, static_cast<size_t>(kMaxBatchSlots) * 32 * 256);
    alloc_t(d_draft_tmp_i1_, static_cast<size_t>(kMaxBatchSlots) * 32 * 256);
    alloc_t(d_draft_tmp_v2_, static_cast<size_t>(kMaxBatchSlots) * 32 * 256);
    alloc_t(d_draft_tmp_i2_, static_cast<size_t>(kMaxBatchSlots) * 32 * 256);
    alloc_t(d_draft_cands_, static_cast<size_t>(kMaxBatchSlots) * 512);
    alloc_t(d_sample_vals_, static_cast<size_t>(kMaxBatchSlots) * 512);
    CHONK_CUDA_CHECK(cudaMalloc(&d_draft_sample_params_, sizeof(DraftSampleParamsGpu)));
    CHONK_CUDA_CHECK(cudaMalloc(&d_draft_conf_, sizeof(DraftConfOut)));
    CHONK_CUDA_CHECK(cudaHostAlloc(&h_draft_conf_pinned_, sizeof(DraftConfOut), cudaHostAllocDefault));
    alloc_t(d_draft_rescore_vals_, 512);
    alloc_t(d_draft_saved_ids_, 6ULL * 512);
    alloc_t(d_draft_saved_probs_, 6ULL * 512);

    alloc_t(d_mtp_emb_, B * D);
    alloc_t(d_mtp_fused_, B * 2 * D);
    alloc_t(d_mtp_res_, B * D);
    if (mtp_w_.has_3tap) {
        alloc_t(d_batch_sync_taps_in_, static_cast<size_t>(kMaxBatchSlots) * 3 * D);
        alloc_t(d_mtp_3tap_cat_, B * 3 * D);
        alloc_t(d_mtp_3tap_out_, B * D);
    }
    // Reserve logits for up to kMaxBatchSlots (64) verified/batched tokens!
    alloc_t(d_logits_, static_cast<size_t>(kMaxBatchSlots) * cfg_.vocab_size);
    alloc_t(d_h_seg_norms_, static_cast<size_t>(kMaxBatchSlots) * 16);
    alloc_t(d_cs_best_, kMaxBatchSlots);

    // Pin L2-resident 750 KiB zero-atomic MoE W2 scratch buffer (d_moe_w2_tmp_) in GB10's 24 MiB L2!
    if (stream_ != nullptr && d_moe_w2_tmp_ != nullptr) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = static_cast<void*>(d_moe_w2_tmp_);
        attr.accessPolicyWindow.num_bytes = 50ULL * 5 * 768 * sizeof(float);
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        if (gdp_stream_ != nullptr) {
            cudaStreamSetAttribute(gdp_stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        cudaGetLastError(); // soft non-fatal if unsupported
    }
}

// ============================================================================
// Paged FP8/BF16 KV Pool Allocator + Ref-Counted Copy-on-Write + Slot Lifecycle
// ============================================================================

void NemoChonkEngine::ensure_kv_pool_vmm_committed(int pid) {
    if (!opts_.use_vmm_kv || pid <= max_allocated_page_id_) return;
    const size_t need_toks = static_cast<size_t>(pid + 1) * kKvPageSize;
    auto commit_one = [&](DsaLayerState& ds) {
        if (!ds.using_vmm) return;
        if (!ds.kv_slab.ensure_committed(need_toks * sizeof(Fp8KvRow528), stream_) ||
            !ds.idx_k_slab.ensure_committed(need_toks * 128ULL, stream_) ||
            !ds.idx_s_slab.ensure_committed(need_toks * sizeof(float), stream_)) {
            throw std::runtime_error("VmmSlab::ensure_committed failed while growing paged KV pool");
        }
    };
    for (auto& ds : dsa_state_) commit_one(ds);
    if (mtp_w_.loaded) commit_one(mtp_dsa_state_);
    max_allocated_page_id_ = pid;
}

int32_t NemoChonkEngine::alloc_kv_page() {
    if (free_kv_pages_.empty()) {
        // Evict oldest prefix cache snapshot to reclaim pages before failing!
        int oldest = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int s = 0; s < kMaxPrefixSlots; ++s) {
            if (!prefix_snap_[s].page_ids.empty() && prefix_snap_[s].last_used_tick < best_tick) {
                best_tick = prefix_snap_[s].last_used_tick;
                oldest = s;
            }
        }
        if (oldest >= 0) {
            release_prefix_slot_pages(oldest);
            prefix_snap_[oldest].tokens.clear();
            prefix_snap_[oldest].mtp_valid = false;
        }
        if (free_kv_pages_.empty()) {
            throw std::runtime_error("Paged KV pool exhausted (increase --kv-tokens or reduce concurrency)");
        }
    }
    int32_t pid = free_kv_pages_.back();
    free_kv_pages_.pop_back();
    ensure_kv_pool_vmm_committed(pid);
    kv_page_refcnt_[pid] = 1;
    ++used_kv_pages_;
    return pid;
}

void NemoChonkEngine::retain_kv_page(int32_t pid) {
    if (pid < 0 || pid >= total_kv_pages_) return;
    if (kv_page_refcnt_[pid] == 0) ++used_kv_pages_;
    ++kv_page_refcnt_[pid];
}

void NemoChonkEngine::release_kv_page(int32_t pid) {
    if (pid < 0 || pid >= total_kv_pages_) return;
    if (kv_page_refcnt_[pid] <= 0) return;
    --kv_page_refcnt_[pid];
    if (kv_page_refcnt_[pid] == 0) {
        free_kv_pages_.push_back(pid);
        --used_kv_pages_;
    }
}

void NemoChonkEngine::copy_kv_page_device(int32_t dst_pid, int32_t src_pid, int n_tokens) {
    if (n_tokens <= 0 || dst_pid == src_pid) return;
    n_tokens = std::min(n_tokens, kKvPageSize);
    const size_t dst_off = static_cast<size_t>(dst_pid) * kKvPageSize;
    const size_t src_off = static_cast<size_t>(src_pid) * kKvPageSize;
    for (auto& ds : dsa_state_) {
        if (ds.fp8_kv) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ds.kv_fp8 + dst_off, ds.kv_fp8 + src_off,
                static_cast<size_t>(n_tokens) * sizeof(Fp8KvRow528), cudaMemcpyDeviceToDevice, stream_));
        } else {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ds.k_bf16 + dst_off * 256, ds.k_bf16 + src_off * 256,
                static_cast<size_t>(n_tokens) * 256 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ds.v_bf16 + dst_off * 256, ds.v_bf16 + src_off * 256,
                static_cast<size_t>(n_tokens) * 256 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            ds.idx_k_fp8 + dst_off * 128, ds.idx_k_fp8 + src_off * 128,
            static_cast<size_t>(n_tokens) * 128, cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            ds.idx_k_scale + dst_off, ds.idx_k_scale + src_off,
            static_cast<size_t>(n_tokens) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }
    if (mtp_w_.loaded) {
        if (mtp_dsa_state_.fp8_kv) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                mtp_dsa_state_.kv_fp8 + dst_off, mtp_dsa_state_.kv_fp8 + src_off,
                static_cast<size_t>(n_tokens) * sizeof(Fp8KvRow528), cudaMemcpyDeviceToDevice, stream_));
        } else {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                mtp_dsa_state_.k_bf16 + dst_off * 256, mtp_dsa_state_.k_bf16 + src_off * 256,
                static_cast<size_t>(n_tokens) * 256 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                mtp_dsa_state_.v_bf16 + dst_off * 256, mtp_dsa_state_.v_bf16 + src_off * 256,
                static_cast<size_t>(n_tokens) * 256 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_dsa_state_.idx_k_fp8 + dst_off * 128, mtp_dsa_state_.idx_k_fp8 + src_off * 128,
            static_cast<size_t>(n_tokens) * 128, cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_dsa_state_.idx_k_scale + dst_off, mtp_dsa_state_.idx_k_scale + src_off,
            static_cast<size_t>(n_tokens) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }
}

void NemoChonkEngine::sync_slot_page_table_to_gpu(int slot) {
    if (slot < 0 || slot >= kMaxBatchSlots) return;
    if (slot_pages_[slot].empty()) return;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(
        d_page_tables_ + static_cast<size_t>(slot) * max_pages_per_seq_,
        slot_pages_[slot].data(),
        slot_pages_[slot].size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_));
}

bool NemoChonkEngine::is_slot_identity_paged(int slot, int n_tokens) const {
    if (slot < 0 || slot >= kMaxBatchSlots) return false;
    const int need_pages = (n_tokens + kKvPageSize - 1) / kKvPageSize;
    if (static_cast<int>(slot_pages_[slot].size()) < need_pages) return false;
    for (int p = 0; p < need_pages; ++p) {
        if (slot_pages_[slot][p] != p) return false;
    }
    return true;
}

void NemoChonkEngine::ensure_slot_pages(int slot, int write_start, int write_end) {
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    if (write_end > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
    const int need_pages = (write_end + kKvPageSize - 1) / kKvPageSize;
    if (need_pages <= 0) return;

    bool changed = false;
    // Copy-on-Write any existing shared page (refcnt > 1) that falls inside [write_start, write_end)!
    if (write_start >= 0 && write_start < write_end) {
        const int p0 = write_start / kKvPageSize;
        const int p1 = std::min(need_pages, static_cast<int>(slot_pages_[slot].size()));
        for (int p = p0; p < p1; ++p) {
            int32_t old_pid = slot_pages_[slot][p];
            if (old_pid >= 0 && kv_page_refcnt_[old_pid] > 1) {
                int32_t new_pid = alloc_kv_page();
                copy_kv_page_device(new_pid, old_pid, kKvPageSize);
                release_kv_page(old_pid);
                slot_pages_[slot][p] = new_pid;
                changed = true;
            }
        }
    }
    while (static_cast<int>(slot_pages_[slot].size()) < need_pages) {
        slot_pages_[slot].push_back(alloc_kv_page());
        changed = true;
    }
    if (changed) sync_slot_page_table_to_gpu(slot);
}

int NemoChonkEngine::alloc_slot() {
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        if (!slot_in_use_[s]) {
            slot_in_use_[s] = true;
            reset_slot(s);
            return s;
        }
    }
    return -1;
}

void NemoChonkEngine::free_slot(int slot) {
    if (slot < 0 || slot >= kMaxBatchSlots) return;
    reset_slot(slot);
    slot_in_use_[slot] = false;
}

void NemoChonkEngine::reset_slot(int slot, bool sync) {
    if (slot < 0 || slot >= kMaxBatchSlots) return;
    for (int32_t pid : slot_pages_[slot]) release_kv_page(pid);
    slot_pages_[slot].clear();
    if (used_kv_pages_ == 0 && total_kv_pages_ > 0) {
        // Re-order free stack so fresh cold prefills get exact identity pages 0, 1, 2...
        free_kv_pages_.resize(total_kv_pages_);
        for (int i = 0; i < total_kv_pages_; ++i) free_kv_pages_[i] = total_kv_pages_ - 1 - i;
    }
    if (opts_.use_gdp_v8 && opts_.gdp_state_fp8 && gdp_fp8_live_[slot].s_fp8 != nullptr) {
        const size_t L = static_cast<size_t>(gdp_fp8_live_[slot].num_layers);
        CHONK_CUDA_CHECK(cudaMemsetAsync(gdp_fp8_live_[slot].s_fp8, 0, L * GdpStateFp8Slab::layer_fp8_bytes(), stream_));
        CHONK_CUDA_CHECK(cudaMemsetAsync(gdp_fp8_live_[slot].s_scale, 0, L * GdpStateFp8Slab::layer_scale_bytes(), stream_));
    }
    for (auto& gs : gdp_slots_[slot]) {
        if (gs.S != nullptr) {
            CHONK_CUDA_CHECK(cudaMemsetAsync(gs.S, 0, 24ULL * 64 * 128 * sizeof(float), stream_));
        }
        CHONK_CUDA_CHECK(cudaMemsetAsync(gs.conv_q, 0, 24ULL * 3 * 128 * sizeof(__nv_bfloat16), stream_));
        CHONK_CUDA_CHECK(cudaMemsetAsync(gs.conv_k, 0, 24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), stream_));
        CHONK_CUDA_CHECK(cudaMemsetAsync(gs.conv_v, 0, 24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), stream_));
    }
    slot_seq_len_[slot] = 0;
    slot_mtp_pos_[slot] = 0;
    if (slot == 0) seq_len_ = 0;
    if (sync) {
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void NemoChonkEngine::reset_state() {
    reset_slot(0);
}

int NemoChonkEngine::slot_seq_len(int slot) const {
    return (slot >= 0 && slot < kMaxBatchSlots) ? slot_seq_len_[slot] : 0;
}

int NemoChonkEngine::slot_mtp_pos(int slot) const {
    return (slot >= 0 && slot < kMaxBatchSlots) ? slot_mtp_pos_[slot] : 0;
}

int NemoChonkEngine::prefix_cache_count() const {
    int c = 0;
    for (int s = 0; s < kMaxPrefixSlots; ++s) {
        if (!prefix_snap_[s].tokens.empty()) ++c;
    }
    return c;
}

const __nv_bfloat16* NemoChonkEngine::slot_last_hidden(int slot) const {
    if (slot < 0 || slot >= kMaxBatchSlots || d_slot_verify_hidden_ == nullptr) return nullptr;
    return d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * cfg_.dim;
}

void NemoChonkEngine::rollback_gdp_slot(int slot_id, int accepted_idx) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    if (opts_.use_gdp_v8) {
        if (slot_id >= kMaxMtpBatchSlots) return;
        const int max_steps = (slot_id < 4) ? kMaxVerifySlots : 8;
        if (accepted_idx < 0 || accepted_idx >= max_steps) throw std::runtime_error("Invalid GDP v8 rollback slot");
        const auto& rb = gdp_rb_ptrs_[slot_id];
        if (rb.d_layer_caches != nullptr && cfg_.num_gdp_layers > 0) {
            if (opts_.gdp_state_fp8) {
                CHONK_CUDA_CHECK(launch_gdp_catchup_32l_fp8s(
                    gdp_fp8_live_[slot_id], gdp_fp8_live_[slot_id],
                    rb.d_cq_in, rb.d_ck_in, rb.d_cv_in,
                    rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                    rb.d_layer_caches,
                    accepted_idx + 1, 0u, nullptr, nullptr, opts_.enable_pdl, stream_));
            } else {
                CHONK_CUDA_CHECK(launch_gdp_catchup_replay_48cta(
                    rb.d_S_in, rb.d_dst_S,
                    rb.d_cq_in, rb.d_ck_in, rb.d_cv_in,
                    rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                    rb.d_layer_caches, cfg_.num_gdp_layers,
                    accepted_idx + 1, 0u, nullptr, nullptr, opts_.enable_pdl, stream_));
            }
        }
        return;
    }
    if (slot_id >= 16) return;
    const int max_ckpts = (slot_id < 4) ? 16 : 9;
    if (accepted_idx < 0 || accepted_idx >= max_ckpts) throw std::runtime_error("Invalid GDP rollback slot");
    const auto& rb = gdp_rb_ptrs_[slot_id];
    if (rb.d_dst_S != nullptr && cfg_.num_gdp_layers > 0) {
        rollback_gdp_slot_kernel<<<cfg_.num_gdp_layers, 256, 0, stream_>>>(
            rb.d_dst_S, rb.d_src_S,
            rb.d_dst_cq, rb.d_src_cq,
            rb.d_dst_ck, rb.d_src_ck,
            rb.d_dst_cv, rb.d_src_cv,
            accepted_idx);
        return;
    }
    for (auto& gs : gdp_slots_[slot_id]) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            gs.S, gs.S_ckpt + static_cast<size_t>(accepted_idx) * 24 * 64 * 128,
            24ULL * 64 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            gs.conv_q, gs.conv_q_ckpt + static_cast<size_t>(accepted_idx) * 24 * 3 * 128,
            24ULL * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            gs.conv_k, gs.conv_k_ckpt + static_cast<size_t>(accepted_idx) * 24 * 3 * 3 * 128,
            24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            gs.conv_v, gs.conv_v_ckpt + static_cast<size_t>(accepted_idx) * 24 * 3 * 3 * 64,
            24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
}

void NemoChonkEngine::commit_gdp_slot(int slot_id, int accepted_idx, int M_ver) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    if (!opts_.use_gdp_v8) {
        if (accepted_idx != M_ver - 1) rollback_gdp_slot(slot_id, accepted_idx);
        return;
    }
    if (slot_id >= kMaxMtpBatchSlots) return;
    const auto& rb = gdp_rb_ptrs_[slot_id];
    if (accepted_idx == M_ver - 1 && cfg_.num_gdp_layers > 0) {
        if (opts_.gdp_state_fp8) {
            CHONK_CUDA_CHECK(launch_copy_gdp_snapshot_fp8s(
                gdp_fp8_live_[slot_id], gdp_fp8_shadow_[slot_id],
                rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                rb.d_src_cq, rb.d_src_ck, rb.d_src_cv, stream_));
            return;
        }
        if (rb.d_dst_S != nullptr && rb.d_src_S != nullptr) {
            // Full chain accept: 1-launch 32-layer shadow -> live copy (0.18 ms!)
            rollback_gdp_slot_kernel<<<cfg_.num_gdp_layers, 256, 0, stream_>>>(
                rb.d_dst_S, rb.d_src_S,
                rb.d_dst_cq, rb.d_src_cq,
                rb.d_dst_ck, rb.d_src_ck,
                rb.d_dst_cv, rb.d_src_cv,
                0);
            return;
        }
    }
    rollback_gdp_slot(slot_id, accepted_idx);
}

void NemoChonkEngine::commit_gdp_batch(int B, const int* slots, const int* accepted_idx, const int* M_ver) {
    if (B <= 0) return;
    if (B == 1 || !opts_.use_gdp_v8 || cfg_.num_gdp_layers <= 0 || B > kMaxMtpBatchSlots) {
        for (int b = 0; b < B; ++b) commit_gdp_slot(slots[b], accepted_idx[b], M_ver[b]);
        return;
    }
    const int L = cfg_.num_gdp_layers;
    const int BL = B * L;
    std::vector<__nv_bfloat16*> h_cq_dst(BL), h_ck_dst(BL), h_cv_dst(BL);
    std::vector<const __nv_bfloat16*> h_cq_src(BL), h_ck_src(BL), h_cv_src(BL);
    std::vector<GdpDeltaCache> h_caches(BL);
    int32_t  h_n_steps[kMaxMtpBatchSlots] = {};
    uint32_t h_paths[kMaxMtpBatchSlots] = {};
    uint8_t  h_copy_shadow[kMaxMtpBatchSlots] = {};

    if (opts_.gdp_state_fp8) {
        std::vector<uint8_t*> h_s8_dst(BL);
        std::vector<__half*>  h_sc_dst(BL);
        std::vector<const uint8_t*> h_s8_src(BL);
        std::vector<const __half*>  h_sc_src(BL);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            h_n_steps[b]     = accepted_idx[b] + 1;
            h_paths[b]       = 0u;
            h_copy_shadow[b] = (accepted_idx[b] == M_ver[b] - 1) ? 1u : 0u;
            for (int l = 0; l < L; ++l) {
                const int idx = b * L + l;
                h_s8_dst[idx] = gdp_fp8_live_[s].layer_fp8(l);
                h_sc_dst[idx] = gdp_fp8_live_[s].layer_scale(l);
                h_s8_src[idx] = gdp_fp8_shadow_[s].layer_fp8(l);
                h_sc_src[idx] = gdp_fp8_shadow_[s].layer_scale(l);
                h_cq_dst[idx] = gdp_slots_[s][l].conv_q;
                h_ck_dst[idx] = gdp_slots_[s][l].conv_k;
                h_cv_dst[idx] = gdp_slots_[s][l].conv_v;
                h_cq_src[idx] = gdp_slots_[s][l].conv_q_shadow;
                h_ck_src[idx] = gdp_slots_[s][l].conv_k_shadow;
                h_cv_src[idx] = gdp_slots_[s][l].conv_v_shadow;
                h_caches[idx] = gdp_slots_[s][l].delta_cache;
            }
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_S8_dst_, h_s8_dst.data(), BL * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_Sc_dst_, h_sc_dst.data(), BL * sizeof(__half*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_S8_src_, h_s8_src.data(), BL * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_Sc_src_, h_sc_src.data(), BL * sizeof(const __half*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cq_dst_, h_cq_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_ck_dst_, h_ck_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cv_dst_, h_cv_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cq_src_, h_cq_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_ck_src_, h_ck_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cv_src_, h_cv_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_caches_, h_caches.data(), BL * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_n_steps_, h_n_steps, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_paths_, h_paths, B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_copy_shadow_, h_copy_shadow, B * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(launch_commit_gdp_batch_fp8s(
            d_cgb_S8_dst_, d_cgb_Sc_dst_, d_cgb_S8_src_, d_cgb_Sc_src_,
            B, L,
            d_cgb_cq_dst_, d_cgb_ck_dst_, d_cgb_cv_dst_,
            d_cgb_cq_src_, d_cgb_ck_src_, d_cgb_cv_src_,
            d_cgb_caches_, d_cgb_n_steps_, d_cgb_paths_, d_cgb_copy_shadow_, stream_));
    } else {
        std::vector<float*> h_s_dst(BL);
        std::vector<const float*> h_s_src(BL);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            h_n_steps[b]     = accepted_idx[b] + 1;
            h_paths[b]       = 0u;
            h_copy_shadow[b] = (accepted_idx[b] == M_ver[b] - 1) ? 1u : 0u;
            for (int l = 0; l < L; ++l) {
                const int idx = b * L + l;
                h_s_dst[idx]  = gdp_slots_[s][l].S;
                h_s_src[idx]  = gdp_slots_[s][l].S_shadow;
                h_cq_dst[idx] = gdp_slots_[s][l].conv_q;
                h_ck_dst[idx] = gdp_slots_[s][l].conv_k;
                h_cv_dst[idx] = gdp_slots_[s][l].conv_v;
                h_cq_src[idx] = gdp_slots_[s][l].conv_q_shadow;
                h_ck_src[idx] = gdp_slots_[s][l].conv_k_shadow;
                h_cv_src[idx] = gdp_slots_[s][l].conv_v_shadow;
                h_caches[idx] = gdp_slots_[s][l].delta_cache;
            }
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_S_dst_, h_s_dst.data(), BL * sizeof(float*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_S_src_, h_s_src.data(), BL * sizeof(const float*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cq_dst_, h_cq_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_ck_dst_, h_ck_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cv_dst_, h_cv_dst.data(), BL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cq_src_, h_cq_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_ck_src_, h_ck_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_cv_src_, h_cv_src.data(), BL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_caches_, h_caches.data(), BL * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_n_steps_, h_n_steps, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_paths_, h_paths, B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_cgb_copy_shadow_, h_copy_shadow, B * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(launch_commit_gdp_batch(
            d_cgb_S_dst_, d_cgb_S_src_,
            B, L,
            d_cgb_cq_dst_, d_cgb_ck_dst_, d_cgb_cv_dst_,
            d_cgb_cq_src_, d_cgb_ck_src_, d_cgb_cv_src_,
            d_cgb_caches_, d_cgb_n_steps_, d_cgb_paths_, d_cgb_copy_shadow_, stream_));
    }
}

void NemoChonkEngine::commit_gdp_tree_slot(int slot_id, int n_steps, uint32_t packed_path, int win_node, int tree_n) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    if (!opts_.use_gdp_v8) {
        if (win_node != tree_n - 1) rollback_gdp_slot(slot_id, win_node);
        return;
    }
    if (slot_id >= kMaxMtpBatchSlots) return;
    const auto& rb = gdp_rb_ptrs_[slot_id];
    if (rb.d_layer_caches != nullptr && cfg_.num_gdp_layers > 0) {
        if (opts_.gdp_state_fp8) {
            CHONK_CUDA_CHECK(launch_gdp_catchup_32l_fp8s(
                gdp_fp8_live_[slot_id], gdp_fp8_live_[slot_id],
                rb.d_cq_in, rb.d_ck_in, rb.d_cv_in,
                rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                rb.d_layer_caches,
                n_steps, packed_path, nullptr, nullptr, opts_.enable_pdl, stream_));
        } else {
            CHONK_CUDA_CHECK(launch_gdp_catchup_replay_48cta(
                rb.d_S_in, rb.d_dst_S,
                rb.d_cq_in, rb.d_ck_in, rb.d_cv_in,
                rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                rb.d_layer_caches, cfg_.num_gdp_layers,
                n_steps, packed_path, nullptr, nullptr, opts_.enable_pdl, stream_));
        }
    }
}

int NemoChonkEngine::verify_leviathan_gpu(
    const int32_t* h_target_ids,
    const float*   h_target_logits,
    const int32_t* h_draft_tokens,
    const int32_t* h_draft_ids,
    const float*   h_draft_probs,
    int K,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    float temperature,
    float min_p,
    uint64_t seed,
    uint64_t step_counter,
    int32_t* out_emitted,
    float top_p,
    int32_t top_k) {

    if (K < 1 || K > 7) throw std::runtime_error("verify_leviathan_gpu requires K in 1..7");
    ensure_scratch(K + 1);
    const size_t t_elems = static_cast<size_t>(K + 1) * stride_t;
    const size_t d_elems = static_cast<size_t>(K) * stride_d;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_cands_, h_target_ids, t_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_sample_vals_, h_target_logits, t_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_lev_draft_toks_, h_draft_tokens, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_saved_ids_, h_draft_ids, d_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_saved_probs_, h_draft_probs, d_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));

    DraftSampleParamsGpu dsp{};
    dsp.seed         = seed;
    dsp.step_counter = static_cast<uint32_t>(step_counter);
    dsp.inv_temp     = (temperature > 1e-5f) ? (1.0f / temperature) : 0.0f;
    dsp.min_p        = min_p;
    dsp.top_p        = (top_p > 0.0f) ? top_p : 1.0f;
    dsp.top_k        = top_k;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));

    auto* d_res = static_cast<LeviathanResult*>(d_leviathan_res_);
    launch_leviathan_sparse_survivors_gpu(
        d_draft_cands_, d_sample_vals_, d_lev_draft_toks_,
        d_draft_saved_ids_, d_draft_saved_probs_,
        K, K_target, stride_t, K_draft, stride_d,
        static_cast<const DraftSampleParamsGpu*>(d_draft_sample_params_),
        d_res, stream_);

    LeviathanResult h_res{};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_res, d_res, sizeof(h_res), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const int n_acc = std::max(0, std::min(K, h_res.accepted_count));
    for (int i = 0; i <= n_acc; ++i) out_emitted[i] = h_res.emitted_tokens[i];
    return n_acc;
}

void NemoChonkEngine::rollback_gdp_to_slot(int slot) {
    rollback_gdp_slot(0, slot);
}

// ============================================================================
// 32-Slot Lazy Radix/GDP + Ref-Counted Shared-KV-Page Prefix Cache
// ============================================================================

void NemoChonkEngine::ensure_prefix_slot_allocated(int pslot) {
    if (pslot < 0 || pslot >= kMaxPrefixSlots) return;
    auto& ps = prefix_snap_[pslot];
    if (ps.allocated) return;
    const int L = cfg_.num_gdp_layers;
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8;
    if (use_fp8_s) {
        ps.S_fp8.num_layers = L;
        ps.S_fp8.s_fp8   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(L) * GdpStateFp8Slab::layer_fp8_bytes()));
        ps.S_fp8.s_scale = static_cast<__half*>(gpu_alloc(static_cast<size_t>(L) * GdpStateFp8Slab::layer_scale_bytes()));
    } else {
        ps.S.resize(L, nullptr);
    }
    ps.conv_q.resize(L, nullptr);
    ps.conv_k.resize(L, nullptr);
    ps.conv_v.resize(L, nullptr);
    for (int i = 0; i < L; ++i) {
        if (!use_fp8_s) ps.S[i] = static_cast<float*>(gpu_alloc(24ULL * 64 * 128 * sizeof(float)));
        ps.conv_q[i] = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 128 * sizeof(__nv_bfloat16)));
        ps.conv_k[i] = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16)));
        ps.conv_v[i] = static_cast<__nv_bfloat16*>(gpu_alloc(24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16)));
    }
    if (L > 0) {
        if (!use_fp8_s) {
            ps.d_S_ptrs = static_cast<float**>(gpu_alloc(static_cast<size_t>(L) * sizeof(float*)));
            CHONK_CUDA_CHECK(cudaMemcpy(ps.d_S_ptrs, ps.S.data(), static_cast<size_t>(L) * sizeof(float*), cudaMemcpyHostToDevice));
        }
        ps.d_cq_ptrs = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(L) * sizeof(__nv_bfloat16*)));
        ps.d_ck_ptrs = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(L) * sizeof(__nv_bfloat16*)));
        ps.d_cv_ptrs = static_cast<__nv_bfloat16**>(gpu_alloc(static_cast<size_t>(L) * sizeof(__nv_bfloat16*)));
        CHONK_CUDA_CHECK(cudaMemcpy(ps.d_cq_ptrs, ps.conv_q.data(), static_cast<size_t>(L) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(ps.d_ck_ptrs, ps.conv_k.data(), static_cast<size_t>(L) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHONK_CUDA_CHECK(cudaMemcpy(ps.d_cv_ptrs, ps.conv_v.data(), static_cast<size_t>(L) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    }
    ps.last_hidden = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16)));
    if (mtp_w_.has_3tap) {
        ps.last_taps = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(3) * cfg_.dim * sizeof(__nv_bfloat16)));
    }
    ps.allocated = true;
}

void NemoChonkEngine::release_prefix_slot_pages(int pslot) {
    if (pslot < 0 || pslot >= kMaxPrefixSlots) return;
    for (int32_t pid : prefix_snap_[pslot].page_ids) release_kv_page(pid);
    prefix_snap_[pslot].page_ids.clear();
}

int NemoChonkEngine::pick_prefix_slot_for_insert(const std::vector<int32_t>& tokens) {
    const int limit = std::max(1, std::min(opts_.prefix_cache_slots, kMaxPrefixSlots));
    for (int s = 0; s < limit; ++s) {
        if (prefix_snap_[s].tokens == tokens) return s;
    }
    for (int s = 0; s < limit; ++s) {
        if (prefix_snap_[s].tokens.empty()) return s;
    }
    int lru_slot = 0;
    uint64_t min_tick = prefix_snap_[0].last_used_tick;
    for (int s = 1; s < limit; ++s) {
        if (prefix_snap_[s].last_used_tick < min_tick) {
            min_tick = prefix_snap_[s].last_used_tick;
            lru_slot = s;
        }
    }
    return lru_slot;
}

void NemoChonkEngine::save_prefix_snapshot_into(
    int pslot, int seq_slot, const std::vector<int32_t>& tokens,
    const __nv_bfloat16* d_last_hidden, bool mtp_valid,
    const __nv_bfloat16* d_last_taps) {

    const int limit = std::max(0, std::min(opts_.prefix_cache_slots, kMaxPrefixSlots));
    if (!opts_.enable_prefix_cache || limit <= 0 || pslot < 0 || pslot >= limit) return;
    if (seq_slot < 0 || seq_slot >= kMaxBatchSlots || tokens.empty()) return;
    if (static_cast<int>(tokens.size()) > opts_.max_seq_len) return;

    const int need_pages = (static_cast<int>(tokens.size()) + kKvPageSize - 1) / kKvPageSize;
    if (static_cast<int>(slot_pages_[seq_slot].size()) < need_pages) return;

    ensure_prefix_slot_allocated(pslot);
    auto& ps = prefix_snap_[pslot];
    release_prefix_slot_pages(pslot);
    ps.page_ids.reserve(need_pages);
    for (int p = 0; p < need_pages; ++p) {
        int32_t pid = slot_pages_[seq_slot][p];
        retain_kv_page(pid);
        ps.page_ids.push_back(pid);
    }

    const auto& gdp_src = gdp_slots_[seq_slot];
    const auto& rb = gdp_rb_ptrs_[seq_slot];
    if (opts_.use_gdp_v8 && opts_.gdp_state_fp8 && ps.S_fp8.s_fp8 != nullptr) {
        if (rb.d_dst_cq != nullptr) {
            CHONK_CUDA_CHECK(launch_copy_gdp_snapshot_fp8s(
                ps.S_fp8, gdp_fp8_live_[seq_slot],
                ps.d_cq_ptrs, ps.d_ck_ptrs, ps.d_cv_ptrs,
                reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_cq),
                reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_ck),
                reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_cv),
                stream_));
        } else {
            const size_t L = static_cast<size_t>(ps.S_fp8.num_layers);
            CHONK_CUDA_CHECK(cudaMemcpyAsync(ps.S_fp8.s_fp8, gdp_fp8_live_[seq_slot].s_fp8, L * GdpStateFp8Slab::layer_fp8_bytes(), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(ps.S_fp8.s_scale, gdp_fp8_live_[seq_slot].s_scale, L * GdpStateFp8Slab::layer_scale_bytes(), cudaMemcpyDeviceToDevice, stream_));
            for (size_t i = 0; i < gdp_src.size(); ++i) {
                CHONK_CUDA_CHECK(cudaMemcpyAsync(ps.conv_q[i], gdp_src[i].conv_q, 24ULL * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(ps.conv_k[i], gdp_src[i].conv_k, 24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(ps.conv_v[i], gdp_src[i].conv_v, 24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
        }
    } else if (ps.d_S_ptrs != nullptr && rb.d_dst_S != nullptr && rb.d_dst_cq != nullptr) {
        CHONK_CUDA_CHECK(launch_copy_gdp_snapshot(
            ps.d_S_ptrs, reinterpret_cast<const float* const*>(rb.d_dst_S), cfg_.num_gdp_layers,
            ps.d_cq_ptrs, ps.d_ck_ptrs, ps.d_cv_ptrs,
            reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_cq),
            reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_ck),
            reinterpret_cast<const __nv_bfloat16* const*>(rb.d_dst_cv),
            stream_));
    } else {
        for (size_t i = 0; i < gdp_src.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ps.S[i], gdp_src[i].S,
                24ULL * 64 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ps.conv_q[i], gdp_src[i].conv_q,
                24ULL * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ps.conv_k[i], gdp_src[i].conv_k,
                24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                ps.conv_v[i], gdp_src[i].conv_v,
                24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
    }
    if (d_last_hidden != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            ps.last_hidden, d_last_hidden,
            static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
    if (mtp_w_.has_3tap && ps.last_taps != nullptr && d_last_taps != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            ps.last_taps, d_last_taps,
            static_cast<size_t>(3) * cfg_.dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    ps.tokens = tokens;
    ps.mtp_valid = mtp_valid && (d_last_hidden != nullptr) && (!mtp_w_.has_3tap || d_last_taps != nullptr);
    ps.last_used_tick = ++prefix_lru_tick_;
}

void NemoChonkEngine::save_prefix_snapshot_from_slot(
    int slot, const std::vector<int32_t>& tokens,
    const __nv_bfloat16* d_last_hidden, bool mtp_valid,
    const __nv_bfloat16* d_last_taps) {
    if (!opts_.enable_prefix_cache || opts_.prefix_cache_slots <= 0 || tokens.empty()) return;
    int pslot = pick_prefix_slot_for_insert(tokens);
    save_prefix_snapshot_into(pslot, slot, tokens, d_last_hidden, mtp_valid, d_last_taps);
}

int NemoChonkEngine::try_restore_prefix_snapshot_for_slot(
    int slot, const std::vector<int32_t>& prompt_ids, bool* out_mtp_valid) {

    if (out_mtp_valid) *out_mtp_valid = false;
    if (!opts_.enable_prefix_cache || slot < 0 || slot >= kMaxBatchSlots) return 0;

    const int limit = std::max(0, std::min(opts_.prefix_cache_slots, kMaxPrefixSlots));
    int best_pslot = -1;
    size_t best_P = 0;
    for (int s = 0; s < limit; ++s) {
        const auto& ps = prefix_snap_[s];
        const size_t P = ps.tokens.size();
        if (P == 0 || !ps.allocated || ps.page_ids.empty() || prompt_ids.size() < P) continue;
        if (P == prompt_ids.size() && ps.last_hidden == nullptr) continue;
        if (P > best_P && std::equal(ps.tokens.begin(), ps.tokens.end(), prompt_ids.begin())) {
            best_P = P;
            best_pslot = s;
        }
    }
    if (best_pslot < 0) return 0;

    auto& ps = prefix_snap_[best_pslot];
    ps.last_used_tick = ++prefix_lru_tick_;
    last_restored_slot_ = best_pslot;

    // Release any previous pages on this slot and share snapshot's ref-counted KV pages (0-copy!)
    for (int32_t pid : slot_pages_[slot]) release_kv_page(pid);
    slot_pages_[slot].clear();
    slot_pages_[slot].reserve(ps.page_ids.size());
    for (int32_t pid : ps.page_ids) {
        retain_kv_page(pid);
        slot_pages_[slot].push_back(pid);
    }
    sync_slot_page_table_to_gpu(slot);

    auto& gdp_dst = gdp_slots_[slot];
    const auto& rb = gdp_rb_ptrs_[slot];
    if (opts_.use_gdp_v8 && opts_.gdp_state_fp8 && ps.S_fp8.s_fp8 != nullptr) {
        if (rb.d_dst_cq != nullptr) {
            CHONK_CUDA_CHECK(launch_copy_gdp_snapshot_fp8s(
                gdp_fp8_live_[slot], ps.S_fp8,
                rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
                reinterpret_cast<const __nv_bfloat16* const*>(ps.d_cq_ptrs),
                reinterpret_cast<const __nv_bfloat16* const*>(ps.d_ck_ptrs),
                reinterpret_cast<const __nv_bfloat16* const*>(ps.d_cv_ptrs),
                stream_));
        } else {
            const size_t L = static_cast<size_t>(ps.S_fp8.num_layers);
            CHONK_CUDA_CHECK(cudaMemcpyAsync(gdp_fp8_live_[slot].s_fp8, ps.S_fp8.s_fp8, L * GdpStateFp8Slab::layer_fp8_bytes(), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(gdp_fp8_live_[slot].s_scale, ps.S_fp8.s_scale, L * GdpStateFp8Slab::layer_scale_bytes(), cudaMemcpyDeviceToDevice, stream_));
            for (size_t i = 0; i < gdp_dst.size(); ++i) {
                CHONK_CUDA_CHECK(cudaMemcpyAsync(gdp_dst[i].conv_q, ps.conv_q[i], 24ULL * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(gdp_dst[i].conv_k, ps.conv_k[i], 24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(gdp_dst[i].conv_v, ps.conv_v[i], 24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
        }
    } else if (ps.d_S_ptrs != nullptr && rb.d_dst_S != nullptr && rb.d_dst_cq != nullptr) {
        CHONK_CUDA_CHECK(launch_copy_gdp_snapshot(
            rb.d_dst_S, reinterpret_cast<const float* const*>(ps.d_S_ptrs), cfg_.num_gdp_layers,
            rb.d_dst_cq, rb.d_dst_ck, rb.d_dst_cv,
            reinterpret_cast<const __nv_bfloat16* const*>(ps.d_cq_ptrs),
            reinterpret_cast<const __nv_bfloat16* const*>(ps.d_ck_ptrs),
            reinterpret_cast<const __nv_bfloat16* const*>(ps.d_cv_ptrs),
            stream_));
    } else {
        for (size_t i = 0; i < gdp_dst.size(); ++i) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                gdp_dst[i].S, ps.S[i],
                24ULL * 64 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                gdp_dst[i].conv_q, ps.conv_q[i],
                24ULL * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                gdp_dst[i].conv_k, ps.conv_k[i],
                24ULL * 3 * 3 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                gdp_dst[i].conv_v, ps.conv_v[i],
                24ULL * 3 * 3 * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
    }
    if (ps.last_hidden != nullptr && d_slot_verify_hidden_ != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * cfg_.dim,
            ps.last_hidden,
            static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
    if (mtp_w_.has_3tap && ps.last_taps != nullptr && d_slot_verify_taps_ != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * cfg_.dim,
            ps.last_taps,
            static_cast<size_t>(3) * cfg_.dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
    slot_seq_len_[slot] = static_cast<int>(best_P);
    slot_mtp_pos_[slot] = ps.mtp_valid ? static_cast<int>(best_P) : 0;
    if (slot == 0) seq_len_ = static_cast<int>(best_P);
    if (out_mtp_valid) *out_mtp_valid = ps.mtp_valid;
    return static_cast<int>(best_P);
}

void NemoChonkEngine::clear_prefix_snapshot() {
    for (int s = 0; s < kMaxPrefixSlots; ++s) {
        release_prefix_slot_pages(s);
        prefix_snap_[s].tokens.clear();
        prefix_snap_[s].mtp_valid = false;
        prefix_snap_[s].last_used_tick = 0;
    }
}

void NemoChonkEngine::mark_prefix_snapshot_mtp_valid(int slot) {
    if (slot < 0 || slot >= kMaxPrefixSlots) return;
    if (!prefix_snap_[slot].tokens.empty() && prefix_snap_[slot].last_hidden != nullptr) {
        prefix_snap_[slot].mtp_valid = true;
    }
}

void NemoChonkEngine::compute_logits_from_slot_last_hidden(int slot, int kv_pos_full) {
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    ensure_scratch(4);
    run_linear_f32(w_lm_head_, slot_last_hidden(slot), d_logits_, 1);
    slot_seq_len_[slot] = kv_pos_full;
    if (slot == 0) seq_len_ = kv_pos_full;
}

void NemoChonkEngine::save_prefix_snapshot(
    int slot, const std::vector<int32_t>& tokens, const __nv_bfloat16* d_last_hidden, bool mtp_valid,
    const __nv_bfloat16* d_last_taps) {
    save_prefix_snapshot_into(slot, 0, tokens, d_last_hidden, mtp_valid, d_last_taps);
}

int NemoChonkEngine::try_restore_prefix_snapshot(
    const std::vector<int32_t>& prompt_ids, bool* out_mtp_valid) {
    return try_restore_prefix_snapshot_for_slot(0, prompt_ids, out_mtp_valid);
}

// ============================================================================
// Core Layer Execution Dispatchers
// ============================================================================

void NemoChonkEngine::run_linear_on_stream(
    const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M,
    bool apply_act, bool reuse_x, cudaStream_t s, __half* fp8_x_h, float* int4_gsum) {
    const size_t w_elems = static_cast<size_t>(lw.out_dim) * lw.in_dim;
    const bool is_qnl = (lw.dtype == WeightDType::Q3NL || lw.dtype == WeightDType::Q2NL);
    const bool is_wht16 = (lw.dtype == WeightDType::WHT16_NVFP4);
    // V9 Wave A3: Raise decode-GEMV/HMMA crossover from M <= 16 -> M <= 64 so C16/C32/C64 stay on
    // zero-dequant HMMA/TC kernels and 100% CUDA-Graph & dual-stream safe!
    const int pf_thresh = opts_.use_prefill_v8 ? 64 : 16;
    if (M > pf_thresh && s == stream_ && cublas_handle_ != nullptr && w_elems <= kPrefillWMaxElems) {
        // V8/V9 Native QMMA.SF.16832 MXFP8 Dense Prefill (1.84x faster than cuBLAS BF16!)
        // V9 Fix: Pass T_stride = M_pad into launch_quant_bf16_to_mxfp8_v8 so ANY arbitrary prompt length M >= 64 runs QMMA!
        const int M_pad = ((M + 15) & ~15);
        const bool can_pad_m = (M_pad <= max_batch_tokens_);
        if (opts_.use_prefill_v8 && lw.dtype == WeightDType::FP8 &&
            M >= 64 && can_pad_m && (lw.out_dim & 31) == 0 && (lw.in_dim & 127) == 0 &&
            d_qmma_x_e4m3_ != nullptr && d_qmma_x_sf_T_ != nullptr && d_qmma_w_sf_T_ != nullptr) {
            if (M_pad > M) {
                CHONK_CUDA_CHECK(cudaMemsetAsync(
                    d_qmma_x_e4m3_ + static_cast<size_t>(M) * lw.in_dim, 0,
                    static_cast<size_t>(M_pad - M) * lw.in_dim * sizeof(uint8_t), stream_));
            }
            launch_quant_bf16_to_mxfp8_v8(X, d_qmma_x_e4m3_, d_qmma_x_sf_T_, M, lw.in_dim, stream_, M_pad);
            launch_dense_prefill_mxfp8_qmma(
                lw.w_fp8, lw.s_ue8m0, nullptr,
                d_qmma_x_e4m3_, d_qmma_x_sf_T_, Y, d_qmma_w_sf_T_,
                M_pad, lw.out_dim, lw.in_dim, false, apply_act, cfg_.squared_relu_tanh_clamp_scale, stream_);
            return;
        }
        if (opts_.use_nvfp4_prefill && M >= 32) {
            if (!nvfp4_prefill_ctx_) {
                auto* ctx = new CublasLtNvfp4Context();
                if (ctx->init()) {
                    ctx->set_autotune_enabled(true);
                    nvfp4_prefill_ctx_ = ctx;
                } else {
                    delete ctx;
                }
            }
            if (nvfp4_prefill_ctx_) {
                auto* nv4 = static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_);
                const int M_nv4 = (is_wht16 && can_pad_m) ? M_pad : M;
                if (nv4->can_run(M_nv4, lw.out_dim, lw.in_dim)) {
                    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
                    if (is_wht16 && lw.wht16.s_ue4m3_swiz != nullptr) {
                        // V9 Wave A3: 1-Kernel Fused WHT-16 + NVFP4 Pack + Autotuned cublasLt (3.8x-4.7x faster!)
                        // Keep per-call M <= 4096 so cublasLt NVFP4 scratch & heuristics stay in their optimal zone!
                        Nvfp4PackedWeight view{};
                        view.w_e2m1 = lw.wht16.w_e2m1;
                        view.s_ue4m3 = lw.wht16.s_ue4m3_swiz;
                        view.d_global_scale = lw.wht16.d_global_scale;
                        view.N = lw.out_dim;
                        view.K = lw.in_dim;
                        view.is_rotated = false;
                        if (M > 4096) {
                            st = CUBLAS_STATUS_SUCCESS;
                            for (int off = 0; off < M; off += 4096) {
                                const int sub_M = std::min(4096, M - off);
                                const int sub_pad = ((sub_M + 15) & ~15);
                                st = nv4->gemm_nvfp4_wht16_fused_to_bf16(
                                    view,
                                    X + static_cast<size_t>(off) * lw.in_dim,
                                    Y + static_cast<size_t>(off) * lw.out_dim,
                                    sub_M, sub_pad, stream_, false);
                                if (st != CUBLAS_STATUS_SUCCESS) break;
                            }
                        } else {
                            st = nv4->gemm_nvfp4_wht16_fused_to_bf16(view, X, Y, M, M_nv4, stream_, reuse_x);
                        }
                    } else if (lw.nvfp4.w_e2m1 != nullptr && M_nv4 == M) {
                        st = lw.nvfp4.is_rotated
                                 ? nv4->gemm_nvfp4_wht64_to_bf16(lw.nvfp4, X, Y, M, stream_, reuse_x)
                                 : nv4->gemm_nvfp4_to_bf16(lw.nvfp4, X, Y, M, stream_, reuse_x);
                    }
                    else if (lw.dtype == WeightDType::FP8)   st = nv4->gemm_mxfp8_to_bf16(lw.w_fp8, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (lw.dtype == WeightDType::W3)    st = nv4->gemm_w3_g32_to_bf16(lw.w_w3, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (lw.dtype == WeightDType::INT4 && !lw.is_sym_int4) st = nv4->gemm_int4_g32_to_bf16(lw.w_int4, lw.sm_int4, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (lw.dtype == WeightDType::INT4 && lw.is_sym_int4)  st = CUBLAS_STATUS_NOT_SUPPORTED;
                    else if (lw.dtype == WeightDType::MXFP4) st = nv4->gemm_mxfp4_to_bf16(lw.w_mxfp4, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (lw.dtype == WeightDType::Q3NL)  st = nv4->gemm_q3nl_g64_to_bf16(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (lw.dtype == WeightDType::Q2NL)  st = nv4->gemm_q2nl_g64_to_bf16(lw.qnl_mag, lw.qnl_scale, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    else if (!is_wht16)                      st = nv4->gemm_bf16_to_bf16(lw.w_bf16, X, Y, M, lw.out_dim, lw.in_dim, stream_, reuse_x);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        if (apply_act) {
                            size_t numel = static_cast<size_t>(M) * lw.out_dim;
                            clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, stream_>>>(Y, Y, numel, cfg_.squared_relu_tanh_clamp_scale);
                        }
                        return;
                    }
                }
            }
        }
        if (is_wht16) {
            // Safe fallback for unaligned M > 16 (e.g. 17..31 or non-mult-16 tail): native HMMA WHT16-NVFP4!
            launch_linear_wht16_nvfp4<__nv_bfloat16>(lw.wht16, X, fp8_x_h, Y, M, apply_act, s, false);
            return;
        }
        if (opts_.use_fp8_prefill || is_qnl) {
            if (!fp8_prefill_ctx_) {
                auto* ctx = new CublasLtFp8Context();
                if (ctx->init()) {
                    fp8_prefill_ctx_ = ctx;
                } else {
                    delete ctx;
                }
            }
            if (fp8_prefill_ctx_) {
                auto* fp8 = static_cast<CublasLtFp8Context*>(fp8_prefill_ctx_);
                if (fp8->can_run(M, lw.out_dim, lw.in_dim)) {
                    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
                    if      (lw.dtype == WeightDType::FP8)   st = fp8->gemm_mxfp8_to_bf16(lw.w_fp8, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else if (lw.dtype == WeightDType::W3)    st = fp8->gemm_w3_g32_to_bf16(lw.w_w3, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else if (lw.dtype == WeightDType::INT4 && !lw.is_sym_int4) st = fp8->gemm_int4_g32_to_bf16(lw.w_int4, lw.sm_int4, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else if (lw.dtype == WeightDType::INT4 && lw.is_sym_int4)  st = CUBLAS_STATUS_NOT_SUPPORTED;
                    else if (lw.dtype == WeightDType::MXFP4) st = fp8->gemm_mxfp4_to_bf16(lw.w_mxfp4, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else if (lw.dtype == WeightDType::Q3NL)  st = fp8->gemm_q3nl_g64_to_bf16(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else if (lw.dtype == WeightDType::Q2NL)  st = fp8->gemm_q2nl_g64_to_bf16(lw.qnl_mag, lw.qnl_scale, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    else                                     st = fp8->gemm_bf16_to_bf16(lw.w_bf16, X, Y, M, lw.out_dim, lw.in_dim, stream_);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        if (apply_act) {
                            size_t numel = static_cast<size_t>(M) * lw.out_dim;
                            clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, stream_>>>(Y, Y, numel, cfg_.squared_relu_tanh_clamp_scale);
                        }
                        return;
                    }
                }
            }
        }
        if (is_qnl) {
            // Safe fallback for unaligned M > 16 (e.g. tail prompt not divisible by 16): chunked FP16 TC MMA!
            if (lw.dtype == WeightDType::Q3NL) {
                launch_gemv_q3nl_g64_h2<__nv_bfloat16>(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, X, d_fp8_x_h_, Y, M, lw.out_dim, lw.in_dim, apply_act, stream_);
            } else {
                launch_gemv_q2nl_g64_h2<__nv_bfloat16>(lw.qnl_mag, lw.qnl_scale, X, d_fp8_x_h_, Y, M, lw.out_dim, lw.in_dim, apply_act, stream_);
            }
            return;
        }
        // Blackwell Tensor Core Prefill Fast Path (dequant -> BF16 -> cuBLAS FP32-accum GEMM!)
        const __nv_bfloat16* W_tc = lw.w_bf16;
        if (lw.dtype == WeightDType::FP8) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            dequant_fp8_ue8m0_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_fp8, lw.s_ue8m0, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::MXFP4) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 16;
            dequant_mxfp4_ue8m0_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_mxfp4, lw.s_ue8m0, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::INT4) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            if (lw.is_sym_int4) {
                dequant_sym_int4_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                    lw.w_int4, lw.s_sym_int4, d_prefill_w_bf16_, total_blocks);
            } else {
                dequant_int4_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                    lw.w_int4, lw.sm_int4, d_prefill_w_bf16_, total_blocks);
            }
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::W3) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            dequant_w3_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_w3, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        }
        const float alpha = 1.0f, beta = 0.0f;
        CHONK_CUBLAS_CHECK(cublasGemmEx(
            static_cast<cublasHandle_t>(cublas_handle_),
            CUBLAS_OP_T, CUBLAS_OP_N,
            lw.out_dim, M, lw.in_dim,
            &alpha,
            W_tc, CUDA_R_16BF, lw.in_dim,
            X, CUDA_R_16BF, lw.in_dim,
            &beta,
            Y, CUDA_R_16BF, lw.out_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (apply_act) {
            size_t numel = static_cast<size_t>(M) * lw.out_dim;
            clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, stream_>>>(Y, Y, numel, cfg_.squared_relu_tanh_clamp_scale);
        }
        return;
    }

    if (lw.dtype == WeightDType::FP8) {
        if (opts_.use_h2_fp8) {
            // For 17 <= M <= 64, tile in 16-row chunks so FP8 hits zero-spill FP16 TC GEMM (never slow 1-row GEMV!)
            for (int off = 0; off < M; off += 16) {
                const int chunk = std::min(16, M - off);
                launch_gemv_fp8_h2<__nv_bfloat16>(
                    lw.w_fp8, lw.s_ue8m0,
                    X + static_cast<size_t>(off) * lw.in_dim, fp8_x_h,
                    Y + static_cast<size_t>(off) * lw.out_dim,
                    chunk, lw.out_dim, lw.in_dim, apply_act, s);
            }
        } else {
            launch_gemv_fp8_bf16<__nv_bfloat16>(lw.w_fp8, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, apply_act, s);
        }
    } else if (lw.dtype == WeightDType::MXFP4) {
        launch_gemv_mxfp4_h2<__nv_bfloat16>(lw.w_mxfp4, lw.s_ue8m0, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, apply_act, s);
    } else if (lw.dtype == WeightDType::INT4) {
        if (lw.is_sym_int4) {
            const bool use_cs = (M <= 5);
            if (apply_act) {
                launch_gemv_sym_int4_g32_h2<__nv_bfloat16, true>(
                    lw.w_int4, lw.s_sym_int4, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim,
                    use_cs, s, cfg_.squared_relu_tanh_clamp_scale);
            } else {
                launch_gemv_sym_int4_g32_h2<__nv_bfloat16, false>(
                    lw.w_int4, lw.s_sym_int4, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim,
                    use_cs, s, cfg_.squared_relu_tanh_clamp_scale);
            }
        } else {
            launch_gemv_int4_g32_h2<__nv_bfloat16>(lw.w_int4, lw.sm_int4, X, fp8_x_h, int4_gsum, Y, M, lw.out_dim, lw.in_dim, apply_act, s, reuse_x);
        }
    } else if (lw.dtype == WeightDType::W3) {
        launch_gemv_w3_g32_h2<__nv_bfloat16>(lw.w_w3, X, fp8_x_h, int4_gsum, Y, M, lw.out_dim, lw.in_dim, apply_act, s);
    } else if (lw.dtype == WeightDType::Q3NL) {
        launch_gemv_q3nl_g64_h2<__nv_bfloat16>(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, apply_act, s);
    } else if (lw.dtype == WeightDType::Q2NL) {
        launch_gemv_q2nl_g64_h2<__nv_bfloat16>(lw.qnl_mag, lw.qnl_scale, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, apply_act, s);
    } else if (lw.dtype == WeightDType::WHT16_NVFP4) {
        launch_linear_wht16_nvfp4<__nv_bfloat16>(lw.wht16, X, fp8_x_h, Y, M, apply_act, s, reuse_x);
    } else {
        launch_gemv_bf16<__nv_bfloat16>(lw.w_bf16, X, Y, M, lw.out_dim, lw.in_dim, s);
        if (apply_act) {
            size_t numel = static_cast<size_t>(M) * lw.out_dim;
            clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, s>>>(Y, Y, numel, cfg_.squared_relu_tanh_clamp_scale);
        }
    }
}

void NemoChonkEngine::run_linear(const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool apply_act, bool reuse_x) {
    run_linear_on_stream(lw, X, Y, M, apply_act, reuse_x, stream_, d_fp8_x_h_, d_int4_gsum_);
}

void NemoChonkEngine::run_ffn_pair(
    const LinearWeight& w1, const LinearWeight& w2,
    const __nv_bfloat16* X, __nv_bfloat16* mid, __nv_bfloat16* Y, int M) {
    // V8 ReLU^2 Activation-Sparse W2 on Dense MLPs (in_dim=12288, M<=4); Shared Experts (4096) are faster on dense FP8/WHT-16!
    if (opts_.use_sparse_w2 && w2.dense_w2_col_fp8.w_col_e4m3 != nullptr && w2.in_dim >= 8192 && M >= 1 && M <= 4 && d_ffn_out_f32_ != nullptr) {
        run_linear(w1, X, mid, M, true);
        launch_dense_w2_sparse_col_fp8<__nv_bfloat16>(
            w2.dense_w2_col_fp8, mid, d_ffn_out_f32_, M, opts_.relu2_tau, 1.0f, true, stream_);
        const size_t n_out = static_cast<size_t>(M) * w2.out_dim;
        f32_to_bf16_kernel<<<(n_out + 255) / 256, 256, 0, stream_>>>(d_ffn_out_f32_, Y, n_out);
        return;
    }
    // V9 Wave A3: Fused Clamped-ReLU^2 + WHT-16 + NVFP4 Pack + cublasLt for WHT16_NVFP4 FFN w2 (M > 64)!
    if (opts_.use_nvfp4_prefill && M > (opts_.use_prefill_v8 ? 64 : 31) &&
        w2.is_wht16() && w2.wht16.s_ue4m3_swiz != nullptr) {
        if (!nvfp4_prefill_ctx_) {
            auto* ctx = new CublasLtNvfp4Context();
            if (ctx->init()) {
                ctx->set_autotune_enabled(true);
                nvfp4_prefill_ctx_ = ctx;
            } else {
                delete ctx;
            }
        }
        if (nvfp4_prefill_ctx_) {
            auto* nv4 = static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_);
            const int M_pad = ((M + 15) & ~15);
            if (M_pad <= max_batch_tokens_ && nv4->can_run(M_pad, w2.out_dim, w2.in_dim)) {
                run_linear(w1, X, mid, M, false);
                Nvfp4PackedWeight view{};
                view.w_e2m1 = w2.wht16.w_e2m1;
                view.s_ue4m3 = w2.wht16.s_ue4m3_swiz;
                view.d_global_scale = w2.wht16.d_global_scale;
                view.N = w2.out_dim;
                view.K = w2.in_dim;
                view.is_rotated = false;
                cublasStatus_t ffn_st = CUBLAS_STATUS_SUCCESS;
                if (M > 4096) {
                    for (int off = 0; off < M; off += 4096) {
                        const int sub_M = std::min(4096, M - off);
                        const int sub_pad = ((sub_M + 15) & ~15);
                        ffn_st = nv4->gemm_nvfp4_clamped_relu2_wht16_fused_to_bf16(
                            view,
                            mid + static_cast<size_t>(off) * w2.in_dim,
                            Y + static_cast<size_t>(off) * w2.out_dim,
                            sub_M, sub_pad, cfg_.squared_relu_tanh_clamp_scale, stream_);
                        if (ffn_st != CUBLAS_STATUS_SUCCESS) break;
                    }
                } else {
                    ffn_st = nv4->gemm_nvfp4_clamped_relu2_wht16_fused_to_bf16(
                        view, mid, Y, M, M_pad, cfg_.squared_relu_tanh_clamp_scale, stream_);
                }
                if (ffn_st == CUBLAS_STATUS_SUCCESS) {
                    return;
                }
                const size_t numel = static_cast<size_t>(M) * w1.out_dim;
                clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, stream_>>>(
                    mid, mid, numel, cfg_.squared_relu_tanh_clamp_scale);
                run_linear(w2, mid, Y, M, false);
                return;
            }
        }
    }
    if (opts_.use_nvfp4_prefill && M >= 32 && w2.nvfp4.w_e2m1 != nullptr && !w2.nvfp4.is_rotated) {
        if (!nvfp4_prefill_ctx_) {
            auto* ctx = new CublasLtNvfp4Context();
            if (ctx->init()) {
                nvfp4_prefill_ctx_ = ctx;
            } else {
                delete ctx;
            }
        }
        if (nvfp4_prefill_ctx_) {
            auto* nv4 = static_cast<CublasLtNvfp4Context*>(nvfp4_prefill_ctx_);
            if (nv4->can_run(M, w2.out_dim, w2.in_dim)) {
                run_linear(w1, X, mid, M, false);
                if (nv4->gemm_nvfp4_after_clamped_relu2_to_bf16(
                        w2.nvfp4, mid, Y, M, cfg_.squared_relu_tanh_clamp_scale, stream_) == CUBLAS_STATUS_SUCCESS) {
                    return;
                }
                const size_t numel = static_cast<size_t>(M) * w1.out_dim;
                clamped_relu2_bf16_kernel<<<(numel + 255) / 256, 256, 0, stream_>>>(
                    mid, mid, numel, cfg_.squared_relu_tanh_clamp_scale);
                run_linear(w2, mid, Y, M, false);
                return;
            }
        }
    }
    run_linear(w1, X, mid, M, true);
    run_linear(w2, mid, Y, M, false);
}

void NemoChonkEngine::run_linear_f32_on_stream(
    const LinearWeight& lw, const __nv_bfloat16* X, float* Y, int M,
    cudaStream_t s, __half* fp8_x_h, float* int4_gsum) {
    if (lw.dtype == WeightDType::Q3NL) {
        launch_gemv_q3nl_g64_h2<float>(lw.qnl_mag, lw.qnl_sgn, lw.qnl_scale, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, false, s);
        return;
    }
    if (lw.dtype == WeightDType::Q2NL) {
        launch_gemv_q2nl_g64_h2<float>(lw.qnl_mag, lw.qnl_scale, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, false, s);
        return;
    }
    if (lw.dtype == WeightDType::WHT16_NVFP4) {
        launch_linear_wht16_nvfp4<float>(lw.wht16, X, fp8_x_h, Y, M, false, s, false);
        return;
    }
    const size_t w_elems = static_cast<size_t>(lw.out_dim) * lw.in_dim;
    const int pf_thresh = opts_.use_prefill_v8 ? 64 : 16;
    if (M > pf_thresh && s == stream_ && cublas_handle_ != nullptr && w_elems <= kPrefillWMaxElems) {
        const __nv_bfloat16* W_tc = lw.w_bf16;
        if (lw.dtype == WeightDType::FP8) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            dequant_fp8_ue8m0_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_fp8, lw.s_ue8m0, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::MXFP4) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 16;
            dequant_mxfp4_ue8m0_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_mxfp4, lw.s_ue8m0, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::INT4) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            if (lw.is_sym_int4) {
                dequant_sym_int4_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                    lw.w_int4, lw.s_sym_int4, d_prefill_w_bf16_, total_blocks);
            } else {
                dequant_int4_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                    lw.w_int4, lw.sm_int4, d_prefill_w_bf16_, total_blocks);
            }
            W_tc = d_prefill_w_bf16_;
        } else if (lw.dtype == WeightDType::W3) {
            ensure_prefill_w_buf();
            size_t total_blocks = w_elems >> 5;
            size_t threads_needed = total_blocks * 4;
            dequant_w3_g32_to_bf16_kernel<<<(threads_needed + 255) / 256, 256, 0, stream_>>>(
                lw.w_w3, d_prefill_w_bf16_, total_blocks);
            W_tc = d_prefill_w_bf16_;
        }
        const float alpha = 1.0f, beta = 0.0f;
        CHONK_CUBLAS_CHECK(cublasGemmEx(
            static_cast<cublasHandle_t>(cublas_handle_),
            CUBLAS_OP_T, CUBLAS_OP_N,
            lw.out_dim, M, lw.in_dim,
            &alpha,
            W_tc, CUDA_R_16BF, lw.in_dim,
            X, CUDA_R_16BF, lw.in_dim,
            &beta,
            Y, CUDA_R_32F, lw.out_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }

    if (lw.dtype == WeightDType::FP8) {
        if (opts_.use_h2_fp8) {
            for (int off = 0; off < M; off += 16) {
                const int chunk = std::min(16, M - off);
                launch_gemv_fp8_h2<float>(
                    lw.w_fp8, lw.s_ue8m0,
                    X + static_cast<size_t>(off) * lw.in_dim, fp8_x_h,
                    Y + static_cast<size_t>(off) * lw.out_dim,
                    chunk, lw.out_dim, lw.in_dim, false, s);
            }
        } else {
            launch_gemv_fp8_bf16<float>(lw.w_fp8, lw.s_ue8m0, X, Y, M, lw.out_dim, lw.in_dim, false, s);
        }
    } else if (lw.dtype == WeightDType::MXFP4) {
        launch_gemv_mxfp4_h2<float>(lw.w_mxfp4, lw.s_ue8m0, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim, false, s);
    } else if (lw.dtype == WeightDType::INT4) {
        if (lw.is_sym_int4) {
            const bool use_cs = (M <= 5);
            launch_gemv_sym_int4_g32_h2<float, false>(
                lw.w_int4, lw.s_sym_int4, X, fp8_x_h, Y, M, lw.out_dim, lw.in_dim,
                use_cs, s, cfg_.squared_relu_tanh_clamp_scale);
        } else {
            launch_gemv_int4_g32_h2<float>(lw.w_int4, lw.sm_int4, X, fp8_x_h, int4_gsum, Y, M, lw.out_dim, lw.in_dim, false, s);
        }
    } else if (lw.dtype == WeightDType::W3) {
        launch_gemv_w3_g32_h2<float>(lw.w_w3, X, fp8_x_h, int4_gsum, Y, M, lw.out_dim, lw.in_dim, false, s);
    } else {
        launch_gemv_bf16<float>(lw.w_bf16, X, Y, M, lw.out_dim, lw.in_dim, s);
    }
}

void NemoChonkEngine::run_linear_f32(const LinearWeight& lw, const __nv_bfloat16* X, float* Y, int M) {
    run_linear_f32_on_stream(lw, X, Y, M, stream_, d_fp8_x_h_, d_int4_gsum_);
}

void NemoChonkEngine::run_gdp(int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out, int T, bool save_ckpts) {
    const auto& w = gdp_w_[layer_slot];
    auto& st = gdp_slots_[seq_slot][layer_slot];
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[seq_slot].s_fp8 != nullptr);

    // V9 Single-Chunk 8K Prefill: when T > 4096, run GDP as 2 x 4096 sub-passes so d_gdp_qkvz_ stays 144 MiB
    // while 28x MoE runs on the FULL T=8192 single chunk!
    if (T > 4096 && !save_ckpts) {
        for (int off = 0; off < T; off += 4096) {
            const int sub_T = std::min(4096, T - off);
            run_gdp(layer_slot, seq_slot,
                    x_in + static_cast<size_t>(off) * cfg_.dim,
                    out + static_cast<size_t>(off) * cfg_.dim,
                    sub_T, false);
        }
        return;
    }

    // 1 fused 18432x3072 GEMV/TC/cuBLAS + 1 fused 96x3072 decay/beta GEMV/cuBLAS!
    if (T <= 16 && w.wqkv_gate.is_q3nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<true>(
            w.wqkv_gate.qnl_mag, w.wqkv_gate.qnl_sgn, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
    } else if (T <= 16 && w.wqkv_gate.is_q2nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<false>(
            w.wqkv_gate.qnl_mag, nullptr, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
    } else if (T <= 2 && w.wqkv_gate.is_wht16() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_wht16(
            w.wqkv_gate.wht16, w.w_decay_beta.w_bf16, x_in, d_gdp_qkvz_, d_gdp_ab_, T, 96, stream_);
    } else {
        run_linear(w.wqkv_gate, x_in, d_gdp_qkvz_, T);
        run_linear(w.w_decay_beta, x_in, d_gdp_ab_, T);
    }

    if (opts_.use_gdp_v8) {
        if (T > 32 && !save_ckpts) {
            if (use_fp8_s) {
                uint8_t* s8 = gdp_fp8_live_[seq_slot].layer_fp8(layer_slot);
                __half*  sc = gdp_fp8_live_[seq_slot].layer_scale(layer_slot);
                CHONK_CUDA_CHECK(launch_convert_gdp_state_fp8_to_fp32(s8, sc, d_gdp_S_prefill_tmp_, stream_));
                CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                    d_gdp_qkvz_, d_gdp_ab_,
                    w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                    d_gdp_S_prefill_tmp_, st.conv_q, st.conv_k, st.conv_v, d_gdp_y_, T, opts_.enable_pdl, stream_, 18432, 96));
                CHONK_CUDA_CHECK(launch_convert_gdp_state_fp32_to_fp8(d_gdp_S_prefill_tmp_, s8, sc, stream_));
            } else {
                CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                    d_gdp_qkvz_, d_gdp_ab_,
                    w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                    st.S, st.conv_q, st.conv_k, st.conv_v, d_gdp_y_, T, opts_.enable_pdl, stream_, 18432, 96));
            }
        } else if (use_fp8_s) {
            const bool use_shadow = save_ckpts && (seq_slot < kMaxMtpBatchSlots) && (gdp_fp8_shadow_[seq_slot].s_fp8 != nullptr);
            uint8_t* s8_in  = gdp_fp8_live_[seq_slot].layer_fp8(layer_slot);
            __half*  sc_in  = gdp_fp8_live_[seq_slot].layer_scale(layer_slot);
            uint8_t* s8_out = use_shadow ? gdp_fp8_shadow_[seq_slot].layer_fp8(layer_slot) : s8_in;
            __half*  sc_out = use_shadow ? gdp_fp8_shadow_[seq_slot].layer_scale(layer_slot) : sc_in;
            CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fp8s(
                d_gdp_qkvz_, d_gdp_ab_,
                w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                s8_in, sc_in, st.conv_q, st.conv_k, st.conv_v,
                s8_out, sc_out,
                use_shadow ? st.conv_q_shadow : st.conv_q,
                use_shadow ? st.conv_k_shadow : st.conv_k,
                use_shadow ? st.conv_v_shadow : st.conv_v,
                d_gdp_y_, T, 0u,
                use_shadow ? &st.delta_cache : nullptr,
                opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
        } else {
            const bool use_shadow = save_ckpts && (st.S_shadow != nullptr);
            CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fused_norm(
                d_gdp_qkvz_, d_gdp_ab_,
                w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                st.S, st.conv_q, st.conv_k, st.conv_v,
                use_shadow ? st.S_shadow : st.S,
                use_shadow ? st.conv_q_shadow : st.conv_q,
                use_shadow ? st.conv_k_shadow : st.conv_k,
                use_shadow ? st.conv_v_shadow : st.conv_v,
                d_gdp_y_, T, 0u,
                use_shadow ? &st.delta_cache : nullptr,
                opts_.enable_pdl, stream_, 18432, 96));
        }
    } else if (T >= 16 && !save_ckpts) {
        // Native SM121a Fused 3-Householder Chunk-WY GDP Prefill V2 (eliminates 16.6 GB conv DRAM round-trips!)
        ensure_gdp_chunk_ws(T);
        const auto& ws = *static_cast<GdpChunkWorkspace*>(gdp_chunk_ws_);
        launch_gdp_chunk_wy_prefill_v2(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            st.S, st.conv_q, st.conv_k, st.conv_v, ws, d_gdp_y_, T, stream_);
    } else {
        gdp_fused_recurrence_kernel<<<24, 256, 0, stream_>>>(
            d_gdp_qkvz_ + 0,      // q (3072)
            d_gdp_qkvz_ + 3072,   // k (9216)
            d_gdp_qkvz_ + 12288,  // v (4608)
            d_gdp_qkvz_ + 16896,  // z (1536)
            d_gdp_ab_ + 0,        // a_decay (24)
            d_gdp_ab_ + 24,       // b_beta (72)
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            st.S, st.conv_q, st.conv_k, st.conv_v,
            d_gdp_y_,
            save_ckpts ? st.S_ckpt : nullptr,
            save_ckpts ? st.conv_q_ckpt : nullptr,
            save_ckpts ? st.conv_k_ckpt : nullptr,
            save_ckpts ? st.conv_v_ckpt : nullptr,
            T, 18432, 96);
    }

    run_linear(w.wo, d_gdp_y_, out, T);
}

void NemoChonkEngine::run_gdp_tree(
    int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out,
    int T, uint32_t packed_parents) {

    const auto& w = gdp_w_[layer_slot];
    auto& st = gdp_slots_[seq_slot][layer_slot];
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[seq_slot].s_fp8 != nullptr);

    if (T <= 16 && w.wqkv_gate.is_q3nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<true>(
            w.wqkv_gate.qnl_mag, w.wqkv_gate.qnl_sgn, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
    } else if (T <= 16 && w.wqkv_gate.is_q2nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<false>(
            w.wqkv_gate.qnl_mag, nullptr, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
    } else if (T <= 2 && w.wqkv_gate.is_wht16() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_wht16(
            w.wqkv_gate.wht16, w.w_decay_beta.w_bf16, x_in, d_gdp_qkvz_, d_gdp_ab_, T, 96, stream_);
    } else {
        run_linear(w.wqkv_gate, x_in, d_gdp_qkvz_, T);
        run_linear(w.w_decay_beta, x_in, d_gdp_ab_, T);
    }

    if (use_fp8_s && seq_slot < kMaxMtpBatchSlots && gdp_fp8_shadow_[seq_slot].s_fp8 != nullptr) {
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fp8s(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            gdp_fp8_live_[seq_slot].layer_fp8(layer_slot), gdp_fp8_live_[seq_slot].layer_scale(layer_slot),
            st.conv_q, st.conv_k, st.conv_v,
            gdp_fp8_shadow_[seq_slot].layer_fp8(layer_slot), gdp_fp8_shadow_[seq_slot].layer_scale(layer_slot),
            st.conv_q_shadow, st.conv_k_shadow, st.conv_v_shadow,
            d_gdp_y_, T, packed_parents, &st.delta_cache, opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
    } else if (opts_.use_gdp_v8 && st.S_shadow != nullptr) {
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fused_norm(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            st.S, st.conv_q, st.conv_k, st.conv_v,
            st.S_shadow, st.conv_q_shadow, st.conv_k_shadow, st.conv_v_shadow,
            d_gdp_y_, T, packed_parents, &st.delta_cache, opts_.enable_pdl, stream_, 18432, 96));
    } else {
        gdp_fused_tree_kernel<<<24, 256, 0, stream_>>>(
            d_gdp_qkvz_ + 0,      // q (3072)
            d_gdp_qkvz_ + 3072,   // k (9216)
            d_gdp_qkvz_ + 12288,  // v (4608)
            d_gdp_qkvz_ + 16896,  // z (1536)
            d_gdp_ab_ + 0,        // a_decay (24)
            d_gdp_ab_ + 24,       // b_beta (72)
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            st.S, st.conv_q, st.conv_k, st.conv_v,
            d_gdp_y_,
            st.S_ckpt, st.conv_q_ckpt, st.conv_k_ckpt, st.conv_v_ckpt,
            T, packed_parents, 18432, 96);
    }

    run_linear(w.wo, d_gdp_y_, out, T);
}

void NemoChonkEngine::run_gdp_tree_devmask(
    int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out,
    int T, const uint32_t* d_packed_parents, const uint64_t* d_packed_anc_masks) {

    const auto& w = gdp_w_[layer_slot];
    auto& st = gdp_slots_[seq_slot][layer_slot];
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[seq_slot].s_fp8 != nullptr);

    run_linear(w.wqkv_gate, x_in, d_gdp_qkvz_, T);
    run_linear(w.w_decay_beta, x_in, d_gdp_ab_, T);

    if (use_fp8_s && seq_slot < kMaxMtpBatchSlots && gdp_fp8_shadow_[seq_slot].s_fp8 != nullptr) {
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_tree_devmask_fp8s(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            gdp_fp8_live_[seq_slot].layer_fp8(layer_slot), gdp_fp8_live_[seq_slot].layer_scale(layer_slot),
            st.conv_q, st.conv_k, st.conv_v,
            gdp_fp8_shadow_[seq_slot].layer_fp8(layer_slot), gdp_fp8_shadow_[seq_slot].layer_scale(layer_slot),
            st.conv_q_shadow, st.conv_k_shadow, st.conv_v_shadow,
            d_gdp_y_, T, d_packed_parents, d_packed_anc_masks,
            &st.delta_cache, opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
    } else {
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_tree_devmask(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            st.S, st.conv_q, st.conv_k, st.conv_v,
            st.S_shadow ? st.S_shadow : st.S,
            st.conv_q_shadow ? st.conv_q_shadow : st.conv_q,
            st.conv_k_shadow ? st.conv_k_shadow : st.conv_k,
            st.conv_v_shadow ? st.conv_v_shadow : st.conv_v,
            d_gdp_y_, T, d_packed_parents, d_packed_anc_masks,
            &st.delta_cache, opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
    }

    run_linear(w.wo, d_gdp_y_, out, T);
}

void NemoChonkEngine::run_gdp_batch(
    int layer_slot, int B, int T_per_seq,
    const __nv_bfloat16* x_in, __nv_bfloat16* out, bool save_ckpts) {

    const auto& w = gdp_w_[layer_slot];
    const auto& bp = gdp_batch_ptrs_[layer_slot];
    const int M = B * T_per_seq;
    const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (bp.d_S_fp8 != nullptr);

    if (M <= 16 && w.wqkv_gate.is_q3nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<true>(
            w.wqkv_gate.qnl_mag, w.wqkv_gate.qnl_sgn, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, M, 18432, 96, cfg_.dim, stream_);
    } else if (M <= 16 && w.wqkv_gate.is_q2nl() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_qnl<false>(
            w.wqkv_gate.qnl_mag, nullptr, w.wqkv_gate.qnl_scale, w.w_decay_beta.w_bf16,
            x_in, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, M, 18432, 96, cfg_.dim, stream_);
    } else if (M <= 2 && w.wqkv_gate.is_wht16() && w.w_decay_beta.dtype == WeightDType::BF16) {
        launch_gdp_wqkvg_and_ab_wht16(
            w.wqkv_gate.wht16, w.w_decay_beta.w_bf16, x_in, d_gdp_qkvz_, d_gdp_ab_, M, 96, stream_);
    } else {
        run_linear(w.wqkv_gate, x_in, d_gdp_qkvz_, M);
        run_linear(w.w_decay_beta, x_in, d_gdp_ab_, M);
    }

    if (use_fp8_s) {
        const bool use_shadow = save_ckpts && (bp.d_S_fp8_shadow != nullptr);
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_batch_fp8s(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            d_batch_slots_,
            bp.d_S_fp8, bp.d_S_sc, bp.d_cq, bp.d_ck, bp.d_cv,
            use_shadow ? bp.d_S_fp8_shadow : bp.d_S_fp8,
            use_shadow ? bp.d_S_sc_shadow  : bp.d_S_sc,
            use_shadow ? bp.d_cq_shadow    : bp.d_cq,
            use_shadow ? bp.d_ck_shadow    : bp.d_ck,
            use_shadow ? bp.d_cv_shadow    : bp.d_cv,
            d_gdp_y_, B, T_per_seq,
            use_shadow ? bp.d_slot_caches : nullptr,
            opts_.enable_pdl, stream_, 18432, 96));
    } else if (opts_.use_gdp_v8) {
        const bool use_shadow = save_ckpts && (bp.d_S_shadow != nullptr);
        CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_batch(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            d_batch_slots_,
            bp.d_S, bp.d_cq, bp.d_ck, bp.d_cv,
            use_shadow ? bp.d_S_shadow : bp.d_S,
            use_shadow ? bp.d_cq_shadow : bp.d_cq,
            use_shadow ? bp.d_ck_shadow : bp.d_ck,
            use_shadow ? bp.d_cv_shadow : bp.d_cv,
            d_gdp_y_, B, T_per_seq,
            use_shadow ? bp.d_slot_caches : nullptr,
            opts_.enable_pdl, stream_, 18432, 96));
    } else {
        gdp_fused_recurrence_batch_kernel<<<dim3(24, B), 256, 0, stream_>>>(
            d_gdp_qkvz_, d_gdp_ab_,
            w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
            d_batch_slots_,
            bp.d_S, bp.d_cq, bp.d_ck, bp.d_cv,
            d_gdp_y_,
            save_ckpts ? bp.d_S_ckpt : nullptr,
            save_ckpts ? bp.d_cq_ckpt : nullptr,
            save_ckpts ? bp.d_ck_ckpt : nullptr,
            save_ckpts ? bp.d_cv_ckpt : nullptr,
            T_per_seq);
    }

    run_linear(w.wo, d_gdp_y_, out, M);
}

void NemoChonkEngine::run_dsa(
    const DsaLayerWeights& w, DsaLayerState& st,
    const __nv_bfloat16* x_in, __nv_bfloat16* out, int T, int kv_pos, int seq_slot, const int32_t* d_kv_pos_ptr, bool is_mtp) {

    const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);

    // 1. Fused QKV projection (4608x3072 MXFP8 in 1 launch!)
    run_linear(w.wqkv, x_in, d_dsa_qkv_, T);
    const __nv_bfloat16* q_ptr = d_dsa_qkv_ + 0;
    const __nv_bfloat16* k_ptr = d_dsa_qkv_ + 4096;
    const __nv_bfloat16* v_ptr = d_dsa_qkv_ + 4352;
    if (T > 1) {
        size_t total = static_cast<size_t>(T) * 4608;
        split_dsa_qkv_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
            d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T);
        q_ptr = d_dsa_q_; k_ptr = d_dsa_k_; v_ptr = d_dsa_v_;
    }

    // 2. Write Paged KV cache (Trunk: FP8 528B/tok; MTP: FP8 when mtp_fp8_kv else BF16)
    if (d_kv_pos_ptr != nullptr) {
        if (st.fp8_kv) {
            dsa_kv_write_fp8_dpos_kernel<<<T, 128, 0, stream_>>>(k_ptr, v_ptr, st.kv_fp8, d_kv_pos_ptr, T, pt_gpu);
        } else {
            dsa_kv_write_bf16_dpos_kernel<<<T, 256, 0, stream_>>>(k_ptr, v_ptr, st.k_bf16, st.v_bf16, d_kv_pos_ptr, T, pt_gpu);
        }
    } else {
        if (st.fp8_kv) {
            dsa_kv_write_fp8_kernel<<<T, 128, 0, stream_>>>(k_ptr, v_ptr, st.kv_fp8, kv_pos, T, pt_gpu);
        } else {
            dsa_kv_write_bf16_kernel<<<T, 256, 0, stream_>>>(k_ptr, v_ptr, st.k_bf16, st.v_bf16, kv_pos, T, pt_gpu);
        }
    }

    const bool identity_paged = (d_kv_pos_ptr == nullptr) && is_slot_identity_paged(seq_slot, kv_pos + T);

    // 3. 4-Head FP8 Lightning Indexer (exact SPEC.md §5.4)
    //    V7 Zero-KL MTP Bypass: Skip all 8 indexer kernels on MTP drafter (dense <= 2048, sink+local window > 2048 -> 0.0000 trunk KL!)
    if (is_mtp) {
        if (d_kv_pos_ptr == nullptr && T >= 16 && identity_paged) {
            const int T_dense  = std::min(T, std::max(0, cfg_.dsa.topk - kv_pos));
            const int T_sparse = T - T_dense;
            if (T_dense > 0) {
                if (st.fp8_kv) {
                    launch_dsa_dense_mqa_tc16_prefill<true>(q_ptr, st.kv_fp8, nullptr, nullptr, d_dsa_o_, kv_pos, T_dense, stream_);
                } else {
                    launch_dsa_dense_mqa_tc16_prefill<false>(q_ptr, nullptr, st.k_bf16, st.v_bf16, d_dsa_o_, kv_pos, T_dense, stream_);
                }
            }
            if (T_sparse > 0) {
                mtp_local_window_topk_kernel<<<T_sparse, 256, 0, stream_>>>(
                    d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                    d_idx_topk_len_ + T_dense, kv_pos + T_dense, nullptr, cfg_.dsa.topk, T_sparse);
                if (st.fp8_kv) {
                    dsa_sparse_mqa_tc16_prefill_kernel<true><<<T_sparse, 128, 0, stream_>>>(
                        q_ptr + static_cast<size_t>(T_dense) * 4096, st.kv_fp8, nullptr, nullptr,
                        d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                        d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                        cfg_.dsa.topk, T_sparse);
                } else {
                    dsa_sparse_mqa_tc16_prefill_kernel<false><<<T_sparse, 128, 0, stream_>>>(
                        q_ptr + static_cast<size_t>(T_dense) * 4096, nullptr, st.k_bf16, st.v_bf16,
                        d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                        d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                        cfg_.dsa.topk, T_sparse);
                }
            }
            run_linear(w.wo, d_dsa_o_, out, T);
            return;
        }
        mtp_local_window_topk_kernel<<<T, 256, 0, stream_>>>(
            d_idx_topk_, d_idx_topk_len_, kv_pos, d_kv_pos_ptr, cfg_.dsa.topk, T);
    } else {
        // V7 Zero-KL Trunk Prefill Bypass: when non-graph (d_kv_pos_ptr == nullptr) and kv_pos + T <= topk (2048),
        // skip indexer Q/weights projections (idx_weights_proj + idx_q_norm + idx_wq_b) while still populating st.idx_k_fp8!
        const bool skip_idx_q = (d_kv_pos_ptr == nullptr) && (kv_pos + T <= cfg_.dsa.topk);
        const bool wqkv_used_qmma = opts_.use_prefill_v8 && w.wqkv.dtype == WeightDType::FP8 && T >= 64;
        const bool can_reuse_dsa_x = opts_.use_nvfp4_prefill && !wqkv_used_qmma && T >= 32 && ((T & 15) == 0) &&
                                     !w.wqkv.is_q3nl() && !w.wqkv.is_q2nl() && !w.wqkv.is_wht16() &&
                                     !w.idx_wk.is_q3nl() && !w.idx_wk.is_q2nl() && !w.idx_wk.is_wht16();
        run_linear(w.idx_wk, x_in, d_idx_k_raw_, T, false, can_reuse_dsa_x); // un-LayerNormed x_in!
        layernorm_bf16_kernel<<<T, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, T);
        if (!skip_idx_q) {
            run_linear(w.idx_weights_proj, x_in, d_idx_w_, T, false, can_reuse_dsa_x);
            if (opts_.use_prefill_v8 && T >= 64 && (T & 15) == 0 && w.idx_wq_b.dtype == WeightDType::FP8 &&
                d_qmma_x_e4m3_ != nullptr && d_qmma_x_sf_T_ != nullptr && d_qmma_w_sf_T_ != nullptr) {
                // V8 Fused LayerNorm + MXFP8 Quant -> Native QMMA.SF.16832 (eliminates intermediate BF16 round-trip!)
                launch_layernorm_quant_mxfp8(
                    x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_qmma_x_e4m3_, d_qmma_x_sf_T_,
                    T, cfg_.dim, cfg_.dsa.norm_eps, stream_);
                launch_dense_prefill_mxfp8_qmma(
                    w.idx_wq_b.w_fp8, w.idx_wq_b.s_ue8m0, nullptr,
                    d_qmma_x_e4m3_, d_qmma_x_sf_T_, d_idx_q_, d_qmma_w_sf_T_,
                    T, w.idx_wq_b.out_dim, w.idx_wq_b.in_dim, false, false, 16.0f, stream_);
            } else {
                const int ln_tpb = (cfg_.dim == 3072) ? 384 : 256;
                layernorm_bf16_kernel<<<T, ln_tpb, 0, stream_>>>(x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_idx_qin_, cfg_.dim, cfg_.dsa.norm_eps, T);
                run_linear(w.idx_wq_b, d_idx_qin_, d_idx_q_, T);
            }
        }

        if (d_kv_pos_ptr == nullptr && T >= 16 && identity_paged) {
            // First-2048 Dense Flash-SDPA Split + Native FP8 m16n8k32 Indexer on sparse tail!
            if (skip_idx_q) {
                dsa_indexer_pack_k_only_kernel<<<T, 32, 0, stream_>>>(
                    d_idx_k_, st.idx_k_fp8, st.idx_k_scale, kv_pos, T, pt_gpu);
            } else {
                dsa_indexer_pack_qk_kernel<<<T, 160, 0, stream_>>>(
                    d_idx_q_, d_idx_k_, d_idx_w_,
                    d_idx_q_fp8_, d_idx_w_tilde_,
                    st.idx_k_fp8, st.idx_k_scale, kv_pos, T, pt_gpu);
            }
            const int T_dense  = std::min(T, std::max(0, cfg_.dsa.topk - kv_pos));
            const int T_sparse = T - T_dense;
            if (T_dense > 0) {
                if (st.fp8_kv) {
                    launch_dsa_dense_mqa_fp8_g2_prefill(q_ptr, st.kv_fp8, d_dsa_o_, kv_pos, T_dense, stream_);
                } else {
                    launch_dsa_dense_mqa_tc16_prefill<false>(q_ptr, nullptr, st.k_bf16, st.v_bf16, d_dsa_o_, kv_pos, T_dense, stream_);
                }
            }
            if (T_sparse > 0) {
                for (int t0 = 0; t0 < T_sparse; t0 += kIdxScoreTile) {
                    const int bt = std::min(kIdxScoreTile, T_sparse - t0);
                    const int sp_pos = kv_pos + T_dense + t0;
                    const int max_pos_end = sp_pos + bt;
                    const int score_stride = std::min(opts_.max_seq_len, (max_pos_end + 15) & ~15);
                    dim3 sgrid((max_pos_end + 63) / 64, (bt + 15) / 16);
                    dsa_indexer_score_tc_prefill_kernel<<<sgrid, 128, 0, stream_>>>(
                        d_idx_q_fp8_ + static_cast<size_t>(T_dense + t0) * 512,
                        d_idx_w_tilde_ + static_cast<size_t>(T_dense + t0) * 4,
                        st.idx_k_fp8, st.idx_k_scale,
                        d_idx_scores_,
                        sp_pos, score_stride, bt);
                    launch_dsa_indexer_select_topk(
                        d_idx_scores_,
                        d_idx_topk_ + static_cast<size_t>(T_dense + t0) * cfg_.dsa.topk,
                        d_idx_topk_len_ + T_dense + t0, sp_pos, score_stride, cfg_.dsa.topk, bt, stream_);
                }
                if (st.fp8_kv) {
                    launch_dsa_sparse_mqa_union_g2_prefill(
                        q_ptr + static_cast<size_t>(T_dense) * 4096, st.kv_fp8,
                        d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                        d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                        cfg_.dsa.topk, T_sparse, nullptr, stream_);
                } else {
                    dsa_sparse_mqa_tc16_prefill_kernel<false><<<T_sparse, 128, 0, stream_>>>(
                        q_ptr + static_cast<size_t>(T_dense) * 4096, nullptr, st.k_bf16, st.v_bf16,
                        d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                        d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                        cfg_.dsa.topk, T_sparse);
                }
            }
            run_linear(w.wo, d_dsa_o_, out, T);
            return;
        }
        if (d_kv_pos_ptr != nullptr) {
            dsa_indexer_pack_qk_dpos_kernel<<<T, 160, 0, stream_>>>(
                d_idx_q_, d_idx_k_, d_idx_w_,
                d_idx_q_fp8_, d_idx_w_tilde_,
                st.idx_k_fp8, st.idx_k_scale, d_kv_pos_ptr, T, pt_gpu);
            if (opts_.use_dsa_v8 && T >= 2 && T <= 16 && d_dsa_seq_lens_ != nullptr) {
                build_dsa_seq_lens_single_kernel<<<1, 32, 0, stream_>>>(d_kv_pos_ptr, 0, T, d_dsa_seq_lens_);
                launch_dsa_grouped_indexer_hmma(
                    d_idx_q_, d_idx_w_, st.idx_k_fp8, st.idx_k_scale,
                    pt_gpu, nullptr, d_dsa_seq_lens_, d_idx_scores_,
                    1, T, max_pages_per_seq_, opts_.max_seq_len, stream_, /*skip_if_le_topk=*/true);
            } else {
                dsa_indexer_score_dpos_kernel<<<dim3(128, T), 128, 0, stream_>>>(
                    d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale,
                    d_idx_scores_, d_kv_pos_ptr, opts_.max_seq_len, cfg_.dsa.topk, T, pt_gpu);
            }
            dsa_indexer_select_topk_dpos_kernel<<<T, 256, 0, stream_>>>(
                d_idx_scores_, d_idx_topk_, d_idx_topk_len_, d_kv_pos_ptr, opts_.max_seq_len, cfg_.dsa.topk, T);
        } else {
            if (skip_idx_q) {
                dsa_indexer_pack_k_only_kernel<<<T, 32, 0, stream_>>>(
                    d_idx_k_, st.idx_k_fp8, st.idx_k_scale, kv_pos, T, pt_gpu);
            } else {
                dsa_indexer_pack_qk_kernel<<<T, 160, 0, stream_>>>(
                    d_idx_q_, d_idx_k_, d_idx_w_,
                    d_idx_q_fp8_, d_idx_w_tilde_,
                    st.idx_k_fp8, st.idx_k_scale, kv_pos, T, pt_gpu);
            }
            const int max_pos_end_all = kv_pos + T;
            for (int t0 = 0; t0 < T; t0 += kIdxScoreTile) {
                const int bt = std::min(kIdxScoreTile, T - t0);
                const int cur_pos = kv_pos + t0;
                const int cur_end = cur_pos + bt;
                const int score_stride = std::min(opts_.max_seq_len, (cur_end + 15) & ~15);
                if (max_pos_end_all > cfg_.dsa.topk) {
                    if (bt >= 16 && identity_paged) {
                        // Zero-copy identity-paged fast path -> SM121 TC Indexer!
                        dim3 sgrid((cur_end + 63) / 64, (bt + 15) / 16);
                        dsa_indexer_score_tc_prefill_kernel<<<sgrid, 128, 0, stream_>>>(
                            d_idx_q_fp8_ + static_cast<size_t>(t0) * 512,
                            d_idx_w_tilde_ + static_cast<size_t>(t0) * 4,
                            st.idx_k_fp8, st.idx_k_scale,
                            d_idx_scores_, cur_pos, score_stride, bt);
                    } else {
                        dim3 sgrid((cur_end + 127) / 128, bt);
                        dsa_indexer_score_kernel<<<sgrid, 128, 0, stream_>>>(
                            d_idx_q_fp8_ + static_cast<size_t>(t0) * 512,
                            d_idx_w_tilde_ + static_cast<size_t>(t0) * 4,
                            st.idx_k_fp8, st.idx_k_scale,
                            d_idx_scores_, cur_pos, score_stride, bt, pt_gpu);
                    }
                }
                dsa_indexer_select_topk_kernel<<<bt, 256, 0, stream_>>>(
                    d_idx_scores_,
                    d_idx_topk_ + static_cast<size_t>(t0) * cfg_.dsa.topk,
                    d_idx_topk_len_ + t0, cur_pos, score_stride, cfg_.dsa.topk, bt);
            }
        }
    }

    // 4. Single-Kernel Sparse-MQA Attention (16 Q heads sharing 1 KV head)
    if (T >= 16) {
        if (identity_paged) {
            if (st.fp8_kv) {
                launch_dsa_sparse_mqa_union_g2_prefill(
                    q_ptr, st.kv_fp8, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, nullptr, stream_);
            } else {
                dsa_sparse_mqa_tc16_prefill_kernel<false><<<T, 128, 0, stream_>>>(
                    q_ptr, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T);
            }
        } else {
            if (st.fp8_kv) {
                launch_dsa_sparse_mqa_union_g2_prefill(
                    q_ptr, st.kv_fp8, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu, stream_);
            } else {
                dsa_sparse_mqa_tc16_paged_prefill_kernel<false><<<T, 128, 0, stream_>>>(
                    q_ptr, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, pt_gpu, d_dsa_o_, cfg_.dsa.topk, T);
            }
        }
    } else if (opts_.use_dsa_v8 && st.fp8_kv && T <= 64) {
        launch_dsa_splitk_mqa(
            q_ptr, st.kv_fp8, pt_gpu, nullptr, d_idx_topk_, d_idx_topk_len_,
            d_dsa_o_, T, max_pages_per_seq_, cfg_.dsa.topk, 0, stream_);
    } else if (st.fp8_kv) {
        dsa_sparse_mqa_kernel<true><<<T, 512, 0, stream_>>>(
            q_ptr, st.kv_fp8, nullptr, nullptr, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu);
    } else {
        dsa_sparse_mqa_kernel<false><<<T, 512, 0, stream_>>>(
            q_ptr, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu);
    }

    // 5. Output projection (MXFP8)
    run_linear(w.wo, d_dsa_o_, out, T);
}

void NemoChonkEngine::run_dsa_prefill_projs(
    const DsaLayerWeights& w, DsaLayerState& st,
    const __nv_bfloat16* x_in, int T, int kv_pos, int seq_slot) {

    const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);
    run_linear(w.wqkv, x_in, d_dsa_qkv_, T);
    const size_t total = static_cast<size_t>(T) * 4608;
    split_dsa_qkv_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
        d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T);
    if (st.fp8_kv) {
        dsa_kv_write_fp8_kernel<<<T, 128, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.kv_fp8, kv_pos, T, pt_gpu);
    } else {
        dsa_kv_write_bf16_kernel<<<T, 256, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.k_bf16, st.v_bf16, kv_pos, T, pt_gpu);
    }
    const bool wqkv_used_qmma = opts_.use_prefill_v8 && w.wqkv.dtype == WeightDType::FP8 && T >= 64;
    const bool can_reuse_dsa_x = opts_.use_nvfp4_prefill && !wqkv_used_qmma && T >= 32 && ((T & 15) == 0) &&
                                 !w.wqkv.is_q3nl() && !w.wqkv.is_q2nl() && !w.wqkv.is_wht16() &&
                                 !w.idx_wk.is_q3nl() && !w.idx_wk.is_q2nl() && !w.idx_wk.is_wht16();
    run_linear(w.idx_wk, x_in, d_idx_k_raw_, T, false, can_reuse_dsa_x);
    layernorm_bf16_kernel<<<T, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_weights_proj, x_in, d_idx_w_, T, false, can_reuse_dsa_x);
    const int ln_tpb = (cfg_.dim == 3072) ? 384 : 256;
    layernorm_bf16_kernel<<<T, ln_tpb, 0, stream_>>>(x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_idx_qin_, cfg_.dim, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_wq_b, d_idx_qin_, d_idx_q_, T);
}

void NemoChonkEngine::run_dsa_prefill_attn_on_stream(
    DsaLayerState& st, int T, int kv_pos, int seq_slot, cudaStream_t s) {

    const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);
    const bool identity_paged = is_slot_identity_paged(seq_slot, kv_pos + T);
    dsa_indexer_pack_qk_kernel<<<T, 160, 0, s>>>(
        d_idx_q_, d_idx_k_, d_idx_w_,
        d_idx_q_fp8_, d_idx_w_tilde_,
        st.idx_k_fp8, st.idx_k_scale, kv_pos, T, pt_gpu);
    if (identity_paged) {
        const int T_dense  = std::min(T, std::max(0, cfg_.dsa.topk - kv_pos));
        const int T_sparse = T - T_dense;
        if (T_dense > 0) {
            if (st.fp8_kv) {
                launch_dsa_dense_mqa_fp8_g2_prefill(d_dsa_q_, st.kv_fp8, d_dsa_o_, kv_pos, T_dense, s);
            } else {
                launch_dsa_dense_mqa_tc16_prefill<false>(d_dsa_q_, nullptr, st.k_bf16, st.v_bf16, d_dsa_o_, kv_pos, T_dense, s);
            }
        }
        if (T_sparse > 0) {
            for (int t0 = 0; t0 < T_sparse; t0 += kIdxScoreTile) {
                const int bt = std::min(kIdxScoreTile, T_sparse - t0);
                const int sp_pos = kv_pos + T_dense + t0;
                const int max_pos_end = sp_pos + bt;
                const int score_stride = std::min(opts_.max_seq_len, (max_pos_end + 15) & ~15);
                dim3 sgrid((max_pos_end + 63) / 64, (bt + 15) / 16);
                dsa_indexer_score_tc_prefill_kernel<<<sgrid, 128, 0, s>>>(
                    d_idx_q_fp8_ + static_cast<size_t>(T_dense + t0) * 512,
                    d_idx_w_tilde_ + static_cast<size_t>(T_dense + t0) * 4,
                    st.idx_k_fp8, st.idx_k_scale,
                    d_idx_scores_, sp_pos, score_stride, bt);
                launch_dsa_indexer_select_topk(
                    d_idx_scores_,
                    d_idx_topk_ + static_cast<size_t>(T_dense + t0) * cfg_.dsa.topk,
                    d_idx_topk_len_ + T_dense + t0, sp_pos, score_stride, cfg_.dsa.topk, bt, s);
            }
            if (st.fp8_kv) {
                launch_dsa_sparse_mqa_union_g2_prefill(
                    d_dsa_q_ + static_cast<size_t>(T_dense) * 4096, st.kv_fp8,
                    d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                    d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                    cfg_.dsa.topk, T_sparse, nullptr, s);
            } else {
                dsa_sparse_mqa_tc16_prefill_kernel<false><<<T_sparse, 128, 0, s>>>(
                    d_dsa_q_ + static_cast<size_t>(T_dense) * 4096, nullptr, st.k_bf16, st.v_bf16,
                    d_idx_topk_ + static_cast<size_t>(T_dense) * cfg_.dsa.topk,
                    d_idx_topk_len_ + T_dense, d_dsa_o_ + static_cast<size_t>(T_dense) * 4096,
                    cfg_.dsa.topk, T_sparse);
            }
        }
        return;
    }
    const int max_pos_end_all = kv_pos + T;
    for (int t0 = 0; t0 < T; t0 += kIdxScoreTile) {
        const int bt = std::min(kIdxScoreTile, T - t0);
        const int cur_pos = kv_pos + t0;
        const int cur_end = cur_pos + bt;
        const int score_stride = std::min(opts_.max_seq_len, (cur_end + 15) & ~15);
        if (max_pos_end_all > cfg_.dsa.topk) {
            dim3 sgrid((cur_end + 127) / 128, bt);
            dsa_indexer_score_kernel<<<sgrid, 128, 0, s>>>(
                d_idx_q_fp8_ + static_cast<size_t>(t0) * 512,
                d_idx_w_tilde_ + static_cast<size_t>(t0) * 4,
                st.idx_k_fp8, st.idx_k_scale,
                d_idx_scores_, cur_pos, score_stride, bt, pt_gpu);
        }
        launch_dsa_indexer_select_topk(
            d_idx_scores_,
            d_idx_topk_ + static_cast<size_t>(t0) * cfg_.dsa.topk,
            d_idx_topk_len_ + t0, cur_pos, score_stride, cfg_.dsa.topk, bt, s);
    }
    if (st.fp8_kv) {
        launch_dsa_sparse_mqa_union_g2_prefill(
            d_dsa_q_, st.kv_fp8, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu, s);
    } else {
        dsa_sparse_mqa_tc16_paged_prefill_kernel<false><<<T, 128, 0, s>>>(
            d_dsa_q_, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, pt_gpu, d_dsa_o_, cfg_.dsa.topk, T);
    }
}

void NemoChonkEngine::run_dsa_tree(
    const DsaLayerWeights& w, DsaLayerState& st,
    const __nv_bfloat16* x_in, __nv_bfloat16* out,
    int T, int seq_slot, const int32_t* d_kv_pos_ptr, uint64_t packed_anc_masks) {

    const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);

    // 1. Fused QKV projection + split
    run_linear(w.wqkv, x_in, d_dsa_qkv_, T);
    const size_t total = static_cast<size_t>(T) * 4608;
    split_dsa_qkv_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
        d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T);

    // 2. Write all T tree nodes into Paged KV cache at kv_pos + 0 .. kv_pos + T - 1
    if (st.fp8_kv) {
        dsa_kv_write_fp8_dpos_kernel<<<T, 128, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.kv_fp8, d_kv_pos_ptr, T, pt_gpu);
    } else {
        dsa_kv_write_bf16_dpos_kernel<<<T, 256, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.k_bf16, st.v_bf16, d_kv_pos_ptr, T, pt_gpu);
    }

    // 3. 4-Head FP8 Lightning Indexer with exact Tree-Causal Ancestor Masking!
    const int ln_tpb = (cfg_.dim == 3072) ? 384 : 256;
    layernorm_bf16_kernel<<<T, ln_tpb, 0, stream_>>>(x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_idx_qin_, cfg_.dim, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_wq_b, d_idx_qin_, d_idx_q_, T);
    run_linear(w.idx_wk, x_in, d_idx_k_raw_, T);
    layernorm_bf16_kernel<<<T, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_weights_proj, x_in, d_idx_w_, T);

    dsa_indexer_pack_qk_dpos_kernel<<<T, 160, 0, stream_>>>(
        d_idx_q_, d_idx_k_, d_idx_w_,
        d_idx_q_fp8_, d_idx_w_tilde_,
        st.idx_k_fp8, st.idx_k_scale, d_kv_pos_ptr, T, pt_gpu);
    dsa_indexer_score_tree_dpos_kernel<<<dim3(128, T), 128, 0, stream_>>>(
        d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale,
        d_idx_scores_, d_kv_pos_ptr, opts_.max_seq_len, cfg_.dsa.topk, T, packed_anc_masks, pt_gpu);
    dsa_indexer_select_topk_tree_dpos_kernel<<<T, 256, 0, stream_>>>(
        d_idx_scores_, d_idx_topk_, d_idx_topk_len_, d_kv_pos_ptr, opts_.max_seq_len, cfg_.dsa.topk, T, packed_anc_masks);

    // 4. Single-Kernel Sparse-MQA (NoPE -> ZERO changes needed!)
    if (opts_.use_dsa_v8 && st.fp8_kv && T <= 64) {
        launch_dsa_splitk_mqa(
            d_dsa_q_, st.kv_fp8, pt_gpu, nullptr, d_idx_topk_, d_idx_topk_len_,
            d_dsa_o_, T, max_pages_per_seq_, cfg_.dsa.topk, 0, stream_);
    } else if (st.fp8_kv) {
        dsa_sparse_mqa_kernel<true><<<T, 512, 0, stream_>>>(
            d_dsa_q_, st.kv_fp8, nullptr, nullptr, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu);
    } else {
        dsa_sparse_mqa_kernel<false><<<T, 512, 0, stream_>>>(
            d_dsa_q_, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, d_dsa_o_, cfg_.dsa.topk, T, pt_gpu);
    }

    // 5. Output projection
    run_linear(w.wo, d_dsa_o_, out, T);
}

void NemoChonkEngine::run_dsa_tree_devmask(
    const DsaLayerWeights& w, DsaLayerState& st,
    const __nv_bfloat16* x_in, __nv_bfloat16* out,
    int T, int seq_slot, const int32_t* d_kv_pos_ptr, const uint64_t* d_packed_anc_masks) {

    const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);

    run_linear(w.wqkv, x_in, d_dsa_qkv_, T);
    const size_t total = static_cast<size_t>(T) * 4608;
    split_dsa_qkv_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
        d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T);

    if (st.fp8_kv) {
        dsa_kv_write_fp8_dpos_kernel<<<T, 128, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.kv_fp8, d_kv_pos_ptr, T, pt_gpu);
    } else {
        dsa_kv_write_bf16_dpos_kernel<<<T, 256, 0, stream_>>>(d_dsa_k_, d_dsa_v_, st.k_bf16, st.v_bf16, d_kv_pos_ptr, T, pt_gpu);
    }

    const int ln_tpb = (cfg_.dim == 3072) ? 384 : 256;
    layernorm_bf16_kernel<<<T, ln_tpb, 0, stream_>>>(x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_idx_qin_, cfg_.dim, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_wq_b, d_idx_qin_, d_idx_q_, T);
    run_linear(w.idx_wk, x_in, d_idx_k_raw_, T);
    layernorm_bf16_kernel<<<T, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, T);
    run_linear(w.idx_weights_proj, x_in, d_idx_w_, T);

    dsa_indexer_pack_qk_dpos_kernel<<<T, 160, 0, stream_>>>(
        d_idx_q_, d_idx_k_, d_idx_w_,
        d_idx_q_fp8_, d_idx_w_tilde_,
        st.idx_k_fp8, st.idx_k_scale, d_kv_pos_ptr, T, pt_gpu);

    CHONK_CUDA_CHECK(launch_dsa_tree_mqa_devmask(
        st.fp8_kv,
        d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale,
        d_idx_scores_, d_idx_topk_, d_idx_topk_len_,
        d_dsa_q_, st.kv_fp8, st.k_bf16, st.v_bf16, d_dsa_o_,
        d_kv_pos_ptr, d_packed_anc_masks,
        opts_.max_seq_len, cfg_.dsa.topk, T, pt_gpu, stream_));

    run_linear(w.wo, d_dsa_o_, out, T);
}

void NemoChonkEngine::run_dsa_batch(
    const DsaLayerWeights& w, DsaLayerState& st,
    const __nv_bfloat16* x_in, __nv_bfloat16* out,
    int B, int T_per_seq, const int32_t* d_batch_pos_ptr, const int32_t* d_valid_lens, bool is_mtp) {

    const int M = B * T_per_seq;
    run_linear(w.wqkv, x_in, d_dsa_qkv_, M);
    const __nv_bfloat16* q_ptr = d_dsa_qkv_ + 0;
    const __nv_bfloat16* k_ptr = d_dsa_qkv_ + 4096;
    const __nv_bfloat16* v_ptr = d_dsa_qkv_ + 4352;
    if (M > 1) {
        size_t total = static_cast<size_t>(M) * 4608;
        split_dsa_qkv_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
            d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, M);
        q_ptr = d_dsa_q_; k_ptr = d_dsa_k_; v_ptr = d_dsa_v_;
    }

    if (st.fp8_kv) {
        dsa_kv_write_fp8_paged_batch_kernel<<<M, 128, 0, stream_>>>(
            k_ptr, v_ptr, st.kv_fp8, d_batch_pos_ptr, d_batch_slots_, d_page_tables_,
            max_pages_per_seq_, T_per_seq, d_valid_lens);
    } else {
        dsa_kv_write_bf16_paged_batch_kernel<<<M, 256, 0, stream_>>>(
            k_ptr, v_ptr, st.k_bf16, st.v_bf16, d_batch_pos_ptr, d_batch_slots_, d_page_tables_,
            max_pages_per_seq_, T_per_seq, d_valid_lens);
    }

    const bool use_dsa_v8_batch = opts_.use_dsa_v8 && M <= kMaxBatchSlots &&
                                  d_dsa_seq_lens_ != nullptr && d_dsa_row_slots_ != nullptr;
    if (use_dsa_v8_batch) {
        build_dsa_seq_lens_and_row_slots_batch_kernel<<<(M + 63) / 64, 64, 0, stream_>>>(
            d_batch_pos_ptr, d_batch_slots_, d_valid_lens, B, T_per_seq, d_dsa_seq_lens_, d_dsa_row_slots_);
    }

    if (is_mtp) {
        mtp_local_window_topk_batch_kernel<<<M, 256, 0, stream_>>>(
            d_idx_topk_, d_idx_topk_len_, d_batch_pos_ptr, cfg_.dsa.topk, T_per_seq, d_valid_lens);
    } else {
        const int ln_tpb = (cfg_.dim == 3072) ? 384 : 256;
        layernorm_bf16_kernel<<<M, ln_tpb, 0, stream_>>>(x_in, w.idx_q_norm_w, w.idx_q_norm_b, d_idx_qin_, cfg_.dim, cfg_.dsa.norm_eps, M);
        run_linear(w.idx_wq_b, d_idx_qin_, d_idx_q_, M);
        run_linear(w.idx_wk, x_in, d_idx_k_raw_, M);
        layernorm_bf16_kernel<<<M, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, M);
        run_linear(w.idx_weights_proj, x_in, d_idx_w_, M);

        dsa_indexer_pack_qk_paged_batch_kernel<<<M, 160, 0, stream_>>>(
            d_idx_q_, d_idx_k_, d_idx_w_, d_idx_q_fp8_, d_idx_w_tilde_,
            st.idx_k_fp8, st.idx_k_scale, d_batch_pos_ptr, d_batch_slots_, d_page_tables_,
            max_pages_per_seq_, T_per_seq, d_valid_lens);
        if (use_dsa_v8_batch && T_per_seq <= 16) {
            launch_dsa_grouped_indexer_hmma(
                d_idx_q_, d_idx_w_, st.idx_k_fp8, st.idx_k_scale,
                d_page_tables_, d_batch_slots_, d_dsa_seq_lens_, d_idx_scores_,
                B, T_per_seq, max_pages_per_seq_, opts_.max_seq_len, stream_, /*skip_if_le_topk=*/true);
        } else {
            dsa_indexer_score_paged_batch_kernel<<<dim3(128, M), 128, 0, stream_>>>(
                d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale, d_idx_scores_,
                d_batch_pos_ptr, d_batch_slots_, d_page_tables_, max_pages_per_seq_,
                opts_.max_seq_len, cfg_.dsa.topk, T_per_seq, d_valid_lens);
        }
        dsa_indexer_select_topk_batch_kernel<<<M, 256, 0, stream_>>>(
            d_idx_scores_, d_idx_topk_, d_idx_topk_len_, d_batch_pos_ptr,
            opts_.max_seq_len, cfg_.dsa.topk, T_per_seq, d_valid_lens);
    }

    if (use_dsa_v8_batch && st.fp8_kv) {
        launch_dsa_splitk_mqa(
            q_ptr, st.kv_fp8, d_page_tables_, d_dsa_row_slots_, d_idx_topk_, d_idx_topk_len_,
            d_dsa_o_, M, max_pages_per_seq_, cfg_.dsa.topk, 0, stream_);
    } else if (st.fp8_kv) {
        dsa_sparse_mqa_paged_batch_kernel<true><<<M, 512, 0, stream_>>>(
            q_ptr, st.kv_fp8, nullptr, nullptr, d_idx_topk_, d_idx_topk_len_,
            d_batch_slots_, d_page_tables_, max_pages_per_seq_, d_dsa_o_, cfg_.dsa.topk, T_per_seq);
    } else {
        dsa_sparse_mqa_paged_batch_kernel<false><<<M, 512, 0, stream_>>>(
            q_ptr, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_,
            d_batch_slots_, d_page_tables_, max_pages_per_seq_, d_dsa_o_, cfg_.dsa.topk, T_per_seq);
    }

    run_linear(w.wo, d_dsa_o_, out, M);
}

bool NemoChonkEngine::run_moe_wht64_experts(const ShortcutMoeWeights& w, int T, bool adaptive_moe, int moe_slot, cudaStream_t s) {
    cudaStream_t strm = (s != nullptr) ? s : stream_;
    const int K_lat = cfg_.moe.expert_latent_dim;
    const int N_mid = cfg_.moe.expert_hidden_dim;
    const bool is_mtp = (moe_slot < 0);
    const int layer_k_min = is_mtp
        ? std::max(1, std::min(10, opts_.mtp_moe_k))
        : compute_layer_k_min(moe_slot, opts_.moe_k_min, opts_.moe_k_schedule, cfg_.num_moe_layers);
    const float layer_tail = is_mtp
        ? 1.0f
        : compute_layer_tail_thresh(moe_slot, opts_.moe_tail_thresh, opts_.moe_k_schedule, cfg_.num_moe_layers);
    const float layer_mass = (!is_mtp && opts_.moe_mass_thresh > 0.0f && opts_.moe_mass_thresh < 1.0f)
        ? opts_.moe_mass_thresh : 0.0f;
    const size_t x_groups = static_cast<size_t>(T) * static_cast<size_t>(K_lat >> 6);
    wht64_bf16_to_half_kernel<<<static_cast<int>((x_groups + 3) / 4), 128, 0, strm>>>(
        d_lat_in_bf16_, d_lat_in_h_, T, K_lat);

    constexpr int T1 = 128, T2 = 128;
    const bool allow_q3 = w.wht64_has_any_q3;

    if (T == 1 && !adaptive_moe) {
        dim3 g1((N_mid + 63) / 64, 10);
        dim3 g2((K_lat + (T2 / 32) * 4 - 1) / ((T2 / 32) * 4), 10);
        if (allow_q3) {
            moe_q2nl_w1_act_h2_kernel<10, 4, 2, T1, true, true><<<g1, T1, 0, strm>>>(
                w.d_wht64_w1_mag_ptrs, w.d_wht64_w1_sgn_ptrs, w.d_wht64_s1_ptrs,
                d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
            moe_q2nl_w2_m1_h2_noatomic_kernel<10, 4, T2, true><<<g2, T2, 0, strm>>>(
                w.d_wht64_w2_mag_ptrs, w.d_wht64_w2_sgn_ptrs, w.d_wht64_s2_ptrs,
                d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
        } else {
            moe_q2nl_w1_act_h2_kernel<10, 4, 2, T1, true, false><<<g1, T1, 0, strm>>>(
                w.d_wht64_w1_mag_ptrs, nullptr, w.d_wht64_s1_ptrs,
                d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
            moe_q2nl_w2_m1_h2_noatomic_kernel<10, 4, T2, false><<<g2, T2, 0, strm>>>(
                w.d_wht64_w2_mag_ptrs, nullptr, w.d_wht64_s2_ptrs,
                d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
        }
        moe_m1_reduce_rmsnorm_kernel<<<1, 256, 0, strm>>>(
            d_moe_w2_tmp_, w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
        return true;
    }

    if (T >= 1 && T <= 5) {
        if (T <= 4) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass);
            } else {
                build_moe_dedup_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            if (allow_q3) {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 4, true, true><<<384, T1, 0, strm>>>(
                    w.d_wht64_w1_mag_ptrs, w.d_wht64_w1_sgn_ptrs, w.d_wht64_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 4, true><<<288, T2, 0, strm>>>(
                    w.d_wht64_w2_mag_ptrs, w.d_wht64_w2_sgn_ptrs, w.d_wht64_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
            } else {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 4, true, false><<<384, T1, 0, strm>>>(
                    w.d_wht64_w1_mag_ptrs, nullptr, w.d_wht64_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 4, false><<<288, T2, 0, strm>>>(
                    w.d_wht64_w2_mag_ptrs, nullptr, w.d_wht64_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
            }
            moe_dedup_reduce_rmsnorm_kernel<4><<<T, 256, 0, strm>>>(
                d_moe_w2_tmp_, d_moe_num_unique_, d_moe_unique_mask_,
                w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
        } else {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass);
            } else {
                build_moe_dedup_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            if (allow_q3) {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 5, true, true><<<384, T1, 0, strm>>>(
                    w.d_wht64_w1_mag_ptrs, w.d_wht64_w1_sgn_ptrs, w.d_wht64_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 5, true><<<288, T2, 0, strm>>>(
                    w.d_wht64_w2_mag_ptrs, w.d_wht64_w2_sgn_ptrs, w.d_wht64_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
            } else {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 5, true, false><<<384, T1, 0, strm>>>(
                    w.d_wht64_w1_mag_ptrs, nullptr, w.d_wht64_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 5, false><<<288, T2, 0, strm>>>(
                    w.d_wht64_w2_mag_ptrs, nullptr, w.d_wht64_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
            }
            moe_dedup_reduce_rmsnorm_kernel<5><<<T, 256, 0, strm>>>(
                d_moe_w2_tmp_, d_moe_num_unique_, d_moe_unique_mask_,
                w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
        }
        return true;
    }

    // T = 6..16: Zero-Atomic L2-Resident Continuous-Batched / MTP-5/6 / Spec-Tree Dedup Path!
    // Eliminates cudaMemsetAsync + global FP32 atomicAdd contention + f32_to_bf16 + separate rmsnorm!
    if (adaptive_moe) {
        build_moe_dedup_union_m16_kernel<<<1, 32, 0, strm>>>(
            d_topk_ids_, d_topk_w_,
            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
            T, layer_k_min, layer_tail, layer_mass);
    } else {
        build_moe_dedup_m16_kernel<<<1, 32, 0, strm>>>(
            d_topk_ids_, d_topk_w_,
            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_, T);
    }
    launch_moe_wht64_m16_split(
        w.d_wht64_w1_mag_ptrs, w.d_wht64_w1_sgn_ptrs, w.d_wht64_s1_ptrs,
        w.d_wht64_w2_mag_ptrs, w.d_wht64_w2_sgn_ptrs, w.d_wht64_s2_ptrs,
        d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
        d_lat_in_h_, d_moe_h_mid_h_, d_moe_w2_tmp_, T, N_mid, K_lat, allow_q3, strm);
    moe_m16_reduce_rmsnorm_kernel<<<T, 256, 0, strm>>>(
        d_moe_w2_tmp_, d_moe_num_unique_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
        w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
    return true;
}

void NemoChonkEngine::run_moe(
    const ShortcutMoeWeights& w,
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* x_shared,
    __nv_bfloat16* out_routed,
    __nv_bfloat16* out_shared,
    int T,
    int moe_slot,
    cudaStream_t s) {

    cudaStream_t strm = (s != nullptr) ? s : stream_;
    __half* x_h_buf = (strm == stream_) ? d_fp8_x_h_ : d_fp8_x_h_moe_;
    float* gsum_buf = (strm == stream_) ? d_int4_gsum_ : d_int4_gsum_moe_;

    const int K_lat = cfg_.moe.expert_latent_dim;  // 768
    const int N_mid = cfg_.moe.expert_hidden_dim;  // 4096
    const int TOP_K = cfg_.moe.num_experts_per_tok; // 10
    const bool has_wht64 = (w.d_wht64_w1_mag_ptrs != nullptr);
    const bool is_mtp = (moe_slot < 0);

    // V9 Wave A3 Warm 8K Suffix Fast Path: for 65 <= T <= 128 on Sparse W2, run 2 x <=64 Sparse W2 chunks
    // instead of 512-expert prefill OMMA (skips reading ~220 cold experts per layer!)
    if (w.has_w2_col && !has_wht64 && T >= 65 && T <= 128 && strm == stream_) {
        for (int off = 0; off < T; off += 64) {
            const int sub = std::min(64, T - off);
            run_moe(w,
                    x_routed + static_cast<size_t>(off) * cfg_.dim,
                    x_shared ? (x_shared + static_cast<size_t>(off) * cfg_.dim) : nullptr,
                    out_routed + static_cast<size_t>(off) * cfg_.dim,
                    out_shared ? (out_shared + static_cast<size_t>(off) * cfg_.dim) : nullptr,
                    sub, moe_slot, strm);
        }
        return;
    }

    // 1. Router (forced FP32 logits + score-space normalized sigmoid top-10)
    //    V4/V7/V9 LExI / V9EdgeProtected Layer-Wise k_min[28] Schedule + mass_thresh + ratio_thresh + MTP k_min!
    const int layer_k_min = is_mtp
        ? std::max(1, std::min(TOP_K, opts_.mtp_moe_k))
        : compute_layer_k_min(moe_slot, opts_.moe_k_min, opts_.moe_k_schedule, cfg_.num_moe_layers);
    const float layer_tail = is_mtp
        ? 1.0f
        : compute_layer_tail_thresh(moe_slot, opts_.moe_tail_thresh, opts_.moe_k_schedule, cfg_.num_moe_layers);
    const float layer_mass = (!is_mtp && opts_.moe_mass_thresh > 0.0f && opts_.moe_mass_thresh < 1.0f)
        ? opts_.moe_mass_thresh : 0.0f;
    const float layer_ratio = (!is_mtp && opts_.moe_adaptive_ratio > 0.0f)
        ? opts_.moe_adaptive_ratio : 0.0f;
    const int max_decode_T = w.has_w2_col ? 64 : 16;
    const bool adaptive_moe = (is_mtp
        ? (layer_k_min < TOP_K)
        : (layer_k_min < TOP_K || opts_.moe_k_schedule > 0 || layer_mass > 0.0f || layer_ratio > 0.0f)) &&
        (opts_.use_h2_moe || has_wht64) &&
        ((is_mtp || opts_.moe_k_schedule == 6 || layer_ratio > 0.0f ? (T >= 1) : (T >= 2)) && T <= max_decode_T);

    // V9 Wave A1: Fused gate(BF16) + down_proj(FP8) + optional top-k for M=1..2 ONLY (-0.36 ms/28L, bit-exact!)
    const bool fused_gate_down_fp8 = (T >= 1 && T <= 2) &&
                                     w.gate.dtype == WeightDType::BF16 &&
                                     w.down_proj.dtype == WeightDType::FP8 &&
                                     (!has_wht64) && (d_moe_gate_done_cnt_ != nullptr);
    const bool fused_gate_down_bf16 = (!fused_gate_down_fp8) && (T >= 1 && T <= 4) &&
                                      w.gate.dtype == WeightDType::BF16 &&
                                      w.down_proj.dtype == WeightDType::BF16;
    bool lat_in_h_ready = false;
    bool topk_already_done = false;
    if (fused_gate_down_fp8) {
        const bool also_write_h = (w.has_w2_col || opts_.use_h2_moe);
        // For T==1 adaptive we need moe_router_topk10_adaptive_kernel (or sorted); for non-adaptive or T==2 adaptive sorted, fuse_topk works directly!
        const bool do_fuse_topk = !(adaptive_moe && T == 1);
        int32_t* done_cnt_ptr = (strm == stream_) ? (d_moe_gate_done_cnt_ + 0) : (d_moe_gate_done_cnt_ + 1);
        topk_already_done = launch_moe_gate_bf16_and_down_fp8_v2(
            w.gate.w_bf16, w.down_proj.w_fp8, w.down_proj.s_ue8m0,
            x_routed, w.router_biases,
            d_router_logits_, d_lat_in_bf16_, also_write_h ? d_lat_in_h_ : nullptr,
            d_topk_ids_, d_topk_w_, done_cnt_ptr,
            T, cfg_.moe.num_experts, K_lat, cfg_.dim, cfg_.moe.routed_scale,
            do_fuse_topk, /*sort_topk_desc=*/adaptive_moe, strm) && do_fuse_topk;
        lat_in_h_ready = also_write_h;
    } else if (fused_gate_down_bf16) {
        const bool also_write_h = (!has_wht64) && (w.has_w2_col || opts_.use_h2_moe);
        launch_moe_gate_and_down_bf16(
            w.gate.w_bf16, w.down_proj.w_bf16, x_routed,
            d_router_logits_, d_lat_in_bf16_, also_write_h ? d_lat_in_h_ : nullptr,
            T, cfg_.moe.num_experts, K_lat, cfg_.dim, strm);
        lat_in_h_ready = also_write_h;
    } else {
        run_linear_f32_on_stream(w.gate, x_routed, d_router_logits_, T, strm, x_h_buf, gsum_buf);
    }

    if (!topk_already_done) {
        if (adaptive_moe && T == 1) {
            moe_router_topk10_adaptive_kernel<<<1, 256, 0, strm>>>(
                d_router_logits_, w.router_biases, d_topk_ids_, d_topk_w_,
                cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, 1,
                layer_k_min, (layer_mass > 0.0f ? layer_mass : 1.0f), layer_ratio, true);
        } else if (adaptive_moe) {
            moe_router_topk10_sorted_kernel<<<T, 256, 0, strm>>>(
                d_router_logits_, w.router_biases, d_topk_ids_, d_topk_w_,
                cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, T);
        } else {
            moe_router_topk10_score_space_kernel<<<T, 256, 0, strm>>>(
                d_router_logits_, w.router_biases, d_topk_ids_, d_topk_w_,
                cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, T);
        }
    }

    // 2. Latent down-projection -> active routed experts (WHT-64 Q2/Q3 or MXFP4)
    if (!fused_gate_down_fp8 && !fused_gate_down_bf16) {
        const bool reuse_routed_int4 = (T <= 16) && w.gate.is_int4() && !w.gate.is_sym_int4 &&
                                       w.down_proj.is_int4() && !w.down_proj.is_sym_int4;
        run_linear_on_stream(w.down_proj, x_routed, d_lat_in_bf16_, T, false, reuse_routed_int4, strm, x_h_buf, gsum_buf);
    }
    size_t lat_elems = static_cast<size_t>(T) * K_lat;
    constexpr int T1 = 128, T2 = 128;
    bool fused_norm_done = false;
    bool fused_up_done = false;

    // Resolve optional Spectral Conformal W1 layer & stream-private scratch
    const spark_v9::spectral_w1::SpectralW1Layer* sw1_layer = nullptr;
    spark_v9::spectral_w1::SpectralW1Scratch* sw1_scratch = nullptr;
    if (!is_mtp && opts_.w1_spectral_c > 0.0f && spectral_w1_state_ != nullptr && moe_slot >= 0) {
        auto* sw = static_cast<SpectralW1EngineState*>(spectral_w1_state_);
        if (static_cast<size_t>(moe_slot) < sw->layers.size() && sw->layers[moe_slot].enabled) {
            sw1_layer = &sw->layers[moe_slot];
            sw1_scratch = (strm == stream_) ? &sw->scratch_main : &sw->scratch_moe;
        }
    }

    if (w.has_w2_col && T > 64 && T <= 128 && !is_mtp) {
        // V9 Warm-Suffix Fast Path: 2 x 64 Sparse W2 beats 512-expert OMMA on 65..128 suffix tokens!
        for (int off = 0; off < T; off += 64) {
            const int sub_T = std::min(64, T - off);
            run_moe(w,
                    x_routed + static_cast<size_t>(off) * cfg_.dim,
                    x_shared ? (x_shared + static_cast<size_t>(off) * cfg_.dim) : nullptr,
                    out_routed + static_cast<size_t>(off) * cfg_.dim,
                    out_shared ? (out_shared + static_cast<size_t>(off) * cfg_.dim) : nullptr,
                    sub_T, moe_slot, strm);
        }
        return;
    }

    if (T > max_decode_T) {
        if (w.has_w2_col && w.exp_w1_slab != nullptr && w.exp_s1_slab != nullptr &&
            d_moe_pf_tiles_v8_ != nullptr && d_moe_pf_num_tiles_v8_ != nullptr) {
            // V9 Wave A3: Inline S1_s2 + Inline S2_col_s2 OMMA.SF.16864 MoE Prefill (ZERO unpack_s2_col_s2!)
            const int E = cfg_.moe.num_experts;
            const int max_tiles = E + (T * TOP_K + 127) / 128;
            auto* d_tiles = static_cast<MoeTileMetaV8*>(d_moe_pf_tiles_v8_);
            launch_moe_build_tiles_v8(
                d_topk_ids_, d_topk_w_, d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_weights_,
                d_tiles, d_moe_pf_num_tiles_v8_, T, TOP_K, E, 128, strm);

            const bool use_2term = (T < 1024) && (d_moe_a_fp4_lo_ != nullptr) && (d_moe_sa_lo_ != nullptr);
            if (use_2term) {
                launch_quant_bf16_to_mxfp4_2term_v8(
                    d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_a_fp4_lo_, d_moe_sa_lo_, T, K_lat, strm);
            } else {
                launch_quant_bf16_to_mxfp4_v8(d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, T, K_lat, strm);
            }
            if (d_moe_pf_k128_mask_ != nullptr) {
                CHONK_CUDA_CHECK(cudaMemsetAsync(d_moe_pf_k128_mask_, 0, static_cast<size_t>(max_tiles) * sizeof(uint32_t), strm));
            }
            if (w.s1_s2_slab != nullptr) {
                launch_moe_prefill_w1_omma_v9_s2(
                    w.exp_w1_slab, w.s1_s2_slab, w.exp_s1_slab, d_tiles, d_moe_pf_num_tiles_v8_,
                    d_moe_pf_toks_, d_moe_pf_weights_,
                    d_moe_a_fp8_, d_moe_sa_,
                    use_2term ? d_moe_a_fp4_lo_ : nullptr,
                    use_2term ? d_moe_sa_lo_ : nullptr,
                    d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                    E, N_mid, K_lat, max_tiles, cfg_.squared_relu_tanh_clamp_scale, false, strm);
            } else {
                launch_moe_prefill_w1_omma_v8(
                    w.exp_w1_slab, w.exp_s1_slab, d_tiles, d_moe_pf_num_tiles_v8_,
                    d_moe_pf_toks_, d_moe_pf_weights_,
                    d_moe_a_fp8_, d_moe_sa_,
                    use_2term ? d_moe_a_fp4_lo_ : nullptr,
                    use_2term ? d_moe_sa_lo_ : nullptr,
                    d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                    E, N_mid, K_lat, max_tiles, cfg_.squared_relu_tanh_clamp_scale, false, strm);
            }

            CHONK_CUDA_CHECK(cudaMemsetAsync(d_lat_out_f32_, 0, lat_elems * sizeof(float), strm));
            launch_moe_prefill_w2_col_omma_v9_s2(
                w.exp_w2_slab, make_s2_col_s2_view(w.s2_col_s2), d_tiles, d_moe_pf_num_tiles_v8_,
                d_moe_pf_toks_, d_moe_pf_weights_,
                d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                d_lat_out_f32_, E, K_lat, N_mid, max_tiles, strm);
        } else if (w.d_w1_ptrs != nullptr) {
            // Native SM121a W4A4 (m16n8k64) / 3-Stage W4A8 (m16n8k32) MoE Prefill with Fused W1 Epilogue!
            launch_moe_sm121_prefill(
                w.d_w1_ptrs, w.d_s1_ptrs, w.d_w2_ptrs, w.d_s2_ptrs,
                d_topk_ids_, d_topk_w_,
                d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_slots_, d_moe_pf_weights_,
                d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_h_fp8_, d_moe_sh_,
                d_lat_out_f32_, T, cfg_.moe.num_experts, TOP_K, N_mid, K_lat,
                opts_.use_w4a4_moe_prefill, strm);
        } else if (has_wht64) {
            MoeWht64LayerPtrs wp{
                w.d_wht64_w1_mag_ptrs, w.d_wht64_w1_sgn_ptrs, w.d_wht64_s1_ptrs,
                w.d_wht64_w2_mag_ptrs, w.d_wht64_w2_sgn_ptrs, w.d_wht64_s2_ptrs,
                w.wht64_has_any_q3
            };
            MoeWht64Scratch wsc{
                d_lat_in_h_, d_moe_h_mid_h_, d_moe_w2_tmp_,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_
            };
            for (int off = 0; off < T; off += 16) {
                const int chunk = std::min(16, T - off);
                const bool chunk_norm = launch_moe_wht64_q2nl_layer(
                    wp, wsc,
                    d_topk_ids_ + static_cast<size_t>(off) * TOP_K,
                    d_topk_w_ + static_cast<size_t>(off) * TOP_K,
                    d_lat_in_bf16_ + static_cast<size_t>(off) * K_lat,
                    w.latent_norm,
                    d_lat_normed_ + static_cast<size_t>(off) * K_lat,
                    d_lat_out_f32_ + static_cast<size_t>(off) * K_lat,
                    chunk, N_mid, K_lat, cfg_.norm_eps, strm);
                if (!chunk_norm) {
                    f32_to_rmsnorm_bf16_kernel<<<chunk, 192, 0, strm>>>(
                        d_lat_out_f32_ + static_cast<size_t>(off) * K_lat,
                        w.latent_norm,
                        d_lat_normed_ + static_cast<size_t>(off) * K_lat,
                        K_lat, cfg_.norm_eps, chunk);
                }
            }
            fused_norm_done = true;
        }
    } else if (has_wht64 && T >= 1 && T <= 16) {
        fused_norm_done = run_moe_wht64_experts(w, T, adaptive_moe, moe_slot, strm);
    } else if (w.has_w2_col && T >= 1 && T <= 64) {
        // V8/V9 All-4-Site ReLU^2 Activation-Sparse Routed MoE + Spectral Conformal W1 (T=1..64!)
        if (!lat_in_h_ready) {
            bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
        }
        if (T == 1) {
            // T=1 dense MXFP4-S2 W1 beats 3-pass Spectral W1 at lossless c>=3.5 (-0.5 ms & 0.000 KL on T=1!)
            dim3 g1((N_mid + 31) / 32, TOP_K);
            moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128, 0, strm>>>(
                w.d_w1_ptrs, w.d_s1_ptrs, d_topk_ids_,
                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            if (opts_.w2_cluster4) {
                CHONK_CUDA_CHECK(launch_moe_w2_sparse_t1_cluster4<__half>(
                    w.exp_w2_slab, w.s2_col_s2, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_lat_out_f32_,
                    TOP_K, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm, d_moe_w2_tmp_, true));
            } else {
                launch_moe_w2_sparse_t1<__half, 8>(
                    w.exp_w2_slab, w.s2_col_s2, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_lat_out_f32_,
                    TOP_K, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
            }
        } else if (T <= 4) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            if (sw1_layer != nullptr) {
                spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                    *sw1_layer, w.d_w1_ptrs, w.d_s1_ptrs, w.d_s1_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 4, TOP_K,
                    opts_.w1_spectral_c, opts_.w1_spectral_tau,
                    cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, strm);
            } else {
                moe_mxfp4_w1_dedup_h2_kernel<8, 2, T1, 4><<<384, T1, 0, strm>>>(
                    w.d_w1_ptrs, w.d_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            }
            launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(
                w.exp_w2_slab, w.s2_col_s2,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
        } else if (T == 5) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            if (sw1_layer != nullptr) {
                spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                    *sw1_layer, w.d_w1_ptrs, w.d_s1_ptrs, w.d_s1_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 5, TOP_K,
                    opts_.w1_spectral_c, opts_.w1_spectral_tau,
                    cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, strm);
            } else {
                moe_mxfp4_w1_dedup_h2_kernel<8, 2, T1, 5><<<384, T1, 0, strm>>>(
                    w.d_w1_ptrs, w.d_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            }
            launch_moe_w2_sparse_union_m2_4<__half, 5, 8>(
                w.exp_w2_slab, w.s2_col_s2,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
        } else if (T == 6) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<6><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<6><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            if (sw1_layer != nullptr) {
                spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                    *sw1_layer, w.d_w1_ptrs, w.d_s1_ptrs, w.d_s1_s2_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 6, TOP_K,
                    opts_.w1_spectral_c, opts_.w1_spectral_tau,
                    cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, strm);
            } else {
                moe_mxfp4_w1_dedup_h2_kernel<8, 2, T1, 6><<<384, T1, 0, strm>>>(
                    w.d_w1_ptrs, w.d_s1_ptrs,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            }
            launch_moe_w2_sparse_union_m2_4<__half, 6, 8>(
                w.exp_w2_slab, w.s2_col_s2,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
        } else if (T <= 8 && sw1_layer != nullptr) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<8><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<8><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                *sw1_layer, w.d_w1_ptrs, w.d_s1_ptrs, w.d_s1_s2_ptrs,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 8, TOP_K,
                opts_.w1_spectral_c, opts_.w1_spectral_tau,
                cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, strm);
            launch_moe_w2_sparse_union_m2_4<__half, 8, 8>(
                w.exp_w2_slab, w.s2_col_s2,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
        } else {
            const int max_cnt_stride = (T <= 16) ? 16 : 64;
            if (adaptive_moe) {
                build_moe_dedup_union_m16_kernel<<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                    T, layer_k_min, layer_tail, layer_mass, max_cnt_stride, layer_ratio);
            } else {
                build_moe_dedup_m16_kernel<<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                    T, max_cnt_stride);
            }
            moe_mxfp4_w1_dedup_m16_light_kernel<8, 2, T1><<<384, T1, 0, strm>>>(
                w.d_w1_ptrs, w.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, max_cnt_stride, w.w1_alive_mask);
            if (T <= 8) {
                moe_mxfp4_w1_dedup_m16_tc_kernel<true, T1><<<192, T1, 0, strm>>>(
                    w.d_w1_ptrs, w.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, max_cnt_stride, w.w1_alive_mask);
            } else {
                moe_mxfp4_w1_dedup_m16_tc_kernel<false, T1><<<192, T1, 0, strm>>>(
                    w.d_w1_ptrs, w.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                    d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, max_cnt_stride, w.w1_alive_mask);
            }
            if (opts_.w2_mlp768 && T >= 32) {
                launch_moe_w2_sparse_mlp_768_v2<__half>(
                    w.exp_w2_slab, w.s2_col_s2,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                    d_moe_h_mid_h_, d_lat_out_f32_, T, max_cnt_stride, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
            } else {
                launch_moe_w2_sparse_persistent_m5_32<__half>(
                    w.exp_w2_slab, w.s2_col_s2,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                    d_moe_h_mid_h_, d_lat_out_f32_, T, max_cnt_stride, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, strm);
            }
        }
    } else if (opts_.use_h2_moe && T >= 6 && T <= 16) {
        if (!lat_in_h_ready) {
            bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
        }
        if (adaptive_moe) {
            build_moe_dedup_union_m16_kernel<<<1, 32, 0, strm>>>(
                d_topk_ids_, d_topk_w_,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                T, layer_k_min, layer_tail, layer_mass, 16, layer_ratio);
        } else {
            build_moe_dedup_m16_kernel<<<1, 32, 0, strm>>>(
                d_topk_ids_, d_topk_w_,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_, T);
        }
        launch_moe_mxfp4_m16_split(
            w.d_w1_ptrs, w.d_s1_ptrs, w.d_w2_ptrs, w.d_s2_ptrs,
            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
            d_lat_in_h_, d_moe_h_mid_h_, d_moe_w2_tmp_, T, N_mid, K_lat, strm,
            w.d_s1_s2_ptrs, w.d_s2_s2_base_ptrs, w.d_s2_s2_delta_ptrs, w.w1_alive_mask);
        moe_m16_reduce_rmsnorm_kernel<<<T, 256, 0, strm>>>(
            d_moe_w2_tmp_, d_moe_num_unique_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
            w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
        fused_norm_done = true;
    } else if (opts_.use_h2_moe && ((T == 1 && (adaptive_moe || w.d_s1_s2_ptrs != nullptr)) || (T >= 2 && T <= 5))) {
        if (!lat_in_h_ready) {
            bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
        }
        if (T <= 4) {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<4><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, T1, 4><<<384, T1, 0, strm>>>(
                w.d_w1_ptrs, w.d_s1_ptrs,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            moe_mxfp4_w2_dedup_h2_noatomic_kernel<2, T2, 4, true><<<288, T2, 0, strm>>>(
                w.d_w2_ptrs, w.d_s2_ptrs,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid, w.d_s2_s2_base_ptrs, w.d_s2_s2_delta_ptrs);
            moe_dedup_reduce_rmsnorm_slot_kernel<4><<<T, 256, 0, strm>>>(
                d_moe_w2_tmp_, d_moe_num_unique_, d_moe_unique_mask_, d_moe_unique_slot_,
                w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
        } else {
            if (adaptive_moe) {
                build_moe_dedup_union_m4_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    T, layer_k_min, layer_tail, layer_mass, layer_ratio);
            } else {
                build_moe_dedup_kernel<5><<<1, 32, 0, strm>>>(
                    d_topk_ids_, d_topk_w_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
            }
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, T1, 5><<<384, T1, 0, strm>>>(
                w.d_w1_ptrs, w.d_s1_ptrs,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, w.d_s1_s2_ptrs, w.w1_alive_mask);
            moe_mxfp4_w2_dedup_h2_noatomic_kernel<2, T2, 5, true><<<288, T2, 0, strm>>>(
                w.d_w2_ptrs, w.d_s2_ptrs,
                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid, w.d_s2_s2_base_ptrs, w.d_s2_s2_delta_ptrs);
            moe_dedup_reduce_rmsnorm_slot_kernel<5><<<T, 256, 0, strm>>>(
                d_moe_w2_tmp_, d_moe_num_unique_, d_moe_unique_mask_, d_moe_unique_slot_,
                w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
        }
        fused_norm_done = true;
    } else if (opts_.use_h2_moe && T == 1) {
        bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
        dim3 g1((N_mid + (T1 / 8) * 2 - 1) / ((T1 / 8) * 2), TOP_K);
        dim3 g2((K_lat + (T2 / 32) * 4 - 1) / ((T2 / 32) * 4), TOP_K);
        moe_mxfp4_w1_act_h2_kernel<10, 8, 2, T1><<<g1, T1, 0, strm>>>(
            w.d_w1_ptrs, w.d_s1_ptrs, d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
        moe_mxfp4_w2_m1_h2_noatomic_kernel<10, 4, T2><<<g2, T2, 0, strm>>>(
            w.d_w2_ptrs, w.d_s2_ptrs, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
        moe_m1_reduce_rmsnorm_kernel<<<1, 256, 0, strm>>>(
            d_moe_w2_tmp_, w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
        fused_norm_done = true;
    } else if (opts_.use_h2_moe) {
        CHONK_CUDA_CHECK(cudaMemsetAsync(d_lat_out_f32_, 0, lat_elems * sizeof(float), strm));
        bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
        dim3 g1((N_mid + (T1 / 8) * 2 - 1) / ((T1 / 8) * 2), T * TOP_K);
        dim3 g2((K_lat + (T2 / 32) * 4 - 1) / ((T2 / 32) * 4), T * TOP_K);
        moe_mxfp4_w1_act_h2_kernel<10, 8, 2, T1><<<g1, T1, 0, strm>>>(
            w.d_w1_ptrs, w.d_s1_ptrs, d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
        moe_mxfp4_w2_atomic_h2_kernel<10, 4, T2><<<g2, T2, 0, strm>>>(
            w.d_w2_ptrs, w.d_s2_ptrs, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_lat_out_f32_, K_lat, N_mid);
    } else {
        CHONK_CUDA_CHECK(cudaMemsetAsync(d_lat_out_f32_, 0, lat_elems * sizeof(float), strm));
        bf16_to_f32_kernel<<<(lat_elems + 255) / 256, 256, 0, strm>>>(d_lat_in_bf16_, d_lat_in_f32_, lat_elems);
        dim3 g1((N_mid + (T1 / 8) - 1) / (T1 / 8), T * TOP_K);
        dim3 g2((K_lat + (T2 / 32) - 1) / (T2 / 32), T * TOP_K);
        moe_mxfp4_w1_act_f32_kernel<10, 8, T1><<<g1, T1, 0, strm>>>(
            w.d_w1_ptrs, w.d_s1_ptrs, d_topk_ids_, d_lat_in_f32_, d_moe_h_mid_, T, N_mid, K_lat);
        moe_mxfp4_w2_atomic_f32_kernel<10, T2><<<g2, T2, 0, strm>>>(
            w.d_w2_ptrs, w.d_s2_ptrs, d_topk_ids_, d_topk_w_, d_moe_h_mid_, d_lat_out_f32_, K_lat, N_mid);
    }

    // 4. V9 Wave A1: Fused Latent RMSNorm + FP8 Up-Proj for M=1..4 (-0.15 ms M=1, -0.11 ms M=4, bit-exact!)
    if (!fused_norm_done && T >= 1 && T <= 4 && w.up_proj.dtype == WeightDType::FP8) {
        fused_up_done = launch_fused_lat_rmsnorm_up_fp8_v2(
            w.up_proj.w_fp8, w.up_proj.s_ue8m0, d_lat_out_f32_, w.latent_norm, out_routed,
            T, cfg_.dim, K_lat, cfg_.norm_eps, strm);
    }
    if (!fused_up_done) {
        if (!fused_norm_done) {
            f32_to_rmsnorm_bf16_kernel<<<T, 192, 0, strm>>>(
                d_lat_out_f32_, w.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
        }
        run_linear_on_stream(w.up_proj, d_lat_normed_, out_routed, T, false, false, strm, x_h_buf, gsum_buf);
    }

    // 5. Shared expert (post-mixer x_shared, MXFP8 -> clamped_relu2 -> MXFP8 or Fused NVFP4!)
    if (x_shared != nullptr && out_shared != nullptr) {
        run_ffn_pair(w.shared_w1, w.shared_w2, x_shared, d_ffn_mid_, out_shared, T);
    }
}

// ============================================================================
// Full 40-Block (72-Sublayer) Trunk Body (Graph-Capturable when tap == nullptr!)
// ============================================================================
void NemoChonkEngine::run_trunk_body_on_stream(
    int T, int kv_pos, int seq_slot, const int32_t* d_kv_pos_ptr,
    bool save_gdp_verify_ckpts, const LayerTapFn& tap,
    __nv_bfloat16* d_final_hidden_out,
    const __nv_bfloat16* d_img_embeds,
    const int32_t* d_img_positions,
    int n_img_tokens,
    int chunk_off,
    __nv_bfloat16* d_eagle3_taps_out,
    bool last_token_only_tail) {

    // 1. Token embedding -> 3-stream BF16 wide residual broadcast
    embedding_to_wide_streams_kernel<<<T, 256, 0, stream_>>>(
        d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T);
    // Optional Vision [IMG] embedding injection (overwrites all 3 wide residual streams at [IMG] indices!)
    if (d_img_embeds != nullptr && d_img_positions != nullptr && n_img_tokens > 0) {
        inject_vision_embeds_to_wide_streams_kernel<<<n_img_tokens, 256, 0, stream_>>>(
            d_img_embeds, d_img_positions, d_streams_, chunk_off, T, cfg_.dim,
            cfg_.wide_residual.num_residuals, n_img_tokens);
    }
    if (tap) {
        embedding_lookup_bf16_kernel<<<T, 256, 0, stream_>>>(d_tok_embeddings_, d_token_ids_, d_normed_, cfg_.dim, T);
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        tap("prefill_embed", d_normed_, false, static_cast<size_t>(T) * cfg_.dim);
    }

    // 2. Execute all 44 physical sublayer blocks (mapped to canonical 40 blocks B00..B39 per SPEC.md §2)
    //    V7 Zero-KL Trunk Fusions:
    //      (a) Fuse block b's wide_residual_write with block b+1's wide_residual_read/dual_read_rmsnorm (0.0000 KL bit-exact!)
    //      (b) CUDA-Graph Dual-Stream Fork-Join (T <= 16, !tap): Shortcut-MoE on gdp_stream_ || Mixer + Shared on stream_!
    int dense_slot = 0;
    int block40_idx = -1;
    const float max_forget = cfg_.wide_residual.max_forget;
    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    __nv_bfloat16* h_out = (d_final_hidden_out != nullptr) ? d_final_hidden_out : d_final_hidden_;
    __nv_bfloat16* e3_out = (d_eagle3_taps_out != nullptr)
                                ? d_eagle3_taps_out
                                : ((mtp_w_.has_3tap || eagle3_capture_taps_) ? d_eagle3_taps_ : nullptr);
    const bool cap_e3 = (e3_out != nullptr);
    const bool do_dual_stream = opts_.dual_stream_moe && !tap && (T <= 64) &&
                                (gdp_stream_ != nullptr) && (ev_moe_fork_ != nullptr) && (ev_moe_join_ != nullptr);
    bool next_preread = false;
    bool final_preread = false;
    char tag_buf[64];
    auto maybe_tap_dflash_mixer = [&](int b40) {
        if (dflash_capture_taps_ && d_dflash_taps_ && T <= dflash_tap_cap_) {
            for (int s = 0; s < 4; ++s) {
                if (dflash_w_.tap_layers[s] + 1 == b40) {
                    const int vec_d = cfg_.dim >> 3;
                    dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, T), 256, 0, stream_>>>(
                        d_normed_, d_dflash_taps_, T, cfg_.dim, 5, s);
                    break;
                }
            }
        }
        if (cap_e3) {
            if (b40 == kEagle3Taps[0] + 1) {
                eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                    d_normed_, e3_out, T, cfg_.dim, 0, cfg_.norm_eps);
            } else if (b40 == kEagle3Taps[1] + 1) {
                eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                    d_normed_, e3_out, T, cfg_.dim, 1, cfg_.norm_eps);
            }
        }
    };

    auto emit_block_write_and_next_read = [&](const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                                              const WideResConnWeights& wconn, size_t bi) {
        if (tap) {
            wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, T);
            next_preread = false;
            return;
        }
        if (bi + 1 < cfg_.blocks.size()) {
            const auto& nb = cfg_.blocks[bi + 1];
            switch (nb.kind) {
                case BlockKind::GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::DENSE_MLP: {
                    const auto& ndf = dense_w_[dense_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndf.conn.read_logit, ndf.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                default:
                    break;
            }
        } else {
            launch_wide_residual_write_and_read_bf16(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                d_readout_logit_, d_final_norm_, h_out, cfg_.dim, cfg_.norm_eps, T, stream_);
            next_preread = false;
            final_preread = true;
            return;
        }
        wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, T);
        next_preread = false;
    };

    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& b = cfg_.blocks[bi];
        switch (b.kind) {
            case BlockKind::GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_dflash_mixer(block40_idx);
                run_gdp(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, save_gdp_verify_ckpts);
                emit_block_write_and_next_read(d_mix_out_, nullptr, gw.conn, bi);
                if (tap) {
                    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_gdp", block40_idx);
                    tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                }
                break;
            }
            case BlockKind::DENSE_MLP: {
                const auto& df = dense_w_[dense_slot++];
                if (opts_.use_prefill_v8 && last_token_only_tail && T > 1 &&
                    bi + 1 == cfg_.blocks.size() && !tap && !dflash_capture_taps_ && !cap_e3) {
                    // V8 L43 Tail Skip: final DENSE_MLP has zero recurrent/KV state; when caller only needs
                    // row T-1 (logits), run it ONLY on the final token T-1!
                    const size_t last = static_cast<size_t>(T - 1);
                    const size_t D = static_cast<size_t>(cfg_.dim);
                    if (!next_preread) {
                        wide_residual_read_rmsnorm_kernel<<<1, wr_tpb, 0, stream_>>>(
                            d_streams_ + last * 3 * D, df.conn.read_logit, df.ffn_norm,
                            d_normed_ + last * D, cfg_.dim, cfg_.norm_eps, 1);
                    }
                    next_preread = false;
                    run_ffn_pair(df.w1, df.w2, d_normed_ + last * D, d_ffn_mid_, d_ffn_out_, 1);
                    wide_residual_write_and_read_rmsnorm_kernel<<<1, wr_tpb, 0, stream_>>>(
                        d_streams_ + last * 3 * D, d_ffn_out_, nullptr, df.conn.write_logit, df.conn.retention_logit, max_forget,
                        d_readout_logit_, d_final_norm_, h_out + last * D, cfg_.dim, cfg_.norm_eps, 1);
                    final_preread = true;
                    break;
                }
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                emit_block_write_and_next_read(d_ffn_out_, nullptr, df.conn, bi);
                if (tap) {
                    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_dense", block40_idx);
                    tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                }
                break;
            }
            case BlockKind::SHORTCUT_MOE_DSA: {
                ++block40_idx;
                const auto& dw = dsa_w_[b.dsa_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_dflash_mixer(block40_idx);
                if (do_dual_stream) {
                    // Race-free CUDA-Graph Fork-Join: Routed MoE on gdp_stream_ (d_fp8_x_h_moe_) || DSA + Shared on stream_!
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_dsa(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, kv_pos, seq_slot, d_kv_pos_ptr);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                    emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                } else {
                    run_dsa(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, kv_pos, seq_slot, d_kv_pos_ptr);
                    if (tap) {
                        wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget, cfg_.dim, T);
                        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_dsa", block40_idx);
                        tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                        wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    } else {
                        wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                            mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    }
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                    emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                    if (tap) {
                        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_moe", block40_idx);
                        tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                    }
                }
                break;
            }
            case BlockKind::SHORTCUT_MOE_GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_dflash_mixer(block40_idx);
                if (do_dual_stream) {
                    // Race-free CUDA-Graph Fork-Join: Routed MoE on gdp_stream_ (d_fp8_x_h_moe_) || GDP + Shared on stream_!
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_gdp(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, save_gdp_verify_ckpts);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                    emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                } else {
                    run_gdp(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, save_gdp_verify_ckpts);
                    if (tap) {
                        wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget, cfg_.dim, T);
                        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_gdp", block40_idx);
                        tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                        wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    } else {
                        wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                            d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                            mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    }
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                    emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                    if (tap) {
                        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        std::snprintf(tag_buf, sizeof(tag_buf), "prefill_block%02d_after_moe", block40_idx);
                        tap(tag_buf, d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    if (tap) {
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        tap("prefill_final_streams", d_streams_, false, static_cast<size_t>(T) * 3 * cfg_.dim);
    }

    // 3. Final wide-residual collapse + final RMSNorm (already fused with last block write when !tap!)
    if (!final_preread) {
        wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, d_readout_logit_, d_final_norm_, h_out, cfg_.dim, cfg_.norm_eps, T);
    }
    if (dflash_capture_taps_ && d_dflash_taps_ && T <= dflash_tap_cap_) {
        const int vec_d = cfg_.dim >> 3;
        dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, T), 256, 0, stream_>>>(
            h_out, d_dflash_taps_, T, cfg_.dim, 5, 4);
    }
    if (cap_e3) {
        const int vec_d = cfg_.dim >> 3;
        dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, T), 256, 0, stream_>>>(
            h_out, e3_out, T, cfg_.dim, 3, 2);
    }
    if (tap) {
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        tap("prefill_final_norm", h_out, false, static_cast<size_t>(T) * cfg_.dim);
    }
}

void NemoChonkEngine::run_trunk_tree_on_stream(
    int seq_slot, const int32_t* d_kv_pos_ptr,
    int T, uint32_t packed_parents, uint64_t packed_anc_masks) {

    embedding_to_wide_streams_kernel<<<T, 256, 0, stream_>>>(
        d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T);

    int dense_slot = 0;
    int block40_idx = -1;
    const bool cap_e3 = (mtp_w_.has_3tap && d_eagle3_taps_ != nullptr);
    const float max_forget = cfg_.wide_residual.max_forget;
    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    const bool do_dual_stream = opts_.dual_stream_moe && (T <= 16) &&
                                (gdp_stream_ != nullptr) && (ev_moe_fork_ != nullptr) && (ev_moe_join_ != nullptr);
    bool next_preread = false;
    bool final_preread = false;
    auto maybe_tap_e3_tree = [&](int b40) {
        if (!cap_e3) return;
        if (b40 == kEagle3Taps[0] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, T, cfg_.dim, 0, cfg_.norm_eps);
        } else if (b40 == kEagle3Taps[1] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, T, cfg_.dim, 1, cfg_.norm_eps);
        }
    };

    auto emit_block_write_and_next_read = [&](const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                                              const WideResConnWeights& wconn, size_t bi) {
        if (bi + 1 < cfg_.blocks.size()) {
            const auto& nb = cfg_.blocks[bi + 1];
            switch (nb.kind) {
                case BlockKind::GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    next_preread = true;
                    return;
                }
                case BlockKind::DENSE_MLP: {
                    const auto& ndf = dense_w_[dense_slot];
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndf.conn.read_logit, ndf.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    wide_residual_write_and_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    wide_residual_write_and_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    next_preread = true;
                    return;
                }
                default:
                    break;
            }
        } else {
            wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T);
            next_preread = false;
            final_preread = true;
            return;
        }
        wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, T);
        next_preread = false;
    };

    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& b = cfg_.blocks[bi];
        switch (b.kind) {
            case BlockKind::GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_tree(block40_idx);
                run_gdp_tree(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, packed_parents);
                emit_block_write_and_next_read(d_mix_out_, nullptr, gw.conn, bi);
                break;
            }
            case BlockKind::DENSE_MLP: {
                const auto& df = dense_w_[dense_slot++];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                emit_block_write_and_next_read(d_ffn_out_, nullptr, df.conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_DSA: {
                ++block40_idx;
                const auto& dw = dsa_w_[b.dsa_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_tree(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_dsa_tree(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, seq_slot, d_kv_pos_ptr, packed_anc_masks);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_dsa_tree(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, seq_slot, d_kv_pos_ptr, packed_anc_masks);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_tree(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_gdp_tree(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, packed_parents);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_gdp_tree(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, packed_parents);
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            default:
                break;
        }
    }

    if (!final_preread) {
        wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T);
    }
    if (cap_e3) {
        const int vec_d = cfg_.dim >> 3;
        dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, T), 256, 0, stream_>>>(
            d_final_hidden_, d_eagle3_taps_, T, cfg_.dim, 3, 2);
    }
}

void NemoChonkEngine::run_trunk_tree_devmask_on_stream(
    int seq_slot, const int32_t* d_kv_pos_ptr,
    int T, const uint32_t* d_packed_parents, const uint64_t* d_packed_anc_masks) {

    embedding_to_wide_streams_kernel<<<T, 256, 0, stream_>>>(
        d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T);

    int dense_slot = 0;
    int block40_idx = -1;
    const bool cap_e3 = ((mtp_w_.has_3tap || eagle3_capture_taps_) && d_eagle3_taps_ != nullptr);
    const float max_forget = cfg_.wide_residual.max_forget;
    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    const bool do_dual_stream = opts_.dual_stream_moe && (T <= 64) &&
                                (gdp_stream_ != nullptr) && (ev_moe_fork_ != nullptr) && (ev_moe_join_ != nullptr);
    bool next_preread = false;
    bool final_preread = false;
    auto maybe_tap_e3_dm = [&](int b40) {
        if (!cap_e3) return;
        if (b40 == kEagle3Taps[0] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, T, cfg_.dim, 0, cfg_.norm_eps);
        } else if (b40 == kEagle3Taps[1] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, T, cfg_.dim, 1, cfg_.norm_eps);
        }
    };

    auto emit_block_write_and_next_read = [&](const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                                              const WideResConnWeights& wconn, size_t bi) {
        if (bi + 1 < cfg_.blocks.size()) {
            const auto& nb = cfg_.blocks[bi + 1];
            switch (nb.kind) {
                case BlockKind::GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::DENSE_MLP: {
                    const auto& ndf = dense_w_[dense_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndf.conn.read_logit, ndf.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    next_preread = true;
                    return;
                }
                default: break;
            }
        } else {
            launch_wide_residual_write_and_read_bf16(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T, stream_);
            next_preread = false;
            final_preread = true;
            return;
        }
        wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, T);
        next_preread = false;
    };

    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& b = cfg_.blocks[bi];
        switch (b.kind) {
            case BlockKind::GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_dm(block40_idx);
                run_gdp_tree_devmask(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, d_packed_parents, d_packed_anc_masks);
                emit_block_write_and_next_read(d_mix_out_, nullptr, gw.conn, bi);
                break;
            }
            case BlockKind::DENSE_MLP: {
                const auto& df = dense_w_[dense_slot++];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                emit_block_write_and_next_read(d_ffn_out_, nullptr, df.conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_DSA: {
                ++block40_idx;
                const auto& dw = dsa_w_[b.dsa_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_dm(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_dsa_tree_devmask(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, seq_slot, d_kv_pos_ptr, d_packed_anc_masks);
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_dsa_tree_devmask(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, seq_slot, d_kv_pos_ptr, d_packed_anc_masks);
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T);
                }
                next_preread = false;
                maybe_tap_e3_dm(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, T, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_gdp_tree_devmask(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, d_packed_parents, d_packed_anc_masks);
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_gdp_tree_devmask(b.gdp_slot, seq_slot, d_normed_, d_mix_out_, T, d_packed_parents, d_packed_anc_masks);
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T, stream_);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            default: break;
        }
    }

    if (!final_preread) {
        wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
            d_streams_, d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T);
    }
    if (cap_e3) {
        const int vec_d = cfg_.dim >> 3;
        dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, T), 256, 0, stream_>>>(
            d_final_hidden_, d_eagle3_taps_, T, cfg_.dim, 3, 2);
    }
}

void NemoChonkEngine::run_trunk_body_batch_on_stream(int B, int T_per_seq, bool save_gdp_verify_ckpts) {
    const int M = B * T_per_seq;
    embedding_to_wide_streams_kernel<<<M, 256, 0, stream_>>>(
        d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, M);

    int dense_slot = 0;
    int block40_idx = -1;
    const bool cap_e3 = (mtp_w_.has_3tap && d_eagle3_taps_ != nullptr);
    const float max_forget = cfg_.wide_residual.max_forget;
    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    const bool do_dual_stream = opts_.dual_stream_moe && (M <= 64) &&
                                (gdp_stream_ != nullptr) && (ev_moe_fork_ != nullptr) && (ev_moe_join_ != nullptr);
    bool next_preread = false;
    bool final_preread = false;
    auto maybe_tap_e3_batch = [&](int b40) {
        if (!cap_e3) return;
        if (b40 == kEagle3Taps[0] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, M, cfg_.dim, 0, cfg_.norm_eps);
        } else if (b40 == kEagle3Taps[1] + 1) {
            eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(
                d_normed_, d_eagle3_taps_, M, cfg_.dim, 1, cfg_.norm_eps);
        }
    };

    auto emit_block_write_and_next_read = [&](const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                                              const WideResConnWeights& wconn, size_t bi) {
        if (bi + 1 < cfg_.blocks.size()) {
            const auto& nb = cfg_.blocks[bi + 1];
            switch (nb.kind) {
                case BlockKind::GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    next_preread = true;
                    return;
                }
                case BlockKind::DENSE_MLP: {
                    const auto& ndf = dense_w_[dense_slot];
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndf.conn.read_logit, ndf.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    wide_residual_write_and_dual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    next_preread = true;
                    return;
                }
                case BlockKind::SHORTCUT_MOE_GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    wide_residual_write_and_dual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    next_preread = true;
                    return;
                }
                default:
                    break;
            }
        } else {
            wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, M);
            next_preread = false;
            final_preread = true;
            return;
        }
        wide_residual_write_bf16_kernel<<<M, wr_tpb, 0, stream_>>>(
            d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, M);
        next_preread = false;
    };

    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& b = cfg_.blocks[bi];
        switch (b.kind) {
            case BlockKind::GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                }
                next_preread = false;
                maybe_tap_e3_batch(block40_idx);
                run_gdp_batch(b.gdp_slot, B, T_per_seq, d_normed_, d_mix_out_, save_gdp_verify_ckpts);
                emit_block_write_and_next_read(d_mix_out_, nullptr, gw.conn, bi);
                break;
            }
            case BlockKind::DENSE_MLP: {
                const auto& df = dense_w_[dense_slot++];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                }
                next_preread = false;
                run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, M);
                emit_block_write_and_next_read(d_ffn_out_, nullptr, df.conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_DSA: {
                ++block40_idx;
                const auto& dw = dsa_w_[b.dsa_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, M);
                }
                next_preread = false;
                maybe_tap_e3_batch(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, M, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_dsa_batch(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, B, T_per_seq, d_batch_kv_pos_, nullptr);
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, M);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_dsa_batch(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, B, T_per_seq, d_batch_kv_pos_, nullptr);
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, M, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_GDP: {
                ++block40_idx;
                const auto& gw = gdp_w_[b.gdp_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, M);
                }
                next_preread = false;
                maybe_tap_e3_batch(block40_idx);
                if (do_dual_stream) {
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(gdp_stream_, ev_moe_fork_, 0));
                    run_moe(mw, d_sc_normed_, nullptr, d_routed_out_, nullptr, M, b.moe_slot, gdp_stream_);
                    CHONK_CUDA_CHECK(cudaEventRecord(ev_moe_join_, gdp_stream_));

                    run_gdp_batch(b.gdp_slot, B, T_per_seq, d_normed_, d_mix_out_, save_gdp_verify_ckpts);
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, M);
                    CHONK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
                } else {
                    run_gdp_batch(b.gdp_slot, B, T_per_seq, d_normed_, d_mix_out_, save_gdp_verify_ckpts);
                    wide_residual_write_and_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
                    run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, M, b.moe_slot);
                }
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            default:
                break;
        }
    }

    if (!final_preread) {
        wide_residual_read_rmsnorm_kernel<<<M, wr_tpb, 0, stream_>>>(
            d_streams_, d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, M);
    }
    if (cap_e3) {
        const int vec_d = cfg_.dim >> 3;
        dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, M), 256, 0, stream_>>>(
            d_final_hidden_, d_eagle3_taps_, M, cfg_.dim, 3, 2);
    }
}

void NemoChonkEngine::prefill_slot(
    int slot,
    const int32_t* tokens,
    int T,
    const __nv_bfloat16* img_embeds_opt,
    const int* img_positions_opt,
    int n_img_tokens,
    bool compute_logits,
    int kv_pos_start,
    bool skip_tail_l43_hint) {

    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot");
    if (T <= 0) return;
    if (kv_pos_start + T > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
    ensure_slot_pages(slot, kv_pos_start, kv_pos_start + T);
    ensure_hidden_capacity(T);
    ensure_scratch(T);

    // V9 Wave A4: Release 18 MiB P-EAGLE-3 L2 pin down to 2 MiB before heavy prefill!
    if (peagle3_engine_ != nullptr) {
        static_cast<chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_)->set_l2_pin_enabled(stream_, false);
    }

    const bool has_vision = (img_embeds_opt != nullptr && img_positions_opt != nullptr && n_img_tokens > 0);
    if (has_vision) {
        if (n_img_tokens > kMaxVisionImgTokens) {
            throw std::runtime_error("Too many vision [IMG] tokens (>" + std::to_string(kMaxVisionImgTokens) + ")");
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_img_positions_, img_positions_opt,
            static_cast<size_t>(n_img_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    // V9 Single-Chunk 8K Prefill + <10 ms Exact Warm 8K & Fast Suffix Snapshotting:
    //   - effective_prefill_chunk() = 8192 (2x4096 GDP sub-passes + FULL T=8192 single-chunk 28x MoE!)
    //   - Never split cold single-chunk prefill into (T-1) + 1 (keeps 16-aligned QMMA/NVFP4 & zero extra pass!);
    //     snapshot full T (with d_final_hidden_[T-1] in ps.last_hidden!) at end of prefill for <5 ms exact repeat
    //     and 0-wasted-token Turn-2 suffix reuse, plus natural eff_chunk (8192) boundaries for 16K/32K+ prompts!
    const int eff_chunk = effective_prefill_chunk();
    const bool auto_snap = (opts_.enable_prefix_cache && opts_.prefix_cache_slots > 0 && kv_pos_start == 0 && !has_vision);

    const bool do_dflash_prefill = (dflash_w_.loaded && slot < 4 && kv_pos_start + T <= dflash_max_ctx_ &&
                                    (kv_pos_start == 0 || (dflash_cache_slot_ == slot && dflash_cache_ctx_len_ == kv_pos_start)));
    if (do_dflash_prefill && kv_pos_start == 0) {
        dflash_cache_slot_ = slot;
        dflash_cache_ctx_len_ = 0;
    } else if (!do_dflash_prefill && dflash_cache_slot_ == slot) {
        dflash_cache_slot_ = -1;
        dflash_cache_ctx_len_ = 0;
    }

    int off = 0;
    while (off < T) {
        int chunk = std::min(eff_chunk, T - off);
        if (do_dflash_prefill && chunk > dflash_tap_cap_) chunk = dflash_tap_cap_;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_token_ids_, tokens + off,
            static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        dflash_capture_taps_ = do_dflash_prefill;
        const bool is_final_chunk = (off + chunk == T);
        const bool skip_tail_l43 = opts_.use_prefill_v8 && is_final_chunk &&
                                   (skip_tail_l43_hint || !mtp_w_.loaded) && !do_dflash_prefill;
        run_trunk_body_on_stream(
            chunk, kv_pos_start + off, slot, nullptr, false, nullptr,
            d_final_hidden_ + static_cast<size_t>(off) * cfg_.dim,
            has_vision ? img_embeds_opt : nullptr,
            has_vision ? d_img_positions_ : nullptr,
            has_vision ? n_img_tokens : 0,
            off,
            (mtp_w_.has_3tap || eagle3_capture_taps_) ? (d_eagle3_taps_ + static_cast<size_t>(off) * 3 * cfg_.dim) : nullptr,
            skip_tail_l43);
        dflash_capture_taps_ = false;
        if (do_dflash_prefill) {
            dflash_ingest_taps_on_stream(d_dflash_taps_, chunk, kv_pos_start + off);
            dflash_cache_ctx_len_ = kv_pos_start + off + chunk;
        }
        off += chunk;

        if (auto_snap && ((off < T && T > eff_chunk && off % eff_chunk == 0) || (off == T && T >= 512))) {
            std::vector<int32_t> mid_toks(tokens, tokens + off);
            save_prefix_snapshot_from_slot(
                slot, mid_toks, d_final_hidden_ + static_cast<size_t>(off - 1) * cfg_.dim, false,
                mtp_w_.has_3tap ? (d_eagle3_taps_ + static_cast<size_t>(off - 1) * 3 * cfg_.dim) : nullptr);
        }
    }

    // Save last prefill hidden row into slot's persistent verify pool [slot, 0] for batched MTP!
    CHONK_CUDA_CHECK(cudaMemcpyAsync(
        d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * cfg_.dim,
        d_final_hidden_ + static_cast<size_t>(T - 1) * cfg_.dim,
        static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream_));
    if ((mtp_w_.has_3tap || eagle3_capture_taps_) && d_slot_verify_taps_ != nullptr && d_eagle3_taps_ != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * cfg_.dim,
            d_eagle3_taps_ + static_cast<size_t>(T - 1) * 3 * cfg_.dim,
            static_cast<size_t>(3) * cfg_.dim * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    if (compute_logits) {
        run_linear_f32(w_lm_head_, d_final_hidden_ + static_cast<size_t>(T - 1) * cfg_.dim, d_logits_, 1);
    }
    slot_seq_len_[slot] = kv_pos_start + T;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::run_trunk_packed_prefill_on_stream(
    int B, const int* slots, const int* lens, int T_sum, bool last_token_only_tail) {

    const size_t D = static_cast<size_t>(cfg_.dim);
    embedding_to_wide_streams_kernel<<<T_sum, 256, 0, stream_>>>(
        d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T_sum);

    int dense_slot = 0;
    const float max_forget = cfg_.wide_residual.max_forget;
    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    bool next_preread = false;
    bool final_preread = false;

    auto emit_block_write_and_next_read = [&](const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                                              const WideResConnWeights& wconn, size_t bi) {
        if (bi + 1 < cfg_.blocks.size()) {
            const auto& nb = cfg_.blocks[bi + 1];
            switch (nb.kind) {
                case BlockKind::GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                    next_preread = true; return;
                }
                case BlockKind::DENSE_MLP: {
                    const auto& ndf = dense_w_[dense_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndf.conn.read_logit, ndf.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                    next_preread = true; return;
                }
                case BlockKind::DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    launch_wide_residual_write_and_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                    next_preread = true; return;
                }
                case BlockKind::SHORTCUT_MOE_DSA: {
                    const auto& ndw = dsa_w_[nb.dsa_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ndw.conn.read_logit, ndw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                    next_preread = true; return;
                }
                case BlockKind::SHORTCUT_MOE_GDP: {
                    const auto& ngw = gdp_w_[nb.gdp_slot];
                    const auto& nmw = moe_w_[nb.moe_slot];
                    launch_wide_residual_write_and_dual_read_bf16(
                        d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                        nmw.shortcut_read_logit, nmw.shortcut_pre_norm, d_sc_normed_,
                        ngw.conn.read_logit, ngw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                    next_preread = true; return;
                }
                default: break;
            }
        } else {
            launch_wide_residual_write_and_read_bf16(
                d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget,
                d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
            next_preread = false;
            final_preread = true;
            return;
        }
        wide_residual_write_bf16_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
            d_streams_, update, extra_update, wconn.write_logit, wconn.retention_logit, max_forget, cfg_.dim, T_sum);
        next_preread = false;
    };

    auto run_packed_gdp = [&](int gdp_slot) {
        const auto& w = gdp_w_[gdp_slot];
        run_linear(w.wqkv_gate, d_normed_, d_gdp_qkvz_, T_sum);
        run_linear(w.w_decay_beta, d_normed_, d_gdp_ab_, T_sum);
        int off = 0;
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            const int L = lens[b];
            auto& st = gdp_slots_[s][gdp_slot];
            const __nv_bfloat16* qkvz_b = d_gdp_qkvz_ + static_cast<size_t>(off) * 18432;
            const __nv_bfloat16* ab_b   = d_gdp_ab_   + static_cast<size_t>(off) * 96;
            __nv_bfloat16*       y_b    = d_gdp_y_    + static_cast<size_t>(off) * 1536;
            const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[s].s_fp8 != nullptr);
            if (opts_.use_gdp_v8) {
                if (L > 32) {
                    if (use_fp8_s) {
                        uint8_t* s8 = gdp_fp8_live_[s].layer_fp8(gdp_slot);
                        __half*  sc = gdp_fp8_live_[s].layer_scale(gdp_slot);
                        CHONK_CUDA_CHECK(cudaMemsetAsync(d_gdp_S_prefill_tmp_, 0, 24ULL * 64 * 128 * sizeof(float), stream_));
                        CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                            qkvz_b, ab_b, w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                            d_gdp_S_prefill_tmp_, st.conv_q, st.conv_k, st.conv_v, y_b, L, opts_.enable_pdl, stream_, 18432, 96));
                        CHONK_CUDA_CHECK(launch_convert_gdp_state_fp32_to_fp8(d_gdp_S_prefill_tmp_, s8, sc, stream_));
                    } else {
                        CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                            qkvz_b, ab_b, w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                            st.S, st.conv_q, st.conv_k, st.conv_v, y_b, L, opts_.enable_pdl, stream_, 18432, 96));
                    }
                } else if (use_fp8_s) {
                    uint8_t* s8 = gdp_fp8_live_[s].layer_fp8(gdp_slot);
                    __half*  sc = gdp_fp8_live_[s].layer_scale(gdp_slot);
                    CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fp8s(
                        qkvz_b, ab_b, w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                        s8, sc, st.conv_q, st.conv_k, st.conv_v, s8, sc, st.conv_q, st.conv_k, st.conv_v,
                        y_b, L, 0u, nullptr, opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
                } else {
                    CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fused_norm(
                        qkvz_b, ab_b, w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                        st.S, st.conv_q, st.conv_k, st.conv_v, st.S, st.conv_q, st.conv_k, st.conv_v,
                        y_b, L, 0u, nullptr, opts_.enable_pdl, stream_, 18432, 96));
                }
            } else {
                gdp_fused_recurrence_kernel<<<24, 256, 0, stream_>>>(
                    qkvz_b + 0, qkvz_b + 3072, qkvz_b + 12288, qkvz_b + 16896,
                    ab_b + 0, ab_b + 24,
                    w.q_conv1d, w.k_conv1d, w.v_conv1d, w.A_log, w.dt_bias, w.o_norm,
                    st.S, st.conv_q, st.conv_k, st.conv_v, y_b,
                    nullptr, nullptr, nullptr, nullptr, L, 18432, 96);
            }
            off += L;
        }
        run_linear(w.wo, d_gdp_y_, d_mix_out_, T_sum);
    };

    auto run_packed_dsa = [&](int dsa_slot) {
        const auto& w = dsa_w_[dsa_slot];
        auto& st = dsa_state_[dsa_slot];
        run_linear(w.wqkv, d_normed_, d_dsa_qkv_, T_sum);
        split_dsa_qkv_kernel<<<(static_cast<size_t>(T_sum) * 4608 + 255) / 256, 256, 0, stream_>>>(
            d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T_sum);
        run_linear(w.idx_wk, d_normed_, d_idx_k_raw_, T_sum);
        layernorm_bf16_kernel<<<T_sum, 128, 0, stream_>>>(d_idx_k_raw_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_, 128, cfg_.dsa.norm_eps, T_sum);
        int off = 0;
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            const int L = lens[b];
            const int32_t* pt_gpu = slot_page_table_gpu(s);
            const __nv_bfloat16* q_b = d_dsa_q_ + static_cast<size_t>(off) * 4096;
            const __nv_bfloat16* k_b = d_dsa_k_ + static_cast<size_t>(off) * 256;
            const __nv_bfloat16* v_b = d_dsa_v_ + static_cast<size_t>(off) * 256;
            __nv_bfloat16*       o_b = d_dsa_o_ + static_cast<size_t>(off) * 4096;
            if (st.fp8_kv) {
                dsa_kv_write_fp8_kernel<<<L, 128, 0, stream_>>>(k_b, v_b, st.kv_fp8, 0, L, pt_gpu);
            } else {
                dsa_kv_write_bf16_kernel<<<L, 256, 0, stream_>>>(k_b, v_b, st.k_bf16, st.v_bf16, 0, L, pt_gpu);
            }
            dsa_indexer_pack_k_only_kernel<<<L, 32, 0, stream_>>>(
                d_idx_k_ + static_cast<size_t>(off) * 128, st.idx_k_fp8, st.idx_k_scale, 0, L, pt_gpu);
            // All packed prompts have L <= 1024 <= topk(2048) -> exact dense causal attention!
            dsa_indexer_select_topk_kernel<<<L, 256, 0, stream_>>>(
                d_idx_scores_, d_idx_topk_, d_idx_topk_len_, 0, opts_.max_seq_len, cfg_.dsa.topk, L);
            if (st.fp8_kv) {
                if (L >= 16) {
                    launch_dsa_sparse_mqa_union_g2_prefill(
                        q_b, st.kv_fp8, d_idx_topk_, d_idx_topk_len_, o_b, cfg_.dsa.topk, L, pt_gpu, stream_);
                } else {
                    dsa_sparse_mqa_kernel<true><<<L, 512, 0, stream_>>>(
                        q_b, st.kv_fp8, nullptr, nullptr, d_idx_topk_, d_idx_topk_len_, o_b, cfg_.dsa.topk, L, pt_gpu);
                }
            } else {
                dsa_sparse_mqa_kernel<false><<<L, 512, 0, stream_>>>(
                    q_b, nullptr, st.k_bf16, st.v_bf16, d_idx_topk_, d_idx_topk_len_, o_b, cfg_.dsa.topk, L, pt_gpu);
            }
            off += L;
        }
        run_linear(w.wo, d_dsa_o_, d_mix_out_, T_sum);
    };

    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& b = cfg_.blocks[bi];
        switch (b.kind) {
            case BlockKind::GDP: {
                const auto& gw = gdp_w_[b.gdp_slot];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
                        d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum);
                }
                next_preread = false;
                run_packed_gdp(b.gdp_slot);
                emit_block_write_and_next_read(d_mix_out_, nullptr, gw.conn, bi);
                break;
            }
            case BlockKind::DENSE_MLP: {
                const auto& df = dense_w_[dense_slot++];
                if (!next_preread) {
                    wide_residual_read_rmsnorm_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
                        d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum);
                }
                next_preread = false;
                (void)last_token_only_tail;
                run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T_sum);
                emit_block_write_and_next_read(d_ffn_out_, nullptr, df.conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_DSA: {
                const auto& dw = dsa_w_[b.dsa_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T_sum);
                }
                next_preread = false;
                run_packed_dsa(b.dsa_slot);
                launch_wide_residual_write_and_read_bf16(
                    d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, max_forget,
                    mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T_sum, b.moe_slot);
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            case BlockKind::SHORTCUT_MOE_GDP: {
                const auto& gw = gdp_w_[b.gdp_slot];
                const auto& mw = moe_w_[b.moe_slot];
                if (!next_preread) {
                    wide_residual_dual_read_rmsnorm_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
                        d_streams_,
                        mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_,
                        cfg_.dim, cfg_.norm_eps, T_sum);
                }
                next_preread = false;
                run_packed_gdp(b.gdp_slot);
                launch_wide_residual_write_and_read_bf16(
                    d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, max_forget,
                    mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T_sum, stream_);
                run_moe(mw, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T_sum, b.moe_slot);
                emit_block_write_and_next_read(d_routed_out_, d_ffn_out_, mw.ffn_conn, bi);
                break;
            }
            default: break;
        }
    }

    if (!final_preread) {
        wide_residual_read_rmsnorm_kernel<<<T_sum, wr_tpb, 0, stream_>>>(
            d_streams_, d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T_sum);
    }
    (void)D;
}

void NemoChonkEngine::prefill_batch_slots(
    int B,
    const int* slots,
    const int32_t* const* tokens,
    const int* lens,
    bool skip_tail_l43_hint,
    int32_t* out_argmax,
    int32_t* out_cand_ids_opt,
    float* out_cand_vals_opt) {

    if (B <= 0 || B > kMaxBatchSlots) throw std::runtime_error("Invalid B in prefill_batch_slots");
    int T_sum = 0;
    for (int b = 0; b < B; ++b) {
        if (slots[b] < 0 || slots[b] >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in prefill_batch_slots");
        if (lens[b] <= 0 || lens[b] > 2048) throw std::runtime_error("Invalid prompt length in prefill_batch_slots");
        reset_slot(slots[b], false);
        ensure_slot_pages(slots[b], 0, lens[b]);
        T_sum += lens[b];
    }
    if (T_sum > 4096) throw std::runtime_error("prefill_batch_slots T_sum exceeds 4096");
    ensure_hidden_capacity(T_sum);
    ensure_scratch(T_sum);

    if (peagle3_engine_ != nullptr) {
        static_cast<chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_)->set_l2_pin_enabled(stream_, false);
    }

    std::vector<int32_t> h_packed(static_cast<size_t>(T_sum));
    int off = 0;
    for (int b = 0; b < B; ++b) {
        std::memcpy(h_packed.data() + off, tokens[b], static_cast<size_t>(lens[b]) * sizeof(int32_t));
        off += lens[b];
    }
    CHONK_CUDA_CHECK(cudaMemcpyAsync(
        d_token_ids_, h_packed.data(), static_cast<size_t>(T_sum) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    run_trunk_packed_prefill_on_stream(B, slots, lens, T_sum, skip_tail_l43_hint);

    // Gather each slot's final hidden row into contiguous d_batch_sync_h_in_[0..B-1] and into d_slot_verify_hidden_[slot, 0]!
    const size_t D = static_cast<size_t>(cfg_.dim);
    off = 0;
    for (int b = 0; b < B; ++b) {
        const __nv_bfloat16* src_h = d_final_hidden_ + static_cast<size_t>(off + lens[b] - 1) * D;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_batch_sync_h_in_ + static_cast<size_t>(b) * D, src_h, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slots[b]) * kMaxVerifySlots * D,
            src_h, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        slot_seq_len_[slots[b]] = lens[b];
        if (slots[b] == 0) seq_len_ = lens[b];
        off += lens[b];
    }

    const int V = cfg_.vocab_size;
    const bool need_sample = (out_cand_ids_opt != nullptr && out_cand_vals_opt != nullptr);
    run_linear_f32(w_lm_head_, d_batch_sync_h_in_, d_logits_, B);
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(B) * sizeof(uint64_t), stream_));
    for (int b = 0; b < B; ++b) {
        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(b) * V, V, d_cs_best_ + b);
    }
    unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, B);
    if (need_sample) {
        sample_extract_mod256_pass1_kernel<<<dim3(32, B), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
        sample_extract_mod256_pass2_kernel<<<B, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
    }
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_argmax, d_batch_target_toks_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (need_sample) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids_opt, d_draft_cands_, static_cast<size_t>(B) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals_opt, d_sample_vals_, static_cast<size_t>(B) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void NemoChonkEngine::forward_trunk(
    const int32_t* h_token_ids,
    int T,
    int kv_pos,
    bool compute_logits,
    bool logits_last_only,
    bool save_gdp_verify_ckpts,
    const LayerTapFn& tap,
    int mid_snap_at_slot2,
    int mid_snap_at_slot3) {

    if (kv_pos + T > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }
    ensure_slot_pages(0, kv_pos, kv_pos + T);
    ensure_hidden_capacity(T);
    ensure_scratch(T);

    // Chunked Prefill (up to 8192 tokens/chunk -> single-chunk 8K SM121a W4A8 BM=128 MoE + Chunk-WY GDP!)
    // Optional mid-prefill snapshots at slot 2 (tight tail) & slot 3 (wide tail) -> Warm 8K <60 ms TTFT!
    const int eff_chunk = effective_prefill_chunk();
    const bool do_snap2 = (opts_.enable_prefix_cache && kv_pos == 0 && mid_snap_at_slot2 > 0 && mid_snap_at_slot2 < T && !tap);
    const bool do_snap3 = (opts_.enable_prefix_cache && kv_pos == 0 && mid_snap_at_slot3 > 0 && mid_snap_at_slot3 < T && mid_snap_at_slot3 != mid_snap_at_slot2 && !tap);
    int off = 0;
    while (off < T) {
        int chunk = std::min(eff_chunk, T - off);
        if (do_snap3 && off < mid_snap_at_slot3 && off + chunk > mid_snap_at_slot3) {
            chunk = mid_snap_at_slot3 - off;
        }
        if (do_snap2 && off < mid_snap_at_slot2 && off + chunk > mid_snap_at_slot2) {
            chunk = mid_snap_at_slot2 - off;
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_token_ids + off,
                                         static_cast<size_t>(chunk) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));
        run_trunk_body_on_stream(chunk, kv_pos + off, 0, nullptr, save_gdp_verify_ckpts,
                                 tap, d_final_hidden_ + static_cast<size_t>(off) * cfg_.dim,
                                 nullptr, nullptr, 0, 0,
                                 (mtp_w_.has_3tap || eagle3_capture_taps_) ? (d_eagle3_taps_ + static_cast<size_t>(off) * 3 * cfg_.dim) : nullptr);
        off += chunk;
        if (do_snap3 && off == mid_snap_at_slot3) {
            std::vector<int32_t> mid_toks(h_token_ids, h_token_ids + mid_snap_at_slot3);
            save_prefix_snapshot(3, mid_toks,
                                 d_final_hidden_ + static_cast<size_t>(mid_snap_at_slot3 - 1) * cfg_.dim, false,
                                 mtp_w_.has_3tap ? (d_eagle3_taps_ + static_cast<size_t>(mid_snap_at_slot3 - 1) * 3 * cfg_.dim) : nullptr);
        }
        if (do_snap2 && off == mid_snap_at_slot2) {
            std::vector<int32_t> mid_toks(h_token_ids, h_token_ids + mid_snap_at_slot2);
            save_prefix_snapshot(2, mid_toks,
                                 d_final_hidden_ + static_cast<size_t>(mid_snap_at_slot2 - 1) * cfg_.dim, false,
                                 mtp_w_.has_3tap ? (d_eagle3_taps_ + static_cast<size_t>(mid_snap_at_slot2 - 1) * 3 * cfg_.dim) : nullptr);
        }
    }

    // 4. LM Head (FP32 logits per SPEC.md §5.7)
    if (compute_logits) {
        if (logits_last_only) {
            run_linear_f32(w_lm_head_, d_final_hidden_ + static_cast<size_t>(T - 1) * cfg_.dim, d_logits_, 1);
            if (tap) {
                CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                tap("prefill_logits_last", d_logits_, true, static_cast<size_t>(cfg_.vocab_size));
            }
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, T);
            if (tap) {
                CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                tap("prefill_logits_last", d_logits_ + static_cast<size_t>(T - 1) * cfg_.vocab_size, true, static_cast<size_t>(cfg_.vocab_size));
            }
        }
    }

    slot_seq_len_[0] = kv_pos + T;
    seq_len_ = slot_seq_len_[0];
}

// ============================================================================
// MTP-3 Drafter Body (Single-Stream + Continuous-Batched C4, Graph-Capturable!)
// ============================================================================
void NemoChonkEngine::run_mtp_body_on_stream(
    const __nv_bfloat16* d_h_prev, int T, int mtp_kv_pos, int seq_slot,
    const int32_t* d_pos_ptr, __nv_bfloat16* d_mtp_out,
    bool use_3tap, const __nv_bfloat16* d_3tap_in) {

    const __nv_bfloat16* h_in = d_h_prev;
    if (mtp_w_.has_3tap && use_3tap && d_3tap_in != nullptr) {
        eagle3_build_hcat_bf16_kernel<<<T, 256, 0, stream_>>>(
            d_3tap_in, d_mtp_3tap_cat_, T, cfg_.dim, cfg_.norm_eps);
        run_linear(mtp_w_.fc_3tap, d_mtp_3tap_cat_, d_mtp_3tap_out_, T);
        const size_t h_elems = static_cast<size_t>(T) * cfg_.dim;
        plain_residual_add_bf16_kernel<<<(h_elems + 255) / 256, 256, 0, stream_>>>(
            d_mtp_3tap_out_, d_h_prev, nullptr, h_elems);
        h_in = d_mtp_3tap_out_;
    }

    embedding_lookup_bf16_kernel<<<T, 256, 0, stream_>>>(d_tok_embeddings_, d_token_ids_, d_mtp_emb_, cfg_.dim, T);
    mtp_norm_concat_bf16_kernel<<<T, 256, 0, stream_>>>(
        d_mtp_emb_, h_in, mtp_w_.norm_e, mtp_w_.norm_h, d_mtp_fused_, cfg_.dim, cfg_.norm_eps, T);
    run_linear(mtp_w_.mtp_linear, d_mtp_fused_, d_mtp_res_, T);

    // V8 3-Tap KV-Only Refresh on T_sync tokens 0..T-2 (100% bit-exact 0.0000 KL!):
    // When caller only reads final row T-1 (d_mtp_out == nullptr), write K/V for all T tokens into mtp_dsa_state_,
    // then run DSA attention + wo + Shortcut MoE + Shared ONLY on final row T-1!
    if (opts_.use_mtp_kv_refresh && T > 1 && d_mtp_out == nullptr) {
        const size_t D = static_cast<size_t>(cfg_.dim);
        const size_t last = static_cast<size_t>(T - 1);
        const int32_t* pt_gpu = slot_page_table_gpu(seq_slot);

        rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.dsa.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
        run_linear(mtp_w_.dsa.wqkv, d_normed_, d_dsa_qkv_, T);
        const size_t qkv_total = static_cast<size_t>(T) * 4608;
        split_dsa_qkv_kernel<<<(qkv_total + 255) / 256, 256, 0, stream_>>>(
            d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, T);
        if (d_pos_ptr != nullptr) {
            if (mtp_dsa_state_.fp8_kv) {
                dsa_kv_write_fp8_dpos_kernel<<<T, 128, 0, stream_>>>(d_dsa_k_, d_dsa_v_, mtp_dsa_state_.kv_fp8, d_pos_ptr, T, pt_gpu);
            } else {
                dsa_kv_write_bf16_dpos_kernel<<<T, 256, 0, stream_>>>(d_dsa_k_, d_dsa_v_, mtp_dsa_state_.k_bf16, mtp_dsa_state_.v_bf16, d_pos_ptr, T, pt_gpu);
            }
        } else {
            if (mtp_dsa_state_.fp8_kv) {
                dsa_kv_write_fp8_kernel<<<T, 128, 0, stream_>>>(d_dsa_k_, d_dsa_v_, mtp_dsa_state_.kv_fp8, mtp_kv_pos, T, pt_gpu);
            } else {
                dsa_kv_write_bf16_kernel<<<T, 256, 0, stream_>>>(d_dsa_k_, d_dsa_v_, mtp_dsa_state_.k_bf16, mtp_dsa_state_.v_bf16, mtp_kv_pos, T, pt_gpu);
            }
        }

        // Run attention + wo + MoE + Shared ONLY on final row T-1!
        mtp_local_window_topk_kernel<<<1, 256, 0, stream_>>>(
            d_idx_topk_, d_idx_topk_len_, mtp_kv_pos, d_pos_ptr, cfg_.dsa.topk, 1, T - 1);
        const __nv_bfloat16* q_last = d_dsa_q_ + last * 4096;
        if (opts_.use_dsa_v8 && mtp_dsa_state_.fp8_kv) {
            launch_dsa_splitk_mqa(
                q_last, mtp_dsa_state_.kv_fp8, pt_gpu, nullptr, d_idx_topk_, d_idx_topk_len_,
                d_dsa_o_, 1, max_pages_per_seq_, cfg_.dsa.topk, 0, stream_);
        } else if (mtp_dsa_state_.fp8_kv) {
            dsa_sparse_mqa_kernel<true><<<1, 512, 0, stream_>>>(
                q_last, mtp_dsa_state_.kv_fp8, nullptr, nullptr, d_idx_topk_, d_idx_topk_len_,
                d_dsa_o_, cfg_.dsa.topk, 1, pt_gpu);
        } else {
            dsa_sparse_mqa_kernel<false><<<1, 512, 0, stream_>>>(
                q_last, nullptr, mtp_dsa_state_.k_bf16, mtp_dsa_state_.v_bf16, d_idx_topk_, d_idx_topk_len_,
                d_dsa_o_, cfg_.dsa.topk, 1, pt_gpu);
        }
        run_linear(mtp_w_.dsa.wo, d_dsa_o_, d_mix_out_, 1);

        __nv_bfloat16* res_last = d_mtp_res_ + last * D;
        rmsnorm_bf16_kernel<<<1, 256, 0, stream_>>>(res_last, mtp_w_.moe.shortcut_pre_norm, d_sc_normed_, cfg_.dim, cfg_.norm_eps, 1);
        plain_residual_add_bf16_kernel<<<(D + 255) / 256, 256, 0, stream_>>>(res_last, d_mix_out_, nullptr, D);
        rmsnorm_bf16_kernel<<<1, 256, 0, stream_>>>(res_last, mtp_w_.moe.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, 1);
        run_moe(mtp_w_.moe, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, 1);
        plain_residual_add_bf16_kernel<<<(D + 255) / 256, 256, 0, stream_>>>(res_last, d_routed_out_, d_ffn_out_, D);
        rmsnorm_bf16_kernel<<<1, 256, 0, stream_>>>(res_last, mtp_w_.mtp_norm, d_mtp_h_out_ + last * D, cfg_.dim, cfg_.norm_eps, 1);
        return;
    }

    rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.moe.shortcut_pre_norm, d_sc_normed_, cfg_.dim, cfg_.norm_eps, T);
    rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.dsa.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
    run_dsa(mtp_w_.dsa, mtp_dsa_state_, d_normed_, d_mix_out_, T, mtp_kv_pos, seq_slot, d_pos_ptr, true);

    size_t res_elems = static_cast<size_t>(T) * cfg_.dim;
    plain_residual_add_bf16_kernel<<<(res_elems + 255) / 256, 256, 0, stream_>>>(d_mtp_res_, d_mix_out_, nullptr, res_elems);

    rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.moe.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
    run_moe(mtp_w_.moe, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, T);
    plain_residual_add_bf16_kernel<<<(res_elems + 255) / 256, 256, 0, stream_>>>(d_mtp_res_, d_routed_out_, d_ffn_out_, res_elems);

    __nv_bfloat16* m_out = (d_mtp_out != nullptr) ? d_mtp_out : d_mtp_h_out_;
    rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.mtp_norm, m_out, cfg_.dim, cfg_.norm_eps, T);
}

void NemoChonkEngine::run_mtp_body_batch_on_stream(
    const __nv_bfloat16* d_h_prev, int B, int T_per_seq, const int32_t* d_valid_lens,
    bool use_3tap, const __nv_bfloat16* d_3tap_in) {

    const int M = B * T_per_seq;
    const __nv_bfloat16* h_in = d_h_prev;
    if (mtp_w_.has_3tap && use_3tap && d_3tap_in != nullptr) {
        eagle3_build_hcat_bf16_kernel<<<M, 256, 0, stream_>>>(
            d_3tap_in, d_mtp_3tap_cat_, M, cfg_.dim, cfg_.norm_eps);
        run_linear(mtp_w_.fc_3tap, d_mtp_3tap_cat_, d_mtp_3tap_out_, M);
        const size_t h_elems = static_cast<size_t>(M) * cfg_.dim;
        plain_residual_add_bf16_kernel<<<(h_elems + 255) / 256, 256, 0, stream_>>>(
            d_mtp_3tap_out_, d_h_prev, nullptr, h_elems);
        h_in = d_mtp_3tap_out_;
    }

    embedding_lookup_bf16_kernel<<<M, 256, 0, stream_>>>(d_tok_embeddings_, d_token_ids_, d_mtp_emb_, cfg_.dim, M);
    mtp_norm_concat_bf16_kernel<<<M, 256, 0, stream_>>>(
        d_mtp_emb_, h_in, mtp_w_.norm_e, mtp_w_.norm_h, d_mtp_fused_, cfg_.dim, cfg_.norm_eps, M);
    run_linear(mtp_w_.mtp_linear, d_mtp_fused_, d_mtp_res_, M);

    rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.moe.shortcut_pre_norm, d_sc_normed_, cfg_.dim, cfg_.norm_eps, M);
    rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.dsa.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
    run_dsa_batch(mtp_w_.dsa, mtp_dsa_state_, d_normed_, d_mix_out_, B, T_per_seq, d_batch_mtp_pos_, d_valid_lens, true);

    size_t res_elems = static_cast<size_t>(M) * cfg_.dim;
    plain_residual_add_bf16_kernel<<<(res_elems + 255) / 256, 256, 0, stream_>>>(d_mtp_res_, d_mix_out_, nullptr, res_elems);

    rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.moe.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, M);
    run_moe(mtp_w_.moe, d_sc_normed_, d_normed_, d_routed_out_, d_ffn_out_, M);
    plain_residual_add_bf16_kernel<<<(res_elems + 255) / 256, 256, 0, stream_>>>(d_mtp_res_, d_routed_out_, d_ffn_out_, res_elems);

    rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(d_mtp_res_, mtp_w_.mtp_norm, d_mtp_h_out_, cfg_.dim, cfg_.norm_eps, M);
}

void NemoChonkEngine::forward_mtp(
    const int32_t* h_token_ids,
    const __nv_bfloat16* d_h_prev,
    int T,
    int mtp_kv_pos,
    bool compute_last_logits,
    const __nv_bfloat16* d_taps_opt) {
    forward_mtp_slot(0, h_token_ids, d_h_prev, T, mtp_kv_pos, compute_last_logits, d_taps_opt);
}

void NemoChonkEngine::forward_mtp_slot(
    int slot,
    const int32_t* h_token_ids,
    const __nv_bfloat16* d_h_prev,
    int T,
    int mtp_kv_pos,
    bool compute_last_logits,
    const __nv_bfloat16* d_taps_opt) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot in forward_mtp_slot");
    ensure_slot_pages(slot, mtp_kv_pos, mtp_kv_pos + T);
    ensure_hidden_capacity(T);
    ensure_scratch(T);
    const __nv_bfloat16* taps_base = nullptr;
    if (mtp_w_.has_3tap) {
        if (d_taps_opt != nullptr) {
            taps_base = d_taps_opt;
        } else if (d_h_prev == d_final_hidden_ && d_eagle3_taps_ != nullptr) {
            taps_base = d_eagle3_taps_;
        } else if (d_h_prev == slot_last_hidden(slot) && d_slot_verify_taps_ != nullptr) {
            taps_base = d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * cfg_.dim;
        }
    }
    const int eff_chunk = effective_prefill_chunk();
    for (int off = 0; off < T; off += eff_chunk) {
        int chunk = std::min(eff_chunk, T - off);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_token_ids + off,
                                         static_cast<size_t>(chunk) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));
        // V9 Wave A3 Smoking-Gun Fix: pass d_mtp_out = nullptr so use_mtp_kv_refresh runs KV-only refresh
        // on tokens 0..chunk-2 (30 ms -> 2 ms!), computing full MTP only on final token T-1 when needed!
        const bool is_last_chunk = (off + chunk >= T);
        __nv_bfloat16* mtp_out_ptr = (opts_.use_mtp_kv_refresh && chunk > 1 && (!compute_last_logits || !is_last_chunk))
            ? nullptr
            : ((opts_.use_mtp_kv_refresh && chunk > 1 && is_last_chunk) ? nullptr : (d_mtp_h_out_ + static_cast<size_t>(off) * cfg_.dim));
        run_mtp_body_on_stream(d_h_prev + static_cast<size_t>(off) * cfg_.dim, chunk,
                               mtp_kv_pos + off, slot, nullptr,
                               mtp_out_ptr,
                               taps_base != nullptr,
                               (taps_base != nullptr) ? (taps_base + static_cast<size_t>(off) * 3 * cfg_.dim) : nullptr);
        if (mtp_out_ptr == nullptr && compute_last_logits && is_last_chunk && off > 0) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_h_out_ + static_cast<size_t>(T - 1) * cfg_.dim,
                d_mtp_h_out_ + static_cast<size_t>(chunk - 1) * cfg_.dim,
                static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
    }
    if (compute_last_logits) {
        run_linear_f32(w_lm_head_, d_mtp_h_out_ + static_cast<size_t>(T - 1) * cfg_.dim, d_logits_, 1);
    }
    slot_mtp_pos_[slot] = mtp_kv_pos + T;
}

int32_t NemoChonkEngine::seed_slot_mtp_d0(int slot, const int32_t* sync_toks, int n_sync, int mtp_kv_pos) {
    forward_mtp_slot(slot, sync_toks, slot_last_hidden(slot), n_sync, mtp_kv_pos, true);
    CHONK_CUDA_CHECK(cudaMemcpyAsync(
        d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * cfg_.dim,
        d_mtp_h_out_ + static_cast<size_t>(n_sync - 1) * cfg_.dim,
        static_cast<size_t>(cfg_.dim) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream_));
    return argmax_last_logits();
}

// ============================================================================
// Zero-Recapture CUDA-Graph Accelerated Decode & MTP-3 Entrypoints
// ============================================================================
int32_t NemoChonkEngine::step_trunk_m1_greedy(int32_t token_id, int kv_pos, bool use_cs) {
    if (kv_pos + 1 > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
    ensure_slot_pages(0, kv_pos, kv_pos + 1);
    ensure_scratch(4);
    const bool cs_active = use_cs && (d_lm_head_seg_norms_ != nullptr);

    if (!opts_.enable_cuda_graph) {
        forward_trunk(&token_id, 1, kv_pos, !cs_active, true, false);
        return cs_active ? argmax_cauchy_schwarz_last_hidden() : argmax_last_logits();
    }

    if (g_trunk_m1_ == nullptr || g_trunk_m1_cs_ != cs_active) {
        if (g_trunk_m1_) { cudaGraphExecDestroy(g_trunk_m1_); g_trunk_m1_ = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        run_trunk_body_on_stream(1, 0, 0, d_kv_pos_, false, nullptr);
        CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, sizeof(uint64_t), stream_));
        if (cs_active) {
            compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(d_final_hidden_, d_h_seg_norms_);
            lm_head_cauchy_schwarz_bf16_kernel<<<(cfg_.vocab_size + 3) / 4, 128, 0, stream_>>>(
                w_lm_head_.w_bf16, d_lm_head_seg_norms_, d_final_hidden_, d_h_seg_norms_,
                d_cs_best_, nullptr, cfg_.vocab_size, 4096);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, 1);
            argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_, cfg_.vocab_size, d_cs_best_);
        }
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_trunk_m1_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_trunk_m1_cs_ = cs_active;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_trunk_m1_, stream_));
    uint64_t h_best = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_best, d_cs_best_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + 1;
    seq_len_ = slot_seq_len_[0];
    return cfg_.vocab_size - 1 - static_cast<int32_t>(h_best & 0xFFFFFFFFULL);
}

void NemoChonkEngine::extract_last_logits_top512(int32_t out_ids[512], float out_vals[512]) {
    ensure_scratch(5);
    const int V = cfg_.vocab_size;
    sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
        d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
    sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
        d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_ids, d_draft_cands_, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_vals, d_sample_vals_, 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void NemoChonkEngine::step_trunk_m1_sample(
    int32_t token_id, int kv_pos, int32_t out_ids[512], float out_vals[512]) {

    if (kv_pos + 1 > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
    ensure_slot_pages(0, kv_pos, kv_pos + 1);
    ensure_scratch(5);
    const int V = cfg_.vocab_size;

    if (!opts_.enable_cuda_graph) {
        forward_trunk(&token_id, 1, kv_pos, true, true, false);
        extract_last_logits_top512(out_ids, out_vals);
        return;
    }

    if (g_trunk_m1_sample_ == nullptr) {
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        run_trunk_body_on_stream(1, 0, 0, d_kv_pos_, false, nullptr);
        run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, 1);
        sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
        sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_trunk_m1_sample_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_trunk_m1_sample_, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_ids, d_draft_cands_, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_vals, d_sample_vals_, 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + 1;
    seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_trunk_m4_verify_greedy(
    const int32_t token_ids[4], int kv_pos, bool use_cs, int32_t out_target[4]) {

    if (kv_pos + 4 > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
    ensure_slot_pages(0, kv_pos, kv_pos + 4);
    ensure_scratch(4);
    const bool cs_active = use_cs && (d_lm_head_seg_norms_ != nullptr);

    if (!opts_.enable_cuda_graph) {
        forward_trunk(token_ids, 4, kv_pos, !cs_active, false, true);
        if (cs_active) {
            argmax_cauchy_schwarz_m4(d_final_hidden_, out_target);
        } else {
            for (int i = 0; i < 4; ++i) out_target[i] = argmax_logits_row(i);
        }
        return;
    }

    if (g_trunk_m4_ == nullptr || g_trunk_m4_cs_ != cs_active) {
        if (g_trunk_m4_) { cudaGraphExecDestroy(g_trunk_m4_); g_trunk_m4_ = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        run_trunk_body_on_stream(4, 0, 0, d_kv_pos_, true, nullptr);
        CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, 4 * sizeof(uint64_t), stream_));
        if (cs_active) {
            // 4 sequential M=1 CS kernels (4 x 0.55 ms = ~2.2 ms!) beats M=4 union when tokens diverge!
            for (int i = 0; i < 4; ++i) {
                const __nv_bfloat16* h_i = d_final_hidden_ + static_cast<size_t>(i) * cfg_.dim;
                compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(h_i, d_h_seg_norms_ + i * 16);
                lm_head_cauchy_schwarz_bf16_kernel<<<(cfg_.vocab_size + 3) / 4, 128, 0, stream_>>>(
                    w_lm_head_.w_bf16, d_lm_head_seg_norms_, h_i, d_h_seg_norms_ + i * 16,
                    d_cs_best_ + i, nullptr, cfg_.vocab_size, 4096);
            }
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, 4);
            for (int i = 0; i < 4; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * cfg_.vocab_size, cfg_.vocab_size, d_cs_best_ + i);
            }
        }
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_trunk_m4_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_trunk_m4_cs_ = cs_active;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, token_ids, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_trunk_m4_, stream_));
    uint64_t h_best[4] = {};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(h_best, d_cs_best_, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    seq_len_ = kv_pos + 4;
    for (int i = 0; i < 4; ++i) {
        out_target[i] = cfg_.vocab_size - 1 - static_cast<int32_t>(h_best[i] & 0xFFFFFFFFULL);
    }
}

void NemoChonkEngine::emit_draft_head_argmax_on_stream(
    const __nv_bfloat16* d_h_row, bool use_cs, bool allow_shortlist) {

    const int V = cfg_.vocab_size;
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, sizeof(uint64_t), stream_));

    // Auto-bypass ASCII+Special shortlist if prompt contains non-ASCII UTF-8 bytes!
    // Tiered multilingual W2 head: Band 0 (141K ASCII+Latin+Punct) when allow_shortlist=true,
    // full 262K W2 (0.95 ms vs 2.20 ms INT4) when CJK/Cyrillic/Arabic/Emoji appears!
    const bool draft_usable = (opts_.draft_head != DraftHeadMode::None) &&
                              (allow_shortlist || draft_has_full_vocab());
    const int Vd = trunk_w2_scan_rows(allow_shortlist);

    auto run_mod256_rescore_512 = [&](int v_scan) {
        if (w_lm_head_.dtype == WeightDType::FP8) {
            // Fast SMEM K=64 Top-64 exact rescore (16 CTAs vs 128 CTAs non-SMEM -> -0.10 ms/draft step, 0.0000 KL!)
            constexpr int K_rescore = 64;
            draft_extract_mod256_batch_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan, v_scan);
            draft_extract_mod256_batch_pass2_kernel<K_rescore><<<dim3(1, 1), 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                d_draft_cands_, d_draft_row_to_vocab_);
            launch_rescore_candidates_fp8_batch_v9(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, d_cs_best_,
                nullptr, nullptr, 1, V, K_rescore, 1, nullptr, stream_);
            return;
        }
        // True Mod-256 strided Top-2 (512 candidates, 0 ASCII clustering collision!) + exact rescore
        draft_extract_mod256_pass1_kernel<<<32, 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan);
        draft_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_row_to_vocab_);
        if (w_lm_head_.dtype == WeightDType::MXFP4) {
            rescore_candidates_mxfp4_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, d_cs_best_, V, 512);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, d_h_row, d_draft_cands_, d_cs_best_, V, 512);
        } else if (w_lm_head_.dtype == WeightDType::BF16) {
            rescore_candidates_bf16_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_bf16, d_h_row, d_draft_cands_, d_cs_best_, V, 512);
        } else {
            argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_, v_scan, d_cs_best_);
        }
    };

    if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
        // V6 Tiered Multilingual W2 MTP Draft Head (64K Latin+ASCII -> 0.34 ms; full 262K non-Latin -> 0.95 ms; 0.0000 trunk KL!)
        const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
        bf16_to_half_div16_and_gsum64_kernel<<<cfg_.dim / 64, 32, 0, stream_>>>(
            d_h_row, d_fp8_x_h_, d_draft_gsum_, cfg_.dim);
        gemv_w2_g64_draft_lm_head_h2_kernel<<<(Vd_mtp + 7) / 8, 128, 0, stream_>>>(
            d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, cfg_.dim);
        run_mod256_rescore_512(Vd_mtp);
        return;
    }

    if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
        // High-accuracy MSE-clipped INT4-g32 Draft Head (238 MB shortlist -> ~0.95 ms!) + 512-cand rescore!
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_row, d_fp8_x_h_, d_int4_gsum_, d_logits_, 1, Vd, cfg_.dim, false, stream_);
        run_mod256_rescore_512(Vd);
        return;
    }

    if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
        // Ultra-fast MXFP4 Draft Head (202 MB shortlist -> ~0.85 ms!) + 512-cand exact rescore!
        bf16_to_half_div16_kernel<<<(cfg_.dim + 255) / 256, 256, 0, stream_>>>(d_h_row, d_fp8_x_h_, cfg_.dim);
        gemv_mxfp4_draft_lm_head_h2_kernel<<<(Vd + 3) / 4, 128, 0, stream_>>>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_fp8_x_h_, d_logits_, Vd, cfg_.dim);
        run_mod256_rescore_512(Vd);
        return;
    }

    if (use_cs && d_lm_head_seg_norms_ != nullptr) {
        compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(d_h_row, d_h_seg_norms_);
        lm_head_cauchy_schwarz_bf16_kernel<<<(V + 3) / 4, 128, 0, stream_>>>(
            w_lm_head_.w_bf16, d_lm_head_seg_norms_, d_h_row, d_h_seg_norms_,
            d_cs_best_, nullptr, V, 4096);
    } else {
        run_linear_f32(w_lm_head_, d_h_row, d_logits_, 1);
        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_, V, d_cs_best_);
    }
}

void NemoChonkEngine::emit_draft_head_top2_on_stream(
    const __nv_bfloat16* d_h_row, bool allow_shortlist,
    int32_t* dst_top1, int32_t* dst_top2) {

    const int V = cfg_.vocab_size;
    // Tiered multilingual W2 head: Band 0 (141K ASCII+Latin+Punct) when allow_shortlist=true,
    // full 262K W2 (0.95 ms vs 2.20 ms INT4) when CJK/Cyrillic/Arabic/Emoji appears!
    const bool draft_usable = (opts_.draft_head != DraftHeadMode::None) &&
                              (allow_shortlist || draft_has_full_vocab());
    const int Vd = trunk_w2_scan_rows(allow_shortlist);

    auto run_mod256_rescore_to_vals = [&](int v_scan) {
        draft_extract_mod256_pass1_kernel<<<32, 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan);
        draft_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_row_to_vocab_);
        if (w_lm_head_.dtype == WeightDType::FP8) {
            rescore_candidates_fp8_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::MXFP4) {
            rescore_candidates_mxfp4_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else {
            rescore_candidates_bf16_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_bf16, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        }
    };

    if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
        const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
        bf16_to_half_div16_and_gsum64_kernel<<<cfg_.dim / 64, 32, 0, stream_>>>(
            d_h_row, d_fp8_x_h_, d_draft_gsum_, cfg_.dim);
        gemv_w2_g64_draft_lm_head_h2_kernel<<<(Vd_mtp + 7) / 8, 128, 0, stream_>>>(
            d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, cfg_.dim);
        run_mod256_rescore_to_vals(Vd_mtp);
    } else if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_row, d_fp8_x_h_, d_int4_gsum_, d_logits_, 1, Vd, cfg_.dim, false, stream_);
        run_mod256_rescore_to_vals(Vd);
    } else if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
        bf16_to_half_div16_kernel<<<(cfg_.dim + 255) / 256, 256, 0, stream_>>>(d_h_row, d_fp8_x_h_, cfg_.dim);
        gemv_mxfp4_draft_lm_head_h2_kernel<<<(Vd + 3) / 4, 128, 0, stream_>>>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_fp8_x_h_, d_logits_, Vd, cfg_.dim);
        run_mod256_rescore_to_vals(Vd);
    } else {
        run_linear_f32(w_lm_head_, d_h_row, d_logits_, 1);
        sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
        sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_rescore_vals_);
    }

    draft_top2_from_rescore_kernel<<<1, 256, 0, stream_>>>(
        d_draft_cands_, d_draft_rescore_vals_, 512, dst_top1, dst_top2);
}

void NemoChonkEngine::emit_draft_head_sample_on_stream(
    const __nv_bfloat16* d_h_row, int step_idx, bool allow_shortlist,
    int32_t* dst_tok, int32_t* saved_ids, float* saved_probs,
    int32_t* dst_tok_b0, float* saved_probs_b0) {

    const int V = cfg_.vocab_size;
    // Tiered multilingual W2 head: Band 0 (141K ASCII+Latin+Punct) when allow_shortlist=true,
    // full 262K W2 (0.95 ms vs 2.20 ms INT4) when CJK/Cyrillic/Arabic/Emoji appears!
    const bool draft_usable = (opts_.draft_head != DraftHeadMode::None) &&
                              (allow_shortlist || draft_has_full_vocab());
    const int Vd = trunk_w2_scan_rows(allow_shortlist);

    auto run_mod256_rescore_to_vals = [&](int v_scan) {
        draft_extract_mod256_pass1_kernel<<<32, 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan);
        draft_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_row_to_vocab_);
        if (w_lm_head_.dtype == WeightDType::FP8) {
            rescore_candidates_fp8_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::MXFP4) {
            rescore_candidates_mxfp4_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else {
            rescore_candidates_bf16_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_bf16, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        }
    };

    if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
        const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
        bf16_to_half_div16_and_gsum64_kernel<<<cfg_.dim / 64, 32, 0, stream_>>>(
            d_h_row, d_fp8_x_h_, d_draft_gsum_, cfg_.dim);
        gemv_w2_g64_draft_lm_head_h2_kernel<<<(Vd_mtp + 7) / 8, 128, 0, stream_>>>(
            d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, cfg_.dim);
        run_mod256_rescore_to_vals(Vd_mtp);
    } else if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_row, d_fp8_x_h_, d_int4_gsum_, d_logits_, 1, Vd, cfg_.dim, false, stream_);
        run_mod256_rescore_to_vals(Vd);
    } else if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
        bf16_to_half_div16_kernel<<<(cfg_.dim + 255) / 256, 256, 0, stream_>>>(d_h_row, d_fp8_x_h_, cfg_.dim);
        gemv_mxfp4_draft_lm_head_h2_kernel<<<(Vd + 3) / 4, 128, 0, stream_>>>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_fp8_x_h_, d_logits_, Vd, cfg_.dim);
        run_mod256_rescore_to_vals(Vd);
    } else {
        run_linear_f32(w_lm_head_, d_h_row, d_logits_, 1);
        sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
        sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_rescore_vals_);
    }

    launch_sample_draft_top512_v9(
        d_draft_cands_, d_draft_rescore_vals_,
        static_cast<const DraftSampleParamsGpu*>(d_draft_sample_params_),
        step_idx, dst_tok, saved_ids, saved_probs,
        dst_tok_b0, saved_probs_b0, stream_);
}

int32_t NemoChonkEngine::step_mtp_t_draft_greedy(
    const int32_t* h_token_ids, const __nv_bfloat16* d_h_prev, int T, int mtp_kv_pos, bool use_cs) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (T < 1 || T > kMaxVerifySlots) throw std::runtime_error("step_mtp_t_draft_greedy requires T in 1..9");
    if (mtp_kv_pos + T > opts_.max_seq_len) throw std::runtime_error("MTP seq length exceeds max_seq_len");
    ensure_slot_pages(0, mtp_kv_pos, mtp_kv_pos + T);
    ensure_scratch(T);
    const bool cs_active = use_cs && (d_lm_head_seg_norms_ != nullptr) && (opts_.draft_head == DraftHeadMode::None);

    // Copy T hidden rows into fixed graph input buffer d_mtp_h_in_
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in_, d_h_prev, static_cast<size_t>(T) * cfg_.dim * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_token_ids, static_cast<size_t>(T) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));
        const bool use_3tap = (mtp_w_.has_3tap && d_h_prev == d_final_hidden_ && d_eagle3_taps_ != nullptr);
        run_mtp_body_on_stream(d_mtp_h_in_, T, mtp_kv_pos, 0, nullptr, nullptr, use_3tap, use_3tap ? d_eagle3_taps_ : nullptr);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_ + static_cast<size_t>(T - 1) * cfg_.dim, cs_active);
        uint64_t h_best = 0;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_best, d_cs_best_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return cfg_.vocab_size - 1 - static_cast<int32_t>(h_best & 0xFFFFFFFFULL);
    }

    if (g_mtp_step_[T] == nullptr || g_mtp_step_cs_[T] != cs_active) {
        if (g_mtp_step_[T]) { cudaGraphExecDestroy(g_mtp_step_[T]); g_mtp_step_[T] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        run_mtp_body_on_stream(d_mtp_h_in_, T, 0, 0, d_kv_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_ + static_cast<size_t>(T - 1) * cfg_.dim, cs_active);
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_step_[T], graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_mtp_step_cs_[T] = cs_active;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_token_ids, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &mtp_kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_step_[T], stream_));
    uint64_t h_best = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_best, d_cs_best_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_mtp_pos_[0] = mtp_kv_pos + T;
    return cfg_.vocab_size - 1 - static_cast<int32_t>(h_best & 0xFFFFFFFFULL);
}

// ============================================================================
// Fused 1-Graph MTP-3/4/5/6 Speculative Rounds (ONLY ONE cudaStreamSynchronize / Round!)
//   Supports BOTH Greedy AND Exact Lossless Speculative Rejection Sampling (temp > 0)!
// ============================================================================
void NemoChonkEngine::step_mtp_round_from_d0(
    int32_t next_tok, int32_t d0, const __nv_bfloat16* d_h_d0_row,
    int kv_pos, int mtp_pos, int mtp_depth, bool use_cs, bool allow_shortlist,
    int32_t* out_verify_toks, int32_t* out_target) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (mtp_depth < 3 || mtp_depth > 6) mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3; // 0=MTP-3, 1=MTP-4, 2=MTP-5, 3=MTP-6
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }
    ensure_slot_pages(0, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + mtp_depth - 1));
    ensure_scratch(M_ver);
    ensure_hidden_capacity(M_ver);
    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool cs_active = use_cs && (d_lm_head_seg_norms_ != nullptr);
    const bool draft_cs = cs_active && (opts_.draft_head == DraftHeadMode::None);
    const bool fast_lm = (!cs_active) && can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (cs_active ? 1 : 0) | (allow_shortlist ? 2 : 0) | (fast_lm ? 4 : 0);

    if (!opts_.enable_cuda_graph) {
        out_verify_toks[0] = next_tok;
        out_verify_toks[1] = d0;
        const __nv_bfloat16* h_cur = d_h_d0_row;
        for (int s = 1; s < mtp_depth; ++s) {
            out_verify_toks[s + 1] = step_mtp_m1_draft_greedy(out_verify_toks[s], h_cur, mtp_pos + s - 1, use_cs);
            h_cur = d_mtp_h_out_;
        }
        forward_trunk(out_verify_toks, M_ver, kv_pos, !cs_active, false, true);
        if (cs_active) {
            for (int i = 0; i < M_ver; ++i) {
                out_target[i] = argmax_cauchy_schwarz_hidden(d_final_hidden_ + static_cast<size_t>(i) * D);
            }
        } else {
            for (int i = 0; i < M_ver; ++i) out_target[i] = argmax_logits_row(i);
        }
        return;
    }

    if (g_mtp_round0_[d_idx] == nullptr || g_mtp_round0_key_[d_idx] != key) {
        if (g_mtp_round0_[d_idx]) { cudaGraphExecDestroy(g_mtp_round0_[d_idx]); g_mtp_round0_[d_idx] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));

        // Draft d1 .. d_{mtp_depth-1}
        for (int s = 1; s < mtp_depth; ++s) {
            if (s > 1) {
                inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
                copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
            }
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_argmax_on_stream(d_mtp_h_out_, draft_cs, allow_shortlist);
            unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + s + 1, V);
        }

        // Full 40-block M_ver Verify on d_verify_toks_[0..M_ver-1]
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (cs_active) {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            for (int i = 0; i < M_ver; ++i) {
                const __nv_bfloat16* h_i = d_final_hidden_ + static_cast<size_t>(i) * D;
                compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(h_i, d_h_seg_norms_ + i * 16);
                lm_head_cauchy_schwarz_bf16_kernel<<<(V + 3) / 4, 128, 0, stream_>>>(
                    w_lm_head_.w_bf16, d_lm_head_seg_norms_, h_i, d_h_seg_norms_ + i * 16,
                    d_cs_best_ + i, nullptr, V, 4096);
            }
        } else if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);

        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_round0_[d_idx], graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_mtp_round0_key_[d_idx] = key;
    }

    int32_t seed2[2] = {next_tok, d0};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in_, d_h_d0_row, static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, seed2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_round0_[d_idx], stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + M_ver;
    seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_round_fused(
    const int32_t* h_emitted, int T_sync, int32_t next_tok,
    int kv_pos, int mtp_pos, int mtp_depth, bool use_cs, bool allow_shortlist,
    int32_t* out_verify_toks, int32_t* out_target) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (mtp_depth < 3 || mtp_depth > 6) mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_round_fused requires T_sync in 1..9");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }
    ensure_slot_pages(0, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + mtp_depth - 1));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));
    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool cs_active = use_cs && (d_lm_head_seg_norms_ != nullptr);
    const bool draft_cs = cs_active && (opts_.draft_head == DraftHeadMode::None);
    const bool fast_lm = (!cs_active) && can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (cs_active ? 1 : 0) | (allow_shortlist ? 2 : 0) | (fast_lm ? 4 : 0);

    if (!opts_.enable_cuda_graph) {
        out_verify_toks[0] = next_tok;
        out_verify_toks[1] = step_mtp_t_draft_greedy(h_emitted, d_final_hidden_, T_sync, mtp_pos, use_cs);
        const __nv_bfloat16* h_cur = d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D;
        for (int s = 1; s < mtp_depth; ++s) {
            out_verify_toks[s + 1] = step_mtp_m1_draft_greedy(out_verify_toks[s], h_cur, mtp_pos + T_sync + s - 1, use_cs);
            h_cur = d_mtp_h_out_;
        }
        forward_trunk(out_verify_toks, M_ver, kv_pos, !cs_active, false, true);
        if (cs_active) {
            for (int i = 0; i < M_ver; ++i) {
                out_target[i] = argmax_cauchy_schwarz_hidden(d_final_hidden_ + static_cast<size_t>(i) * D);
            }
        } else {
            for (int i = 0; i < M_ver; ++i) out_target[i] = argmax_logits_row(i);
        }
        return;
    }

    if (g_mtp_round_[d_idx][T_sync] == nullptr || g_mtp_round_key_[d_idx][T_sync] != key) {
        if (g_mtp_round_[d_idx][T_sync]) { cudaGraphExecDestroy(g_mtp_round_[d_idx][T_sync]); g_mtp_round_[d_idx][T_sync] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));

        // 1. Sync MTP on T_sync accepted tokens -> d0
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(d_final_hidden_, T_sync, 0, 0, d_mtp_pos_, nullptr, mtp_w_.has_3tap, d_eagle3_taps_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, draft_cs, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 1, V);

        // 2. Draft d1 .. d_{mtp_depth-1}
        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_argmax_on_stream(d_mtp_h_out_, draft_cs, allow_shortlist);
            unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + s + 1, V);
        }

        // 3. Full 40-block M_ver Verify on d_verify_toks_[0..M_ver-1]
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (cs_active) {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            for (int i = 0; i < M_ver; ++i) {
                const __nv_bfloat16* h_i = d_final_hidden_ + static_cast<size_t>(i) * D;
                compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(h_i, d_h_seg_norms_ + i * 16);
                lm_head_cauchy_schwarz_bf16_kernel<<<(V + 3) / 4, 128, 0, stream_>>>(
                    w_lm_head_.w_bf16, d_lm_head_seg_norms_, h_i, d_h_seg_norms_ + i * 16,
                    d_cs_best_ + i, nullptr, V, 4096);
            }
        } else if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);

        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_round_[d_idx][T_sync], graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_mtp_round_key_[d_idx][T_sync] = key;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, h_emitted, static_cast<size_t>(T_sync) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_round_[d_idx][T_sync], stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + M_ver;
    seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_round_from_d0_sample(
    int32_t next_tok, int32_t d0, const __nv_bfloat16* d_h_d0_row,
    int kv_pos, int mtp_pos, int mtp_depth, bool allow_shortlist,
    uint64_t seed, float temperature, float min_p,
    int32_t* out_verify_toks,
    int32_t* out_draft_ids, float* out_draft_probs,
    int32_t* out_cand_ids, float* out_cand_vals) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (mtp_depth < 3 || mtp_depth > 6) mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3;
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }
    ensure_slot_pages(0, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + mtp_depth - 1));
    ensure_scratch(M_ver);
    ensure_hidden_capacity(M_ver);
    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;

    DraftSampleParamsGpu dsp{};
    dsp.seed = seed;
    dsp.step_counter = 0u;
    dsp.inv_temp = 1.0f / std::max(temperature, 1e-5f);
    dsp.min_p = min_p;
    dsp.top_p = 1.0f;
    dsp.top_k = 0;

    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int r0_key = (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    if (!opts_.enable_cuda_graph) {
        int32_t seed2[2] = {next_tok, d0};
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in_, d_h_d0_row, static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, seed2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        for (int s = 1; s < mtp_depth; ++s) {
            if (s > 1) {
                inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
                copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
            }
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_sample_on_stream(d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, 512);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_ids + 512, d_draft_saved_ids_ + 512, static_cast<size_t>(mtp_depth - 1) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_probs + 512, d_draft_saved_probs_ + 512, static_cast<size_t>(mtp_depth - 1) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        seq_len_ = kv_pos + M_ver;
        return;
    }

    if (g_mtp_round0_sample_[d_idx] == nullptr || g_mtp_round0_sample_key_[d_idx] != r0_key) {
        if (g_mtp_round0_sample_[d_idx]) { cudaGraphExecDestroy(g_mtp_round0_sample_[d_idx]); g_mtp_round0_sample_[d_idx] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));

        for (int s = 1; s < mtp_depth; ++s) {
            if (s > 1) {
                inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
                copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
            }
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_sample_on_stream(d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }

        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, 512);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }

        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_round0_sample_[d_idx], graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_mtp_round0_sample_key_[d_idx] = r0_key;
    }

    int32_t seed2[2] = {next_tok, d0};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h_in_, d_h_d0_row, static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, seed2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_round0_sample_[d_idx], stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_ids + 512, d_draft_saved_ids_ + 512, static_cast<size_t>(mtp_depth - 1) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_probs + 512, d_draft_saved_probs_ + 512, static_cast<size_t>(mtp_depth - 1) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + M_ver;
    seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_round_fused_sample(
    const int32_t* h_emitted, int T_sync, int32_t next_tok,
    int kv_pos, int mtp_pos, int mtp_depth, bool allow_shortlist,
    uint64_t seed, float temperature, float min_p,
    int32_t* out_verify_toks,
    int32_t* out_draft_ids, float* out_draft_probs,
    int32_t* out_cand_ids, float* out_cand_vals,
    float top_p, int32_t top_k) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (mtp_depth < 3 || mtp_depth > 6) mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_round_fused_sample requires T_sync in 1..32");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }
    ensure_slot_pages(0, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + mtp_depth - 1));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));
    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    DraftSampleParamsGpu dsp{};
    dsp.seed = seed;
    dsp.step_counter = 0u;
    dsp.inv_temp = 1.0f / std::max(temperature, 1e-5f);
    dsp.min_p = min_p;
    dsp.top_p = top_p;
    dsp.top_k = top_k;

    if (!opts_.enable_cuda_graph) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, h_emitted, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(d_final_hidden_, T_sync, 0, 0, d_mtp_pos_, nullptr, mtp_w_.has_3tap, d_eagle3_taps_);
        emit_draft_head_sample_on_stream(d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, 0, allow_shortlist,
            d_verify_toks_ + 1, d_draft_saved_ids_ + 0, d_draft_saved_probs_ + 0);
        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_sample_on_stream(d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, 512);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_ids, d_draft_saved_ids_, static_cast<size_t>(mtp_depth) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_probs, d_draft_saved_probs_, static_cast<size_t>(mtp_depth) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        seq_len_ = kv_pos + M_ver;
        return;
    }

    if (g_mtp_round_sample_[d_idx][T_sync] == nullptr || g_mtp_round_sample_key_[d_idx][T_sync] != key) {
        if (g_mtp_round_sample_[d_idx][T_sync]) { cudaGraphExecDestroy(g_mtp_round_sample_[d_idx][T_sync]); g_mtp_round_sample_[d_idx][T_sync] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));

        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(d_final_hidden_, T_sync, 0, 0, d_mtp_pos_, nullptr, mtp_w_.has_3tap, d_eagle3_taps_);
        emit_draft_head_sample_on_stream(d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, 0, allow_shortlist,
            d_verify_toks_ + 1, d_draft_saved_ids_ + 0, d_draft_saved_probs_ + 0);

        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, 0, d_mtp_pos_);
            emit_draft_head_sample_on_stream(d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }

        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, 0, d_kv_pos_, true, nullptr);
        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, 512);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }

        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_round_sample_[d_idx][T_sync], graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        g_mtp_round_sample_key_[d_idx][T_sync] = key;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, h_emitted, static_cast<size_t>(T_sync) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_round_sample_[d_idx][T_sync], stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_ids, d_draft_saved_ids_, static_cast<size_t>(mtp_depth) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_probs, d_draft_saved_probs_, static_cast<size_t>(mtp_depth) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[0] = kv_pos + M_ver;
    seq_len_ = slot_seq_len_[0];
}

// ============================================================================
// V3 2-Stage Coarse-to-Fine Trunk LM Head (0.0000 KL Lossless!)
//   119 MB W2-g64 123K coarse head (~0.55 ms for M<=4) + exact Top-512 rescore (~0.06 ms)!
// ============================================================================
bool NemoChonkEngine::can_use_fast_trunk_lm_head(int M, bool allow_shortlist) const {
    if (!opts_.fast_lm_head || (!allow_shortlist && !draft_has_full_vocab()) || M < 1 || M > kMaxBatchSlots) return false;
    const bool rescore_ok = (w_lm_head_.dtype == WeightDType::BF16 ||
                             w_lm_head_.dtype == WeightDType::FP8 ||
                             w_lm_head_.dtype == WeightDType::MXFP4 ||
                             w_lm_head_.dtype == WeightDType::INT4);
    if (!rescore_ok) return false;
    if (d_draft_w2_w_ != nullptr) {
        // V6: Single-pass tiered W2 head (141K Latin+ASCII = 0.62 ms, full 262K Unicode = 0.95 ms) for ALL M=1..16!
        return true;
    }
    if (d_draft_row_to_vocab_ != nullptr &&
        (d_draft_mxfp4_w_ != nullptr || d_draft_int4_w_ != nullptr)) return true;
    return false;
}

void NemoChonkEngine::emit_fast_trunk_lm_head_on_stream(
    const __nv_bfloat16* d_h_rows, int M, bool allow_shortlist,
    const int32_t* d_bias_tok, const float* d_bias_val, int B, int V_per) {

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const int Vd = trunk_w2_scan_rows(allow_shortlist);
    const bool use_draft = (allow_shortlist || draft_has_full_vocab());
    const bool has_bias_ptrs = (d_bias_tok != nullptr && d_bias_val != nullptr && B > 0);
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M) * sizeof(uint64_t), stream_));

    auto rescore_chunk = [&](const __nv_bfloat16* h_sub, int off, int chunk, int stride_v) {
        // Greedy argmax: K_rescore=64 exact Top-64 from Mod-256 Top-2 (0.0000 greedy Top-1 loss, 8x less FP8 DRAM!)
        // V9 Wave A3: unconditionally folds d_bias_tok/d_bias_val into K=64 rescore -> ZERO graph invalidation!
        constexpr int K_rescore = 64;
        int32_t* cands_sub = d_draft_cands_ + static_cast<size_t>(off) * K_rescore;
        draft_extract_mod256_batch_pass1_kernel<<<dim3(32, chunk), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, Vd, stride_v);
        draft_extract_mod256_batch_pass2_kernel<K_rescore><<<dim3(1, chunk), 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            cands_sub, d_draft_row_to_vocab_);
        const int vper = std::max(1, V_per);
        const int32_t* bt_sub = has_bias_ptrs ? (d_bias_tok + (off / vper)) : nullptr;
        const float*   bv_sub = has_bias_ptrs ? (d_bias_val + (off / vper)) : nullptr;
        if (has_bias_ptrs) {
            launch_ensure_bias_tok_in_cands_k64(cands_sub, bt_sub, chunk, V, K_rescore, vper, stream_);
        }
        const int rescore_blocks = (K_rescore + 3) / 4;
        if (w_lm_head_.dtype == WeightDType::FP8) {
            if (has_bias_ptrs) {
                launch_rescore_candidates_fp8_batch_v9(
                    w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, h_sub, cands_sub,
                    d_cs_best_ + off, bt_sub, bv_sub, chunk, V, K_rescore, vper, nullptr, stream_);
            } else {
                rescore_candidates_fp8_batch_kernel<<<dim3(rescore_blocks, chunk), 128, 0, stream_>>>(
                    w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, h_sub, cands_sub,
                    d_cs_best_ + off, chunk, V, K_rescore);
            }
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_batch_kernel<<<dim3(rescore_blocks, chunk), 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, h_sub, cands_sub,
                d_cs_best_ + off, chunk, V, K_rescore);
        } else {
            for (int c = 0; c < chunk; ++c) {
                const __nv_bfloat16* h_row = h_sub + static_cast<size_t>(c) * D;
                int32_t* cands_c = cands_sub + static_cast<size_t>(c) * K_rescore;
                if (w_lm_head_.dtype == WeightDType::MXFP4) {
                    rescore_candidates_mxfp4_kernel<<<rescore_blocks, 128, 0, stream_>>>(
                        w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, h_row, cands_c, d_cs_best_ + off + c, V, K_rescore);
                } else {
                    rescore_candidates_bf16_kernel<<<rescore_blocks, 128, 0, stream_>>>(
                        w_lm_head_.w_bf16, h_row, cands_c, d_cs_best_ + off + c, V, K_rescore);
                }
            }
        }
    };

    if (use_draft && d_draft_w2_w_ != nullptr) {
        const int grid = (Vd + 7) / 8;
        const int grid_hmma = (Vd + 63) / 64;
        for (int off = 0; off < M; off += 16) {
            const int chunk = std::min(16, M - off);
            const __nv_bfloat16* h_sub = d_h_rows + static_cast<size_t>(off) * D;
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(D / 64, chunk), 32, 0, stream_>>>(
                h_sub, d_fp8_x_h_, d_draft_gsum_, chunk, D);
            if (chunk == 1) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<1><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd, Vd, D);
            } else if (chunk <= 8) {
                gemm_w2_g64_lm_head_hmma_kernel<8><<<grid_hmma, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, chunk, Vd, Vd, D);
            } else {
                gemm_w2_g64_lm_head_hmma_kernel<16><<<grid_hmma, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, chunk, Vd, Vd, D);
            }
            rescore_chunk(h_sub, off, chunk, Vd);
        }
        return;
    }

    if (use_draft && d_draft_mxfp4_w_ != nullptr) {
        launch_gemv_mxfp4_h2<float>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_h_rows, d_fp8_x_h_, d_logits_, M, Vd, D, false, stream_);
        rescore_chunk(d_h_rows, 0, M, Vd);
        return;
    }

    if (use_draft && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_rows, d_fp8_x_h_, d_int4_gsum_, d_logits_, M, Vd, D, false, stream_);
        rescore_chunk(d_h_rows, 0, M, Vd);
        return;
    }

    run_linear_f32(w_lm_head_, d_h_rows, d_logits_, M);
    for (int i = 0; i < M; ++i) {
        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
    }
}

// V6/V9 Unblocked Fast Trunk LM Head for temp > 0 & Think-Guard Logit Bias!
// Supports adaptive k_rescore in {128, 256, 512} (128 for T<0.8, 256 for T>=0.8, 512 when bias/host top512 needed).
void NemoChonkEngine::emit_fast_trunk_lm_head_top512_on_stream(
    const __nv_bfloat16* d_h_rows, int M, bool allow_shortlist,
    const int32_t* d_bias_tok, const float* d_bias_val, int B, int V_per,
    int k_rescore) {

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const int Vd = trunk_w2_scan_rows(allow_shortlist);
    const bool use_draft = (allow_shortlist || draft_has_full_vocab());
    if (d_bias_tok != nullptr && d_bias_val != nullptr && B > 0) k_rescore = 512;
    const int kr = (k_rescore <= 128) ? 128 : ((k_rescore <= 256) ? 256 : 512);
    const int rblocks = (kr + 3) / 4;

    auto rescore_top512_and_bias = [&](int stride_v) {
        draft_extract_mod256_batch_pass1_kernel<<<dim3(32, M), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, Vd, stride_v);
        if (kr == 128) {
            draft_extract_mod256_batch_pass2_kernel<128><<<dim3(1, M), 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                d_draft_cands_, d_draft_row_to_vocab_);
        } else if (kr == 256) {
            draft_extract_mod256_batch_pass2_kernel<256><<<dim3(1, M), 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                d_draft_cands_, d_draft_row_to_vocab_);
        } else {
            draft_extract_mod256_batch_pass2_kernel<512><<<dim3(1, M), 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                d_draft_cands_, d_draft_row_to_vocab_);
        }
        if (d_bias_tok != nullptr && d_bias_val != nullptr && B > 0) {
            ensure_bias_tok_in_cands_kernel<<<M, 256, 0, stream_>>>(
                d_draft_cands_, d_bias_tok, d_bias_val, B, V_per, V);
        }
        if (w_lm_head_.dtype == WeightDType::FP8) {
            rescore_candidates_fp8_batch_kernel<<<dim3(rblocks, M), 128, 0, stream_>>>(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_h_rows, d_draft_cands_,
                nullptr, M, V, kr, d_sample_vals_);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_batch_kernel<<<dim3(rblocks, M), 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, d_h_rows, d_draft_cands_,
                nullptr, M, V, kr, d_sample_vals_);
        } else {
            for (int i = 0; i < M; ++i) {
                const __nv_bfloat16* h_row = d_h_rows + static_cast<size_t>(i) * D;
                const int32_t* cands_i = d_draft_cands_ + static_cast<size_t>(i) * kr;
                float* vals_i = d_sample_vals_ + static_cast<size_t>(i) * kr;
                if (w_lm_head_.dtype == WeightDType::MXFP4) {
                    rescore_candidates_mxfp4_kernel<<<rblocks, 128, 0, stream_>>>(
                        w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, h_row, cands_i, nullptr, V, kr, vals_i);
                } else {
                    rescore_candidates_bf16_kernel<<<rblocks, 128, 0, stream_>>>(
                        w_lm_head_.w_bf16, h_row, cands_i, nullptr, V, kr, vals_i);
                }
            }
        }
        if (kr == 512) {
            apply_bias_and_argmax_top512_kernel<<<M, 256, 0, stream_>>>(
                d_draft_cands_, d_sample_vals_, d_bias_tok, d_bias_val, d_cs_best_, B, V_per, V);
        }
    };

    if (use_draft && d_draft_w2_w_ != nullptr) {
        const int grid = (Vd + 7) / 8;
        const int grid_hmma = (Vd + 63) / 64;
        for (int off = 0; off < M; off += 16) {
            const int chunk = std::min(16, M - off);
            const __nv_bfloat16* h_sub = d_h_rows + static_cast<size_t>(off) * D;
            float* logits_sub = d_logits_ + static_cast<size_t>(off) * Vd;
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(D / 64, chunk), 32, 0, stream_>>>(
                h_sub, d_fp8_x_h_, d_draft_gsum_, chunk, D);
            if (chunk == 1) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<1><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, logits_sub, Vd, Vd, D);
            } else if (chunk <= 8) {
                gemm_w2_g64_lm_head_hmma_kernel<8><<<grid_hmma, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, logits_sub, chunk, Vd, Vd, D);
            } else {
                gemm_w2_g64_lm_head_hmma_kernel<16><<<grid_hmma, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, logits_sub, chunk, Vd, Vd, D);
            }
        }
        rescore_top512_and_bias(Vd);
        return;
    }

    if (use_draft && d_draft_mxfp4_w_ != nullptr) {
        launch_gemv_mxfp4_h2<float>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_h_rows, d_fp8_x_h_, d_logits_, M, Vd, D, false, stream_);
        rescore_top512_and_bias(Vd);
        return;
    }

    if (use_draft && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_rows, d_fp8_x_h_, d_int4_gsum_, d_logits_, M, Vd, D, false, stream_);
        rescore_top512_and_bias(Vd);
        return;
    }

    run_linear_f32(w_lm_head_, d_h_rows, d_logits_, M);
    if (d_bias_tok != nullptr && d_bias_val != nullptr && B > 0) {
        apply_logit_bias_batch_kernel<<<1, 32, 0, stream_>>>(d_logits_, d_bias_tok, d_bias_val, B, V_per, V);
    }
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M) * sizeof(uint64_t), stream_));
    for (int i = 0; i < M; ++i) {
        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
    }
    sample_extract_mod256_pass1_kernel<<<dim3(32, M), 256, 0, stream_>>>(
        d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
    sample_extract_mod256_pass2_kernel<<<M, 256, 0, stream_>>>(
        d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
}

void NemoChonkEngine::emit_draft_head_conf_on_stream(
    const __nv_bfloat16* d_h_row, bool allow_shortlist, int32_t* dst_tok, void* dst_conf) {

    const int V = cfg_.vocab_size;
    const int Vd = trunk_w2_scan_rows(allow_shortlist);
    auto* conf_out = static_cast<DraftConfOut*>(dst_conf);
    const bool rescore_ok = (w_lm_head_.dtype == WeightDType::BF16 ||
                             w_lm_head_.dtype == WeightDType::FP8 ||
                             w_lm_head_.dtype == WeightDType::MXFP4 ||
                             w_lm_head_.dtype == WeightDType::INT4);
    const bool draft_usable = rescore_ok && (opts_.draft_head != DraftHeadMode::None) &&
                              (allow_shortlist || draft_has_full_vocab());

    auto rescore_and_conf = [&](int v_scan) {
        draft_extract_mod256_pass1_kernel<<<32, 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan);
        draft_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            d_draft_cands_, d_draft_row_to_vocab_);
        if (w_lm_head_.dtype == WeightDType::FP8) {
            rescore_candidates_fp8_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::MXFP4) {
            rescore_candidates_mxfp4_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        } else {
            rescore_candidates_bf16_kernel<<<128, 128, 0, stream_>>>(
                w_lm_head_.w_bf16, d_h_row, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
        }
        draft_top1_conf_kernel<<<1, 256, 0, stream_>>>(d_draft_cands_, d_draft_rescore_vals_, dst_tok, conf_out);
    };

    if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
        const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
        bf16_to_half_div16_and_gsum64_kernel<<<cfg_.dim / 64, 32, 0, stream_>>>(
            d_h_row, d_fp8_x_h_, d_draft_gsum_, cfg_.dim);
        gemv_w2_g64_draft_lm_head_h2_kernel<<<(Vd_mtp + 7) / 8, 128, 0, stream_>>>(
            d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, cfg_.dim);
        rescore_and_conf(Vd_mtp);
        return;
    }
    if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_row, d_fp8_x_h_, d_int4_gsum_, d_logits_, 1, Vd, cfg_.dim, false, stream_);
        rescore_and_conf(Vd);
        return;
    }
    if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
        bf16_to_half_div16_kernel<<<(cfg_.dim + 255) / 256, 256, 0, stream_>>>(d_h_row, d_fp8_x_h_, cfg_.dim);
        gemv_mxfp4_draft_lm_head_h2_kernel<<<(Vd + 3) / 4, 128, 0, stream_>>>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_fp8_x_h_, d_logits_, Vd, cfg_.dim);
        rescore_and_conf(Vd);
        return;
    }

    run_linear_f32(w_lm_head_, d_h_row, d_logits_, 1);
    sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
        d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
    sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
        d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
    draft_top1_conf_kernel<<<1, 256, 0, stream_>>>(d_draft_cands_, d_sample_vals_, dst_tok, conf_out);
}

// ============================================================================
// V2/V3 Continuous-Batched (B = 1..8) 1-Graph Fused MTP & M=1 Decode Engine!
//   - Weight-stationary W2-g64 / INT4-g32 / MXFP4 batched draft head (chunked by 4 for B=5..8!)
//   - Zero-Spill M=6..16 Tensor Core GEMMs + Persistent 1D Dedup M=16 MoE + Paged FP8 DSA!
//   - Per-slot Think-Guard logit bias + mixed greedy & Top-512 stochastic slots in ONE CUDA Graph!
// ============================================================================
void NemoChonkEngine::emit_draft_head_batch_on_stream(
    const __nv_bfloat16* d_h_rows, int B, bool allow_shortlist) {

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(B) * sizeof(uint64_t), stream_));

    // Tiered multilingual W2 head: Band 0 (141K ASCII+Latin+Punct) when allow_shortlist=true,
    // full 262K W2 (0.95 ms vs 2.20 ms INT4) when CJK/Cyrillic/Arabic/Emoji appears!
    const bool draft_usable = (opts_.draft_head != DraftHeadMode::None) &&
                              (allow_shortlist || draft_has_full_vocab());
    const int Vd = trunk_w2_scan_rows(allow_shortlist);

    auto rescore_chunk = [&](const __nv_bfloat16* h_sub, int off, int chunk, int v_scan, int stride_v) {
        constexpr int K_rescore = 128;
        int32_t* cands_sub = d_draft_cands_ + static_cast<size_t>(off) * K_rescore;
        draft_extract_mod256_batch_pass1_kernel<<<dim3(32, chunk), 256, 0, stream_>>>(
            d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan, stride_v);
        draft_extract_mod256_batch_pass2_kernel<K_rescore><<<dim3(1, chunk), 256, 0, stream_>>>(
            d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
            cands_sub, d_draft_row_to_vocab_);
        const int rescore_blocks = (K_rescore + 3) / 4;
        if (w_lm_head_.dtype == WeightDType::FP8) {
            rescore_candidates_fp8_batch_kernel<<<dim3(rescore_blocks, chunk), 128, 0, stream_>>>(
                w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, h_sub, cands_sub,
                d_cs_best_ + off, chunk, V, K_rescore);
        } else if (w_lm_head_.dtype == WeightDType::INT4) {
            rescore_candidates_int4_g32_batch_kernel<<<dim3(rescore_blocks, chunk), 128, 0, stream_>>>(
                w_lm_head_.w_int4, w_lm_head_.sm_int4, h_sub, cands_sub,
                d_cs_best_ + off, chunk, V, K_rescore);
        } else {
            for (int c = 0; c < chunk; ++c) {
                const float* l_row = d_logits_ + static_cast<size_t>(c) * stride_v;
                const __nv_bfloat16* h_row = h_sub + static_cast<size_t>(c) * D;
                int32_t* cands_c = cands_sub + static_cast<size_t>(c) * K_rescore;
                if (w_lm_head_.dtype == WeightDType::MXFP4) {
                    rescore_candidates_mxfp4_kernel<<<rescore_blocks, 128, 0, stream_>>>(
                        w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, h_row, cands_c, d_cs_best_ + off + c, V, K_rescore);
                } else if (w_lm_head_.dtype == WeightDType::BF16) {
                    rescore_candidates_bf16_kernel<<<rescore_blocks, 128, 0, stream_>>>(
                        w_lm_head_.w_bf16, h_row, cands_c, d_cs_best_ + off + c, V, K_rescore);
                } else {
                    argmax_f32_kernel<<<256, 256, 0, stream_>>>(l_row, v_scan, d_cs_best_ + off + c);
                }
            }
        }
    };

    if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
        // V6/V8 Single-Pass Tiered Multilingual W2 Draft Head (chunked <=16 for B up to 32!)
        const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
        const int grid = (Vd_mtp + 7) / 8;
        for (int off = 0; off < B; off += 16) {
            const int chunk = std::min(16, B - off);
            const __nv_bfloat16* h_sub = d_h_rows + static_cast<size_t>(off) * D;
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(D / 64, chunk), 32, 0, stream_>>>(
                h_sub, d_fp8_x_h_, d_draft_gsum_, chunk, D);
            if (chunk == 1) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<1><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, Vd_mtp, D);
            } else if (chunk == 2) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<2><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, Vd_mtp, D);
            } else if (chunk == 3) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<3><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, Vd_mtp, D);
            } else if (chunk == 4) {
                gemv_w2_g64_draft_lm_head_h2_batch_kernel<4><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, Vd_mtp, D);
            } else if (chunk <= 8) {
                gemv_w2_g64_draft_lm_head_h2_dyn_kernel<8><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, chunk, Vd_mtp, Vd_mtp, D);
            } else {
                gemv_w2_g64_draft_lm_head_h2_dyn_kernel<16><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, chunk, Vd_mtp, Vd_mtp, D);
            }
            rescore_chunk(h_sub, off, chunk, Vd_mtp, Vd_mtp);
        }
        return;
    }

    if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
        launch_gemv_int4_g32_h2<float>(
            d_draft_int4_w_, d_draft_int4_sm_, d_h_rows, d_fp8_x_h_, d_int4_gsum_, d_logits_, B, Vd, D, false, stream_);
        rescore_chunk(d_h_rows, 0, B, Vd, Vd);
        return;
    }

    if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
        launch_gemv_mxfp4_h2<float>(
            d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_h_rows, d_fp8_x_h_, d_logits_, B, Vd, D, false, stream_);
        rescore_chunk(d_h_rows, 0, B, Vd, Vd);
        return;
    }

    run_linear_f32(w_lm_head_, d_h_rows, d_logits_, B);
    for (int b = 0; b < B; ++b) {
        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(b) * V, V, d_cs_best_ + b);
    }
}

void NemoChonkEngine::step_mtp_batch(
    int B, const int* slots, const BatchStepIn* in, BatchStepOut* out) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (B < 1 || B > kMaxMtpBatchSlots) throw std::runtime_error("step_mtp_batch requires B in 1..32");

    // V8: B=1..4 supports up to k_draft=3 (M_ver<=16); B=5..32 uses k_draft=1 (B=8 -> M_ver=16, B=9..32 -> M_ver<=64 on persistent sparse W2!)
    const int k_draft = (B >= 5) ? 1 : ((B >= 3 && opts_.batch_mtp_depth >= 1 && opts_.batch_mtp_depth <= 3)
                            ? opts_.batch_mtp_depth : 3);
    const int V_per = k_draft + 1;
    const int sync_stride = (B >= 5) ? 2 : ((B >= 3 && k_draft < 3) ? (k_draft + 1) : 4);
    const int M_ver = B * V_per;
    const int M_sync = B * sync_stride;
    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;

    bool allow_shortlist = true;
    bool need_sample = false;
    int32_t h_slots[kMaxMtpBatchSlots] = {}, h_kv_pos[kMaxMtpBatchSlots] = {};
    int32_t h_mtp_pos[kMaxMtpBatchSlots] = {}, h_sync_len[kMaxMtpBatchSlots] = {};
    int32_t h_sync_toks[kMaxBatchSlots] = {}, h_verify_toks[kMaxMtpBatchSlots * 4] = {};
    int32_t h_bias_tok[kMaxMtpBatchSlots];
    float   h_bias_val[kMaxMtpBatchSlots];
    for (int i = 0; i < kMaxMtpBatchSlots; ++i) { h_bias_tok[i] = -1; h_bias_val[i] = 0.0f; }

    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        if (s < 0 || s >= kMaxBatchSlots) throw std::runtime_error("Invalid sequence slot in step_mtp_batch");
        const int slen = std::max(0, std::min(sync_stride, in[b].n_sync));
        const int kv_end = in[b].kv_pos + V_per;
        const int mtp_end = in[b].mtp_pos + slen + k_draft;
        if (kv_end > opts_.max_seq_len || mtp_end > opts_.max_seq_len) {
            throw std::runtime_error("Sequence length exceeds max_seq_len");
        }
        ensure_slot_pages(s, std::min(in[b].kv_pos, in[b].mtp_pos), std::max(kv_end, mtp_end));

        h_slots[b] = s;
        h_kv_pos[b] = in[b].kv_pos;
        h_mtp_pos[b] = in[b].mtp_pos;
        h_sync_len[b] = slen;
        for (int k = 0; k < slen; ++k) h_sync_toks[b * sync_stride + k] = in[b].sync_toks[k];
        h_verify_toks[b * 4 + 0] = in[b].next_tok;
        h_verify_toks[b * 4 + 1] = in[b].d0;
        h_bias_tok[b] = in[b].bias_token_id;
        h_bias_val[b] = in[b].bias_value;
        if (!in[b].allow_shortlist) allow_shortlist = false;
        if (in[b].temperature > 0.0f || out[b].out_cand_ids != nullptr) need_sample = true;
    }

    ensure_scratch(std::max(M_sync, M_ver));
    ensure_hidden_capacity(std::max(M_sync, M_ver));
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    // V9 Wave A3: any_bias removed from CUDA Graph key! Greedy K=64 unconditionally folds d_batch_bias_tok/val!
    const bool fp8_bias_fold = (w_lm_head_.dtype == WeightDType::FP8);
    const int key = (allow_shortlist ? 1 : 0) | (k_draft << 1) | (fast_lm ? 16 : 0) | ((sync_stride & 7) << 5) | (need_sample ? 256 : 0);

    auto emit_batch_body = [&](bool extract_top512) {
        // 1. Padded Batched MTP Sync (sync_stride tokens/seq masked by d_batch_sync_len_) -> d0 for slots with n_sync > 0
        batch_gather_slot_hidden_kernel<<<M_sync, 256, 0, stream_>>>(
            d_slot_verify_hidden_, d_batch_slots_, d_batch_sync_h_in_, D, sync_stride, kMaxVerifySlots);
        if (mtp_w_.has_3tap) {
            batch_gather_slot_hidden_kernel<<<M_sync, 256, 0, stream_>>>(
                d_slot_verify_taps_, d_batch_slots_, d_batch_sync_taps_in_, 3 * D, sync_stride, kMaxVerifySlots);
        }
        copy_i32_n_kernel<<<1, 64, 0, stream_>>>(d_batch_sync_toks_, d_token_ids_, M_sync);
        run_mtp_body_batch_on_stream(d_batch_sync_h_in_, B, sync_stride, d_batch_sync_len_,
                                     mtp_w_.has_3tap, d_batch_sync_taps_in_);
        batch_mtp_pick_sync_h_kernel<<<B, 256, 0, stream_>>>(
            d_mtp_h_out_, d_slot_verify_hidden_, d_batch_slots_, d_batch_sync_len_, d_mtp_h_in_, D, sync_stride, kMaxVerifySlots);
        emit_draft_head_batch_on_stream(d_mtp_h_in_, B, allow_shortlist);
        batch_mtp_commit_draft_kernel<<<1, 64, 0, stream_>>>(
            d_cs_best_, nullptr, d_batch_sync_len_, d_batch_verify_toks_, B, 1, V, true);
        batch_inc_pos_kernel<<<1, 64, 0, stream_>>>(d_batch_mtp_pos_, d_batch_sync_len_, B, true);

        // 2. Draft d1 .. d_{k_draft-1} across all B sequences simultaneously (M = B per draft step!)
        for (int s = 1; s < k_draft; ++s) {
            if (s > 1) {
                batch_inc_pos_kernel<<<1, 64, 0, stream_>>>(d_batch_mtp_pos_, d_batch_sync_len_, B, false);
                copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, B * D);
            }
            batch_gather_draft_tok_kernel<<<1, 64, 0, stream_>>>(d_batch_verify_toks_, d_token_ids_, B, s);
            run_mtp_body_batch_on_stream(d_mtp_h_in_, B, 1, nullptr);
            emit_draft_head_batch_on_stream(d_mtp_h_out_, B, allow_shortlist);
            batch_mtp_commit_draft_kernel<<<1, 64, 0, stream_>>>(
                d_cs_best_, nullptr, d_batch_sync_len_, d_batch_verify_toks_, B, s + 1, V, false);
        }

        // 3. Full 40-block Batched Trunk Verify (M = B * V_per -> Zero-Spill TC GEMMs + Sparse/OMMA MoE!)
        batch_pack_verify_toks_kernel<<<1, 64, 0, stream_>>>(d_batch_verify_toks_, d_token_ids_, B, V_per);
        run_trunk_body_batch_on_stream(B, V_per, true);
        batch_scatter_slot_hidden_kernel<<<M_ver, 256, 0, stream_>>>(
            d_final_hidden_, d_batch_slots_, d_slot_verify_hidden_, D, V_per, kMaxVerifySlots);
        if (mtp_w_.has_3tap) {
            batch_scatter_slot_hidden_kernel<<<M_ver, 256, 0, stream_>>>(
                d_eagle3_taps_, d_batch_slots_, d_slot_verify_taps_, 3 * D, V_per, kMaxVerifySlots);
        }

        // 4. Batched LM Head (V9: unconditional bias folding into K=64 greedy -> 0 graph recapture!)
        if (fast_lm && !extract_top512 && fp8_bias_fold) {
            emit_fast_trunk_lm_head_on_stream(
                d_final_hidden_, M_ver, allow_shortlist, d_batch_bias_tok_, d_batch_bias_val_, B, V_per);
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, M_ver);
        } else if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(
                d_final_hidden_, M_ver, allow_shortlist, d_batch_bias_tok_, d_batch_bias_val_, B, V_per, 512);
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, M_ver);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            apply_logit_bias_batch_kernel<<<1, 64, 0, stream_>>>(
                d_logits_, d_batch_bias_tok_, d_batch_bias_val_, B, V_per, V);
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, M_ver);
            if (extract_top512) {
                sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                    d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
                sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                    d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
            }
        }
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_pos_, h_kv_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_mtp_pos_, h_mtp_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_sync_len_, h_sync_len, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_sync_toks_, h_sync_toks, M_sync * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_verify_toks_, h_verify_toks, static_cast<size_t>(B) * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_bias_tok_, h_bias_tok, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_bias_val_, h_bias_val, B * sizeof(float), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_batch_body(need_sample);
    } else if (!need_sample) {
        if (g_batch_mtp3_[B] == nullptr || g_batch_mtp3_key_[B] != key) {
            if (g_batch_mtp3_[B]) { cudaGraphExecDestroy(g_batch_mtp3_[B]); g_batch_mtp3_[B] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_batch_body(false);
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_batch_mtp3_[B], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_batch_mtp3_key_[B] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_batch_mtp3_[B], stream_));
    } else {
        if (g_batch_mtp3_sample_[B] == nullptr || g_batch_mtp3_sample_key_[B] != key) {
            if (g_batch_mtp3_sample_[B]) { cudaGraphExecDestroy(g_batch_mtp3_sample_[B]); g_batch_mtp3_sample_[B] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_batch_body(true);
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_batch_mtp3_sample_[B], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_batch_mtp3_sample_key_[B] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_batch_mtp3_sample_[B], stream_));
    }

    int32_t h_out_verify[kMaxMtpBatchSlots * 4] = {}, h_out_target[kMaxBatchSlots] = {};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(h_out_verify, d_batch_verify_toks_, static_cast<size_t>(B) * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(h_out_target, d_batch_target_toks_, M_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (need_sample) {
        for (int b = 0; b < B; ++b) {
            if (out[b].out_cand_ids != nullptr && out[b].out_cand_vals != nullptr) {
                CHONK_CUDA_CHECK(cudaMemcpyAsync(
                    out[b].out_cand_ids, d_draft_cands_ + static_cast<size_t>(b) * V_per * 512,
                    static_cast<size_t>(V_per) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(
                    out[b].out_cand_vals, d_sample_vals_ + static_cast<size_t>(b) * V_per * 512,
                    static_cast<size_t>(V_per) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
        }
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < V_per; ++k) {
            out[b].verify_toks[k] = h_out_verify[b * 4 + k];
            out[b].target_toks[k] = h_out_target[b * V_per + k];
        }
        slot_seq_len_[slots[b]] = in[b].kv_pos + V_per;
        slot_mtp_pos_[slots[b]] = in[b].mtp_pos + h_sync_len[b] + (k_draft - 1);
        if (slots[b] == 0) seq_len_ = slot_seq_len_[0];
    }
}

void NemoChonkEngine::step_m1_batch(
    int B, const int* slots, const int32_t* token_ids, const int* kv_pos,
    const int32_t* bias_tok, const float* bias_val,
    int32_t* out_argmax,
    int32_t* out_cand_ids_opt,
    float* out_cand_vals_opt,
    bool allow_shortlist) {

    if (B < 1 || B > kMaxBatchSlots) throw std::runtime_error("step_m1_batch requires B in 1..64");
    const int V = cfg_.vocab_size;
    const bool need_sample = (out_cand_ids_opt != nullptr && out_cand_vals_opt != nullptr);

    int32_t h_slots[kMaxBatchSlots] = {}, h_kv_pos[kMaxBatchSlots] = {}, h_bias_tok[kMaxBatchSlots];
    float h_bias_val[kMaxBatchSlots];
    for (int i = 0; i < kMaxBatchSlots; ++i) { h_bias_tok[i] = -1; h_bias_val[i] = 0.0f; }
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        if (s < 0 || s >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_m1_batch");
        if (kv_pos[b] + 1 > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");
        ensure_slot_pages(s, kv_pos[b], kv_pos[b] + 1);
        h_slots[b] = s;
        h_kv_pos[b] = kv_pos[b];
        h_bias_tok[b] = bias_tok ? bias_tok[b] : -1;
        h_bias_val[b] = bias_val ? bias_val[b] : 0.0f;
    }

    ensure_scratch(B);
    ensure_hidden_capacity(B);
    const bool fast_lm = can_use_fast_trunk_lm_head(B, allow_shortlist);
    // V9 Wave A3: any_bias removed from g_batch_m1_ CUDA Graph key! Greedy K=64 folds bias unconditionally!
    const bool fp8_bias_fold = (w_lm_head_.dtype == WeightDType::FP8);
    const int key = (need_sample ? 1 : 0) | (fast_lm ? 2 : 0) | (allow_shortlist ? 4 : 0);

    auto emit_m1_body = [&]() {
        run_trunk_body_batch_on_stream(B, 1, false);
        batch_scatter_slot_hidden_m1_kernel<<<B, 256, 0, stream_>>>(
            d_final_hidden_, d_batch_slots_, d_slot_verify_hidden_, cfg_.dim, kMaxVerifySlots);
        if (mtp_w_.has_3tap) {
            batch_scatter_slot_hidden_m1_kernel<<<B, 256, 0, stream_>>>(
                d_eagle3_taps_, d_batch_slots_, d_slot_verify_taps_, 3 * cfg_.dim, kMaxVerifySlots);
        }
        if (fast_lm && !need_sample && fp8_bias_fold) {
            emit_fast_trunk_lm_head_on_stream(
                d_final_hidden_, B, allow_shortlist, d_batch_bias_tok_, d_batch_bias_val_, B, 1);
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, B);
        } else if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(
                d_final_hidden_, B, allow_shortlist, d_batch_bias_tok_, d_batch_bias_val_, B, 1, 512);
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, B);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, B);
            apply_logit_bias_batch_kernel<<<1, 64, 0, stream_>>>(
                d_logits_, d_batch_bias_tok_, d_batch_bias_val_, B, 1, V);
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(B) * sizeof(uint64_t), stream_));
            for (int b = 0; b < B; ++b) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(b) * V, V, d_cs_best_ + b);
            }
            unpack_best_mn_to_toks_kernel<<<1, 64, 0, stream_>>>(d_cs_best_, d_batch_target_toks_, V, B);
            if (need_sample) {
                sample_extract_mod256_pass1_kernel<<<dim3(32, B), 256, 0, stream_>>>(
                    d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
                sample_extract_mod256_pass2_kernel<<<B, 256, 0, stream_>>>(
                    d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
            }
        }
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_pos_, h_kv_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, token_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_bias_tok_, h_bias_tok, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_batch_bias_val_, h_bias_val, B * sizeof(float), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_m1_body();
    } else {
        if (g_batch_m1_[B] == nullptr || g_batch_m1_key_[B] != key) {
            if (g_batch_m1_[B]) { cudaGraphExecDestroy(g_batch_m1_[B]); g_batch_m1_[B] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_m1_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_batch_m1_[B], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_batch_m1_key_[B] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_batch_m1_[B], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_argmax, d_batch_target_toks_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (need_sample) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids_opt, d_draft_cands_, static_cast<size_t>(B) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals_opt, d_sample_vals_, static_cast<size_t>(B) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int b = 0; b < B; ++b) {
        slot_seq_len_[slots[b]] = kv_pos[b] + 1;
        if (slots[b] == 0) seq_len_ = slot_seq_len_[0];
    }
}

// ============================================================================
// V3/V5 C1 Captured Variable-M Verify (M_ver = 2..16) + DFlash2 / Dynamic MTP / SA-Spec!
// ============================================================================
void NemoChonkEngine::step_trunk_verify_c1(
    int slot,
    const int32_t* verify_toks,
    int M_ver,
    int kv_pos,
    bool allow_shortlist,
    int32_t* out_target,
    int32_t* out_cand_ids_opt,
    float* out_cand_vals_opt) {

    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_trunk_verify_c1");
    if (M_ver < 2 || M_ver > kMaxVerifySlots) throw std::runtime_error("step_trunk_verify_c1 requires M_ver in 2..32");
    if (kv_pos + M_ver > opts_.max_seq_len) throw std::runtime_error("Sequence length exceeds max_seq_len");

    ensure_slot_pages(slot, kv_pos, kv_pos + M_ver);
    ensure_scratch(M_ver);
    ensure_hidden_capacity(M_ver);
    // V9 Wave A3: Pre-warm lazy prefill buffers BEFORE CUDA Graph capture for K=16/24/31 SAM big jumps!
    if (M_ver > 16) {
        ensure_prefill_w_buf();
        ensure_prefill_s2_col_tmp();
    }

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool need_sample = (out_cand_ids_opt != nullptr && out_cand_vals_opt != nullptr);
    const bool cap_taps = (dflash_w_.loaded && slot < 4);
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0) | (cap_taps ? 4 : 0);

    auto emit_verify_body = [&]() {
        dflash_capture_taps_ = cap_taps;
        run_trunk_body_on_stream(M_ver, 0, slot, d_kv_pos_, true, nullptr);
        dflash_capture_taps_ = false;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        if (fast_lm && !need_sample) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
            unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
        } else if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0);
            unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
            unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
            if (need_sample) {
                sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                    d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
                sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                    d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                    d_draft_cands_, d_sample_vals_);
            }
        }
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, verify_toks, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    cudaGraphExec_t& g_ref = need_sample ? g_trunk_verify_c1_sample_[M_ver] : g_trunk_verify_c1_[M_ver];
    int& key_ref = need_sample ? g_trunk_verify_c1_sample_key_[M_ver] : g_trunk_verify_c1_key_[M_ver];

    if (!opts_.enable_cuda_graph) {
        emit_verify_body();
    } else {
        if (g_ref == nullptr || key_ref != key) {
            if (g_ref) { cudaGraphExecDestroy(g_ref); g_ref = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_verify_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_ref, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            key_ref = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_ref, stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (need_sample) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids_opt, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals_opt, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[slot] = kv_pos + M_ver;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

// ============================================================================
// V5 Native CUDA 13 DFlash2 Parallel Block-Diffusion Drafter
// ============================================================================
void NemoChonkEngine::free_dflash2() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    free_linear(dflash_w_.fc);
    f(dflash_w_.hidden_norm);
    f(dflash_w_.norm);
    free_linear(dflash_w_.sel_hidden_proj);
    f(dflash_w_.sel_pred_cb);
    f(dflash_w_.sel_succ_cb);
    for (auto& lw : dflash_w_.layers) {
        f(lw.input_layernorm); f(lw.post_attention_layernorm);
        f(lw.q_norm); f(lw.k_norm);
        f(lw.attn_conv_base); f(lw.mlp_conv_base);
        free_linear(lw.attn_conv_proj); free_linear(lw.mlp_conv_proj);
        free_linear(lw.wkv_ctx); free_linear(lw.wqkv);
        free_linear(lw.wo); free_linear(lw.wgu); free_linear(lw.wdown);
    }
    dflash_w_.layers.clear();
    dflash_w_.loaded = false;
    for (int l = 0; l < 5; ++l) {
        f(d_dflash_k_cache_[l]);
        f(d_dflash_v_cache_[l]);
    }
    f(d_dflash_taps_); f(d_dflash_ctx_c_); f(d_dflash_ctx_kv_);
    f(d_dflash_h_); f(d_dflash_xn_); f(d_dflash_xc_); f(d_dflash_dyn_);
    f(d_dflash_qkv_); f(d_dflash_q_); f(d_dflash_kn_); f(d_dflash_vn_);
    f(d_dflash_ao_); f(d_dflash_gu_); f(d_dflash_mid_); f(d_dflash_hsel_);
    f(d_dflash_part_v_); f(d_dflash_part_i_);
    f(d_dflash_top_v_); f(d_dflash_top_i_);
    f(d_dflash_probs_); f(d_dflash_out_toks_);
    f(d_dflash_block_ids_); f(d_dflash_pos_);
    dflash_cache_slot_ = -1;
    dflash_cache_ctx_len_ = 0;
    dflash_max_ctx_ = 0;
    dflash_tap_cap_ = 0;
}

void NemoChonkEngine::load_dflash2(const std::string& dir) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsLoader dst;
    dst.open(dir);

    dflash_w_.num_layers = 5;
    dflash_w_.dim = cfg_.dim;               // 3072
    dflash_w_.inter_dim = 12288;
    dflash_w_.n_q_heads = 24;
    dflash_w_.n_kv_heads = 8;
    dflash_w_.head_dim = 128;
    dflash_w_.block_size = 16;
    dflash_w_.mask_token_id = 999;
    dflash_w_.conv_kernel = 4;
    dflash_w_.conv_group = 16;
    dflash_w_.selector_rank = 256;
    dflash_w_.selector_top_k = 32;
    dflash_w_.rms_eps = 1e-6f;
    dflash_w_.rope_theta = 10000.0f;
    const int default_taps[5] = {0, 10, 19, 29, 39};
    for (int i = 0; i < 5; ++i) dflash_w_.tap_layers[i] = default_taps[i];

    const WeightDType qdt = opts_.quant_dflash;
    dflash_w_.fc = load_linear(dst, "fc.weight", WeightDType::BF16);
    dflash_w_.hidden_norm = load_bf16(dst, "hidden_norm.weight");
    dflash_w_.norm = load_bf16(dst, "norm.weight");
    dflash_w_.sel_hidden_proj = load_linear(dst, "candidate_selector.hidden_projection.weight", WeightDType::BF16);
    dflash_w_.sel_pred_cb = load_bf16(dst, "candidate_selector.predecessor_codebook");
    dflash_w_.sel_succ_cb = load_bf16(dst, "candidate_selector.successor_codebook");

    dflash_w_.layers.resize(dflash_w_.num_layers);
    for (int l = 0; l < dflash_w_.num_layers; ++l) {
        auto& lw = dflash_w_.layers[l];
        const std::string p = "layers." + std::to_string(l);
        lw.window = (l < 4) ? 4096 : 0;
        lw.use_rope = (l != 4);
        lw.input_layernorm = load_bf16(dst, p + ".input_layernorm.weight");
        lw.post_attention_layernorm = load_bf16(dst, p + ".post_attention_layernorm.weight");
        lw.q_norm = load_bf16(dst, p + ".self_attn.q_norm.weight");
        lw.k_norm = load_bf16(dst, p + ".self_attn.k_norm.weight");
        lw.attn_conv_base = load_bf16(dst, p + ".attention_conv.base_kernel");
        lw.mlp_conv_base  = load_bf16(dst, p + ".mlp_conv.base_kernel");
        lw.attn_conv_proj = load_linear(dst, p + ".attention_conv.kernel_projection.weight", qdt);
        lw.mlp_conv_proj  = load_linear(dst, p + ".mlp_conv.kernel_projection.weight", qdt);
        // Keep fused [k_proj; v_proj] in BF16 for blazing cublas context ingest at arbitrary prompt length!
        lw.wkv_ctx = load_fused_linear(dst, {p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight"}, WeightDType::BF16);
        lw.wqkv    = load_fused_linear(dst, {p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight"}, qdt);
        lw.wo      = load_linear(dst, p + ".self_attn.o_proj.weight", qdt);
        lw.wgu     = load_fused_linear(dst, {p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight"}, qdt);
        lw.wdown   = load_linear(dst, p + ".mlp.down_proj.weight", qdt);
    }
    dst.close();

    // Allocate DFlash2 KV cache (L0..L3: 4096 ring; L4: full up to min(max_seq, 65536)) + scratch
    dflash_max_ctx_ = std::min(opts_.max_seq_len, 65536);
    dflash_tap_cap_ = std::max(8192, effective_prefill_chunk());
    const int kv_dim = dflash_w_.n_kv_heads * dflash_w_.head_dim; // 1024
    for (int l = 0; l < 5; ++l) {
        const size_t cap = (l < 4) ? 4096ULL : static_cast<size_t>(dflash_max_ctx_);
        d_dflash_k_cache_[l] = static_cast<__nv_bfloat16*>(gpu_alloc(cap * kv_dim * sizeof(__nv_bfloat16)));
        d_dflash_v_cache_[l] = static_cast<__nv_bfloat16*>(gpu_alloc(cap * kv_dim * sizeof(__nv_bfloat16)));
    }
    d_dflash_taps_   = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dflash_tap_cap_) * 5 * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_ctx_c_  = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dflash_tap_cap_) * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_ctx_kv_ = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dflash_tap_cap_) * (2 * kv_dim) * sizeof(__nv_bfloat16)));

    d_dflash_h_      = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_xn_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_xc_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_dyn_    = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * 1536 * sizeof(__nv_bfloat16)));
    d_dflash_qkv_    = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * (dflash_w_.n_q_heads * 128 + 2 * kv_dim) * sizeof(__nv_bfloat16)));
    d_dflash_q_      = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.n_q_heads * 128 * sizeof(__nv_bfloat16)));
    d_dflash_kn_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * kv_dim * sizeof(__nv_bfloat16)));
    d_dflash_vn_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * kv_dim * sizeof(__nv_bfloat16)));
    d_dflash_ao_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.dim * sizeof(__nv_bfloat16)));
    d_dflash_gu_     = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * 2 * dflash_w_.inter_dim * sizeof(__nv_bfloat16)));
    d_dflash_mid_    = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.inter_dim * sizeof(__nv_bfloat16)));
    d_dflash_hsel_   = static_cast<__nv_bfloat16*>(gpu_alloc(16ULL * dflash_w_.selector_rank * sizeof(__nv_bfloat16)));
    d_dflash_part_v_ = static_cast<float*>(gpu_alloc(16ULL * 1024 * sizeof(float)));
    d_dflash_part_i_ = static_cast<int32_t*>(gpu_alloc(16ULL * 1024 * sizeof(int32_t)));
    d_dflash_top_v_  = static_cast<float*>(gpu_alloc(16ULL * 32 * sizeof(float)));
    d_dflash_top_i_  = static_cast<int32_t*>(gpu_alloc(16ULL * 32 * sizeof(int32_t)));
    d_dflash_probs_  = static_cast<float*>(gpu_alloc(16ULL * 32 * sizeof(float)));
    d_dflash_out_toks_  = static_cast<int32_t*>(gpu_alloc(16ULL * sizeof(int32_t)));
    d_dflash_block_ids_ = static_cast<int32_t*>(gpu_alloc(16ULL * sizeof(int32_t)));
    d_dflash_pos_       = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));

    dflash_w_.loaded = true;
    dflash_cache_slot_ = -1;
    dflash_cache_ctx_len_ = 0;

    if (opts_.verbose) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  [DFlash2] Loaded 5L block-diffusion drafter from %s in %.2f s | block=%d quant=%d max_ctx=%d\n",
                    dir.c_str(), dt, dflash_block_size(), static_cast<int>(qdt), dflash_max_ctx_);
    }
}

void NemoChonkEngine::dflash_ingest_taps_on_stream(const __nv_bfloat16* d_taps, int n_tokens, int pos_start) {
    if (!dflash_w_.loaded || n_tokens <= 0) return;
    if (pos_start + n_tokens > dflash_max_ctx_) return;

    // 1. Project [n_tokens, 5*3072] -> [n_tokens, 3072] + hidden_norm
    run_linear(dflash_w_.fc, d_taps, d_dflash_ctx_c_, n_tokens, false);
    dflash_rmsnorm_bf16_kernel<<<n_tokens, 256, 0, stream_>>>(
        d_dflash_ctx_c_, dflash_w_.hidden_norm, d_dflash_ctx_c_, n_tokens, dflash_w_.dim, dflash_w_.rms_eps);

    // 2. For each of 5 layers: fused BF16 KV projection + k_norm + optional RoPE + store KV cache
    for (int l = 0; l < dflash_w_.num_layers; ++l) {
        const auto& lw = dflash_w_.layers[l];
        run_linear(lw.wkv_ctx, d_dflash_ctx_c_, d_dflash_ctx_kv_, n_tokens, false);
        const int ring = (l < 4) ? 4096 : 0;
        const int cap  = (l < 4) ? 4096 : dflash_max_ctx_;
        dflash_ctx_kv_norm_rope_store_kernel<<<dim3(dflash_w_.n_kv_heads, n_tokens), 128, 0, stream_>>>(
            d_dflash_ctx_kv_, lw.k_norm, d_dflash_k_cache_[l], d_dflash_v_cache_[l],
            n_tokens, dflash_w_.n_kv_heads, dflash_w_.head_dim,
            pos_start, nullptr, ring, cap, lw.use_rope ? 1 : 0, dflash_w_.rms_eps, dflash_w_.rope_theta);
    }
}

void NemoChonkEngine::dflash_ingest_from_last_taps(int slot, int n_tokens, int pos_start) {
    if (!dflash_w_.loaded || slot < 0 || slot >= 4 || n_tokens <= 0) return;
    if (dflash_cache_slot_ != slot || dflash_cache_ctx_len_ != pos_start) return;
    if (pos_start + n_tokens > dflash_max_ctx_) {
        dflash_cache_slot_ = -1;
        return;
    }
    dflash_ingest_taps_on_stream(d_dflash_taps_, n_tokens, pos_start);
    dflash_cache_ctx_len_ = pos_start + n_tokens;
}

void NemoChonkEngine::step_dflash_draft_c1(
    int slot,
    int32_t anchor_tok,
    int kv_pos,
    int block_size,
    float temperature,
    uint64_t rng_seed,
    bool allow_shortlist,
    int32_t* out_verify_toks,
    int32_t* out_cand_ids_opt,
    float* out_cand_probs_opt) {

    if (!dflash_slot_ready(slot, kv_pos)) {
        throw std::runtime_error("step_dflash_draft_c1 called when DFlash2 slot cache is not aligned");
    }
    const int B = std::max(2, std::min(kMaxVerifySlots, block_size));
    const int M = B - 1;  // number of drafted positions (indices 1..B-1)
    const int D = dflash_w_.dim;
    const int I = dflash_w_.inter_dim;
    const int V = cfg_.vocab_size;

    ensure_scratch(B);

    int32_t h_block_ids[kMaxVerifySlots];
    h_block_ids[0] = anchor_tok;
    for (int i = 1; i < B; ++i) h_block_ids[i] = dflash_w_.mask_token_id;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_dflash_block_ids_, h_block_ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_dflash_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    const bool use_shortlist_lm = (allow_shortlist && d_draft_w2_w_ != nullptr && temperature <= 0.0f && opts_.fast_lm_head);
    const int Vd = use_shortlist_lm ? ((draft_vocab_size_ > 0) ? draft_vocab_size_ : V) : V;

    auto emit_draft_body = [&](float temp_val, uint64_t seed_val) {
        // 1. Embed noise block [anchor_tok, mask, mask, ...] using target token embeddings
        embedding_lookup_bf16_kernel<<<B, 256, 0, stream_>>>(d_tok_embeddings_, d_dflash_block_ids_, d_dflash_h_, D, B);

        // 2. Run all 5 DFlash2 bidirectional block-diffusion layers
        for (int l = 0; l < dflash_w_.num_layers; ++l) {
            const auto& lw = dflash_w_.layers[l];
            const int ring = (l < 4) ? 4096 : 0;

            // Attention sublayer wrapped in GroupedDynamicCausalConv
            dflash_rmsnorm_bf16_kernel<<<B, 256, 0, stream_>>>(
                d_dflash_h_, lw.input_layernorm, d_dflash_xn_, B, D, dflash_w_.rms_eps);
            run_linear(lw.attn_conv_proj, d_dflash_xn_, d_dflash_dyn_, B, false);
            dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                d_dflash_xn_, d_dflash_dyn_, lw.attn_conv_base, d_dflash_xc_,
                B, D, dflash_w_.conv_kernel, dflash_w_.conv_group, 0);

            run_linear(lw.wqkv, d_dflash_xc_, d_dflash_qkv_, B, false);
            dflash_noise_qkv_norm_rope_kernel<<<dim3(dflash_w_.n_q_heads + dflash_w_.n_kv_heads, B), 128, 0, stream_>>>(
                d_dflash_qkv_, lw.q_norm, lw.k_norm, d_dflash_q_, d_dflash_kn_, d_dflash_vn_,
                B, dflash_w_.n_q_heads, dflash_w_.n_kv_heads, dflash_w_.head_dim,
                0, d_dflash_pos_, lw.use_rope ? 1 : 0, dflash_w_.rms_eps, dflash_w_.rope_theta);

            dflash_gqa_attn_bf16_kernel<<<dim3(dflash_w_.n_q_heads, B), 128, 0, stream_>>>(
                d_dflash_q_, d_dflash_k_cache_[l], d_dflash_v_cache_[l], d_dflash_kn_, d_dflash_vn_,
                d_dflash_ao_, B, dflash_w_.n_q_heads, dflash_w_.n_kv_heads, dflash_w_.head_dim,
                0, d_dflash_pos_, ring, lw.window);

            run_linear(lw.wo, d_dflash_ao_, d_dflash_xn_, B, false);
            dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                d_dflash_xn_, d_dflash_dyn_, lw.attn_conv_base, d_dflash_xc_,
                B, D, dflash_w_.conv_kernel, dflash_w_.conv_group, 1);
            dflash_residual_add_bf16_kernel<<<(B * D + 255) / 256, 256, 0, stream_>>>(d_dflash_h_, d_dflash_xc_, B * D);

            // MLP sublayer wrapped in GroupedDynamicCausalConv
            dflash_rmsnorm_bf16_kernel<<<B, 256, 0, stream_>>>(
                d_dflash_h_, lw.post_attention_layernorm, d_dflash_xn_, B, D, dflash_w_.rms_eps);
            run_linear(lw.mlp_conv_proj, d_dflash_xn_, d_dflash_dyn_, B, false);
            dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                d_dflash_xn_, d_dflash_dyn_, lw.mlp_conv_base, d_dflash_xc_,
                B, D, dflash_w_.conv_kernel, dflash_w_.conv_group, 0);

            run_linear(lw.wgu, d_dflash_xc_, d_dflash_gu_, B, false);
            dflash_silu_mul_bf16_kernel<<<dim3((I + 255) / 256, B), 256, 0, stream_>>>(d_dflash_gu_, d_dflash_mid_, B, I);
            run_linear(lw.wdown, d_dflash_mid_, d_dflash_xn_, B, false);
            dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                d_dflash_xn_, d_dflash_dyn_, lw.mlp_conv_base, d_dflash_xc_,
                B, D, dflash_w_.conv_kernel, dflash_w_.conv_group, 1);
            dflash_residual_add_bf16_kernel<<<(B * D + 255) / 256, 256, 0, stream_>>>(d_dflash_h_, d_dflash_xc_, B * D);
        }

        // 3. Final RMSNorm on draft positions 1..B-1 (M rows)
        const __nv_bfloat16* h_draft = d_dflash_h_ + D;
        dflash_rmsnorm_bf16_kernel<<<M, 256, 0, stream_>>>(
            h_draft, dflash_w_.norm, d_dflash_xn_, M, D, dflash_w_.rms_eps);

        // 4. Target LM head logits + exact Top-32 per position
        //    V5: Use single-pass 24K/32K super-hot W2 shortlist (~31 MB -> 0.15 ms!) for lossless DFlash2 draft logits!
        if (use_shortlist_lm && M <= 16) {
            const int Vd_df = (opts_.draft_vocab_size > 0) ? std::min(Vd, opts_.draft_vocab_size) : std::min(Vd, 32768);
            const int grid = (Vd_df + 7) / 8;
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(D / 64, M), 32, 0, stream_>>>(
                d_dflash_xn_, d_fp8_x_h_, d_draft_gsum_, M, D);
            if (M <= 8) {
                gemv_w2_g64_draft_lm_head_h2_dyn_kernel<8><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, M, Vd_df, Vd_df, D);
            } else {
                gemv_w2_g64_draft_lm_head_h2_dyn_kernel<16><<<grid, 128, 0, stream_>>>(
                    d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, M, Vd_df, Vd_df, D);
            }
            dflash_topk32_pass1_kernel<<<dim3(32, M), 256, 0, stream_>>>(
                d_logits_, d_dflash_part_v_, d_dflash_part_i_, M, Vd_df);
            dflash_topk32_pass2_kernel<<<M, 256, 0, stream_>>>(
                d_dflash_part_v_, d_dflash_part_i_, d_draft_row_to_vocab_, d_dflash_top_v_, d_dflash_top_i_, M);
        } else {
            run_linear_f32(w_lm_head_, d_dflash_xn_, d_logits_, M);
            dflash_topk32_pass1_kernel<<<dim3(32, M), 256, 0, stream_>>>(
                d_logits_, d_dflash_part_v_, d_dflash_part_i_, M, V);
            dflash_topk32_pass2_kernel<<<M, 256, 0, stream_>>>(
                d_dflash_part_v_, d_dflash_part_i_, nullptr, d_dflash_top_v_, d_dflash_top_i_, M);
        }

        // 5. CandidateSelector: hidden_projection [M, 256] + sequential bilinear pair scoring
        run_linear(dflash_w_.sel_hidden_proj, d_dflash_xn_, d_dflash_hsel_, M, false);
        dflash_candidate_selector_kernel<<<1, 256, 0, stream_>>>(
            d_dflash_top_v_, d_dflash_top_i_, d_dflash_hsel_,
            dflash_w_.sel_pred_cb, dflash_w_.sel_succ_cb,
            0, d_dflash_block_ids_,
            d_dflash_out_toks_, d_dflash_probs_,
            M, dflash_w_.selector_rank, temp_val, seed_val);
    };

    const bool can_graph = opts_.enable_cuda_graph && (temperature <= 0.0f);
    if (!can_graph) {
        emit_draft_body(temperature, rng_seed);
    } else {
        const int key = (slot << 2) | (allow_shortlist ? 1 : 0);
        if (g_dflash_draft_[B] == nullptr || g_dflash_draft_key_[B] != key) {
            if (g_dflash_draft_[B]) { cudaGraphExecDestroy(g_dflash_draft_[B]); g_dflash_draft_[B] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_draft_body(0.0f, 0ULL);
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_dflash_draft_[B], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_dflash_draft_key_[B] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_dflash_draft_[B], stream_));
    }

    out_verify_toks[0] = anchor_tok;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks + 1, d_dflash_out_toks_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (out_cand_ids_opt && out_cand_probs_opt) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids_opt, d_dflash_top_i_, static_cast<size_t>(M) * 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_probs_opt, d_dflash_probs_, static_cast<size_t>(M) * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void NemoChonkEngine::step_mtp_fused_c1(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    int mtp_depth,
    bool allow_shortlist,
    int32_t* out_verify_toks,
    int32_t* out_target) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_fused_c1");
    mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3; // 0=MTP-3, 1=MTP-4, 2=MTP-5, 3=MTP-6
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_fused_c1 requires T_sync in 1..9");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + mtp_depth - 1));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    auto emit_fused_body = [&]() {
        // 1. Sync MTP on exact T_sync accepted tokens using slot's verify hidden pool -> d0
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 1, V);

        // 2. Chain drafts d1 .. d_{mtp_depth-1} with ZERO intermediate host syncs!
        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
            emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
            unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + s + 1, V);
        }

        // 3. Full 40-block M_ver Verify + save new verify hiddens into slot pool + 2-stage fast LM head!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, slot, d_kv_pos_, true, nullptr);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_fused_body();
    } else {
        if (g_mtp_c1_fused_[d_idx][T_sync] == nullptr || g_mtp_c1_fused_key_[d_idx][T_sync] != key) {
            if (g_mtp_c1_fused_[d_idx][T_sync]) { cudaGraphExecDestroy(g_mtp_c1_fused_[d_idx][T_sync]); g_mtp_c1_fused_[d_idx][T_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_fused_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_fused_[d_idx][T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_fused_key_[d_idx][T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_fused_[d_idx][T_sync], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + mtp_depth - 1;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_fused_c1_sample(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    int mtp_depth,
    bool allow_shortlist,
    uint64_t seed,
    float temperature,
    float min_p,
    int32_t* out_verify_toks,
    int32_t* out_draft_ids,
    float* out_draft_probs,
    int32_t* out_cand_ids,
    float* out_cand_vals) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_fused_c1_sample");
    mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_fused_c1_sample requires T_sync in 1..9");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + mtp_depth - 1));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    DraftSampleParamsGpu dsp{};
    dsp.seed = seed;
    dsp.step_counter = 0u;
    dsp.inv_temp = 1.0f / std::max(temperature, 1e-5f);
    dsp.min_p = min_p;
    dsp.top_p = 1.0f;
    dsp.top_k = 0;

    auto emit_fused_sample_body = [&]() {
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        emit_draft_head_sample_on_stream(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, 0, allow_shortlist,
            d_verify_toks_ + 1, d_draft_saved_ids_ + 0, d_draft_saved_probs_ + 0);

        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
            emit_draft_head_sample_on_stream(
                d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }

        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, slot, d_kv_pos_, true, nullptr);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_fused_sample_body();
    } else {
        if (g_mtp_c1_fused_sample_[d_idx][T_sync] == nullptr || g_mtp_c1_fused_sample_key_[d_idx][T_sync] != key) {
            if (g_mtp_c1_fused_sample_[d_idx][T_sync]) { cudaGraphExecDestroy(g_mtp_c1_fused_sample_[d_idx][T_sync]); g_mtp_c1_fused_sample_[d_idx][T_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_fused_sample_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_fused_sample_[d_idx][T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_fused_sample_key_[d_idx][T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_fused_sample_[d_idx][T_sync], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_ids, d_draft_saved_ids_, static_cast<size_t>(mtp_depth) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_draft_probs, d_draft_saved_probs_, static_cast<size_t>(mtp_depth) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_draft_cands_, static_cast<size_t>(M_ver) * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_cand_vals, d_sample_vals_, static_cast<size_t>(M_ver) * 512 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + mtp_depth - 1;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

// ============================================================================
// V9 Pillar 2D: 1-Graph Zero-Ping-Pong Stochastic MTP + In-Graph GPU Leviathan
//   - Adaptive K_rescore = (temperature < 0.8f ? 128 : 256)
//   - Exact top_k -> min_p -> top_p filtering inside BOTH draft & Leviathan!
//   - Returns ONLY 48 B LeviathanResult + verify_toks in ONE cudaStreamSynchronize!
// ============================================================================
int NemoChonkEngine::step_mtp_fused_c1_sample_gpu(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    int mtp_depth,
    bool allow_shortlist,
    uint64_t seed,
    uint32_t step_counter,
    float temperature,
    float min_p,
    float top_p,
    int32_t top_k,
    int32_t* out_verify_toks,
    int32_t* out_emitted) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_fused_c1_sample_gpu");
    mtp_depth = std::max(3, std::min(6, mtp_depth));
    const int M_ver = mtp_depth + 1;
    const int d_idx = mtp_depth - 3;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_fused_c1_sample_gpu requires T_sync in 1..32");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + mtp_depth - 1 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + mtp_depth - 1));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int k_rescore = fast_lm ? ((temperature < 0.8f) ? 128 : 256) : 512;
    const int kr_bit = (k_rescore == 128) ? 0 : ((k_rescore == 256) ? 1 : 2);
    const int key = (slot << 5) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0) | (kr_bit << 2);

    DraftSampleParamsGpu dsp{};
    dsp.seed         = seed;
    dsp.step_counter = step_counter;
    dsp.inv_temp     = (temperature > 1e-5f) ? (1.0f / temperature) : 0.0f;
    dsp.min_p        = min_p;
    dsp.top_p        = top_p;
    dsp.top_k        = top_k;

    auto* d_sp  = static_cast<const DraftSampleParamsGpu*>(d_draft_sample_params_);
    auto* d_res = static_cast<LeviathanResult*>(d_leviathan_res_);

    auto emit_body = [&]() {
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        emit_draft_head_sample_on_stream(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, 0, allow_shortlist,
            d_verify_toks_ + 1, d_draft_saved_ids_ + 0, d_draft_saved_probs_ + 0);

        for (int s = 1; s < mtp_depth; ++s) {
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, (s == 1) ? T_sync : 1);
            const __nv_bfloat16* src_h = (s == 1) ? (d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D) : d_mtp_h_out_;
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(src_h, d_mtp_h_in_, D);
            copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + s, d_token_ids_, 1);
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
            emit_draft_head_sample_on_stream(
                d_mtp_h_out_, s, allow_shortlist,
                d_verify_toks_ + s + 1, d_draft_saved_ids_ + s * 512, d_draft_saved_probs_ + s * 512);
        }

        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_body_on_stream(M_ver, 0, slot, d_kv_pos_, true, nullptr);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, k_rescore);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }

        // Exact In-Graph GPU Leviathan Rejection Sampler (12.67 us, 0 host sync, 0 36KB ping-pong!)
        launch_leviathan_sparse_survivors_gpu(
            d_draft_cands_, d_sample_vals_,
            d_verify_toks_ + 1,
            d_draft_saved_ids_, d_draft_saved_probs_,
            mtp_depth, k_rescore, k_rescore, 512, 512,
            d_sp, d_res, stream_);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_body();
    } else {
        if (g_mtp_c1_fused_sample_gpu_[d_idx][T_sync] == nullptr || g_mtp_c1_fused_sample_gpu_key_[d_idx][T_sync] != key) {
            if (g_mtp_c1_fused_sample_gpu_[d_idx][T_sync]) {
                cudaGraphExecDestroy(g_mtp_c1_fused_sample_gpu_[d_idx][T_sync]);
                g_mtp_c1_fused_sample_gpu_[d_idx][T_sync] = nullptr;
            }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_fused_sample_gpu_[d_idx][T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_fused_sample_gpu_key_[d_idx][T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_fused_sample_gpu_[d_idx][T_sync], stream_));
    }

    LeviathanResult h_res{};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_res, d_res, sizeof(h_res), cudaMemcpyDeviceToHost, stream_));
    if (out_verify_toks != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + mtp_depth - 1;
    if (slot == 0) seq_len_ = slot_seq_len_[0];

    const int n_acc = std::max(0, std::min(mtp_depth, static_cast<int>(h_res.accepted_count)));
    for (int i = 0; i <= n_acc; ++i) out_emitted[i] = h_res.emitted_tokens[i];
    return n_acc;
}

// ============================================================================
// V9 Pillar 2D: 1-Graph Lossless Stochastic Tree-5 (Without-Replacement b0!)
//   Tree layout: 0=root -> 1=a0 -> 2=a1 -> 3=a2, and 0 -> 4=b0 (without replacement from q0!)
//   Verifies all 5 nodes + exact SpecInfer/EAGLE-2 `launch_leviathan_tree_gpu` INSIDE 1 Graph!
// ============================================================================
int NemoChonkEngine::step_mtp_tree5_c1_sample_gpu(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    bool allow_shortlist,
    uint64_t seed,
    uint32_t step_counter,
    float temperature,
    float min_p,
    float top_p,
    int32_t top_k,
    int32_t out_verify_toks[5],
    int32_t out_emitted[5],
    bool* out_alt_won) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_tree5_c1_sample_gpu");
    constexpr int M_ver = 5;
    constexpr uint32_t kTree5PackedParents  = 0x0000210Fu;
    constexpr uint64_t kTree5PackedAncMasks = 0x000000110F070301ULL;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_tree5_c1_sample_gpu requires T_sync in 1..32");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + 2 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + 2));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int k_rescore = fast_lm ? ((temperature < 0.8f) ? 128 : 256) : 512;
    const int kr_bit = (k_rescore == 128) ? 0 : ((k_rescore == 256) ? 1 : 2);
    const int key = (slot << 5) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0) | (kr_bit << 2);

    DraftSampleParamsGpu dsp{};
    dsp.seed         = seed;
    dsp.step_counter = step_counter;
    dsp.inv_temp     = (temperature > 1e-5f) ? (1.0f / temperature) : 0.0f;
    dsp.min_p        = min_p;
    dsp.top_p        = top_p;
    dsp.top_k        = top_k;

    auto* d_sp  = static_cast<const DraftSampleParamsGpu*>(d_draft_sample_params_);
    auto* d_res = static_cast<LeviathanResult*>(d_leviathan_res_);

    auto emit_body = [&]() {
        // 1. Sync MTP on T_sync accepted tokens -> sample a0 ([1]) AND without-replacement b0 ([4]) from q_0!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, d_mtp_h_alt_, D);
        emit_draft_head_sample_on_stream(
            d_mtp_h_alt_, 0, allow_shortlist,
            d_verify_toks_ + 1, d_draft_saved_ids_ + 0, d_draft_saved_probs_ + 0,
            d_verify_toks_ + 4, nullptr);

        // 2. Main branch: a0 -> a1 ([2]) at mtp_pos + T_sync (parent node = 1 -> saved slot 1)
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, T_sync);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_alt_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 1, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_sample_on_stream(
            d_mtp_h_out_, 1, allow_shortlist,
            d_verify_toks_ + 2, d_draft_saved_ids_ + 1 * 512, d_draft_saved_probs_ + 1 * 512);

        // 3. Main branch: a1 -> a2 ([3]) at mtp_pos + T_sync + 1 (parent node = 2 -> saved slot 2)
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 2, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_sample_on_stream(
            d_mtp_h_out_, 2, allow_shortlist,
            d_verify_toks_ + 3, d_draft_saved_ids_ + 2 * 512, d_draft_saved_probs_ + 2 * 512);

        // 4. Full 40-block Tree-5 Verify + Fast LM Head + Exact Without-Replacement GPU Tree Leviathan!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_tree_on_stream(slot, d_kv_pos_, M_ver, kTree5PackedParents, kTree5PackedAncMasks);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        if (fast_lm) {
            emit_fast_trunk_lm_head_top512_on_stream(d_final_hidden_, M_ver, allow_shortlist, nullptr, nullptr, 0, 0, k_rescore);
        } else {
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            sample_extract_mod256_pass1_kernel<<<dim3(32, M_ver), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<M_ver, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_sample_vals_);
        }

        launch_leviathan_tree_gpu(
            d_draft_cands_, d_sample_vals_,
            d_verify_toks_,
            d_draft_saved_ids_, d_draft_saved_probs_,
            d_morph_packed_parents_, M_ver,
            k_rescore, k_rescore, 512, 512,
            d_sp, d_res, stream_, d_tree_path_out_, d_tree_n_steps_out_);
    };

    const uint32_t h_pp = kTree5PackedParents;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_morph_packed_parents_, &h_pp, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_draft_sample_params_, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_body();
    } else {
        if (g_mtp_c1_tree5_sample_gpu_[T_sync] == nullptr || g_mtp_c1_tree5_sample_gpu_key_[T_sync] != key) {
            if (g_mtp_c1_tree5_sample_gpu_[T_sync]) {
                cudaGraphExecDestroy(g_mtp_c1_tree5_sample_gpu_[T_sync]);
                g_mtp_c1_tree5_sample_gpu_[T_sync] = nullptr;
            }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_tree5_sample_gpu_[T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_tree5_sample_gpu_key_[T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_tree5_sample_gpu_[T_sync], stream_));
    }

    LeviathanResult h_res{};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_res, d_res, sizeof(h_res), cudaMemcpyDeviceToHost, stream_));
    if (out_verify_toks != nullptr) {
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + 2;
    if (slot == 0) seq_len_ = slot_seq_len_[0];

    const int n_acc = std::max(0, std::min(3, static_cast<int>(h_res.accepted_count)));
    for (int i = 0; i <= n_acc; ++i) out_emitted[i] = h_res.emitted_tokens[i];
    if (out_alt_won != nullptr) {
        const uint32_t path = static_cast<uint32_t>(h_res.pad);
        *out_alt_won = (n_acc >= 1 && (((path >> 4) & 0xFu) == 4u));
    }
    return n_acc;
}

// ============================================================================
// V9 Pillar 2A: 1-Graph CUDA 13 IF/ELSE Dynamic Chain-4 <-> Tree-5 Morph!
//   - Syncs T_sync tokens -> Top-4 confidence gate (`p2 > tau * p1` -> Tree-5, else Chain-4)
//   - Unconditional drafts: a0->a1 ([2]), a1->a2 ([3])
//   - CUDA 13 IF node (Chain-4 only!): drafts a2->a3 ([4]); skipped when Tree-5 (keeps b0 at [4]!)
//   - ONE single shared 40-block `run_trunk_tree_devmask_on_stream` (M=5) reading device masks!
//   - ZERO host sync, ZERO recapture, ONE trunk copy!
// ============================================================================
void NemoChonkEngine::step_mtp_morph_c1(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    bool allow_shortlist,
    int* out_used_tree,
    int32_t out_verify_toks[5],
    int32_t out_target[5]) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_morph_c1");
    constexpr int M_ver = 5;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_morph_c1 requires T_sync in 1..32");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + 3 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + 3));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    // Pre-warm dynamic SMEM attributes for devmask GDP kernel BEFORE graph capture!
    if (opts_.use_gdp_v8) {
        detail_v9_gdp::check_cluster2_supported();
        detail_v9_gdp::ensure_tree_smem_attr<false, true, true, true, true>();
        detail_v9_gdp::ensure_tree_smem_attr<false, true, true, true, false>();
        detail_v9_gdp::ensure_tree_smem_attr<true,  true, true, true, true>();
        detail_v9_gdp::ensure_tree_smem_attr<true,  true, true, true, false>();
    }

    auto emit_d0_rescore = [&]() -> int {
        const bool draft_usable = (opts_.draft_head != DraftHeadMode::None) &&
                                  (allow_shortlist || draft_has_full_vocab());
        const int Vd = trunk_w2_scan_rows(allow_shortlist);
        auto run_rescore = [&](int v_scan) -> int {
            if (w_lm_head_.dtype == WeightDType::FP8) {
                constexpr int K_rescore = 64;
                draft_extract_mod256_batch_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
                    d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan, v_scan);
                draft_extract_mod256_batch_pass2_kernel<K_rescore><<<dim3(1, 1), 256, 0, stream_>>>(
                    d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                    d_draft_cands_, d_draft_row_to_vocab_);
                launch_rescore_candidates_fp8_batch_v9(
                    w_lm_head_.w_fp8, w_lm_head_.s_ue8m0, d_mtp_h_alt_, d_draft_cands_, nullptr,
                    nullptr, nullptr, 1, V, K_rescore, 1, d_draft_rescore_vals_, stream_);
                return K_rescore;
            }
            draft_extract_mod256_pass1_kernel<<<32, 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, v_scan);
            draft_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_,
                d_draft_cands_, d_draft_row_to_vocab_);
            if (w_lm_head_.dtype == WeightDType::MXFP4) {
                rescore_candidates_mxfp4_kernel<<<128, 128, 0, stream_>>>(
                    w_lm_head_.w_mxfp4, w_lm_head_.s_ue8m0, d_mtp_h_alt_, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
            } else if (w_lm_head_.dtype == WeightDType::INT4) {
                rescore_candidates_int4_g32_kernel<<<128, 128, 0, stream_>>>(
                    w_lm_head_.w_int4, w_lm_head_.sm_int4, d_mtp_h_alt_, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
            } else {
                rescore_candidates_bf16_kernel<<<128, 128, 0, stream_>>>(
                    w_lm_head_.w_bf16, d_mtp_h_alt_, d_draft_cands_, nullptr, V, 512, d_draft_rescore_vals_);
            }
            return 512;
        };
        if (draft_usable && opts_.draft_head == DraftHeadMode::W2 && d_draft_w2_w_ != nullptr) {
            const int Vd_mtp = mtp_w2_scan_rows(allow_shortlist);
            bf16_to_half_div16_and_gsum64_kernel<<<D / 64, 32, 0, stream_>>>(d_mtp_h_alt_, d_fp8_x_h_, d_draft_gsum_, D);
            gemv_w2_g64_draft_lm_head_h2_kernel<<<(Vd_mtp + 7) / 8, 128, 0, stream_>>>(
                d_draft_w2_w_, d_draft_w2_sm_, d_fp8_x_h_, d_draft_gsum_, d_logits_, Vd_mtp, D);
            return run_rescore(Vd_mtp);
        } else if (draft_usable && opts_.draft_head == DraftHeadMode::Int4 && d_draft_int4_w_ != nullptr) {
            launch_gemv_int4_g32_h2<float>(
                d_draft_int4_w_, d_draft_int4_sm_, d_mtp_h_alt_, d_fp8_x_h_, d_int4_gsum_, d_logits_, 1, Vd, D, false, stream_);
            return run_rescore(Vd);
        } else if (draft_usable && opts_.draft_head == DraftHeadMode::Mxfp4 && d_draft_mxfp4_w_ != nullptr) {
            bf16_to_half_div16_kernel<<<(D + 255) / 256, 256, 0, stream_>>>(d_mtp_h_alt_, d_fp8_x_h_, D);
            gemv_mxfp4_draft_lm_head_h2_kernel<<<(Vd + 3) / 4, 128, 0, stream_>>>(
                d_draft_mxfp4_w_, d_draft_mxfp4_s_, d_fp8_x_h_, d_logits_, Vd, D);
            return run_rescore(Vd);
        } else {
            run_linear_f32(w_lm_head_, d_mtp_h_alt_, d_logits_, 1);
            sample_extract_mod256_pass1_kernel<<<dim3(32, 1), 256, 0, stream_>>>(
                d_logits_, d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, V);
            sample_extract_mod256_pass2_kernel<<<1, 256, 0, stream_>>>(
                d_draft_tmp_v1_, d_draft_tmp_i1_, d_draft_tmp_v2_, d_draft_tmp_i2_, d_draft_cands_, d_draft_rescore_vals_);
            return 512;
        }
    };

    auto emit_pre_drafts = [&](cudaGraphConditionalHandle h_if_chain, bool set_cond) {
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, d_mtp_h_alt_, D);
        const int n_d0_cands = emit_d0_rescore();
        launch_draft_top4_conf_if_gate(
            d_draft_cands_, d_draft_rescore_vals_, n_d0_cands, 1.0f, opts_.mtp_morph_tau,
            d_morph_top4_toks_, d_morph_mode_, nullptr, 0, false, stream_);
        v9_morph_set_masks_kernel<<<1, 32, 0, stream_>>>(
            d_morph_mode_, d_morph_top4_toks_, d_verify_toks_,
            d_morph_packed_parents_, d_morph_packed_anc_masks_, h_if_chain, set_cond);

        // Unconditional draft 1: a0 -> a1 ([2])
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, T_sync);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_alt_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 1, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 2, V);

        // Unconditional draft 2: a1 -> a2 ([3])
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 2, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 3, V);
    };

    auto emit_chain_step3 = [&]() {
        // Chain-4 only: a2 -> a3 ([4])!
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 3, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 4, V);
    };

    auto emit_post_verify = [&]() {
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_tree_devmask_on_stream(slot, d_kv_pos_, M_ver, d_morph_packed_parents_, d_morph_packed_anc_masks_);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_pre_drafts(0, false);
        uint32_t h_mode = 0;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_mode, d_morph_mode_, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_mode == 0u) emit_chain_step3();
        emit_post_verify();
    } else {
        if (g_mtp_c1_morph_[T_sync] == nullptr || g_mtp_c1_morph_key_[T_sync] != key) {
            if (g_mtp_c1_morph_[T_sync]) { cudaGraphExecDestroy(g_mtp_c1_morph_[T_sync]); g_mtp_c1_morph_[T_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

            cudaGraph_t main_graph = nullptr;
            CHONK_CUDA_CHECK(cudaGraphCreate(&main_graph, 0));
            cudaGraphConditionalHandle h_if_chain{};
            CHONK_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_if_chain, main_graph, 0u, cudaGraphCondAssignDefault));

            // 1. Capture pre-drafts + confidence gate into child graph
            cudaGraph_t pre_graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_pre_drafts(h_if_chain, true);
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &pre_graph));
            cudaGraphNode_t pre_node = nullptr;
            CHONK_CUDA_CHECK(cudaGraphAddChildGraphNode(&pre_node, main_graph, nullptr, 0, pre_graph));

            // 2. CUDA 13 IF conditional node (runs ONLY when Chain-4!)
            cudaGraphNodeParams cond_params{};
            cond_params.type = cudaGraphNodeTypeConditional;
            cond_params.conditional.handle = h_if_chain;
            cond_params.conditional.type   = cudaGraphCondTypeIf;
            cond_params.conditional.size   = 1;
            cudaGraphNode_t if_node = nullptr;
            CHONK_CUDA_CHECK(cudaGraphAddNode(&if_node, main_graph, &pre_node, nullptr, 1, &cond_params));
            cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
            CHONK_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream_, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            emit_chain_step3();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &body_graph));

            // 3. ONE shared post-verify child graph (depends on if_node)
            cudaGraph_t post_graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_post_verify();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &post_graph));
            cudaGraphNode_t post_node = nullptr;
            CHONK_CUDA_CHECK(cudaGraphAddChildGraphNode(&post_node, main_graph, &if_node, 1, post_graph));

            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_morph_[T_sync], main_graph, nullptr, nullptr, 0));
            cudaGraphDestroy(pre_graph);
            cudaGraphDestroy(post_graph);
            cudaGraphDestroy(main_graph);
            g_mtp_c1_morph_key_[T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_morph_[T_sync], stream_));
    }

    uint32_t h_mode = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_mode, d_morph_mode_, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (out_used_tree != nullptr) *out_used_tree = (h_mode != 0u) ? 1 : 0;
    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + ((h_mode != 0u) ? 2 : 3);
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

// ============================================================================
// V9 Pillar 2B: Live CUDA 13 Hardware WHILE Dynamic Cumprod Drafting + Verify!
// ============================================================================
void NemoChonkEngine::step_mtp_while_c1(
    int slot,
    int32_t next_tok,
    const int32_t* sync_toks,
    int n_sync,
    int kv_pos,
    int mtp_pos,
    int max_k_draft,
    float conf_thresh,
    bool allow_shortlist,
    int* out_k_drafted,
    int32_t* out_verify_toks,
    int32_t* out_target) {

    if (!opts_.enable_cuda_graph) {
        step_mtp_dynamic_c1(slot, next_tok, sync_toks, n_sync, kv_pos, mtp_pos, max_k_draft, conf_thresh, allow_shortlist,
                            out_k_drafted, out_verify_toks, out_target);
        return;
    }
    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_while_c1");
    if (n_sync < 1 || n_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_while_c1 requires n_sync in 1..32");

    max_k_draft = std::max(1, std::min(6, max_k_draft));
    const int max_kv_k  = opts_.max_seq_len - kv_pos - 1;
    const int max_mtp_k = opts_.max_seq_len - (mtp_pos + n_sync) + 1;
    max_k_draft = std::max(1, std::min(max_k_draft, std::min(max_kv_k, max_mtp_k)));

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos),
                      std::max(kv_pos + max_k_draft + 1, mtp_pos + n_sync + max_k_draft));
    ensure_scratch(std::max(n_sync, max_k_draft + 1));
    ensure_hidden_capacity(std::max(n_sync, max_k_draft + 1));

    const int D = cfg_.dim;
    const int thresh_q = static_cast<int>(conf_thresh * 1000.0f + 0.5f);
    const int key = (slot << 14) | (allow_shortlist ? 1 : 0) | ((max_k_draft & 7) << 1) | ((thresh_q & 0x3FF) << 4);
    auto* d_conf_ptr = static_cast<DraftConfOut*>(d_draft_conf_);

    if (g_mtp_c1_while_[n_sync] == nullptr || g_mtp_c1_while_key_[n_sync] != key) {
        if (g_mtp_c1_while_[n_sync]) { cudaGraphExecDestroy(g_mtp_c1_while_[n_sync]); g_mtp_c1_while_[n_sync] = nullptr; }
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

        cudaGraph_t main_graph = nullptr;
        CHONK_CUDA_CHECK(cudaGraphCreate(&main_graph, 0));
        cudaGraphConditionalHandle h_while{};
        CHONK_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_while, main_graph, 0u, cudaGraphCondAssignDefault));

        // 1. Pre-loop child graph: sync n_sync tokens -> d0 -> initialize WHILE cumprod state
        cudaGraph_t pre_graph = nullptr;
        CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, n_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            n_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(n_sync - 1) * D, d_mtp_h_in_, D);
        emit_draft_head_conf_on_stream(d_mtp_h_in_, allow_shortlist, d_token_ids_, d_draft_conf_);
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, n_sync);
        v9_while_init_from_d0_kernel<<<1, 32, 0, stream_>>>(
            h_while, d_conf_ptr, d_while_p_cum_, d_while_step_idx_, d_while_actual_k_,
            d_verify_toks_, max_k_draft, 0.30f);
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &pre_graph));
        cudaGraphNode_t pre_node = nullptr;
        CHONK_CUDA_CHECK(cudaGraphAddChildGraphNode(&pre_node, main_graph, nullptr, 0, pre_graph));

        // 2. CUDA 13 Hardware WHILE node: drafts d1..d_{max_k-1} with ZERO host sync!
        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = h_while;
        cond_params.conditional.type   = cudaGraphCondTypeWhile;
        cond_params.conditional.size   = 1;
        cudaGraphNode_t while_node = nullptr;
        CHONK_CUDA_CHECK(cudaGraphAddNode(&while_node, main_graph, &pre_node, nullptr, 1, &cond_params));
        cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
        CHONK_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream_, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        emit_draft_head_conf_on_stream(d_mtp_h_in_, allow_shortlist, d_token_ids_, d_draft_conf_);
        v9_while_record_draft_kernel<<<1, 1, 0, stream_>>>(d_token_ids_, d_while_step_idx_, d_verify_toks_);
        k_while_draft_gate_cumprod<<<1, 32, 0, stream_>>>(
            h_while, &d_conf_ptr->prob, d_while_p_cum_, d_while_step_idx_, d_while_actual_k_,
            d_mtp_pos_, max_k_draft - 1, conf_thresh, nullptr, false);
        CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &body_graph));

        CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_while_[n_sync], main_graph, nullptr, nullptr, 0));
        cudaGraphDestroy(pre_graph);
        cudaGraphDestroy(main_graph);
        g_mtp_c1_while_key_[n_sync] = key;
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(n_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_while_[n_sync], stream_));

    int32_t h_extra_k = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_extra_k, d_while_actual_k_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(max_k_draft + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int k_drafted = std::max(1, std::min(max_k_draft, 1 + h_extra_k));
    slot_mtp_pos_[slot] = mtp_pos + n_sync + (k_drafted - 1);
    *out_k_drafted = k_drafted;

    // Verify all M_ver = k_drafted + 1 tokens in ONE captured trunk verify pass!
    step_trunk_verify_c1(slot, out_verify_toks, k_drafted + 1, kv_pos, allow_shortlist, out_target);
}

// ============================================================================
// V9 Wave A4: 100% L2-Pinned P-EAGLE-3 & AR-EAGLE-3 Speculative Drafter Integration
// ============================================================================
bool NemoChonkEngine::peagle3_loaded() const {
    if (peagle3_engine_ == nullptr) return false;
    return static_cast<const chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_)->is_loaded();
}

int NemoChonkEngine::peagle3_block_size() const {
    if (!peagle3_loaded()) return 0;
    return static_cast<const chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_)->config().block_size;
}

bool NemoChonkEngine::peagle3_is_ar() const {
    if (!peagle3_loaded()) return false;
    return static_cast<const chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_)->config().arch ==
           chonk::peagle3_v9::DraftArch::AREAGLE3_V9;
}

void NemoChonkEngine::peagle3_sync_slot(int slot, int T_sync, int pos_start, const int32_t* toks_opt, bool from_verify_pool) {
    if (!peagle3_loaded() || T_sync <= 0 || slot < 0 || slot >= 4) return;
    auto* pe = static_cast<chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_);
    const __nv_bfloat16* taps_ptr = from_verify_pool
        ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * cfg_.dim)
        : d_eagle3_taps_;
    if (taps_ptr == nullptr) return;
    const int32_t* d_toks_ptr = nullptr;
    if (toks_opt != nullptr) {
        ensure_scratch(T_sync);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, toks_opt, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_toks_ptr = d_token_ids_;
    }
    pe->sync_context_on_stream(stream_, slot, taps_ptr, d_toks_ptr, T_sync, pos_start, d_tok_embeddings_, nullptr);
}

void NemoChonkEngine::step_peagle3_c1(
    int slot,
    int32_t anchor_tok,
    int kv_pos,
    int ctx_len,
    bool allow_shortlist,
    int* out_k_drafted,
    int32_t* out_verify_toks,
    int32_t* out_target) {

    if (!peagle3_loaded()) throw std::runtime_error("step_peagle3_c1 called without loaded --peagle3 checkpoint");
    auto* pe = static_cast<chonk::peagle3_v9::PEagle3V9Engine*>(peagle3_engine_);
    const auto& pcfg = pe->config();
    const int D = cfg_.dim;
    const int V = cfg_.vocab_size;

    // Re-enable 18 MiB Hardware Persisting L2 Pin on decode!
    pe->set_l2_pin_enabled(stream_, true);

    if (pcfg.arch == chonk::peagle3_v9::DraftArch::PEAGLE3_V9) {
        const int M = std::max(2, std::min(8, std::min(pcfg.block_size, opts_.max_seq_len - kv_pos)));
        const int K = M - 1;
        ensure_scratch(M);
        ensure_hidden_capacity(M);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_peagle3_ctx_len_, &ctx_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        if (opts_.enable_cuda_graph && pcfg.has_seed_head) {
            const int pkey = (slot << 6) | (M << 2) | (allow_shortlist ? 1 : 0);
            if (g_peagle3_p_draft_ == nullptr || g_peagle3_p_key_ != pkey) {
                if (g_peagle3_p_draft_) { cudaGraphExecDestroy(g_peagle3_p_draft_); g_peagle3_p_draft_ = nullptr; }
                if (g_peagle3_p_graph_) { cudaGraphDestroy(g_peagle3_p_graph_); g_peagle3_p_graph_ = nullptr; }
                CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                pe->build_parallel_m8_conditional_graph(
                    &g_peagle3_p_graph_, &g_peagle3_p_draft_, stream_, slot,
                    d_tok_embeddings_, d_verify_toks_, d_peagle3_h_out_, M,
                    d_peagle3_ctx_len_, d_peagle3_min_prob_, d_peagle3_run_p2_);
                g_peagle3_p_key_ = pkey;
            }
            CHONK_CUDA_CHECK(cudaGraphLaunch(g_peagle3_p_draft_, stream_));
            int32_t h_ran_p2 = 0;
            CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_ran_p2, d_peagle3_run_p2_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (h_ran_p2 != 0) {
                // Pass 2 refined hidden states -> project K draft positions [1..K] through trunk's fast W2 LM head!
                if (can_use_fast_trunk_lm_head(K, allow_shortlist)) {
                    emit_fast_trunk_lm_head_on_stream(d_peagle3_h_out_ + D, K, allow_shortlist);
                } else {
                    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(K) * sizeof(uint64_t), stream_));
                    run_linear_f32(w_lm_head_, d_peagle3_h_out_ + D, d_logits_, K);
                    for (int i = 0; i < K; ++i) {
                        argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
                    }
                }
                unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 1, V, K);
            }
        } else {
            pe->draft_parallel_m8_on_stream(
                stream_, slot, d_tok_embeddings_, d_verify_toks_, d_peagle3_h_out_,
                M, ctx_len, d_peagle3_ctx_len_, d_peagle3_min_prob_, d_peagle3_run_p2_, pcfg.has_seed_head);
            if (can_use_fast_trunk_lm_head(K, allow_shortlist)) {
                emit_fast_trunk_lm_head_on_stream(d_peagle3_h_out_ + D, K, allow_shortlist);
            } else {
                CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(K) * sizeof(uint64_t), stream_));
                run_linear_f32(w_lm_head_, d_peagle3_h_out_ + D, d_logits_, K);
                for (int i = 0; i < K; ++i) {
                    argmax_f32_kernel<<<256, 256, 0, stream_>>>(d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
                }
            }
            unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 1, V, K);
        }

        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_verify_toks[0] = anchor_tok;
        *out_k_drafted = K;
        step_trunk_verify_c1(slot, out_verify_toks, M, kv_pos, allow_shortlist, out_target);
    } else {
        // AR-EAGLE-3 (2L d=1024 Dense L2-Pinned Autoregressive Challenger, K=4..6!)
        const int K = std::max(1, std::min(6, std::min(pcfg.block_size - 1, opts_.max_seq_len - kv_pos - 1)));
        const int M = K + 1;
        ensure_scratch(M);
        ensure_hidden_capacity(M);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        for (int s = 0; s < K; ++s) {
            pe->draft_ar_step_on_stream(
                stream_, slot, d_tok_embeddings_, d_verify_toks_ + s, d_peagle3_h_out_, ctx_len + s, nullptr, nullptr);
            emit_draft_head_argmax_on_stream(d_peagle3_h_out_, false, allow_shortlist);
            unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + s + 1, V);
        }
        CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_verify_toks[0] = anchor_tok;
        *out_k_drafted = K;
        step_trunk_verify_c1(slot, out_verify_toks, M, kv_pos, allow_shortlist, out_target);
    }
}

void NemoChonkEngine::step_mtp_tree5_c1(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    bool allow_shortlist,
    int32_t out_verify_toks[5],
    int32_t out_target[5]) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_tree5_c1");
    constexpr int M_ver = 5;
    constexpr uint32_t kTree5PackedParents  = 0x0000210Fu;          // nibbles: [0:0xF, 1:0, 2:1, 3:2, 4:0]
    constexpr uint64_t kTree5PackedAncMasks = 0x000000110F070301ULL; // bytes:   [0:0x01, 1:0x03, 2:0x07, 3:0x0F, 4:0x11]
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_tree5_c1 requires T_sync in 1..9");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + 2 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + 2));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    auto emit_tree5_body = [&]() {
        // 1. Sync MTP on exact T_sync accepted tokens -> extract Top-1 (a0 -> [1]) AND Top-2 (b0 -> [4]) for FREE!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, d_mtp_h_alt_, D);
        emit_draft_head_top2_on_stream(d_mtp_h_alt_, allow_shortlist, d_verify_toks_ + 1, d_verify_toks_ + 4);

        // 2. Main branch draft: a0 -> a1 ([2]) at mtp_pos + T_sync
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, T_sync);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_alt_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 1, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 2, V);

        // 3. Main branch draft: a1 -> a2 ([3]) at mtp_pos + T_sync + 1 (ZERO extra draft step for b0!)
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 2, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 3, V);

        // 4. Full 40-block 5-Node Tree Verify (M=5 -> blazing non-atomic M=5 MoE!) + 2-Stage Fast LM Head!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_tree_on_stream(slot, d_kv_pos_, M_ver, kTree5PackedParents, kTree5PackedAncMasks);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_tree5_body();
    } else {
        if (g_mtp_c1_tree5_[T_sync] == nullptr || g_mtp_c1_tree5_key_[T_sync] != key) {
            if (g_mtp_c1_tree5_[T_sync]) { cudaGraphExecDestroy(g_mtp_c1_tree5_[T_sync]); g_mtp_c1_tree5_[T_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_tree5_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_tree5_[T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_tree5_key_[T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_tree5_[T_sync], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + 2;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_tree6_c1(
    int slot,
    const int32_t* sync_toks,
    int T_sync,
    int32_t next_tok,
    int kv_pos,
    int mtp_pos,
    bool allow_shortlist,
    int32_t out_verify_toks[6],
    int32_t out_target[6]) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_tree6_c1");
    constexpr int M_ver = 6;
    if (T_sync < 1 || T_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_tree6_c1 requires T_sync in 1..16");
    if (kv_pos + M_ver > opts_.max_seq_len || mtp_pos + T_sync + 3 > opts_.max_seq_len) {
        throw std::runtime_error("Sequence length exceeds max_seq_len");
    }

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos), std::max(kv_pos + M_ver, mtp_pos + T_sync + 3));
    ensure_scratch(std::max(M_ver, T_sync));
    ensure_hidden_capacity(std::max(M_ver, T_sync));

    const int V = cfg_.vocab_size;
    const int D = cfg_.dim;
    const bool fast_lm = can_use_fast_trunk_lm_head(M_ver, allow_shortlist);
    const int key = (slot << 3) | (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0);

    auto emit_tree6_body = [&]() {
        // Tree-6 Deep topology (T=6): [0:root -> 1:a0 -> 2:a1 -> 3:a2 -> 4:a3, 0 -> 5:b0]
        // 1. Sync MTP on exact T_sync accepted tokens -> extract Top-1 (a0 -> [1]) AND Top-2 (b0 -> [5]) for FREE!
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, T_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            T_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(T_sync - 1) * D, d_mtp_h_alt_, D);
        emit_draft_head_top2_on_stream(d_mtp_h_alt_, allow_shortlist, d_verify_toks_ + 1, d_verify_toks_ + 5);

        // 2. Main branch draft: a0 -> a1 ([2]) at mtp_pos + T_sync
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, T_sync);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_alt_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 1, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 2, V);

        // 3. Main branch draft: a1 -> a2 ([3]) at mtp_pos + T_sync + 1
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 2, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 3, V);

        // 4. Main branch draft: a2 -> a3 ([4]) at mtp_pos + T_sync + 2 (ZERO extra draft step for b0!)
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
        copy_i32_n_kernel<<<1, 1, 0, stream_>>>(d_verify_toks_ + 3, d_token_ids_, 1);
        run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
        emit_draft_head_argmax_on_stream(d_mtp_h_out_, false, allow_shortlist);
        unpack_best_to_tok_kernel<<<1, 1, 0, stream_>>>(d_cs_best_, d_verify_toks_ + 4, V);

        // 5. Full 40-block Tree-6 Deep Verify (GDP Tree + DSA Tree + Zero-Atomic M=6 MoE) + 2-Stage Fast LM Head!
        constexpr uint32_t kTree6PackedParents  = 0x0003210Fu;          // nibbles: [0:0xF, 1:0, 2:1, 3:2, 4:3, 5:0]
        constexpr uint64_t kTree6PackedAncMasks = 0x0000211F0F070301ULL; // bytes:   [0:0x01, 1:0x03, 2:0x07, 3:0x0F, 4:0x1F, 5:0x21]
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_verify_toks_, d_token_ids_, M_ver);
        run_trunk_tree_on_stream(slot, d_kv_pos_, M_ver, kTree6PackedParents, kTree6PackedAncMasks);
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            d_final_hidden_,
            static_cast<size_t>(M_ver) * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
        if (mtp_w_.has_3tap) {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D,
                d_eagle3_taps_,
                static_cast<size_t>(M_ver) * 3 * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        if (fast_lm) {
            emit_fast_trunk_lm_head_on_stream(d_final_hidden_, M_ver, allow_shortlist);
        } else {
            CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, static_cast<size_t>(M_ver) * sizeof(uint64_t), stream_));
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, M_ver);
            for (int i = 0; i < M_ver; ++i) {
                argmax_f32_kernel<<<256, 256, 0, stream_>>>(
                    d_logits_ + static_cast<size_t>(i) * V, V, d_cs_best_ + i);
            }
        }
        unpack_best_mn_to_toks_kernel<<<1, 32, 0, stream_>>>(d_cs_best_, d_target_toks_, V, M_ver);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(T_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_tree6_body();
    } else {
        if (g_mtp_c1_tree6_[T_sync] == nullptr || g_mtp_c1_tree6_key_[T_sync] != key) {
            if (g_mtp_c1_tree6_[T_sync]) { cudaGraphExecDestroy(g_mtp_c1_tree6_[T_sync]); g_mtp_c1_tree6_[T_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_tree6_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_tree6_[T_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_tree6_key_[T_sync] = key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_tree6_[T_sync], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_verify_toks, d_verify_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out_target, d_target_toks_, static_cast<size_t>(M_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_seq_len_[slot] = kv_pos + M_ver;
    slot_mtp_pos_[slot] = mtp_pos + T_sync + 3;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::compact_tree_alt_branch_slot(int slot, int kv_pos, int n_copy, int alt_node_idx) {
    if (n_copy <= 0) return;
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in compact_tree_alt_branch_slot");
    if (n_copy > 2) throw std::runtime_error("compact_tree_alt_branch_slot supports n_copy in 1..2");
    if (alt_node_idx < 1 + n_copy || alt_node_idx + n_copy > kMaxVerifySlots) {
        throw std::runtime_error("Invalid alt_node_idx in compact_tree_alt_branch_slot");
    }

    const int32_t* pt_gpu = slot_page_table_gpu(slot);
    for (auto& st : dsa_state_) {
        if (st.fp8_kv) {
            dsa_kv_compact_alt_kernel<true><<<n_copy, 256, 0, stream_>>>(
                st.kv_fp8, nullptr, nullptr, st.idx_k_fp8, st.idx_k_scale,
                kv_pos, alt_node_idx, 1, n_copy, pt_gpu);
        } else {
            dsa_kv_compact_alt_kernel<false><<<n_copy, 256, 0, stream_>>>(
                nullptr, st.k_bf16, st.v_bf16, st.idx_k_fp8, st.idx_k_scale,
                kv_pos, alt_node_idx, 1, n_copy, pt_gpu);
        }
    }
    const size_t D = static_cast<size_t>(cfg_.dim);
    __nv_bfloat16* base = d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(
        base + 1 * D, base + static_cast<size_t>(alt_node_idx) * D,
        static_cast<size_t>(n_copy) * D * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream_));
    if (mtp_w_.has_3tap && d_slot_verify_taps_ != nullptr) {
        __nv_bfloat16* tbase = d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D;
        CHONK_CUDA_CHECK(cudaMemcpyAsync(
            tbase + 1 * 3 * D, tbase + static_cast<size_t>(alt_node_idx) * 3 * D,
            static_cast<size_t>(n_copy) * 3 * D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }
    slot_seq_len_[slot] = kv_pos + 1 + n_copy;
    if (slot == 0) seq_len_ = slot_seq_len_[0];
}

void NemoChonkEngine::step_mtp_dynamic_c1(
    int slot,
    int32_t next_tok,
    const int32_t* sync_toks,
    int n_sync,
    int kv_pos,
    int mtp_pos,
    int max_k_draft,
    float conf_thresh,
    bool allow_shortlist,
    int* out_k_drafted,
    int32_t* out_verify_toks,
    int32_t* out_target) {

    if (!mtp_w_.loaded) throw std::runtime_error("MTP weights not loaded");
    if (slot < 0 || slot >= kMaxBatchSlots) throw std::runtime_error("Invalid slot in step_mtp_dynamic_c1");
    if (n_sync < 1 || n_sync > kMaxVerifySlots) throw std::runtime_error("step_mtp_dynamic_c1 requires n_sync in 1..9");

    max_k_draft = std::max(1, std::min(kMaxVerifySlots - 1, max_k_draft));
    const int max_kv_k = opts_.max_seq_len - kv_pos - 1;
    const int max_mtp_k = opts_.max_seq_len - (mtp_pos + n_sync) + 1;
    max_k_draft = std::max(1, std::min(max_k_draft, std::min(max_kv_k, max_mtp_k)));

    ensure_slot_pages(slot, std::min(kv_pos, mtp_pos),
                      std::max(kv_pos + max_k_draft + 1, mtp_pos + n_sync + max_k_draft));
    ensure_scratch(std::max(n_sync, max_k_draft + 1));
    ensure_hidden_capacity(std::max(n_sync, max_k_draft + 1));

    const int D = cfg_.dim;
    const int sync_key = (slot << 2) | (allow_shortlist ? 1 : 0);
    auto* h_conf = static_cast<DraftConfOut*>(h_draft_conf_pinned_);

    // Step A: Sync n_sync emitted tokens into MTP -> produces (d0, p0) and leaves d0 in d_token_ids_[0], h_d0 in d_mtp_h_in_!
    auto emit_sync_body = [&]() {
        copy_i32_n_kernel<<<1, 32, 0, stream_>>>(d_mtp_sync_toks_, d_token_ids_, n_sync);
        run_mtp_body_on_stream(
            d_slot_verify_hidden_ + static_cast<size_t>(slot) * kMaxVerifySlots * D,
            n_sync, 0, slot, d_mtp_pos_, nullptr, mtp_w_.has_3tap,
            mtp_w_.has_3tap ? (d_slot_verify_taps_ + static_cast<size_t>(slot) * kMaxVerifySlots * 3 * D) : nullptr);
        copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(
            d_mtp_h_out_ + static_cast<size_t>(n_sync - 1) * D, d_mtp_h_in_, D);
        emit_draft_head_conf_on_stream(d_mtp_h_in_, allow_shortlist, d_token_ids_, d_draft_conf_);
        inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, n_sync);
    };

    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_sync_toks_, sync_toks, static_cast<size_t>(n_sync) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (!opts_.enable_cuda_graph) {
        emit_sync_body();
    } else {
        if (g_mtp_c1_sync_[n_sync] == nullptr || g_mtp_c1_sync_key_[n_sync] != sync_key) {
            if (g_mtp_c1_sync_[n_sync]) { cudaGraphExecDestroy(g_mtp_c1_sync_[n_sync]); g_mtp_c1_sync_[n_sync] = nullptr; }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_sync_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_sync_[n_sync], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_sync_key_[n_sync] = sync_key;
        }
        CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_sync_[n_sync], stream_));
    }

    CHONK_CUDA_CHECK(cudaMemcpyAsync(h_conf, d_draft_conf_, sizeof(DraftConfOut), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    out_verify_toks[0] = next_tok;
    out_verify_toks[1] = h_conf->tok;
    int k_drafted = 1;
    float p_cum = h_conf->prob;

    // Step B: V7 Cumulative-Product Dynamic MTP-1..6 confidence-gated drafting!
    //   - s=0 -> K=1 early exit if p0 < 0.30f
    //   - s=1 -> K=2 or s>=2 -> K=s+1 early exit when cumulative survival p_cum < conf_thresh!
    if (max_k_draft > 1 && p_cum >= 0.30f) {
        auto emit_step1_body = [&]() {
            run_mtp_body_on_stream(d_mtp_h_in_, 1, 0, slot, d_mtp_pos_);
            copy_bf16_row_kernel<<<1, 256, 0, stream_>>>(d_mtp_h_out_, d_mtp_h_in_, D);
            emit_draft_head_conf_on_stream(d_mtp_h_in_, allow_shortlist, d_token_ids_, d_draft_conf_);
            inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_, 1);
        };

        if (opts_.enable_cuda_graph && (g_mtp_c1_step1_ == nullptr || g_mtp_c1_step1_key_ != sync_key)) {
            if (g_mtp_c1_step1_) { cudaGraphExecDestroy(g_mtp_c1_step1_); g_mtp_c1_step1_ = nullptr; }
            cudaGraph_t graph = nullptr;
            CHONK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            emit_step1_body();
            CHONK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CHONK_CUDA_CHECK(cudaGraphInstantiate(&g_mtp_c1_step1_, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            g_mtp_c1_step1_key_ = sync_key;
        }

        for (int s = 1; s < max_k_draft; ++s) {
            if (!opts_.enable_cuda_graph) {
                emit_step1_body();
            } else {
                CHONK_CUDA_CHECK(cudaGraphLaunch(g_mtp_c1_step1_, stream_));
            }
            CHONK_CUDA_CHECK(cudaMemcpyAsync(h_conf, d_draft_conf_, sizeof(DraftConfOut), cudaMemcpyDeviceToHost, stream_));
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            out_verify_toks[s + 1] = h_conf->tok;
            k_drafted = s + 1;
            p_cum *= h_conf->prob;
            if (p_cum < conf_thresh) {
                break;
            }
        }
    }

    slot_mtp_pos_[slot] = mtp_pos + n_sync + (k_drafted - 1);
    *out_k_drafted = k_drafted;

    // Step C: Verify all M_ver = k_drafted + 1 tokens in ONE captured trunk verify pass!
    step_trunk_verify_c1(slot, out_verify_toks, k_drafted + 1, kv_pos, allow_shortlist, out_target);
}

// ============================================================================
// Component-Level CUDA Event Profiler (`--profile`)
// ============================================================================
void NemoChonkEngine::run_profile_breakdown(const std::vector<int32_t>& prompt_ids) {
    std::printf("\n=== spark.cu GB10 Component Latency Breakdown (--profile) ===\n");
    std::printf("  Options: gdp=%d latent=%d lm=%d h2_fp8=%d h2_moe=%d draft_head=%d graph=%d\n",
                int(opts_.quant_gdp), int(opts_.quant_latent), int(opts_.quant_lm_head),
                int(opts_.use_h2_fp8), int(opts_.use_h2_moe), int(opts_.draft_head), int(opts_.enable_cuda_graph));

    reset_state();
    int L = static_cast<int>(prompt_ids.size());
    forward_trunk(prompt_ids.data(), L, 0, true, true, false);
    int32_t first_tok = argmax_last_logits();

    cudaEvent_t ev0, ev1;
    CHONK_CUDA_CHECK(cudaEventCreate(&ev0));
    CHONK_CUDA_CHECK(cudaEventCreate(&ev1));
    auto measure = [&](auto&& fn) -> double {
        CHONK_CUDA_CHECK(cudaEventRecord(ev0, stream_));
        fn();
        CHONK_CUDA_CHECK(cudaEventRecord(ev1, stream_));
        CHONK_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHONK_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms);
    };

    auto profile_T = [&](int T, const int32_t* toks, int kv_pos) {
        double t_gdp_proj = 0, t_gdp_rec = 0, t_dsa = 0, t_dense = 0;
        double t_moe_router_lat = 0, t_moe_mxfp4 = 0, t_moe_shared = 0, t_resid = 0;
        int sum_unique = 0;

        CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, toks, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        t_resid += measure([&]() {
            embedding_to_wide_streams_kernel<<<T, 256, 0, stream_>>>(
                d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T);
        });

        int dense_slot = 0;
        const float mf = cfg_.wide_residual.max_forget;
        auto run_moe_prof = [&](const ShortcutMoeWeights& mw, int moe_slot) {
            const int K_lat = cfg_.moe.expert_latent_dim, N_mid = cfg_.moe.expert_hidden_dim, TOP_K = cfg_.moe.num_experts_per_tok;
            size_t lat_elems = static_cast<size_t>(T) * K_lat;
            const bool has_wht64 = (mw.d_wht64_w1_mag_ptrs != nullptr);
            const int layer_k_min = compute_layer_k_min(moe_slot, opts_.moe_k_min, opts_.moe_k_schedule, cfg_.num_moe_layers);
            const float layer_tail = compute_layer_tail_thresh(moe_slot, opts_.moe_tail_thresh, opts_.moe_k_schedule, cfg_.num_moe_layers);
            const float layer_mass = (opts_.moe_mass_thresh > 0.0f && opts_.moe_mass_thresh < 1.0f) ? opts_.moe_mass_thresh : 0.0f;
            const float layer_ratio = (opts_.moe_adaptive_ratio > 0.0f && opts_.moe_adaptive_ratio < 1.0f) ? opts_.moe_adaptive_ratio : 0.0f;
            const bool adaptive_moe = (layer_k_min < TOP_K || opts_.moe_k_schedule > 0 || layer_mass > 0.0f || layer_ratio > 0.0f) && (opts_.use_h2_moe || has_wht64) && (T >= 2 && T <= 16);
            const spark_v9::spectral_w1::SpectralW1Layer* sw1_layer = nullptr;
            spark_v9::spectral_w1::SpectralW1Scratch* sw1_scratch = nullptr;
            if (opts_.w1_spectral_c > 0.0f && spectral_w1_state_ != nullptr && moe_slot >= 0) {
                auto* sw = static_cast<SpectralW1EngineState*>(spectral_w1_state_);
                if (static_cast<size_t>(moe_slot) < sw->layers.size() && sw->layers[moe_slot].enabled) {
                    sw1_layer = &sw->layers[moe_slot];
                    sw1_scratch = &sw->scratch_main;
                }
            }
            const bool prof_fused_gd = (T >= 1 && T <= 4) &&
                                       mw.gate.dtype == WeightDType::BF16 &&
                                       mw.down_proj.dtype == WeightDType::BF16;
            bool prof_lat_h_ready = false;
            t_moe_router_lat += measure([&]() {
                if (prof_fused_gd) {
                    const bool also_h = (!has_wht64) && (mw.has_w2_col || opts_.use_h2_moe);
                    launch_moe_gate_and_down_bf16(
                        mw.gate.w_bf16, mw.down_proj.w_bf16, d_sc_normed_,
                        d_router_logits_, d_lat_in_bf16_, also_h ? d_lat_in_h_ : nullptr,
                        T, cfg_.moe.num_experts, K_lat, cfg_.dim, stream_);
                    prof_lat_h_ready = also_h;
                } else {
                    run_linear_f32(mw.gate, d_sc_normed_, d_router_logits_, T);
                }
                if (adaptive_moe) {
                    moe_router_topk10_sorted_kernel<<<T, 256, 0, stream_>>>(
                        d_router_logits_, mw.router_biases, d_topk_ids_, d_topk_w_, cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, T);
                } else {
                    moe_router_topk10_score_space_kernel<<<T, 256, 0, stream_>>>(
                        d_router_logits_, mw.router_biases, d_topk_ids_, d_topk_w_, cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, T);
                }
                if (!prof_fused_gd) {
                    run_linear(mw.down_proj, d_sc_normed_, d_lat_in_bf16_, T);
                }
            });
            t_moe_mxfp4 += measure([&]() {
                if (has_wht64 && T >= 1 && T <= 16) {
                    const bool fn = run_moe_wht64_experts(mw, T, adaptive_moe, moe_slot);
                    if (!fn) {
                        f32_to_bf16_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_out_f32_, d_lat_out_bf16_, lat_elems);
                        rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_lat_out_bf16_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
                    }
                } else if (mw.has_w2_col && T >= 1 && T <= 64) {
                    if (!prof_lat_h_ready) {
                        bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
                    }
                    if (T == 1 && !adaptive_moe) {
                        dim3 g1((N_mid + 31) / 32, TOP_K);
                        moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128, 0, stream_>>>(
                            mw.d_w1_ptrs, mw.d_s1_ptrs, d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_,
                            N_mid, K_lat, mw.d_s1_s2_ptrs, mw.w1_alive_mask);
                        launch_moe_w2_sparse_t1<__half, 8>(
                            mw.exp_w2_slab, mw.s2_col_s2, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_lat_out_f32_,
                            TOP_K, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    } else if (T <= 4) {
                        if (adaptive_moe) {
                            build_moe_dedup_union_m4_kernel<4><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                                T, layer_k_min, layer_tail, layer_mass, layer_ratio);
                        } else {
                            build_moe_dedup_kernel<4><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
                        }
                        if (sw1_layer != nullptr) {
                            spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                                *sw1_layer, mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_s1_s2_ptrs,
                                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 4, TOP_K,
                                opts_.w1_spectral_c, opts_.w1_spectral_tau,
                                cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, stream_);
                        } else {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128, 0, stream_>>>(
                                mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, mw.w1_alive_mask);
                        }
                        launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(
                            mw.exp_w2_slab, mw.s2_col_s2,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                            d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    } else if (T == 5) {
                        if (adaptive_moe) {
                            build_moe_dedup_union_m4_kernel<5><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                                T, layer_k_min, layer_tail, layer_mass, layer_ratio);
                        } else {
                            build_moe_dedup_kernel<5><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
                        }
                        if (sw1_layer != nullptr) {
                            spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                                *sw1_layer, mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_s1_s2_ptrs,
                                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 5, TOP_K,
                                opts_.w1_spectral_c, opts_.w1_spectral_tau,
                                cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, stream_);
                        } else {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 5><<<384, 128, 0, stream_>>>(
                                mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, mw.w1_alive_mask);
                        }
                        launch_moe_w2_sparse_union_m2_4<__half, 5, 8>(
                            mw.exp_w2_slab, mw.s2_col_s2,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                            d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    } else if (T == 6) {
                        if (adaptive_moe) {
                            build_moe_dedup_union_m4_kernel<6><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                                T, layer_k_min, layer_tail, layer_mass, layer_ratio);
                        } else {
                            build_moe_dedup_kernel<6><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
                        }
                        if (sw1_layer != nullptr) {
                            spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                                *sw1_layer, mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_s1_s2_ptrs,
                                d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 6, TOP_K,
                                opts_.w1_spectral_c, opts_.w1_spectral_tau,
                                cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, stream_);
                        } else {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 6><<<384, 128, 0, stream_>>>(
                                mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, mw.w1_alive_mask);
                        }
                        launch_moe_w2_sparse_union_m2_4<__half, 6, 8>(
                            mw.exp_w2_slab, mw.s2_col_s2,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                            d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    } else if (T <= 8 && sw1_layer != nullptr) {
                        if (adaptive_moe) {
                            build_moe_dedup_union_m4_kernel<8><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                                T, layer_k_min, layer_tail, layer_mass, layer_ratio);
                        } else {
                            build_moe_dedup_kernel<8><<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
                        }
                        spark_v9::spectral_w1::launch_spectral_w1_m2_8(
                            *sw1_layer, mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_s1_s2_ptrs,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                            d_lat_in_h_, d_moe_h_mid_h_, *sw1_scratch, T, 8, TOP_K,
                            opts_.w1_spectral_c, opts_.w1_spectral_tau,
                            cfg_.squared_relu_tanh_clamp_scale, opts_.w1_spectral_r1, true, stream_);
                        launch_moe_w2_sparse_union_m2_4<__half, 8, 8>(
                            mw.exp_w2_slab, mw.s2_col_s2,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                            d_moe_h_mid_h_, d_lat_out_f32_, T, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    } else {
                        const int max_cnt_stride = (T <= 16) ? 16 : 64;
                        if (adaptive_moe) {
                            build_moe_dedup_union_m16_kernel<<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                                T, layer_k_min, layer_tail, layer_mass, max_cnt_stride, layer_ratio);
                        } else {
                            build_moe_dedup_m16_kernel<<<1, 32, 0, stream_>>>(
                                d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                                T, max_cnt_stride);
                        }
                        moe_mxfp4_w1_dedup_m16_light_kernel<8, 2, 128><<<384, 128, 0, stream_>>>(
                            mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                            d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, max_cnt_stride, mw.w1_alive_mask);
                        if (T <= 8) {
                            moe_mxfp4_w1_dedup_m16_tc_kernel<true, 128><<<192, 128, 0, stream_>>>(
                                mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, max_cnt_stride, mw.w1_alive_mask);
                        } else {
                            moe_mxfp4_w1_dedup_m16_tc_kernel<false, 128><<<192, 128, 0, stream_>>>(
                                mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                                d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, max_cnt_stride, mw.w1_alive_mask);
                        }
                        launch_moe_w2_sparse_persistent_m5_32<__half>(
                            mw.exp_w2_slab, mw.s2_col_s2,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                            d_moe_h_mid_h_, d_lat_out_f32_, T, max_cnt_stride, K_lat, N_mid, opts_.relu2_tau, 4.0f, true, stream_);
                    }
                    f32_to_rmsnorm_bf16_kernel<<<T, 192, 0, stream_>>>(d_lat_out_f32_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
                } else if (opts_.use_h2_moe && T >= 6 && T <= 16) {
                    if (!prof_lat_h_ready) {
                        bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
                    }
                    if (adaptive_moe) {
                        build_moe_dedup_union_m16_kernel<<<1, 32, 0, stream_>>>(
                            d_topk_ids_, d_topk_w_,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                            T, layer_k_min, layer_tail, layer_mass);
                    } else {
                        build_moe_dedup_m16_kernel<<<1, 32, 0, stream_>>>(
                            d_topk_ids_, d_topk_w_,
                            d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_, T);
                    }
                    launch_moe_mxfp4_m16_split(
                        mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_w2_ptrs, mw.d_s2_ptrs,
                        d_moe_num_unique_, d_moe_unique_exp_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_,
                        d_lat_in_h_, d_moe_h_mid_h_, d_moe_w2_tmp_, T, N_mid, K_lat, stream_,
                        mw.d_s1_s2_ptrs, mw.d_s2_s2_base_ptrs, mw.d_s2_s2_delta_ptrs, mw.w1_alive_mask);
                    moe_m16_reduce_rmsnorm_kernel<<<T, 256, 0, stream_>>>(
                        d_moe_w2_tmp_, d_moe_num_unique_, d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_,
                        mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
                } else if (opts_.use_h2_moe && ((T == 1 && mw.d_s1_s2_ptrs != nullptr) || (T >= 2 && T <= 4))) {
                    if (!prof_lat_h_ready) {
                        bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
                    }
                    if (adaptive_moe) {
                        build_moe_dedup_union_m4_kernel<4><<<1, 32, 0, stream_>>>(
                            d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                            T, layer_k_min, layer_tail, layer_mass);
                    } else {
                        build_moe_dedup_kernel<4><<<1, 32, 0, stream_>>>(
                            d_topk_ids_, d_topk_w_, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_, T);
                    }
                    moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128, 0, stream_>>>(
                        mw.d_w1_ptrs, mw.d_s1_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_,
                        d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat, mw.d_s1_s2_ptrs, mw.w1_alive_mask);
                    moe_mxfp4_w2_dedup_h2_noatomic_kernel<2, 128, 4, true><<<288, 128, 0, stream_>>>(
                        mw.d_w2_ptrs, mw.d_s2_ptrs, d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                        d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid, mw.d_s2_s2_base_ptrs, mw.d_s2_s2_delta_ptrs);
                    moe_dedup_reduce_rmsnorm_slot_kernel<4><<<T, 256, 0, stream_>>>(
                        d_moe_w2_tmp_, d_moe_num_unique_, d_moe_unique_mask_, d_moe_unique_slot_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
                } else if (opts_.use_h2_moe && T == 1) {
                    bf16_to_half_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_in_bf16_, d_lat_in_h_, lat_elems);
                    dim3 g1((N_mid + 31) / 32, TOP_K), g2((K_lat + 15) / 16, TOP_K);
                    moe_mxfp4_w1_act_h2_kernel<10, 8, 2, 128><<<g1, 128, 0, stream_>>>(mw.d_w1_ptrs, mw.d_s1_ptrs, d_topk_ids_, d_lat_in_h_, d_moe_h_mid_h_, N_mid, K_lat);
                    moe_mxfp4_w2_m1_h2_noatomic_kernel<10, 4, 128><<<g2, 128, 0, stream_>>>(mw.d_w2_ptrs, mw.d_s2_ptrs, d_topk_ids_, d_topk_w_, d_moe_h_mid_h_, d_moe_w2_tmp_, K_lat, N_mid);
                    moe_m1_reduce_rmsnorm_kernel<<<1, 256, 0, stream_>>>(d_moe_w2_tmp_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps);
                } else {
                    CHONK_CUDA_CHECK(cudaMemsetAsync(d_lat_out_f32_, 0, lat_elems * sizeof(float), stream_));
                    bf16_to_f32_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_in_bf16_, d_lat_in_f32_, lat_elems);
                    dim3 g1((N_mid + 15) / 16, T * TOP_K), g2((K_lat + 3) / 4, T * TOP_K);
                    moe_mxfp4_w1_act_f32_kernel<10, 8, 128><<<g1, 128, 0, stream_>>>(mw.d_w1_ptrs, mw.d_s1_ptrs, d_topk_ids_, d_lat_in_f32_, d_moe_h_mid_, T, N_mid, K_lat);
                    moe_mxfp4_w2_atomic_f32_kernel<10, 128><<<g2, 128, 0, stream_>>>(mw.d_w2_ptrs, mw.d_s2_ptrs, d_topk_ids_, d_topk_w_, d_moe_h_mid_, d_lat_out_f32_, K_lat, N_mid);
                    f32_to_bf16_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(d_lat_out_f32_, d_lat_out_bf16_, lat_elems);
                    rmsnorm_bf16_kernel<<<T, 256, 0, stream_>>>(d_lat_out_bf16_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
                }
            });
            if ((opts_.use_h2_moe || has_wht64) && T >= 2 && T <= 16) {
                int32_t u = 0; cudaMemcpy(&u, d_moe_num_unique_, sizeof(int32_t), cudaMemcpyDeviceToHost);
                sum_unique += u;
            }
            t_moe_router_lat += measure([&]() {
                run_linear(mw.up_proj, d_lat_normed_, d_routed_out_, T);
            });
            t_moe_shared += measure([&]() {
                run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
            });
        };

        auto run_gdp_prof = [&](int slot) {
            const auto& gw = gdp_w_[slot]; auto& gs = gdp_slots_[0][slot];
            t_gdp_proj += measure([&]() {
                if (T <= 16 && gw.wqkv_gate.is_q3nl() && gw.w_decay_beta.dtype == WeightDType::BF16) {
                    launch_gdp_wqkvg_and_ab_qnl<true>(
                        gw.wqkv_gate.qnl_mag, gw.wqkv_gate.qnl_sgn, gw.wqkv_gate.qnl_scale, gw.w_decay_beta.w_bf16,
                        d_normed_, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
                } else if (T <= 16 && gw.wqkv_gate.is_q2nl() && gw.w_decay_beta.dtype == WeightDType::BF16) {
                    launch_gdp_wqkvg_and_ab_qnl<false>(
                        gw.wqkv_gate.qnl_mag, nullptr, gw.wqkv_gate.qnl_scale, gw.w_decay_beta.w_bf16,
                        d_normed_, d_fp8_x_h_, d_gdp_qkvz_, d_gdp_ab_, T, 18432, 96, cfg_.dim, stream_);
                } else if (T <= 2 && gw.wqkv_gate.is_wht16() && gw.w_decay_beta.dtype == WeightDType::BF16) {
                    launch_gdp_wqkvg_and_ab_wht16(
                        gw.wqkv_gate.wht16, gw.w_decay_beta.w_bf16, d_normed_, d_gdp_qkvz_, d_gdp_ab_, T, 96, stream_);
                } else {
                    run_linear(gw.wqkv_gate, d_normed_, d_gdp_qkvz_, T);
                    run_linear(gw.w_decay_beta, d_normed_, d_gdp_ab_, T);
                }
            });
            t_gdp_rec += measure([&]() {
                const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[0].s_fp8 != nullptr);
                if (use_fp8_s) {
                    CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fp8s(
                        d_gdp_qkvz_, d_gdp_ab_,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        gdp_fp8_live_[0].layer_fp8(slot), gdp_fp8_live_[0].layer_scale(slot),
                        gs.conv_q, gs.conv_k, gs.conv_v,
                        gdp_fp8_live_[0].layer_fp8(slot), gdp_fp8_live_[0].layer_scale(slot),
                        gs.conv_q, gs.conv_k, gs.conv_v,
                        d_gdp_y_, T, 0u, nullptr, opts_.enable_pdl, stream_, 18432, 96, opts_.fuse_onorm_gated));
                } else if (opts_.use_gdp_v8) {
                    CHONK_CUDA_CHECK(launch_gdp_decode_48cta_pingpong_fused_norm(
                        d_gdp_qkvz_, d_gdp_ab_,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        gs.S, gs.conv_q, gs.conv_k, gs.conv_v,
                        gs.S, gs.conv_q, gs.conv_k, gs.conv_v,
                        d_gdp_y_, T, 0u, nullptr, opts_.enable_pdl, stream_, 18432, 96));
                } else {
                    gdp_fused_recurrence_kernel<<<24, 256, 0, stream_>>>(
                        d_gdp_qkvz_, d_gdp_qkvz_ + 3072, d_gdp_qkvz_ + 12288, d_gdp_qkvz_ + 16896,
                        d_gdp_ab_, d_gdp_ab_ + 24,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        gs.S, gs.conv_q, gs.conv_k, gs.conv_v, d_gdp_y_,
                        nullptr, nullptr, nullptr, nullptr, T, 18432, 96);
                }
            });
            t_gdp_proj += measure([&]() { run_linear(gw.wo, d_gdp_y_, d_mix_out_, T); });
        };

        const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
        for (const auto& b : cfg_.blocks) {
            if (b.kind == BlockKind::GDP) {
                const auto& gw = gdp_w_[b.gdp_slot];
                t_resid += measure([&]() { wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
                run_gdp_prof(b.gdp_slot);
                t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, mf, cfg_.dim, T); });
            } else if (b.kind == BlockKind::DENSE_MLP) {
                const auto& df = dense_w_[dense_slot++];
                t_resid += measure([&]() { wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
                t_dense += measure([&]() { run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T); });
                t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_ffn_out_, nullptr, df.conn.write_logit, df.conn.retention_logit, mf, cfg_.dim, T); });
            } else if (b.kind == BlockKind::SHORTCUT_MOE_DSA) {
                const auto& dw = dsa_w_[b.dsa_slot]; const auto& mw = moe_w_[b.moe_slot];
                t_resid += measure([&]() {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        dw.conn.read_logit, dw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                });
                t_dsa += measure([&]() { run_dsa(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, kv_pos, 0); });
                t_resid += measure([&]() {
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, mf,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                });
                run_moe_prof(mw, b.moe_slot);
                t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_routed_out_, d_ffn_out_, mw.ffn_conn.write_logit, mw.ffn_conn.retention_logit, mf, cfg_.dim, T); });
            } else if (b.kind == BlockKind::SHORTCUT_MOE_GDP) {
                const auto& gw = gdp_w_[b.gdp_slot]; const auto& mw = moe_w_[b.moe_slot];
                t_resid += measure([&]() {
                    wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_,
                        gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                });
                run_gdp_prof(b.gdp_slot);
                t_resid += measure([&]() {
                    wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(
                        d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, mf,
                        mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T);
                });
                run_moe_prof(mw, b.moe_slot);
                t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_routed_out_, d_ffn_out_, mw.ffn_conn.write_logit, mw.ffn_conn.retention_logit, mf, cfg_.dim, T); });
            }
        }
        t_resid += measure([&]() { wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_readout_logit_, d_final_norm_, d_final_hidden_, cfg_.dim, cfg_.norm_eps, T); });
        const bool prof_fast_lm = can_use_fast_trunk_lm_head(T, true);
        double t_lm = measure([&]() {
            if (prof_fast_lm) emit_fast_trunk_lm_head_on_stream(d_final_hidden_, T, true);
            else run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, T);
        });
        double tot = t_gdp_proj + t_gdp_rec + t_dsa + t_dense + t_moe_router_lat + t_moe_mxfp4 + t_moe_shared + t_resid + t_lm;

        std::printf("\n  --- Trunk M=%d Breakdown (sum=%.2f ms) ---\n", T, tot);
        std::printf("    32x GDP Projections (wqkvg+ab+wo) : %6.2f ms (%4.1f%%)\n", t_gdp_proj, 100.0 * t_gdp_proj / tot);
        std::printf("    32x GDP Fused Recurrence          : %6.2f ms (%4.1f%%)\n", t_gdp_rec, 100.0 * t_gdp_rec / tot);
        std::printf("     8x DSA (wqkv+indexer+MQA+wo)     : %6.2f ms (%4.1f%%)\n", t_dsa, 100.0 * t_dsa / tot);
        std::printf("     4x Dense MLP                     : %6.2f ms (%4.1f%%)\n", t_dense, 100.0 * t_dense / tot);
        std::printf("    28x MoE Routed (MXFP4/WHT64)      : %6.2f ms (%4.1f%%)", t_moe_mxfp4, 100.0 * t_moe_mxfp4 / tot);
        if (sum_unique > 0) std::printf("  [avg %.1f/40 unique experts/L!]", static_cast<double>(sum_unique) / 28.0);
        std::printf("\n");
        std::printf("    28x MoE Shared Expert             : %6.2f ms (%4.1f%%)\n", t_moe_shared, 100.0 * t_moe_shared / tot);
        std::printf("    28x MoE Router + Latent Down/Up   : %6.2f ms (%4.1f%%)\n", t_moe_router_lat, 100.0 * t_moe_router_lat / tot);
        std::printf("    40x WideResid + Norms + Embed     : %6.2f ms (%4.1f%%)\n", t_resid, 100.0 * t_resid / tot);
        std::printf("     1x LM Head (M=%d)                 : %6.2f ms (%4.1f%%)\n", T, t_lm, 100.0 * t_lm / tot);
    };

    int32_t t1[1] = {first_tok};
    ensure_slot_pages(0, L, L + 16);
    profile_T(1, t1, L);
    int32_t t4[4] = {first_tok, 0, 0, 0};
    // Generate 3 realistic consecutive tokens so M=4 MoE unique-expert deduplication matches real decode!
    {
        int32_t cur = first_tok;
        for (int i = 1; i < 4; ++i) {
            cur = argmax_last_logits();
            t4[i] = cur;
            if (i < 3) {
                forward_trunk(&cur, 1, L + i, true, true, false);
            }
        }
    }
    profile_T(4, t4, L + 3);
    int32_t t8[8] = {1050, 2310, 4120, 8821, 15200, 21900, 30410, 41230};
    int32_t t16[16] = {1050, 2310, 4120, 8821, 15200, 21900, 30410, 41230,
                       51200, 62100, 73400, 84900, 95100, 106200, 117300, 128400};
    ensure_slot_pages(0, L, L + 64);
    ensure_scratch(16);
    ensure_hidden_capacity(16);
    profile_T(8, t8, L + 8);
    profile_T(16, t16, L + 16);

    if (mtp_w_.loaded) {
        double t_mtp_body = measure([&]() {
            CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, t1, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_mtp_body_on_stream(d_final_hidden_, 1, L, 0, nullptr, nullptr, mtp_w_.has_3tap, d_eagle3_taps_);
        });
        double t_mtp_head = measure([&]() { emit_draft_head_argmax_on_stream(d_mtp_h_out_, false); });
        std::printf("\n  --- MTP-1 Draft Step Breakdown (total=%.2f ms) ---\n", t_mtp_body + t_mtp_head);
        std::printf("    MTP Layer Body (DSA+MoE+proj)     : %6.2f ms\n", t_mtp_body);
        std::printf("    MTP Draft Head (mode=%d)           : %6.2f ms\n", int(opts_.draft_head), t_mtp_head);
    }

    // Measure actual CUDA-Graph replay latency (warm)
    double g_m1_ms = 0.0, g_m4_ms = 0.0, g_mtp1_ms = 0.0;
    if (opts_.enable_cuda_graph) {
        step_trunk_m1_greedy(first_tok, L + 8, false); // capture
        auto c0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) step_trunk_m1_greedy(first_tok, L + 9 + i, false);
        auto c1 = std::chrono::steady_clock::now();
        g_m1_ms = std::chrono::duration<double, std::milli>(c1 - c0).count() / 5.0;

        int32_t out4[4];
        step_trunk_m4_verify_greedy(t4, L + 16, false, out4); // capture
        auto c2 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) step_trunk_m4_verify_greedy(t4, L + 20 + 4 * i, false, out4);
        auto c3 = std::chrono::steady_clock::now();
        g_m4_ms = std::chrono::duration<double, std::milli>(c3 - c2).count() / 5.0;

        double g_fused_round_ms = 0.0, g_fused_round4_ms = 0.0, g_fused_round5_ms = 0.0, g_fused_round6_ms = 0.0, g_tree5_ms = 0.0, g_tree6_ms = 0.0;
        if (mtp_w_.loaded) {
            step_mtp_m1_draft_greedy(first_tok, d_final_hidden_, L + 2, false); // capture
            auto c4 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) step_mtp_m1_draft_greedy(first_tok, d_final_hidden_, L + 3 + i, false);
            auto c5 = std::chrono::steady_clock::now();
            g_mtp1_ms = std::chrono::duration<double, std::milli>(c5 - c4).count() / 5.0;

            int32_t v_out[9], t_out[9];
            step_mtp_round_fused(t4, 3, first_tok, L + 40, L + 20, 3, false, true, v_out, t_out); // capture MTP-3
            auto c6 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_round_fused(t4, 3, first_tok, L + 44 + 4 * i, L + 24 + 4 * i, 3, false, true, v_out, t_out);
            }
            auto c7 = std::chrono::steady_clock::now();
            g_fused_round_ms = std::chrono::duration<double, std::milli>(c7 - c6).count() / 5.0;

            step_mtp_round_fused(t4, 3, first_tok, L + 80, L + 50, 4, false, true, v_out, t_out); // capture MTP-4
            auto c8 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_round_fused(t4, 3, first_tok, L + 85 + 5 * i, L + 55 + 5 * i, 4, false, true, v_out, t_out);
            }
            auto c9 = std::chrono::steady_clock::now();
            g_fused_round4_ms = std::chrono::duration<double, std::milli>(c9 - c8).count() / 5.0;

            step_mtp_round_fused(t4, 3, first_tok, L + 120, L + 80, 5, false, true, v_out, t_out); // capture MTP-5
            auto c10 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_round_fused(t4, 3, first_tok, L + 126 + 6 * i, L + 86 + 6 * i, 5, false, true, v_out, t_out);
            }
            auto c11 = std::chrono::steady_clock::now();
            g_fused_round5_ms = std::chrono::duration<double, std::milli>(c11 - c10).count() / 5.0;

            step_mtp_round_fused(t4, 3, first_tok, L + 165, L + 120, 6, false, true, v_out, t_out); // capture MTP-6
            auto c12 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_round_fused(t4, 3, first_tok, L + 172 + 7 * i, L + 127 + 7 * i, 6, false, true, v_out, t_out);
            }
            auto c13 = std::chrono::steady_clock::now();
            g_fused_round6_ms = std::chrono::duration<double, std::milli>(c13 - c12).count() / 5.0;

            int32_t tv5_out[5], tt5_out[5];
            step_mtp_tree5_c1(0, t4, 3, first_tok, L + 220, L + 170, true, tv5_out, tt5_out); // capture 5-node Tree
            auto ct5_0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_tree5_c1(0, t4, 3, first_tok, L + 225 + 5 * i, L + 175 + 5 * i, true, tv5_out, tt5_out);
            }
            auto ct5_1 = std::chrono::steady_clock::now();
            g_tree5_ms = std::chrono::duration<double, std::milli>(ct5_1 - ct5_0).count() / 5.0;

            int32_t tv_out[6], tt_out[6];
            step_mtp_tree6_c1(0, t4, 3, first_tok, L + 260, L + 210, true, tv_out, tt_out); // capture 6-node Tree
            auto ct0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_tree6_c1(0, t4, 3, first_tok, L + 266 + 6 * i, L + 216 + 6 * i, true, tv_out, tt_out);
            }
            auto ct1 = std::chrono::steady_clock::now();
            g_tree6_ms = std::chrono::duration<double, std::milli>(ct1 - ct0).count() / 5.0;

            // Also benchmark V2 Continuous-Batched C4 1-Graph Fused MTP-3 (B = 4, M = 16 verify!)
            int bslots[4] = {0, 1, 2, 3};
            BatchStepIn bin[4];
            BatchStepOut bout[4];
            for (int b = 0; b < 4; ++b) {
                if (b > 0) reset_slot(b);
                bin[b].next_tok = first_tok;
                bin[b].n_sync = 3;
                for (int k = 0; k < 3; ++k) bin[b].sync_toks[k] = t4[k];
                bin[b].kv_pos = L + 120;
                bin[b].mtp_pos = L + 90;
                bin[b].allow_shortlist = true;
            }
            step_mtp_batch(4, bslots, bin, bout); // capture B=4
            auto cb0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                for (int b = 0; b < 4; ++b) { bin[b].kv_pos = L + 124 + 4 * i; bin[b].mtp_pos = L + 94 + 4 * i; }
                step_mtp_batch(4, bslots, bin, bout);
            }
            auto cb1 = std::chrono::steady_clock::now();
            double g_c4_ms = std::chrono::duration<double, std::milli>(cb1 - cb0).count() / 5.0;
            for (int b = 1; b < 4; ++b) reset_slot(b);
            std::printf("\n  --- V2/V3 Continuous-Batched 1-Graph MTP (B=4 & B=8, M=16!) ---\n");
            std::printf("    g_batch_mtp3[4]  : %6.2f ms/round (4 x 2.5 tok/rd -> %.1f AGG tok/s!!)\n",
                        g_c4_ms, 10000.0 / g_c4_ms);

            // Benchmark V3 C8 Continuous-Batched 1-Graph MTP-1 (B = 8, M_ver = 16, M_sync = 16!)
            int bslots8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            BatchStepIn bin8[8];
            BatchStepOut bout8[8];
            for (int b = 0; b < 8; ++b) {
                if (b > 0) reset_slot(b);
                bin8[b].next_tok = first_tok;
                bin8[b].n_sync = 2;
                bin8[b].sync_toks[0] = t4[0];
                bin8[b].sync_toks[1] = t4[1];
                bin8[b].kv_pos = L + 180;
                bin8[b].mtp_pos = L + 140;
                bin8[b].allow_shortlist = true;
            }
            step_mtp_batch(8, bslots8, bin8, bout8); // capture B=8
            auto cb2 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                for (int b = 0; b < 8; ++b) { bin8[b].kv_pos = L + 182 + 2 * i; bin8[b].mtp_pos = L + 142 + 2 * i; }
                step_mtp_batch(8, bslots8, bin8, bout8);
            }
            auto cb3 = std::chrono::steady_clock::now();
            double g_c8_ms = std::chrono::duration<double, std::milli>(cb3 - cb2).count() / 5.0;
            for (int b = 1; b < 8; ++b) reset_slot(b);
            std::printf("    g_batch_mtp1[8]  : %6.2f ms/round (8 x 1.75 tok/rd -> %.1f AGG tok/s!!)\n",
                        g_c8_ms, 14000.0 / g_c8_ms);
        }
        // Benchmark V4 C16 Continuous-Batched 1-Graph M=16 Decode (B = 16, 1 exact tok/slot, zero speculative waste!)
        {
            int bslots16[16];
            int32_t btoks16[16];
            int bpos16[16];
            int32_t bargmax16[16] = {};
            for (int b = 0; b < 16; ++b) {
                bslots16[b] = b;
                btoks16[b] = first_tok;
                bpos16[b] = L + 220;
                if (b > 0) reset_slot(b);
            }
            step_m1_batch(16, bslots16, btoks16, bpos16, nullptr, nullptr, bargmax16, nullptr, nullptr, true); // capture B=16
            auto cb4 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                for (int b = 0; b < 16; ++b) bpos16[b] = L + 221 + i;
                step_m1_batch(16, bslots16, btoks16, bpos16, nullptr, nullptr, bargmax16, nullptr, nullptr, true);
            }
            auto cb5 = std::chrono::steady_clock::now();
            double g_c16_ms = std::chrono::duration<double, std::milli>(cb5 - cb4).count() / 5.0;
            for (int b = 1; b < 16; ++b) reset_slot(b);
            std::printf("    g_batch_m1[16]   : %6.2f ms/round (16 x 1.00 tok/rd -> %.1f AGG tok/s!!)\n",
                        g_c16_ms, 16000.0 / g_c16_ms);
        }
        // Benchmark V9 C32 Continuous-Batched 1-Graph M=32 Decode (B = 32, tests --w2-mlp768 directly!)
        if (kMaxBatchSlots >= 32) {
            int bslots32[32];
            int32_t btoks32[32];
            int bpos32[32];
            int32_t bargmax32[32] = {};
            for (int b = 0; b < 32; ++b) {
                bslots32[b] = b;
                btoks32[b] = first_tok;
                bpos32[b] = L + 240;
                if (b > 0) reset_slot(b);
            }
            step_m1_batch(32, bslots32, btoks32, bpos32, nullptr, nullptr, bargmax32, nullptr, nullptr, true); // capture B=32
            auto cb6 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                for (int b = 0; b < 32; ++b) bpos32[b] = L + 241 + i;
                step_m1_batch(32, bslots32, btoks32, bpos32, nullptr, nullptr, bargmax32, nullptr, nullptr, true);
            }
            auto cb7 = std::chrono::steady_clock::now();
            double g_c32_ms = std::chrono::duration<double, std::milli>(cb7 - cb6).count() / 5.0;
            for (int b = 1; b < 32; ++b) reset_slot(b);
            std::printf("    g_batch_m1[32]   : %6.2f ms/round (32 x 1.00 tok/rd -> %.1f AGG tok/s!!)\n",
                        g_c32_ms, 32000.0 / g_c32_ms);
        }
        std::printf("\n  --- Warm CUDA-Graph Wall Latency ---\n");
        std::printf("    g_trunk_m1       : %6.2f ms (%.2f tok/s single-tok)\n", g_m1_ms, 1000.0 / g_m1_ms);
        std::printf("    g_trunk_m4       : %6.2f ms\n", g_m4_ms);
        if (mtp_w_.loaded) {
            std::printf("    g_mtp_step1      : %6.2f ms\n", g_mtp1_ms);
            std::printf("    g_mtp_round_f3   : %6.2f ms/round (1-GRAPH MTP-3 -> %.1f tok/s @ 2.5 tok/rd!)\n",
                        g_fused_round_ms, 2500.0 / g_fused_round_ms);
            std::printf("    g_mtp_round_f4   : %6.2f ms/round (1-GRAPH MTP-4 -> %.1f tok/s @ 3.0 tok/rd!)\n",
                        g_fused_round4_ms, 3000.0 / g_fused_round4_ms);
            std::printf("    g_mtp_round_f5   : %6.2f ms/round (1-GRAPH MTP-5 -> %.1f tok/s @ 3.8 tok/rd!)\n",
                        g_fused_round5_ms, 3800.0 / g_fused_round5_ms);
            std::printf("    g_mtp_round_f6   : %6.2f ms/round (1-GRAPH MTP-6 -> %.1f tok/s @ 4.5 tok/rd!)\n",
                        g_fused_round6_ms, 4500.0 / g_fused_round6_ms);
            std::printf("    g_mtp_c1_tree5   : %6.2f ms/round (1-GRAPH 5-Node Tree -> %.1f tok/s @ 3.0 tok/rd!)\n",
                        g_tree5_ms, 3000.0 / g_tree5_ms);
            int32_t mv_out[5], mt_out[5];
            int m_used_tree = 0;
            step_mtp_morph_c1(0, t4, 3, first_tok, L + 310, L + 250, true, &m_used_tree, mv_out, mt_out); // capture Morph
            auto cm0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                step_mtp_morph_c1(0, t4, 3, first_tok, L + 315 + 5 * i, L + 255 + 5 * i, true, &m_used_tree, mv_out, mt_out);
            }
            auto cm1 = std::chrono::steady_clock::now();
            double g_morph_ms = std::chrono::duration<double, std::milli>(cm1 - cm0).count() / 5.0;
            std::printf("    g_mtp_c1_morph   : %6.2f ms/round (1-GRAPH IF/ELSE Chain4<->Tree5, used_tree=%d)\n",
                        g_morph_ms, m_used_tree);
            std::printf("    g_mtp_c1_tree6   : %6.2f ms/round (1-GRAPH 6-Node Tree -> %.1f tok/s @ 3.2 tok/rd!)\n",
                        g_tree6_ms, 3200.0 / g_tree6_ms);
        }
        if (dflash_w_.loaded) {
            std::printf("\n  --- DFlash 2 Native CUDA 13 Micro-Profile ---\n");
            reset_slot(0);
            prefill_slot(0, prompt_ids.data(), L, nullptr, nullptr, 0, true, 0);
            int32_t df_ver[kMaxVerifySlots] = {};
            int32_t df_tgt[kMaxVerifySlots] = {};
            const int b_sizes[4] = {6, 8, 12, 16};
            for (int bi = 0; bi < 4; ++bi) {
                const int B = b_sizes[bi];
                step_dflash_draft_c1(0, 100, L, B, 0.0f, 0ULL, true, df_ver); // warmup + capture
                step_trunk_verify_c1(0, df_ver, B, L, true, df_tgt);          // warmup + capture
                auto td0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) step_dflash_draft_c1(0, 100, L, B, 0.0f, 0ULL, true, df_ver);
                auto td1 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) step_trunk_verify_c1(0, df_ver, B, L, true, df_tgt);
                auto td2 = std::chrono::steady_clock::now();
                double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count() / 10.0;
                double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count() / 5.0;
                // Measure tap ingest for 4 tokens
                auto ti0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) dflash_ingest_taps_on_stream(d_dflash_taps_, 4, L);
                CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto ti1 = std::chrono::steady_clock::now();
                double i_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count() / 10.0;
                double tot_ms = d_ms + v_ms + i_ms;
                std::printf("    DFlash2 B=%2d : draft=%5.2f ms + verify=%5.2f ms + ingest4=%4.2f ms = %5.2f ms/rd (E=4.0->%5.1f, E=5.0->%5.1f, E=6.0->%5.1f tok/s)\n",
                            B, d_ms, v_ms, i_ms, tot_ms, 4000.0 / tot_ms, 5000.0 / tot_ms, 6000.0 / tot_ms);
            }
        }
    }
    CHONK_CUDA_CHECK(cudaEventDestroy(ev0));
    CHONK_CUDA_CHECK(cudaEventDestroy(ev1));
}

void NemoChonkEngine::run_profile_prefill(int T) {
    T = std::min(std::max(T, 16), std::min(effective_prefill_chunk(), opts_.max_seq_len));
    std::printf("\n=== spark.cu GB10 Prefill Chunk Breakdown (--profile-prefill T=%d) ===\n", T);
    reset_state();
    ensure_slot_pages(0, 0, T);
    ensure_hidden_capacity(T);
    ensure_scratch(T);
    ensure_gdp_chunk_ws(T);

    std::vector<int32_t> toks(T);
    for (int i = 0; i < T; ++i) toks[i] = 1000 + (i % 500);
    CHONK_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, toks.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    cudaEvent_t ev0, ev1;
    CHONK_CUDA_CHECK(cudaEventCreate(&ev0));
    CHONK_CUDA_CHECK(cudaEventCreate(&ev1));
    auto measure = [&](auto&& fn) -> double {
        CHONK_CUDA_CHECK(cudaEventRecord(ev0, stream_));
        fn();
        CHONK_CUDA_CHECK(cudaEventRecord(ev1, stream_));
        CHONK_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHONK_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms);
    };

    // Warm up cuBLAS once
    embedding_to_wide_streams_kernel<<<T, 256, 0, stream_>>>(d_tok_embeddings_, d_token_ids_, d_streams_, cfg_.dim, cfg_.wide_residual.num_residuals, T);
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    double t_gdp_proj = 0, t_gdp_rec = 0, t_dsa = 0, t_dense = 0;
    double t_moe_mxfp4 = 0, t_moe_shared = 0, t_moe_router_lat = 0, t_resid = 0;
    int dense_slot = 0;
    const float mf = cfg_.wide_residual.max_forget;

    auto prof_gdp = [&](int slot) {
        const auto& gw = gdp_w_[slot]; auto& gs = gdp_slots_[0][slot];
        const bool use_fp8_s = opts_.use_gdp_v8 && opts_.gdp_state_fp8 && (gdp_fp8_live_[0].s_fp8 != nullptr);
        for (int off = 0; off < T; off += 4096) {
            const int sub_T = std::min(4096, T - off);
            const __nv_bfloat16* x_sub = d_normed_ + static_cast<size_t>(off) * cfg_.dim;
            __nv_bfloat16* y_sub       = d_mix_out_ + static_cast<size_t>(off) * cfg_.dim;
            t_gdp_proj += measure([&]() { run_linear(gw.wqkv_gate, x_sub, d_gdp_qkvz_, sub_T); run_linear(gw.w_decay_beta, x_sub, d_gdp_ab_, sub_T); });
            t_gdp_rec  += measure([&]() {
                if (use_fp8_s) {
                    uint8_t* s8 = gdp_fp8_live_[0].layer_fp8(slot);
                    __half*  sc = gdp_fp8_live_[0].layer_scale(slot);
                    CHONK_CUDA_CHECK(launch_convert_gdp_state_fp8_to_fp32(s8, sc, d_gdp_S_prefill_tmp_, stream_));
                    CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                        d_gdp_qkvz_, d_gdp_ab_,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        d_gdp_S_prefill_tmp_, gs.conv_q, gs.conv_k, gs.conv_v, d_gdp_y_, sub_T, opts_.enable_pdl, stream_, 18432, 96));
                    CHONK_CUDA_CHECK(launch_convert_gdp_state_fp32_to_fp8(d_gdp_S_prefill_tmp_, s8, sc, stream_));
                } else if (opts_.use_gdp_v8) {
                    CHONK_CUDA_CHECK(launch_gdp_prefill_96cta_wy(
                        d_gdp_qkvz_, d_gdp_ab_,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        gs.S, gs.conv_q, gs.conv_k, gs.conv_v, d_gdp_y_, sub_T, opts_.enable_pdl, stream_, 18432, 96));
                } else {
                    ensure_gdp_chunk_ws(sub_T);
                    const auto& ws = *static_cast<GdpChunkWorkspace*>(gdp_chunk_ws_);
                    launch_gdp_chunk_wy_prefill_v2(
                        d_gdp_qkvz_, d_gdp_ab_,
                        gw.q_conv1d, gw.k_conv1d, gw.v_conv1d, gw.A_log, gw.dt_bias, gw.o_norm,
                        gs.S, gs.conv_q, gs.conv_k, gs.conv_v, ws, d_gdp_y_, sub_T, stream_);
                }
            });
            t_gdp_proj += measure([&]() { run_linear(gw.wo, d_gdp_y_, y_sub, sub_T); });
        }
    };

    auto prof_moe = [&](const ShortcutMoeWeights& mw) {
        const int K_lat = cfg_.moe.expert_latent_dim, N_mid = cfg_.moe.expert_hidden_dim, TOP_K = cfg_.moe.num_experts_per_tok;
        t_moe_router_lat += measure([&]() {
            run_linear_f32(mw.gate, d_sc_normed_, d_router_logits_, T);
            moe_router_topk10_score_space_kernel<<<T, 256, 0, stream_>>>(
                d_router_logits_, mw.router_biases, d_topk_ids_, d_topk_w_, cfg_.moe.routed_scale, cfg_.moe.num_experts, TOP_K, T);
            run_linear(mw.down_proj, d_sc_normed_, d_lat_in_bf16_, T);
        });
        bool pf_norm_done = false;
        t_moe_mxfp4 += measure([&]() {
            if (mw.has_w2_col && mw.exp_w1_slab != nullptr && mw.exp_s1_slab != nullptr &&
                d_moe_pf_tiles_v8_ != nullptr && d_moe_pf_num_tiles_v8_ != nullptr) {
                ensure_prefill_s2_col_tmp();
                const int E = cfg_.moe.num_experts;
                const int max_tiles = E + (T * TOP_K + 127) / 128;
                auto* d_tiles = static_cast<MoeTileMetaV8*>(d_moe_pf_tiles_v8_);
                launch_moe_build_tiles_v8(
                    d_topk_ids_, d_topk_w_, d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_weights_,
                    d_tiles, d_moe_pf_num_tiles_v8_, T, TOP_K, E, 128, stream_);
                const bool use_2term = (T < 1024) && (d_moe_a_fp4_lo_ != nullptr) && (d_moe_sa_lo_ != nullptr);
                if (use_2term) {
                    launch_quant_bf16_to_mxfp4_2term_v8(
                        d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_a_fp4_lo_, d_moe_sa_lo_, T, K_lat, stream_);
                } else {
                    launch_quant_bf16_to_mxfp4_v8(d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, T, K_lat, stream_);
                }
                if (d_moe_pf_k128_mask_ != nullptr) {
                    CHONK_CUDA_CHECK(cudaMemsetAsync(d_moe_pf_k128_mask_, 0, static_cast<size_t>(max_tiles) * sizeof(uint32_t), stream_));
                }
                if (mw.s1_s2_slab != nullptr) {
                    launch_moe_prefill_w1_omma_v9_s2(
                        mw.exp_w1_slab, mw.s1_s2_slab, mw.exp_s1_slab, d_tiles, d_moe_pf_num_tiles_v8_,
                        d_moe_pf_toks_, d_moe_pf_weights_, d_moe_a_fp8_, d_moe_sa_,
                        use_2term ? d_moe_a_fp4_lo_ : nullptr, use_2term ? d_moe_sa_lo_ : nullptr,
                        d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                        E, N_mid, K_lat, max_tiles, cfg_.squared_relu_tanh_clamp_scale, false, stream_);
                } else {
                    launch_moe_prefill_w1_omma_v8(
                        mw.exp_w1_slab, mw.exp_s1_slab, d_tiles, d_moe_pf_num_tiles_v8_,
                        d_moe_pf_toks_, d_moe_pf_weights_, d_moe_a_fp8_, d_moe_sa_,
                        use_2term ? d_moe_a_fp4_lo_ : nullptr, use_2term ? d_moe_sa_lo_ : nullptr,
                        d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                        E, N_mid, K_lat, max_tiles, cfg_.squared_relu_tanh_clamp_scale, false, stream_);
                }
                CHONK_CUDA_CHECK(cudaMemsetAsync(d_lat_out_f32_, 0, static_cast<size_t>(T) * K_lat * sizeof(float), stream_));
                launch_moe_prefill_w2_col_omma_v9_s2(
                    mw.exp_w2_slab, make_s2_col_s2_view(mw.s2_col_s2), d_tiles, d_moe_pf_num_tiles_v8_,
                    d_moe_pf_toks_, d_moe_pf_weights_, d_moe_h_fp8_, d_moe_sh_, d_moe_pf_k128_mask_,
                    d_lat_out_f32_, E, K_lat, N_mid, max_tiles, stream_);
            } else if (mw.d_w1_ptrs != nullptr) {
                // (launch_moe_sm121_prefill already memsets d_lat_out_f32_ internally!)
                launch_moe_sm121_prefill(
                    mw.d_w1_ptrs, mw.d_s1_ptrs, mw.d_w2_ptrs, mw.d_s2_ptrs,
                    d_topk_ids_, d_topk_w_, d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_slots_, d_moe_pf_weights_,
                    d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_h_fp8_, d_moe_sh_,
                    d_lat_out_f32_, T, cfg_.moe.num_experts, TOP_K, N_mid, K_lat,
                    opts_.use_w4a4_moe_prefill, stream_);
            } else if (mw.d_wht64_w1_mag_ptrs != nullptr) {
                MoeWht64LayerPtrs wp{
                    mw.d_wht64_w1_mag_ptrs, mw.d_wht64_w1_sgn_ptrs, mw.d_wht64_s1_ptrs,
                    mw.d_wht64_w2_mag_ptrs, mw.d_wht64_w2_sgn_ptrs, mw.d_wht64_s2_ptrs,
                    mw.wht64_has_any_q3
                };
                MoeWht64Scratch wsc{
                    d_lat_in_h_, d_moe_h_mid_h_, d_moe_w2_tmp_,
                    d_moe_num_unique_, d_moe_unique_exp_, d_moe_unique_mask_, d_moe_unique_slot_, d_moe_unique_rw_,
                    d_moe_u_cnt_, d_moe_u_toks_, d_moe_u_slots_, d_moe_u_rws_
                };
                for (int off = 0; off < T; off += 16) {
                    const int chunk = std::min(16, T - off);
                    const bool cn = launch_moe_wht64_q2nl_layer(
                        wp, wsc,
                        d_topk_ids_ + static_cast<size_t>(off) * TOP_K,
                        d_topk_w_ + static_cast<size_t>(off) * TOP_K,
                        d_lat_in_bf16_ + static_cast<size_t>(off) * K_lat,
                        mw.latent_norm,
                        d_lat_normed_ + static_cast<size_t>(off) * K_lat,
                        d_lat_out_f32_ + static_cast<size_t>(off) * K_lat,
                        chunk, N_mid, K_lat, cfg_.norm_eps, stream_);
                    if (!cn) {
                        f32_to_rmsnorm_bf16_kernel<<<chunk, 192, 0, stream_>>>(
                            d_lat_out_f32_ + static_cast<size_t>(off) * K_lat,
                            mw.latent_norm,
                            d_lat_normed_ + static_cast<size_t>(off) * K_lat,
                            K_lat, cfg_.norm_eps, chunk);
                    }
                }
                pf_norm_done = true;
            }
        });
        t_moe_router_lat += measure([&]() {
            if (!pf_norm_done) {
                f32_to_rmsnorm_bf16_kernel<<<T, 192, 0, stream_>>>(
                    d_lat_out_f32_, mw.latent_norm, d_lat_normed_, K_lat, cfg_.norm_eps, T);
            }
            run_linear(mw.up_proj, d_lat_normed_, d_routed_out_, T);
        });
        t_moe_shared += measure([&]() {
            run_ffn_pair(mw.shared_w1, mw.shared_w2, d_normed_, d_ffn_mid_, d_ffn_out_, T);
        });
    };

    const int wr_tpb = (cfg_.dim == 3072) ? 384 : 256;
    for (const auto& b : cfg_.blocks) {
        if (b.kind == BlockKind::GDP) {
            const auto& gw = gdp_w_[b.gdp_slot];
            t_resid += measure([&]() { wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            prof_gdp(b.gdp_slot);
            t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, mf, cfg_.dim, T); });
        } else if (b.kind == BlockKind::DENSE_MLP) {
            const auto& df = dense_w_[dense_slot++];
            t_resid += measure([&]() { wide_residual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, df.conn.read_logit, df.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            t_dense += measure([&]() { run_ffn_pair(df.w1, df.w2, d_normed_, d_ffn_mid_, d_ffn_out_, T); });
            t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_ffn_out_, nullptr, df.conn.write_logit, df.conn.retention_logit, mf, cfg_.dim, T); });
        } else if (b.kind == BlockKind::SHORTCUT_MOE_DSA) {
            const auto& dw = dsa_w_[b.dsa_slot]; const auto& mw = moe_w_[b.moe_slot];
            t_resid += measure([&]() { wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_, dw.conn.read_logit, dw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            t_dsa   += measure([&]() { run_dsa(dw, dsa_state_[b.dsa_slot], d_normed_, d_mix_out_, T, 0, 0); });
            t_resid += measure([&]() { wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_mix_out_, nullptr, dw.conn.write_logit, dw.conn.retention_logit, mf, mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            prof_moe(mw);
            t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_routed_out_, d_ffn_out_, mw.ffn_conn.write_logit, mw.ffn_conn.retention_logit, mf, cfg_.dim, T); });
        } else if (b.kind == BlockKind::SHORTCUT_MOE_GDP) {
            const auto& gw = gdp_w_[b.gdp_slot]; const auto& mw = moe_w_[b.moe_slot];
            t_resid += measure([&]() { wide_residual_dual_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, mw.shortcut_read_logit, mw.shortcut_pre_norm, d_sc_normed_, gw.conn.read_logit, gw.attention_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            prof_gdp(b.gdp_slot);
            t_resid += measure([&]() { wide_residual_write_and_read_rmsnorm_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_mix_out_, nullptr, gw.conn.write_logit, gw.conn.retention_logit, mf, mw.ffn_conn.read_logit, mw.ffn_norm, d_normed_, cfg_.dim, cfg_.norm_eps, T); });
            prof_moe(mw);
            t_resid += measure([&]() { wide_residual_write_bf16_kernel<<<T, wr_tpb, 0, stream_>>>(d_streams_, d_routed_out_, d_ffn_out_, mw.ffn_conn.write_logit, mw.ffn_conn.retention_logit, mf, cfg_.dim, T); });
        }
    }
    double tot = t_gdp_proj + t_gdp_rec + t_dsa + t_dense + t_moe_mxfp4 + t_moe_shared + t_moe_router_lat + t_resid;
    std::printf("  Total Prefill T=%d: %.2f ms -> %.1f tok/s\n", T, tot, T / (tot / 1e3));
    std::printf("    32x GDP Projections (cuBLAS)  : %7.2f ms (%4.1f%%)\n", t_gdp_proj, 100.0 * t_gdp_proj / tot);
    std::printf("    32x GDP Chunk-WY Recurrence   : %7.2f ms (%4.1f%%)\n", t_gdp_rec, 100.0 * t_gdp_rec / tot);
    std::printf("     8x DSA (cuBLAS+Idx+MQA)      : %7.2f ms (%4.1f%%)\n", t_dsa, 100.0 * t_dsa / tot);
    std::printf("     4x Dense MLP (cuBLAS)        : %7.2f ms (%4.1f%%)\n", t_dense, 100.0 * t_dense / tot);
    std::printf("    28x MoE SM121a W4A8 MMA       : %7.2f ms (%4.1f%%)\n", t_moe_mxfp4, 100.0 * t_moe_mxfp4 / tot);
    std::printf("    28x MoE Shared (cuBLAS)       : %7.2f ms (%4.1f%%)\n", t_moe_shared, 100.0 * t_moe_shared / tot);
    std::printf("    28x MoE Router + Latent       : %7.2f ms (%4.1f%%)\n", t_moe_router_lat, 100.0 * t_moe_router_lat / tot);
    std::printf("    40x WideResid + Norms         : %7.2f ms (%4.1f%%)\n", t_resid, 100.0 * t_resid / tot);

    // Also measure true end-to-end prefill_slot() wall-clock (includes Dual-Stream GDP||MoE overlap!)
    reset_state();
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto wall0 = std::chrono::steady_clock::now();
    prefill_slot(0, toks.data(), T, nullptr, nullptr, 0, true, 0);
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto wall1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    std::printf("  End-to-End Overlapped Prefill T=%d: %.2f ms -> %.1f tok/s (dual-stream gain: %+.1f%%)\n",
                T, wall_ms, T / (wall_ms / 1e3), 100.0 * (tot - wall_ms) / tot);

    CHONK_CUDA_CHECK(cudaEventDestroy(ev0));
    CHONK_CUDA_CHECK(cudaEventDestroy(ev1));
}

int32_t NemoChonkEngine::argmax_logits_row(int row_idx) {
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, sizeof(uint64_t), stream_));
    argmax_f32_kernel<<<256, 256, 0, stream_>>>(
        d_logits_ + static_cast<size_t>(row_idx) * cfg_.vocab_size, cfg_.vocab_size, d_cs_best_);
    uint64_t h_best = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_best, d_cs_best_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return cfg_.vocab_size - 1 - static_cast<int32_t>(h_best & 0xFFFFFFFFULL);
}

int32_t NemoChonkEngine::argmax_cauchy_schwarz_hidden(const __nv_bfloat16* d_hidden_row) {
    if (d_lm_head_seg_norms_ == nullptr) {
        run_linear_f32(w_lm_head_, d_hidden_row, d_logits_, 1);
        return argmax_last_logits();
    }
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, sizeof(uint64_t), stream_));
    compute_h_seg_norms_kernel<<<16, 32, 0, stream_>>>(d_hidden_row, d_h_seg_norms_);
    lm_head_cauchy_schwarz_bf16_kernel<<<(cfg_.vocab_size + 3) / 4, 128, 0, stream_>>>(
        w_lm_head_.w_bf16, d_lm_head_seg_norms_, d_hidden_row, d_h_seg_norms_,
        d_cs_best_, nullptr, cfg_.vocab_size, 4096);
    uint64_t h_best = 0;
    CHONK_CUDA_CHECK(cudaMemcpyAsync(&h_best, d_cs_best_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return cfg_.vocab_size - 1 - static_cast<int32_t>(h_best & 0xFFFFFFFFULL);
}

void NemoChonkEngine::argmax_cauchy_schwarz_m4(const __nv_bfloat16* d_hidden_4rows, int32_t out_argmax[4]) {
    if (d_lm_head_seg_norms_ == nullptr) {
        run_linear_f32(w_lm_head_, d_hidden_4rows, d_logits_, 4);
        for (int i = 0; i < 4; ++i) out_argmax[i] = argmax_logits_row(i);
        return;
    }
    CHONK_CUDA_CHECK(cudaMemsetAsync(d_cs_best_, 0, 4 * sizeof(uint64_t), stream_));
    compute_h_seg_norms_batch_kernel<<<dim3(16, 4), 32, 0, stream_>>>(d_hidden_4rows, d_h_seg_norms_, 4);
    lm_head_cauchy_schwarz_bf16_m4_kernel<<<(cfg_.vocab_size + 3) / 4, 128, 0, stream_>>>(
        w_lm_head_.w_bf16, d_lm_head_seg_norms_, d_hidden_4rows, d_h_seg_norms_,
        d_cs_best_, nullptr, cfg_.vocab_size, 4096);
    uint64_t h_best[4] = {};
    CHONK_CUDA_CHECK(cudaMemcpyAsync(h_best, d_cs_best_, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int i = 0; i < 4; ++i) {
        out_argmax[i] = cfg_.vocab_size - 1 - static_cast<int32_t>(h_best[i] & 0xFFFFFFFFULL);
    }
}

void NemoChonkEngine::copy_last_logits_to_host(std::vector<float>& out) {
    out.resize(cfg_.vocab_size);
    CHONK_CUDA_CHECK(cudaMemcpyAsync(out.data(), d_logits_, static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void NemoChonkEngine::load_nonmoe_wht64_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open nonmoe_wht64_file: " + path);
    char magic[4] = {};
    uint32_t version = 0, num_tensors = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(&num_tensors), sizeof(uint32_t));
    if (std::memcmp(magic, "SNM1", 4) != 0 || version != 1) {
        throw std::runtime_error("Invalid SNM1 header in " + path);
    }

    auto resolve_lw = [&](const std::string& name) -> LinearWeight* {
        // Format: "<family>.<idx>.<field>"
        size_t p1 = name.find('.');
        if (p1 == std::string::npos) return nullptr;
        size_t p2 = name.find('.', p1 + 1);
        if (p2 == std::string::npos) return nullptr;
        std::string fam = name.substr(0, p1);
        int idx = std::stoi(name.substr(p1 + 1, p2 - p1 - 1));
        std::string fld = name.substr(p2 + 1);
        if (fam == "gdp" && idx >= 0 && idx < static_cast<int>(gdp_w_.size())) {
            if (fld == "wqkv_gate") return &gdp_w_[idx].wqkv_gate;
            if (fld == "wo") return &gdp_w_[idx].wo;
        } else if (fam == "dsa" && idx >= 0 && idx < static_cast<int>(dsa_w_.size())) {
            if (fld == "wqkv") return &dsa_w_[idx].wqkv;
            if (fld == "wo") return &dsa_w_[idx].wo;
        } else if (fam == "shared" && idx >= 0 && idx < static_cast<int>(moe_w_.size())) {
            if (fld == "w1") return &moe_w_[idx].shared_w1;
            if (fld == "w2") return &moe_w_[idx].shared_w2;
        } else if (fam == "latent" && idx >= 0 && idx < static_cast<int>(moe_w_.size())) {
            if (fld == "down") return &moe_w_[idx].down_proj;
            if (fld == "up") return &moe_w_[idx].up_proj;
        } else if (fam == "dense" && idx >= 0 && idx < static_cast<int>(dense_w_.size())) {
            if (fld == "w1") return &dense_w_[idx].w1;
            if (fld == "w2") return &dense_w_[idx].w2;
        }
        return nullptr;
    };

    int loaded_cnt = 0, q2_cnt = 0, q3_cnt = 0;
    size_t total_bytes = 0;
    std::vector<uint8_t> h_buf;
    for (uint32_t t = 0; t < num_tensors; ++t) {
        uint32_t nlen = 0, is_q3 = 0, out_d = 0, in_d = 0;
        ifs.read(reinterpret_cast<char*>(&nlen), sizeof(uint32_t));
        std::string name(nlen, '\0');
        ifs.read(&name[0], nlen);
        ifs.read(reinterpret_cast<char*>(&is_q3), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&out_d), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&in_d), sizeof(uint32_t));

        const size_t n_elem = static_cast<size_t>(out_d) * in_d;
        const size_t mag_b = n_elem / 4;
        const size_t sgn_b = is_q3 ? (n_elem / 8) : 0;
        const size_t scl_b = (n_elem / 64) * sizeof(uint16_t);

        LinearWeight* lw = resolve_lw(name);
        if (!lw || lw->out_dim != static_cast<int>(out_d) || lw->in_dim != static_cast<int>(in_d)) {
            ifs.seekg(static_cast<std::streamoff>(mag_b + sgn_b + scl_b), std::ios::cur);
            continue;
        }

        free_linear(*lw);
        lw->out_dim = static_cast<int>(out_d);
        lw->in_dim = static_cast<int>(in_d);
        lw->dtype = is_q3 ? WeightDType::Q3NL : WeightDType::Q2NL;
        lw->qnl_mag = static_cast<uint8_t*>(gpu_alloc(mag_b));
        h_buf.resize(mag_b);
        ifs.read(reinterpret_cast<char*>(h_buf.data()), static_cast<std::streamsize>(mag_b));
        CHONK_CUDA_CHECK(cudaMemcpy(lw->qnl_mag, h_buf.data(), mag_b, cudaMemcpyHostToDevice));
        if (is_q3) {
            lw->qnl_sgn = static_cast<uint8_t*>(gpu_alloc(sgn_b));
            h_buf.resize(sgn_b);
            ifs.read(reinterpret_cast<char*>(h_buf.data()), static_cast<std::streamsize>(sgn_b));
            CHONK_CUDA_CHECK(cudaMemcpy(lw->qnl_sgn, h_buf.data(), sgn_b, cudaMemcpyHostToDevice));
            ++q3_cnt;
        } else {
            lw->qnl_sgn = nullptr;
            ++q2_cnt;
        }
        lw->qnl_scale = static_cast<__half*>(gpu_alloc(scl_b));
        h_buf.resize(scl_b);
        ifs.read(reinterpret_cast<char*>(h_buf.data()), static_cast<std::streamsize>(scl_b));
        CHONK_CUDA_CHECK(cudaMemcpy(lw->qnl_scale, h_buf.data(), scl_b, cudaMemcpyHostToDevice));
        total_bytes += mag_b + sgn_b + scl_b;
        ++loaded_cnt;
    }
    if (opts_.verbose) {
        std::printf("  [WHT-64 Non-MoE LDLQ] Loaded %d/%u tensors from %s (Q2_NL=%d, Q3_NL=%d | %.2f GiB VRAM)\n",
                    loaded_cnt, num_tensors, path.c_str(), q2_cnt, q3_cnt,
                    static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
}

void NemoChonkEngine::eval_kl_decode_path(
    const std::vector<std::vector<int32_t>>& seqs,
    const std::vector<std::string>& names,
    const std::string& ref_logp_path,
    bool write_ref) {

    const int V = cfg_.vocab_size;
    std::ofstream ofs;
    std::ifstream ifs;
    if (write_ref) {
        ofs.open(ref_logp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Cannot open ref_logp for write: " + ref_logp_path);
    } else {
        ifs.open(ref_logp_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ref_logp for read: " + ref_logp_path);
    }

    std::vector<float> h_logits(static_cast<size_t>(4) * V);
    std::vector<float> h_logp(V);
    std::vector<float> h_ref_logp(write_ref ? 0 : V);

    double tot_nll = 0.0, tot_ref_nll = 0.0;
    double tot_kl = 0.0, tot_rev_kl = 0.0;
    int64_t tot_toks = 0, tot_top1 = 0, tot_top5 = 0;
    std::vector<double> all_kls;

    std::printf("\n=== Exact Full-Vocab (%d) Decode-Path (M<=4) KL & Perplexity Audit (%s) ===\n",
                V, write_ref ? "WRITE REF" : "COMPARE VS REF");

    for (size_t s = 0; s < seqs.size(); ++s) {
        const auto& seq = seqs[s];
        const int L = static_cast<int>(seq.size());
        if (L < 2) continue;
        const std::string sname = (s < names.size() && !names[s].empty()) ? names[s] : ("seq_" + std::to_string(s));

        reset_slot(0);
        double seq_nll = 0.0, seq_ref_nll = 0.0, seq_kl = 0.0, seq_rev_kl = 0.0;
        int64_t seq_toks = 0, seq_top1 = 0, seq_top5 = 0;

        int pos = 0;
        while (pos < L - 1) {
            const int chunk = std::min(4, (L - 1) - pos);
            ensure_slot_pages(0, pos, pos + chunk);
            ensure_scratch(chunk);
            ensure_hidden_capacity(chunk);

            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                d_token_ids_, seq.data() + pos,
                static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_trunk_body_on_stream(chunk, pos, 0, nullptr, false, nullptr);
            run_linear_f32(w_lm_head_, d_final_hidden_, d_logits_, chunk);
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                h_logits.data(), d_logits_,
                static_cast<size_t>(chunk) * V * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

            for (int r = 0; r < chunk; ++r) {
                const float* row = h_logits.data() + static_cast<size_t>(r) * V;
                const int32_t tgt = seq[pos + r + 1];

                double max_z = -1e30;
                int32_t top1_q = 0;
                for (int v = 0; v < V; ++v) {
                    if (row[v] > max_z) { max_z = row[v]; top1_q = v; }
                }
                double sum_e = 0.0;
                for (int v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(row[v]) - max_z);
                const double lse = max_z + std::log(sum_e);
                for (int v = 0; v < V; ++v) h_logp[v] = static_cast<float>(static_cast<double>(row[v]) - lse);

                const double nll_q = -static_cast<double>(h_logp[tgt]);
                seq_nll += nll_q;
                seq_toks += 1;

                if (write_ref) {
                    ofs.write(reinterpret_cast<const char*>(h_logp.data()), static_cast<std::streamsize>(V) * sizeof(float));
                } else {
                    ifs.read(reinterpret_cast<char*>(h_ref_logp.data()), static_cast<std::streamsize>(V) * sizeof(float));
                    if (!ifs) throw std::runtime_error("Unexpected EOF reading ref_logp: " + ref_logp_path);

                    const double nll_r = -static_cast<double>(h_ref_logp[tgt]);
                    seq_ref_nll += nll_r;

                    int32_t top1_r = 0;
                    float best_r = -1e30f;
                    double kl_fwd = 0.0, kl_rev = 0.0;
                    for (int v = 0; v < V; ++v) {
                        const double lr = static_cast<double>(h_ref_logp[v]);
                        const double lq = static_cast<double>(h_logp[v]);
                        if (h_ref_logp[v] > best_r) { best_r = h_ref_logp[v]; top1_r = v; }
                        const double pr = std::exp(lr);
                        const double pq = std::exp(lq);
                        kl_fwd += pr * (lr - lq);
                        kl_rev += pq * (lq - lr);
                    }
                    if (kl_fwd < 0.0) kl_fwd = 0.0;
                    if (kl_rev < 0.0) kl_rev = 0.0;
                    seq_kl += kl_fwd;
                    seq_rev_kl += kl_rev;
                    all_kls.push_back(kl_fwd);

                    if (top1_q == top1_r) seq_top1 += 1;
                    // Check if top1_r is in top-5 of h_logp
                    const float ref_win_lq = h_logp[top1_r];
                    int better = 0;
                    for (int v = 0; v < V; ++v) {
                        if (h_logp[v] > ref_win_lq) {
                            if (++better >= 5) break;
                        }
                    }
                    if (better < 5) seq_top5 += 1;
                }
            }
            pos += chunk;
        }

        tot_nll += seq_nll;
        tot_ref_nll += seq_ref_nll;
        tot_kl += seq_kl;
        tot_rev_kl += seq_rev_kl;
        tot_toks += seq_toks;
        tot_top1 += seq_top1;
        tot_top5 += seq_top5;

        const double ppl_q = std::exp(seq_nll / std::max<int64_t>(1, seq_toks));
        if (write_ref) {
            std::printf("  [%-20s] n=%4lld | Ref PPL=%7.4f (NLL=%.5f)\n",
                        sname.c_str(), (long long)seq_toks, ppl_q, seq_nll / seq_toks);
        } else {
            const double ppl_r = std::exp(seq_ref_nll / std::max<int64_t>(1, seq_toks));
            std::printf("  [%-20s] n=%4lld | RefPPL=%7.4f -> EvalPPL=%7.4f (%+6.3f%%) | KL=%.5f | RevKL=%.5f | Top1=%5.2f%% | Top5=%5.2f%%\n",
                        sname.c_str(), (long long)seq_toks, ppl_r, ppl_q, 100.0 * (ppl_q - ppl_r) / ppl_r,
                        seq_kl / seq_toks, seq_rev_kl / seq_toks,
                        100.0 * seq_top1 / seq_toks, 100.0 * seq_top5 / seq_toks);
        }
        std::fflush(stdout);
    }

    const double ov_ppl_q = std::exp(tot_nll / std::max<int64_t>(1, tot_toks));
    if (write_ref) {
        std::printf("  [OVERALL             ] n=%4lld | Ref PPL=%7.4f (NLL=%.5f) | saved -> %s\n",
                    (long long)tot_toks, ov_ppl_q, tot_nll / std::max<int64_t>(1, tot_toks), ref_logp_path.c_str());
    } else {
        const double ov_ppl_r = std::exp(tot_ref_nll / std::max<int64_t>(1, tot_toks));
        std::sort(all_kls.begin(), all_kls.end());
        double med_kl = all_kls.empty() ? 0.0 : all_kls[all_kls.size() / 2];
        double p95_kl = all_kls.empty() ? 0.0 : all_kls[static_cast<size_t>(all_kls.size() * 0.95)];
        std::printf("  [OVERALL             ] n=%4lld | RefPPL=%7.4f -> EvalPPL=%7.4f (%+6.3f%%) | MeanKL=%.5f (Med=%.5f, P95=%.5f) | RevKL=%.5f | Top1=%5.2f%% | Top5=%5.2f%%\n",
                    (long long)tot_toks, ov_ppl_r, ov_ppl_q, 100.0 * (ov_ppl_q - ov_ppl_r) / ov_ppl_r,
                    tot_kl / tot_toks, med_kl, p95_kl, tot_rev_kl / tot_toks,
                    100.0 * tot_top1 / tot_toks, 100.0 * tot_top5 / tot_toks);
    }
}

// ============================================================================
// V7 3-Tap EAGLE-3 Teacher Dataset Dumper (`--dump-teacher-3tap`)
//   Input : CHTK0001 tokens.bin (32B header + int32[n_seqs][seq_len])
//   Output: CHE30002 out_3tap.bin (64B header + n_seqs records):
//     Header (64B, little-endian, <8sIIIIIII28s):
//       [0..7]   magic[8]     = "CHE30002"
//       [8..11]  uint32_t n_seqs
//       [12..15] uint32_t seq_len
//       [16..19] uint32_t hidden_dim   (3072)
//       [20..23] uint32_t n_taps       (3)
//       [24..27] uint32_t topk         (16)
//       [28..31] uint32_t vocab_size   (262144)
//       [32..35] uint32_t hidden_dtype (0 = BF16 raw uint16 bits)
//       [36..63] uint8_t  reserved[28] (zeros)
//     Per-sequence record:
//       tokens      [seq_len]          int32_t
//       taps        [seq_len, 3, 3072] uint16_t (BF16: h_0=unit-RMSNorm(B2->B3), h_1=unit-RMSNorm(B20->B21), h_2=d_final_hidden_)
//       topk_ids    [seq_len, 16]      int32_t  (exact FP32 trunk LM head top-16, desc)
//       topk_logits [seq_len, 16]      float32  (exact FP32 trunk LM head top-16, desc)
// ============================================================================
void NemoChonkEngine::dump_teacher_3tap(
    const std::string& tokens_bin_path,
    const std::string& out_3tap_path) {

    struct TokensHeader {
        char     magic[8];
        uint32_t num_seqs;
        uint32_t seq_len;
        uint32_t vocab_size;
        uint32_t flags;
        uint64_t reserved;
    };
    static_assert(sizeof(TokensHeader) == 32, "CHTK0001 header must be 32 bytes");

    struct Teacher3TapHeader {
        char     magic[8];
        uint32_t n_seqs;
        uint32_t seq_len;
        uint32_t hidden_dim;
        uint32_t n_taps;
        uint32_t topk;
        uint32_t vocab_size;
        uint32_t hidden_dtype;
        uint8_t  reserved[28];
    };
    static_assert(sizeof(Teacher3TapHeader) == 64, "CHE30002 header must be 64 bytes");

    std::ifstream ifs(tokens_bin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("dump_teacher_3tap: cannot open " + tokens_bin_path);
    TokensHeader th{};
    ifs.read(reinterpret_cast<char*>(&th), sizeof(th));
    if (!ifs || std::memcmp(th.magic, "CHTK0001", 8) != 0) {
        throw std::runtime_error("dump_teacher_3tap: invalid CHTK0001 magic in " + tokens_bin_path);
    }
    if (th.num_seqs == 0 || th.seq_len == 0) {
        throw std::runtime_error("dump_teacher_3tap: empty tokens.bin");
    }
    if (static_cast<int>(th.seq_len) > opts_.max_seq_len) {
        throw std::runtime_error("dump_teacher_3tap: seq_len (" + std::to_string(th.seq_len) +
                                 ") exceeds max_seq_len (" + std::to_string(opts_.max_seq_len) + ")");
    }

    const uint32_t n_seqs = th.num_seqs;
    const uint32_t seq_len = th.seq_len;
    const uint32_t D = static_cast<uint32_t>(cfg_.dim);
    const uint32_t V = static_cast<uint32_t>(cfg_.vocab_size);
    constexpr uint32_t kNTaps = 3;
    constexpr uint32_t kTopK = 16;

    std::vector<int32_t> all_tokens(static_cast<size_t>(n_seqs) * seq_len);
    ifs.read(reinterpret_cast<char*>(all_tokens.data()),
             static_cast<std::streamsize>(all_tokens.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("dump_teacher_3tap: truncated token payload in " + tokens_bin_path);
    ifs.close();

    std::ofstream ofs(out_3tap_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("dump_teacher_3tap: cannot open output " + out_3tap_path);

    Teacher3TapHeader oh{};
    std::memcpy(oh.magic, "CHE30002", 8);
    oh.n_seqs       = n_seqs;
    oh.seq_len      = seq_len;
    oh.hidden_dim   = D;
    oh.n_taps       = kNTaps;
    oh.topk         = kTopK;
    oh.vocab_size   = V;
    oh.hidden_dtype = 0; // BF16
    std::memset(oh.reserved, 0, sizeof(oh.reserved));
    ofs.write(reinterpret_cast<const char*>(&oh), sizeof(oh));
    if (!ofs) throw std::runtime_error("dump_teacher_3tap: failed writing CHE30002 header");

    const size_t taps_elems = static_cast<size_t>(seq_len) * kNTaps * D;
    const size_t topk_elems = static_cast<size_t>(seq_len) * kTopK;
    const size_t rec_stride = static_cast<size_t>(seq_len) * sizeof(int32_t) +
                              taps_elems * sizeof(uint16_t) +
                              topk_elems * (sizeof(int32_t) + sizeof(float));

    std::printf("\n=== spark.cu v7 --dump-teacher-3tap (CHE30002) ===\n"
                "  Input : %s (n_seqs=%u, seq_len=%u, total=%zu tok)\n"
                "  Output: %s (taps={%d,%d,%d}, topk=%u, vocab=%u, stride=%zu B -> %.2f GiB)\n"
                "  LMHead: dtype=%d (exact FP32 logits, zero shortlist truncation!)\n",
                tokens_bin_path.c_str(), n_seqs, seq_len, static_cast<size_t>(n_seqs) * seq_len,
                out_3tap_path.c_str(), kEagle3Taps[0], kEagle3Taps[1], kEagle3Taps[2],
                kTopK, V, rec_stride,
                static_cast<double>(sizeof(oh) + static_cast<size_t>(n_seqs) * rec_stride) / (1024.0 * 1024.0 * 1024.0),
                static_cast<int>(w_lm_head_.dtype));
    std::fflush(stdout);

    const bool prev_cap = eagle3_capture_taps_;
    eagle3_capture_taps_ = true;
    ensure_hidden_capacity(static_cast<int>(seq_len));
    ensure_scratch(static_cast<int>(seq_len));

    const bool use_cublas_bf16_lm = (w_lm_head_.dtype == WeightDType::BF16 && cublas_handle_ != nullptr);
    const int lm_chunk_max = use_cublas_bf16_lm ? 64 : 16;

    float*   d_lm_buf = nullptr;
    float*   d_part_v = nullptr;
    int32_t* d_part_i = nullptr;
    float*   d_top_v  = nullptr;
    int32_t* d_top_i  = nullptr;

    auto cleanup_dump = [&]() {
        if (d_lm_buf) { cudaFree(d_lm_buf); d_lm_buf = nullptr; }
        if (d_part_v) { cudaFree(d_part_v); d_part_v = nullptr; }
        if (d_part_i) { cudaFree(d_part_i); d_part_i = nullptr; }
        if (d_top_v)  { cudaFree(d_top_v);  d_top_v  = nullptr; }
        if (d_top_i)  { cudaFree(d_top_i);  d_top_i  = nullptr; }
        eagle3_capture_taps_ = prev_cap;
    };

    try {
        if (use_cublas_bf16_lm) {
            CHONK_CUDA_CHECK(cudaMalloc(&d_lm_buf, static_cast<size_t>(lm_chunk_max) * V * sizeof(float)));
        }
        CHONK_CUDA_CHECK(cudaMalloc(&d_part_v, static_cast<size_t>(lm_chunk_max) * 32 * kTopK * sizeof(float)));
        CHONK_CUDA_CHECK(cudaMalloc(&d_part_i, static_cast<size_t>(lm_chunk_max) * 32 * kTopK * sizeof(int32_t)));
        CHONK_CUDA_CHECK(cudaMalloc(&d_top_v,  static_cast<size_t>(lm_chunk_max) * kTopK * sizeof(float)));
        CHONK_CUDA_CHECK(cudaMalloc(&d_top_i,  static_cast<size_t>(lm_chunk_max) * kTopK * sizeof(int32_t)));

        std::vector<uint16_t> h_taps(taps_elems);
        std::vector<int32_t>  h_top_ids(topk_elems);
        std::vector<float>    h_top_logits(topk_elems);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const int32_t* seq_toks = all_tokens.data() + static_cast<size_t>(s) * seq_len;
            reset_slot(0);
            forward_trunk(seq_toks, static_cast<int>(seq_len), 0, /*compute_logits=*/false, true, false);

            // Copy all [seq_len, 3, 3072] BF16 taps to host
            CHONK_CUDA_CHECK(cudaMemcpyAsync(
                h_taps.data(), d_eagle3_taps_,
                taps_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));

            // Stream chunked exact FP32 LM head + deterministic Top-16 extraction (zero OOM!)
            for (uint32_t off = 0; off < seq_len; off += static_cast<uint32_t>(lm_chunk_max)) {
                const int chunk = static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(lm_chunk_max), seq_len - off));
                const __nv_bfloat16* h_sub = d_final_hidden_ + static_cast<size_t>(off) * D;
                float* l_dst = use_cublas_bf16_lm ? d_lm_buf : d_logits_;
                if (use_cublas_bf16_lm) {
                    const float alpha = 1.0f, beta = 0.0f;
                    CHONK_CUBLAS_CHECK(cublasGemmEx(
                        static_cast<cublasHandle_t>(cublas_handle_),
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        static_cast<int>(V), chunk, static_cast<int>(D),
                        &alpha,
                        w_lm_head_.w_bf16, CUDA_R_16BF, static_cast<int>(D),
                        h_sub, CUDA_R_16BF, static_cast<int>(D),
                        &beta,
                        l_dst, CUDA_R_32F, static_cast<int>(V),
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                } else {
                    run_linear_f32(w_lm_head_, h_sub, l_dst, chunk);
                }
                eagle3_topk16_pass1_kernel<<<dim3(32, chunk), 256, 0, stream_>>>(
                    l_dst, d_part_v, d_part_i, chunk, static_cast<int>(V));
                eagle3_topk16_pass2_kernel<<<chunk, 256, 0, stream_>>>(
                    d_part_v, d_part_i, d_top_v, d_top_i, chunk);
                CHONK_CUDA_CHECK(cudaMemcpyAsync(
                    h_top_ids.data() + static_cast<size_t>(off) * kTopK, d_top_i,
                    static_cast<size_t>(chunk) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CHONK_CUDA_CHECK(cudaMemcpyAsync(
                    h_top_logits.data() + static_cast<size_t>(off) * kTopK, d_top_v,
                    static_cast<size_t>(chunk) * kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));

            ofs.write(reinterpret_cast<const char*>(seq_toks), static_cast<std::streamsize>(seq_len * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char*>(h_taps.data()), static_cast<std::streamsize>(taps_elems * sizeof(uint16_t)));
            ofs.write(reinterpret_cast<const char*>(h_top_ids.data()), static_cast<std::streamsize>(topk_elems * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char*>(h_top_logits.data()), static_cast<std::streamsize>(topk_elems * sizeof(float)));
            if (!ofs) throw std::runtime_error("dump_teacher_3tap: disk write error at seq " + std::to_string(s));

            if (s == 0 || ((s + 1) % 25 == 0) || (s + 1 == n_seqs)) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double done_toks = static_cast<double>(s + 1) * seq_len;
                double tps = (elapsed > 1e-6) ? (done_toks / elapsed) : 0.0;
                double eta = (tps > 1e-6) ? ((static_cast<double>(n_seqs - (s + 1)) * seq_len) / tps) : 0.0;
                std::printf("  [CHE30002] seq %4u/%u (%5.1f%%) | %.0f tok/s | elapsed=%.1fs | ETA=%.1fs | seq0_top1=(%d, %.3f)\n",
                            s + 1, n_seqs, 100.0 * static_cast<double>(s + 1) / n_seqs,
                            tps, elapsed, eta, h_top_ids[0], h_top_logits[0]);
                std::fflush(stdout);
            }
        }
        ofs.flush();
        ofs.close();
        cleanup_dump();
        std::printf("=== dump_teacher_3tap complete: %s (%zu bytes) ===\n",
                    out_3tap_path.c_str(), sizeof(oh) + static_cast<size_t>(n_seqs) * rec_stride);
    } catch (...) {
        cleanup_dump();
        throw;
    }
}

} // namespace chonk
