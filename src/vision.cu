// =============================================================================
// spark.cu — Native C++17 / CUDA 13 Pixtral Vision Tower Implementation
// =============================================================================
// Exact 276-tensor BF16 Pixtral Vision Encoder for Mistral 5 Nano
// (mistralai/NemoChonk-Nano-95B-A7B-Preview):
//   - Zero Python / Docker dependencies
//   - Single contiguous GPU weight arena (~3.11 GiB) with madvise eviction
//   - cuBLAS BF16 Tensor Core GEMMs (CUBLAS_COMPUTE_32F)
//   - Tiled online-softmax bidirectional FlashAttention (O(N) scratch, up to 1540x1540)
//   - Exact Pixtral 2D interleaved RoPE (even freqs -> height, odd freqs -> width)
//   - Exact channel-major 2x2 PatchMerger + GELU_tanh VisionLanguageAdapter -> [n_tokens, 3072]
// =============================================================================

#define CHONK_IMAGE_DECODE_IMPLEMENTATION
#include "image_decode.hpp"
#include "vision.hpp"
#include "json_min.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chonk {

namespace {

inline size_t align_up(size_t n, size_t alignment = 256) {
    return (n + alignment - 1) & ~(alignment - 1);
}

inline std::string cuda_err_str(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorString(e);
}

inline std::string cublas_err_str(const char* what, cublasStatus_t s) {
    return std::string(what) + ": cublasStatus=" + std::to_string(static_cast<int>(s));
}

#define CHONK_CUDA_RET(expr, msg, err_ptr)                                     \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            if (err_ptr) *(err_ptr) = cuda_err_str((msg), _e);                 \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define CHONK_CUBLAS_RET(expr, msg, err_ptr)                                   \
    do {                                                                       \
        cublasStatus_t _s = (expr);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            if (err_ptr) *(err_ptr) = cublas_err_str((msg), _s);               \
            return false;                                                      \
        }                                                                      \
    } while (0)

// =============================================================================
// CUDA Kernels
// =============================================================================

// Convert normalized CHW FP32 [3, H_p*P, W_p*P] -> flattened FP32 patches [H_p*W_p, 3*P*P]
// Keeping pixels & patch_conv in FP32 matches Basalt & mistral_common/PyTorch reference!
__global__ void im2patches_f32_kernel(
    const float* __restrict__ chw,
    float* __restrict__ patches,
    int patch_h, int patch_w,
    int patch_size, int num_channels) {

    const int n_patches = patch_h * patch_w;
    const int pp = patch_size * patch_size;
    const int patch_dim = num_channels * pp;
    const int img_h = patch_h * patch_size;
    const int img_w = patch_w * patch_size;
    const size_t plane = static_cast<size_t>(img_h) * static_cast<size_t>(img_w);

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_patches) * static_cast<size_t>(patch_dim);
    if (idx >= total) return;

    const int p = static_cast<int>(idx / patch_dim);
    const int rem = static_cast<int>(idx % patch_dim);
    const int c = rem / pp;
    const int rem2 = rem % pp;
    const int dy = rem2 / patch_size;
    const int dx = rem2 % patch_size;

    const int pr = p / patch_w;
    const int pc = p % patch_w;
    const int y = pr * patch_size + dy;
    const int x = pc * patch_size + dx;

    patches[idx] = chw[static_cast<size_t>(c) * plane +
                       static_cast<size_t>(y) * static_cast<size_t>(img_w) +
                       static_cast<size_t>(x)];
}

// Exact FP32 RMSNorm (FP32 input -> FP32 output): y[t, d] = x[t, d] * inv_rms * float(w[d])
__global__ void rms_norm_f32_to_f32_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n_tokens, int dim, float eps) {

    const int row = blockIdx.x;
    if (row >= n_tokens) return;

    const float* x_row = x + static_cast<size_t>(row) * dim;
    float* y_row = y + static_cast<size_t>(row) * dim;

    float local_ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        local_ss += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_ss += __shfl_xor_sync(0xFFFFFFFFu, local_ss, offset);
    }

    __shared__ float warp_ss[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    if (lane_id == 0) warp_ss[warp_id] = local_ss;
    __syncthreads();

    float total_ss = 0.0f;
    if (warp_id == 0) {
        total_ss = (lane_id < 8) ? warp_ss[lane_id] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            total_ss += __shfl_xor_sync(0xFFFFFFFFu, total_ss, offset);
        }
        if (lane_id == 0) {
            warp_ss[0] = 1.0f / sqrtf(total_ss / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_ss[0];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        float g = __bfloat162float(w[d]);
        y_row[d] = v * inv_rms * g;
    }
}

// Exact FP32 RMSNorm (FP32 input -> BF16 output): y[t, d] = bf16(x[t, d] * inv_rms * float(w[d]))
__global__ void rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_tokens, int dim, float eps) {

    const int row = blockIdx.x;
    if (row >= n_tokens) return;

    const float* x_row = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* y_row = y + static_cast<size_t>(row) * dim;

    float local_ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        local_ss += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_ss += __shfl_xor_sync(0xFFFFFFFFu, local_ss, offset);
    }

    __shared__ float warp_ss[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    if (lane_id == 0) warp_ss[warp_id] = local_ss;
    __syncthreads();

    float total_ss = 0.0f;
    if (warp_id == 0) {
        total_ss = (lane_id < 8) ? warp_ss[lane_id] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            total_ss += __shfl_xor_sync(0xFFFFFFFFu, total_ss, offset);
        }
        if (lane_id == 0) {
            warp_ss[0] = 1.0f / sqrtf(total_ss / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_ss[0];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        float g = __bfloat162float(w[d]);
        y_row[d] = __float2bfloat16(v * inv_rms * g);
    }
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    size_t n_elems) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    y[idx] = __float2bfloat16(x[idx]);
}

// Precompute Pixtral 2D RoPE cos/sin tables [n_patches, head_dim / 2] FP32.
// Verified exact match to pixtral.py:precompute_freqs_cis_2d:
//   - half_dim = head_dim / 2 (64), quarter = half_dim / 2 (32)
//   - j in [0, quarter):       height pr with EVEN freq index 2*j     -> theta^(-4*j / head_dim)
//   - j in [quarter, half_dim): width  pc with ODD  freq index 2*(j-quarter)+1 -> theta^(-(4*(j-quarter)+2) / head_dim)
__global__ void precompute_rope_2d_kernel(
    float* __restrict__ cos_tab,
    float* __restrict__ sin_tab,
    int patch_h, int patch_w,
    int head_dim, float theta) {

    const int half_dim = head_dim / 2;
    const int quarter = half_dim / 2;
    const int n_patches = patch_h * patch_w;

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_patches) * static_cast<size_t>(half_dim);
    if (idx >= total) return;

    const int p = static_cast<int>(idx / half_dim);
    const int j = static_cast<int>(idx % half_dim);
    const int pr = p / patch_w;
    const int pc = p % patch_w;

    float pos;
    int freq_idx;
    if (j < quarter) {
        pos = static_cast<float>(pr);
        freq_idx = 2 * j;
    } else {
        pos = static_cast<float>(pc);
        freq_idx = 2 * (j - quarter) + 1;
    }

    const float inv_freq = powf(theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(head_dim));
    const float angle = pos * inv_freq;
    cos_tab[idx] = cosf(angle);
    sin_tab[idx] = sinf(angle);
}

// Apply Pixtral interleaved adjacent-pair 2D RoPE in-place to Q and K:
//   Q, K shape: [n_patches, num_heads, head_dim] BF16 (row-major [n_patches, hidden_size])
//   Interleaved pairs: (x[2*j], x[2*j+1]) rotated by (cos[p, j], sin[p, j])
__global__ void apply_rope_2d_qk_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int n_patches, int num_heads, int head_dim) {

    const int half_dim = head_dim / 2;
    const size_t total = static_cast<size_t>(n_patches) * static_cast<size_t>(num_heads) * static_cast<size_t>(half_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int j = static_cast<int>(idx % half_dim);
    const size_t ph = idx / half_dim;
    const int h = static_cast<int>(ph % num_heads);
    const int p = static_cast<int>(ph / num_heads);

    const float c = cos_tab[static_cast<size_t>(p) * half_dim + j];
    const float s = sin_tab[static_cast<size_t>(p) * half_dim + j];

    const size_t base = (static_cast<size_t>(p) * num_heads + h) * head_dim + 2 * j;

    // Rotate Q
    {
        float x0 = __bfloat162float(q[base]);
        float x1 = __bfloat162float(q[base + 1]);
        q[base]     = __float2bfloat16(x0 * c - x1 * s);
        q[base + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
    // Rotate K
    {
        float x0 = __bfloat162float(k[base]);
        float x1 = __bfloat162float(k[base + 1]);
        k[base]     = __float2bfloat16(x0 * c - x1 * s);
        k[base + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

// Tiled Bidirectional FlashAttention for ViT (head_dim == 128, NO causal mask).
// Q, K, V, O are row-major [N, num_heads * 128] BF16 (zero layout transpose needed).
// CTA: 128 threads = BQ=4 warps (1 warp per query token), BK=32 KV tile in smem.
// Shared memory: 16.5 KiB/CTA. O(1) extra global memory for arbitrary N (up to 12,100+).
constexpr int VIT_FA_BQ = 4;
constexpr int VIT_FA_BK = 32;
constexpr int VIT_FA_D  = 128;

__global__ void vit_flash_attn_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int N, int num_heads, float scale) {

    const int q_block = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;        // 0..127
    const int warp_id = tid >> 5;       // 0..3
    const int lane = tid & 31;          // 0..31

    const int q_idx = q_block * VIT_FA_BQ + warp_id;
    const int hidden = num_heads * VIT_FA_D;
    const int head_off = head * VIT_FA_D;

    __shared__ alignas(8) __nv_bfloat16 smem_K[VIT_FA_BK][VIT_FA_D];
    __shared__ alignas(8) __nv_bfloat16 smem_V[VIT_FA_BK][VIT_FA_D];
    __shared__ float smem_scores[VIT_FA_BQ][VIT_FA_BK];

    // Load this warp's query vector into registers (4 dims per lane: 4*lane .. 4*lane+3)
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_idx < N) {
        const __nv_bfloat16* q_ptr = Q + static_cast<size_t>(q_idx) * hidden + head_off + 4 * lane;
        q0 = __bfloat162float(q_ptr[0]);
        q1 = __bfloat162float(q_ptr[1]);
        q2 = __bfloat162float(q_ptr[2]);
        q3 = __bfloat162float(q_ptr[3]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int d_base = 4 * lane;

    for (int k_start = 0; k_start < N; k_start += VIT_FA_BK) {
        const int tile_len = min(VIT_FA_BK, N - k_start);

        // Cooperatively load BK x 128 K and V tiles into shared memory.
        // 128 threads x 8 rows each (4 elements per thread per row = 32 elements/thread).
        for (int row = warp_id; row < VIT_FA_BK; row += VIT_FA_BQ) {
            const int k_idx = k_start + row;
            if (k_idx < N) {
                const size_t kv_off = static_cast<size_t>(k_idx) * hidden + head_off + d_base;
                const uint2 k_pack = *reinterpret_cast<const uint2*>(K + kv_off);
                const uint2 v_pack = *reinterpret_cast<const uint2*>(V + kv_off);
                *reinterpret_cast<uint2*>(&smem_K[row][d_base]) = k_pack;
                *reinterpret_cast<uint2*>(&smem_V[row][d_base]) = v_pack;
            } else {
                const uint2 zero2 = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&smem_K[row][d_base]) = zero2;
                *reinterpret_cast<uint2*>(&smem_V[row][d_base]) = zero2;
            }
        }
        __syncthreads();

        if (q_idx < N) {
            // Compute scores[0..tile_len-1] = (Q[q_idx] . K[k_start + kk]) * scale
            for (int kk = 0; kk < tile_len; ++kk) {
                const __nv_bfloat16* k_row = &smem_K[kk][d_base];
                float dot = q0 * __bfloat162float(k_row[0]) +
                            q1 * __bfloat162float(k_row[1]) +
                            q2 * __bfloat162float(k_row[2]) +
                            q3 * __bfloat162float(k_row[3]);
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
                }
                if (lane == 0) {
                    smem_scores[warp_id][kk] = dot * scale;
                }
            }
            __syncwarp();

            // Online softmax over the BK tile (1 score per lane, BK == 32)
            float s_val = (lane < tile_len) ? smem_scores[warp_id][lane] : -INFINITY;
            float m_tile = s_val;
            for (int offset = 16; offset > 0; offset >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, offset));
            }

            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_val = (lane < tile_len) ? expf(s_val - m_new) : 0.0f;

            smem_scores[warp_id][lane] = p_val;

            float l_tile = p_val;
            for (int offset = 16; offset > 0; offset >>= 1) {
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, offset);
            }
            __syncwarp();

            l_i = l_i * alpha + l_tile;
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;

            // Accumulate O += P * V
            for (int kk = 0; kk < tile_len; ++kk) {
                const float p = smem_scores[warp_id][kk];
                const __nv_bfloat16* v_row = &smem_V[kk][d_base];
                o0 += p * __bfloat162float(v_row[0]);
                o1 += p * __bfloat162float(v_row[1]);
                o2 += p * __bfloat162float(v_row[2]);
                o3 += p * __bfloat162float(v_row[3]);
            }

            m_i = m_new;
        }

        __syncthreads();
    }

    if (q_idx < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* o_ptr = O + static_cast<size_t>(q_idx) * hidden + head_off + d_base;
        o_ptr[0] = __float2bfloat16(o0 * inv_l);
        o_ptr[1] = __float2bfloat16(o1 * inv_l);
        o_ptr[2] = __float2bfloat16(o2 * inv_l);
        o_ptr[3] = __float2bfloat16(o3 * inv_l);
    }
}

// Elementwise SwiGLU in-place on gate: gate[i] = bf16(silu(float(gate[i])) * float(up[i]))
__global__ void swiglu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n_elems) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;

    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    gate[idx] = __float2bfloat16(silu_g * u);
}

// Exact Pixtral channel-major spatial PatchMerger unfold (pixtral.py:199-201, 1513-1518):
//   Input  x:      [grid_h*S * grid_w*S, D] BF16
//   Output merged: [grid_h * grid_w, D * S*S] BF16
//   Layout: merged[tok, d * (S*S) + (sr * S + sc)] = x[(mr*S + sr)*W_p + (mc*S + sc), d]
__global__ void patch_merge_unfold_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ merged,
    int grid_h, int grid_w, int dim, int S) {

    const int n_tokens = grid_h * grid_w;
    const int s2 = S * S;
    const int out_dim = dim * s2;
    const int patch_w = grid_w * S;

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(out_dim);
    if (idx >= total) return;

    const int tok = static_cast<int>(idx / out_dim);
    const int col = static_cast<int>(idx % out_dim);
    const int d = col / s2;
    const int sub = col % s2;

    const int mr = tok / grid_w;
    const int mc = tok % grid_w;
    const int sr = sub / S;
    const int sc = sub % S;

    const int pr = mr * S + sr;
    const int pc = mc * S + sc;
    const int p_idx = pr * patch_w + pc;

    merged[idx] = x[static_cast<size_t>(p_idx) * dim + d];
}

// Exact nn.GELU(approximate="tanh") in-place on BF16 tensor (model.py:1240-1248):
//   y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__global__ void gelu_tanh_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    size_t n_elems) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;

    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float v = __bfloat162float(x[idx]);
    const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
    const float out = 0.5f * v * (1.0f + tanhf(inner));
    x[idx] = __float2bfloat16(out);
}

// Exact nn.GELU(approximate="none") fallback if projector_gelu_tanh_approximate == false
__global__ void gelu_exact_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    size_t n_elems) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;

    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    const float v = __bfloat162float(x[idx]);
    const float out = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    x[idx] = __float2bfloat16(out);
}

// Row-major BF16 GEMM via cuBLAS: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
inline cublasStatus_t bf16_gemm_nt(
    cublasHandle_t handle,
    int M, int N, int K,
    const __nv_bfloat16* X, // [M, K] row-major
    const __nv_bfloat16* W, // [N, K] row-major
    __nv_bfloat16* Y,       // [M, N] row-major
    float alpha = 1.0f,
    float beta = 0.0f) {

    return cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// Row-major exact FP32 GEMM (no TF32 rounding; matches Basalt v.patch_embd FP32 path)
inline cublasStatus_t f32_gemm_nt(
    cublasHandle_t handle,
    int M, int N, int K,
    const float* X, // [M, K] row-major FP32
    const float* W, // [N, K] row-major FP32
    float* Y,       // [M, N] row-major FP32
    float alpha = 1.0f,
    float beta = 0.0f) {

    return cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_32F, K,
        X, CUDA_R_32F, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
}

// Row-major BF16 GEMM with FP32 output/accumulation (matches exact PyTorch/Basalt FP32 residual stream)
inline cublasStatus_t bf16_gemm_nt_f32out(
    cublasHandle_t handle,
    int M, int N, int K,
    const __nv_bfloat16* X, // [M, K] row-major
    const __nv_bfloat16* W, // [N, K] row-major
    float* Y,               // [M, N] row-major FP32
    float alpha = 1.0f,
    float beta = 0.0f) {

    return cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // namespace

// =============================================================================
// VisionConfig JSON loader
// =============================================================================

bool VisionConfig::load_from_params_json(const std::string& params_json_path,
                                         VisionConfig& out,
                                         std::string* err) {
    std::ifstream ifs(params_json_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "VisionConfig: cannot open " + params_json_path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    try {
        json::Value root = json::parse(text);
        if (!root.is_object()) {
            if (err) *err = "VisionConfig: params.json root is not a JSON object";
            return false;
        }
        if (const auto* v = root.get("dim")) {
            out.text_hidden_size = static_cast<int>(v->as_int(out.text_hidden_size));
        }
        if (const auto* v = root.get("norm_eps")) {
            out.norm_eps = static_cast<float>(v->as_double(out.norm_eps));
        }

        const json::Value* ve = root.get("vision_encoder");
        if (!ve || !ve->is_object()) {
            if (err) *err = "VisionConfig: params.json has no 'vision_encoder' object";
            return false;
        }

        auto get_int = [&](const char* key, int& dst) {
            if (const auto* v = ve->get(key)) dst = static_cast<int>(v->as_int(dst));
        };
        auto get_i32 = [&](const char* key, int32_t& dst) {
            if (const auto* v = ve->get(key)) dst = static_cast<int32_t>(v->as_int(dst));
        };
        auto get_bool = [&](const char* key, bool& dst) {
            if (const auto* v = ve->get(key)) dst = v->as_bool(dst);
        };

        get_int("hidden_size", out.hidden_size);
        get_int("num_hidden_layers", out.num_hidden_layers);
        get_int("num_attention_heads", out.num_attention_heads);
        get_int("intermediate_size", out.intermediate_size);
        get_int("num_channels", out.num_channels);
        get_int("patch_size", out.patch_size);
        get_int("image_size", out.image_size);
        get_int("max_image_size", out.max_image_size);
        get_int("spatial_merge_size", out.spatial_merge_size);

        get_i32("image_token_id", out.image_token_id);
        get_i32("image_break_token_id", out.image_break_token_id);
        get_i32("image_end_token_id", out.image_end_token_id);

        if (const auto* v = ve->get("rope_theta")) {
            out.rope_theta = static_cast<float>(v->as_double(out.rope_theta));
        }
        get_bool("add_pre_mm_projector_layer_norm", out.add_pre_mm_projector_layer_norm);
        get_bool("adapter_bias", out.adapter_bias);
        get_bool("projector_gelu_tanh_approximate", out.projector_gelu_tanh_approximate);
        if (const auto* v = ve->get("mm_projector_id")) {
            out.mm_projector_id = v->as_string_or(out.mm_projector_id);
        }

        if (out.hidden_size <= 0 || out.num_attention_heads <= 0 ||
            out.hidden_size % out.num_attention_heads != 0) {
            if (err) *err = "VisionConfig: invalid hidden_size / num_attention_heads";
            return false;
        }
        if (out.head_dim() != VIT_FA_D) {
            if (err) *err = "VisionConfig: unsupported head_dim=" + std::to_string(out.head_dim()) + " (expected 128)";
            return false;
        }
        if (out.adapter_bias) {
            if (err) *err = "VisionConfig: adapter_bias=true is not supported by NemoChonk vision tower";
            return false;
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("VisionConfig: parse failed: ") + ex.what();
        return false;
    }

    return true;
}

// =============================================================================
// PixtralVisionEncoder::Impl
// =============================================================================

struct VisionLayerWeights {
    const __nv_bfloat16* attn_norm = nullptr; // [2048]
    const __nv_bfloat16* wq = nullptr;        // [2048, 2048]
    const __nv_bfloat16* wk = nullptr;        // [2048, 2048]
    const __nv_bfloat16* wv = nullptr;        // [2048, 2048]
    const __nv_bfloat16* wo = nullptr;        // [2048, 2048]
    const __nv_bfloat16* ffn_norm = nullptr;  // [2048]
    const __nv_bfloat16* w1 = nullptr;        // [6144, 2048] (gate)
    const __nv_bfloat16* w3 = nullptr;        // [6144, 2048] (up)
    const __nv_bfloat16* w2 = nullptr;        // [2048, 6144] (down)
};

struct PixtralVisionEncoder::Impl {
    VisionConfig cfg;
    bool loaded = false;

    cublasHandle_t cublas = nullptr;

    // Single contiguous GPU arena for all 276 BF16 vision tensors (~3.11 GiB)
    uint8_t* d_weights_arena = nullptr;
    size_t weights_bytes = 0;

    // Weight pointers into d_weights_arena
    const __nv_bfloat16* patch_conv = nullptr;           // [2048, 3, 14, 14] -> [2048, 588]
    const __nv_bfloat16* ln_pre = nullptr;               // [2048]
    std::vector<VisionLayerWeights> layers;              // 30 layers
    const __nv_bfloat16* pre_mm_proj_norm = nullptr;     // [2048]
    const __nv_bfloat16* patch_merge_w = nullptr;        // [2048, 8192]
    const __nv_bfloat16* adapter_w_in = nullptr;         // [3072, 2048]
    const __nv_bfloat16* adapter_w_out = nullptr;        // [3072, 3072]
    float* d_patch_conv_f32 = nullptr;                   // [2048, 588] widened FP32 (~4.82 MB)

    // Lazily grown reusable GPU scratch arena + pinned H2D staging buffer
    uint8_t* d_scratch = nullptr;
    size_t scratch_bytes = 0;
    float* h_chw_pinned = nullptr;
    size_t h_chw_pinned_bytes = 0;
    cudaEvent_t h2d_done = nullptr;

    ~Impl() {
        release();
    }

    void release() {
        if (h2d_done) {
            cudaEventSynchronize(h2d_done);
            cudaEventDestroy(h2d_done);
            h2d_done = nullptr;
        }
        if (h_chw_pinned) {
            cudaFreeHost(h_chw_pinned);
            h_chw_pinned = nullptr;
            h_chw_pinned_bytes = 0;
        }
        if (d_scratch) {
            cudaFree(d_scratch);
            d_scratch = nullptr;
            scratch_bytes = 0;
        }
        if (d_patch_conv_f32) {
            cudaFree(d_patch_conv_f32);
            d_patch_conv_f32 = nullptr;
        }
        if (d_weights_arena) {
            cudaFree(d_weights_arena);
            d_weights_arena = nullptr;
            weights_bytes = 0;
        }
        if (cublas) {
            cublasDestroy(cublas);
            cublas = nullptr;
        }
        layers.clear();
        patch_conv = nullptr;
        ln_pre = nullptr;
        pre_mm_proj_norm = nullptr;
        patch_merge_w = nullptr;
        adapter_w_in = nullptr;
        adapter_w_out = nullptr;
        loaded = false;
    }

    bool ensure_scratch(size_t needed_bytes, size_t chw_bytes, std::string* err) {
        if (needed_bytes > scratch_bytes || d_scratch == nullptr) {
            if (d_scratch) {
                cudaFree(d_scratch);
                d_scratch = nullptr;
                scratch_bytes = 0;
            }
            size_t alloc_bytes = align_up(needed_bytes, 1024 * 1024);
            CHONK_CUDA_RET(cudaMalloc(&d_scratch, alloc_bytes), "vision scratch cudaMalloc", err);
            scratch_bytes = alloc_bytes;
        }
        if (chw_bytes > h_chw_pinned_bytes || h_chw_pinned == nullptr) {
            if (h2d_done) {
                cudaEventSynchronize(h2d_done);
            }
            if (h_chw_pinned) {
                cudaFreeHost(h_chw_pinned);
                h_chw_pinned = nullptr;
                h_chw_pinned_bytes = 0;
            }
            size_t alloc_host = align_up(chw_bytes, 65536);
            CHONK_CUDA_RET(cudaMallocHost(&h_chw_pinned, alloc_host), "vision pinned host cudaMallocHost", err);
            h_chw_pinned_bytes = alloc_host;
        }
        if (!h2d_done) {
            CHONK_CUDA_RET(cudaEventCreateWithFlags(&h2d_done, cudaEventDisableTiming),
                           "vision h2d_done cudaEventCreate", err);
        }
        return true;
    }
};

// =============================================================================
// PixtralVisionEncoder public methods
// =============================================================================

PixtralVisionEncoder::PixtralVisionEncoder() : impl_(std::make_unique<Impl>()) {}
PixtralVisionEncoder::~PixtralVisionEncoder() = default;
PixtralVisionEncoder::PixtralVisionEncoder(PixtralVisionEncoder&&) noexcept = default;
PixtralVisionEncoder& PixtralVisionEncoder::operator=(PixtralVisionEncoder&&) noexcept = default;

bool PixtralVisionEncoder::is_loaded() const {
    return impl_ && impl_->loaded;
}

size_t PixtralVisionEncoder::vram_bytes() const {
    if (!impl_) return 0;
    return impl_->weights_bytes + impl_->scratch_bytes;
}

const VisionConfig& PixtralVisionEncoder::config() const {
    return impl_->cfg;
}

void PixtralVisionEncoder::unload() {
    if (impl_) impl_->release();
}

bool PixtralVisionEncoder::load(const SafetensorsLoader& loader,
                                const std::string& params_json_path,
                                std::string* err) {
    impl_->release();

    if (!VisionConfig::load_from_params_json(params_json_path, impl_->cfg, err)) {
        return false;
    }
    const VisionConfig& cfg = impl_->cfg;

    struct TensorSpec {
        std::string name;
        std::vector<int64_t> expected_shape;
        const __nv_bfloat16** dst_ptr;
        const TensorView* tv = nullptr;
        size_t arena_offset = 0;
    };

    impl_->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    std::vector<TensorSpec> specs;
    specs.reserve(static_cast<size_t>(cfg.num_hidden_layers) * 9u + 6u);

    auto add_spec = [&](std::string name, std::vector<int64_t> shape, const __nv_bfloat16** dst) {
        specs.push_back({std::move(name), std::move(shape), dst, nullptr, 0});
    };

    add_spec("vision_encoder.patch_conv.weight",
             {cfg.hidden_size, cfg.num_channels, cfg.patch_size, cfg.patch_size},
             &impl_->patch_conv);
    add_spec("vision_encoder.ln_pre.weight",
             {cfg.hidden_size},
             &impl_->ln_pre);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        auto& lw = impl_->layers[static_cast<size_t>(l)];
        add_spec(p + "attention_norm.weight", {cfg.hidden_size}, &lw.attn_norm);
        add_spec(p + "attention.wq.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wq);
        add_spec(p + "attention.wk.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wk);
        add_spec(p + "attention.wv.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wv);
        add_spec(p + "attention.wo.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wo);
        add_spec(p + "ffn_norm.weight",       {cfg.hidden_size}, &lw.ffn_norm);
        add_spec(p + "feed_forward.w1.weight",{cfg.intermediate_size, cfg.hidden_size}, &lw.w1);
        add_spec(p + "feed_forward.w3.weight",{cfg.intermediate_size, cfg.hidden_size}, &lw.w3);
        add_spec(p + "feed_forward.w2.weight",{cfg.hidden_size, cfg.intermediate_size}, &lw.w2);
    }

    if (cfg.add_pre_mm_projector_layer_norm) {
        add_spec("pre_mm_projector_norm.weight", {cfg.hidden_size}, &impl_->pre_mm_proj_norm);
    }
    add_spec("patch_merger.merging_layer.weight",
             {cfg.hidden_size, cfg.merge_in_dim()},
             &impl_->patch_merge_w);
    add_spec("vision_language_adapter.w_in.weight",
             {cfg.text_hidden_size, cfg.hidden_size},
             &impl_->adapter_w_in);
    add_spec("vision_language_adapter.w_out.weight",
             {cfg.text_hidden_size, cfg.text_hidden_size},
             &impl_->adapter_w_out);

    // 1. Validate every tensor exists, is BF16, and matches exact shape
    size_t total_arena_bytes = 0;
    for (auto& s : specs) {
        const TensorView* tv = loader.find(s.name);
        if (!tv) {
            if (err) *err = "PixtralVisionEncoder::load: missing tensor '" + s.name + "'";
            return false;
        }
        if (tv->dtype != DType::BF16) {
            if (err) {
                *err = "PixtralVisionEncoder::load: tensor '" + s.name +
                       "' has dtype " + dtype_name(tv->dtype) + " (expected BF16)";
            }
            return false;
        }
        if (tv->shape != s.expected_shape) {
            if (err) {
                std::ostringstream oss;
                oss << "PixtralVisionEncoder::load: shape mismatch for '" << s.name << "': got [";
                for (size_t i = 0; i < tv->shape.size(); ++i) {
                    if (i) oss << ",";
                    oss << tv->shape[i];
                }
                oss << "], expected [";
                for (size_t i = 0; i < s.expected_shape.size(); ++i) {
                    if (i) oss << ",";
                    oss << s.expected_shape[i];
                }
                oss << "]";
                *err = oss.str();
            }
            return false;
        }
        s.tv = tv;
        s.arena_offset = total_arena_bytes;
        total_arena_bytes += align_up(tv->nbytes, 256);
    }

    // 2. Create dedicated cuBLAS handle and allocate contiguous GPU weight arena
    CHONK_CUBLAS_RET(cublasCreate(&impl_->cublas), "vision cublasCreate", err);
    CHONK_CUDA_RET(cudaMalloc(&impl_->d_weights_arena, total_arena_bytes),
                   "vision weights cudaMalloc", err);
    impl_->weights_bytes = total_arena_bytes;

    // 3. Upload all 276 tensors and immediately evict mmap page-cache pages
    for (auto& s : specs) {
        uint8_t* dst = impl_->d_weights_arena + s.arena_offset;
        cudaError_t ce = cudaMemcpy(dst, s.tv->data, s.tv->nbytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            if (err) *err = cuda_err_str(("cudaMemcpy " + s.name).c_str(), ce);
            impl_->release();
            return false;
        }
        if (s.name == "vision_encoder.patch_conv.weight") {
            const size_t n_elem = static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(cfg.patch_dim());
            const size_t f32_bytes = n_elem * sizeof(float);
            std::vector<float> patch_f32(n_elem);
            const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(s.tv->data);
            for (size_t i = 0; i < n_elem; ++i) {
                uint32_t u = static_cast<uint32_t>(src_u16[i]) << 16;
                std::memcpy(&patch_f32[i], &u, 4);
            }
            cudaError_t ce2 = cudaMalloc(&impl_->d_patch_conv_f32, f32_bytes);
            if (ce2 != cudaSuccess) {
                if (err) *err = cuda_err_str("vision patch_conv_f32 cudaMalloc", ce2);
                impl_->release();
                return false;
            }
            ce2 = cudaMemcpy(impl_->d_patch_conv_f32, patch_f32.data(), f32_bytes, cudaMemcpyHostToDevice);
            if (ce2 != cudaSuccess) {
                if (err) *err = cuda_err_str("vision patch_conv_f32 cudaMemcpy", ce2);
                impl_->release();
                return false;
            }
            impl_->weights_bytes += f32_bytes;
        }
        loader.advise_dontneed_tensor(*s.tv);
        *(s.dst_ptr) = reinterpret_cast<const __nv_bfloat16*>(dst);
    }

    impl_->loaded = true;
    return true;
}

bool PixtralVisionEncoder::encode_image_bytes(const uint8_t* raw_bytes, size_t nbytes,
                                              EncodedImage& out,
                                              cudaStream_t stream,
                                              std::string* err) {
    if (!is_loaded()) {
        if (err) *err = "PixtralVisionEncoder: encoder not loaded";
        return false;
    }

    DecodedImage decoded;
    if (!decode_image_rgb(raw_bytes, nbytes, decoded, err)) {
        return false;
    }

    const VisionConfig& cfg = impl_->cfg;
    PreprocessedImage prep = preprocess_pixtral_image(
        decoded,
        cfg.patch_size,
        cfg.spatial_merge_size,
        cfg.max_image_size,
        cfg.image_token_id,
        cfg.image_break_token_id,
        cfg.image_end_token_id);

    return encode_preprocessed(prep, out, stream, err);
}

bool PixtralVisionEncoder::encode_data_uri(const std::string& data_uri,
                                           EncodedImage& out,
                                           cudaStream_t stream,
                                           std::string* err) {
    if (!is_loaded()) {
        if (err) *err = "PixtralVisionEncoder: encoder not loaded";
        return false;
    }

    std::vector<uint8_t> raw_bytes;
    if (!parse_data_uri(data_uri, raw_bytes, err)) {
        return false;
    }
    return encode_image_bytes(raw_bytes.data(), raw_bytes.size(), out, stream, err);
}

bool PixtralVisionEncoder::encode_preprocessed(const PreprocessedImage& prep,
                                               EncodedImage& out,
                                               cudaStream_t stream,
                                               std::string* err) {
    if (!is_loaded()) {
        if (err) *err = "PixtralVisionEncoder: encoder not loaded";
        return false;
    }

    const VisionConfig& cfg = impl_->cfg;
    const int H_p = prep.grid.patch_h;
    const int W_p = prep.grid.patch_w;
    const int grid_h = prep.grid.grid_h;
    const int grid_w = prep.grid.grid_w;
    const int N_patches = prep.grid.n_patches;
    const int n_tokens = prep.grid.n_tokens;
    const int D = cfg.hidden_size;             // 2048
    const int D_ff = cfg.intermediate_size;    // 6144
    const int D_txt = cfg.text_hidden_size;    // 3072
    const int P = cfg.patch_size;              // 14
    const int C = cfg.num_channels;            // 3
    const int S = cfg.spatial_merge_size;      // 2
    const int patch_dim = cfg.patch_dim();     // 588
    const int merge_in_dim = cfg.merge_in_dim(); // 8192
    const int n_heads = cfg.num_attention_heads; // 16
    const int head_dim = cfg.head_dim();       // 128
    const int half_dim = head_dim / 2;         // 64

    const size_t expected_chw = static_cast<size_t>(C) *
                                static_cast<size_t>(prep.grid.resized_h) *
                                static_cast<size_t>(prep.grid.resized_w);
    if (prep.chw_norm.size() != expected_chw || N_patches <= 0 || n_tokens <= 0) {
        if (err) *err = "PixtralVisionEncoder: invalid PreprocessedImage dimensions";
        return false;
    }

    // -------------------------------------------------------------------------
    // Plan aliased GPU scratch layout
    // -------------------------------------------------------------------------
    size_t off = 0;
    auto alloc_slice = [&](size_t bytes) -> size_t {
        size_t o = align_up(off, 256);
        off = o + bytes;
        return o;
    };

    const size_t chw_bytes     = expected_chw * sizeof(float);
    const size_t patches_bytes = static_cast<size_t>(N_patches) * patch_dim * sizeof(float);
    const size_t rope_bytes    = static_cast<size_t>(N_patches) * half_dim * sizeof(float);
    const size_t x_bytes       = static_cast<size_t>(N_patches) * D * sizeof(float);
    const size_t norm_elems    = std::max(static_cast<size_t>(N_patches) * D,
                                          static_cast<size_t>(n_tokens) * D_txt);
    const size_t norm_bytes    = norm_elems * sizeof(__nv_bfloat16);

    // buf_a holds Q|K|V (3*N*D), OR FFN gate (N*D_ff), OR patch-merged unfold (n_tokens*merge_in_dim)
    const size_t buf_a_elems = std::max({
        static_cast<size_t>(N_patches) * D_ff,
        static_cast<size_t>(3) * N_patches * D,
        static_cast<size_t>(n_tokens) * merge_in_dim
    });
    // buf_b holds attn_out (N*D), OR FFN up (N*D_ff), OR merged linear out (n_tokens*D)
    const size_t buf_b_elems = std::max({
        static_cast<size_t>(N_patches) * D_ff,
        static_cast<size_t>(N_patches) * D,
        static_cast<size_t>(n_tokens) * D_txt
    });

    const size_t off_chw     = alloc_slice(chw_bytes);
    const size_t off_patches = alloc_slice(patches_bytes);
    const size_t off_cos     = alloc_slice(rope_bytes);
    const size_t off_sin     = alloc_slice(rope_bytes);
    const size_t off_x       = alloc_slice(x_bytes);
    const size_t off_norm    = alloc_slice(norm_bytes);
    const size_t off_buf_a   = alloc_slice(buf_a_elems * sizeof(__nv_bfloat16));
    const size_t off_buf_b   = alloc_slice(buf_b_elems * sizeof(__nv_bfloat16));

    if (!impl_->ensure_scratch(off, chw_bytes, err)) return false;

    uint8_t* base = impl_->d_scratch;
    float* d_chw           = reinterpret_cast<float*>(base + off_chw);
    float* d_patch         = reinterpret_cast<float*>(base + off_patches);
    float* d_cos           = reinterpret_cast<float*>(base + off_cos);
    float* d_sin           = reinterpret_cast<float*>(base + off_sin);
    float* d_x             = reinterpret_cast<float*>(base + off_x);
    __nv_bfloat16* d_norm  = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
    __nv_bfloat16* d_buf_a = reinterpret_cast<__nv_bfloat16*>(base + off_buf_a);
    __nv_bfloat16* d_buf_b = reinterpret_cast<__nv_bfloat16*>(base + off_buf_b);

    // Allocate output GPU embeddings [n_tokens, D_txt] BF16
    out.free();
    const size_t out_bytes = static_cast<size_t>(n_tokens) * D_txt * sizeof(__nv_bfloat16);
    CHONK_CUDA_RET(cudaMalloc(&out.d_embeds, out_bytes), "vision out.d_embeds cudaMalloc", err);
    out.n_tokens = n_tokens;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.text_hidden_size = D_txt;
    out.placeholder_tokens = prep.placeholder_tokens;

    CHONK_CUBLAS_RET(cublasSetStream(impl_->cublas, stream), "vision cublasSetStream", err);

    // 1. Stage normalized CHW FP32 image into pinned host memory and upload async on `stream`.
    // Waiting on h2d_done guarantees any prior upload finished before reusing h_chw_pinned,
    // and guarantees safe destruction of caller's `prep` even on Grace-Blackwell HMM/ATS.
    CHONK_CUDA_RET(cudaEventSynchronize(impl_->h2d_done), "vision h2d_done sync", err);
    std::memcpy(impl_->h_chw_pinned, prep.chw_norm.data(), chw_bytes);
    CHONK_CUDA_RET(cudaMemcpyAsync(d_chw, impl_->h_chw_pinned, chw_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "vision H2D chw_norm", err);
    CHONK_CUDA_RET(cudaEventRecord(impl_->h2d_done, stream), "vision h2d_done record", err);

    // 2. Patchify [3, H_p*14, W_p*14] FP32 -> [N_patches, 588] FP32
    {
        const size_t total = static_cast<size_t>(N_patches) * patch_dim;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        im2patches_f32_kernel<<<blocks, threads, 0, stream>>>(
            d_chw, d_patch, H_p, W_p, P, C);
    }

    // 3. patch_conv GEMM (exact FP32): [N_patches, 588] @ [2048, 588]^T -> d_patch_out [N_patches, 2048] FP32
    float* d_patch_out = reinterpret_cast<float*>(d_buf_a);
    CHONK_CUBLAS_RET(f32_gemm_nt(impl_->cublas, N_patches, D, patch_dim,
                                 d_patch, impl_->d_patch_conv_f32, d_patch_out, 1.0f, 0.0f),
                     "vision patch_conv GEMM", err);

    // 4. ln_pre RMSNorm: d_patch_out (FP32) -> d_x [N_patches, 2048] (FP32 residual stream)
    rms_norm_f32_to_f32_kernel<<<N_patches, 256, 0, stream>>>(
        d_patch_out, impl_->ln_pre, d_x, N_patches, D, cfg.norm_eps);

    // 5. Precompute 2D RoPE cos/sin tables once for all 30 ViT layers
    {
        const size_t total = static_cast<size_t>(N_patches) * half_dim;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        precompute_rope_2d_kernel<<<blocks, threads, 0, stream>>>(
            d_cos, d_sin, H_p, W_p, head_dim, cfg.rope_theta);
    }

    // 6. 30-layer Bidirectional Vision Transformer
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t n_qkv_stride = static_cast<size_t>(N_patches) * D;
    __nv_bfloat16* d_q = d_buf_a;
    __nv_bfloat16* d_k = d_buf_a + n_qkv_stride;
    __nv_bfloat16* d_v = d_buf_a + 2u * n_qkv_stride;
    __nv_bfloat16* d_attn_out = d_buf_b;

    __nv_bfloat16* d_gate = d_buf_a;
    __nv_bfloat16* d_up   = d_buf_b;

    const size_t rope_total = static_cast<size_t>(N_patches) * n_heads * half_dim;
    const int rope_blocks = static_cast<int>((rope_total + 255) / 256);

    const dim3 fa_grid((N_patches + VIT_FA_BQ - 1) / VIT_FA_BQ, n_heads);
    const dim3 fa_block(128);

    const size_t ffn_total = static_cast<size_t>(N_patches) * D_ff;
    const int ffn_blocks = static_cast<int>((ffn_total + 255) / 256);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = impl_->layers[static_cast<size_t>(l)];

        // 6a. attention_norm: d_x (FP32) -> d_norm (BF16)
        rms_norm_f32_to_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, lw.attn_norm, d_norm, N_patches, D, cfg.norm_eps);

        // 6b. Q, K, V projections
        CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D, D, d_norm, lw.wq, d_q),
                         "vision wq GEMM", err);
        CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D, D, d_norm, lw.wk, d_k),
                         "vision wk GEMM", err);
        CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D, D, d_norm, lw.wv, d_v),
                         "vision wv GEMM", err);

        // 6c. Apply 2D interleaved RoPE in-place to Q and K
        apply_rope_2d_qk_kernel<<<rope_blocks, 256, 0, stream>>>(
            d_q, d_k, d_cos, d_sin, N_patches, n_heads, head_dim);

        // 6d. Bidirectional FlashAttention: Q, K, V -> d_attn_out
        vit_flash_attn_d128_bf16_kernel<<<fa_grid, fa_block, 0, stream>>>(
            d_q, d_k, d_v, d_attn_out, N_patches, n_heads, attn_scale);

        // 6e. Output projection + FP32 residual add: d_x += d_attn_out @ Wo^T
        CHONK_CUBLAS_RET(bf16_gemm_nt_f32out(impl_->cublas, N_patches, D, D,
                                             d_attn_out, lw.wo, d_x, 1.0f, 1.0f),
                         "vision wo GEMM", err);

        // 6f. ffn_norm: d_x (FP32) -> d_norm (BF16)
        rms_norm_f32_to_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, lw.ffn_norm, d_norm, N_patches, D, cfg.norm_eps);

        // 6g. SwiGLU FFN: gate = d_norm @ W1^T, up = d_norm @ W3^T
        CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D_ff, D, d_norm, lw.w1, d_gate),
                         "vision w1 GEMM", err);
        CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D_ff, D, d_norm, lw.w3, d_up),
                         "vision w3 GEMM", err);

        // 6h. d_gate = silu(d_gate) * d_up
        swiglu_inplace_bf16_kernel<<<ffn_blocks, 256, 0, stream>>>(d_gate, d_up, ffn_total);

        // 6i. Down projection + FP32 residual add: d_x += d_gate @ W2^T
        CHONK_CUBLAS_RET(bf16_gemm_nt_f32out(impl_->cublas, N_patches, D, D_ff,
                                             d_gate, lw.w2, d_x, 1.0f, 1.0f),
                         "vision w2 GEMM", err);
    }

    // 7. Pre-projector RMSNorm (BEFORE PatchMerger! pixtral.py:719-735)
    if (cfg.add_pre_mm_projector_layer_norm && impl_->pre_mm_proj_norm != nullptr) {
        rms_norm_f32_to_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, impl_->pre_mm_proj_norm, d_norm, N_patches, D, cfg.norm_eps);
    } else {
        const size_t total = static_cast<size_t>(N_patches) * D;
        const int blocks = static_cast<int>((total + 255) / 256);
        f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(d_x, d_norm, total);
    }
    const __nv_bfloat16* d_pre_merge = d_norm;

    // 8. Spatial PatchMerger: channel-major 2x2 unfold -> [n_tokens, 8192] in d_buf_a
    {
        const size_t total = static_cast<size_t>(n_tokens) * merge_in_dim;
        const int blocks = static_cast<int>((total + 255) / 256);
        patch_merge_unfold_bf16_kernel<<<blocks, 256, 0, stream>>>(
            d_pre_merge, d_buf_a, grid_h, grid_w, D, S);
    }

    // 9. PatchMerger linear: [n_tokens, 8192] @ [2048, 8192]^T -> d_buf_b [n_tokens, 2048]
    CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, n_tokens, D, merge_in_dim,
                                  d_buf_a, impl_->patch_merge_w, d_buf_b),
                     "vision patch_merger GEMM", err);

    // 10. VisionLanguageAdapter w_in: [n_tokens, 2048] @ [3072, 2048]^T -> d_norm [n_tokens, 3072]
    CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, n_tokens, D_txt, D,
                                  d_buf_b, impl_->adapter_w_in, d_norm),
                     "vision adapter w_in GEMM", err);

    // 11. GELU (approximate="tanh") in-place on d_norm [n_tokens, 3072]
    {
        const size_t total = static_cast<size_t>(n_tokens) * D_txt;
        const int blocks = static_cast<int>((total + 255) / 256);
        if (cfg.projector_gelu_tanh_approximate) {
            gelu_tanh_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(d_norm, total);
        } else {
            gelu_exact_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(d_norm, total);
        }
    }

    // 12. VisionLanguageAdapter w_out: [n_tokens, 3072] @ [3072, 3072]^T -> out.d_embeds [n_tokens, 3072]
    CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, n_tokens, D_txt, D_txt,
                                  d_norm, impl_->adapter_w_out, out.d_embeds),
                     "vision adapter w_out GEMM", err);

    CHONK_CUDA_RET(cudaGetLastError(), "vision forward kernel launch", err);
    return true;
}

} // namespace chonk
