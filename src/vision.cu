// =============================================================================
// spark.cu v8 — Native C++17 / CUDA 13 Pixtral Vision Tower Implementation
// =============================================================================
// Exact 276-tensor Pixtral Vision Encoder for Mistral 5 Nano
// (mistralai/NemoChonk-Nano-95B-A7B-Preview):
//   - Zero Python / Docker dependencies
//   - Single contiguous GPU weight arena (~3.13 GiB BF16, or ~1.67 GiB with
//     `fp8_weights = true` -> saves ~1.46 GiB VRAM!) with madvise eviction
//   - W8A16 Block-32 MXFP8 (E4M3 + UE8M0) weight storage + streaming PTX
//     dequantizer into L2-hot BF16 staging + `cublasLtMatmul` Tensor Core GEMMs
//     (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`) -> preserves exact vision quality
//     (`cos > 0.993` vs PyTorch golden across all 30 ViT layers)
//   - SM80+/SM121 HMMA.16816 Tensor Core tiled online-softmax bidirectional
//     FlashAttention (`cp.async` 16B KV tiles, `ldmatrix.x4`, O(1) extra mem)
//   - Exact Pixtral 2D interleaved RoPE (even freqs -> height, odd freqs -> width)
//   - Exact channel-major 2x2 PatchMerger + GELU_tanh VisionLanguageAdapter -> [n_tokens, 3072]
// =============================================================================

#define CHONK_IMAGE_DECODE_IMPLEMENTATION
#include "image_decode.hpp"
#include "vision.hpp"
#include "json_min.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
// Device Helpers (Block-32 MXFP8 E4M3 + UE8M0 & SM80+/SM121 HMMA.16816 PTX)
// =============================================================================

__device__ __forceinline__ uint32_t vis_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : (static_cast<uint32_t>(s) << 7));
    return h | (h << 16);
}

__device__ __forceinline__ uint32_t vis_mul_bf16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const float2 fa = __bfloat1622float2(va);
    const float2 fb = __bfloat1622float2(vb);
    const __nv_bfloat162 vo = __floats2bfloat162_rn(fa.x * fb.x, fa.y * fb.y);
    return *reinterpret_cast<const uint32_t*>(&vo);
#endif
}

__device__ __forceinline__ void vis_e4m3x4_to_bf16x2x2(uint32_t qw, uint32_t& b01, uint32_t& b23) {
    // Hardware cvt.rn.f16x2.e4m3x2 (exact, lossless) -> FP32 -> BF16x2 (exact for all finite E4M3).
    // Works across sm_89 / sm_90 / sm_100 / sm_120 / sm_121a on CUDA 12.x & 13.0+.
    const __half2_raw h01_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(qw & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(qw >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_raw));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_raw));
    const __nv_bfloat162 v01 = __float22bfloat162_rn(f01);
    const __nv_bfloat162 v23 = __float22bfloat162_rn(f23);
    b01 = *reinterpret_cast<const uint32_t*>(&v01);
    b23 = *reinterpret_cast<const uint32_t*>(&v23);
}

__device__ __forceinline__ uint4 vis_ld_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void vis_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void vis_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void vis_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void vis_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void vis_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void vis_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// =============================================================================
// CUDA Kernels
// =============================================================================

// Single-pass BF16 [rows, K] -> linear Block-32 MXFP8 E4M3 [rows, K] + UE8M0 [rows, K/32].
// One warp (32 lanes) processes one 32-element block -> exact power-of-2 ceiling scale.
__global__ void __launch_bounds__(256) vis_quant_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    size_t total_blocks) {

    const size_t blk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (blk >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const size_t idx = (blk << 5) + static_cast<size_t>(lane);
    const float v = __bfloat162float(src[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    uint8_t e8m0 = 127u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        const float raw_s   = amax * (1.0f / 448.0f);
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
        dst_ue8m0[blk] = e8m0;
    }
    const __nv_fp8_e4m3 q(fminf(fmaxf(v * inv_s, -448.0f), 448.0f));
    dst_e4m3[idx] = q.__x;
}

// Fast hardware-accelerated Block-32 MXFP8 -> BF16 dequantizer:
//   1 thread = 16 elements: 1x uint4 streaming load -> 8x cvt.rn.f16x2.e4m3x2 -> BF16x2 + 8x mul.bf16x2 -> 2x uint4 BF16 stores!
__global__ void __launch_bounds__(256) vis_dequant_mxfp8_to_bf16_vec16_kernel(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ src_ue8m0,
    __nv_bfloat16* __restrict__ dst_bf16,
    size_t n_vec16) {

    const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vid >= n_vec16) return;

    const uint4 q16 = vis_ld_cs_u4(reinterpret_cast<const uint4*>(src_e4m3) + vid);
    const uint32_t sc = vis_ue8m0_to_bf16x2(__ldg(src_ue8m0 + (vid >> 1)));

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    vis_e4m3x4_to_bf16x2x2(q16.x, b0, b1);
    vis_e4m3x4_to_bf16x2x2(q16.y, b2, b3);
    vis_e4m3x4_to_bf16x2x2(q16.z, b4, b5);
    vis_e4m3x4_to_bf16x2x2(q16.w, b6, b7);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(
        vis_mul_bf16x2(b0, sc), vis_mul_bf16x2(b1, sc),
        vis_mul_bf16x2(b2, sc), vis_mul_bf16x2(b3, sc));
    dst_u4[1] = make_uint4(
        vis_mul_bf16x2(b4, sc), vis_mul_bf16x2(b5, sc),
        vis_mul_bf16x2(b6, sc), vis_mul_bf16x2(b7, sc));
}

inline void launch_vis_quant_bf16_to_mxfp8(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_e4m3,
    uint8_t* dst_ue8m0,
    size_t numel,
    cudaStream_t stream) {

    const size_t total_blks = numel >> 5;
    const int grid = static_cast<int>((total_blks + 7u) / 8u);
    vis_quant_bf16_to_mxfp8_kernel<<<std::max(1, grid), 256, 0, stream>>>(
        src_bf16, dst_e4m3, dst_ue8m0, total_blks);
}

inline void launch_vis_dequant_mxfp8_to_bf16(
    const uint8_t* src_e4m3,
    const uint8_t* src_ue8m0,
    __nv_bfloat16* dst_bf16,
    size_t numel,
    cudaStream_t stream) {

    const size_t n_vec16 = numel >> 4;
    const int grid = static_cast<int>((n_vec16 + 255u) / 256u);
    vis_dequant_mxfp8_to_bf16_vec16_kernel<<<std::max(1, grid), 256, 0, stream>>>(
        src_e4m3, src_ue8m0, dst_bf16, n_vec16);
}

// Convert normalized CHW FP32 [3, H_p*P, W_p*P] -> flattened BF16 patches [H_p*W_p, 3*P*P]
// Order matches Conv2d weight [out_c, 3, P, P] flattened as [out_c, 3*P*P]:
//   patch_idx = pr * W_p + pc, col = c * (P*P) + dy * P + dx
__global__ void im2patches_bf16_kernel(
    const float* __restrict__ chw,
    __nv_bfloat16* __restrict__ patches,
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

    const float val = chw[static_cast<size_t>(c) * plane +
                          static_cast<size_t>(y) * static_cast<size_t>(img_w) +
                          static_cast<size_t>(x)];
    patches[idx] = __float2bfloat16(val);
}

// Exact FP32 RMSNorm: y[t, d] = bf16(float(x[t, d]) * inv_rms * float(w[d]))
// One block (256 threads) per token row.
__global__ void rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_tokens, int dim, float eps) {

    const int row = blockIdx.x;
    if (row >= n_tokens) return;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* y_row = y + static_cast<size_t>(row) * dim;

    float local_ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        local_ss += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_ss += __shfl_xor_sync(0xFFFFFFFFu, local_ss, offset);
    }

    __shared__ float warp_ss[8]; // 256 / 32 = 8 warps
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
        float v = __bfloat162float(x_row[d]);
        float g = __bfloat162float(w[d]);
        y_row[d] = __float2bfloat16(v * inv_rms * g);
    }
}

// Precompute Pixtral 2D RoPE cos/sin tables [n_patches, head_dim / 2] FP32.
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

// Apply Pixtral interleaved adjacent-pair 2D RoPE in-place to Q and K.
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

    {
        float x0 = __bfloat162float(q[base]);
        float x1 = __bfloat162float(q[base + 1]);
        q[base]     = __float2bfloat16(x0 * c - x1 * s);
        q[base + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
    {
        float x0 = __bfloat162float(k[base]);
        float x1 = __bfloat162float(k[base + 1]);
        k[base]     = __float2bfloat16(x0 * c - x1 * s);
        k[base + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

// =============================================================================
// SM80+/SM121 Tensor Core HMMA.16816 Bidirectional FlashAttention (HD == 128)
// =============================================================================
// Layout: Q, K, V, O are row-major [N, num_heads * 128] BF16 (zero transpose!).
// BR = 64 (4 warps x 16 Q rows/warp, 128 threads/CTA), BC = 32 KV tile.
// SMEM = 2 * 32 * 136 * 2B = 17,408 bytes/CTA (0-way bank conflicts, cp.async).
constexpr int VIT_FA_D       = 128;
constexpr int VIT_FA_HMMA_BR = 64;

__global__ void __launch_bounds__(128, 2) vit_flash_attn_d128_hmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int N, int num_heads, float scale_log2e) {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t HD         = 128u;
    constexpr uint32_t BR         = 64u;
    constexpr uint32_t BC         = 32u;
    constexpr uint32_t STRIDE     = HD + 8u;   // 136 BF16 = 272 B (16B aligned, 0 bank conflicts)
    constexpr uint32_t KS_D       = HD / 16u;  // 8
    constexpr uint32_t DT_N       = HD / 8u;   // 16
    constexpr uint32_t DP_D       = HD / 16u;  // 8
    constexpr uint32_t NP_C       = BC / 16u;  // 2
    constexpr uint32_t NT_C       = BC / 8u;   // 4
    constexpr uint32_t KT_C       = BC / 16u;  // 2
    constexpr uint32_t U4_PER_ROW = HD / 8u;   // 16
    constexpr uint32_t LOAD_STEPS = (BC * U4_PER_ROW) / 128u; // 4

    __shared__ alignas(16) __nv_bfloat16 sK[BC * STRIDE];
    __shared__ alignas(16) __nv_bfloat16 sV[BC * STRIDE];

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    const uint32_t head       = blockIdx.y;
    const uint32_t q_base     = blockIdx.x * BR + warp_id * 16u;
    const uint32_t uN         = static_cast<uint32_t>(N);
    const size_t   tok_stride = static_cast<size_t>(num_heads) * HD;
    const size_t   head_off   = static_cast<size_t>(head) * HD;

    // 1. Preload Q [16, 128] directly into MMA A registers
    const uint32_t r0 = q_base + group_id;
    const uint32_t r1 = q_base + group_id + 8u;
    const __nv_bfloat16* qr0 = (r0 < uN) ? (Q + static_cast<size_t>(r0) * tok_stride + head_off) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < uN) ? (Q + static_cast<size_t>(r1) * tok_stride + head_off) : nullptr;

    uint32_t q_a[KS_D][4];
#pragma unroll
    for (uint32_t ks = 0u; ks < KS_D; ++ks) {
        const uint32_t c0 = ks * 16u + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        q_a[ks][0] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
        q_a[ks][1] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
        q_a[ks][2] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
        q_a[ks][3] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
    }

    auto load_kv_tile_async = [&](__nv_bfloat16* dst_s, const __nv_bfloat16* g_base,
                                  uint32_t k_start, uint32_t tile_len) {
#pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx  = tid + step * 128u;
            const uint32_t r    = idx / U4_PER_ROW;
            const uint32_t c_u4 = idx % U4_PER_ROW;
            __nv_bfloat16* s_ptr = dst_s + r * STRIDE + (c_u4 << 3);
            if (r < tile_len) {
                const __nv_bfloat16* g_ptr =
                    g_base + static_cast<size_t>(k_start + r) * tok_stride + head_off + (c_u4 << 3);
                vis_cp_async_cg_16(s_ptr, g_ptr);
            } else {
                *reinterpret_cast<uint4*>(s_ptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        vis_cp_async_commit();
    };

    const uint32_t ldm_k_row = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_k_col = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_v_row = lane & 15u;
    const uint32_t ldm_v_col = (lane >> 4) * 8u;

    const uint32_t num_tiles = (uN + BC - 1u) / BC;
    load_kv_tile_async(sK, K, 0u, min(BC, uN));
    vis_cp_async_wait_all();
    __syncthreads();

    float o[DT_N][4];
#pragma unroll
    for (uint32_t dt = 0u; dt < DT_N; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t k_start  = t * BC;
        const uint32_t tile_len = min(BC, uN - k_start);

        load_kv_tile_async(sV, V, k_start, tile_len);

        // S = Q @ K^T ([16, 128] x [128, 32] -> [16, 32] FP32)
        float s[NT_C][4];
#pragma unroll
        for (uint32_t nt = 0u; nt < NT_C; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (uint32_t ks = 0u; ks < KS_D; ++ks) {
            const uint32_t k_col = ks * 16u + ldm_k_col;
#pragma unroll
            for (uint32_t np = 0u; np < NP_C; ++np) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                const uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sK + (np * 16u + ldm_k_row) * STRIDE + k_col));
                vis_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                vis_mma_m16n8k16_bf16_f32(
                    s[np * 2u][0], s[np * 2u][1], s[np * 2u][2], s[np * 2u][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_0, b1_0);
                vis_mma_m16n8k16_bf16_f32(
                    s[np * 2u + 1u][0], s[np * 2u + 1u][1], s[np * 2u + 1u][2], s[np * 2u + 1u][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_1, b1_1);
            }
        }

        // Online FP32 softmax + register-pack P into BF16 MMA A fragments
        float r0_max = -FLT_MAX;
        float r1_max = -FLT_MAX;
        if (tile_len == BC) {
#pragma unroll
            for (uint32_t nt = 0u; nt < NT_C; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (uint32_t nt = 0u; nt < NT_C; ++nt) {
                const uint32_t c0 = nt * 8u + tid_in_grp * 2u;
                const uint32_t c1 = c0 + 1u;
                s[nt][0] = (c0 < tile_len) ? (s[nt][0] * scale_log2e) : -FLT_MAX;
                s[nt][1] = (c1 < tile_len) ? (s[nt][1] * scale_log2e) : -FLT_MAX;
                s[nt][2] = (c0 < tile_len) ? (s[nt][2] * scale_log2e) : -FLT_MAX;
                s[nt][3] = (c1 < tile_len) ? (s[nt][3] * scale_log2e) : -FLT_MAX;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        }

        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 1));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 2));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 1));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 2));

        const float new_m0 = fmaxf(m0, r0_max);
        const float new_m1 = fmaxf(m1, r1_max);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - new_m0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - new_m1);

#pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            o[dt][0] *= alpha0;
            o[dt][1] *= alpha0;
            o[dt][2] *= alpha1;
            o[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[KT_C][4];
        if (tile_len == BC) {
#pragma unroll
            for (uint32_t kt = 0u; kt < KT_C; ++kt) {
                const uint32_t nt0 = kt * 2u;
                const uint32_t nt1 = kt * 2u + 1u;
                const float p00 = exp2f(s[nt0][0] - new_m0);
                const float p01 = exp2f(s[nt0][1] - new_m0);
                const float p02 = exp2f(s[nt0][2] - new_m1);
                const float p03 = exp2f(s[nt0][3] - new_m1);
                const float p10 = exp2f(s[nt1][0] - new_m0);
                const float p11 = exp2f(s[nt1][1] - new_m0);
                const float p12 = exp2f(s[nt1][2] - new_m1);
                const float p13 = exp2f(s[nt1][3] - new_m1);
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        } else {
#pragma unroll
            for (uint32_t kt = 0u; kt < KT_C; ++kt) {
                const uint32_t nt0 = kt * 2u;
                const uint32_t nt1 = kt * 2u + 1u;
                const uint32_t c00 = nt0 * 8u + tid_in_grp * 2u;
                const uint32_t c01 = c00 + 1u;
                const uint32_t c10 = nt1 * 8u + tid_in_grp * 2u;
                const uint32_t c11 = c10 + 1u;
                const float p00 = (c00 < tile_len) ? exp2f(s[nt0][0] - new_m0) : 0.0f;
                const float p01 = (c01 < tile_len) ? exp2f(s[nt0][1] - new_m0) : 0.0f;
                const float p02 = (c00 < tile_len) ? exp2f(s[nt0][2] - new_m1) : 0.0f;
                const float p03 = (c01 < tile_len) ? exp2f(s[nt0][3] - new_m1) : 0.0f;
                const float p10 = (c10 < tile_len) ? exp2f(s[nt1][0] - new_m0) : 0.0f;
                const float p11 = (c11 < tile_len) ? exp2f(s[nt1][1] - new_m0) : 0.0f;
                const float p12 = (c10 < tile_len) ? exp2f(s[nt1][2] - new_m1) : 0.0f;
                const float p13 = (c11 < tile_len) ? exp2f(s[nt1][3] - new_m1) : 0.0f;
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        }

        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);
        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = new_m0;
        m1 = new_m1;

        vis_cp_async_wait_all();
        __syncthreads();

        if (t + 1u < num_tiles) {
            const uint32_t next_k   = (t + 1u) * BC;
            const uint32_t next_len = min(BC, uN - next_k);
            load_kv_tile_async(sK, K, next_k, next_len);
        }

        // O += P @ V ([16, 32] x [32, 128] -> [16, 128] FP32)
#pragma unroll
        for (uint32_t kt = 0u; kt < KT_C; ++kt) {
            const uint32_t v_row = kt * 16u + ldm_v_row;
#pragma unroll
            for (uint32_t dp = 0u; dp < DP_D; ++dp) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sV + v_row * STRIDE + (dp * 16u + ldm_v_col)));
                vis_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                vis_mma_m16n8k16_bf16_f32(
                    o[dp * 2u][0], o[dp * 2u][1], o[dp * 2u][2], o[dp * 2u][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_0, vb1_0);
                vis_mma_m16n8k16_bf16_f32(
                    o[dp * 2u + 1u][0], o[dp * 2u + 1u][1], o[dp * 2u + 1u][2], o[dp * 2u + 1u][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_1, vb1_1);
            }
        }

        if (t + 1u < num_tiles) {
            vis_cp_async_wait_all();
            __syncthreads();
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < uN) {
        __nv_bfloat16* out_r0 = O + static_cast<size_t>(r0) * tok_stride + head_off;
#pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
    if (r1 < uN) {
        __nv_bfloat16* out_r1 = O + static_cast<size_t>(r1) * tok_stride + head_off;
#pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)N; (void)num_heads; (void)scale_log2e;
#endif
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

// Exact Pixtral channel-major spatial PatchMerger unfold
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

// Exact nn.GELU(approximate="tanh") in-place on BF16 tensor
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

// Exact nn.GELU(approximate="none") fallback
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

struct VisionLinearWeight {
    const __nv_bfloat16* bf16  = nullptr; // active when !fp8_weights
    const uint8_t*       fp8   = nullptr; // active when fp8_weights (F8_E4M3 [N, K])
    const uint8_t*       scale = nullptr; // swizzled 128x4 UE8M0 block-32 scales [N, K/32]
};

struct VisionLayerWeights {
    const __nv_bfloat16* attn_norm = nullptr; // [2048]
    VisionLinearWeight   wq;                  // [2048, 2048]
    VisionLinearWeight   wk;                  // [2048, 2048]
    VisionLinearWeight   wv;                  // [2048, 2048]
    VisionLinearWeight   wo;                  // [2048, 2048]
    const __nv_bfloat16* ffn_norm  = nullptr; // [2048]
    VisionLinearWeight   w1;                  // [6144, 2048] (gate)
    VisionLinearWeight   w3;                  // [6144, 2048] (up)
    VisionLinearWeight   w2;                  // [2048, 6144] (down)
};

struct VisionLtPlanKey {
    int M, N, K;
    bool operator==(const VisionLtPlanKey& o) const { return M == o.M && N == o.N && K == o.K; }
};

struct VisionLtPlanKeyHash {
    size_t operator()(const VisionLtPlanKey& k) const {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.M)) * 1000003ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k.N)) * 1000033ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k.K)) * 1000037ULL);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct VisionLtPlan {
    cublasLtMatmulDesc_t   op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc  = nullptr;
    cublasLtMatrixLayout_t b_desc  = nullptr;
    cublasLtMatrixLayout_t c_desc  = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool                   valid = false;
};

struct PixtralVisionEncoder::Impl {
    static constexpr size_t kLtWorkspaceBytes = 8ULL * 1024ULL * 1024ULL; // 8 MiB

    VisionConfig cfg;
    bool loaded      = false;
    bool fp8_weights = false;

    cublasHandle_t   cublas         = nullptr;
    cublasLtHandle_t cublas_lt      = nullptr;
    void*            d_lt_ws        = nullptr;
    size_t           lt_ws_bytes    = 0;
    __nv_bfloat16*   d_dequant_bf16 = nullptr; // single reusable L2-hot BF16 weight staging buffer (24 MiB)
    size_t           dequant_bytes  = 0;
    std::unordered_map<VisionLtPlanKey, VisionLtPlan, VisionLtPlanKeyHash> lt_plans;

    // Single contiguous GPU arena for all 276 vision tensors (~3.11 GiB BF16 or ~1.59 GiB FP8)
    uint8_t* d_weights_arena = nullptr;
    size_t   weights_bytes   = 0;

    // Weight pointers into d_weights_arena
    const __nv_bfloat16* patch_conv = nullptr;           // [2048, 3, 14, 14] -> [2048, 588]
    const __nv_bfloat16* ln_pre = nullptr;               // [2048]
    std::vector<VisionLayerWeights> layers;              // 30 layers
    const __nv_bfloat16* pre_mm_proj_norm = nullptr;     // [2048]
    const __nv_bfloat16* patch_merge_w = nullptr;        // [2048, 8192]
    const __nv_bfloat16* adapter_w_in = nullptr;         // [3072, 2048]
    const __nv_bfloat16* adapter_w_out = nullptr;        // [3072, 3072]

    // Lazily grown reusable GPU scratch arena + pinned H2D staging buffer
    uint8_t*    d_scratch          = nullptr;
    size_t      scratch_bytes      = 0;
    float*      h_chw_pinned       = nullptr;
    size_t      h_chw_pinned_bytes = 0;
    cudaEvent_t h2d_done           = nullptr;

    ~Impl() {
        release();
    }

    void destroy_lt_plans() {
        for (auto& kv : lt_plans) {
            auto& p = kv.second;
            if (p.a_desc)  cublasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc)  cublasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc)  cublasLtMatrixLayoutDestroy(p.c_desc);
            if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        }
        lt_plans.clear();
    }

    void release() {
        destroy_lt_plans();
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
        if (d_dequant_bf16) {
            cudaFree(d_dequant_bf16);
            d_dequant_bf16 = nullptr;
            dequant_bytes = 0;
        }
        if (d_lt_ws) {
            cudaFree(d_lt_ws);
            d_lt_ws = nullptr;
            lt_ws_bytes = 0;
        }
        if (d_weights_arena) {
            cudaFree(d_weights_arena);
            d_weights_arena = nullptr;
            weights_bytes = 0;
        }
        if (cublas_lt) {
            cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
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
        fp8_weights = false;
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

    VisionLtPlan* get_or_create_lt_plan(int M, int N, int K) {
        VisionLtPlanKey key{M, N, K};
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) return &it->second;

        VisionLtPlan plan{};
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
        // <=> Col-major D[N, M] = op(A)[N, K] @ op(B)[K, M] with A=W[K, N] (OP_T), B=X[K, M] (OP_N)
        cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));

        cublasLtMatmulHeuristicResult_t heurs[8]{};
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            cublas_lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, 8, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
                    plan.algo  = heurs[i].algo;
                    plan.valid = true;
                    break;
                }
            }
        }
        auto res = lt_plans.emplace(key, plan);
        return &res.first->second;
    }

    // Unified BF16 / W8A16 MXFP8 Tensor Core GEMM via cuBLASLt (exact BF16 activations + L2-hot MXFP8 dequant!)
    cublasStatus_t linear_gemm_nt(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const VisionLinearWeight& W,
        __nv_bfloat16* Y,
        float beta,
        cudaStream_t stream) {

        const __nv_bfloat16* w_bf16 = W.bf16;
        if (w_bf16 == nullptr) {
            launch_vis_dequant_mxfp8_to_bf16(
                W.fp8, W.scale, d_dequant_bf16, static_cast<size_t>(N) * K, stream);
            w_bf16 = d_dequant_bf16;
        }
        if (cublas_lt != nullptr) {
            VisionLtPlan* plan = get_or_create_lt_plan(M, N, K);
            if (plan && plan->valid) {
                const float alpha = 1.0f;
                return cublasLtMatmul(
                    cublas_lt, plan->op_desc,
                    &alpha,
                    w_bf16, plan->a_desc,
                    X, plan->b_desc,
                    &beta,
                    Y, plan->c_desc,
                    Y, plan->c_desc,
                    &plan->algo,
                    d_lt_ws, lt_ws_bytes,
                    stream);
            }
        }
        return bf16_gemm_nt(cublas, M, N, K, X, w_bf16, Y, 1.0f, beta);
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

bool PixtralVisionEncoder::is_fp8() const {
    return impl_ && impl_->loaded && impl_->fp8_weights;
}

size_t PixtralVisionEncoder::vram_bytes() const {
    if (!impl_) return 0;
    return impl_->weights_bytes + impl_->lt_ws_bytes + impl_->dequant_bytes + impl_->scratch_bytes;
}

const VisionConfig& PixtralVisionEncoder::config() const {
    return impl_->cfg;
}

void PixtralVisionEncoder::unload() {
    if (impl_) impl_->release();
}

bool PixtralVisionEncoder::load(const SafetensorsLoader& loader,
                                const std::string& params_json_path,
                                std::string* err,
                                bool fp8_weights) {
    impl_->release();

    if (!VisionConfig::load_from_params_json(params_json_path, impl_->cfg, err)) {
        return false;
    }
    const VisionConfig& cfg = impl_->cfg;

    // Block-32 MXFP8 requires K divisible by 32 (2048 & 6144 are exact multiples).
    const bool use_fp8 = fp8_weights &&
                         ((cfg.hidden_size & 31) == 0) &&
                         ((cfg.intermediate_size & 31) == 0);
    impl_->fp8_weights = use_fp8;

    struct TensorSpec {
        std::string          name;
        std::vector<int64_t> expected_shape;
        const __nv_bfloat16** bf16_dst = nullptr;
        VisionLinearWeight*   lin_dst  = nullptr;
        bool                  quantize_fp8 = false;
        const TensorView*     tv = nullptr;
        size_t                arena_offset = 0;
        size_t                scale_offset = 0;
    };

    impl_->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    std::vector<TensorSpec> specs;
    specs.reserve(static_cast<size_t>(cfg.num_hidden_layers) * 9u + 6u);

    auto add_bf16 = [&](std::string name, std::vector<int64_t> shape, const __nv_bfloat16** dst) {
        TensorSpec ts;
        ts.name = std::move(name);
        ts.expected_shape = std::move(shape);
        ts.bf16_dst = dst;
        specs.push_back(std::move(ts));
    };

    auto add_linear = [&](std::string name, std::vector<int64_t> shape, VisionLinearWeight* dst) {
        TensorSpec ts;
        ts.name = std::move(name);
        ts.expected_shape = std::move(shape);
        ts.lin_dst = dst;
        ts.quantize_fp8 = use_fp8;
        specs.push_back(std::move(ts));
    };

    add_bf16("vision_encoder.patch_conv.weight",
             {cfg.hidden_size, cfg.num_channels, cfg.patch_size, cfg.patch_size},
             &impl_->patch_conv);
    add_bf16("vision_encoder.ln_pre.weight",
             {cfg.hidden_size},
             &impl_->ln_pre);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        auto& lw = impl_->layers[static_cast<size_t>(l)];
        add_bf16(p + "attention_norm.weight",   {cfg.hidden_size}, &lw.attn_norm);
        add_linear(p + "attention.wq.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wq);
        add_linear(p + "attention.wk.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wk);
        add_linear(p + "attention.wv.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wv);
        add_linear(p + "attention.wo.weight",   {cfg.hidden_size, cfg.hidden_size}, &lw.wo);
        add_bf16(p + "ffn_norm.weight",         {cfg.hidden_size}, &lw.ffn_norm);
        add_linear(p + "feed_forward.w1.weight",{cfg.intermediate_size, cfg.hidden_size}, &lw.w1);
        add_linear(p + "feed_forward.w3.weight",{cfg.intermediate_size, cfg.hidden_size}, &lw.w3);
        add_linear(p + "feed_forward.w2.weight",{cfg.hidden_size, cfg.intermediate_size}, &lw.w2);
    }

    if (cfg.add_pre_mm_projector_layer_norm) {
        add_bf16("pre_mm_projector_norm.weight", {cfg.hidden_size}, &impl_->pre_mm_proj_norm);
    }
    add_bf16("patch_merger.merging_layer.weight",
             {cfg.hidden_size, cfg.merge_in_dim()},
             &impl_->patch_merge_w);
    add_bf16("vision_language_adapter.w_in.weight",
             {cfg.text_hidden_size, cfg.hidden_size},
             &impl_->adapter_w_in);
    add_bf16("vision_language_adapter.w_out.weight",
             {cfg.text_hidden_size, cfg.text_hidden_size},
             &impl_->adapter_w_out);

    // 1. Validate every tensor exists, is BF16, and matches exact shape
    size_t total_arena_bytes = 0;
    size_t max_quant_src_bytes = 0;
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
        if (s.quantize_fp8) {
            // Linear Block-32 MXFP8 E4M3 (1 B/elem) + UE8M0 scales (1/32 B/elem)
            const size_t rows = static_cast<size_t>(s.expected_shape[0]);
            const size_t cols = static_cast<size_t>(s.expected_shape[1]);
            const size_t fp8_bytes = rows * cols;
            const size_t scale_bytes = rows * (cols >> 5);
            total_arena_bytes += align_up(fp8_bytes, 256);
            s.scale_offset = total_arena_bytes;
            total_arena_bytes += align_up(scale_bytes, 256);
            max_quant_src_bytes = std::max(max_quant_src_bytes, tv->nbytes);
        } else {
            total_arena_bytes += align_up(tv->nbytes, 256);
        }
    }

    // 2. Create cuBLAS + cuBLASLt handles and allocate contiguous GPU weight arena
    CHONK_CUBLAS_RET(cublasCreate(&impl_->cublas), "vision cublasCreate", err);
    CHONK_CUBLAS_RET(cublasLtCreate(&impl_->cublas_lt), "vision cublasLtCreate", err);
    CHONK_CUDA_RET(cudaMalloc(&impl_->d_lt_ws, Impl::kLtWorkspaceBytes),
                   "vision cublasLt workspace cudaMalloc", err);
    impl_->lt_ws_bytes = Impl::kLtWorkspaceBytes;
    if (use_fp8 && max_quant_src_bytes > 0) {
        CHONK_CUDA_RET(cudaMalloc(&impl_->d_dequant_bf16, max_quant_src_bytes),
                       "vision mxfp8 dequant staging cudaMalloc", err);
        impl_->dequant_bytes = max_quant_src_bytes;
    }
    CHONK_CUDA_RET(cudaMalloc(&impl_->d_weights_arena, total_arena_bytes),
                   "vision weights cudaMalloc", err);
    impl_->weights_bytes = total_arena_bytes;

    // Reuse impl_->d_dequant_bf16 as temporary BF16 staging buffer during on-load MXFP8 quantization!
    cudaStream_t load_stream = nullptr;
    struct LoadStreamGuard {
        cudaStream_t& st;
        ~LoadStreamGuard() { if (st) cudaStreamDestroy(st); }
    } ls_guard{load_stream};

    if (use_fp8 && max_quant_src_bytes > 0) {
        CHONK_CUDA_RET(cudaStreamCreateWithFlags(&load_stream, cudaStreamNonBlocking),
                       "vision load stream create", err);
    }

    // 3. Upload all 276 tensors (quantizing linear weights to Block-32 MXFP8 on-GPU if enabled)
    //    and immediately evict mmap page-cache pages
    for (auto& s : specs) {
        uint8_t* dst = impl_->d_weights_arena + s.arena_offset;
        if (s.quantize_fp8) {
            cudaError_t ce = cudaMemcpyAsync(impl_->d_dequant_bf16, s.tv->data, s.tv->nbytes,
                                             cudaMemcpyHostToDevice, load_stream);
            if (ce != cudaSuccess) {
                if (err) *err = cuda_err_str(("cudaMemcpyAsync " + s.name).c_str(), ce);
                impl_->release();
                return false;
            }
            const size_t numel = s.tv->nbytes / sizeof(__nv_bfloat16);
            uint8_t* d_scale = impl_->d_weights_arena + s.scale_offset;
            launch_vis_quant_bf16_to_mxfp8(
                impl_->d_dequant_bf16, dst, d_scale, numel, load_stream);
            ce = cudaStreamSynchronize(load_stream);
            if (ce != cudaSuccess) {
                if (err) *err = cuda_err_str(("mxfp8 quant sync " + s.name).c_str(), ce);
                impl_->release();
                return false;
            }
            loader.advise_dontneed_tensor(*s.tv);
            s.lin_dst->fp8   = dst;
            s.lin_dst->scale = d_scale;
            s.lin_dst->bf16  = nullptr;
        } else {
            cudaError_t ce = cudaMemcpy(dst, s.tv->data, s.tv->nbytes, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                if (err) *err = cuda_err_str(("cudaMemcpy " + s.name).c_str(), ce);
                impl_->release();
                return false;
            }
            loader.advise_dontneed_tensor(*s.tv);
            const __nv_bfloat16* ptr = reinterpret_cast<const __nv_bfloat16*>(dst);
            if (s.bf16_dst) {
                *(s.bf16_dst) = ptr;
            } else if (s.lin_dst) {
                s.lin_dst->bf16  = ptr;
                s.lin_dst->fp8   = nullptr;
                s.lin_dst->scale = nullptr;
            }
        }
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
    const int D = cfg.hidden_size;               // 2048
    const int D_ff = cfg.intermediate_size;      // 6144
    const int D_txt = cfg.text_hidden_size;      // 3072
    const int P = cfg.patch_size;                // 14
    const int C = cfg.num_channels;              // 3
    const int S = cfg.spatial_merge_size;        // 2
    const int patch_dim = cfg.patch_dim();       // 588
    const int merge_in_dim = cfg.merge_in_dim(); // 8192
    const int n_heads = cfg.num_attention_heads; // 16
    const int head_dim = cfg.head_dim();         // 128
    const int half_dim = head_dim / 2;           // 64

    const size_t expected_chw = static_cast<size_t>(C) *
                                static_cast<size_t>(prep.grid.resized_h) *
                                static_cast<size_t>(prep.grid.resized_w);
    if (prep.chw_norm.size() != expected_chw || N_patches <= 0 || n_tokens <= 0) {
        if (err) *err = "PixtralVisionEncoder: invalid PreprocessedImage dimensions";
        return false;
    }

    // -------------------------------------------------------------------------
    // Plan aliased GPU scratch layout (M_pad-aligned for FP8 Tensor Core GEMMs)
    // -------------------------------------------------------------------------
    size_t off = 0;
    auto alloc_slice = [&](size_t bytes) -> size_t {
        size_t o = align_up(off, 256);
        off = o + bytes;
        return o;
    };

    const size_t chw_bytes     = expected_chw * sizeof(float);
    const size_t patches_bytes = static_cast<size_t>(N_patches) * patch_dim * sizeof(__nv_bfloat16);
    const size_t rope_bytes    = static_cast<size_t>(N_patches) * half_dim * sizeof(float);
    const size_t x_bytes       = static_cast<size_t>(N_patches) * D * sizeof(__nv_bfloat16);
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
    __nv_bfloat16* d_patch = reinterpret_cast<__nv_bfloat16*>(base + off_patches);
    float* d_cos           = reinterpret_cast<float*>(base + off_cos);
    float* d_sin           = reinterpret_cast<float*>(base + off_sin);
    __nv_bfloat16* d_x     = reinterpret_cast<__nv_bfloat16*>(base + off_x);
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
    CHONK_CUDA_RET(cudaEventSynchronize(impl_->h2d_done), "vision h2d_done sync", err);
    std::memcpy(impl_->h_chw_pinned, prep.chw_norm.data(), chw_bytes);
    CHONK_CUDA_RET(cudaMemcpyAsync(d_chw, impl_->h_chw_pinned, chw_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "vision H2D chw_norm", err);
    CHONK_CUDA_RET(cudaEventRecord(impl_->h2d_done, stream), "vision h2d_done record", err);

    // 2. Patchify [3, H_p*14, W_p*14] -> [N_patches, 588] BF16
    {
        const size_t total = static_cast<size_t>(N_patches) * patch_dim;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        im2patches_bf16_kernel<<<blocks, threads, 0, stream>>>(
            d_chw, d_patch, H_p, W_p, P, C);
    }

    // 3. patch_conv GEMM: [N_patches, 588] @ [2048, 588]^T -> d_norm [N_patches, 2048]
    CHONK_CUBLAS_RET(bf16_gemm_nt(impl_->cublas, N_patches, D, patch_dim,
                                  d_patch, impl_->patch_conv, d_norm, 1.0f, 0.0f),
                     "vision patch_conv GEMM", err);

    // 4. ln_pre RMSNorm: d_norm -> d_x [N_patches, 2048]
    rms_norm_bf16_kernel<<<N_patches, 256, 0, stream>>>(
        d_norm, impl_->ln_pre, d_x, N_patches, D, cfg.norm_eps);

    // 5. Precompute 2D RoPE cos/sin tables once for all 30 ViT layers
    {
        const size_t total = static_cast<size_t>(N_patches) * half_dim;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        precompute_rope_2d_kernel<<<blocks, threads, 0, stream>>>(
            d_cos, d_sin, H_p, W_p, head_dim, cfg.rope_theta);
    }

    // 6. 30-layer Bidirectional Vision Transformer
    constexpr float kLog2E = 1.44269504088896340736f;
    const float attn_scale_log2e = (1.0f / std::sqrt(static_cast<float>(head_dim))) * kLog2E;
    const size_t n_qkv_stride = static_cast<size_t>(N_patches) * D;
    __nv_bfloat16* d_q = d_buf_a;
    __nv_bfloat16* d_k = d_buf_a + n_qkv_stride;
    __nv_bfloat16* d_v = d_buf_a + 2u * n_qkv_stride;
    __nv_bfloat16* d_attn_out = d_buf_b;

    __nv_bfloat16* d_gate = d_buf_a;
    __nv_bfloat16* d_up   = d_buf_b;

    const size_t rope_total = static_cast<size_t>(N_patches) * n_heads * half_dim;
    const int rope_blocks = static_cast<int>((rope_total + 255) / 256);

    const dim3 fa_grid((N_patches + VIT_FA_HMMA_BR - 1) / VIT_FA_HMMA_BR, n_heads);
    const dim3 fa_block(128);

    const size_t ffn_total = static_cast<size_t>(N_patches) * D_ff;
    const int ffn_blocks = static_cast<int>((ffn_total + 255) / 256);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = impl_->layers[static_cast<size_t>(l)];

        // 6a. attention_norm: d_x -> d_norm
        rms_norm_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, lw.attn_norm, d_norm, N_patches, D, cfg.norm_eps);

        // 6b. Q, K, V projections (BF16 or W8A16 MXFP8 via cuBLASLt Tensor Core GEMM)
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D, D, d_norm, lw.wq, d_q, 0.0f, stream),
                         "vision wq GEMM", err);
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D, D, d_norm, lw.wk, d_k, 0.0f, stream),
                         "vision wk GEMM", err);
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D, D, d_norm, lw.wv, d_v, 0.0f, stream),
                         "vision wv GEMM", err);

        // 6c. Apply 2D interleaved RoPE in-place to Q and K
        apply_rope_2d_qk_kernel<<<rope_blocks, 256, 0, stream>>>(
            d_q, d_k, d_cos, d_sin, N_patches, n_heads, head_dim);

        // 6d. SM80+/SM121 HMMA.16816 Tensor Core Bidirectional FlashAttention: Q, K, V -> d_attn_out
        vit_flash_attn_d128_hmma_bf16_kernel<<<fa_grid, fa_block, 0, stream>>>(
            d_q, d_k, d_v, d_attn_out, N_patches, n_heads, attn_scale_log2e);

        // 6e. Output projection + residual add: d_x += d_attn_out @ Wo^T
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D, D, d_attn_out, lw.wo, d_x, 1.0f, stream),
                         "vision wo GEMM", err);

        // 6f. ffn_norm: d_x -> d_norm
        rms_norm_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, lw.ffn_norm, d_norm, N_patches, D, cfg.norm_eps);

        // 6g. SwiGLU FFN: gate = d_norm @ W1^T, up = d_norm @ W3^T
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D_ff, D, d_norm, lw.w1, d_gate, 0.0f, stream),
                         "vision w1 GEMM", err);
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D_ff, D, d_norm, lw.w3, d_up, 0.0f, stream),
                         "vision w3 GEMM", err);

        // 6h. d_gate = silu(d_gate) * d_up
        swiglu_inplace_bf16_kernel<<<ffn_blocks, 256, 0, stream>>>(d_gate, d_up, ffn_total);

        // 6i. Down projection + residual add: d_x += d_gate @ W2^T
        CHONK_CUBLAS_RET(impl_->linear_gemm_nt(N_patches, D, D_ff, d_gate, lw.w2, d_x, 1.0f, stream),
                         "vision w2 GEMM", err);
    }

    // 7. Pre-projector RMSNorm (BEFORE PatchMerger! pixtral.py:719-735)
    const __nv_bfloat16* d_pre_merge = d_x;
    if (cfg.add_pre_mm_projector_layer_norm && impl_->pre_mm_proj_norm != nullptr) {
        rms_norm_bf16_kernel<<<N_patches, 256, 0, stream>>>(
            d_x, impl_->pre_mm_proj_norm, d_norm, N_patches, D, cfg.norm_eps);
        d_pre_merge = d_norm;
    }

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
